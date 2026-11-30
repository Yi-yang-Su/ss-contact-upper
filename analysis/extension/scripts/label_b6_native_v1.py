"""Prepare DSSP and canonical TURN labels directly from independently accepted B6 CIFs."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,csv,hashlib,json,math,os,subprocess,sys
from Bio.PDB import MMCIFParser,Polypeptide
from Bio.PDB.DSSP import make_dssp_dict
from Bio.PDB.vectors import calc_dihedral

R=Path(__file__).resolve().parents[1]
PROJECT=R.parent.parent
OLD=PROJECT/'postprocessed_20261119/cath408_uniform_msa_bench_turn_20261119_r01'
DSSP=OLD.parent/'b2_b3_408_20261119_r02/dssp460_recovery/extracted/bin/mkdssp'
CANONICAL=PROJECT/'reproducibility/turn_subtype_20261026'
ANGLES=['omega_1_2','phi2','psi2','omega_2_3','phi3','psi3','omega_3_4']

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f,delimiter='\t'))

def tsv(path,data):
    with path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=data[0].keys(),delimiter='\t')
        writer.writeheader()
        writer.writerows(data)

def one(task):
    row,sequence,directory=task
    t=row['target_id']
    mode=row['mode']
    c=Path(row['coordinate'])
    assert sha(c)==row['coordinate_sha256']
    output=directory/'per_structure'/t
    output.mkdir()
    cif=MMCIFParser(QUIET=True).get_structure(t,str(c))
    chains=list(cif[0])
    assert len(chains)==1
    chain=chains[0]
    residues=list(chain)
    assert [r.id[1:] for r in residues]==[(i,' ') for i in range(1,len(sequence)+1)]
    assert ''.join(Polypeptide.protein_letters_3to1_extended[r.resname] for r in residues)==sequence
    dssp=output/'native.dssp'
    cmd=[str(DSSP),'--output-format=dssp',str(c),str(dssp)]
    env={**os.environ,'LD_LIBRARY_PATH':'./external/conda/envs/ss_upper_limit/lib','OMP_NUM_THREADS':'1'}
    with (output/'dssp.log').open('x') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300,env=env)
    assignments,keys=make_dssp_dict(str(dssp))
    actual={}
    for ch,idx in keys:
        assert ch==chain.id and idx[2]==' ' and idx[1] not in actual
        actual[idx[1]]=assignments[ch,idx][1]
    residue_rows=[]
    for i,aa in enumerate(sequence,1):
        raw=actual.get(i,'')
        assert raw in set('HGIEBTSPC- ')|{''}
        q8=raw if raw in ('H','G','I','E','B','T','S') else ('C' if raw else '')
        q3='H' if q8 in ('H','G','I') else 'E' if q8 in ('E','B') else 'C' if q8 else ''
        residue_rows.append(dict(seq_index=i,aa=aa,modeled=int(bool(raw)),raw_dssp=raw,q3=q3,q8=q8))
    labels=output/'labels.tsv'
    tsv(labels,residue_rows)
    windows=[]
    for st in range(len(sequence)-3):
        ids=list(range(st+1,st+5))
        atoms=residues[st:st+4]
        backbone=all(k in a for a in atoms for k in ('N','CA','C'))
        connected=backbone and all(atoms[i]['C']-atoms[i+1]['N']<=2 for i in range(3))
        modeled=''.join('1' if i in actual else '0' for i in ids)
        d=dict(target_id=t,condition='b6_native',structure_role=mode,window_start_1based=st+1,
            window_seq=sequence[st:st+4],label='non_turn' if connected else 'unknown',
            unknown_reason='' if connected else 'missing_backbone_or_peptide_break',
            structure_residue_ids4='',modeled_mask4=modeled,
            raw_dssp4=''.join(actual.get(i,'') for i in ids),dssp_unknown_reason='' if modeled=='1111' else 'missing_dssp_annotation',
            ca1_ca4_angstrom='',**{name:'' for name in ANGLES})
        if connected:
            d['structure_residue_ids4']=','.join(f'{chain.id}:{i}:-' for i in ids)
            d['ca1_ca4_angstrom']=f"{atoms[0]['CA']-atoms[-1]['CA']:.6f}"
            route=[a[k].get_vector() for a in atoms for k in ('N','CA','C')][1:11]
            angle=[math.degrees(calc_dihedral(*route[i:i+4])) for i in range(7)]
            d.update({name:f'{v:.4f}' for name,v in zip(ANGLES,angle)})
        windows.append(d)
    info=dict(target_id=t,role=mode,model=row['model'],seed=int(row['seed']),mode=mode,
              source=str(c),coordinates_sha256=row['coordinate_sha256'],label_source=str(labels),
              dssp_labels_sha256=sha(labels),dssp_sha256=sha(dssp),dssp_argv=cmd,n_windows=len(windows))
    return info,windows

def finish(output,input_table,validated,values,model,seed,mode):
    output.mkdir()
    (output/'per_structure').mkdir()
    roster={row['target_id']:row['sequence'] for row in rows(R/'prepared_inputs_v1/family_roster.tsv')}
    with ProcessPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(one,[(row,roster[row['target_id']],output) for row in values],chunksize=2))
    meta=[job[0] for job in results]
    assert len({m['target_id'] for m in meta})==len(meta)
    records=[row for job in results for row in job[1]]
    source=output/'all_raw.tsv'
    tsv(source,records)
    corrected=output/'corrected'
    vendor=CANONICAL/'vendor/Identify_18_BetaTurn_Types_upstream.py'
    code=CANONICAL/'reclassify_turn18_other_geometry_20261026.py'
    plan=OLD/'frozen/analysis_protocol.json'
    args=[sys.executable,str(code),'--input-windows',str(source),'--vendor-library',str(vendor),'--plan',str(plan),
        '--out',str(corrected),'--limit-targets',str(len(meta))]
    with (output/'reclassify.log').open('x') as log:
        subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
    instances=output/'geometry_manifest.json'
    instances.write_text(json.dumps(meta,indent=2))
    protocol=output/'protocol.json'
    protocol.write_text(json.dumps(dict(group=[model,seed,mode],source_table=str(input_table),source_table_sha256=sha(input_table),
        coordinate_validation_sha256=sha(validated),dssp_executable_sha256=sha(DSSP),vendor_sha256=sha(vendor),
        classifier_sha256=sha(code),plan_sha256=sha(plan),geometry_precision='Native mmCIF backbone; canonical 6 decimal CA distances and 4 decimal angles',
        script_sha256=sha(Path(__file__))),indent=2))
    result=corrected/'turn_windows_turn18_other_v1.tsv'
    receipt=dict(status='B6_LABELS_READY_FOR_INDEPENDENT_REPLAY',targets=len(meta),windows=len(records),labels_path=str(result),
        labels_sha256=sha(result),geometry_manifest_sha256=sha(instances),protocol_sha256=sha(protocol))
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2))

def main(a):
    input_table=a.validation/'validated_outputs.tsv'
    validated=a.validation/'receipt.json'
    seal=read(validated)
    assert seal['status']=='PASS_B6_NATIVE_INPUT_COORDINATES_SAMPLE_SELECTION'
    assert sha(input_table)==seal['output_table_sha256']
    reference=OLD.parent/'b2_b3_408_20261119_r02/new208_labels_460_v1/protocol.json'
    assert sha(DSSP)==read(reference)['executable_sha256']
    groups=defaultdict(list)
    for row in rows(input_table):
        groups[row['model'],int(row['seed']),row['mode']].append(row)
    assert sum(map(len,groups.values()))==seal['n']
    a.out.mkdir()
    for (model,seed,mode),data in groups.items():
        finish(a.out/f'{model}_seed{seed}_{mode}',input_table,validated,data,model,seed,mode)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--validation',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args())
