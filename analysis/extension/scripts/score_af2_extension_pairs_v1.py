"""Score two matching CATH408 conditions on explicit shared residue support."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,csv,gzip,json,re,subprocess,sys
import numpy as np
from Bio.PDB import PDBParser,MMCIFParser

from score_af2_extension_native_v1 import (
    ROUND,PRIOR,TRUTH,MAPS,clean,contact_scores,metric,read,rows,sha,
)
sys.path.insert(0,str(PRIOR/'scripts'))
from verify_tertiary408_coordinates import geometry as native_geometry,US

ROSTER=ROUND/'prepared_inputs_v1/family_roster.tsv'
LEGACY=ROUND/'b5_full_queue_v1/registered_reuse.tsv'

def atom_arrays(path,length):
    parser=MMCIFParser(QUIET=True) if path.suffix.lower()=='.cif' else PDBParser(QUIET=True)
    residue=list(next(iter(parser.get_structure('query',str(path))[0])))
    assert [r.id[1:] for r in residue]==[(i,' ') for i in range(1,length+1)],path
    ca=np.asarray([r['CA'].coord for r in residue],dtype=np.float32)
    cb=np.asarray([(r['CB'] if 'CB' in r else r['CA']).coord for r in residue],dtype=np.float32)
    confidence=np.asarray([r['CA'].bfactor for r in residue])
    return ca,cb,confidence

def load_cell(row,seq):
    c=Path(row['coordinate'])
    label=Path(row['labels'])
    assert sha(c)==row['coordinate_sha256']
    assert sha(label)==row['labels_sha256']
    if label.suffix=='.npz':
        with np.load(label,allow_pickle=False) as data:
            assert data['sequence'].item()==seq
            return [data[key] for key in ('q8','ca','contact_xyz','confidence')]
    data=rows(label)
    assert ''.join(x['aa'] for x in data)==seq
    return [np.asarray([x['q8'] or '?' for x in data]),*atom_arrays(c,len(seq))]

def align_native(coordinate,truth):
    cmd=[str(US),coordinate,truth]
    output=subprocess.check_output(cmd,text=True,timeout=150)
    tm=re.findall(r'TM-score=\s*([\d.]+) \(normalized by length of Structure_2:',output)
    pair=re.search(r'Aligned length=\s*(\d+),\s*RMSD=\s*([\d.]+)',output)
    assert len(tm)==1 and pair,cmd
    return dict(tm_score=float(tm[0]),usalign_aligned_length=int(pair[1]),usalign_rmsd=float(pair[2]))

def one(job):
    target,meta,reference,conditions,native_row=job
    seq=meta['sequence']
    length=len(seq)
    axis=np.arange(1,length+1)
    with np.load(reference['array'],allow_pickle=False) as data:
        assert data['sequence'].item()==seq
        y,true_ca,true_cb=[data[key] for key in ('q8','ca','contact_xyz')]
    predicted={name:load_cell(row,seq) for name,row in conditions.items()}
    valid=y!='?'
    shared=valid.copy()
    contact_finite=np.isfinite(true_cb).all(axis=1)
    ca_finite=np.isfinite(true_ca).all(axis=1)
    for x,ca,cb,conf in predicted.values():
        shared &= x!='?'
        contact_finite &= np.isfinite(cb).all(axis=1)
        ca_finite &= np.isfinite(ca).all(axis=1)
    structured={}
    for mode,(_,ca,_,_) in predicted.items():
        legacy=native_row.get(mode)
        if legacy is not None:
            assert legacy['pred_sha']==conditions[mode]['coordinate_sha256']
            native={field:float(legacy[field]) for field in ('tm_score','usalign_rmsd')}
            native['usalign_aligned_length']=int(legacy['usalign_aligned_length'])
        else:
            native=align_native(conditions[mode]['coordinate'],meta['source_pdb'])
        mapped=native_geometry(true_ca[ca_finite].astype(float),ca[ca_finite].astype(float)) if ca_finite.sum()>=3 else None
        structured[mode]=dict(native=native,mapped_common=mapped)
    def score_set(mask,contact_mask,mode):
        x,_,pred_cb,_=predicted[mode]
        return dict(secondary={scheme:metric(np.asarray([mp.get(z,'?') for z in y]),
                            np.asarray([mp.get(z,'?') for z in x]),mask,axis,scheme) for scheme,mp in MAPS.items()},
                    contact=contact_scores(contact_mask,true_cb,pred_cb,length))
    common={}
    cached={}
    for threshold in (0,50,70,80,90):
        supports=shared.copy()
        for _,_,_,confidence in predicted.values():
            supports &= confidence>=threshold
        contacts=supports&contact_finite
        key=supports.tobytes()
        if key not in cached:
            cached[key]=dict(ss_positions=axis[supports],contact_positions=axis[contacts],
                models={name:score_set(supports,contacts,name) for name in predicted})
        common[str(threshold)]=cached[key]
    fallback={}
    for name,(x,_,pred_cb,confidence) in predicted.items():
        mask=valid&(x!='?')&(confidence>=0)
        contacts=mask&np.isfinite(true_cb).all(axis=1)&np.isfinite(pred_cb).all(axis=1)
        fallback[name]=dict(ss_positions=axis[mask],contact_positions=axis[contacts],**score_set(mask,contacts,name))
    return clean(dict(target_id=target,family_id=meta['family_id'],original_200=int(meta['original_200']),
                      pair_model=conditions['single']['model'],seed=int(conditions['single']['seed']),
                      prediction_sha256={k:v['coordinate_sha256'] for k,v in conditions.items()},
                      truth_array_sha256=reference['array_sha256'],
                      native_unmasked=fallback,common=common,structure=structured,
                      structure_common_ca_positions=axis[ca_finite]))

def main(a):
    indexed={}
    source=LEGACY if a.reuse_main else a.index
    bindings=read(TRUTH/'receipt.json')
    reference=TRUTH/'truth_array_bindings.json'
    assert sha(reference)==bindings['array_bindings_sha256']
    truth=read(reference)
    roster={x['target_id']:x for x in rows(ROSTER)}
    for row in rows(source):
        target=row['target_id']
        assert target in roster and row['mode'] in ('single','msa')
        group=indexed.setdefault(target,{})
        assert row['mode'] not in group
        group[row['mode']]=row
    assert indexed and all(set(p)=={'single','msa'} for p in indexed.values())
    groups={(v['model'],v['seed']) for pair in indexed.values() for v in pair.values()}
    assert len(groups)==1,groups
    if a.reuse_main:
        assert set(indexed)==set(roster)
    archived={}
    roots=PRIOR/'tertiary408_raw_coordinate_replay_v1'
    for path in roots.glob('batch_*/coordinates.tsv') if a.reuse_main else ():
        seal=read(path.parent/'receipt.json')
        assert sha(path)==seal['output_sha']
        for row in rows(path):
            if row['condition'] in ('single_r4','msa_r4'):
                archived.setdefault(row['target'],{})[row['condition'][:-3]]=row
    assert not a.reuse_main or len(archived)==408
    us_protocol=read(PRIOR/'post408_tertiary_v1/protocol.json')
    assert sha(US)==us_protocol['inputs'][str(US)]
    a.out.mkdir()
    with gzip.open(a.out/'paired_scores.jsonl.gz','wt') as stream, ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=((t,roster[t],truth[t],indexed[t],archived.get(t,{})) for t in sorted(indexed))
        for result in pool.map(one,jobs,chunksize=2):
            stream.write(json.dumps(result,allow_nan=False)+'\n')
    seal=dict(status='PAIRED_SCORES_READY_FOR_INDEPENDENT_REPLAY',n=len(indexed),group=list(groups.pop()),
              source=str(source),source_sha256=sha(source),
              truth_receipt_sha256=sha(TRUTH/'receipt.json'),
              usalign_sha256=sha(US),reuse_main_native_usalign=a.reuse_main,
              script_sha256=sha(Path(__file__)),upstream_code_sha256=sha(Path(__file__).with_name('score_af2_extension_native_v1.py')),
              geometry_code_sha256=sha(native_geometry.__code__.co_filename),
              table_sha256=sha(a.out/'paired_scores.jsonl.gz'),
              structure_support='Native USalign is normalized to the raw experimental Structure_2; the separate query-mapped CA geometry uses the same positions across both predictions and no confidence threshold.',
              coverage='All inputs supplied are required on both sides. Full cohort completeness is checked separately by the registered-cell index.')
    (a.out/'receipt.json').write_text(json.dumps(seal,indent=2))
    print(json.dumps(seal))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--reuse-main',action='store_true')
    group.add_argument('--index',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=12)
    main(parser.parse_args())
