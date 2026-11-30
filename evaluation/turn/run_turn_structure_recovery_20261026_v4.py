#!/usr/bin/env python3
"""Label and compare existing experimental/predicted structures for beta-turn recovery.

CPU-only. It never invokes a structure predictor or reads sealed test labels for training.
The first pass is descriptive/post-hoc on the already evaluated 200-target cohort.
"""
# Vendor z[8] is BetaTurnLib18 prev_name metadata, not canonical classic beta-turn classification.
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def read_tsv(path):
    with open(path,newline='',encoding='utf-8') as f:return list(csv.DictReader(f,delimiter='\t'))


def write_tsv(path,rows,fields):
    with open(path,'x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',extrasaction='ignore');w.writeheader();w.writerows(rows)


def instrument_vendor(source, dest, dssp):
    text=Path(source).read_text(encoding='utf-8')
    old='def run_dssp(input_pdb_or_cif, dssp_executable="/usr/local/bin/mkdssp"): '
    if old not in text:
        old=old.rstrip()
    new=f'def run_dssp(input_pdb_or_cif, dssp_executable={str(dssp)!r}):'
    if old not in text:raise RuntimeError('Unexpected upstream run_dssp signature; refusing unreviewed patch')
    text=text.replace(old,new,1)
    needle="print(f'turn {nturns:4} {chain.id:4} {resnum1:4} {resnum4:4}    {seq:4} {dssp_string:4}    {minturn:5}  {prevname:13}    {minD:6.4f} {mintheta:7.2f} {CA1_CA4_distance:7.2f}    {omega2:7.2f} {phi2:7.2f} {psi2:7.2f}  {omega3:7.2f} {phi3:7.2f}  {psi3:7.2f} {omega4:7.2f}   {shortfilename}')"
    repl="label_seq_ids=','.join(str(datadict[chain][i+j]['label_key'][1]) if datadict[chain][i+j]['label_key'] else 'NA' for j in range(4))\n                print(f'turn {nturns:4} {chain.id:4} {resnum1:4} {resnum4:4}    {seq:4} {dssp_string:4}    {minturn:5}  {prevname:13}    {minD:6.4f} {mintheta:7.2f} {CA1_CA4_distance:7.2f}    {omega2:7.2f} {phi2:7.2f} {psi2:7.2f}  {omega3:7.2f} {phi3:7.2f}  {psi3:7.2f} {omega4:7.2f}   {shortfilename} {label_seq_ids}')"
    if needle not in text:raise RuntimeError('Unexpected upstream output statement; refusing unreviewed patch')
    text=text.replace(needle,repl,1)
    # Use coordinate-supported peptide continuity, not auth_seq_id integer increments.
    # Author numbering may contain insertion codes or gaps; real chain breaks must be excluded.
    continuity_patches=[
        ("curr_residue.id[1] == prev_residue.id[1]+1", "(prev_residue['C'] - curr_residue['N']) <= 2.0"),
        ("next_residue.id[1] == curr_residue.id[1]+1", "(curr_residue['C'] - next_residue['N']) <= 2.0"),
        ("curr_residue.id[1]==prev_residue.id[1]+1", "(prev_residue['C'] - curr_residue['N']) <= 2.0"),
    ]
    for old,new in continuity_patches:
        if text.count(old)!=1: raise RuntimeError(f"Unexpected peptide-continuity check ({old}); refusing unreviewed patch")
        text=text.replace(old,new,1)
    Path(dest).write_text(text,encoding='utf-8')
    return text


def structure_sequence_and_alignment(pdb, target_seq):
    from Bio.PDB import PDBParser, Polypeptide
    from Bio.Align import PairwiseAligner
    structure=PDBParser(QUIET=True).get_structure('s',str(pdb))
    aligner=PairwiseAligner();aligner.mode='global';aligner.match_score=2;aligner.mismatch_score=-3
    aligner.open_gap_score=-8;aligner.extend_gap_score=-0.5
    candidates=[]
    for chain in next(structure.get_models()):
        residues=[];seq=[]
        for residue in chain:
            if not Polypeptide.is_aa(residue,standard=False):continue
            aa=Polypeptide.protein_letters_3to1_extended.get(residue.resname.upper(),'X')
            if aa=='X':continue
            residues.append(residue);seq.append(aa)
        s=''.join(seq)
        if not s:continue
        als=aligner.align(target_seq,s)
        if len(als)==0:continue
        aln=als[0]
        # Multiple equally scoring alignments make residue-window identity ambiguous.
        ambiguous=len(als)>1 and abs(als[1].score-aln.score)<1e-9
        mapping={};matches=aligned=0
        for a,b in zip(*aln.indices):
            if a<0 or b<0:continue
            aligned+=1
            if target_seq[a]==s[b]:matches+=1;mapping[int(a)]=int(b)
        coverage=len(mapping)/max(1,len(target_seq));identity=matches/max(1,aligned)
        candidates.append((coverage,identity,float(aln.score),chain.id,residues,s,mapping,ambiguous))
    if not candidates: return None
    candidates.sort(key=lambda x:(x[0],x[1],x[2]),reverse=True)
    best=candidates[0]
    ties=[x for x in candidates if all(abs(x[i]-best[i])<1e-9 for i in range(3))]
    if len(ties)>1 or best[7] or best[0]<.8 or best[1]<.95:return {'status':'ambiguous_or_low_coverage','chains':len(candidates),'best_coverage':best[0],'best_identity':best[1]}
    return {'status':'ok','chain':best[3],'residues':best[4],'seq':best[5],'mapping':best[6],'coverage':best[0],'identity':best[1]}


def map_author_turn_rows(stdout, chainid, struct_result, target_id, source_kind, condition):
    calls=[];errors=[]
    # The author program emits fixed whitespace columns and the appended label_seq_ids
    # are the exact polymer positions from its own mmCIF scheme parser.
    for line in stdout.splitlines():
        z=line.split()
        if len(z)<21 or z[0]!='turn':continue
        ch=z[2]
        if ch!=chainid:continue
        ids=z[20].split(',')
        if len(ids)!=4 or any(x=='NA' for x in ids):errors.append(line);continue
        try: pos=[int(x)-1 for x in ids]
        except ValueError:errors.append(line);continue
        inverse={v:k for k,v in struct_result['mapping'].items()}
        if any(p not in inverse for p in pos):continue
        targetpos=[inverse[p] for p in pos]
        if targetpos!=list(range(targetpos[0],targetpos[0]+4)):continue
        calls.append({'target_id':target_id,'condition':condition,'structure_role':source_kind,
                      'window_start_0based':targetpos[0],'window_start_1based':targetpos[0]+1,
                      'window_seq':z[5],'dssp4':z[6],'turn18':z[7],
                      'previous_class':z[8],'metric_distance':z[9],'distance_angstrom':z[10],
                      'ca1_ca4_angstrom':z[11],'phi2':z[13],'psi2':z[14],
                      'phi3':z[16],'psi3':z[17],'chain_id':ch,'label_seq_ids':','.join(ids)})
    return calls,errors


def read_dssp_annotation(path):
    """Index the project's already-computed residue-level DSSP export by 1-based target position."""
    if not path or not Path(path).is_file(): return {}
    result={}
    for x in read_tsv(Path(path)):
        try: pos=int(x['seq_index'])
        except (KeyError,ValueError,TypeError): continue
        result[pos]={k:x.get(k,'') for k in ('seqres_aa','modeled','raw_dssp','q3','q5','q8','plddt')}
    return result


def label_one(job):
    source,tool,dssp,target_seq,target_id,role,condition,dssp_annotation=job
    from Bio.PDB import PDBParser
    try:
        mapping=structure_sequence_and_alignment(source,target_seq)
        if not mapping or mapping['status']!='ok':
            return {'target_id':target_id,'condition':condition,'role':role,'path':str(source),
                    'status':mapping['status'] if mapping else 'no_protein_chain','calls':[],'windows':[],
                    'mapping':mapping or {}}
        # Unique private CWD prevents the upstream tool's basename-derived *_dssp.cif
        # temporary output from colliding across reference and prediction structures.
        with tempfile.TemporaryDirectory(prefix='turn18_') as cwd:
            proc=subprocess.run([sys.executable,str(tool),str(source)],cwd=cwd,text=True,
                                capture_output=True,timeout=240)
        if proc.returncode:
            return {'target_id':target_id,'condition':condition,'role':role,'path':str(source),
                    'status':'tool_error','error':proc.stderr[-1200:],'calls':[],'windows':[],
                    'mapping':{k:v for k,v in mapping.items() if k not in ['residues','mapping']}}
        calls,parse_errors=map_author_turn_rows(proc.stdout,mapping['chain'],mapping,target_id,role,condition)
        # Create the full target-coordinate common window frame; author-library calls
        # mark positives. Unmapped/broken/missing-backbone windows remain unknown.
        from Bio.PDB.vectors import calc_dihedral
        residues=mapping['residues']; seq=mapping['seq']; tmap=mapping['mapping']
        inverse={v:k for k,v in tmap.items()}
        positive={x['window_start_0based']:x for x in calls}
        windows=[]
        for st in range(max(0,len(target_seq)-3)):
            inds=[tmap.get(k) for k in range(st,st+4)]
            row={'target_id':target_id,'condition':condition,'structure_role':role,
                 'window_start_0based':st,'window_start_1based':st+1,
                 'window_seq':target_seq[st:st+4],'label':'unknown','unknown_reason':'unmapped_or_gap',
                 'turn18':'','previous_class':'','distance_angstrom':'','ca1_ca4_angstrom':'',
                 'phi2':'','psi2':'','phi3':'','psi3':'','mapping_chain':mapping['chain'],
                 'identity':mapping['identity'],'coverage':mapping['coverage'],
                 'structure_residue_ids4':'',
                 'raw_dssp4':'','ss3_q3_4':'','ss5_q5_4':'','ss8_q8_4':'','modeled_mask4':'',
                 'plddt_mean4':'','omega_1_2':'','omega_2_3':'','omega_3_4':'','cis_bond_count':'',
                 'dssp_unknown_reason':'missing_dssp_annotation'}
            ann=[dssp_annotation.get(st+j+1) for j in range(4)]
            if all(ann) and ''.join(x.get('seqres_aa','') for x in ann)==target_seq[st:st+4]:
                row.update(raw_dssp4=''.join(x.get('raw_dssp','') for x in ann),
                           ss3_q3_4=''.join(x.get('q3','') for x in ann),
                           ss5_q5_4=''.join(x.get('q5','') for x in ann),
                           ss8_q8_4=''.join(x.get('q8','') for x in ann),
                           modeled_mask4=''.join('1' if str(x.get('modeled','')).lower() in ('true','1','yes') else '0' for x in ann),
                           dssp_unknown_reason='')
                try: row['plddt_mean4']=f"{sum(float(x['plddt']) for x in ann)/4:.6f}"
                except (ValueError,KeyError,TypeError): row['plddt_mean4']=''
            elif all(ann): row['dssp_unknown_reason']='dssp_sequence_mismatch'
            if all(i is not None for i in inds) and inds==list(range(inds[0],inds[0]+4)):
                rr=[residues[i] for i in inds]
                atom_missing=[any(not rr[j].has_id(a) for a in ('N','CA','C')) for j in range(4)]
                breaks=[]
                for j in range(3):
                    if rr[j].has_id('C') and rr[j+1].has_id('N'):
                        breaks.append(rr[j]['C']-rr[j+1]['N']>2.0)
                    else:breaks.append(True)
                if any(atom_missing):row['unknown_reason']='missing_backbone_atom'
                elif any(breaks):row['unknown_reason']='peptide_break_or_missing_atom'
                else:
                    row['label']='non_turn';row['unknown_reason']=''
                    row['structure_residue_ids4']=','.join(f"{mapping['chain']}:{res.id[1]}:{res.id[2].strip() or '-'}" for res in rr)
                    d=rr[0]['CA']-rr[3]['CA'];row['ca1_ca4_angstrom']=f'{d:.6f}'
                    from Bio.PDB.vectors import calc_dihedral
                    import math
                    try:
                        om=[]
                        for j in range(3):
                            om.append(math.degrees(calc_dihedral(rr[j]['CA'].get_vector(),rr[j]['C'].get_vector(),rr[j+1]['N'].get_vector(),rr[j+1]['CA'].get_vector())))
                        row.update(omega_1_2=f'{om[0]:.4f}',omega_2_3=f'{om[1]:.4f}',omega_3_4=f'{om[2]:.4f}',cis_bond_count=sum(abs(x)<=30.0 for x in om))
                        row['phi2']=f"{math.degrees(calc_dihedral(rr[0]['C'].get_vector(),rr[1]['N'].get_vector(),rr[1]['CA'].get_vector(),rr[1]['C'].get_vector())):.4f}"
                        row['psi2']=f"{math.degrees(calc_dihedral(rr[1]['N'].get_vector(),rr[1]['CA'].get_vector(),rr[1]['C'].get_vector(),rr[2]['N'].get_vector())):.4f}"
                        row['phi3']=f"{math.degrees(calc_dihedral(rr[1]['C'].get_vector(),rr[2]['N'].get_vector(),rr[2]['CA'].get_vector(),rr[2]['C'].get_vector())):.4f}"
                        row['psi3']=f"{math.degrees(calc_dihedral(rr[2]['N'].get_vector(),rr[2]['CA'].get_vector(),rr[2]['C'].get_vector(),rr[3]['N'].get_vector())):.4f}"
                    except Exception: row['dssp_unknown_reason']='geometry_dihedral_unavailable'
                    hit=positive.get(st)
                    if hit:
                        row.update(label='turn',turn18=hit['turn18'],previous_class=hit['previous_class'],
                                   distance_angstrom=hit['distance_angstrom'],ca1_ca4_angstrom=hit['ca1_ca4_angstrom'],
                                   phi2=hit['phi2'],psi2=hit['psi2'],phi3=hit['phi3'],psi3=hit['psi3'])
                        if hit['window_seq']!=target_seq[st:st+4]:
                            row.update(label='unknown',unknown_reason='author_window_sequence_mismatch')
            windows.append(row)
        return {'target_id':target_id,'condition':condition,'role':role,'path':str(source),
                'status':'ok' if not parse_errors else 'partial_call_mapping','calls':calls,'windows':windows,
                'mapping':{'chain':mapping['chain'],'identity':mapping['identity'],'coverage':mapping['coverage'],
                           'target_length':len(target_seq),'structure_length':len(seq)},
                'unmapped_author_call_count':len(parse_errors)}
    except Exception as e:
        return {'target_id':target_id,'condition':condition,'role':role,'path':str(source),
                'status':'error','error':repr(e),'traceback':traceback.format_exc(limit=2),
                'calls':[],'windows':[],'mapping':{}}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ['project-root','out','source-manifest','source-dssp-manifest','prediction-manifest','vendor-script','dssp-executable']:
        ap.add_argument('--'+name,required=True,type=Path)
    ap.add_argument('--prediction-dssp-manifest',type=Path,default=None)
    ap.add_argument('--condition',required=True)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--limit',type=int,default=200)
    ap.add_argument('--source-window-cache',type=Path,default=None,
                    help='Reuse a prior experimental-structure turn_windows.tsv; legacy classic_type is accepted only as vendor prev_name after semantic audit.')
    ap.add_argument('--previous-class-semantic-audit',type=Path,required=True,
                    help='Passed receipt proving the legacy classic_type column stores vendor prev_name metadata, not canonical beta-turn labels.')
    a=ap.parse_args();root=a.project_root.resolve();out=a.out.resolve()
    audit=json.loads(a.previous_class_semantic_audit.read_text())
    if audit.get('passed') is not True or audit.get('counts',{}).get('canonical_classification_provided') is not False:
        raise RuntimeError('Previous-class semantic audit gate failed; refusing to interpret legacy cache columns')
    assert root in out.parents and 1<=a.workers<=8
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use a fresh output directory')
    out.mkdir(parents=True,exist_ok=True)
    source_rows=read_tsv(a.source_manifest); dssp_rows=read_tsv(a.source_dssp_manifest); pred_rows=read_tsv(a.prediction_manifest)
    source_by={x['entry_id']:x['structure_file'] for x in source_rows}
    dssp_by={x['target_id']:x['output_file'] for x in dssp_rows if x.get('status')=='ok'}
    pred_dssp_by={}
    if a.prediction_dssp_manifest is not None:
        pred_dssp_by={x['target_id']:x['output_file'] for x in read_tsv(a.prediction_dssp_manifest) if x.get('status')=='ok'}
    pred_by={x['target_id']:x['predicted_file'] for x in pred_rows if x.get('status')=='ok'}
    targets=sorted(set(source_by)&set(dssp_by)&set(pred_by))[:a.limit]
    if not targets:raise RuntimeError('No intersecting targets in frozen manifests')
    # Lock label sequence from the already validated experimental DSSP table.
    seqs={}
    for tid in targets:
        rows=read_tsv(dssp_by[tid]);seqs[tid]=''.join(x['seqres_aa'] for x in rows)
        if not seqs[tid] or any(x not in 'ACDEFGHIKLMNPQRSTVWYX' for x in seqs[tid]):
            raise RuntimeError('Invalid DSSP target sequence '+tid)
    runtime=out/'Identify_18_BetaTurn_Types_instrumented.py'
    text=instrument_vendor(a.vendor_script,runtime,a.dssp_executable.resolve())
    jobs=[]
    for tid in targets:
        src_ann=read_dssp_annotation(dssp_by[tid])
        if a.source_window_cache is None:
            jobs.append((Path(source_by[tid]),runtime,a.dssp_executable.resolve(),seqs[tid],tid,'experimental',a.condition,src_ann))
        pred_ann=read_dssp_annotation(pred_dssp_by.get(tid,'')) if pred_dssp_by else {}
        jobs.append((Path(pred_by[tid]),runtime,a.dssp_executable.resolve(),seqs[tid],tid,'predicted',a.condition,pred_ann))
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for result in ex.map(label_one,jobs):results.append(result)
    structure_rows=[];window_rows=[];calls=[];errors=[]
    if a.source_window_cache is not None:
        cache=Path(a.source_window_cache).resolve()
        if not cache.is_file():raise FileNotFoundError(cache)
        cached_windows=read_tsv(cache)
        for row in cached_windows:
            if 'previous_class' not in row and 'classic_type' in row:
                row['previous_class']=row.pop('classic_type')
            if 'previous_class' not in row:
                raise RuntimeError('Reference cache lacks semantically audited previous_class field')
        expected_targets=set(targets)
        ref_rows=[x for x in cached_windows if x['structure_role']=='experimental' and x['target_id'] in expected_targets]
        present={x['target_id'] for x in ref_rows}
        if present!=expected_targets:raise RuntimeError('Reference window cache target mismatch')
        # A cached reference label is condition-independent, but every emitted
        # comparison row must carry the condition currently being evaluated.
        window_rows.extend([{**x, 'condition': a.condition} for x in ref_rows])
        cache_root=cache.parent
        cached_calls=cache_root/'turn_calls.tsv'
        if cached_calls.exists():calls.extend({**x, 'condition': a.condition} for x in read_tsv(cached_calls) if x['structure_role']=='experimental' and x['target_id'] in expected_targets)
        cached_status=cache_root/'structure_status.tsv'
        if cached_status.exists():
            for x in read_tsv(cached_status):
                if x['structure_role']=='experimental' and x['target_id'] in expected_targets:
                    structure_rows.append({**x,'condition':a.condition,'reused_from_cache':str(cache_root)})
    for r in results:
        structure_rows.append({'target_id':r['target_id'],'condition':r['condition'],'structure_role':r['role'],
                               'structure_file':r['path'],'status':r['status'],
                               'chain':r.get('mapping',{}).get('chain',''),
                               'sequence_identity':r.get('mapping',{}).get('identity',''),
                               'sequence_coverage':r.get('mapping',{}).get('coverage',''),
                               'target_length':r.get('mapping',{}).get('target_length',''),
                               'structure_length':r.get('mapping',{}).get('structure_length',''),
                               'turn_calls':len(r['calls']),'unmapped_author_calls':r.get('unmapped_author_call_count',0),
                               'error':r.get('error','')})
        calls.extend(r['calls']);window_rows.extend(r['windows'])
        if r['status']!='ok':errors.append({'target_id':r['target_id'],'role':r['role'],'condition':r['condition'],
                                            'status':r['status'],'error':r.get('error','')})
    # Pair by exact target/window sequence; retain only windows valid in both structures.
    grouped=defaultdict(dict)
    for x in window_rows:
        # TSV cache rows are strings while freshly generated rows are typed;
        # normalize indices so cached experimental labels pair with new predictions.
        start=str(int(x['window_start_0based']))
        grouped[(x['target_id'],start,x['window_seq'])][x['structure_role']]=x
    paired=[]
    for key,parts in grouped.items():
        if set(parts)=={'experimental','predicted'}:
            x,y=parts['experimental'],parts['predicted']
            paired.append({'target_id':key[0],'condition':a.condition,'window_start_1based':int(key[1])+1,
                           'window_seq':key[2],'experimental_label':x['label'],'predicted_label':y['label'],
                           'experimental_turn18':x['turn18'],'predicted_turn18':y['turn18'],
                           'experimental_previous_class':x['previous_class'],'predicted_previous_class':y['previous_class'],
                           'common_valid':x['label']!='unknown' and y['label']!='unknown',
                           'experimental_unknown_reason':x['unknown_reason'],'predicted_unknown_reason':y['unknown_reason'],
                           'experimental_distance':x['ca1_ca4_angstrom'],'predicted_distance':y['ca1_ca4_angstrom']})
    # Minimal denominator summary; no family bootstrap until independent family IDs are joined and validated.
    summary={'created_at_utc':datetime.now(timezone.utc).isoformat(),'cohort':'existing temporal_model_complete post-200 cohort; retrospective post-hoc endpoint',
             'condition':a.condition,'target_count':len(targets),'structures_expected':len(targets)*2,'structures_processed_this_run':len(jobs),
             'structures_ok':sum(x['status']=='ok' for x in structure_rows),
             'structures_error_or_mapping_failure':sum(x['status']!='ok' for x in structure_rows),
             'turn_call_rows':len(calls),'window_rows':len(window_rows),'paired_window_rows':len(paired),
             'paired_common_valid_windows':sum(x['common_valid'] for x in paired),'error_rows':len(errors),
             'family_bootstrap':'not run: family IDs not yet joined and independently validated',
             'interpretation':'retrospective structure-derived turn recovery; not sequence-only prediction or an unopened independent test'}
    structure_fields=list(dict.fromkeys(k for x in structure_rows for k in x))
    write_tsv(out/'structure_status.tsv',structure_rows,structure_fields)
    write_tsv(out/'turn_calls.tsv',calls,['target_id','condition','structure_role','window_start_0based','window_start_1based','window_seq','dssp4','turn18','previous_class','metric_distance','distance_angstrom','ca1_ca4_angstrom','phi2','psi2','phi3','psi3','chain_id','label_seq_ids'])
    window_fields=list(dict.fromkeys(k for x in window_rows for k in x))
    write_tsv(out/'turn_windows.tsv',window_rows,window_fields if window_fields else ['target_id'])
    write_tsv(out/'paired_window_recovery.tsv',paired,list(paired[0]) if paired else ['target_id'])
    write_tsv(out/'errors.tsv',errors,['target_id','role','condition','status','error'])
    inputs=[a.source_manifest,a.source_dssp_manifest,a.prediction_manifest,a.vendor_script,a.dssp_executable]
    if a.prediction_dssp_manifest is not None: inputs.append(a.prediction_dssp_manifest)
    if a.source_window_cache is not None:inputs.append(a.source_window_cache)
    receipt={'status':'PILOT_COMPLETE' if not errors else 'PILOT_COMPLETE_WITH_ERRORS','parameters':vars(a)|{'project_root':str(root),'out':str(out)},
             'runner_script':str(Path(__file__).resolve()),'runner_script_sha256':sha(Path(__file__).resolve()),
             'python':sys.version,'biopython':__import__('Bio').__version__,'mkdssp_version':subprocess.run([str(a.dssp_executable),'--version'],capture_output=True,text=True).stdout.strip(),
             'upstream_vendor_sha256':sha(a.vendor_script),'instrumented_runtime_sha256':sha(runtime),
             'dssp_executable_sha256':sha(a.dssp_executable),'input_sha256':{str(Path(p).resolve()):sha(p) for p in inputs},
             'output_sha256':{p.name:sha(p) for p in out.iterdir() if p.is_file()},'summary':summary,
             'family_bootstrap_authorized':False,'independent_validation_pending':True}
    with (out/'pilot_summary.json').open('x') as f:json.dump(summary,f,indent=2)
    receipt['output_sha256']['pilot_summary.json']=sha(out/'pilot_summary.json')
    with (out/'run_receipt.json').open('x') as f:json.dump(receipt,f,ensure_ascii=False,indent=2,default=str)
    if not errors:(out/'.pilot.done').write_text('All requested structures processed; independent validation pending.\n')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
