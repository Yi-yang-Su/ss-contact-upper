"""Recover native ranked and thresholded contacts on the primary CATH408 pair."""
from pathlib import Path
import argparse,csv,gzip,json,math,os,sys,time,traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from Bio.PDB import PDBParser
from single_added_gpu import B,P,sha,rows,save,utc
R=Path('./research');H=R/'homologous_structure_ceiling';sys.path.insert(0,str(R/'src'));sys.path.insert(0,str(H))
from ss_upper_limit import phase5 as p5
from run_experiment import _average_precision
def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(np.integer,int)):return int(x)
    if isinstance(x,(np.floating,float)):return float(x) if math.isfinite(x) else None
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(z) for z in x]
    return x
def target(job):
    row,truth,coords,base,check=job;t=row['target_id'];seq=row['sequence'];nc=len(seq)
    ch=list(PDBParser(QUIET=True).get_structure('s',truth)[0]);assert len(ch)==1
    T=p5._extract_truth_contact_coordinates(Path(truth),ch[0].id,ch[0].id)
    X={};confidence={}
    for m,p in coords.items():
        c=list(PDBParser(QUIET=True).get_structure('p',p)[0]);assert len(c)==1
        X[m]=p5._extract_predicted_contact_coordinates(Path(p),None)
        confidence[m]={r.id[1]:float(r['CA'].bfactor) for r in c[0] if 'CA' in r}
    cache={};out=[]
    for thr in (0,50,70,80,90):
        natural={m:{i for i in base[m] if i in T and i in X[m] and confidence[m].get(i,-1)>=thr} for m in coords}
        common=set.intersection(*natural.values())
        for m in coords:
            for mask,pos in [('native',natural[m]),('paired_common',common)]:
                ids=tuple(sorted(pos));ck=(m,ids)
                if ck not in cache:
                    cc=[]
                    if len(ids)>=2:
                        idx=np.asarray(ids,dtype=int);y=np.asarray([T[i] for i in ids],dtype=np.float32);z=np.asarray([X[m][i] for i in ids],dtype=np.float32)
                        ii,jj=np.triu_indices(len(idx),1);sep=idx[jj]-idx[ii];yd=np.linalg.norm(y[ii]-y[jj],axis=1);zd=np.linalg.norm(z[ii]-z[jj],axis=1)
                        for cutoff in [8,6,10,12]:
                            met=p5.compute_contact_metrics(seq_indices=idx,truth_coords=y,pred_coords=z,sequence_length=nc,distance_cutoff=float(cutoff),min_sequence_separation=6)
                            ap={}
                            for group,ok in [('all',sep>=6),('short',(sep>=6)&(sep<12)),('medium',(sep>=12)&(sep<24)),('long',sep>=24)]:
                                ap[group]=_average_precision((yd[ok]<=cutoff).tolist(),zd[ok])
                            cc.append(clean(dict(cutoff=cutoff,phase5=met,complete_rank_ap=ap)))
                    cache[ck]=cc
                metrics=cache[ck]
                if check and thr==0 and m=='single' and mask=='native':
                    official=check
                    for k in ['candidate_pair_count','true_contact_count','predicted_contact_count','shared_contact_count']:
                        assert metrics and metrics[0]['phase5'][k]==int(official['contact_'+k]),(t,k,metrics[0]['phase5'][k],official['contact_'+k])
                out.append(dict(target_id=t,family_id=row['family_id'],model=m,mask=mask,threshold=thr,valid_positions=ids,metrics=metrics))
    return out
def main(sub,A):
    A.mkdir();original=sub=='original200'
    r4=B/'msa_original200_r4_attempt001';labs=B/'turn_original200_newmsa_v1'
    if original:
        while not (labs/'receipt.json').exists():
            if (labs/'failure.json').exists():raise RuntimeError('missing original200 labelling')
            time.sleep(45)
    roster={r['target_id']:r for r in rows(B/'frozen/parent/family_roster.tsv') if (r['original_200']=='1')==original}
    masksrc=P/'statistics_full408_460_v1/residue_predictions_truth_masks.tsv'
    data=defaultdict(lambda:defaultdict(dict))
    for r in rows(masksrc):
        if r['target_id'] in roster:data[r['target_id']][r['condition']][int(r['seq_index'])]=r
    inv={(r['target_id'],r['condition']):r for r in rows(B/'post_inventory_v1/post_inputs.tsv')}
    oldms={r['target_id']:r for r in json.loads((r4/'outputs.json').read_text())} if original else {}
    ref=H/'model_runs/temporal_model_complete/unmasked_evaluation/summary/target_level_metrics_unmasked.tsv'
    official={r['target_id']:r for r in rows(ref) if r['condition']=='single_r4'}
    jobs=[];links=[]
    for t,row in sorted(roster.items()):
        coords={};mask={}
        for m,k in [('single','af2_single_r4_t0'),('msa','af2_local_msa_r4_t0')]:
            z=data[t][m]
            if original and m=='msa':
                coords[m]=oldms[t]['coords'];new=rows(labs/'per_structure'/t/'labels.tsv')
                mask[m]={int(a['seq_index']) for a in new if a['modeled']=='1' and z[int(a['seq_index'])]['truth_q8'] in ['H','G','I','E','B','T','S','C']};digest=oldms[t]['coord_sha256']
            else:
                coords[m]=inv[t,k]['prediction'];mask[m]={i for i,x in z.items() if x['valid']=='1'};digest=inv[t,k]['prediction_sha256']
            assert sha(Path(coords[m]))==digest
            links.append(dict(target_id=t,role=m,coords=coords[m],sha256=digest))
        truth=row['normalized_truth_pdb'];links.append(dict(target_id=t,role='truth',coords=truth,sha256=sha(Path(truth))))
        jobs.append((row,truth,coords,mask,official.get(t) if original else None))
    save(A/'sources.json',links);save(A/'protocol.json',dict(scope=sub,labels_sha256=sha(masksrc),p5_sha256=sha(Path(p5.__file__)),ap_source_sha256=sha(H/'run_experiment.py'),distance=[8,6,10,12],separation='all/short/medium/long',native_source_mask='q5-equivalent modeled valid positions, then coordinate intersection and pLDDT selection',confidence_cutoffs=[0,50,70,80,90],top_k='phase5 exact ranking implementation',subfield='range_metrics',coverage='empty metrics means fewer than two shared coordinates',script=sha(Path(__file__))))
    n=0
    with gzip.open(A/'scores.jsonl.gz','wt') as f,ProcessPoolExecutor(max_workers=6) as pool:
        for values in pool.map(target,jobs):
            for x in values:f.write(json.dumps(x,allow_nan=False)+'\n');n+=1
    assert n==len(jobs)*20
    save(A/'receipt.json',dict(targets=len(jobs),mask_threshold_model_rows=n,scores_sha256=sha(A/'scores.jsonl.gz'),state='COORDINATE_CONTACT_SCORES_READY_FOR_INDEPENDENT_CHECK'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('subset',choices=['added208','original200']);a=p.parse_args();A=B/('contacts_r4_'+a.subset+'_v1')
    try:main(a.subset,A)
    except BaseException:save(A/'failure.json',dict(utc=utc(),error=traceback.format_exc()));raise

