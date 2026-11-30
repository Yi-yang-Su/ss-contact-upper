"""Score r4 source-native and pair-common residue masks at the five manuscript thresholds."""
from pathlib import Path
import argparse,csv,math,hashlib,json,sys,time,traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from Bio.PDB import PDBParser
from single_added_gpu import B,P,sha,rows,save,utc
R=Path('./research');sys.path.insert(0,str(R/'src'))
from ss_upper_limit import secondary_metrics as sm,sov,constants as st
from ss_upper_limit.phase5 import _contiguous_valid_chunks
def num(v):return float(v) if np.isfinite(v) else None
def target(job):
    t,fam,seq,truth,pred,coords,masks=job;local=[]
    pp={}
    for m,p in coords.items():
        chains=list(PDBParser(QUIET=True).get_structure(t,p)[0]);assert len(chains)==1
        ch=chains[0];ca={r.id[1]:float(r['CA'].bfactor) for r in ch if 'CA' in r and r.id[0]==' '};assert set(ca)==set(range(1,len(seq)+1))
        pp[m]=np.asarray([ca[i] for i in range(1,len(seq)+1)])
    for thr in (0,50,70,80,90):
        native={m:np.asarray(v,dtype=bool)&(pp[m]>=thr) for m,v in masks.items()}
        common=native['msa']&native['single']
        for m in ('msa','single'):
            for mask_name,mask in [('native',native[m]),('paired_common',common)]:
                pos=np.flatnonzero(mask);chunks=_contiguous_valid_chunks(mask.tolist())
                for scheme,mapping in [('q3',st.Q8_TO_Q3),('q5',st.Q8_TO_Q5),('q8',{k:k for k in st.Q8_STATES})]:
                    classes=st.STATE_SETS[scheme];ci={k:i for i,k in enumerate(classes)}
                    y=[mapping.get(v,'') for v in truth];p=[mapping.get(v,'') for v in pred[m]];mx=np.zeros((len(classes),len(classes)),dtype=int)
                    for i in pos:mx[ci[y[i]],ci[p[i]]]+=1
                    a,b=mx.sum(axis=1),mx.sum(axis=0);n=int(mx.sum());diag=mx.diagonal();correct=int(diag.sum());support=(a+b)>0
                    denom=math.sqrt(max(0.,float(n*n-b@b)*float(n*n-a@a)))
                    mcc=(correct*n-float(a@b))/denom if denom else None
                    f1=float((2.*diag[support]/(a+b)[support]).mean()) if support.any() else None
                    sovnum=sovden=0.
                    for i,j in chunks:
                        z=sov.compute_sov99(y[i:j],p[i:j],classes);sovnum+=z['numerator_total'];sovden+=z['denominator_total']
                    frame=pd.DataFrame(mx,index=classes,columns=classes)
                    qinf=num(sm.information_index_from_confusion(frame)['information_index'])
                    qseg=num(sm.qseg_score(y,p,mask.tolist(),classes)['qseg'])
                    local.append(dict(target_id=t,family_id=fam,model=m,threshold=thr,mask=mask_name,scheme=scheme,n=n,correct=correct,exact=correct/n if n else None,macro_f1_supported_union=f1,mcc_multiclass=mcc,qinf=qinf,qseg=qseg,sov99=(sovnum/sovden if sovden else None),sov_num=sovnum,sov_den=sovden,confusion=mx.tolist(),state_order=classes,valid_runs_zero_based_half_open=chunks))
    return local
def main(sub,A):
    A.mkdir()
    original=sub=='original200';r4=B/'original200_r4_recovery_v1';labs=B/'turn_original200_newmsa_v2'
    if original:
        while not (labs/'receipt.json').exists():
            if (labs/'failure.json').exists():raise RuntimeError('DSSP unavailable')
            time.sleep(45)
    native=P/'statistics_full408_460_v1/residue_predictions_truth_masks.tsv'
    norm={r['target_id']:r for r in rows(B/'frozen/parent/family_roster.tsv') if (r['original_200']=='1')==original}
    expected={r['target_id']:r for r in rows(P/'statistics_full408_460_v1/family_scores.tsv')}
    grouped=defaultdict(lambda:defaultdict(list))
    for r in rows(native):
        if r['target_id'] in norm:grouped[r['target_id']][r['condition']].append(r)
    inv={(r['target_id'],r['condition']):r for r in rows(B/'post_inventory_v1/post_inputs.tsv')}
    active={x['target_id']:x for x in json.loads((r4/'outputs.json').read_text())} if original else {}
    jobs=[]
    for t,r in sorted(norm.items()):
        seq=r['sequence'];truth=None;pred={};masks={};coords={}
        for m,cond in [('single','af2_single_r4_t0'),('msa','af2_local_msa_r4_t0')]:
            z=sorted(grouped[t][m],key=lambda z:int(z['seq_index']));assert ''.join(x['aa'] for x in z)==seq
            yz=[x['truth_q8'] for x in z]
            if truth is None:truth=yz
            assert yz==truth
            if original and m=='msa':
                new=rows(labs/'per_structure'/t/'labels.tsv');assert ''.join(x['aa'] for x in new)==seq
                pred[m]=[x['q8'] for x in new];masks[m]=[y in st.Q8_STATES and p in st.Q8_STATES for y,p in zip(truth,pred[m])];coords[m]=active[t]['coords']
            else:
                pred[m]=[x['prediction_q8'] for x in z];masks[m]=[x['valid']=='1' for x in z]
                coords[m]=inv[t,cond]['prediction'];assert sha(Path(coords[m]))==inv[t,cond]['prediction_sha256']
        jobs.append((t,r['family_id'],seq,truth,pred,coords,masks))
    save(A/'protocol.json',dict(subset=sub,source_labels=str(native),source_hash=sha(native),scheme_implementation={str(Path(x.__file__)):sha(Path(x.__file__)) for x in (st,sm,sov)},thresholds=[0,50,70,80,90],mask='model native or intersection of same two models, preserve actual residue gaps',confidence='predicted residue CA B factor',expected=len(jobs),scoring_script=sha(Path(__file__))))
    import gzip
    n=0
    with gzip.open(A/'per_target_metrics.jsonl.gz','wt') as f,ProcessPoolExecutor(max_workers=6) as ex:
        for results in ex.map(target,jobs):
            for x in results:
                m=x['model']
                if x['threshold']==0 and x['mask']=='native' and (not original or m=='single') and x['scheme'] in ('q3','q8'):
                    ref=expected[x['target_id']]
                    assert x['correct']==int(ref[m+'_'+x['scheme']+'_correct']) and x['n']==int(ref[m+'_valid']),(x['target_id'],m,x['scheme'])
                f.write(json.dumps(x,allow_nan=False)+'\n');n+=1
    assert n==len(jobs)*60
    save(A/'receipt.json',dict(targets=len(jobs),rows=n,row_sha256=sha(A/'per_target_metrics.jsonl.gz'),state='NATIVE_Q3_Q8_COUNT_REGRESSION_PASSED_OTHER_ENDPOINTS_PENDING_VALIDATION'))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('subset',choices=['original200','added208']);a=parser.parse_args();A=B/('secondary_r4_'+a.subset+'_v2')
    try:main(a.subset,A)
    except BaseException:save(A/'failure.json',dict(error=traceback.format_exc(),utc=utc()));raise

