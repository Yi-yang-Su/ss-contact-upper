"""Recover native and three-model common-position contact AP across the 13 historical workspaces."""
import csv,gzip,hashlib,json,math,sys,tomllib,traceback,os
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
R=Path('./research');B=Path(__file__).resolve().parents[1];D=B/'crossbench_contact_ap_v2'
sys.path.insert(0,str(R/'src'))
from ss_upper_limit import phase5 as p5
from ss_upper_limit.paths import build_paths
WS='main_run ready_run casp13_run casp13_full_run casp14_run casp14_full_run casp15_run casp16_run caths35_run cb513_run cb513_unique_run pdb_timesplit_nr25_run ts115_run'.split()
@lru_cache(16000)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for data in iter(lambda:f.read(1<<20),b''):h.update(data)
    return h.hexdigest()
def emit(f,d):f.write(json.dumps(d,separators=(',',':'),allow_nan=False)+'\n')
def tbl(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def bundle(ws,model):
    root=(R if ws=='main_run' else R/'ready_run' if ws=='ready_run' else R/'benchmarks'/ws) if model=='single_sequence' else R/('msa_runs' if model=='msa' else 'esmfold_runs')/ws
    p=build_paths(root);cfg=tomllib.loads((root/'config.toml').read_text())
    tx=pd.read_csv(p.nonredundant_tsv,sep='\t',dtype={'target_id':str,'entry_id':str})
    base={str(x['target_id']):x for x in tx.to_dict('records')}
    natives=tbl(p.reports/'contact/pairwise_metrics.tsv')
    truths=p5._resolve_truth_structure_map(p,tx)
    preds=p5._resolve_prediction_structure_map(p)
    files=[p.nonredundant_tsv,root/'config.toml',p.reports/'contact/pairwise_metrics.tsv',p.reports/'contact/metrics.json',p.prediction_manifest_tsv,p.pdb_manifest_tsv]
    assert len(natives)==len({x['target_id'] for x in natives})
    return dict(path=p,meta=base,native={x['target_id']:x for x in natives},truths=truths,preds=preds,mask=cfg['evaluation'],chain=None if cfg['phase2'].get('prediction_chain_id','first')=='first' else cfg['phase2']['prediction_chain_id'],files={str(f):sha(f) for f in files if f.is_file()})
def load_model(b,t):
    row=b['meta'][t];p=b['path'];paths=[b['truths'][t],b['preds'][t],p.dssp_pdb/(t+'.tsv'),p.dssp_af2/(t+'.tsv')]
    td=p5._load_dssp_table(p.dssp_pdb,t);pd_=p5._load_dssp_table(p.dssp_af2,t)
    a=p5.build_masked_alignment(td,pd_,label_column='q5',use_plddt_mask=b['mask'].get('use_plddt_mask',True),plddt_threshold=b['mask'].get('plddt_threshold',50.))
    truth=p5._extract_truth_contact_coordinates(paths[0],row.get('asym_id'),p5._normalize_chain_id(row.get('auth_asym_id')))
    pred=p5._extract_predicted_contact_coordinates(paths[1],b['chain'])
    pos=[int(i) for i in a.loc[a['valid'],'seq_index'] if int(i) in truth and int(i) in pred]
    assert len(pos)==len(set(pos))
    return dict(truth=truth,pred=pred,pos=pos,seq=str(row['sequence']),files=[[str(f),sha(f)] for f in paths])
def score(x,pos,official=None):
    asarr=lambda key:np.asarray([x[key][i] for i in pos],dtype=np.float32).reshape(-1,3)
    tc,pc=asarr('truth'),asarr('pred');idx=np.asarray(pos,dtype=int)
    i,j=np.triu_indices(len(pos),1);sep=np.abs(idx[j]-idx[i]);td=np.linalg.norm(tc[i]-tc[j],axis=1);pd_=np.linalg.norm(pc[i]-pc[j],axis=1)
    out={}
    for section,mask in [('all',sep>=6),('short',(sep>=6)&(sep<12)),('medium',(sep>=12)&(sep<24)),('long',sep>=24)]:
        truth=td[mask]<=8;distance=pd_[mask];pred=distance<=8;rank=np.argsort(distance,kind='mergesort')
        n=len(truth);t=int(truth.sum());p=int(pred.sum());tp=int((pred&truth).sum());y=truth[rank]
        ap=float((np.cumsum(y)*y/np.arange(1,n+1)).sum()/t) if t else None
        data=dict(pairs=n,true=t,pred=p,tp=tp,ap=ap)
        if section=='all' and official:
            for key,col in [('pairs','candidate_pair_count'),('true','true_contact_count'),('pred','predicted_contact_count'),('tp','shared_contact_count')]:
                if data[key]!=int(official[col]):raise ValueError((col,data[key],official[col]))
        out[section]=data
    return out
def work(ws):
    dest=D/ws;dest.mkdir()
    bs={};problems={}
    for m in ('msa','single_sequence','esmfold'):
        try:bs[m]=bundle(ws,m)
        except Exception as e:problems[m]=repr(e)
    nativekeys=set().union(*(set(b['native']) for b in bs.values()))
    (dest/'source_freeze.json').write_text(json.dumps(dict(inputs={k:b['files'] for k,b in bs.items()},config={k:[b['mask'],b['chain']] for k,b in bs.items()},source_prepare_errors=problems),indent=2))
    count=0;errors=0;common=0
    with gzip.open(dest/'targets.jsonl.gz','wt') as f:
        for t in sorted(nativekeys):
            xs={};result={};err={}
            for m,b in bs.items():
                if t not in b['native']:continue
                try:
                    x=load_model(b,t);native=score(x,x['pos'],b['native'][t])
                    result[m]=dict(seq_sha256=hashlib.sha256(x['seq'].encode()).hexdigest(),sources=x['files'],positions=x['pos'],native=native)
                    xs[m]=x;count+=1
                except Exception as e:err[m]=repr(e);errors+=1
            cpos=[]
            if len(xs)==3:
                try:
                    assert len({x['seq'] for x in xs.values()})==1,'sequence mismatch'
                    cpos=sorted(set.intersection(*(set(x['pos']) for x in xs.values())))
                    arr=[np.asarray([x['truth'][i] for i in cpos]) for x in xs.values()]
                    assert all(np.array_equal(arr[0],z) for z in arr[1:]),'truth coordinate mismatch'
                    for m,x in xs.items():result[m]['common']=score(x,cpos)
                    common+=1
                except Exception as e:err['common']=repr(e);errors+=1
            emit(f,dict(target_id=t,models=result,common_positions=cpos,errors=err))
    rec=dict(workspace=ws,expected_native_rows={m:len(b['native']) for m,b in bs.items()},unified_unique_targets=len(nativekeys),matched_native_cells=count,common_evaluated_targets=common,errors=errors,prepare_errors=problems,output_sha256=sha(dest/'targets.jsonl.gz'))
    (dest/'receipt.json').write_text(json.dumps(rec,indent=2));return rec
def main():
    D.mkdir()
    (D/'protocol.json').write_text(json.dumps(dict(native_sha256=sha(Path(p5.__file__)),reference_ap_implementation=sha(R/'homologous_structure_ceiling/run_experiment.py'),script_sha256=sha(Path(__file__)),workspaces=WS,AP='mean precision at true hits; stable ascending predicted distance; no truth positives NA',mask='use actual config; cross-check all four native integer totals per target; intersection by identical sequence and experimental coordinates',samples='historically evaluated targets. Source failures are recorded per target or workspace.'),indent=2))
    smoke=work("casp13_run")
    if smoke["matched_native_cells"]==0:raise RuntimeError(smoke)
    recv=[smoke]
    with ProcessPoolExecutor(max_workers=5) as pool:
        fs={pool.submit(work,w):w for w in WS if w!="casp13_run"}
        for f in as_completed(fs):
            try:recv.append(f.result())
            except Exception as e:recv.append(dict(workspace=fs[f],failed=repr(e)))
            (D/'progress.json').write_text(json.dumps(recv,indent=2))
    (D/'final.json').write_text(json.dumps(recv,indent=2))
if __name__=='__main__':main()

