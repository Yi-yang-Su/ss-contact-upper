"""Operational-family bootstrap, complete three-seed summaries and Holm families."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np

ROUND=Path(__file__).resolve().parents[1]
CONTRACT=ROUND/'extension_statistics_contract_v1/contract.json'
BASELINE='af2_model1'
DETECT='turn_exact_start_detection_recall'
TYPED='turn_exact_start_subtype_recall'

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def write(path,records):
    with path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),delimiter='\t')
        writer.writeheader()
        writer.writerows(records)

def pvalue(observed,samples):
    excess=np.count_nonzero(np.abs(samples-observed)>=abs(observed))
    return (int(excess)+1)/(len(samples)+1)

def holm(results,family_size):
    defined=sorted((x for x in results if x['p_raw'] is not None),key=lambda x:x['p_raw'])
    assert len(results)==family_size
    prev=0.0
    for i,row in enumerate(defined):
        prev=min(1.,max(prev,(family_size-i)*row['p_raw']))
        row['p_holm']=prev

class Draws:
    def __init__(self,directory,plan):
        self.root=directory
        self.root.mkdir()
        self.n=plan['bootstrap']['draws']
        self.seed=plan['bootstrap']['seed']
        self.table=[]

    def get(self,ids):
        key=hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()
        p=self.root/(key+'.npz')
        if p.is_file():
            with np.load(p,allow_pickle=False) as f:
                assert list(f['operational_ids'])==ids
                return f['indices'],key
        draw=np.random.default_rng(self.seed).integers(0,len(ids),size=(self.n,len(ids)),dtype=np.int32)
        np.savez_compressed(p,indices=draw,operational_ids=np.asarray(ids))
        self.table.append(dict(key=key,h_groups=len(ids),path=str(p),sha256=sha(p)))
        return draw,key

def summarize(effect,draws,primary):
    ids=sorted(effect)
    if not ids:
        return dict(estimate=None,lo95=None,hi95=None,n=0,draw_key=None,p_raw=None)
    selected,key=draws.get(ids)
    values=np.array([effect[h] for h in ids])
    means=values[selected].mean(axis=1)
    center=float(values.mean())
    lo,hi=np.quantile(means,[.025,.975]).tolist()
    return dict(estimate=center,lo95=lo,hi95=hi,n=len(ids),draw_key=key,p_raw=pvalue(center,means) if primary else None)

def pair_function(detect,typed,draws):
    ids=sorted(detect.keys()&typed.keys())
    if not ids:
        return {key:dict(estimate=None,lo95=None,hi95=None,n=0,draw_key=None,p_raw=None) for key in ('turn_strict_minus_detect','turn_gain_retention_ratio')}
    selected,key=draws.get(ids)
    values=np.asarray([(detect[i],typed[i]) for i in ids])
    point=values.mean(axis=0)
    means=values[selected].mean(axis=1)
    gap=means[:,1]-means[:,0]
    lo,hi=np.quantile(gap,[.025,.975]).tolist()
    diff=dict(estimate=float(point[1]-point[0]),lo95=lo,hi95=hi,n=len(ids),draw_key=key,p_raw=None)
    denom=means[:,0]
    nonpositive=int(np.count_nonzero(denom<=0))
    ratio=dict(estimate=None,lo95=None,hi95=None,n=len(ids),draw_key=key,p_raw=None)
    if point[0]>0 and nonpositive==0 and np.quantile(denom,.025)>0:
        lo,hi=np.quantile(means[:,1]/denom,[.025,.975]).tolist()
        ratio.update(estimate=float(point[1]/point[0]),lo95=lo,hi95=hi)
    return {'turn_strict_minus_detect':diff,'turn_gain_retention_ratio':ratio}

def main(a):
    plan=read(CONTRACT)
    proof=read(a.cells/'receipt.json')
    path=a.cells/'primary_cells.tsv'
    assert sha(path)==proof['primary_cells_sha256'] and sha(CONTRACT)==proof['plan_sha256']
    if a.legacy_smoke:
        assert proof['status']=='LEGACY_INPUT_SMOKE_ONLY'
    else:
        assert proof['status']=='REGISTERED_PRIMARY_CELLS_READY_FOR_STATISTICS'
    meta={}
    records=defaultdict(dict)
    data_counts=Counter()
    with path.open() as handle:
        for row in csv.DictReader(handle,delimiter='\t'):
            m,s,t,e,k=(row['model'],int(row['seed']),row['h_domain'],row['metric'],row['comparison'])
            info=(row['target_id'],row['subset'],row['cath_class'])
            if t in meta:assert meta[t]==info
            else:meta[t]=info
            assert s not in records[m,k,e,t]
            if row['estimate']=='':
                assert row['status']!='VALID'
                value=None
            else:
                assert row['status']=='VALID'
                value=float(row['estimate'])
                assert np.isfinite(value)
            records[m,k,e,t][s]=(value,row['status'])
            data_counts[m,k,e,s]+=1
    n=len(meta)
    assert n==proof['registered_targets']==408
    seeds=(20260912,) if a.legacy_smoke else tuple(plan['seeds'])
    pairs=[(BASELINE,'within_model')] if a.legacy_smoke else [(m,'within_model') for m in plan['models']]+[
        (m,'interaction_vs_af2_model1') for m in plan['models'] if m!=BASELINE]
    endpoints=plan['primary_endpoints']+[DETECT]
    assert set(data_counts)=={(m,k,e,s) for m,k in pairs for e in endpoints for s in seeds}
    assert all(c==n for c in data_counts.values())
    a.out.mkdir()
    d=Draws(a.out/'bootstrap_draws',plan)
    subsets={
       'all408':set(meta),
       'original200':{h for h,v in meta.items() if v[1]=='original200'},
       'added208':{h for h,v in meta.items() if v[1]=='added208'},
       **{f'class_{c}':{h for h,v in meta.items() if v[2]==c} for c in sorted({v[2] for v in meta.values()})}
    }
    result=[]
    seed_rows=[]
    group_rows=[]
    for m,k in pairs:
        method='B5' if m.startswith('af2_') else 'B6'
        family=method+'_'+k
        for subset,roster in subsets.items():
            averaged={}
            common=[]
            for endpoint in endpoints:
                by_seed={s:{} for s in seeds}
                discarded=Counter()
                complete={}
                for h in sorted(roster):
                    resolved=records[m,k,endpoint,h]
                    assert set(resolved)==set(seeds)
                    scores=[]
                    for s in seeds:
                        value,rs=resolved[s]
                        scores.append(value)
                        if value is not None:
                            by_seed[s][h]=value
                        else:
                            discarded[f'{s}:{rs}']+=1
                    all_finite=all(v is not None for v in scores)
                    if all_finite:
                        complete[h]=float(np.mean(scores))
                    if subset=='all408':
                        group_rows.append(dict(model=m,comparison=k,metric=endpoint,h_domain=h,registered_target=meta[h][0],
                            mean_seed_effect=complete.get(h),complete_seed_support=all_finite,
                            per_seed_status=json.dumps({s:resolved[s][1] for s in seeds})))
                averaged[endpoint]=complete
                for s,x in by_seed.items():
                    seed_rows.append(dict(model=m,comparison=k,subset=subset,metric=endpoint,seed=s,registered=len(roster),
                        **summarize(x,d,False)))
                local_seed_means=[float(np.mean([by_seed[s][h] for h in complete])) for s in seeds] if complete else []
                primary=not a.legacy_smoke and subset=='all408' and endpoint in plan['primary_endpoints']
                result.append(dict(model=m,comparison=k,subset=subset,metric=endpoint,registered=len(roster),
                    discarded=json.dumps(discarded,sort_keys=True),seed_means_shared_h=json.dumps(dict(zip(seeds,local_seed_means))),
                    seed_sd_shared_h=float(np.std(local_seed_means,ddof=1)) if len(local_seed_means)>1 else None,
                    **summarize(complete,d,primary),holm_family=family if primary else '',p_holm=None))
            if k=='within_model':
                for endpoint,row in pair_function(averaged[DETECT],averaged[TYPED],d).items():
                    result.append(dict(model=m,comparison=k,subset=subset,metric=endpoint,registered=len(roster),
                        discarded='',seed_means_shared_h='',seed_sd_shared_h=None,**row,holm_family='',p_holm=None))
    families={'B5_within_model':35,'B5_interaction_vs_af2_model1':28,'B6_within_model':14,'B6_interaction_vs_af2_model1':14}
    if not a.legacy_smoke:
        for family,size in families.items():
            holm([x for x in result if x['holm_family']==family],size)
    else:
        pm={x['metric']:x for x in result if x['subset']=='all408'}
        assert pm[TYPED]['n']==405
        assert abs(pm[TYPED]['estimate']-.4399022456396234)<1e-12
        assert abs(pm[DETECT]['estimate']-.4353139422648112)<1e-12
        assert abs(pm['turn_gain_retention_ratio']['estimate']-1.0105402169086075)<1e-12
    paths={'per_seed.tsv':seed_rows,'three_seed_summary.tsv':result,'per_h_complete_seed.tsv':group_rows,'draw_manifest.tsv':d.table}
    for name,content in paths.items():write(a.out/name,content)
    receipt=dict(status='LEGACY_STATISTICS_SMOKE_PASS' if a.legacy_smoke else 'EXTENSION_STATISTICS_AWAIT_INDEPENDENT_REPLAY',
        hypotheses=0 if a.legacy_smoke else sum(families.values()),holm_family_sizes={} if a.legacy_smoke else families,
        planned_domain_n=n,stats_rows=len(result),seeds=list(seeds),source_cells_sha256=sha(path),
        plan_sha256=sha(CONTRACT),script_sha256=sha(Path(__file__)),
        files={name:sha(a.out/name) for name in paths})
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cells',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--legacy-smoke',action='store_true')
    main(parser.parse_args())
