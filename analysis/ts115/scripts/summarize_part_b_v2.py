"""Summarize the fixed TS115 and CATH408 comparisons on exact-sequence linked draws."""
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np
from build_part_b_endpoint_values_v2 import (
    ARCHIVED,B,CATH_MODELS,DISPLAY,LOCAL,OBS,P,PROTOCOL,meta,rows,sha,json0
)
from run_b1_frozen_cpu_msa_v2 import record

METRICS = {f'{q}_{m}':('SS',q,m) for q in ('q3','q5','q8') for m in ('exact','sov99')}
METRICS.update({f'contact_{s}_{m}':('contact',s,m) for s in ('all','long') for m in ('AP','MCC')})
METRICS.update({m:('geometry',m) for m in ('TM','lddt_ca')})
SEED = 20261119
N = 5000
B1 = B/'B1_receipt.json'

def load(cohort):
    r = B/(cohort+'_endpoint_receipt_v1.json')
    v = json0(r)
    p = Path(v['generated']['path'])
    assert sha(p)==v['generated']['sha256'],p
    with gzip.open(p,'rt') as f:
        out=[json.loads(x) for x in f]
    assert len(out)==(82 if cohort=='TS115' else 408) and len({r['target'] for r in out})==len(out)
    return out

def v(masks,mask,model,path):
    r=masks[mask]['scores'][model]
    for k in path:
        if k not in r:return None
        r=r[k]
    return r

def paired(masks,mask,arms,path, require):
    for m in require:
        if v(masks,mask,m,path) is None:
            return None
    a=v(masks,mask,arms[0],path)
    b=v(masks,mask,arms[1],path) if len(arms)==2 else 0.0
    return a-b if a is not None and b is not None else None

def scores(data,mask,arms,path,required=()):
    out=[]
    for r in data:
        masks=r['masks']
        s=paired(masks,mask,arms,path,required or arms)
        if s is not None:
            out.append((r['target'],r['sequence_sha'],s))
    return out

def linear(first,second):
    left={t:(s,a) for t,s,a in first};right={t:(s,a) for t,s,a in second}
    out=[]
    for t in sorted(left.keys()&right.keys()):
        s0,a=left[t];s1,b=right[t]
        assert s0==s1
        out.append((t,s0,a-b))
    return out

def safe_jsonl(path, rows):
    with path.open('xb') as raw, gzip.open(raw,'wt',compresslevel=3) as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')

def main():
    ds={c:load(c) for c in ('TS115','CATH408')}
    policy=B/'CATH408_frozen_contact_policy_readback_v1.json'
    check=json0(policy)
    assert check['status']=='PASS' and check['fixed_display_support']['contact:all:mcc']==244
    assert sha(B/'CATH408_endpoint_values_v1.jsonl.gz')==check['current_common_masks']['sha256']
    universe=sorted({r['sequence_sha'] for li in ds.values() for r in li})
    uid={s:i for i,s in enumerate(universe)}
    rng=np.random.Generator(np.random.PCG64(SEED))
    draws=rng.integers(0,len(universe),(N,len(universe)),dtype='int32')
    counts=np.asarray([np.bincount(x,minlength=len(universe)) for x in draws],dtype=np.int32)
    slots=B/'partB_shared_draws_v1.npz'
    with slots.open('xb') as f:
        np.savez_compressed(f,draws=draws,sequence_sha=np.asarray(universe),seed=np.int64(SEED))
    draw_digest=sha(slots)
    summary=[]
    replay=[]
    def panel(dataset,mask,name,metric,li,other=(),*,interaction=False,fixed_roster=None):
        def summarize(values):
            num=np.zeros(len(universe)); den=np.zeros(len(universe),dtype=np.int64)
            tset=set()
            for target,s,value in values:
                assert target not in tset and math.isfinite(value),(dataset,mask,name,metric,target)
                tset.add(target)
                num[uid[s]]+=value
                den[uid[s]]+=1
            m1=np.divide(counts@num,counts@den,out=np.full(N,np.nan),where=(counts@den)>0)
            return math.fsum(v for _,_,v in values)/len(values) if values else None,m1
        point,b=summarize(li)
        if interaction:
            ox,ob=summarize(other)
            point=point-ox if point is not None and ox is not None else None
            b-=ob
        shared = {s for _,s,_ in li}&{s for _,s,_ in other}
        nfinite=int(np.isfinite(b).sum())
        limits=np.quantile(b[np.isfinite(b)],[.025,.975]) if nfinite>=4900 else [None,None]
        identifier=f'T5c_{len(summary)+1:05d}'
        summary.append(dict(row_id=identifier,dataset=dataset,mask=mask,contrast=name,metric=metric,unit='proportion',
            roster_targets=(fixed_roster if fixed_roster is not None and dataset=='CATH408' else 408 if dataset=='CATH408' else 82),
            comparator_roster_targets=(fixed_roster if fixed_roster is not None else 408 if dataset=='TS115_minus_CATH408' else 82) if interaction else None,
            estimate=point,CI95_low=limits[0],CI95_high=limits[1],finite_targets=len(li),
            status='finite' if nfinite>=4900 else 'point_only_limited_draws' if point is not None else 'NA_no_joint_support',
            other_finite_targets=len(other) if interaction else None,sequence_groups=len({s for _,s,_ in li}),
            other_sequence_groups=len({s for _,s,_ in other}) if interaction else None,
            shared_sequence_groups=len(shared) if interaction else None,finite_draws=nfinite,
            source_draws_sha256=draw_digest))
        replay.append(dict(row_id=identifier,current_target_terms=li,other_target_terms=other))
    cath_models=dict(zip(LOCAL,CATH_MODELS))
    for metric,path in METRICS.items():
        for mask in ('joint_unfiltered','joint_plddt50'):
            for arms in [(m,) for m in LOCAL]+[('msa_r4','single_r4'),('msa_r4','archived_esmfold')]:
                pairs=[]
                for cohort,mod,req in (('TS115',arms,LOCAL),('CATH408',tuple(cath_models[x] for x in arms),CATH_MODELS)):
                    g=scores(ds[cohort],mask,mod,path,req)
                    pairs.append(g)
                    panel(cohort,mask,'_minus_'.join(mod),metric,g)
                title='_minus_'.join(arms).replace('archived_esmfold','ESMFold_dataset_native')
                panel('TS115_minus_CATH408',mask,title,metric,pairs[0],pairs[1],interaction=True)
        for cohort,ms in [('TS115',LOCAL),('CATH408',CATH_MODELS)]:
            for m in ms:
                mask='native_'+m
                panel(cohort,mask,m,metric,scores(ds[cohort],mask,(m,),path))
        ts=ds['TS115']
        for mask in ['protocol_common_unfiltered','protocol_common_plddt50']:
            panel('TS115',mask,'local_r4_minus_online_r3_joint_protocol_change',metric,scores(ts,mask,PROTOCOL,path))
        cols=('msa_r4','archived_esmfold')
        prev=('archived_online_msa_r3','archived_esmfold')
        u='new_historical_esmfold_unfiltered'
        f='new_historical_esmfold_plddt50'
        point_new=scores(ts,u,cols,path,(*cols,*prev))
        point_old=scores(ts,u,prev,path,(*cols,*prev))
        filtered_new=scores(ts,f,cols,path,(*cols,*prev))
        filtered_old=scores(ts,f,prev,path,(*cols,*prev))
        panel('TS115',u,'MSA_vs_ESMFold_protocol_change_common_targets',metric,linear(point_new,point_old))
        for phase,unfiltered,filtered in [('local_r4',point_new,filtered_new),('online_r3',point_old,filtered_old)]:
            member_ids={t for t,_,_ in filtered}
            same_targets=[r for r in unfiltered if r[0] in member_ids]
            panel('TS115',f,phase+'_confidence_mask_effect_on_surviving_targets',metric,linear(filtered,same_targets))
            panel('TS115',f,phase+'_surviving_target_composition_effect',metric,same_targets,unfiltered,interaction=True)
            panel('TS115',f,phase+'_overall_confidence_selection_effect',metric,filtered,unfiltered,interaction=True)
    fixed_dir=P/'same_target_metric_comparisons_v1/post408'
    fixed_path=fixed_dir/'target_scores_and_support.tsv.gz'
    assert sha(fixed_path)==json0(fixed_dir/'receipt.json')['outputs'][fixed_path.name]
    fixed_groups=defaultdict(set)
    with gzip.open(fixed_path,'rt') as f:
        for row in csv.DictReader(f,delimiter='\t'):
            if row['finite_all_methods']=='1' and row['method'] in ('exact','mcc'):
                fixed_groups[row['task'],row['endpoint']].add(row['target'])
    assert [len(fixed_groups[k]) for k in [('SS','q3'),('SS','q5'),('SS','q8'),('contact','all'),('contact','long')]]==[270,270,272,244,190]
    fixed_table=B/'T5c_CATH408_frozen_display_mask_membership.tsv'
    with fixed_table.open('x') as f:
        f.write('task\tendpoint\ttarget\n')
        for k,targets in sorted(fixed_groups.items()):
            for target in sorted(targets):
                f.write('\t'.join((*k,target))+'\n')
    for metric,path in METRICS.items():
        k=path[:2] if path[0] in ('SS','contact') else ('contact','all')
        li=[r for r in ds['CATH408'] if r['target'] in fixed_groups[k]]
        tag='joint_plddt50_and_original_'+k[0]+'_'+k[1]+'_member_set'
        for arms in [(m,) for m in LOCAL]+[('msa_r4','single_r4'),('msa_r4','archived_esmfold')]:
            cm=tuple(cath_models[a] for a in arms)
            cv=scores(li,'joint_plddt50',cm,path,CATH_MODELS)
            tv=scores(ds['TS115'],'joint_plddt50',arms,path,LOCAL)
            panel('CATH408',tag,'_minus_'.join(cm),metric,cv,fixed_roster=len(li))
            panel('TS115_minus_CATH408',tag,'_minus_'.join(arms).replace('archived_esmfold','ESMFold_dataset_native'),metric,tv,cv,interaction=True,fixed_roster=len(li))
    archive={(r['target'],r['model']):r for r in rows(OBS)}
    for metric,key in [('TM','tm_score'),('lddt_ca','lddt_ca')]:
        for m in CATH_MODELS:
            li=[(r['target'],r['sequence_sha'],float(a[key])) for r in ds['CATH408']
                if (a:=archive[r['target'],m])[key] not in ('','NA')]
            panel('CATH408','native_archived_CATH_geometry_original_structure_policy',m,metric,li)
    output=B/'T5c_ts115_uniform_local_r4_comparison.tsv'
    with output.open('x',newline='') as f:
        tab=csv.DictWriter(f,fieldnames=list(summary[0]),delimiter='\t')
        tab.writeheader()
        tab.writerows(summary)
    safe_jsonl(B/'partB_effect_sources_v1.jsonl.gz',replay)
    frozen=[r for r in rows(DISPLAY) if r['workspace']=='ts115_run']
    expected={r['metric']:(int(r['historical_n']),int(r['cath_n'])) for r in frozen}
    assert sorted(expected.values())==[(33,244),(33,244),(48,270),(48,270)]
    comp=B/'T5c_archived_fixed_display_for_context.tsv'
    with comp.open('x',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(frozen[0]),delimiter='\t')
        w.writeheader();w.writerows(frozen)
    record(B/'partB_summary_receipt_v1.json',dict(rows=len(summary),source_rows=len(replay),estimated_comparisons=meta(output),
        sequence_unit_values=meta(B/'partB_effect_sources_v1.jsonl.gz'), draw_registry=meta(slots),
        bootstrap_seed=SEED, bootstrap_draws=N, method='sample the union of distinct exact sequences with replacement, retain all members of each sampled sequence, compute target macro. Use the same draws across paired endpoints and across compared datasets.',
        interpretation='Online r3 and local r4 differ jointly in databases, recycling and registered seeds. The fixed-member and changing-membership confidence effects are reported separately within each protocol. ESMFold is the archived model for the respective benchmark.',
        main_cath_original_geometry_source=meta(OBS), archived_contact_policy_readback=meta(policy),
        contact_scope='Recomputed strictly as C-beta with Gly C-alpha, distances in float64. The archived display value uses C-alpha fallback and float32 ranking. The 244 archived full-range contact memberships are retained in the matched evaluation panel.',
        original_CATH408_fixed_display_membership=meta(fixed_table),original_CATH408_fixed_display_source=meta(fixed_path),
        archived_figure_context=dict(source=meta(DISPLAY),copy=meta(comp),original_fixed_support=expected),
        cohort_metrics_inputs=[meta(B/(c+'_endpoint_receipt_v1.json')) for c in ds]))
    print(len(summary),'estimates ready for independent replay',flush=True)

if __name__=='__main__':
    main()
