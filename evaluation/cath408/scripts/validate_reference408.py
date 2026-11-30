"""Reassemble native H-oracle and selected-reference endpoint rows with explicit pair identities."""
from pathlib import Path
from collections import defaultdict
import csv,hashlib,json,math,traceback
import numpy as np
B=Path(__file__).resolve().parents[1];S=B/'reference408_v1';M=B/'reference_pair_metrics_v1';D=B/'reference408_native_endpoints_v1'
P=Path('./research/homologous_structure_ceiling/model_runs/cath_temporal_taxonomy/cath_v4_4_0')
metrics='q3_exact q5_exact q8_exact q3_sov q5_sov q8_sov q3_qinf q5_qinf q8_qinf q3_qseg q5_qseg q8_qseg all_contact_ap long_contact_ap all_contact_mcc long_contact_mcc long_top_l10_precision'.split()
def rows(p):
    with p.open() as fp:yield from csv.DictReader(fp,delimiter='\t')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tab(p,rs):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,list(rs[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rs)
def main():
    D.mkdir();final=json.loads((M/'final.json').read_text());assert len(final)==48 and all(z[2]==0 for z in final)
    added={r['target_id'] for r in rows(B/'frozen/parent/family_roster.tsv') if r['original_200']=='0'};families={r['target_id']:r['family_id'] for r in rows(B/'frozen/parent/family_roster.tsv')}
    expected=list(rows(S/'oracle_all408_pairs.tsv'))
    hsel={r['query_id']:r['reference_id'] for r in rows(S/'top_hit_selection/selected_pair_manifest.tsv') if r['taxonomy_level']=='H' and r['identity_policy']=='all'}
    evidence={};physical={}
    def consume(p,kind):
        evidence[str(p)]=sha(p)
        for r in rows(p):
            if r['direction']!='reference_to_query':continue
            if kind=='oldsel' and r['pair_kind']!='cath_H_top_hit_all':continue
            key=(r['query_id'],r['reference_id'],r['alignment_method'])
            values=tuple(r[m] for m in metrics)
            if key in physical:assert physical[key]==values,key
            physical[key]=values
    consume(P/'oracle_run_normalized/pair_metrics.tsv','oldoracle');consume(P/'metric_run_normalized/pair_metrics.tsv','oldsel')
    for shard,_,_ in final:
        f=M/shard/'pair_metrics.tsv';assert sha(f)==json.loads((f.parent/'receipt.json').read_text())['pair_metrics_sha256']
        consume(f,'added')
    oldordinal={(r['query_id'],r['reference_id']):i for i,r in enumerate(rows(P/'oracle_run_normalized/pair_manifest.tsv'))}
    # Source tie policy is the first candidate attaining the endpoint maximum.
    expected.sort(key=lambda r:(r['query_id'],oldordinal.get((r['query_id'],r['reference_id']),10**9)))
    best={};gaps=[];tied=defaultdict(list)
    for r in expected:
        t,ref=r['query_id'],r['reference_id']
        z=physical.get((t,ref,'usalign'))
        if z is None:gaps.append(dict(target=t,reference=ref,source='added' if t in added else 'original'));continue
        for j,metric in enumerate(metrics):
            try:v=float(z[j])
            except ValueError:continue
            if not math.isfinite(v):continue
            key=(t,metric)
            if key not in best or v>best[key][0]:best[key]=(v,ref);tied[key]=[ref]
            elif v==best[key][0]:tied[key].append(ref)
    assert not any(g['source']=='added' for g in gaps)
    original=list(rows(P/'summary/h_level_structure_oracle_target_metrics.tsv'))
    for r in original:
        v,b=best[r['target_id'],r['metric']]
        assert abs(v-float(r['value']))<=1e-12 and b==r['best_reference_id'],r
    records=[]
    for (t,metric),(v,b) in sorted(best.items()):
        ref=hsel.get(t,'');j=metrics.index(metric);sel=physical.get((t,ref,'usalign'));nw=physical.get((t,ref,'needleman_wunsch'))
        def finite(rec):
            if not rec:return None
            try:x=float(rec[j])
            except ValueError:return None
            return x if math.isfinite(x) else None
        optionsel=finite(sel);seq=finite(nw)
        records.append(dict(target_id=t,family_id=families[t],metric=metric,oracle_native=v,oracle_ref=b,tied_oracle_refs='|'.join(tied[t,metric]),sequence_selected_ref=ref,selected_usalign=optionsel,selected_needleman=seq,paired_oracle_minus_selected_usalign=(v-optionsel) if optionsel is not None else None))
    tab(D/'per_family_native_endpoints.tsv',records)
    contrasts=[]
    for metric in metrics:
        r=[x for x in records if x['metric']==metric and x['paired_oracle_minus_selected_usalign'] is not None]
        if not r:continue
        x=np.array([z['paired_oracle_minus_selected_usalign'] for z in r]);ids=np.random.default_rng(20261119).integers(len(r),size=(5000,len(r)));lo,hi=np.quantile(x[ids].mean(axis=1),[.025,.975])
        np.savez_compressed(D/(metric+'_draws.npz'),idx=ids,target_ids=np.array([y['target_id'] for y in r]))
        contrasts.append(dict(metric=metric,planned=408,n=len(r),estimate=float(x.mean()),lo=lo,hi=hi,bootstrap=5000,mask='endpoint-native; compare on common eligible H groups'))
    tab(D/'native_family_contrasts.tsv',contrasts)
    (D/'audit.json').write_text(json.dumps(dict(state='NATIVE_PAIR_ASSEMBLY_VERIFIED_JOINT_MASK_FACTORIAL_OUTSTANDING',expected_pairs=len(expected),added=208,missing_pairs=gaps,replayed_old_oracle_rows=len(original),native_endpoint_records=len(records),n_H_selected=len(hsel),source_sha256=evidence,endpoint_sha256=sha(D/'per_family_native_endpoints.tsv'),contrast_sha256=sha(D/'native_family_contrasts.tsv'),limits='source-native sov fields preserve legacy scorer; standard SOV99 separate; per-endpoint oracle is retrospective'),indent=2))
if __name__=='__main__':
    try:main()
    except BaseException:(D/'failure.json').write_text(json.dumps(dict(error=traceback.format_exc())));raise

