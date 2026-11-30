"""Independently replay primary summaries, supports, draws, and multiplicity."""
from collections import defaultdict,Counter
from functools import lru_cache
from pathlib import Path
import argparse,csv,hashlib,json,math
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/'extension_statistics_contract_v1/contract.json'
DETECT='turn_exact_start_detection_recall'
TYPED='turn_exact_start_subtype_recall'

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def load(path):
    return json.loads(Path(path).read_text())

def data(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f,delimiter='\t'))

def val(s):
    return float(s) if s!='' else None

def check(actual,expected):
    assert (actual is None and expected is None) or (actual is not None and expected is not None and math.isclose(actual,expected,abs_tol=1e-12,rel_tol=0)),(actual,expected)

def ci(observation):
    # Linear interpolation between the 2.5 and 97.5 percent ranked bootstrap draws.
    v=np.sort(observation)
    return tuple(float(np.interp((len(v)-1)*frac,np.arange(len(v)),v)) for frac in (.025,.975))

def main(a):
    src=a.cells/'primary_cells.tsv'
    score_receipt=load(a.cells/'receipt.json')
    proof=load(a.stats/'receipt.json')
    assert sha(src)==proof['source_cells_sha256']==score_receipt['primary_cells_sha256']
    assert sha(PLAN)==proof['plan_sha256']==score_receipt['plan_sha256']
    for f,h in proof['files'].items():
        assert sha(a.stats/f)==h
    roster=defaultdict(set)
    value={}
    source=data(src)
    for x in source:
        h=x['h_domain']
        roster['all408'].add(h)
        roster[x['subset']].add(h)
        roster['class_'+x['cath_class']].add(h)
        key=(x['model'],x['comparison'],x['metric'],h,int(x['seed']))
        assert key not in value
        v=val(x['estimate'])
        a0,b0=val(x['single_score']),val(x['msa_score'])
        ra,rb=val(x['reference_single_score']),val(x['reference_msa_score'])
        if x['comparison']=='within_model':
            e=b0-a0 if a0 is not None and b0 is not None else None
        else:
            e=(b0-a0)-(rb-ra) if all(z is not None for z in (a0,b0,ra,rb)) else None
        check(v,e)
        value[key]=v
    draws={}
    spec=load(PLAN)['bootstrap']
    for row in data(a.stats/'draw_manifest.tsv'):
        f=Path(row['path'])
        assert f.is_relative_to(a.stats) and sha(f)==row['sha256']
        assert row['key'] not in draws
        draws[row['key']]=row

    @lru_cache(maxsize=8)
    def distribution(key):
        row=draws[key]
        with np.load(row['path'],allow_pickle=False) as f:
            ids=list(f['operational_ids'])
            idx=f['indices']
        assert len(ids)==int(row['h_groups'])==len(set(ids)) and ids==sorted(ids)
        assert idx.shape==(spec['draws'],len(ids))
        assert hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()==key
        assert np.array_equal(idx,np.random.default_rng(spec['seed']).integers(0,len(ids),size=idx.shape,dtype=np.int32))
        # Independent weighted count implementation of the resampled mean.
        weights=np.stack([np.bincount(x,minlength=len(ids)) for x in idx])/len(ids)
        return ids,weights

    def values(row,seeds,metric):
        panel=(row['model'],row['comparison'],metric)
        vals={}
        for id in roster[row['subset']]:
            obs=[value[(*panel,id,s)] for s in seeds]
            if all(x is not None for x in obs):
                vals[id]=math.fsum(obs)/len(obs)
        return vals

    ranges=0
    holm=defaultdict(list)
    for name in ['per_seed.tsv','three_seed_summary.tsv']:
        for x in data(a.stats/name):
            seeds=[int(x['seed'])] if 'seed' in x else proof['seeds']
            endpoint=x['metric']
            vs=values(x,seeds,endpoint) if not endpoint.startswith('turn_strict_minus') and endpoint!='turn_gain_retention_ratio' else None
            assert int(x['registered'])==len(roster[x['subset']])
            if vs is not None:
                if not vs:
                    assert int(x['n'])==0 and not x['draw_key']
                    check(val(x['estimate']),None)
                    check(val(x['lo95']),None)
                    check(val(x['hi95']),None)
                else:
                    ids,w=distribution(x['draw_key'])
                    assert set(ids)==set(vs) and int(x['n'])==len(ids)
                    vector=np.asarray([vs[h] for h in ids])
                    point=math.fsum(vector)/len(vector)
                    samples=w@vector
                    check(val(x['estimate']),point)
                    low,high=ci(samples)
                    check(val(x['lo95']),low)
                    check(val(x['hi95']),high)
                    if x.get('holm_family'):
                        # Compute a valid boundary bracket for floating point ties.
                        low_tail=int(np.count_nonzero(np.abs(samples-point)>abs(point)+1e-13))
                        high_tail=int(np.count_nonzero(np.abs(samples-point)>=abs(point)-1e-13))
                        p=val(x['p_raw'])
                        assert (1+low_tail)/(1+len(samples))<=p<=(1+high_tail)/(1+len(samples))
                if x.get('holm_family'):
                    holm[x['holm_family']].append((val(x['p_raw']),val(x['p_holm'])))
            else:
                detect=values(x,seeds,DETECT)
                typed=values(x,seeds,TYPED)
                expected=set(detect)&set(typed)
                if not expected:
                    assert not x['draw_key'] and int(x['n'])==0
                    check(val(x['estimate']),None)
                else:
                    ids,w=distribution(x['draw_key'])
                    assert set(ids)==expected and int(x['n'])==len(ids)
                    d=np.array([detect[h] for h in ids])
                    t=np.array([typed[h] for h in ids])
                    dm=w@d
                    tm=w@t
                    if endpoint=='turn_strict_minus_detect':
                        point=t.mean()-d.mean()
                        lo,hi=ci(tm-dm)
                    elif (dm<=0).any() or d.mean()<=0 or ci(dm)[0]<=0:
                        point=lo=hi=None
                    else:
                        point=t.mean()/d.mean()
                        lo,hi=ci(tm/dm)
                    check(val(x['estimate']),point)
                    check(val(x['lo95']),lo)
                    check(val(x['hi95']),hi)
            ranges+=1
    assert set(holm)==set(proof['holm_family_sizes'])
    for family,tests in holm.items():
        n=proof['holm_family_sizes'][family]
        assert len(tests)==n
        p0=sorted((p,q) for p,q in tests if p is not None)
        raw=[(n-rank)*item[0] for rank,item in enumerate(p0)]
        for i,(_,p) in enumerate(p0):
            check(p,min(1.,max(raw[:i+1])))
        assert all(p is not None or q is None for p,q in tests)
    a.out.mkdir()
    receipt=dict(status='PASS_INDEPENDENT_PRIMARY_STATISTICS_REPLAY',summaries_replayed=ranges,source_scalar_cells=len(value),
        holm_families=proof['holm_family_sizes'],seeds=proof['seeds'],input_sha256=sha(src),
        summary_receipt_sha256=sha(a.stats/'receipt.json'),script_sha256=sha(Path(__file__)),
        scope='Replays score differences, complete-seed eligibility, H-draw CIs, TURN gap/ratio and Holm correction. Native coordinates and extended endpoint scoring are validated separately.')
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cells',type=Path,required=True)
    p.add_argument('--stats',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
