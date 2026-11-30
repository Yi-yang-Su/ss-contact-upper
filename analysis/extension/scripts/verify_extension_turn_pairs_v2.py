"""Independently replay the paired TURN statistics from window labels and saved draws."""
from pathlib import Path
from collections import defaultdict,Counter
import argparse,csv,gzip,hashlib,json,math
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
TRUTH=ROOT/'extension_truth_bindings_v1'
SUBSETS=('all408','original200','added208')

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def load(path):
    return json.loads(Path(path).read_text())

def table(path):
    op=gzip.open if str(path).endswith('.gz') else open
    with op(path,'rt') as f:
        yield from csv.DictReader(f,delimiter='\t')

def replay_labels(folder,side):
    inputs=load(folder/(side+'.json'))
    data={}
    for entry in inputs:
        validation=load(entry['validation'])
        label=load(Path(entry['label_dir'])/'receipt.json')
        path=Path(label['labels_path'])
        assert sha(path)==validation['label_sha256']==label['labels_sha256'] and validation['differences']==0
        for v in table(path):
            assert v['structure_role']==side
            key=(v['target_id'],v['window_start_1based'])
            assert key not in data
            cls=v['turn18_or_other'] if v['label']=='turn' else v['label']
            data[key]=(v['window_seq'],cls)
    return data

def classify_records(source,labels):
    grouped=defaultdict(list)
    for r in table(source):
        k=r['target_id'],r['start']
        if labels is None:
            m,s=r['msa_label'],r['single_label']
        else:
            av, s=labels['single'].pop(k)
            bv, m=labels['msa'].pop(k)
            assert av==bv==r['fourmer']
        grouped[r['target_id']].append((r['truth_label'],s,m))
    assert labels is None or all(not d for d in labels.values())
    return grouped

def compute(frequency,mode):
    results={}
    for family,group in frequency.items():
        raw=np.asarray(group)
        use=raw[:,0]!='unknown'
        if mode=='both_known':
            use &= np.all(raw[:,1:]!='unknown',axis=1)
        y,a,b=raw[use].T
        y_pos=y!='non_turn'
        a_pos=(a!='non_turn')&(a!='unknown')
        b_pos=(b!='non_turn')&(b!='unknown')
        a_hit=a==y
        b_hit=b==y
        def count(x):
            return int(np.count_nonzero(x))
        tally=dict(P=count(y_pos),D_single=count(y_pos&a_pos),D_msa=count(y_pos&b_pos),
            C_single=count(y_pos&a_hit),C_msa=count(y_pos&b_hit),single_only=count(y_pos&a_pos&~b_pos),
            msa_only=count(y_pos&b_pos&~a_pos),both=count(y_pos&a_pos&b_pos),neither=count(y_pos&~a_pos&~b_pos),
            msa_only_correct=count(y_pos&b_hit&~a_pos),single_only_correct=count(y_pos&a_hit&~b_pos),
            fixed_type=count(y_pos&a_pos&b_pos&~a_hit&b_hit),lost_type=count(y_pos&a_pos&b_pos&a_hit&~b_hit),
            fp_single=count(~y_pos&a_pos),fp_msa=count(~y_pos&b_pos),
            windows=len(raw),eligible_windows=count(use),unknown_truth=count(raw[:,0]=='unknown'),
            unknown_single=count(raw[:,1]=='unknown'),unknown_msa=count(raw[:,2]=='unknown'))
        for subtype in set(y[y_pos]):
            match=y_pos&(y==subtype)
            tally['strict_net_by_type:'+subtype]=count(match&b_hit)-count(match&a_hit)
        results[family]=tally
    return results

def cmp(x,y):
    assert (x is None and y is None) or (x is not None and y is not None and np.allclose(x,y,rtol=0,atol=1e-12)),(x,y)

def main(a):
    out=a.results
    proof=load(out/'receipt.json')
    stats=load(out/'effects.json')
    assert sha(out/'effects.json')==proof['effects_sha256']
    data=load(TRUTH/'receipt.json')
    assert sha(data['intervals'])==data['intervals_sha256']==proof['truth_sha256']
    subsets={k:set() for k in SUBSETS}
    for row in table(ROOT/'prepared_inputs_v1/family_roster.tsv'):
        t=row['target_id']
        subsets['all408'].add(t)
        subsets['original200' if row['original_200']=='1' else 'added208'].add(t)
    source=None if a.legacy else {m:replay_labels(a.binding_dir,m) for m in ('single','msa')}
    observations=classify_records(data['intervals'],source)
    assert set(observations)==subsets['all408']
    checks=[]
    for mode in ('native','both_known'):
        truth=compute(observations,mode)
        recorded=load(out/f'{mode}_target_counts.json')
        assert set(truth)==set(recorded)
        for t,counts in truth.items():
            assert not {k for k in set(counts)|set(recorded[t]) if counts.get(k,0)!=recorded[t].get(k,0)},(t,mode)
        for subset,all_members in subsets.items():
            tag=f'{mode}_{subset}'
            summary=stats[tag]
            artifact=out/f'{tag}_draws.npz'
            assert sha(artifact)==summary['draw_sha256']
            with np.load(artifact,allow_pickle=False) as f:
                sampled=f['indices']
                units=list(f['eligible_ids'])
            assert set(units)=={t for t in all_members if truth[t]['P']>0} and len(units)==len(set(units))
            assert sampled.shape==(5000,len(units)) and sampled.min()>=0 and sampled.max()<len(units)
            assert np.array_equal(sampled,np.random.default_rng(20261119).integers(0,len(units),size=sampled.shape,dtype=np.int32))
            weights=np.asarray([np.bincount(r,minlength=len(units)) for r in sampled],dtype=np.float64)/len(units)
            columns=np.array([[truth[t][m] for m in ('D_msa','D_single','C_msa','C_single','P')] for t in units],dtype=np.float64)
            d=columns[:,0]/columns[:,4]-columns[:,1]/columns[:,4]
            c=columns[:,2]/columns[:,4]-columns[:,3]/columns[:,4]
            det=weights@d
            typed=weights@c
            interval=lambda x:np.quantile(x,[.025,.975])
            cmp(summary['delta_detect'],d.mean())
            cmp(summary['delta_typed'],c.mean())
            cmp(summary['detection_minus_typed'],(d-c).mean())
            cmp(summary['delta_detect_ci'],interval(det))
            cmp(summary['delta_typed_ci'],interval(typed))
            cmp(summary['gap_ci'],interval(det-typed))
            bad=int(np.count_nonzero(det<=0))
            assert bad==summary['nonpositive_draws']
            ratio=c.mean()/d.mean() if bad==0 and d.mean()>0 and interval(det)[0]>0 else None
            cmp(summary['strict_gain_retention_ratio'],ratio)
            cmp(summary['retention_ci'],interval(typed/det) if ratio is not None else None)
            assert summary['registered']==len(all_members) and summary['eligible']==len(units)
            checks.append(dict(point_and_interval='PASS',group=tag,roster=len(all_members),positive_H_groups=len(units)))
    a.out.mkdir()
    receipt=dict(status='PASS_INDEPENDENT_WINDOW_COUNTS_AND_PAIRED_EFFECTS',checks=checks,
        target_mask_counts=len(observations)*2,bootstrap_draws=len(checks)*5000,
        scoring_receipt_sha256=sha(out/'receipt.json'),effects_sha256=sha(out/'effects.json'),
        native_target_counts_sha256=sha(out/'native_target_counts.json'),both_known_target_counts_sha256=sha(out/'both_known_target_counts.json'),
        script_sha256=sha(Path(__file__)),scope='Replay per-window counts, positive H eligibility, point estimates, 5000-draw CIs, and ratio denominator rule.')
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2))
    print(receipt['status'],receipt['target_mask_counts'],receipt['bootstrap_draws'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--legacy',action='store_true')
    source.add_argument('--binding-dir',type=Path)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args())
