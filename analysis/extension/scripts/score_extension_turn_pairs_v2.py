"""Derive paired TURN benefits from immutable exact-start window labels."""
from pathlib import Path
from collections import defaultdict,Counter
import argparse,csv,gzip,hashlib,json
import numpy as np
R=Path(__file__).resolve().parents[1]

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def rows(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt') as stream:
        yield from csv.DictReader(stream,delimiter='\t')

def positive(label):
    return label not in ('unknown','non_turn')

def source_index(inputs,mode,roster):
    path=Path(inputs[mode])
    register=json.loads(path.read_text())
    result={}
    bindings=[]
    groups=set()
    assert register
    for item in register:
        directory=Path(item['label_dir'])
        validation=Path(item['validation'])
        valid=json.loads(validation.read_text())
        protocol=json.loads((directory/'protocol.json').read_text())
        model,seed,label_mode=protocol['group']
        assert label_mode==mode
        groups.add((model,seed))
        receipt=json.loads((directory/'receipt.json').read_text())
        labels=Path(receipt['labels_path'])
        digest=sha(labels)
        assert digest==receipt['labels_sha256']==valid['label_sha256'] and valid['differences']==0
        for row in rows(labels):
            t=row['target_id']
            start=int(row['window_start_1based'])
            assert t in roster and row['structure_role']==mode
            assert (t,start) not in result
            result[t,start]=(row['window_seq'],row['turn18_or_other'] if row['label']=='turn' else row['label'])
        bindings.append(dict(labels=str(labels),labels_sha256=digest,validation=str(validation),validation_sha256=sha(validation)))
    assert len(groups)==1,groups
    return result,bindings,groups.pop()

def target_counts(windows, common):
    counts=Counter()
    for y,a,b in windows:
        counts['windows']+=1
        counts['unknown_truth']+=y=='unknown'
        counts['unknown_single']+=a=='unknown'
        counts['unknown_msa']+=b=='unknown'
        if y=='unknown' or (common and 'unknown' in (a,b)):
            continue
        counts['eligible_windows']+=1
        if not positive(y):
            counts['fp_single']+=positive(a)
            counts['fp_msa']+=positive(b)
            continue
        counts['P']+=1
        x,z=positive(a),positive(b)
        counts['D_single']+=x
        counts['D_msa']+=z
        counts['C_single']+=a==y
        counts['C_msa']+=b==y
        counts['single_only']+=x and not z
        counts['msa_only']+=z and not x
        counts['both']+=x and z
        counts['neither']+=not x and not z
        counts['single_only_correct']+=a==y and not z
        counts['msa_only_correct']+=b==y and not x
        counts['fixed_type']+=x and z and a!=y and b==y
        counts['lost_type']+=x and z and a==y and b!=y
        counts['strict_net_by_type:'+y]+=int(b==y)-int(a==y)
    assert counts['P']==sum(counts[x] for x in ('single_only','msa_only','both','neither'))
    assert counts['D_msa']-counts['D_single']==counts['msa_only']-counts['single_only']
    first=counts['msa_only_correct']-counts['single_only_correct']
    second=counts['fixed_type']-counts['lost_type']
    assert counts['C_msa']-counts['C_single']==first+second
    return counts

def effect(targets,tag,totals,output):
    eligible=[t for t in targets if totals[t]['P']>0]
    assert eligible
    values=[]
    for t in eligible:
        c=totals[t]
        values.append(np.array([c['D_msa']-c['D_single'],c['C_msa']-c['C_single'],
            c['msa_only_correct']-c['single_only_correct'],c['fixed_type']-c['lost_type']],dtype=float)/c['P'])
    values=np.asarray(values)
    draws=np.random.default_rng(20261119).integers(0,len(eligible),size=(5000,len(eligible)),dtype=np.int32)
    np.savez_compressed(output/f'{tag}_draws.npz',indices=draws,eligible_ids=np.asarray(eligible))
    interval=lambda v:np.percentile(v,[2.5,97.5]).tolist()
    samples=values[draws].mean(axis=1)
    points=values.mean(axis=0)
    assert np.allclose(samples[:,1],samples[:,2]+samples[:,3],rtol=0,atol=1e-12)
    bad=int(np.count_nonzero(samples[:,0]<=0))
    ratio=points[1]/points[0] if points[0]>0 and not bad and interval(samples[:,0])[0]>0 else None
    members=Counter()
    for t in targets:
        members.update(totals[t])
    return dict(registered=len(targets),eligible=len(eligible),counts=dict(members),delta_detect=float(points[0]),
                delta_detect_ci=interval(samples[:,0]),delta_typed=float(points[1]),delta_typed_ci=interval(samples[:,1]),
                detection_minus_typed=float(points[0]-points[1]),gap_ci=interval(samples[:,0]-samples[:,1]),
                exclusive_detection=float(points[2]),shared_detection_subtype=float(points[3]),
                strict_gain_retention_ratio=ratio,retention_ci=interval(samples[:,1]/samples[:,0]) if ratio is not None else None,
                nonpositive_draws=bad,msa_only_correct_rate=members['msa_only_correct']/members['msa_only'] if members['msa_only'] else None,
                draw_sha256=sha(output/f'{tag}_draws.npz'))

def main(a):
    roster={row['target_id']:row for row in rows(R/'prepared_inputs_v1/family_roster.tsv')}
    assert len(roster)==len({v['family_id'] for v in roster.values()})==408
    binding=json.loads((R/'extension_truth_bindings_v1/receipt.json').read_text())
    assert sha(binding['intervals'])==binding['intervals_sha256']
    criteria={}
    for mode in ('single','msa'):
        if not a.replay_verified_primary:
            criteria[mode],bound,group=source_index(vars(a),mode,roster)
            criteria[mode+'_group']=group
            criteria[mode+'_bindings']=bound
    if not a.replay_verified_primary:
        assert criteria['single_group']==criteria['msa_group'],'Paired labels are from different model weights or seeds'
    configs=defaultdict(list)
    for row in rows(binding['intervals']):
        t=row['target_id']; start=int(row['start'])
        seq=roster[t]['sequence']
        assert row['fourmer']==seq[start-1:start+3]
        if a.replay_verified_primary:
            x,z=row['single_label'],row['msa_label']
        else:
            fa,x=criteria['single'].pop((t,start))
            fb,z=criteria['msa'].pop((t,start))
            assert fa==fb==row['fourmer']
        assert len(configs[t])+1==start
        configs[t].append((row['truth_label'],x,z))
    assert set(configs)==set(roster)
    assert all(len(configs[t])==len(roster[t]['sequence'])-3 for t in roster)
    assert a.replay_verified_primary or not (criteria['single'] or criteria['msa'])
    a.out.mkdir()
    res={}
    for mode in ('native','both_known'):
        counts={t:target_counts(ws,mode=='both_known') for t,ws in configs.items()}
        with (a.out/(mode+'_target_counts.json')).open('x') as stream:json.dump(counts,stream,indent=2)
        for cohort in ('all408','original200','added208'):
            ids=sorted(t for t in roster if cohort=='all408' or (roster[t]['original_200']=='1')==(cohort=='original200'))
            tag=mode+'_'+cohort
            res[tag]=effect(ids,tag,counts,a.out)
    checks={}
    if a.replay_verified_primary:
        ref=res['native_all408']
        checks['published_roster_and_positives']=ref['eligible']==405 and ref['counts']['P']==4788 and ref['counts']['windows']==65372
        checks['published_main_effects']=np.allclose([ref['delta_detect'],ref['delta_typed'],ref['strict_gain_retention_ratio']],
            [.4353139422648112,.4399022456396234,1.0105402169086075],rtol=0,atol=1e-12)
        checks['published_transition_counts']=[ref['counts'][k] for k in ('msa_only','msa_only_correct','single_only_correct','fixed_type','lost_type')]==[2381,1904,75,370,30]
        assert all(checks.values()),checks
    (a.out/'effects.json').write_text(json.dumps(res,indent=2))
    (a.out/'receipt.json').write_text(json.dumps(dict(status='PASS_VERIFIED_PRIMARY_POINT_AND_COUNTS_REPLAY' if a.replay_verified_primary else 'NEW_PAIRED_ANALYSIS_PENDING_INDEPENDENT_REPLAY',
        checks={k:bool(v) for k,v in checks.items()},group=criteria.get('single_group'),effects_sha256=sha(a.out/'effects.json'),truth_sha256=binding['intervals_sha256'],
        script_sha256=sha(Path(__file__)),source_bindings={k:v for k,v in criteria.items() if k.endswith('_bindings')},
        scope='Complete prediction pair coverage required. Recorded draws use deterministic sorted operational H representatives; prior scientific CIs remain read-only.'),indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--single',type=Path)
    parser.add_argument('--msa',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--replay-verified-primary',action='store_true')
    args=parser.parse_args()
    assert args.replay_verified_primary or (args.single and args.msa)
    main(args)
