"""Assemble the seven registered primary metrics from validated CATH408 pairs."""
from collections import defaultdict
from pathlib import Path
import argparse,csv,gzip,json
import numpy as np
from score_af2_extension_pairs_v1 import (
    ROUND,TRUTH,MAPS,load_cell,native_geometry,contact_scores,metric,read,rows,sha,
)

BASELINE='af2_model1'
SEAL=ROUND/'extension_statistics_contract_v1/contract.json'
ROSTER=ROUND/'prepared_inputs_v1/family_roster.tsv'
B5=ROUND/'b5_paired_scoring_v2'
B6=ROUND/'b6_paired_scoring_v1'
LEGACY=ROUND/'extension_pairs_primary_regression_v1'
TURN_LEGACY=ROUND/'extension_turn_pairs_primary_regression_v2'
TURNS=ROUND/'extension_turn_effect_replay_v1'

def model_id(which):
    return f'af2_model{which}' if str(which).isdigit() else str(which)

def tsv(path,data):
    with path.open('x',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(data[0]),delimiter='\t')
        writer.writeheader()
        writer.writerows(data)

def load_pairs(score, validator, registration=None):
    proof=read(score/'receipt.json')
    validation=read(validator)
    table=score/'paired_scores.jsonl.gz'
    config=Path(proof['source'])
    assert sha(table)==proof['table_sha256']==validation['score_table_sha256']
    assert sha(config)==proof['source_sha256']
    inputs=defaultdict(dict)
    for row in rows(config):
        k=row['target_id'];m=row['mode']
        assert m not in inputs[k]
        inputs[k][m]=row
    result={}
    with gzip.open(table,'rt') as stream:
        for line in stream:
            item=json.loads(line)
            key=item['target_id']
            assert key not in result and set(inputs[key])=={'single','msa'}
            for mode in inputs[key]:
                assert inputs[key][mode]['coordinate_sha256']==item['prediction_sha256'][mode]
            common=item['common']['0']
            thin={}
            for mode in ('single','msa'):
                src=common['models'][mode]
                c8=src['contact']['8']
                thin[mode]=dict(secondary={k:dict(exact=src['secondary'][k]['exact']) for k in ('q3','q8')},
                    contact={'8':dict(classification_and_top_k={'long':{'contact_mcc':c8['classification_and_top_k']['long']['contact_mcc']}},
                    complete_rank_ap={'long':c8['complete_rank_ap']['long']})})
            item={k:item[k] for k in ('family_id','truth_array_sha256','structure','structure_common_ca_positions')}
            item['common']={'0':dict(ss_positions=common['ss_positions'],contact_positions=common['contact_positions'],models=thin)}
            result[key]=(item,inputs[key])
    assert len(result)==proof['n']==validation['targets']
    if registration is not None:
        assert sha(validator)==registration['independent_receipt_sha256']
        assert sha(score/'receipt.json')==registration['scores_receipt_sha256']
    return result,dict(validator=str(validator),validator_sha256=sha(validator),table=str(table),table_sha256=sha(table))

def assemble_group(model,seed,registered,seals):
    if (model,seed)==(BASELINE,20260912):
        pairs,bind=load_pairs(LEGACY,LEGACY/'independent_validation/receipt.json')
        v=TURN_LEGACY/'independent_effect_validation/receipt.json'
        source=TURN_LEGACY
        bindings=[bind]
    else:
        directory=B5 if model.startswith('af2_model') else B6
        prefix=f'model{model[9:]}_seed{seed}_block' if model.startswith('af2_model') else f'{model}_seed{seed}_block'
        pairs={}
        bindings=[]
        for d in sorted(directory.glob(prefix+'*')):
            receipt=d/'completion.json'
            if not receipt.exists():
                continue
            x=read(receipt)
            if not x['formal']:
                continue
            assert model_id(x['model'])==model and int(x['seed'])==seed
            data,bind=load_pairs(d/'scores',d/'independent/receipt.json',x)
            assert not set(data)&set(pairs),d
            pairs.update(data)
            bindings.append(bind)
        if set(pairs)!=registered:
            raise ValueError(f'{model} seed {seed}: verified pair count {len(pairs)}/{len(registered)}')
        if model.startswith('af2_model'):
            job=TURNS/f'b5_{model[4:]}_seed{seed}'
            source=job/'effects'
        else:
            name=f'{model}_seed{seed}_full_turn'
            job=TURNS/f'b6_{name}'
            source=(B6/name)/'effects'
        v=job/'independent_validation/receipt.json'
        seal=read(job/'completion.json')
        assert sha(v)==seal['verification_sha256']
    if seals is not None:v=seals/f'{model}_seed{seed}'/'receipt.json'
    valid=read(v)
    if seals is not None:
        assert valid['native_target_counts_sha256']==sha(source/'native_target_counts.json')
    assert valid['status']=='PASS_INDEPENDENT_WINDOW_COUNTS_AND_PAIRED_EFFECTS'
    assert sha(source/'receipt.json')==valid['scoring_receipt_sha256']
    assert sha(source/'effects.json')==valid['effects_sha256']
    turns=read(source/'native_target_counts.json')
    assert set(pairs)==set(turns)==registered
    return pairs,turns,dict(paired_batches=bindings,turn_replay=str(v),turn_replay_sha256=sha(v),
        turn_counts=str(source/'native_target_counts.json'),turn_counts_sha256=sha(source/'native_target_counts.json'))

def value_pair(observation,counts,mode):
    res=observation['common']['0']['models'][mode]
    contacts=res['contact']['8']
    structure=observation['structure'][mode]
    suffix='msa' if mode=='msa' else 'single'
    return {
        'q3_exact':res['secondary']['q3']['exact'],
        'q8_exact':res['secondary']['q8']['exact'],
        'long_contact_mcc_8A':contacts['classification_and_top_k']['long']['contact_mcc'],
        'long_contact_ap_8A':contacts['complete_rank_ap']['long'],
        'tm_norm_experimental':structure['native']['tm_score'],
        'mapped_ca_lddt':structure['mapped_common']['lddt_ca'] if structure['mapped_common'] else None,
        'turn_exact_start_subtype_recall':counts.get('C_'+suffix,0)/counts['P'] if counts.get('P',0) else None,
        'turn_exact_start_detection_recall':counts.get('D_'+suffix,0)/counts['P'] if counts.get('P',0) else None,
    }

def get_positions(obs):
    base=obs['common']['0']
    return {'ss':set(base['ss_positions']),'contacts':set(base['contact_positions']),
            'ca':set(obs['structure_common_ca_positions'])}

def join_metrics(model,reference,models_data,ref_data,truth,sequence):
    # Reuse subject-level scores exactly on matching support, recompute only differences.
    a,b=model['pair'],reference['pair']
    shared_a,shared_b=get_positions(a),get_positions(b)
    shared={k:shared_a[k]&shared_b[k] for k in shared_a}
    statuses={k:shared_a[k]!=shared_b[k] for k in shared}
    pair_a,pair_b=model['values'],reference['values']
    if not any(statuses.values()):
        return pair_a,pair_b,shared
    assert sha(truth['array'])==truth['array_sha256']
    with np.load(truth['array'],allow_pickle=False) as data:
        y,ca,cb=[data[k] for k in ('q8','ca','contact_xyz')]
    def recompute(source,values):
        out={}
        axis=np.arange(1,len(sequence)+1)
        masks={k:np.isin(axis,sorted(v)) for k,v in shared.items()}
        for mode,row in source.items():
            lab,c_alpha,c_beta,_=load_cell(row,sequence)
            val=dict(values[mode])
            if statuses['ss']:
                m=masks['ss']
                for k in ('q3','q8'):
                    map_=MAPS[k]
                    z=metric(np.asarray([map_.get(x,'?') for x in y]),np.asarray([map_.get(x,'?') for x in lab]),m,axis,k)
                    val[k+'_exact']=z['exact']
            if statuses['contacts']:
                z=contact_scores(masks['contacts'],cb,c_beta,len(sequence))['8']
                for name,value in [('long_contact_mcc_8A',z['classification_and_top_k']['long']['contact_mcc']),
                                   ('long_contact_ap_8A',z['complete_rank_ap']['long'])]:
                    val[name]=None if not np.isfinite(value) else float(value)
            if statuses['ca']:
                m=masks['ca']
                val['mapped_ca_lddt']=native_geometry(ca[m].astype(float),c_alpha[m].astype(float))['lddt_ca'] if m.sum()>=3 else None
            out[mode]=val
        return out
    return recompute(models_data,pair_a),recompute(ref_data,pair_b),shared

def one_row(row,model,seed,metric_id,values,counts,support,reference=None):
    a=values['single'][metric_id]
    b=values['msa'][metric_id]
    effect=(b-a) if a is not None and b is not None else None
    level='truth_positive' if metric_id.startswith('turn') else 'ss' if metric_id.startswith('q') else 'contacts' if metric_id.startswith('long') else 'ca' if metric_id=='mapped_ca_lddt' else 'native_truth'
    target=row['target_id']
    raw_p=counts.get('P',0)
    n=raw_p if level=='truth_positive' else len(support[level]) if level in support else ''
    r1,r2=(reference['single'][metric_id],reference['msa'][metric_id]) if reference else (None,None)
    value=(effect-(r2-r1)) if (reference and effect is not None and r1 is not None and r2 is not None) else effect if reference is None else None
    outcome='VALID' if value is not None else 'NO_TRUTH_POSITIVE' if level=='truth_positive' and not raw_p else 'UNDEFINED_METRIC_OR_SHARED_SUPPORT'
    return dict(model=model,seed=seed,h_domain=row['family_id'],target_id=target,
        subset='original200' if row['original_200']=='1' else 'added208',cath_class=row['family_id'].split('.')[0],
        metric=metric_id,support_type=level,n_support=n,single_score=a,msa_score=b,reference_single_score=r1,reference_msa_score=r2,
        estimate=value,status=outcome,comparison='interaction_vs_af2_model1' if reference else 'within_model')

def main(a):
    plan=read(SEAL)
    roster={row['target_id']:row for row in rows(ROSTER)}
    registered=set(roster)
    endpoints=plan['primary_endpoints']+['turn_exact_start_detection_recall']
    found={}
    selected=[(BASELINE,20260912)] if a.legacy_smoke else [(m,s) for m in plan['models'] for s in plan['seeds']]
    verification=[]
    for m,s in selected:
        pairs,turns,evidence=assemble_group(m,s,registered,a.turn_source_seals)
        packed={}
        for t,(x,input_pair) in pairs.items():
            raw=turns[t]
            packed[t]=dict(pair=x,counts=raw,source=input_pair,values={mode:value_pair(x,raw,mode) for mode in ('single','msa')})
        found[m,s]=packed
        verification.append(dict(model=m,seed=s,**evidence))
    truths=TRUTH/'truth_array_bindings.json'
    assert sha(truths)==read(TRUTH/'receipt.json')['array_bindings_sha256']
    experiment=read(truths)
    results=[]
    support_checks=[]
    for model,seed in selected:
        for t,row in roster.items():
            item=found[model,seed][t]
            support=get_positions(item['pair'])
            for m in endpoints:
                results.append(one_row(row,model,seed,m,item['values'],item['counts'],support))
            if model==BASELINE:
                continue
            ref=found[BASELINE,seed][t]
            assert item['pair']['truth_array_sha256']==ref['pair']['truth_array_sha256']==experiment[t]['array_sha256']
            assert item['counts'].get('P',0)==ref['counts'].get('P',0)
            vala,valb,common=join_metrics(item,ref,item['source'],ref['source'],experiment[t],row['sequence'])
            for m in endpoints:
                results.append(one_row(row,model,seed,m,vala,item['counts'],common,valb))
            masks=[dict(mask=k,indices=sorted(vals)) for k,vals in common.items()]
            support_checks.append(dict(model=model,seed=seed,target_id=t,common_masks=masks))
    a.out.mkdir()
    tsv(a.out/'primary_cells.tsv',results)
    (a.out/'source_checks.json').write_text(json.dumps(verification,indent=2))
    with gzip.open(a.out/'four_mode_common_masks.jsonl.gz','wt') as dest:
        for line in support_checks:
            dest.write(json.dumps(line)+'\n')
    result=dict(status='LEGACY_INPUT_SMOKE_ONLY' if a.legacy_smoke else 'REGISTERED_PRIMARY_CELLS_READY_FOR_STATISTICS',
                groups=len(selected),registered_targets=len(roster),metric_cells=len(results),interaction_mask_cards=len(support_checks),
                plan_sha256=sha(SEAL),script_sha256=sha(Path(__file__)),primary_cells_sha256=sha(a.out/'primary_cells.tsv'),
                source_checks_sha256=sha(a.out/'source_checks.json'),masks_sha256=sha(a.out/'four_mode_common_masks.jsonl.gz'),
                scope='Primary endpoints and detection companion. Separate per-class and threshold sensitivities preserve model-specific supports.')
    (a.out/'receipt.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--legacy-smoke',action='store_true')
    parser.add_argument('--turn-source-seals',type=Path)

    args=parser.parse_args()
    assert args.legacy_smoke or args.turn_source_seals is not None
    main(args)
