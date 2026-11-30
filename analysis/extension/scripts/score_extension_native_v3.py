"""Score verified AF2 predictions against the frozen CATH408 references."""
from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import argparse,csv,gzip,hashlib,json,math,sys
import numpy as np
from Bio.PDB import PDBParser,MMCIFParser

ROUND=Path(__file__).resolve().parents[1]
PROJECT=ROUND.parent.parent
PRIOR=PROJECT/'postprocessed_20261119/cath408_uniform_msa_bench_turn_20261119_r01'
sys.path[:0]=[str(PRIOR/'scripts'),str(PROJECT/'src'),str(PROJECT/'homologous_structure_ceiling')]
from score_benchmark_secondary import metric
from ss_upper_limit import constants,phase5
from run_experiment import _average_precision

TRUTH=ROUND/'extension_truth_bindings_v1'
MAPS={'q3':constants.Q8_TO_Q3,'q5':constants.Q8_TO_Q5,'q8':{s:s for s in constants.Q8_STATES}}
RANGES={'all':(6,None),'short':(6,12),'medium':(12,24),'long':(24,None)}

def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def rows(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt') as handle:
        return list(csv.DictReader(handle,delimiter='\t'))

def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(np.integer,)):
        return int(value)
    if isinstance(value,(float,np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value,(np.ndarray,list,tuple)):
        return [clean(v) for v in value]
    return value

def bootstrap_truth():
    original=PRIOR/'temporal_cell_arrays_v1'
    index={}
    for path in sorted(original.glob('batch_*/source_bindings.tsv')):
        for row in rows(path):
            if row['period']!='post' or row['condition']!='truth':
                continue
            t=row['target']
            assert t not in index
            key=row['key']
            receipt=original/'structures'/key[:2]/key/'receipt.json'
            actual=read(receipt)
            assert actual['cache_key']==key and actual['pdb_sha']==row['pdb_sha']
            assert actual['sequence_sha256']==row['sequence_sha'] and actual['state']=='PASS'
            assert sha(actual['labels'])==actual['labels_sha']
            index[t]=dict(array=actual['labels'],array_sha256=actual['labels_sha'],coordinate=actual['pdb'],
                          coordinate_sha256=actual['pdb_sha'],sequence_sha256=row['sequence_sha'],
                          source_receipt=str(receipt),source_receipt_sha256=sha(receipt))
    assert len(index)==408
    truth_windows=ROUND.parent/'local_workspace_retention_v1/tree/work/upper-v6-all38/inputs/turn408_primary_delivery_v2/turn408_primary_v2/turn_windows.tsv.gz'
    assert sha(truth_windows)=='4823a7fb434588824a1c4037d6daf75b7b6fab8c1e8d946a1e601841da451ba1'
    TRUTH.mkdir()
    (TRUTH/'truth_array_bindings.json').write_text(json.dumps(index,indent=2))
    receipt=dict(status='BOUND_408_TRUTH_DSSP_COORDINATE_ARRAYS_AND_TURN',targets=len(index),
                 intervals=str(truth_windows),intervals_sha256=sha(truth_windows),
                 array_bindings_sha256=sha(TRUTH/'truth_array_bindings.json'),script_sha256=sha(Path(__file__)))
    (TRUTH/'receipt.json').write_text(json.dumps(receipt,indent=2))

def contact_scores(positions,truth_xyz,pred_xyz,length):
    indices=np.flatnonzero(positions)
    t=truth_xyz[indices]
    x=pred_xyz[indices]
    i,j=np.triu_indices(len(indices),1)
    sep=indices[j]-indices[i]
    d1=np.linalg.norm(t[i]-t[j],axis=1)
    d2=np.linalg.norm(x[i]-x[j],axis=1)
    scores={}
    for cutoff in (8,6,10,12):
        result=phase5.compute_contact_metrics(seq_indices=indices,truth_coords=t,pred_coords=x,
            sequence_length=length,distance_cutoff=float(cutoff),min_sequence_separation=6)
        aps={}
        for name,(lower,upper) in RANGES.items():
            selected=sep>=lower
            if upper is not None:
                selected &= sep<upper
            aps[name]=_average_precision((d1[selected]<=cutoff).tolist(),d2[selected])
        scores[str(cutoff)]=dict(classification_and_top_k=result['range_metrics'],complete_rank_ap=aps)
    return scores

def turn_counts(truth_rows,pred_rows):
    assert len(truth_rows)==len(pred_rows)
    hist=Counter()
    for a,b in zip(truth_rows,pred_rows):
        assert a['start']==b['window_start_1based'] and a['fourmer']==b['window_seq']
        y,x=a['truth_label'],b['turn18_or_other'] if b['label']=='turn' else b['label']
        hist[y,x]+=1
    known=sum(n for (y,x),n in hist.items() if y!='unknown')
    positives=sum(n for (y,x),n in hist.items() if y not in ('unknown','non_turn'))
    detected=sum(n for (y,x),n in hist.items() if y not in ('unknown','non_turn') and x not in ('unknown','non_turn'))
    strict=sum(n for (y,x),n in hist.items() if y==x and y not in ('unknown','non_turn'))
    assert 0<=strict<=detected<=positives<=known<=len(truth_rows)
    return dict(windows=len(truth_rows),known_truth=known,truth_positives=positives,detected=detected,strict=strict,
                confusion=[dict(truth=y,predicted=x,count=n) for (y,x),n in sorted(hist.items())])

def one(job):
    record,truth,source,truth_turn,pred_turn=job
    target=record['target_id']
    path=Path(record['coordinate'])
    assert sha(path)==record['coordinate_sha256'] and sha(source['label_source'])==source['dssp_labels_sha256']
    assert sha(truth['array'])==truth['array_sha256'] and truth['sequence_sha256']==record['sequence_sha256']
    with np.load(truth['array'],allow_pickle=False) as data:
        y=data['q8']
        truth_xyz=data['contact_xyz']
        sequence=data['sequence'].item()
    pred=rows(source['label_source'])
    assert ''.join(row['aa'] for row in pred)==sequence
    x=np.asarray([row['q8'] or '?' for row in pred])
    parser=MMCIFParser(QUIET=True) if path.suffix.lower()=='.cif' else PDBParser(QUIET=True)
    chain=list(parser.get_structure(target,str(path))[0])
    assert len(chain)==1
    residue=list(chain[0])
    confidence=np.asarray([item['CA'].bfactor for item in residue])
    assert len(confidence)==len(sequence)
    coords={x.id[1]:(x['CB'] if 'CB' in x else x['CA']).coord for x in residue} if path.suffix.lower()=='.cif' else phase5._extract_predicted_contact_coordinates(path,None)
    pred_xyz=np.full((len(sequence),3),np.nan,np.float32)
    for n,xyz in coords.items():
        pred_xyz[n-1]=xyz
    mask=(y!='?')&(x!='?')
    axis=np.arange(1,len(sequence)+1)
    finite=np.isfinite(truth_xyz).all(axis=1)&np.isfinite(pred_xyz).all(axis=1)
    scores=[]
    by_mask={}
    for threshold in (0,50,70,80,90):
        sub=mask&(confidence>=threshold)
        ss={}
        for scheme,mapping in MAPS.items():
            mapped_y=np.asarray([mapping.get(v,'?') for v in y])
            mapped_x=np.asarray([mapping.get(v,'?') for v in x])
            ss[scheme]=metric(mapped_y,mapped_x,sub,axis,scheme)
        pos=sub&finite
        key=pos.tobytes()
        if key not in by_mask:
            by_mask[key]=contact_scores(pos,truth_xyz,pred_xyz,len(sequence))
        scores.append(dict(threshold=threshold,ss_positions=axis[sub],contact_positions=axis[pos],secondary=ss,contact=by_mask[key]))
    return clean(dict(target_id=target,model=record['model'],seed=int(record['seed']),mode=record['mode'],
        prediction_sha256=record['coordinate_sha256'],truth_array_sha256=truth['array_sha256'],
        label_sha256=source['dssp_labels_sha256'],turn=turn_counts(truth_turn,pred_turn),native=scores))

def score(args):
    label_dir,output=args.labels,args.out
    independent=label_dir/'independent_validation/receipt.json'
    if args.independent is not None:
        independent=args.independent
    verdict=read(independent)
    receipt=read(label_dir/'receipt.json')
    label_table=Path(receipt['labels_path'])
    assert verdict['differences']==0 and sha(label_table)==receipt['labels_sha256']==verdict['label_sha256']
    label_meta=read(label_dir/'protocol.json')
    provenance=Path(label_meta['source_table'])
    assert sha(provenance)==label_meta['source_table_sha256']
    model,seed,mode=map(str,label_meta['group'])
    records=[row for row in rows(provenance) if (row['model'],row['seed'],row['mode'])==(model,seed,mode)]
    prediction={row['target_id']:row for row in records}
    assert len(prediction)==len(records)==receipt['targets']
    geometry={row['target_id']:row for row in read(label_dir/'geometry_manifest.json')}
    binding=read(TRUTH/'receipt.json')
    tables=TRUTH/'truth_array_bindings.json'
    assert sha(tables)==binding['array_bindings_sha256']
    references=read(tables)
    assert sha(binding['intervals'])==binding['intervals_sha256']
    truth_turn=defaultdict(list)
    pred_turn=defaultdict(list)
    for row in rows(binding['intervals']):
        if row['target_id'] in prediction:
            truth_turn[row['target_id']].append(row)
    for row in rows(label_table):
        pred_turn[row['target_id']].append(row)
    jobs=[(v,references[t],geometry[t],truth_turn[t],pred_turn[t]) for t,v in sorted(prediction.items())]
    output.mkdir()
    with gzip.open(output/'native_scores.jsonl.gz','wt') as handle,ProcessPoolExecutor(max_workers=8) as pool:
        for result in pool.map(one,jobs,chunksize=4):
            handle.write(json.dumps(result,allow_nan=False)+'\n')
    summary=dict(status='NATIVE_SS_CONTACT_TURN_SCORED_PENDING_INDEPENDENT_SCORE_CHECK',n=len(jobs),
        score_table_sha256=sha(output/'native_scores.jsonl.gz'),truth_binding_sha256=sha(TRUTH/'receipt.json'),
        label_validation_sha256=sha(independent),script_sha256=sha(Path(__file__)),
        secondary_code_sha256=sha(metric.__code__.co_filename),contact_code_sha256=sha(phase5.__file__),
        ranked_ap_code_sha256=sha(_average_precision.__code__.co_filename),
        scope='Native SS, contact and TURN scores. Common-mask paired scores, structure scores and independent numerical checks remain separate.')
    (output/'receipt.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--freeze-truth',action='store_true')
    parser.add_argument('--labels',type=Path)
    parser.add_argument('--independent',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.freeze_truth:
        bootstrap_truth()
    else:
        score(args)
