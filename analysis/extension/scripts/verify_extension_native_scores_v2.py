"""Independently replay leading SS, contact and TURN metrics for a B5 batch."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse,csv,gzip,hashlib,json,math
import numpy as np
from extension_contact_reference_v1 import squared_contact_pairs
from Bio.PDB import PDBParser,MMCIFParser
R=Path(__file__).resolve().parents[1]

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def rows(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt') as stream:
        return list(csv.DictReader(stream,delimiter='\t'))

def read(path):
    return json.loads(Path(path).read_text())

def compare(a,b,location):
    assert (a is None and b is None) or (a is not None and b is not None and abs(a-b)<=1e-12),(location,a,b)

def one(job):
    saved,record,truth,natural_windows,forecast_windows=job
    structure=Path(record['source'])
    assert sha(structure)==saved['prediction_sha256']==record['coordinates_sha256']
    expected=Path(truth['array'])
    assert sha(expected)==saved['truth_array_sha256']
    assert sha(record['label_source'])==saved['label_sha256']
    with np.load(expected,allow_pickle=False) as archive:
        reference=archive['q8']
        reference_xyz=archive['contact_xyz']
    labels=np.asarray([row['q8'] or '?' for row in rows(record['label_source'])])
    assert reference.size==labels.size
    q3={k:v for k,v in zip('HGIEBTSC','HHHEECCC')}
    parser=MMCIFParser(QUIET=True) if structure.suffix.lower()=='.cif' else PDBParser(QUIET=True)
    chain=next(iter(parser.get_structure('replay',str(structure))[0]))
    residues=list(chain)
    assert [x.id[1] for x in residues]==list(range(1,1+len(reference)))
    predicted_xyz=np.array([(x['CB'] if 'CB' in x else x['CA']).coord for x in residues],dtype='f4')
    plddt=np.array([x['CA'].bfactor for x in residues])
    comparisons=0
    for scored in saved['native']:
        mask=(reference!='?')&(labels!='?')&(plddt>=scored['threshold'])
        assert (np.where(mask)[0]+1).tolist()==scored['ss_positions']
        mask_contact=mask&np.isfinite(reference_xyz).all(axis=1)&np.isfinite(predicted_xyz).all(axis=1)
        indices=np.where(mask_contact)[0]
        assert (indices+1).tolist()==scored['contact_positions']
        pairs=[(a,b) for a,b in zip(reference[mask],labels[mask])]
        for name,hit in [('q8',sum(a==b for a,b in pairs)),('q3',sum(q3[a]==q3[b] for a,b in pairs))]:
            val=scored['secondary'][name]
            assert val['n']==len(pairs) and val['correct']==hit
            compare(val['exact'],hit/len(pairs) if pairs else None,(saved['target_id'],name))
            conf=np.asarray(val['confusion'])
            assert conf.sum()==len(pairs) and conf.trace()==hit
            comparisons+=3
        ii,jj=np.triu_indices(len(indices),1)
        i,j=indices[ii],indices[jj]
        span=j-i
        delta_y=reference_xyz[i]-reference_xyz[j]
        delta_x=predicted_xyz[i]-predicted_xyz[j]
        ydist=np.linalg.norm(delta_y,axis=1)
        xdist=np.linalg.norm(delta_x,axis=1)
        ysq=squared_contact_pairs(reference_xyz,indices)
        xsq=squared_contact_pairs(predicted_xyz,indices)
        for cutoff,stored in scored['contact'].items():
            d=float(cutoff)
            for key,view in [('all',span>=6),('short',(span>=6)&(span<12)),('medium',(span>=12)&(span<24)),('long',span>=24)]:
                y=ysq[view]<=d*d
                x=xsq[view]<=d*d
                target=stored['classification_and_top_k'][key]
                tp=int(np.count_nonzero(x&y))
                assert (target['candidate_pair_count'],target['true_contact_count'],target['predicted_contact_count'],target['shared_contact_count'])==(len(x),int(y.sum()),int(x.sum()),tp),(saved['target_id'],cutoff,key)
                ap_truth=ydist[view]<=d
                hits=np.flatnonzero(ap_truth[np.argsort(xdist[view],kind='stable')])+1
                ap=float(np.mean(np.arange(1,len(hits)+1)/hits)) if len(hits) else None
                compare(stored['complete_rank_ap'][key],ap,(saved['target_id'],cutoff,key,'AP'))
                comparisons+=5
    actual={int(x['window_start_1based']):(x['window_seq'],x['turn18_or_other'] if x['label']=='turn' else x['label']) for x in forecast_windows}
    assert len(actual)==len(forecast_windows)==len(natural_windows)
    counts=Counter()
    for window in natural_windows:
        fourmer,predicted=actual[int(window['start'])]
        assert fourmer==window['fourmer']
        counts[window['truth_label'],predicted]+=1
    assert counts=={(x['truth'],x['predicted']):x['count'] for x in saved['turn']['confusion']}
    positive={key for key in counts if key[0] not in ('unknown','non_turn')}
    assert saved['turn']['truth_positives']==sum(counts[key] for key in positive)
    assert saved['turn']['detected']==sum(counts[key] for key in positive if key[1] not in ('unknown','non_turn'))
    assert saved['turn']['strict']==sum(counts[key] for key in positive if key[0]==key[1])
    return comparisons+4

def main(a):
    a.out.mkdir()
    binding=read(R/'extension_truth_bindings_v1/receipt.json')
    assert sha(binding['intervals'])==binding['intervals_sha256']
    path=R/'extension_truth_bindings_v1/truth_array_bindings.json'
    assert sha(path)==binding['array_bindings_sha256']
    references=read(path)
    source=read(a.labels/'receipt.json')
    labeled=source['labels_path']
    assert sha(labeled)==source['labels_sha256']
    geom={row['target_id']:row for row in read(a.labels/'geometry_manifest.json')}
    summary=read(a.scores/'receipt.json')
    table=a.scores/'native_scores.jsonl.gz'
    assert sha(table)==summary['score_table_sha256']
    with gzip.open(table,'rt') as stream:
        values=[json.loads(l) for l in stream]
    ids={v['target_id'] for v in values}
    assert len(ids)==len(values)==summary['n'] and ids==set(geom)
    pool1,pool2=defaultdict(list),defaultdict(list)
    for row in rows(binding['intervals']):
        if row['target_id'] in ids:
            pool1[row['target_id']].append(row)
    for row in rows(labeled):
        pool2[row['target_id']].append(row)
    jobs=[(v,geom[v['target_id']],references[v['target_id']],pool1[v['target_id']],pool2[v['target_id']]) for v in values]
    with ProcessPoolExecutor(max_workers=8) as pool:
        checks=sum(pool.map(one,jobs,chunksize=4))
    result=dict(status='PASS_NATIVE_SS_MASK_CONTACT_COUNTS_AP_TURN_COUNTS',n=len(values),numeric_or_count_checks=checks,
        score_table_sha256=sha(table),labels_sha256=sha(labeled),script_sha256=sha(Path(__file__)),
        squared_distance_kernel_sha256=sha(Path(squared_contact_pairs.__code__.co_filename)),
        scope='Independent verification of residue masks, Q3 and Q8 exact, four cutoffs by four ranges of contact count and AP, and TURN confusion and recall counts. Extended secondary, contact top-k, structure and common-mask effects are not accepted by this receipt.')
    (a.out/'receipt.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--labels',type=Path,required=True)
    parser.add_argument('--scores',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args())
