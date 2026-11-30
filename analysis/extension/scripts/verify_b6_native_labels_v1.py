"""Check B6 TURN geometry from the original CIF and DSSP text."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,csv,hashlib,json,sys
from Bio.PDB import MMCIFParser

R=Path(__file__).resolve().parents[1]
OLD=R.parent.parent/'postprocessed_20261119/cath408_uniform_msa_bench_turn_20261119_r01'
sys.path.insert(0,str(OLD/'scripts'))
import verify_turn408_coordinates_recovered as replay

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def rows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream,delimiter='\t'))

def separate_dssp(path):
    active=False
    result={}
    for line in path.read_text().splitlines():
        if line.startswith('  #  RESIDUE'):
            active=True
        elif active and line[13]!='!':
            assert line[10]==' '
            key=int(line[5:10])
            assert key not in result
            result[key]=line[16] if line[16]!=' ' else '-'
    assert active
    return result

def geometry(job):
    args,manifest,records=job
    p=Path(manifest['label_source']).parent/'native.dssp'
    assert sha(p)==manifest['dssp_sha256']
    native=separate_dssp(p)
    for row in rows(manifest['label_source']):
        tag=native.get(int(row['seq_index']),'')
        assert row['raw_dssp']==tag,(p,row,tag)
        assert int(row['modeled'])==bool(tag)
    # The prior independent replay accepts a parser instance through this local binding.
    replay.PDBParser=MMCIFParser
    result=replay.calc(args)
    recovered=MMCIFParser(QUIET=True).get_structure('verify',str(args[2]))[0]
    residue=list(next(iter(recovered)))
    for st,keys,_,_,dssp,label in records:
        mapped=residue[st-1:st+3]
        assert len(mapped)==4
        eligible=all(i in native for i in range(st,st+4)) and all(a in x for x in mapped for a in ('N','CA','C'))
        if eligible:
            eligible=all(mapped[i]['C']-mapped[i+1]['N']<=2.0 for i in range(3))
        assert (label!='unknown')==eligible,(p,st,label,eligible)
        if eligible:
            assert dssp==''.join(native[i] for i in range(st,st+4))
    return result

def main(a):
    d=a.labels
    a.out.mkdir()
    seal=json.loads((d/'receipt.json').read_text())
    labeled=Path(seal['labels_path'])
    manifest_path=d/'geometry_manifest.json'
    assert sha(labeled)==seal['labels_sha256'] and sha(manifest_path)==seal['geometry_manifest_sha256']
    manifest={x['target_id']:x for x in json.loads(manifest_path.read_text())}
    raw={(x['target_id'],x['window_start_1based']):x for x in rows(d/'all_raw.tsv')}
    items=defaultdict(list)
    for x in rows(labeled):
        key=x['target_id'],x['window_start_1based']
        g=raw.pop(key)
        assert x['window_seq']==g['window_seq']
        label=x['turn18_or_other'] if x['label']=='turn' else x['label']
        items[key[0]].append((int(key[1]),g['structure_residue_ids4'],[x[k] for k in replay.ANGLES],x['ca1_ca4_angstrom'],x['raw_dssp4'],label))
    assert not raw and len(items)==len(manifest)==seal['targets']
    jobs=[]
    for t,data in items.items():
        assert [x[0] for x in data]==list(range(1,len(data)+1))
        m=manifest[t]
        args=t,m['role'],Path(m['source']),m['coordinates_sha256'],data
        jobs.append((args,m,data))
    with ProcessPoolExecutor(max_workers=8) as pool:
        validations=list(pool.map(geometry,jobs,chunksize=2))
    failures=sum(x['differences'] for x in validations)
    (a.out/'coordinate_checks.json').write_text(json.dumps(validations,indent=2))
    out=dict(status='PASS_B6_DSSP_AND_ORIGINAL_CIF_TURN_REPLAY' if not failures else 'FAIL_B6_CIF_TURN_REPLAY',
        targets=len(manifest),windows=sum(len(x) for x in items.values()),differences=failures,label_sha256=sha(labeled),
        label_receipt_sha256=sha(d/'receipt.json'),medoids_sha256=sha(replay.MED),script_sha256=sha(Path(__file__)),
        replay_source_sha256=sha(Path(replay.__file__)),checks_sha256=sha(a.out/'coordinate_checks.json'),
        scope='Original CIF coordinates, DSSP text to residue labels, backbone continuity, and independent vector projection and medoid assignment.')
    (a.out/'receipt.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out))
    assert not failures

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--labels',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args())
