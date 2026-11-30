"""Build a raw-coordinate, target-by-condition replay for U8E and its secondary/contact comparators."""
import gzip,json,re,subprocess,time,traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation
from single_added_gpu import B,rows,sha,save
from validate_reference408 import tab
D=B/'tertiary408_raw_coordinate_replay_v1'
O=B/'post408_tertiary_v1'
U=B/'u8_uniform_publication_v1'
RO={r['target_id']:r for r in rows(B/'frozen/parent/family_roster.tsv')}
US=Path('./external/home/.local/bin/USalign')
FIELDS=('tm_score','usalign_rmsd','usalign_aligned_length','matched_ca','backbone_ca_rmsd','gdt_ts','lddt_ca')
@lru_cache(128)
def read_ca(p):
    coords={};pairs=[]
    for line in p.read_text().splitlines():
        if line[:6] not in ('ATOM  ','HETATM') or line[12:16].strip()!='CA':continue
        k=(line[21],int(line[22:26]),line[26])
        if k in coords:continue
        xyz=[float(line[30:38]),float(line[38:46]),float(line[46:54])]
        coords[k]=xyz;pairs.append((k,xyz))
    return pairs
def geometry(x,y):
    centered=x-x.mean(0);v=y-y.mean(0)
    rot,_=Rotation.align_vectors(centered,v)
    dr=np.linalg.norm(rot.apply(v)-centered,axis=1)
    rd=pdist(x);mask=(rd>0)&(rd<15)
    ds=np.abs(rd[mask]-pdist(y)[mask])
    lddt=np.mean(np.searchsorted(-np.array([4.,2.,1.,.5]),-ds,side='left'))*.25 if len(ds) else None
    return dict(matched_ca=len(x),backbone_ca_rmsd=float(np.sqrt(dr@dr/len(dr))),gdt_ts=float(np.mean([np.mean(dr<k) for k in (1,2,4,8)])),lddt_ca=None if lddt is None else float(lddt))
def work(r):
    target=r['target'];meta=RO[target]
    raw=Path(meta['source_pdb']);norm=Path(meta['normalized_truth_pdb'])
    k=r['pred_key'];rec=B/'temporal_cell_arrays_v1/structures'/k[:2]/k/'receipt.json'
    rr=json.loads(rec.read_text());p=Path(rr['pdb']);hs=r['coord_sha']
    assert rr['cache_key']==k and rr['state']=='PASS' and rr['pdb_sha']==hs==sha(p)
    xa=read_ca(raw);ya=read_ca(p);xn=read_ca(norm)
    length=min(len(xa),len(ya));assert length>=3
    x=np.asarray([v for _,v in xa[:length]]);y=np.asarray([v for _,v in ya[:length]])
    mapped={}
    for key,ca in xn:
        assert key[2]==' ' and key[1] not in mapped
        mapped[key[1]]=ca
    pmap={}
    for key,ca in ya:
        assert key[2]==' ' and key[1] not in pmap
        pmap[key[1]]=ca
    ids=sorted(mapped.keys()&pmap.keys())
    assert len(ids)>=3
    xx=np.asarray([mapped[i] for i in ids]);yy=np.asarray([pmap[i] for i in ids])
    args=[str(US),str(p),str(raw)]
    stdout=subprocess.check_output(args,text=True,timeout=150)
    pair=re.search(r'Aligned length=\s*(\d+),\s*RMSD=\s*([\d.]+)',stdout)
    tm=re.findall(r'TM-score=\s*([\d.]+) \(normalized by length of Structure_2:',stdout)
    assert pair and len(tm)==1
    g=geometry(x,y);same=np.array_equal(x,xx) and np.array_equal(y,yy)
    g2=g if same else geometry(xx,yy)
    return dict(target=target,family=meta['family_id'],subset=r['subset'],condition=r['condition'],prediction=str(p),pred_sha=hs,raw_truth=str(raw),truth_sha=sha(raw),normalized_truth=str(norm),norm_sha=sha(norm),tm_score=float(tm[0]),usalign_aligned_length=int(pair[1]),usalign_rmsd=float(pair[2]),**g,query_mapped_n=len(ids),query_mapped_lddt=g2['lddt_ca'],query_mapped_rmsd=g2['backbone_ca_rmsd'],query_mapped_gdt=g2['gdt_ts'],source_prefix_identical=same,source_score_batch=r['batch'])
def official(parts,seen):
    pats=[(O,'archived200'),(O,'added208_*'),(O,'original200_msa*'),(B/'post408_tertiary_recovery_v1','original200_msa_r4'),(B/'post408_tertiary_recovered_register_v1','added208_msa_r1')]
    for root,pat in pats:
        for receipt in root.glob(pat+'/receipt.json'):
            if receipt in seen:continue
            f=receipt.parent/'target_coordinates.jsonl.gz'
            assert sha(f)==json.loads(receipt.read_text())['output_sha256']
            with gzip.open(f,'rt') as src:
                for line in src:
                    r=json.loads(line)
                    # Original archive includes online MSA; identity uses coordinate hash, never a condition name alone.
                    key=r['target_id'],r['condition'],r['prediction_sha256']
                    parts[key]=(r['source_native'],r['sequence_mapped'],str(receipt))
            seen.add(receipt)
def run():
    D.mkdir()
    protocol=O/'protocol.json';assert json.loads(protocol.read_text())['inputs'][str(US)]==sha(US)
    save(D/'protocol.json',dict(registered=4488,alignment='US-align TM normalized to experimental structure (Structure_2), native full-precision output. Raw CATH C-alpha encounter order in archived metric; additionally same query mapped positions, no pLDDT cutoff. lDDT reference neighbors 0 < d < 15 Angstrom, strict 0.5/1/2/4 differences.',sources={str(p):sha(p) for p in [US,protocol,Path(__file__),B/'frozen/parent/family_roster.tsv']},tolerance='numerical score 1e-8 and TM native printed precision; only compare identical input coordinate bytes'))
    source_seen=set();part_seen=set();got={};joined=set();archive={};batch=0;serial=0
    while len(joined)<4488:
        todo=[]
        for p in sorted(U.glob('batch_*/receipt.json')):
            if p in source_seen:continue
            f=p.parent/'eight_endpoints.tsv';assert sha(f)==json.loads(p.read_text())['sha']
            for r in rows(f):r['batch']=str(p);todo.append(r)
            source_seen.add(p)
        if todo:
            with ProcessPoolExecutor(8) as pool:
                for i in range(0,len(todo),160):
                    batch+=1;d=D/('batch_%03d'%batch);d.mkdir()
                    result=list(pool.map(work,todo[i:i+160],chunksize=3))
                    for r in result:
                        k=r['target'],r['condition'],r['pred_sha']
                        assert k not in got
                        got[k]=r
                    tab(d/'coordinates.tsv',result)
                    save(d/'receipt.json',dict(cells=len(result),output_sha=sha(d/'coordinates.tsv'),input_seals={q:sha(Path(q)) for q in sorted({r['source_score_batch'] for r in result})}))
        official(archive,part_seen)
        ready=sorted((got.keys()&archive.keys())-joined)
        if ready:
            checks=[]
            for k in ready:
                r=got[k];z,m,p=archive[k]
                err=max(abs(r[f]-float(z[f])) for f in FIELDS)
                assert err<1e-8,(k,err,[(f,r[f],z[f]) for f in FIELDS])
                if m['verified']:
                    assert r['query_mapped_n']==m['n']
                    for field,oldkey in [('query_mapped_lddt','lddt_ca'),('query_mapped_rmsd','backbone_ca_rmsd'),('query_mapped_gdt','gdt_ts')]:
                        assert abs(r[field]-m[oldkey])<1e-8,(k,field)
                checks.append(dict(target=k[0],condition=k[1],coordinate_hash=k[2],official_partition=p,max_diff=err,mapped_verified=m['verified']))
            serial+=1;d=D/('validation_%03d'%serial);d.mkdir();tab(d/'native_checks.tsv',checks)
            save(d/'receipt.json',dict(state='PASS',cells=len(checks),max_abs_diff=max(r['max_diff'] for r in checks),sha=sha(d/'native_checks.tsv'),parts={p:sha(Path(p)) for p in sorted({r['official_partition'] for r in checks})}))
            joined.update(ready)
        save(D/'progress.json',dict(raw_scores=len(got),crosschecked_native=len(joined),expected=4488))
        if len(joined)<4488:time.sleep(50)
    save(D/'receipt.json',dict(raw_scores=len(got),verified=len(joined),expected=4488))
if __name__=='__main__':
    try:run()
    except BaseException:
        save(D/'failure.json',dict(error=traceback.format_exc()));raise
