"""Build frozen per-target TS115 and CATH408 metric inputs, including the shared masks."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
from Bio.SeqUtils import seq1
from scipy.spatial.distance import pdist

from run_b1_frozen_cpu_msa_v2 import A, B, E, FA, P, R, S, json0, meta, records, sha
sys.path[:0] = [str(A/'scripts'), str(P/'scripts'), str(R/'src')]
from build_bridge_and_ts115_v2 import axes, contact, label_tab, legacy, p5, rows, ss_metrics
from ss_upper_limit import constants, phase3
from u8_all_conditions_multimetric import data as cath_array

DSSP = E/'mkdssp'
USALIGN = Path('./external/home/.local/bin/USalign')
CANONICAL_Q8 = set('HBEGITSC')
CATH_MODELS = ('single_r4','msa_r4','esmfold_r4')
TS_KEYS = ('single_sequence','msa','esmfold')
LOCAL = ('single_r4','msa_r4','archived_esmfold')
ARCHIVED = ('archived_single_r1','archived_online_msa_r3','archived_esmfold')
PROTOCOL = ('msa_r4','archived_online_msa_r3')
ALL_ARMS = tuple(dict.fromkeys((*LOCAL,*ARCHIVED)))
OBS = P/'figure2_primary_r4_panels_v1/observations.tsv'
ROSTER = P/'frozen/parent/family_roster.tsv'
DISPLAY = S/'supplementary/data/cath408_primary/crossbench_plot_values.tsv'
FIXED = P/'crossbench_fixed_support_interactions_v1'
CAT_CACHE = P/'temporal_cell_arrays_v1/structures'
_TSBUNDLES = {}
_CAT = {}
_TSSOURCE = {}
SEQUENCES = dict(records(FA))

@dataclass
class Track:
    state: dict
    confidence: dict
    coords: dict
    path: Path
    sources: list

def observed_sequence(path, wanted, expected):
    model = p5._parse_structure(path)
    c = p5._get_chain(model, wanted)
    residues = phase3._polymer_residues(c)
    remap = {}
    for r in residues:
        i = r.id[1]
        assert r.id[2]==' ' and 1 <= i <= len(expected) and i not in remap, (path,r.id)
        remap[i] = seq1(r.resname)
    assert set(remap)==set(range(1,len(expected)+1))
    assert ''.join(remap[i] for i in range(1,len(expected)+1))==expected, path
    return model,c

def new_track(target, arm, seq):
    f = _TSSOURCE[arm][target]
    p, scores = (Path(f[k]['path']) for k in ('pdb','scores'))
    assert all(sha(Path(i['path']))==i['sha256'] for i in f.values()),f
    model, chain = observed_sequence(p, 'A', seq)
    paired = phase3._extract_plddt(chain)
    j = json0(scores)
    assert len(j['plddt'])==len(seq) and min(j['plddt'])>=0 and max(j['plddt'])<=100
    assert all(abs(paired[i]-j['plddt'][i-1])<=0.011 for i in paired)
    states = phase3._assign_dssp(model, p, chain.id, str(DSSP))
    coord = axes(p, None, chain.id, seq, False)
    return Track(states, paired, coord, p, list(f.values()))

def old_tsu(target, bundle, seq):
    p = bundle['preds'][target]
    table = bundle['path'].dssp_af2/(target+'.tsv')
    states = label_tab(table)
    assert ''.join(states[i]['seqres_aa'] for i in range(1,len(seq)+1))==seq
    conf = {i:float(row['plddt']) for i,row in states.items() if row['plddt']}
    return Track(states, conf, axes(p,None,bundle['chain'],seq,False), p,[meta(p),meta(table)])

def normalized_xyz(path, seq):
    structure = p5._parse_structure(path)
    c = list(structure.get_chains())
    assert len(c)==1, path
    return axes(path,None,c[0].id,seq,False)

def cat_track(key,seq,wanted):
    base = CAT_CACHE/key[:2]/key
    receipt = base/'receipt.json'
    j = json0(receipt)
    p = Path(j['pdb'])
    assert sha(p)==j['pdb_sha']
    assert wanted is None or j['pdb_sha']==wanted
    s,q8,_,conf = cath_array(key)
    assert s==seq
    states = {i:dict(q8=j,q5=constants.Q8_TO_Q5[j],q3=constants.Q8_TO_Q3[j])
              for i,j in enumerate(q8,1) if j in CANONICAL_Q8}
    cf = {i:float(j) for i,j in enumerate(conf,1) if np.isfinite(j)}
    return Track(states,cf,normalized_xyz(p,seq),p,[meta(p),meta(receipt),meta(base/'residues.npz')])

def valid(track):
    return {i for i,v in track.state.items() if v['q8'] in CANONICAL_Q8 and v.get('modeled','true').lower()=='true'}

def geometry_ca(track):
    return {i for i,xyz in track.coords.items() if xyz[0] is not None}

def write_ca(file,track,idx,seq):
    from Bio.Data.PDBData import protein_letters_1to3
    for i,k in enumerate(idx,1):
        x,y,z = track.coords[k][0]
        aa = protein_letters_1to3[seq[k-1]].upper()
        file.write(f'ATOM  {i:5d}  CA  {aa:3s} A{k:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n')
    file.write('TER\nEND\n')

def geo(tr, pr, idx, seq):
    if len(idx)<3:
        return {'n':len(idx),'TM':None,'lddt_ca':None,'lddt_pairs':0,'lddt_credit':0,'usalign_stdout':None}
    scratch=B/'score_tmp'
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        q, v = [Path(tmp)/n for n in ('model.pdb','truth.pdb')]
        for f,track in ((q,pr),(v,tr)):
            with f.open('w') as handle:
                write_ca(handle,track,idx,seq)
        stdout = subprocess.check_output([str(USALIGN),str(q),str(v)],text=True,timeout=150)
    m = re.findall(r'TM-score=\s*([\d.]+) \(normalized by length of Structure_2:',stdout)
    assert len(m)==1
    x,y = (pdist(np.vstack([track.coords[i][0] for i in idx])) for track in (tr,pr))
    nearby=(x>0)&(x<15)
    err=np.abs(x[nearby]-y[nearby])
    credit=sum(int((err<d).sum()) for d in (.5,1,2,4))
    return dict(n=len(idx),TM=float(m[0]),lddt_ca=credit/(4*len(err)) if len(err) else None,
                lddt_pairs=len(err), lddt_credit=credit, usalign_stdout=stdout)

def raw_score(tr, models, use, thr, seq):
    selected = [models[m] for m in use]
    ss = valid(tr).intersection(*(valid(x) for x in selected))
    if thr is not None:
        ss = {i for i in ss if all(x.confidence.get(i,-1)>=thr for x in selected)}
    cb = sorted(i for i in ss if all(i in t.coords and t.coords[i][1] is not None for t in (tr,*selected)))
    ca = sorted(set(ss).intersection(*(geometry_ca(t) for t in (tr,*selected))))
    ss = sorted(ss)
    return dict(positions_SS=ss,positions_contact=cb,positions_CA=ca, scores={
        m:dict(SS=ss_metrics(tr.state,models[m].state,ss),contact=contact(tr.coords,models[m].coords,cb),
          geometry=geo(tr,models[m],ca,seq)) for m in use})

def cath_job(target):
    d = _CAT[target]; r = d['roster']; seq = r['sequence']
    assert sha_sequence(seq)==r['sequence_sha256']
    tr = cat_track(d['truth'],seq,None)
    mod = {m:cat_track(d[m]['pred_key'],seq,d[m]['coordinate_sha256']) for m in CATH_MODELS}
    masks = {n:raw_score(tr,mod,CATH_MODELS,t,seq) for n,t in (('joint_unfiltered',None),('joint_plddt50',50))}
    for m in CATH_MODELS:
        masks['native_'+m] = raw_score(tr,mod,(m,),None,seq)
        masks['native_'+m]['archived_geometry_comparator'] = {k:d[m][k] for k in ('tm_score','lddt_ca')}
    return dict(dataset='CATH408',target=target,sequence_sha=sha_sequence(seq),models={k:v.sources for k,v in mod.items()},truth=tr.sources,masks=masks)

def sha_sequence(seq):
    import hashlib
    return hashlib.sha256(seq.encode()).hexdigest()

def ts_job(target):
    seq=SEQUENCES[target]
    anchor=_TSBUNDLES['msa']
    b = anchor['meta'][target]
    assert b['sequence']==seq
    p=anchor['truths'][target]; table=anchor['path'].dssp_pdb/(target+'.tsv')
    states=label_tab(table)
    assert ''.join(states[i]['seqres_aa'] for i in range(1,len(seq)+1))==seq
    truth=Track(states,{},axes(p,b.get('asym_id'),p5._normalize_chain_id(b.get('auth_asym_id')),seq,True),p,[meta(p),meta(table)])
    for bundle in _TSBUNDLES.values():
        assert sha(bundle['truths'][target])==truth.sources[0]['sha256']
        assert label_tab(bundle['path'].dssp_pdb/(target+'.tsv'))==states
    models={local:old_tsu(target,_TSBUNDLES[k],seq) for k,local in zip(TS_KEYS,ARCHIVED)}
    models.update({arm:new_track(target,arm,seq) for arm in LOCAL[:2]})
    use = [('joint_unfiltered',LOCAL,None),('joint_plddt50',LOCAL,50),
           ('protocol_common_unfiltered',PROTOCOL,None),('protocol_common_plddt50',PROTOCOL,50),
           ('archived_joint_unfiltered',ARCHIVED,None),('archived_joint_plddt50',ARCHIVED,50),
           ('new_historical_esmfold_unfiltered',('msa_r4','archived_online_msa_r3','archived_esmfold'),None),
           ('new_historical_esmfold_plddt50',('msa_r4','archived_online_msa_r3','archived_esmfold'),50)]
    masks={name:raw_score(truth,models,mods,thr,seq) for name,mods,thr in use}
    for m in ALL_ARMS:
        masks['native_'+m]=raw_score(truth,models,(m,),None,seq)
    return dict(dataset='TS115',target=target,sequence_sha=sha_sequence(seq),models={k:v.sources for k,v in models.items()},truth=truth.sources,masks=masks)

def prepare_cath():
    roster={r['target_id']:r for r in rows(ROSTER)}
    assert len(roster)==408
    assert sha(OBS)==json0(OBS.parent/'receipt.json')['outputs'][OBS.name]
    z={(r['target'],r['model']):r for r in rows(OBS)}
    assert len(z)==1224
    p=P/'u8_uniform_publication_v1'
    for f in sorted(p.glob('batch_*/eight_endpoints.tsv')):
        assert sha(f) in json.dumps(json0(f.parent/'receipt.json')),f
        for r in rows(f):
            t,m=r['target'],r['condition']
            if m not in CATH_MODELS:
                continue
            a=z[t,m]
            assert a['coordinate_sha256']==r['coord_sha']
            r.update(a)
            td=_CAT.setdefault(t,dict(roster=roster[t],truth=r['truth_key']))
            assert m not in td and td['truth']==r['truth_key'],(t,m)
            td[m]=r
    assert set(_CAT)==set(roster)
    return sorted(roster)

def prepare_ts():
    for model in TS_KEYS:
        _TSBUNDLES[model]=legacy['bundle']('ts115_run',model)
        assert set(SEQUENCES)<=set(_TSBUNDLES[model]['preds'])
    for arm in LOCAL[:2]:
        f=B/arm/'arm_receipt.json'
        obj=json0(f)
        assert obj['exit_code']==0
        _TSSOURCE[arm]=obj['target_outputs']
        assert set(_TSSOURCE[arm])==set(SEQUENCES)
    assert len(SEQUENCES)==82
    return sorted(SEQUENCES)

def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cohort',choices=['CATH408','TS115'])
    p.add_argument('--limit',type=int)
    p.add_argument('--workers',type=int,default=12)
    a=p.parse_args()
    assert 1<=a.workers<=32
    (B/'score_tmp').mkdir(exist_ok=True)
    assert 'version 4.6.1' in subprocess.check_output([str(DSSP),'--version'],text=True)
    ids = (prepare_cath() if a.cohort=='CATH408' else prepare_ts())[:a.limit or None]
    fn = cath_job if a.cohort=='CATH408' else ts_job
    tag = a.cohort+('_development_'+str(a.limit) if a.limit else '')
    output = B/(tag+'_endpoint_values_v1.jsonl.gz')
    with output.open('xb') as raw, gzip.open(raw,'wt',compresslevel=3) as f, ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,j in enumerate(pool.map(fn,ids,chunksize=1),1):
            f.write(json.dumps(j,ensure_ascii=False,allow_nan=False)+'\n')
            if i%20==0:
                print(a.cohort,i,len(ids),flush=True)
    from run_b1_frozen_cpu_msa_v2 import record
    record(B/(tag+'_endpoint_receipt_v1.json'),dict(current_coordinates_and_mask_records=len(ids),
        generated=meta(output), code=meta(Path(__file__)), tools=[meta(DSSP),meta(USALIGN)],
        source=[meta(OBS),meta(ROSTER)] if a.cohort=='CATH408' else [meta(FA),*[meta(B/arm/'arm_receipt.json') for arm in LOCAL[:2]]]))
if __name__=='__main__':
    main()
