"""Recompute SS benchmarks on native and three-model shared positions using archived DSSP tables."""
import csv
import gzip
import hashlib
import itertools
import json
import math
import os
import sys
import tomllib
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("./research")
BASE = Path(__file__).resolve().parents[1]
DEST = BASE/"crossbench_secondary_v1"
sys.path.insert(0,str(ROOT/"src"))
from ss_upper_limit import constants, phase5, secondary_metrics, sov
from ss_upper_limit.paths import build_paths
from crossbench_contact_ap_v2 import WS, sha

MODELS = ("single_sequence","msa","esmfold")
SCHEMES = ("q3","q5","q8")
THRESHOLDS = (0,50,70,80,90)


def jsonl(f,r):
    f.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")


def setup(ws,model):
    root = (ROOT if ws=="main_run" else ROOT/"ready_run" if ws=="ready_run" else ROOT/"benchmarks"/ws) if model=="single_sequence" else ROOT/("msa_runs" if model=="msa" else "esmfold_runs")/ws
    paths=build_paths(root)
    cfg=tomllib.loads((root/"config.toml").read_text())["evaluation"]
    sources={str(root/"config.toml"):sha(root/"config.toml")}
    native={}
    for scheme in SCHEMES:
        path=paths.reports/scheme/"pairwise_metrics.tsv"
        sources[str(path)]=sha(path)
        index=defaultdict(list)
        with path.open() as f:
            for r in csv.DictReader(f,delimiter="\t"):
                index[r["target_id"]].append(r)
        native[scheme]=index
    return paths,cfg,native,sources


def load_target(paths,t):
    result=[]
    sources={}
    for path in (paths.dssp_pdb,paths.dssp_af2):
        source=path/(t+".tsv")
        sources[str(source)]=sha(source)
        tab=phase5._load_dssp_table(path,t).set_index("seq_index").sort_index()
        assert tab.index.is_unique and len(tab)>0
        result.append(tab)
    truth,pred=result
    ix=truth.index.intersection(pred.index)
    assert len(ix) and (truth.loc[ix,"seqres_aa"]==pred.loc[ix,"seqres_aa"]).all()
    seq=str("".join(truth.seqres_aa))
    idx=np.asarray(ix,dtype=np.int64)
    keyhash=hashlib.sha256(np.asarray(truth.index,dtype="<i8").tobytes()+seq.encode()).hexdigest()
    return truth.loc[ix],pred.loc[ix],idx,keyhash,sources


def metric(y,p,valid,indices,scheme):
    states=constants.STATE_SETS[scheme]
    d={k:i for i,k in enumerate(states)}
    loc=np.flatnonzero(valid)
    v=indices[loc].astype("<i8")
    n=len(v)
    a=np.array([d[z] for z in y[loc]],dtype=int)
    b=np.array([d[z] for z in p[loc]],dtype=int)
    mx=np.bincount(a*len(d)+b,minlength=len(d)**2).reshape(len(d),len(d))
    t,h=mx.sum(axis=1),mx.sum(axis=0)
    k=int(mx.trace())
    support=(t+h)>0
    den=math.sqrt(float(n*n-t@t)*float(n*n-h@h))
    score=lambda x:float(x) if np.isfinite(x) else None
    frame=pd.DataFrame(mx,index=states,columns=states)
    info=score(secondary_metrics.information_index_from_confusion(frame)["information_index"]) if n else None
    # Project onto the real residue axis so reference gaps split segments.
    num=total=0.
    if n:
        span=int(v[-1]-v[0]+1)
        assert span<1000000
        full_y=[""]*span
        full_p=[""]*span
        flags=[False]*span
        for q,i in zip(loc,v-v[0]):
            flags[i]=True
            full_y[i]=y[q]
            full_p[i]=p[q]
        for l,r in phase5._contiguous_valid_chunks(flags):
            z=sov.compute_sov99(full_y[l:r],full_p[l:r],states)
            num+=z["numerator_total"]
            total+=z["denominator_total"]
        seg=score(secondary_metrics.qseg_score(full_y,full_p,flags,states)["qseg"])
    else:
        seg=None
    return dict(n=n,correct=k,exact=k/n if n else None,mcc_multiclass=(k*n-float(t@h))/den if den else None,macro_f1_supported_union=float((2*mx.diagonal()[support]/(t+h)[support]).mean()) if n else None,q_inf=info,q_seg=seg,sov_sov99=num/total if total else None,confusion=mx.tolist(),sov_num=num,sov_den=total,position_hash=hashlib.sha256(v.tobytes()).hexdigest())


def dataset(ws):
    out=DEST/ws
    out.mkdir()
    bundles={m:setup(ws,m) for m in MODELS}
    roster=sorted(set().union(*(set(ix) for _,_,native,_ in bundles.values() for ix in native.values())))
    sources={m:b[3] for m,b in bundles.items()}
    (out/"freeze.json").write_text(json.dumps({"workspace":ws,"native_sources":sources,"configs":{m:b[1] for m,b in bundles.items()}},indent=2))
    nrows=checks=errors=0
    with gzip.open(out/"scores.jsonl.gz","wt") as f,gzip.open(out/"inputs.jsonl.gz","wt") as inputs,(out/"discrepancies.jsonl").open("x") as diffs:
        for t in roster:
            loaded={}
            for model,(paths,cfg,native,_) in bundles.items():
                if not any(t in native[s] for s in SCHEMES):
                    continue
                try:
                    loaded[model]=load_target(paths,t)
                    jsonl(inputs,dict(target=t,model=model,table_sequence_key_sha256=loaded[model][3],sources=loaded[model][4]))
                except Exception as err:
                    errors+=1
                    jsonl(diffs,dict(target=t,model=model,stage="source_read",error=repr(err)))
            for scheme in SCHEMES:
                base={}
                for m,(truth,pred,idx,_,_) in loaded.items():
                    if t in bundles[m][2][scheme]:
                        y=truth[scheme].fillna("").to_numpy()
                        p=pred[scheme].fillna("").to_numpy()
                        good=truth.modeled.astype(bool).to_numpy() & (y!="") & (p!="")
                        base[m]=(idx,y,p,good,pred.plddt.to_numpy(dtype=float))
                cache={}
                for threshold in ("configured",*THRESHOLDS):
                    masks={}
                    for m,(idx,y,p,good,confidence) in base.items():
                        cfg=bundles[m][1]
                        cutoff=cfg["plddt_threshold"] if threshold=="configured" and cfg.get("use_plddt_mask",True) else 0 if threshold=="configured" else threshold
                        masks[m]=good & (~np.isfinite(confidence) | (confidence>=cutoff))
                    shared=None
                    if len(base)==3:
                        shared=set.intersection(*(set(base[m][0][mask]) for m,mask in masks.items()))
                        lookups=[dict(zip(idx[masks[m]],y[masks[m]])) for m,(idx,y,p,good,confidence) in base.items()]
                        if len({loaded[m][3] for m in base})!=1 or any(len({s[i] for s in lookups})!=1 for i in shared):
                            errors+=1
                            jsonl(diffs,dict(target=t,scheme=scheme,threshold=threshold,stage="shared_identity_or_truth"))
                            shared=None
                    for m,(idx,y,p,_,_) in base.items():
                        for name in ("native","common3"):
                            if name=="common3" and shared is None:
                                continue
                            mask=masks[m] if name=="native" else np.fromiter((i in shared for i in idx),dtype=bool,count=len(idx))
                            key=(m,mask.tobytes())
                            if key not in cache:
                                cache[key]=metric(y,p,mask,idx,scheme)
                            z=cache[key]
                            refs=bundles[m][2][scheme][t]
                            if threshold=="configured" and name=="native":
                                for ref in refs:
                                    expected_n=int(ref["valid_residues"])
                                    acc=ref["exact_"+scheme+"_accuracy"]
                                    if z["n"]!=expected_n or (expected_n and abs(z["exact"]-float(acc))>1e-8):
                                        errors+=1
                                        jsonl(diffs,dict(target=t,model=m,scheme=scheme,stage="native_regression",n=z["n"],source_n=expected_n,exact=z["exact"],source_exact=acc))
                                    else:
                                        checks+=1
                            jsonl(f,dict(target=t,model=m,scheme=scheme,threshold=threshold,mask=name,native_occurrences=len(refs),**z))
                            nrows+=1
    result=dict(workspace=ws,targets=len(roster),rows=nrows,native_exact_support_checks=checks,discrepancies=errors,outputs={n:sha(out/n) for n in ("scores.jsonl.gz","inputs.jsonl.gz","discrepancies.jsonl","freeze.json")})
    (out/"receipt.json").write_text(json.dumps(result,indent=2))
    return result


def main():
    DEST.mkdir()
    modules=(Path(__file__),*(Path(m.__file__) for m in (phase5,sov,secondary_metrics,constants)))
    (DEST/"protocol.json").write_text(json.dumps(dict(implementation={str(k):sha(k) for k in modules},native_scope="native per-scheme occurrence counts retained separately from target-macro analysis",common="identical truth-residue axis and sequence, then identical experimental labels on the actual three-model intersection",native_regression="configured pLDDT and exact denominator against all native per-target occurrences",thresholds=THRESHOLDS,undefined="None for undefined entropy, variance or no support",confidence_nan="retain per source build_masked_alignment",mask_hash="SHA-256 of little-endian int64 seq_index, ascending",class_order=constants.STATE_SETS),indent=2))
    first=dataset("casp13_run")
    if first["discrepancies"] or not first["native_exact_support_checks"]:
        raise RuntimeError(first)
    progress=[first]
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(dataset,ws):ws for ws in WS if ws!="casp13_run"}
        for job in as_completed(jobs):
            try:
                progress.append(job.result())
            except Exception as e:
                progress.append(dict(workspace=jobs[job],error=repr(e),traceback=traceback.format_exc()))
            (DEST/"progress.json").write_text(json.dumps(progress,indent=2))
    (DEST/"final.json").write_text(json.dumps(progress,indent=2))


if __name__=="__main__":
    try:
        main()
    except BaseException:
        (DEST/"failure.json").write_text(json.dumps(dict(error=traceback.format_exc()),indent=2))
        raise
