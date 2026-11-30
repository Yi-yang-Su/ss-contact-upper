"""Run the registered TS115 r4 arms with per-target, memory-only GPU admission."""
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from run_b1_frozen_cpu_msa_v2 import B, E, FA, P, S, SHEET, json0, meta, records, sha, time0

ARMS = ('msa_r4', 'single_r4')
PRIOR = P/'msa_original200_r4_attempt001/process.json'
B1 = B/'B1_receipt.json'
RESUME = S/'Markdown/CODEX_PROMPT_TS01_RESUME_CN.md'
LAUNCHER = B/'scripts/colabfold_cli_bounded_allocator_v2.py'
RESUME_SHA = '00deb750c9a893cfcc54a7d95730888c804ea56c0658f906ace5d7feba5e0fbf'
LOG = B/'logs/B2_gpu_gate_samples_v2.jsonl'
PAD = 4096
MIB = 1024
INITIAL = {300:10*MIB, 500:16*MIB, 10000:24*MIB}
OOM = re.compile(r'out of memory|resource_exhausted|resource exhausted|CUDA_ERROR_OUT_OF_MEMORY|CUDNN_STATUS_ALLOC_FAILED|failed to allocate.*(?:bytes|memory)', re.I)
MAX_RETRIES = 3


def append(path, data):
    # The scheduler owns the only writer for admission; worker logs are isolated.
    with path.open('a',encoding='utf-8') as out:
        out.write(json.dumps(data,separators=(',',':'))+'\n')


def save(path, obj):
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8') as out:
        json.dump(obj,out,ensure_ascii=False,indent=2)
        out.write('\n')
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp,path)


def checked(binding):
    p=Path(binding['path'])
    assert meta(p)==binding,p
    return p


def smi(kind, fields):
    cmd=['nvidia-smi',f'--query-{kind}='+','.join(fields),'--format=csv,noheader,nounits']
    result=subprocess.check_output(cmd,text=True,timeout=15)
    return [[v.strip() for v in row] for row in csv.reader(result.splitlines()) if row]


def cards():
    return [dict(index=int(i),uuid=u,model=m,used=int(used),free=int(free),total=int(total))
            for i,u,m,used,free,total in smi('gpu',('index','uuid','name','memory.used','memory.free','memory.total'))]


def tier(length):
    return next(key for key in INITIAL if length<=key)


def fraction(card):
    return min(0.9,(card['free']-PAD)/card['total'])


def commands(arm, source, output):
    args=json0(PRIOR)['argv']
    args[1:3]=[str(source),str(output)]
    if arm=='single_r4':
        for name in ('--max-seq','--max-extra-seq'):
            args[args.index(name)+1]='1'
        args+=['--msa-mode','single_sequence']
    return args


def fasta_descriptions():
    return {line[1:].split()[0]:line[1:] for line in FA.read_text().splitlines() if line.startswith('>')}


def setup():
    assert sha(S/'Markdown/CODEX_TASK_SHEET_01_CSBJ_REVISION_CN.md')==SHEET
    assert sha(RESUME)==RESUME_SHA
    assert 'Codex 任务单 #1 · B2 显存准入启动' in (S/'build/MAINTENANCE_CN.md').read_text()
    assert importlib.metadata.version('colabfold')=='1.6.1'
    freeze=B/'TS115_run_environment_lock_v1.json'
    weights=json0(freeze)['AF2_weight']
    p=checked(weights)
    wstamp=p.stat()
    assert json0(B/'B1_independent_depth_and_neff_receipt.json')['status']=='PASS'
    b1=json0(B1)
    sequences=dict(records(FA))
    assert b1['status']=='PASS' and len(sequences)==b1['targets']==82
    original={item['target']:{k:item[k] for k in ('path','bytes','sha256')} for item in b1['outputs']['a3m']}
    assert set(original)==set(sequences)
    descriptions=fasta_descriptions()
    binding={}
    for arm in ARMS:
        folder=B/arm
        (folder/'targets').mkdir(parents=True,exist_ok=True)
        for target,sequence in sequences.items():
            base=folder/'targets'/target
            base.mkdir(exist_ok=True)
            if arm=='msa_r4':
                item=original[target]
                source=checked(item)
                assert next(records(source))[1]==sequence,target
            else:
                source=base/'input.fasta'
                expected='>'+descriptions[target]+'\n'+sequence+'\n'
                if not source.exists():
                    with source.open('x') as out:out.write(expected)
                assert source.read_text()==expected
                item=meta(source)
            binding[arm,target]=dict(base=base,input=item,length=len(sequence),sequence=sequence)
    receipt=dict(code=meta(Path(__file__)),frozen_task=meta(S/'Markdown/CODEX_TASK_SHEET_01_CSBJ_REVISION_CN.md'),
                 revised_policy=meta(RESUME),command_source=meta(PRIOR),environment=meta(freeze),weights=weights,
                 tool=meta(E/'colabfold_batch'),allocator_launcher=meta(LAUNCHER),fasta=meta(FA),b1=meta(B1),reserve_mib=PAD,poll_seconds=60,
                 length_tiers_mib=INITIAL,max_oom_retries=MAX_RETRIES,colabfold_version='1.6.1')
    lock=B/'B2_run_contract_v2.json'
    if lock.exists():
        assert json0(lock)==json.loads(json.dumps(receipt))
    else:
        save(lock,receipt)
    return binding,lock,(p,wstamp.st_size,wstamp.st_mtime_ns,wstamp.st_ino)


def validate_output(pred,scores,sequence):
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1
    chains=list(PDBParser(QUIET=True).get_structure('prediction',pred).get_chains())
    assert len(chains)==1
    observed=''.join(seq1(r.resname) for r in chains[0].get_residues() if r.id[0]==' ')
    assert observed==sequence,(pred,len(observed),len(sequence))
    confidence=json0(scores)['plddt']
    assert len(confidence)==len(sequence) and all(math.isfinite(v) and 0<=v<=100 for v in confidence),scores


def run_one(key, spec, attempt, card, sample, contract):
    arm,target=key
    base=spec['base']/f'attempt{attempt:02}'
    base.mkdir(exist_ok=False)
    out=base/'native'
    args=commands(arm,Path(spec['input']['path']),out)
    child_args=[sys.executable,'-B',str(LAUNCHER),*args]
    f=fraction(card)
    runtime=dict(CUDA_VISIBLE_DEVICES=card['uuid'],XLA_PYTHON_CLIENT_PREALLOCATE='false',
                 XLA_PYTHON_CLIENT_MEM_FRACTION=format(f,'.16g'),OMP_NUM_THREADS='4',
                 OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',TF_NUM_INTRAOP_THREADS='4',
                 TF_NUM_INTEROP_THREADS='2')
    env=dict(os.environ,**runtime)
    env.pop('XLA_CLIENT_MEM_FRACTION',None)
    env.pop('XLA_PYTHON_CLIENT_ALLOCATOR',None)
    launch=base/'execution_manifest.json'
    data=dict(arm=arm,target=target,length=spec['length'],sequence_sha256=hashlib.sha256(spec['sequence'].encode()).hexdigest(),
              input=spec['input'],command=args,process_argv=child_args,environment=runtime,gpu=card,admission=sample,
              run_contract=meta(contract),attempt=attempt,time=time0())
    save(launch,data)
    log=base/'inference.log'
    memory=base/'process_memory.jsonl'
    peak=None
    count=0
    with log.open('xb') as fd:
        job=subprocess.Popen(child_args,cwd=B,env=env,stdout=fd,stderr=subprocess.STDOUT)
        start=time0()
        save(base/'live_process.json',dict(pid=job.pid,gpu=card['uuid'],time=start))
        while job.poll() is None:
            try:
                rows=smi('compute-apps',('gpu_uuid','pid','used_memory'))
                mine=[int(m) for u,pid,m in rows if u==card['uuid'] and pid==str(job.pid) and m.isdigit()]
                observation=max(mine,default=None)
                if observation is not None:
                    peak=max(peak or 0,observation)
                    count+=1
                append(memory,dict(time=time0(),pid=job.pid,gpu=card['uuid'],used_mib=observation))
            except (OSError,ValueError,subprocess.SubprocessError) as exc:
                append(memory,dict(time=time0(),pid=job.pid,gpu=card['uuid'],used_mib=None,sample_error=str(exc)))
            try:
                job.wait(timeout=2)
            except subprocess.TimeoutExpired:
                continue
        rc=job.returncode
    end=time0()
    memory_failure=bool(OOM.search(log.read_text(errors='replace')))
    report=dict(status='COMPLETE' if rc==0 else ('OOM' if memory_failure else 'ERROR'),
                arm=arm,target=target,attempt=attempt,retries=attempt-1,start_time=start,end_time=end,pid=job.pid,
                gpu=card,memory_fraction=runtime['XLA_PYTHON_CLIENT_MEM_FRACTION'],peak_process_mib=peak,
                measured_samples=count,exit_code=rc,manifest=meta(launch),log=meta(log),
                memory_log=meta(memory) if memory.exists() else None)
    if rc==0:
        try:
            matches=list(out.glob('*_unrelaxed_rank_001_*model_1_seed_*.pdb'))
            scores=list(out.glob('*_scores_rank_001_*model_1_seed_*.json'))
            if not matches and not scores and memory_failure:
                report['status']='OOM'
            else:
                assert len(matches)==len(scores)==1,(target,matches,scores)
                assert matches[0].stem.endswith('seed_20260912') and scores[0].stem.endswith('seed_20260912')
                validate_output(matches[0],scores[0],spec['sequence'])
                assert peak is not None and count>0
                report['outputs']=dict(pdb=meta(matches[0]),scores=meta(scores[0]))
        except Exception as exc:
            report['status']='ERROR'
            report['output_validation_error']=repr(exc)
    attempt_data=base/'attempt_receipt.json'
    save(attempt_data,report)
    if report['status']=='COMPLETE':
        save(spec['base']/'accepted.json',dict(report=meta(attempt_data),outputs=report['outputs'],target=target,arm=arm))
    return report


def peak_adjust(groups, requirements, key, spec, report, gpu_total):
    arm,target=key
    length_tier=tier(spec['length'])
    group=(arm,length_tier)
    before=requirements[group]
    reason=None
    if report['status']=='COMPLETE':
        observed=report['peak_process_mib']
        samples=groups.setdefault(group,[])
        samples.append(observed)
        peak=math.ceil(1.25*max(samples))
        if len(samples)==3 or peak>before:
            requirements[group]=min(gpu_total-PAD,peak)
            reason='observed_peak_times_1.25'
    elif report['status']=='OOM':
        requirements[group]=max(before,min(gpu_total-PAD,math.ceil(before*1.25)))
        reason='oom_increase_with_physical_capacity_cap'
    if reason and requirements[group]!=before:
        append(B/'logs/B2_memory_tier_adjustments_v2.jsonl',dict(time=time0(),arm=arm,target=target,length_tier=length_tier,
               before_mib=before,after_mib=requirements[group],reason=reason,observed_peak_mib=report['peak_process_mib'],
               successful_tier_samples=len(groups.get(group,[]))))


def prior_attempts(base):
    result=[]
    for folder in sorted(base.glob('attempt[0-9][0-9]')):
        p=folder/'attempt_receipt.json'
        if not p.is_file():
            raise RuntimeError(f'Unresolved interrupted attempt {folder}; inspect original process before resuming.')
        row=json0(p)
        if row['status'] not in ('COMPLETE','OOM'):
            raise RuntimeError(f'Non-memory target failure {p}')
        result.append(row)
    return result


def main():
    binding,contract,weight=setup()
    requirements={(arm,k):n for arm in ARMS for k,n in INITIAL.items()}
    groups={}
    live={}
    pending={}
    completed={}
    skipped={}
    last_card={}
    topology=cards()
    max_total=max(c['total'] for c in topology)
    history=[]
    for key,spec in binding.items():
        attempts=prior_attempts(spec['base'])
        history.extend((a['end_time'],key,a) for a in attempts)
        if attempts and attempts[-1]['status']=='COMPLETE':
            accepted=spec['base']/'accepted.json'
            if not accepted.exists():
                a=attempts[-1]
                p=spec['base']/f"attempt{a['attempt']:02}"/'attempt_receipt.json'
                for item in a['outputs'].values():checked(item)
                save(accepted,dict(report=meta(p),outputs=a['outputs'],target=key[1],arm=key[0]))
            acc=json0(accepted)
            checked(acc['report'])
            for x in acc['outputs'].values():checked(x)
            completed[key]=acc
        elif len(attempts)>MAX_RETRIES:
            skipped[key]=attempts[-1]
        else:
            pending[key]=len(attempts)+1
            if attempts:last_card[key]=attempts[-1]['gpu']['uuid']
    # Restore only recorded historical tier transitions; they must survive a restart exactly.
    adjustment=B/'logs/B2_memory_tier_adjustments_v2.jsonl'
    if adjustment.exists():
        for line in adjustment.read_text().splitlines():
            row=json.loads(line)
            requirements[row['arm'],row['length_tier']]=row['after_mib']
    for _,key,a in sorted(history):
        if a['status']=='COMPLETE':groups.setdefault((key[0],tier(binding[key]['length'])),[]).append(a['peak_process_mib'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        next_gate=0.0
        while pending or live:
            for arm,(key,card,future) in list(live.items()):
                if not future.done():
                    continue
                report=future.result()
                live.pop(arm)
                peak_adjust(groups,requirements,key,binding[key],report,max_total)
                if report['status']=='COMPLETE':
                    completed[key]=json0(binding[key]['base'].joinpath('accepted.json'))
                elif report['status']=='OOM':
                    if report['attempt']>MAX_RETRIES:
                        skipped[key]=report
                    else:
                        pending[key]=report['attempt']+1
                        last_card[key]=card['uuid']
                else:
                    raise RuntimeError(f"Non-memory failure: {report['manifest']['path']}")
                print(time0(),key,report['status'],'peak_MiB',report['peak_process_mib'],len(completed),len(skipped),flush=True)
                next_gate=0.0
            if pending and time.monotonic()>=next_gate:
                for arm in ARMS:
                    candidates=sorted((k for k in pending if k[0]==arm),key=lambda k:(binding[k]['length'],k[1]))
                    if not candidates or arm in live:
                        continue
                    occupied={card['uuid'] for _,card,_ in live.values()}
                    try:
                        topology=cards()
                    except (OSError,ValueError,subprocess.SubprocessError) as exc:
                        append(LOG,dict(time=time0(),arm=arm,sample_error=repr(exc),submitted=False))
                        continue
                    choice=None
                    for key in candidates:
                        need=requirements[arm,tier(binding[key]['length'])]
                        good=[c for c in topology if c['uuid'] not in occupied and c['free']>=need+PAD]
                        sample=dict(time=time0(),arm=arm,target=key[1],length=binding[key]['length'],attempt=pending[key],
                                    need_mib=need,reserve_mib=PAD,cards=topology,assigned_by_this_scheduler=sorted(occupied),
                                    eligible=[c['uuid'] for c in good],submitted=bool(good))
                        if good:
                            selected=max(good,key=lambda c:(c['uuid']!=last_card.get(key),c['free'],-c['index']))
                            sample['chosen']=selected
                            choice=(key,selected,sample)
                        if choice or key==candidates[0]:
                            append(LOG,sample)
                        if choice:break
                    if choice:
                        key,card,sample=choice
                        checked(binding[key]['input'])
                        p,size,mtime,inode=weight
                        st=p.stat()
                        assert (st.st_size,st.st_mtime_ns,st.st_ino)==(size,mtime,inode),p
                        attempt=pending.pop(key)
                        live[arm]=(key,card,pool.submit(run_one,key,binding[key],attempt,card,sample,contract))
                        print(time0(),key,'START',card['model'],card['free'],sample['need_mib'],attempt,flush=True)
                next_gate=time.monotonic()+60
            if pending or live:
                time.sleep(2 if live else max(1,min(60,next_gate-time.monotonic())))
    checked(json0(contract)['weights'])
    for arm in ARMS:
        expected={k[1] for k in binding if k[0]==arm}
        ok={k[1]:v for k,v in completed.items() if k[0]==arm}
        bad={k[1]:v for k,v in skipped.items() if k[0]==arm}
        assert set(ok)|set(bad)==expected and not(set(ok)&set(bad))
        folder=B/arm
        r=folder/'arm_receipt.json'
        if bad:
            save(folder/'incomplete_arm_receipt_v2.json',dict(status='OOM_RETRIES_EXHAUSTED',arm=arm,time=time0(),completed=ok,skipped=bad))
            continue
        if r.exists():
            assert json0(r)['target_outputs']=={k:v['outputs'] for k,v in ok.items()}
        else:
            save(r,dict(time=time0(),status='INFERENCE_OUTPUTS_PRESENT_SEQUENCE_VERIFY_IN_SCORING',arm=arm,exit_code=0,
                         manifest=meta(contract),target_outputs={k:v['outputs'] for k,v in ok.items()},
                         per_target={k:meta(folder/'targets'/k/'accepted.json') for k in ok}))
    if skipped:
        raise RuntimeError(f'{len(skipped)} target-arm jobs used all OOM retries; see incomplete arm receipts.')


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        save(B/'logs/B2_memory_supervisor_error_v2.json',dict(time=time0(),error=repr(exc)))
        raise
