"""Dispatch frozen B6 batches with a sustained free-memory gate on the L40."""
from collections import deque
from pathlib import Path
import argparse,fcntl,hashlib,json,subprocess,os,math,time,traceback
import run_af3_resource_batch_v2 as af3
import b6_resource_bands_v2 as allocation
import run_boltz_resource_batch_v1 as boltz

ROOT=Path(__file__).resolve().parents[1]
QUEUE=ROOT/'b6_full_queue_v1'
OUT=ROOT/'b6_full_execution_v1'
PYTHON='./external/conda/envs/ss_upper_limit/bin/python'
PROBE_PARENT={'alphafold3':'af3_resource_probes_v1','boltz1':'boltz_resource_probes_v1'}

def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()

def read(path):
    return json.loads(path.read_text())

def put(path,value):
    tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(path)

def validate(model,job,dest,log):
    command=[PYTHON,str(ROOT/'scripts/validate_b6_native_outputs_v1.py'),'--model',model,'--job',str(job),'--out',str(dest)]
    with log.open('x') as handle:
        subprocess.run(command,stdout=handle,stderr=subprocess.STDOUT,check=True)
    return read(dest/'receipt.json')

def gate(model,mode):
    dest=OUT/'probe_acceptance'/model/mode
    if (dest/'receipt.json').is_file():
        return read(dest/'receipt.json')
    probe=ROOT/PROBE_PARENT[model]/mode
    execution=probe/'execution_receipt.json'
    if not execution.exists() or read(execution)['returncode']!=0:
        return None
    dest.parent.mkdir(parents=True,exist_ok=True)
    with (dest.parent/(mode+'.lock')).open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        if (dest/'receipt.json').is_file():
            return read(dest/'receipt.json')
        log=dest.parent/(mode+'.validation.log')
        if log.exists():
            return None
        result=validate(model,probe,dest,log)
        assert result['n']==3 and result['samples']==15 and result['peak_mib']>0
        return result

def execute(job,destination,decision,gpu_uuid):
    model=job['model']
    mode=job['mode']
    budget,proof,resource=decision
    d=OUT/'resource_registrations_v5'
    d.mkdir(exist_ok=True)
    record=dict(job=job['job_id'],budget_mib=budget,decision=resource,acceptance_receipt=str(proof),
                acceptance_sha256=sha(proof),queue_sha256=sha(QUEUE/'jobs.json'),worker_sha256=sha(Path(__file__)),
                selected_gpu_uuid=gpu_uuid,
                minimum_stable_seconds=L40_STABLE_SECONDS if gpu_uuid == L40_UUID else 0)
    with (d/(job['job_id']+'.json')).open('x') as archive:
        json.dump(record,archive,indent=2)
    module=af3 if model=='alphafold3' else boltz
    opt=argparse.Namespace(mode=mode,directory=destination,targets=job['targets'],seeds=job['seeds'],budget=budget)
    all_gpus = module.gpus

    def selected_gpu():
        return [gpu for gpu in all_gpus() if gpu[1] == gpu_uuid]

    module.gpus = selected_gpu
    try:
        module.main(opt)
    finally:
        module.gpus = all_gpus
    execution=read(destination/'execution_receipt.json')
    if execution['returncode']!=0:
        return
    receipt=validate(model,destination,destination/'independent_validation',destination/'independent_validation.log')
    assert receipt['n']==len(job['targets'])*len(job['seeds'])
    put(destination/'completion.json',dict(status='PASS_INDEPENDENT_B6_BATCH',cells=receipt['n'],samples=receipt['samples'],
        validation_sha256=sha(destination/'independent_validation/receipt.json'),queue_sha256=sha(QUEUE/'jobs.json')))

def unleased_gpus():
    """Use the same lease files as both native launchers without holding them while scanning."""
    free = []
    for gpu in af3.gpus():
        with (af3.OLD/(gpu[1]+'.lock')).open('a') as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            free.append(gpu)
    return free



L40_UUID = 'GPU-REDACTED'
L40_STABLE_SECONDS = 60
MAX_OBSERVATION_GAP = 15


class HeadroomHistory:
    def __init__(self):
        self.samples = deque()

    def observe(self, gpus, now):
        if self.samples and now - self.samples[-1][0] > MAX_OBSERVATION_GAP:
            self.samples.clear()
        free = next((int(gpu[3]) for gpu in gpus if gpu[1] == L40_UUID), None)
        if free is None:
            self.samples.clear()
            return
        self.samples.append((now, free))
        while len(self.samples) > 1 and self.samples[1][0] <= now - L40_STABLE_SECONDS:
            self.samples.popleft()

    def fits(self, gpu, budget):
        required = max(int(gpu[2]) * .2, 4096) + budget
        if int(gpu[3]) < required:
            return False
        if gpu[1] != L40_UUID:
            return True
        if len(self.samples) < 2:
            return False
        return (self.samples[-1][0] - self.samples[0][0] >= L40_STABLE_SECONDS
                and min(free for _, free in self.samples) >= required)


def main(worker):
    OUT.mkdir(exist_ok=True)
    registration=read(QUEUE/'receipt.json')
    assert sha(QUEUE/'jobs.json')==registration['jobs_sha256']
    assert sha(ROOT/'b6_native_protocol_v2.json')==registration['native_protocol_sha256']
    jobs=read(QUEUE/'jobs.json')
    history = HeadroomHistory()
    while True:
        ready={}
        for model in PROBE_PARENT:
            for mode in ('single','msa'):
                try:
                    status=gate(model,mode)
                except (AssertionError,subprocess.CalledProcessError,ValueError,KeyError) as exc:
                    put(OUT/f'probe_failure_{model}_{mode}.json',dict(error=str(exc),traceback=traceback.format_exc()))
                    continue
                fp,sp=allocation.proof_paths(model,mode)
                short=read(sp) if sp.is_file() else None
                full=status if status is not None and status['n']==3 and status['samples']==15 else None
                if full is not None or short is not None:
                    ready[model,mode]=(full,short)
        missing=[j for j in jobs if not (OUT/j['job_id']/'completion.json').is_file()]
        if not missing:
            return
        launched=False
        history.observe(af3.gpus(), time.monotonic())
        free_gpus=unleased_gpus() if ready else []
        for job in missing:
            destination=OUT/job['job_id']
            key=(job['model'],job['mode'])
            if key not in ready or destination.exists():
                continue
            decision=allocation.budget(job,*ready[key])
            if decision is None:
                continue
            budget=decision[0]
            eligible_gpus = [gpu for gpu in free_gpus if history.fits(gpu, budget)]
            if not eligible_gpus:
                continue
            gpu_uuid = max(eligible_gpus, key=lambda gpu: int(gpu[3]))[1]
            with (OUT/(job['job_id']+'.lock')).open('a') as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if destination.exists():
                    continue
                try:
                    execute(job,destination,decision,gpu_uuid)
                except Exception:
                    destination.mkdir(exist_ok=True)
                    put(destination/'failure.json',dict(error=traceback.format_exc()))
            launched=True
            break
        put(OUT/f'worker_{worker}.json',dict(pid=os.getpid(),missing_batches=len(missing),unleased_gpus=[x[1] for x in free_gpus],ready=[dict(model=k[0],mode=k[1],full=bool(v[0]),short=bool(v[1])) for k,v in ready.items()]))
        if not launched:
            time.sleep(6)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',required=True,type=int)
    main(parser.parse_args().worker)
