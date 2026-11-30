from pathlib import Path
import argparse,csv,json,hashlib,fcntl,os,signal,subprocess,time,datetime,traceback
R=Path(__file__).resolve().parents[1];OLD=R.parent.parent/'postprocessed_20261119/cath408_uniform_msa_bench_turn_20261119_r01'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def smi(q):return list(csv.reader(subprocess.check_output(['nvidia-smi',q,'--format=csv,noheader,nounits'],text=True).splitlines(),skipinitialspace=True))
def gpu():return smi('--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu')
def run(job,D,gate_path):
 gate=json.loads(gate_path.read_text());assert gate['status'].startswith('PASS_CONDITION')
 assert sha(R/'extension_protocol_v1.json')==gate['protocol_sha256']
 budget=gate['budget_mib'];mode=job['mode'];model=job['model'];seed=job['seed']
 probe={x['target_id']:x for x in gate['probe_outputs'] if int(x['model'])==model and int(x['seed'])==seed}
 targets=[t for t in job['targets'] if t not in probe]
 save(D/'reused_probe_outputs.json',{t:probe[t] for t in job['targets'] if t in probe})
 if not targets:save(D/'execution_receipt.json',dict(status='ALL_REUSED_VALIDATED_PROBES',returncode=0));return
 inputs=D/'inputs';inputs.mkdir()
 for t in targets:
  src=R/'prepared_inputs_v1'/('af2_'+mode)/(t+('.a3m' if mode=='msa' else '.fasta'));(inputs/src.name).symlink_to(src)
 args=['./external/conda/envs/ss_upper_limit/bin/colabfold_batch',str(inputs),str(D/'predictions')]
 if mode=='single':args+=['--msa-mode','single_sequence']
 args+=['--model-type','alphafold2_ptm','--num-models','1','--model-order',str(model),'--num-recycle','4','--random-seed',str(seed),'--num-seeds','1','--max-seq','512' if mode=='msa' else '1','--max-extra-seq','5120' if mode=='msa' else '1','--rank','plddt','--recompile-padding','10','--sort-queries-by','length','--disable-unified-memory','--data','./external/user-data/.cache/colabfold']
 weight=Path(f'./external/user-data/.cache/colabfold/params/params_model_{model}_ptm.npz')
 with (R/'prepared_inputs_v1/af2_weights.tsv').open() as f:weights=list(csv.DictReader(f,delimiter='\t'))
 actual=sha(weight);assert any(actual in x.values() for x in weights)
 save(D/'request.json',dict(argv=args,targets=targets,weight_sha256=actual,protocol_sha256=gate['protocol_sha256'],gate_path=str(gate_path),gate_sha256=sha(gate_path),ceiling_mib=budget,created=now(),job=job,script_sha256=sha(Path(__file__))))
 lock=None
 while lock is None:
  gs=gpu()
  for g in sorted(gs,key=lambda x:-int(x[3])):
   total,free=int(g[2]),int(g[3]);reserve=max(.2*total,4096)
   if free<reserve+budget:continue
   f=(OLD/(g[1]+'.lock')).open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:f.close();continue
   live=next(x for x in gpu() if x[1]==g[1])
   if int(live[3])<reserve+budget:f.close();continue
   lock=f;break
  if lock is None:save(D/'resource_wait.json',dict(time=now(),gpus=gs,budget_mib=budget));time.sleep(20)
 env=os.environ.copy();env.update(PATH=str(Path(args[0]).parent)+':'+env['PATH'],CUDA_VISIBLE_DEVICES=g[1],XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION=str(budget/total),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',TF_NUM_INTRAOP_THREADS='4',TF_NUM_INTEROP_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
 started=time.time()
 with (D/'stdout.log').open('x') as log:
  child=subprocess.Popen(['nice','-n','10',*args],stdout=log,stderr=subprocess.STDOUT,env=env,cwd=R,start_new_session=True)
  save(D/'process.json',dict(pid=child.pid,supervisor=os.getpid(),gpu_uuid=g[1],argv=args,started=now(),env={k:env[k] for k in ['CUDA_VISIBLE_DEVICES','XLA_PYTHON_CLIENT_PREALLOCATE','XLA_PYTHON_CLIENT_MEM_FRACTION','OMP_NUM_THREADS']}))
  peak=0;reason=''
  while child.poll() is None:
   try:
    live=next(x for x in gpu() if x[1]==g[1]);owned=sum(int(x[1]) for x in smi('--query-compute-apps=pid,used_memory') if x[0]==str(child.pid));peak=max(peak,owned)
    save(D/'monitor.json',dict(time=now(),pid=child.pid,gpu_uuid=g[1],own_mib=owned,peak_mib=peak,free_mib=int(live[3]),elapsed_seconds=time.time()-started))
    if int(live[3])<reserve or owned>budget or time.time()-started>21600:
     reason='headroom' if int(live[3])<reserve else ('memory_budget' if owned>budget else '6h_timeout')
     os.killpg(child.pid,signal.SIGTERM)
     try:child.wait(timeout=30)
     except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
     break
   except subprocess.CalledProcessError as e:save(D/'monitor_error.json',dict(time=now(),error=str(e)))
   time.sleep(10)
 lock.close()
 save(D/'execution_receipt.json',dict(status='FINISHED_PENDING_INDEPENDENT_VALIDATION' if child.returncode==0 else 'FAILED_PRESERVED',returncode=child.returncode,reason=reason,peak_mib=peak,elapsed_seconds=time.time()-started,targets=targets,request_sha256=sha(D/'request.json')))
 assert child.returncode==0,'Execution failed; preserve outputs and inspect before recovery'
 cmd=['./external/conda/envs/ss_upper_limit/bin/python',str(R/'scripts/independent_validate_af2_extension_v1.py'),'--directory',str(D),'--out',str(D/'independent_validation')]
 with (D/'independent_validation.log').open('x') as log:vr=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
 assert vr.returncode==0,'Independent validation failed'
 save(D/'completion.json',dict(status='PASS_INDEPENDENTLY_VALIDATED_BATCH',new_targets=len(targets),reused_probes=len(job['targets'])-len(targets),validator_receipt_sha256=sha(D/'independent_validation/receipt.json'),execution_receipt_sha256=sha(D/'execution_receipt.json')))
def main(a):
 O=R/'b5_full_execution_v2';O.mkdir(exist_ok=True)
 jobs_path=R/'b5_full_queue_v1/jobs.json';reg=json.loads((R/'b5_full_queue_v1/receipt.json').read_text());assert sha(jobs_path)==reg['jobs_sha256']
 jobs=json.loads(jobs_path.read_text())
 while True:
  unfinished=0;dispatched=False
  for job in jobs:
   d=O/job['job_id']
   if (d/'completion.json').exists():continue
   unfinished+=1
   gate=R/'b5_condition_gates_v2'/(job['mode']+'_gate.json')
   if not gate.exists():continue
   lease=(O/(job['job_id']+'.lock')).open('a')
   try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:lease.close();continue
   if d.exists():lease.close();continue
   d.mkdir();save(d/'worker.json',dict(worker=a.worker,pid=os.getpid(),started=now()))
   try:run(job,d,gate)
   except BaseException:
    save(d/'failure.json',dict(time=now(),error=traceback.format_exc()));raise
   finally:lease.close()
   dispatched=True;break
  save(O/f'worker{a.worker}_state.json',dict(time=now(),pid=os.getpid(),unfinished=unfinished,dispatched=dispatched))
  if unfinished==0:return
  if not dispatched:time.sleep(20)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);a=p.parse_args();main(a)
