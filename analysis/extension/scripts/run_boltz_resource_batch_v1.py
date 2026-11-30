from pathlib import Path
import argparse,json,csv,hashlib,fcntl,subprocess,time,os,signal,datetime,traceback
R=Path(__file__).resolve().parents[1];OLD=R.parent.parent/'postprocessed_20261119/cath408_uniform_msa_bench_turn_20261119_r01'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def smi(q):return list(csv.reader(subprocess.check_output(['nvidia-smi',q,'--format=csv,noheader,nounits'],text=True).splitlines(),skipinitialspace=True))
def gpus():return smi('--query-gpu=index,uuid,memory.total,memory.free')
def main(a):
 D=a.directory;D.mkdir(parents=True)
 weights=json.loads((R/'boltz_native_weights_v1/receipt.json').read_text());assert weights['status']=='PASS_NATIVE_BOLTZ1_STRICT_WEIGHT_LOAD'
 native=json.loads((R/'boltz_native_preprocessing_v2/receipt.json').read_text());assert native['inputs']==816
 assert weights['protocol_sha256']==sha(R/'b6_native_protocol_v2.json')
 cache=R/'model_assets_recovery_v2';assert sha(cache/'boltz1_conf.ckpt')==weights['weights_sha256']
 targets=a.targets;inp=D/'inputs';inp.mkdir()
 for t in targets:
  p=R/'prepared_inputs_v1'/('boltz_'+a.mode)/(t+'.yaml');(inp/p.name).symlink_to(p)
 args=[str(R/'envs/boltz/bin/boltz'),'predict',str(inp),'--out_dir',str(D/'predictions'),'--cache',str(cache),'--checkpoint',str(cache/'boltz1_conf.ckpt'),'--model','boltz1','--devices','1','--accelerator','gpu','--recycling_steps','3','--sampling_steps','200','--diffusion_samples','5','--max_parallel_samples','1','--step_scale','1.638','--max_msa_seqs','8192','--subsample_msa','--num_subsampled_msa','1024','--num_workers','2','--preprocessing-threads','1','--seed',str(a.seeds[0]),'--output_format','mmcif','--no_kernels','--write_full_pae']
 budget=a.budget;save(D/'request.json',dict(argv=args,targets=targets,mode=a.mode,seed=a.seeds[0],budget_mib=budget,protocol_sha256=sha(R/'b6_native_protocol_v2.json'),native_preprocessing_sha256=sha(R/'boltz_native_preprocessing_v2/receipt.json'),weights_validation_sha256=sha(R/'boltz_native_weights_v1/receipt.json'),script_sha256=sha(Path(__file__))))
 lock=None
 while lock is None:
  gs=gpus()
  for g in sorted(gs,key=lambda x:-int(x[3])):
   total,free=int(g[2]),int(g[3]);reserve=max(total*.2,4096)
   if free<reserve+budget:continue
   f=(OLD/(g[1]+'.lock')).open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:f.close();continue
   live=next(x for x in gpus() if x[1]==g[1])
   if int(live[3])<reserve+budget:f.close();continue
   lock=f;break
  if lock is None:save(D/'resource_wait.json',dict(time=now(),gpus=gs,budget_mib=budget,pid=os.getpid()));time.sleep(20)
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=g[1],OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
 started=time.time();peak=0;reason=''
 with (D/'stdout.log').open('x') as log:
  child=subprocess.Popen(['nice','-n','10',*args],stdout=log,stderr=subprocess.STDOUT,env=env,cwd=R,start_new_session=True)
  save(D/'process.json',dict(pid=child.pid,supervisor=os.getpid(),gpu_uuid=g[1],argv=args,started=now()))
  while child.poll() is None:
   try:
    live=next(x for x in gpus() if x[1]==g[1]);used=sum(int(x[1]) for x in smi('--query-compute-apps=pid,used_memory') if x[0]==str(child.pid));peak=max(peak,used)
    save(D/'monitor.json',dict(time=now(),own_mib=used,peak_mib=peak,free_mib=int(live[3]),elapsed_seconds=time.time()-started))
    if int(live[3])<reserve or used>budget or time.time()-started>21600:
     reason='headroom' if int(live[3])<reserve else ('memory_budget' if used>budget else '6h_timeout')
     os.killpg(child.pid,signal.SIGTERM)
     try:child.wait(timeout=30)
     except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
     break
   except subprocess.CalledProcessError as e:save(D/'monitor_error.json',dict(time=now(),error=str(e)))
   time.sleep(10)
 lock.close()
 save(D/'execution_receipt.json',dict(status='FINISHED_PENDING_INDEPENDENT_VALIDATION' if child.returncode==0 else 'FAILED_PRESERVED',returncode=child.returncode,reason=reason,peak_mib=peak,elapsed_seconds=time.time()-started,request_sha256=sha(D/'request.json'),targets=targets))
