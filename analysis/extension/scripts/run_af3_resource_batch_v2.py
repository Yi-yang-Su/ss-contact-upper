from pathlib import Path
import argparse,json,csv,hashlib,fcntl,subprocess,time,os,datetime,traceback
R=Path(__file__).resolve().parents[1];OLD=R.parent.parent/'postprocessed_20261119/cath408_uniform_msa_bench_turn_20261119_r01'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def smi(q):return list(csv.reader(subprocess.check_output(['nvidia-smi',q,'--format=csv,noheader,nounits'],text=True).splitlines(),skipinitialspace=True))
def gpus():return smi('--query-gpu=index,uuid,memory.total,memory.free')
def main(a):
 D=a.directory;D.mkdir(parents=True)
 native=json.loads((R/'af3_native_validation_v1/receipt.json').read_text());assert native['status']=='PASS_NATIVE_AF3_INPUT_AND_PARAMETER_STREAM'
 assert native['weights_sha256']==sha(R/'model_assets_v1/af3.bin.zst')
 protocol=json.loads((R/'b6_native_protocol_v2.json').read_text())
 image=json.loads((R/'af3_environment_recovery_v2/receipt.json').read_text())['image_id']
 targets=a.targets
 inp=D/'inputs';inp.mkdir()
 for t in targets:
  p=R/'prepared_inputs_v1'/('af3_'+a.mode)/(t+'.json');x=json.loads(p.read_text());x['modelSeeds']=a.seeds;(inp/p.name).write_text(json.dumps(x))
 name='ss-upper-af3-'+hashlib.sha256(str(D).encode()).hexdigest()[:16];budget=a.budget
 flags=['--input_dir='+str(inp),'--output_dir='+str(D/'predictions'),'--model_dir='+str(R/'model_assets_v1'),'--run_data_pipeline=false','--num_recycles=10','--num_diffusion_samples=5','--flash_attention_implementation=xla','--buckets=128,256,384,512,768']
 save(D/'request.json',dict(targets=targets,mode=a.mode,seeds=a.seeds,flags=flags,image_id=image,protocol_sha256=sha(R/'b6_native_protocol_v2.json'),native_validation_sha256=sha(R/'af3_native_validation_v1/receipt.json'),weights_sha256=native['weights_sha256'],budget_mib=budget,script_sha256=sha(Path(__file__)),input_hashes={p.name:sha(p) for p in inp.glob('*.json')}))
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
  if lock is None:save(D/'resource_wait.json',dict(time=now(),gpus=gs,budget_mib=budget,pid=os.getpid()));time.sleep(3)
 args=['docker','run','--rm','--name',name,'--gpus','device='+g[1],'--network','none','--cpus','8','--memory','48g','--user',f'{os.getuid()}:{os.getgid()}','-e','XLA_PYTHON_CLIENT_PREALLOCATE=false','-e','XLA_CLIENT_MEM_FRACTION='+str(budget/total),'-e','OMP_NUM_THREADS=4','-e','JAX_COMPILATION_CACHE_DIR='+str(R/'af3_jax_cache_v1'),'-v',str(R)+':'+str(R),'--entrypoint','/alphafold3_venv/bin/python',image,'/app/alphafold/run_alphafold.py',*flags]
 started=time.time();peak=0;reason=''
 with (D/'stdout.log').open('x') as log:
  child=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  save(D/'process.json',dict(pid=child.pid,supervisor=os.getpid(),container=name,gpu_uuid=g[1],argv=args,started=now()))
  while child.poll() is None:
   ps=subprocess.run(['docker','top',name,'-eo','pid'],capture_output=True,text=True)
   owned_pids=set(ps.stdout.splitlines()[1:]) if ps.returncode==0 else set();owned_pids={x.strip() for x in owned_pids}
   try:
    live=next(x for x in gpus() if x[1]==g[1]);used=sum(int(x[1]) for x in smi('--query-compute-apps=pid,used_memory') if x[0] in owned_pids);peak=max(peak,used)
    save(D/'monitor.json',dict(time=now(),container=name,owned_pids=sorted(owned_pids),own_mib=used,peak_mib=peak,free_mib=int(live[3]),elapsed_seconds=time.time()-started))
    if int(live[3])<reserve or used>budget or time.time()-started>21600:
     reason='headroom' if int(live[3])<reserve else ('memory_budget' if used>budget else '6h_timeout')
     subprocess.run(['docker','stop','-t','15',name],capture_output=True,text=True);child.wait(timeout=30);break
   except subprocess.CalledProcessError as e:save(D/'monitor_error.json',dict(error=str(e),time=now()))
   time.sleep(10)
 lock.close()
 save(D/'execution_receipt.json',dict(status='FINISHED_PENDING_INDEPENDENT_VALIDATION' if child.returncode==0 else 'FAILED_PRESERVED',returncode=child.returncode,reason=reason,peak_mib=peak,elapsed_seconds=time.time()-started,request_sha256=sha(D/'request.json'),targets=targets))
