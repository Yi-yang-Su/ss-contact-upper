"""One new recycle condition on the added domains, respecting current memory and other jobs."""
from pathlib import Path
import argparse,csv,datetime,fcntl,hashlib,json,math,os,signal,subprocess,sys,time,traceback
B=Path(__file__).resolve().parents[1];P=B.parent/'b2_b3_408_20261119_r02'
H=Path('./research/homologous_structure_ceiling/model_runs')
def rows(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for v in iter(lambda:f.read(8<<20),b''):h.update(v)
    return h.hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def smi(q):
    return list(csv.reader(subprocess.check_output(['nvidia-smi',q,'--format=csv,noheader,nounits'],text=True).splitlines(),skipinitialspace=True))
def gpu_rows():return smi('--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu')
def main(n,A):
    r=rows(B/'frozen/parent/family_roster.tsv');add={x['target_id']:x for x in r if x['original_200']=='0'};assert len(add)==208
    condition='af2_single_r%d_t0'%n
    while not (B/'post_inventory_v1/truth_inputs.tsv').exists():time.sleep(10)
    inv=[x for x in rows(B/'post_inventory_v1/post_inputs.tsv') if x['condition']==condition and x['original_200']=='0']
    assert len(inv)==208
    # Locate candidate duplicates in the pre, historical and novel-family matrices before scheduling.
    roots=[H/'temporal_model_complete/af2',H/'unified_temporal_extension/pre_model_matrix/af2',H/'information_temporal_split/historical_model_matrix/af2',H/'novel_family_post/af2']
    possible={}
    for d in roots:
        d=d/('single_sequence_templates_off_r%d'%n)/'predictions'
        for p in d.glob('*_unrelaxed_rank_001_alphafold2_ptm_model_1_seed_20260912.pdb'):
            k=p.name.split('_unrelaxed')[0]
            if k in add:possible.setdefault(k,[]).append(str(p))
    needed=[x['target_id'] for x in inv if x['state']=='MISSING_IN_NATIVE_MATRIX' and x['target_id'] not in possible]
    assert needed
    query=A/'queries.fasta'
    with query.open('x') as f:
        for k in sorted(needed,key=lambda k:(int(add[k]['sequence_length']),k)):f.write('>'+k+'\n'+add[k]['sequence']+'\n')
    src=P/'single208_attempt001/command.json';ref=json.loads(src.read_text());assert sha(P/'single208.fasta')==ref['query_sha256']
    weight=Path('./external/user-data/.cache/colabfold/params/params_model_1_ptm.npz')
    assert sha(weight)==json.loads((B/'frozen/parent/execution_protocol_v1.json').read_text())['weight_sha256']
    args=ref['argv'][:];args[1:3]=[str(query),str(A/'predictions')];args[args.index('--num-recycle')+1]=str(n)
    save(A/'inputs.json',dict(condition=condition,n=len(needed),query_sha256=sha(query),r02_parent_cmd_sha256=sha(src),frozen_roster_sha256=sha(B/'frozen/parent/family_roster.tsv'),weight_sha256=sha(weight),possible_reuse_held_for_review=possible,argv=args))
    budget=8192
    while True:
        gs=gpu_rows()
        for g in sorted(gs,key=lambda g:-int(g[3])):
            total,free=int(g[2]),int(g[3])
            if free-max(.2*total,4096)<budget:continue
            lock=(B/(g[1]+'.lock')).open('a')
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close();continue
            live=next(x for x in gpu_rows() if x[1]==g[1])
            if int(live[3])-max(.2*total,4096)>=budget:break
            lock.close()
        else:
            save(A/'resource_wait.json',dict(time=utc(),gpus=gs,budget=budget));time.sleep(30);continue
        break
    env=os.environ.copy();env.update(PATH=str(Path(args[0]).parent)+':'+env['PATH'],CUDA_VISIBLE_DEVICES=g[1],XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION=str(budget/total),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',TF_NUM_INTRAOP_THREADS='4',TF_NUM_INTEROP_THREADS='2')
    with (A/'stdout.log').open('x') as log:
        proc=subprocess.Popen(['nice','-n','10',*args],cwd=B,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(A/'process.json',dict(time=utc(),pid=proc.pid,supervisor=os.getpid(),gpu=g,argv=args,overrides={k:env[k] for k in ['CUDA_VISIBLE_DEVICES','XLA_PYTHON_CLIENT_PREALLOCATE','XLA_PYTHON_CLIENT_MEM_FRACTION','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS']}))
        peak=0
        while proc.poll() is None:
            try:
                live=next(x for x in gpu_rows() if x[1]==g[1])
                owned=max([int(x[1]) for x in smi('--query-compute-apps=pid,used_memory') if x[0]==str(proc.pid)] or [0]);peak=max(owned,peak)
                save(A/'monitor.json',dict(time=utc(),pid=proc.pid,gpu=g[1],own_mib=owned,peak_mib=peak,free_mib=int(live[3])))
                if int(live[3])<max(.2*total,4096) or owned>budget:
                    os.killpg(proc.pid,signal.SIGTERM);proc.wait();raise RuntimeError('memory headroom exceeded')
            except subprocess.CalledProcessError as e:
                save(A/'monitor_error.json',dict(time=utc(),error=str(e)))
            time.sleep(20)
        assert proc.returncode==0,proc.returncode
    preds=[]
    for k in needed:
        f=A/'predictions'/(k+'_unrelaxed_rank_001_alphafold2_ptm_model_1_seed_20260912.pdb')
        preds.append(dict(target_id=k,path=str(f),sha256=sha(f)))
    save(A/'output_manifest.json',preds);save(A/'receipt.json',dict(status='PREDICTIONS_WRITTEN_PENDING_INDEPENDENT_VALIDATION',n=len(preds),peak_mib=peak,time=utc()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--recycle',type=int,choices=[1,8],required=True);args=p.parse_args()
    A=B/('single_added_r%d_attempt001'%args.recycle);A.mkdir()
    try:main(args.recycle,A)
    except BaseException:save(A/'failure.json',dict(utc=utc(),traceback=traceback.format_exc()));raise

