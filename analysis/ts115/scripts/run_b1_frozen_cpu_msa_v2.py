"""Run TS115 CPU-only local search with the task-sheet recipe, then replay A3M depth."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
import csv, ctypes, hashlib, json, math, os, re, shutil, subprocess, sys, time
import numpy as np

B=Path(__file__).resolve().parents[1]
R=B.parents[1]
A=B.parent/'csbj_revision_tables_v1'
S=R/'docs/manuscripts/submission'
E=Path('./external/conda/envs/ss_upper_limit/bin')
P=R/'postprocessed_20261119/cath408_uniform_msa_bench_turn_20261119_r01'
P208=R/'postprocessed_20261119/b2_b3_408_20261119_r02'
DB=R/'homologous_structure_ceiling/model_runs/information_temporal_split/databases/colabfold_2021_snapshot'
FA=R/'benchmarks/ts115_run/outputs/phase1/nonredundant_targets.fasta'
TR=R/'benchmarks/ts115_run/outputs/phase2/pdb_manifest.tsv'
A3M=B/'msa82'
SHEET='ad2f7758202aca09fba2bf3d58c7ae673e7b39ef44e4f303608df18c6b688f76'
TARGET_HASH='3271a07bdc1e2c17f8cc542fb8968e029562b10c67b283e182da2912a3430122'
def sha(f):
 with Path(f).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def meta(p):return dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size)
def json0(p):return json.loads(p.read_text())
def record(p,x):
 with p.open('x',encoding='utf-8') as h:h.write(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def time0():return datetime.now(timezone.utc).isoformat()
def records(p):
 name=None; seq=[]
 with p.open(encoding='utf-8') as f:
  for line in f:
   x=line.strip()
   if not x or x.startswith('#'):continue
   if x.startswith('>'):
    if name is not None:yield name,''.join(seq)
    name=x[1:].split()[0];seq=[]
   else:
    assert name is not None;seq.append(x)
  if name is not None:yield name,''.join(seq)
def compare(p):
 t,query=p
 q=A3M/(t+'.a3m')
 rr=list(records(q)); assert rr and rr[0][1]==query,(t,rr[0][1][:60],query[:60])
 column=[re.sub('[a-z]','',s).upper().encode('ascii') for _,s in rr]
 n=len(column); assert len({len(s) for s in column})==1 and len(column[0])==len(query)
 d=min(n,256)
 pick=list(range(n)) if n<=256 else [0]+[1+(i*(n-1))//(d-1) for i in range(d-1)]
 assert len(pick)==len(set(pick))==d
 lib=ctypes.CDLL(str(P/'a3m_depth_source_comparison_v1/a3m_sample_identity.so'))
 ints=ctypes.c_int
 lib.neighbourhood.argtypes=[ctypes.POINTER(ctypes.c_char_p),ctypes.POINTER(ints),ctypes.POINTER(ints),ints,ctypes.POINTER(ints)]
 lib.neighbourhood.restype=None
 ns=(ints*d)()
 lib.neighbourhood((ctypes.c_char_p*n)(*column),(ints*n)(*(len(s) for s in column)),(ints*d)(*pick),d,ns)
 neff=math.fsum(1/max(1,c) for c in ns)*n/d
 assert 0<neff<=n
 return dict(target=t,sequence_sha256=hashlib.sha256(query.encode()).hexdigest(),input_query_length=len(query),
   A3M_path=str(q),A3M_sha256=sha(q),A3M_bytes=q.stat().st_size,first_query_matches_exact=True,
   raw_a3m_entries=n,column_neff_original_protocol=neff,Neff_sample_n=d,
   neff_sample_indices=pick,aligned_neighbour_counts=list(ns))
def stats(a):
 z=np.asarray(a);l,m,h=np.quantile(z,[.25,.5,.75])
 return dict(n=len(z),min=float(z.min()),q1=float(l),median=float(m),q3=float(h),max=float(z.max()),mean=float(z.mean()),sd=float(z.std(ddof=1)))
def cpu_context():
 load=os.getloadavg();affinity=len(os.sched_getaffinity(0))
 ps=subprocess.check_output(['ps','-eo','pid,ppid,pcpu,comm,args'],text=True)
 watch=[]
 for line in ps.splitlines():
  cols=line.split(maxsplit=4)
  if len(cols)==5 and (cols[3]=='pt_data_worker' or 'DataLoader' in cols[4] and cols[3].startswith('python')):
   watch.append({'pid':cols[0],'ppid':cols[1],'pcpu':cols[2],'comm':cols[3]})
 return dict(time=time0(),load=load,affinity=affinity,observed_named_dataloader_workers=watch,
   uptime=subprocess.check_output(['uptime'],text=True).strip(),may_start=(affinity>=32 and load[0] <= max(32,affinity-40)))
def main():
 assert os.environ.get('CUDA_VISIBLE_DEVICES','')==''
 assert sha(S/'Markdown/CODEX_TASK_SHEET_01_CSBJ_REVISION_CN.md')==SHEET
 accepted=A/'partA_receipt.json'
 assert json0(accepted)['status']=='PASS'
 assert 'Codex 任务单 #1 · Part A 交接' in (S/'build/MAINTENANCE_CN.md').read_text()
 assert sha(FA)==TARGET_HASH
 fa=dict(records(FA));assert len(fa)==82
 with TR.open() as h:
  truth=list(csv.DictReader(h,delimiter='\t'));assert all(Path(r['structure_file']).is_file() for r in truth)
 ds_path=DB/'official_snapshot_integrity_manifest.json';ds=json0(ds_path)
 assert ds['verified'] and all(x['byte_size_match'] and x['official_md5_match'] for x in ds['files'])
 prior=P208/'msa_attempt001/command.json';priorv=json0(prior)
 args=priorv['argv'][:];args[9]=str(FA);args[11]=str(A3M)
 args[args.index('--threads')+1]='32'
 assert args[:9]==['nice','-n','10','ionice','-c','2','-n','7',str(E/'colabfold_search')]
 assert args[10]==str(DB)
 assert version('colabfold')=='1.6.1'
 mm=subprocess.check_output([str(E/'mmseqs'),'version'],text=True).strip()
 assert mm=='18.8cc5c'
 override={'PATH':str(E)+':'+os.environ['PATH'],'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'32','MMSEQS_IGNORE_INDEX':'1'}
 with (B/'logs/b1_cpu_preflight.jsonl').open('a') as h:
  while True:
   sample=cpu_context();h.write(json.dumps(sample)+'\n');h.flush()
   if sample['may_start']:break
   time.sleep(300)
 assert not A3M.exists()
 lock=B/'B1_frozen_runtime_input.json'
 record(lock,dict(phase='B1_CPU',time=time0(),command=args,environment=override,tools={'python':sys.version,'colabfold':version('colabfold'),
    'mmseqs':mm,'colabfold_search_binary':meta(E/'colabfold_search'),'mmseqs_binary':meta(E/'mmseqs')},
    sources=[meta(accepted),meta(FA),meta(TR),meta(ds_path),meta(prior),meta(Path(__file__))],
    known_db_prefix_rows=[dict(name=x.name,bytes=x.stat().st_size,resolved=str(x.resolve())) for x in sorted(DB.iterdir()) if x.name.startswith(('uniref30_2103_db','colabfold_envdb_202108_db'))]))
 with (B/'logs/B1_colabfold_search.log').open('xb') as f:
  p=subprocess.Popen(args,cwd=B,env=dict(os.environ,**override),stdout=f,stderr=subprocess.STDOUT)
  record(B/'logs/B1_search_live_process.json',dict(pid=p.pid,supervisor=os.getpid(),command=args,time=time0()))
  rc=p.wait()
 if rc:
  record(B/'B1_failure_v1.json',dict(returncode=rc,time=time0(),log=meta(B/'logs/B1_colabfold_search.log')))
  sys.exit(rc)
 found={p.stem for p in A3M.glob('*.a3m')}
 assert found==set(fa),(sorted(set(fa)-found),sorted(found-set(fa)))
 with ProcessPoolExecutor(max_workers=8) as p: z=list(p.map(compare,sorted(fa.items())))
 h=B/'TS115_B1_a3m_source_depth_neff.tsv'
 with h.open('x',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(z[0]),delimiter='\t',lineterminator='\n');wr.writeheader();wr.writerows(z)
 record(B/'B1_receipt.json',dict(status='PASS',completed=time0(),input=meta(lock),exit_code=rc,targets=len(z),all_82_A3M_first_sequences_exact=True,
  new_gpu_jobs=0,neff_rule='80% identity on jointly nongap aligned columns. Remove lowercase insertions, deterministic at most 256 evenly spaced rows, sum inverse sampled neighbourhood then scale by depth/sample.',
  neff_source=meta(P/'scripts/a3m_sample_identity.cpp'),neff_binary=meta(P/'a3m_depth_source_comparison_v1/a3m_sample_identity.so'),
  stats={k:stats([r[k] for r in z]) for k in ('raw_a3m_entries','column_neff_original_protocol')},
  outputs={'table':meta(h),'log':meta(B/'logs/B1_colabfold_search.log'),'a3m':[meta(Path(r['A3M_path'])) for r in z]}))
 print('B1 PASS',sha(B/'B1_receipt.json'),flush=True)
if __name__=='__main__':main()
