"""Complete verified historical database preparation, then local-only CPU MSA search."""
import concurrent.futures,datetime,fcntl,gzip,hashlib,json,os,posixpath,shutil,subprocess,tarfile,threading,time,traceback
from pathlib import Path,PurePosixPath
R=Path('./research')
B=R/'postprocessed_20261026/turn_subtype_recovery'
VERIFY=B/'u3_archive_verification_20261118_v1'
O=B/'u3_dated_search_20261118_chat2_v1'
D=R/'data/dated_msa_20221231_prepared_20261118_chat2_v1'
F=B/'u3_protocol_inputs_20261116_v2'
ENV=Path('./external/conda/envs/ss_upper_limit')
MM=Path('./external/conda/bin/mmseqs')
NAMES=['uniref30_2202','colabfold_envdb_202108']
LOCK=threading.Lock()
STATE={}
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');os.replace(tmp,p)
def state(key,val):
    with LOCK:
        STATE[key]=val;save(O/'status.json',dict(updated_utc=now(),pid=os.getpid(),**STATE))
class Hashed:
    def __init__(self,f,name):self.f=f;self.h=hashlib.sha256();self.n=0;self.last=0;self.name=name
    def read(self,n=-1):
        b=self.f.read(n);self.h.update(b);self.n+=len(b)
        if time.monotonic()-self.last>30:
            state(self.name,dict(stage='EXTRACTING',compressed_bytes_read=self.n));self.last=time.monotonic()
        return b
def extract(name):
    receipt=json.loads((VERIFY/(name+'.tar.gz.verification.json')).read_text());p=Path(receipt['path'])
    assert receipt['state']=='VERIFIED_ARCHIVE' and receipt['gzip_integrity'] and receipt['path_safety']
    stat=p.stat();assert stat.st_size==receipt['bytes'] and stat.st_mtime_ns==receipt['source_stat']['mtime_ns']
    members=[]
    with p.open('rb',buffering=8*1024*1024) as raw:
        reader=Hashed(raw,name)
        with gzip.GzipFile(fileobj=reader) as gz:
            with tarfile.open(fileobj=gz,mode='r|',bufsize=8*1024*1024) as archive:
                for m in archive:
                    rel=PurePosixPath(m.name);assert not rel.is_absolute() and '..' not in rel.parts and '\\' not in m.name
                    dest=D/m.name;assert dest.resolve().is_relative_to(D.resolve())
                    if m.isdir():dest.mkdir(parents=True,exist_ok=True);continue
                    assert m.isfile(),('NONREGULAR_MEMBER_REQUIRES_REVIEW',m.name,m.type)
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    h=hashlib.sha256();written=0
                    with archive.extractfile(m) as inp,dest.open('xb') as out:
                        while True:
                            data=inp.read(8*1024*1024)
                            if not data:break
                            out.write(data);h.update(data);written+=len(data)
                    assert written==m.size
                    members.append(dict(name=m.name,bytes=written,sha256=h.hexdigest()))
            while gz.read(8*1024*1024):pass
        assert reader.n==receipt['bytes'] and reader.h.hexdigest()==receipt['sha256']
    assert p.stat().st_mtime_ns==stat.st_mtime_ns
    result=dict(state='EXTRACTED_AND_HASHED',utc=now(),archive_sha256=receipt['sha256'],members=members)
    save(O/(name+'.extraction.json'),result);state(name,result)
    return result
def run(cmd,label,env):
    spec=dict(command=cmd,started_utc=now());save(O/(label+'.command.json'),spec)
    with (O/(label+'.stdout.log')).open('w') as log:
        p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=D)
        state('active',dict(stage=label,pid=p.pid,command=cmd))
        rc=p.wait()
    spec.update(returncode=rc,ended_utc=now());save(O/(label+'.command.json'),spec)
    if rc:raise RuntimeError(label+' failed: '+str(rc))
def main():
    O.mkdir(exist_ok=False);D.mkdir(exist_ok=False)
    shutil.copyfile(__file__,O/'driver.py')
    lock=(D/'.prepare.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.nice(10)
    state('state','WAITING_FOR_EXISTING_ARCHIVE_VERIFICATION')
    save(O/'execution_contract.json',dict(utc=now(),authorization='Current user explicitly resumed full U1-U8',
        verified_source_gate=str(VERIFY/'completion.json'),raw_archive_preserved=True,threads=16,extract_workers=2,
        databases=NAMES,templates=False,environment_pairing=False,gpu_search=False,online_fallback=False,
        search_index_policy='Use supported MMSEQS_IGNORE_INDEX=1 local CPU search; conversion creates MMseqs databases. No downloaded or refreshed index.',
        script_sha256=sha(__file__),mmseqs_sha256=sha(MM),mmseqs_version=subprocess.check_output([str(MM),'version'],text=True).strip(),
        frozen_search_sha256=sha(F/'colabfold_mmseqs_search.py'),fasta_sha256=sha(F/'nonredundant_targets.fasta'),formal_inference=False))
    while not (VERIFY/'completion.json').exists():
        v=json.loads((VERIFY/'status.json').read_text())
        if any(x.get('state')=='FAILED_VERIFICATION' for x in v['items'].values()):raise RuntimeError('Prior archive verification failed')
        try:os.kill(v['pid'],0)
        except ProcessLookupError:raise RuntimeError('Archive verification stopped without completion')
        state('archive_verification_observed',v);time.sleep(30)
    done=json.loads((VERIFY/'completion.json').read_text());assert done['status']=='PASS_ARCHIVE_VERIFICATION'
    shutil.copyfile(VERIFY/'completion.json',O/'archive_verification.input.json')
    size=sum(x['uncompressed_file_bytes'] for x in done['archives']);free=shutil.disk_usage(D).free
    assert free>size*3+200_000_000_000,('INSUFFICIENT_FREE_SPACE',size,free)
    state('state','EXTRACTING_VERIFIED_ARCHIVES')
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(extract,NAMES))
    env=os.environ.copy();env.update(OMP_NUM_THREADS='16',OPENBLAS_NUM_THREADS='2',MMSEQS_FORCE_MERGE='1',MMSEQS_IGNORE_INDEX='1',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
    state('state','CONVERTING_HISTORICAL_DATABASES')
    for name in NAMES:
        assert (D/(name+'.tsv')).exists(),('MISSING_EXPROFILE_TSV',name)
        run([str(MM),'tsv2exprofiledb',str(D/name),str(D/(name+'_db')),'--threads','16','--gpu','0'],name+'.convert',env)
        for suffix in ['', '_seq','_aln']:
            assert (D/(name+'_db'+suffix+'.dbtype')).is_file()
    state('state','HASHING_CONVERTED_DATABASES')
    identities=[]
    for name in NAMES:
        for p in sorted(D.glob(name+'_db*')):
            if p.is_file():
                state('hashing_file',str(p));identities.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p),symlink_target=os.readlink(p) if p.is_symlink() else None))
    save(O/'database_identity.json',dict(databases=identities,archive_identities=done['archives'],utc=now()))
    shutil.copyfile(F/'colabfold_mmseqs_search.py',O/'frozen_colabfold_mmseqs_search.py')
    shutil.copyfile(F/'nonredundant_targets.fasta',O/'queries.fasta')
    command=[str(ENV/'bin/python'),'-I',str(O/'frozen_colabfold_mmseqs_search.py'),str(O/'queries.fasta'),str(D),str(O/'search'),
        '--db1','uniref30_2202_db','--db3','colabfold_envdb_202108_db','--use-env','1','--use-env-pairing','0','--use-templates','0',
        '--pair-mode','unpaired','--threads','16','--gpu','0','--gpu-server','0','--db-load-mode','0','--prefilter-mode','0','--mmseqs',str(MM)]
    state('state','RUNNING_LOCAL_DATED_MSA_SEARCH');run(command,'local_search',env)
    state('state','MSA_SEARCH_EXITED_ZERO_PENDING_INPUT_VALIDATION')
    save(O/'completion.json',dict(status='SEARCH_COMPLETE_NOT_FORMAL_PREDICTION',utc=now(),a3m_files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted((O/'search').glob('*.a3m'))],formal_inference=False))
try:main()
except Exception:
    if O.exists():state('failure',traceback.format_exc());state('state','FAILED')
    raise
