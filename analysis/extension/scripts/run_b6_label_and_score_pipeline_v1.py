"""Label and independently score each verified B6 batch."""
from pathlib import Path
import fcntl,hashlib,json,os,subprocess,time,traceback

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'b6_label_and_score_pipeline_v1'
RUN=ROOT/'b6_full_execution_v1'
PYTHON='./external/conda/envs/ss_upper_limit/bin/python'

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
    return json.loads(path.read_text())

def put(path,data):
    t=path.with_suffix('.tmp')
    t.write_text(json.dumps(data,indent=2))
    t.replace(path)

def call(script,args,log):
    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    with log.open('x') as stream:
        subprocess.run([PYTHON,str(ROOT/'scripts'/script),*args],stdout=stream,stderr=subprocess.STDOUT,env=env,check=True)

def one(name,accepted,formal):
    destination=OUTPUT/name
    destination.mkdir()
    labels=destination/'labels'
    call('label_b6_native_v1.py',['--validation',str(accepted),'--out',str(labels)],destination/'labels.log')
    receipts=[]
    for label_receipt in sorted(labels.glob('*/receipt.json')):
        d=label_receipt.parent
        tag=d.name
        validation=d/'independent_validation'
        score=destination/'scores'/tag
        score.parent.mkdir(exist_ok=True)
        call('verify_b6_native_labels_v1.py',['--labels',str(d),'--out',str(validation)],destination/(tag+'_labels_replay.log'))
        call('score_extension_native_v3.py',['--labels',str(d),'--out',str(score)],destination/(tag+'_score.log'))
        call('verify_extension_native_scores_v2.py',['--labels',str(d),'--scores',str(score),'--out',str(score/'independent_validation')],destination/(tag+'_score_replay.log'))
        receipt=score/'independent_validation/receipt.json'
        independent=read(receipt)
        assert independent['status']=='PASS_NATIVE_SS_MASK_CONTACT_COUNTS_AP_TURN_COUNTS'
        receipts.append(dict(receipt=str(receipt),sha256=sha(receipt),cells=independent['n']))
    total=sum(x['cells'] for x in receipts)
    assert total==read(accepted/'receipt.json')['n']
    put(destination/'completion.json',dict(status='PASS_B6_LABEL_AND_NATIVE_PRIMARY_SCORE_REPLAY',formal=formal,cells=total,checks=receipts,
        output_validation_sha256=sha(accepted/'receipt.json')))

def main():
    OUTPUT.mkdir()
    sealed_plan=read(ROOT/'b6_full_queue_v1/receipt.json')
    with (OUTPUT/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            ready={}
            for file in RUN.glob('*/completion.json'):
                seal=read(file)
                if seal['status']!='PASS_INDEPENDENT_B6_BATCH':
                    continue
                accepted=file.parent/'independent_validation'
                assert sha(accepted/'receipt.json')==seal['validation_sha256']
                ready[file.parent.name]=accepted,True
            for file in (RUN/'probe_acceptance').glob('*/*/receipt.json'):
                ready['probe_'+file.parent.parent.name+'_'+file.parent.name]=file.parent,False
            for name,(accepted,formal) in sorted(ready.items()):
                destination=OUTPUT/name
                if destination.exists():
                    continue
                try:
                    one(name,accepted,formal)
                except Exception:
                    put(destination/'failure.json',dict(error=traceback.format_exc()))
            accepted=[read(f) for f in OUTPUT.glob('*/completion.json')]
            formal=[x for x in accepted if x['formal']]
            put(OUTPUT/'progress.json',dict(pid=os.getpid(),formal_batches=len(formal),formal_cells=sum(x['cells'] for x in formal),
                probe_batches=len(accepted)-len(formal),failures=len(list(OUTPUT.glob('*/failure.json')))))
            if len(formal)==sealed_plan['batches']:
                assert sum(x['cells'] for x in formal)==sealed_plan['cells']
                return
            time.sleep(30)

if __name__=='__main__':
    main()
