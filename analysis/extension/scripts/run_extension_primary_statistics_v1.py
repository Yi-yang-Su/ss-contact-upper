"""Run the frozen primary statistics after all registered pair receipts exist."""
from pathlib import Path
import fcntl,hashlib,json,os,subprocess,time,traceback

R=Path(__file__).resolve().parents[1]
OUT=R/'extension_primary_statistics_run_v1'
PYTHON='./external/conda/envs/ss_upper_limit/bin/python'
TURN=R/'extension_turn_effect_replay_v1'
B6=R/'b6_paired_scoring_v1'

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
    return json.loads(path.read_text())

def save(path,value):
    t=path.with_suffix('.tmp')
    t.write_text(json.dumps(value,indent=2))
    t.replace(path)

def call(script,args,log):
    env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    with log.open('x') as f:
        subprocess.run([PYTHON,str(R/'scripts'/script),*args],stdout=f,stderr=subprocess.STDOUT,env=env,check=True)

def turn_sources(plan):
    for model in plan['models']:
        for seed in plan['seeds']:
            if (model,seed)==('af2_model1',20260912):
                yield model,seed,R/'extension_turn_pairs_primary_regression_v2',['--legacy']
            elif model.startswith('af2_model'):
                source=TURN/f'b5_{model[4:]}_seed{seed}'
                assert (source/'completion.json').exists()
                yield model,seed,source/'effects',['--binding-dir',str(source)]
            else:
                source=B6/f'{model}_seed{seed}_full_turn'
                accepted=TURN/f'b6_{source.name}'/'completion.json'
                assert accepted.exists()
                yield model,seed,source/'effects',['--binding-dir',str(source)]

def main():
    OUT.mkdir()
    plan=read(R/'extension_statistics_contract_v1/contract.json')
    with (OUT/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            progress={
                'b5_formal_pair_batches':sum(read(x)['formal'] for x in (R/'b5_paired_scoring_v2').glob('*/completion.json')),
                'b6_formal_pair_batches':len(list(B6.glob('*/completion.json'))),
                'b5_turn_effects':len(list(TURN.glob('b5_*/completion.json'))),
                'b6_turn_effects':len(list(TURN.glob('b6_*/completion.json')))
            }
            required={'b5_formal_pair_batches':56,'b6_formal_pair_batches':204,'b5_turn_effects':14,'b6_turn_effects':6}
            save(OUT/'progress.json',dict(status='WAITING_ON_REGISTERED_DATA',pid=os.getpid(),actual=progress,expected=required))
            assert all(progress[k]<=required[k] for k in required)
            if progress==required:
                break
            time.sleep(60)
        seals=OUT/'turn_source_validation'
        seals.mkdir()
        for model,seed,source,flags in turn_sources(plan):
            target=seals/f'{model}_seed{seed}'
            call('verify_extension_turn_pairs_v2.py',[*flags,'--results',str(source),'--out',str(target)],seals/(target.name+'.log'))
        cells=OUT/'primary_cells'
        stats=OUT/'statistics'
        call('build_extension_primary_cells_v2.py',['--turn-source-seals',str(seals),'--out',str(cells)],OUT/'build_inputs.log')
        call('summarize_extension_primary_effects_v1.py',['--cells',str(cells),'--out',str(stats)],OUT/'statistics.log')
        call('verify_extension_primary_statistics_v1.py',['--cells',str(cells),'--stats',str(stats),'--out',str(stats/'independent')],OUT/'verify.log')
        v=stats/'independent/receipt.json'
        assert read(v)['status']=='PASS_INDEPENDENT_PRIMARY_STATISTICS_REPLAY'
        save(OUT/'receipt.json',dict(status='PRIMARY_STATISTICS_INDEPENDENT_PASS',inputs=str(cells/'receipt.json'),
            inputs_sha256=sha(cells/'receipt.json'),statistics=str(stats/'receipt.json'),statistics_sha256=sha(stats/'receipt.json'),
            independent=str(v),independent_sha256=sha(v),
            scope='Seven frozen primary endpoints, TURN detection companion, per-seed H supports, common-support interactions and Holm families. Full secondary evaluation and final editorial approval remain separate.'))

if __name__=='__main__':
    try:
        main()
    except BaseException:
        if OUT.is_dir():
            save(OUT/'failure.json',dict(error=traceback.format_exc()))
        raise
