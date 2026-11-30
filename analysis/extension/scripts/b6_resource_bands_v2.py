"""Check B6 resource evidence and cap formal dispatch to the measured length band."""
import hashlib
import json
import math
from pathlib import Path

from b6_resource_bands_v1 import lengths

R=Path(__file__).resolve().parents[1]
SHORT=R/'b6_short_length_gate_v1'
FULL=R/'b6_full_execution_v1/probe_acceptance'
ROLE_PASS='PASS_B6_NATIVE_INPUT_COORDINATES_SAMPLE_SELECTION'
BAND_PASS='PASS_B6_RESOURCE_BAND_UP_TO_INDEPENDENT_MEDIAN'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def proof_paths(model,mode):
    return FULL/model/mode/'receipt.json', SHORT/model/mode/'receipt.json'


def selection():
    frozen=read(R/'extension_protocol_v1.json')['resource_probe']
    ids=frozen['targets']
    assert len(ids)==3 and len(set(ids))==3
    return tuple(ids),frozen['seed']


def component(model,mode,entry):
    p=Path(entry['source'])
    record=read(p)
    assert sha(p)==entry['sha256'] and record['status']==ROLE_PASS
    assert record['model']==model and record['mode']==mode
    assert record['n']==1 and record['samples']==5
    assert record['peak_mib']==entry['peak_mib'] and record['peak_mib']>0
    request=p.parents[1]/'request.json'
    plan=read(request)
    execution=p.parents[1]/'execution_receipt.json'
    assert sha(request)==record['request_sha256'] and sha(execution)==record['execution_sha256']
    assert plan['targets']==[entry['target']] and plan['mode']==mode
    seeds=plan.get('seeds',[plan.get('seed')])
    assert seeds==[selection()[1]]
    assert plan['protocol_sha256']==sha(R/'b6_native_protocol_v2.json')
    assert read(execution)['returncode']==0
    assert sha(p.parent/'validated_outputs.tsv')==record['output_table_sha256']
    assert sha(p.parent/'all_samples.tsv')==record['all_samples_sha256']
    return record


def budget(job,full,short):
    model,mode=job['model'],job['mode']
    targets=lengths()
    assert job['max_length']==max(targets[t] for t in job['targets'])
    ceiling=targets[selection()[0][1]]
    full_path,short_path=proof_paths(model,mode)
    if short is not None and job['max_length']<=ceiling:
        assert short['status']==BAND_PASS and short['maximum_job_length']==ceiling
        assert short['model']==model and short['mode']==mode
        assert short['protocol_sha256']==sha(R/'b6_native_protocol_v2.json')
        components=short['component_receipts']
        assert {q['target'] for q in components}==set(selection()[0][:2])
        assert len(components)==2
        observed=max(component(model,mode,c)['peak_mib'] for c in components)
        assert observed==short['peak_mib']
        margin=1536 if model=='alphafold3' else 1024
        cap=max(5120, math.ceil((observed*1.2+margin)/256)*256)
        return cap,short_path,dict(method='authenticated_short_and_median',ceiling=ceiling,
                               job_max_length=job['max_length'],observed_peak_mib=observed)
    if full is not None:
        assert full['status']==ROLE_PASS and full['n']==3 and full['samples']==15 and full['peak_mib']>0
        return max(4096,math.ceil((full['peak_mib']*1.20+512)/256)*256),full_path,\
               dict(method='independently_validated_full_length',observed_peak_mib=full['peak_mib'])
    return None
