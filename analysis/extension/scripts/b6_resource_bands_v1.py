"""Set a conservative Boltz-1 runtime limit from accepted length-stratified trials."""
from pathlib import Path
from functools import lru_cache
import csv
import hashlib
import json
import math

R = Path(__file__).resolve().parents[1]
QUEUE = R/'b6_full_queue_v1'
ROSTER = R/'prepared_inputs_v1/family_roster.tsv'
PROTOCOL = R/'b6_native_protocol_v2.json'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


@lru_cache
def lengths():
    reg = json.loads((QUEUE/'receipt.json').read_bytes())
    assert sha(ROSTER) == reg['roster_sha256']
    with ROSTER.open(newline='') as stream:
        items = {r['target_id']:int(r['sequence_length']) for r in csv.DictReader(stream,delimiter='\t')}
    assert len(items) == 408
    return items


def band(peak,extra):
    return max(4096,math.ceil((peak*1.20+extra)/256)*256)


def budget(job, acceptance):
    full = band(acceptance['peak_mib'],512)
    components = acceptance.get('component_receipts',[])
    if job['model'] != 'boltz1' or len(components) != 3:
        return full,dict(method='full_condition_peak',peak_mib=acceptance['peak_mib'])
    assert acceptance['protocol_sha256']==sha(PROTOCOL)
    selected = json.loads((R/'extension_protocol_v1.json').read_bytes())['resource_probe']['targets']
    assert {c['target'] for c in components} == set(selected)
    assert max(lengths()[t] for t in job['targets']) == job['max_length']
    selected_length = lengths()[selected[1]]
    if job['max_length'] > selected_length:
        return full,dict(method='full_condition_peak',peak_mib=acceptance['peak_mib'])
    narrow=[]
    for c in components:
        if lengths()[c['target']] > selected_length:
            continue
        f=Path(c['source'])
        assert sha(f) == c['sha256']
        evidence = json.loads(f.read_bytes())
        assert evidence['status']=='PASS_B6_NATIVE_INPUT_COORDINATES_SAMPLE_SELECTION'
        assert evidence['model']=='boltz1' and evidence['mode']==job['mode']
        assert evidence['n']==1 and evidence['samples']==5 and evidence['peak_mib']==c['peak_mib']
        narrow.append(c)
    small = max(z['peak_mib'] for z in narrow)
    return band(small,1024),dict(method='authenticated_short_and_median_peak_with_1024_mib_increment',
                               accepted_upper_length=selected_length,job_max_length=job['max_length'],
                               peak_mib=small,component_receipts=narrow)
