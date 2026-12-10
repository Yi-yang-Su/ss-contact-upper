#!/usr/bin/env python3
import datetime
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path('./external/project/ss_upper_limit')
OUT = ROOT/'postprocessed_20261026/turn_subtype_recovery/nondeferred_source_followup_20261118_v1'
def dump(name, data):
    (OUT/name).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
def sha(b):
    return hashlib.sha256(b).hexdigest()
dump('u6_initial_interruption.json', dict(state='INTERRUPTED_BEFORE_FIRST_RESPONSE_RECEIPT',
     reason='urllib per-socket timeout did not provide a total wall-clock limit; stopped owned process after more than two minutes',
     script=str(ROOT/'scripts/nondeferred_source_followup_20261118.py'),
     original_script_sha256=sha((ROOT/'scripts/nondeferred_source_followup_20261118.py').read_bytes()),
     no_absence_inference=True))
urls = [
 'https://mdpi-res.com/d_attachment/biomolecules/biomolecules-11-01627/article_deploy/biomolecules-11-01627-s001.zip',
 'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8615938/supplementaryFiles',
]
attempts = []
for i,url in enumerate(urls):
    target = OUT/f'u6_bounded_response_{i}.bin'
    receipt = dict(url=url, utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    command = ['curl','--silent','--show-error','--location','--connect-timeout','10',
               '--max-time','30','--max-filesize','26214400','--output',str(target),
               '--write-out','%{http_code}\n%{url_effective}\n%{content_type}\n',url]
    try:
        r = subprocess.run(command, capture_output=True, timeout=40)
        receipt.update(exit_code=r.returncode, response_metadata=r.stdout.decode(errors='replace'),
                       stderr=r.stderr.decode(errors='replace'), command=command)
        if target.exists():
            data = target.read_bytes()
            receipt.update(sha256=sha(data), bytes=len(data), saved=str(target))
        else:
            data = b''
        if r.returncode:
            receipt['state'] = 'REQUEST_FAILED'
        elif not zipfile.is_zipfile(io.BytesIO(data)):
            receipt['state'] = 'NOT_ZIP_RESPONSE'
        else:
            members = []
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                assert sum(m.file_size for m in z.infolist()) < 100*1024*1024
                assert z.testzip() is None
                for name in z.namelist():
                    content = z.read(name)
                    item = dict(name=name,sha256=sha(content),bytes=len(content))
                    if name.endswith('.zip'):
                        with zipfile.ZipFile(io.BytesIO(content)) as inner:
                            assert sum(m.file_size for m in inner.infolist()) < 100*1024*1024
                            assert inner.testzip() is None
                            item['nested_members'] = [dict(name=n,sha256=sha(inner.read(n))) for n in inner.namelist()]
                    members.append(item)
            receipt.update(state='ZIP_CRC_VERIFIED',members=members)
    except Exception as error:
        receipt.update(state='BOUNDED_REQUEST_OR_VALIDATION_FAILED',error=str(error))
    attempts.append(receipt)
    dump('u6_bounded_retrieval_attempts.json',attempts)
sources = json.loads((OUT/'registered_evidence_checks.json').read_text())
runner = json.loads((OUT/'historical_runner_search.json').read_text())
dump('summary.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
     evidence_files=len(sources),evidence_mismatches=sum(not x['matches'] for x in sources.values()),
     runner_files_hashed=runner['files_hashed'],exact_runner_matches=runner['matches'],
     u6_attempt_states=[x['state'] for x in attempts],scientific_acceptance=False,
     deferred_categories_executed=False, goal_complete=False))
print((OUT/'summary.json').read_text())
