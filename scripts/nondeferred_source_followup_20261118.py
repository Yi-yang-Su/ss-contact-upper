#!/usr/bin/env python3
"""Bounded retained-source checks for U1/U4/U6/U7. No new scientific claims."""
import csv
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import time
import urllib.request
import zipfile

ROOT = Path('./external/project/ss_upper_limit')
BASE = ROOT/'postprocessed_20261026/turn_subtype_recovery'
OUT = BASE/'nondeferred_source_followup_20261118_v1'
OUT.mkdir(exist_ok=False)
def sha(data):
    return hashlib.sha256(data).hexdigest()
def dump(name, data):
    (OUT/name).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')

matrix = BASE/'u1_u8_technical_requirement_audit_20261116_v1/technical_requirement_matrix.tsv'
rows = list(csv.DictReader(matrix.open(), delimiter='\t'))
source_checks = {}
for row in rows:
    if not row['requirement_id'].startswith(('U1.', 'U4.', 'U6.', 'U7.')):
        continue
    paths = row['evidence_paths'].split(' | ')
    hashes = row['evidence_sha256'].split(' | ')
    for name, expected in zip(paths, hashes):
        if not name or name in source_checks:
            continue
        p = Path(name)
        current = sha(p.read_bytes()) if p.is_file() else None
        source_checks[name] = dict(expected_sha256=expected, observed_sha256=current,
                                   matches=current == expected)
dump('registered_evidence_checks.json', source_checks)

target = '79aca8ff888f88e80749a3723a9f12316f872e44f005a9d75a2bed01695ce17d'
start = time.monotonic()
scanned, matches, errors, pruned = [], [], [], []
# Explicit, bounded source-only search; no structure arrays, weights or test-label reads.
roots = ['src', 'scripts', 'backups', 'archive', 'reproducibility', 'homologous_structure_ceiling']
stop = False
for relative in roots:
    top = ROOT/relative
    for directory, children, names in os.walk(top, followlinks=False, onerror=lambda e: errors.append(str(e))):
        depth = len(Path(directory).relative_to(top).parts)
        if depth >= 8:
            pruned.extend(str(Path(directory)/c) for c in children)
            children[:] = []
        children[:] = [c for c in children if c not in
                       {'__pycache__', '.git', 'site-packages', 'node_modules', 'data',
                        'predictions', 'structures', 'features', 'native', 'mmcif'}]
        for name in names:
            if not (name.endswith('.py') or '.py.bak' in name or name.endswith('.sh')):
                continue
            p = Path(directory)/name
            try:
                if p.is_symlink() or p.stat().st_size > 8*1024*1024:
                    continue
                digest = sha(p.read_bytes())
                scanned.append(dict(path=str(p), sha256=digest))
                if digest == target:
                    matches.append(str(p))
            except OSError as error:
                errors.append(str(error))
        if time.monotonic()-start > 70 or len(scanned) >= 25000:
            stop = True
            break
    if stop:
        break
dump('historical_runner_source_inventory.json', scanned)
dump('historical_runner_search.json', dict(expected_sha256=target, matches=matches,
     files_hashed=len(scanned), roots=roots, max_depth=8, time_limit_seconds=70,
     early_limit_reached=stop, errors=errors, depth_pruned_count=len(pruned),
     exact_source_recovered=bool(matches), global_absence_proven=False,
     limitation='Only enumerated readable source files checked; archives not expanded; missing run hashes remain unknown.'))

urls = [
 'https://mdpi-res.com/d_attachment/biomolecules/biomolecules-11-01627/article_deploy/biomolecules-11-01627-s001.zip',
 'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8615938/supplementaryFiles',
]
attempts = []
for i, url in enumerate(urls):
    receipt = dict(url=url, checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    try:
        req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0 source-verification'})
        with urllib.request.urlopen(req, timeout=25) as response:
            data = response.read(25*1024*1024+1)
            receipt.update(status=response.status, final_url=response.url,
                           content_type=response.headers.get('Content-Type'), bytes=len(data))
        if len(data) > 25*1024*1024:
            raise ValueError('Response exceeds bounded 25 MiB retrieval')
        saved = OUT/f'u6_response_{i}.bin'
        saved.write_bytes(data)
        receipt.update(sha256=sha(data), saved=str(saved))
        if not zipfile.is_zipfile(io.BytesIO(data)):
            receipt['state'] = 'NOT_ZIP_RESPONSE'
        else:
            members = []
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                assert sum(m.file_size for m in z.infolist()) < 100*1024*1024
                assert z.testzip() is None
                for name in z.namelist():
                    content = z.read(name)
                    members.append(dict(name=name, bytes=len(content), sha256=sha(content)))
                    if name.endswith('.zip'):
                        with zipfile.ZipFile(io.BytesIO(content)) as inner:
                            assert sum(m.file_size for m in inner.infolist()) < 100*1024*1024
                            assert inner.testzip() is None
                            members[-1]['nested_members'] = [dict(name=n, sha256=sha(inner.read(n))) for n in inner.namelist()]
            receipt.update(state='ZIP_CRC_VERIFIED', members=members)
    except Exception as error:
        receipt.update(state='RETRIEVAL_OR_VALIDATION_FAILED', error=str(error))
    attempts.append(receipt)
    dump('u6_retrieval_attempts.json', attempts)
dump('summary.json', dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
     evidence_files=len(source_checks), evidence_mismatches=sum(not v['matches'] for v in source_checks.values()),
     runner_files_hashed=len(scanned), exact_runner_matches=matches,
     u6_attempt_states=[x['state'] for x in attempts], scientific_acceptance=False,
     deferred_categories_executed=False, goal_complete=False))
print((OUT/'summary.json').read_text())
