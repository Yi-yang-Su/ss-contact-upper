#!/usr/bin/env python3
import datetime
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys
import pandas as pd

ROOT = Path('./research')
OUT = ROOT/'postprocessed_20261026/turn_subtype_recovery/v59_metric_definition_repair_20261118_v2'
SCRIPT = ROOT/'scripts/metric_definition_repair_v59_20261118.py'
sys.path.insert(0, str(ROOT/'src'))
from ss_upper_limit.secondary_metrics import qseg_score, information_index_from_confusion
spec = importlib.util.spec_from_file_location('repair', SCRIPT)
repair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repair)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name, data):
    (OUT/name).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
def clean(value):
    return None if math.isnan(value) else value

oldbase = ROOT/'reproducibility/full_metric_alignment_goal_execution_20261113_v1/code/wp07_gate_v6'
oldscript = oldbase/'fda_structural_counterexamples_v1.py'
oldresult = oldbase/'GOAL_V59_FDA_20261116/F_DA_STRUCTURAL_COUNTEREXAMPLES_V1.json'
assert sha(oldscript) == '99a20767ca049f5baf550e36499a46c0d4f4309dd2ed0d8826666d3ab223a7ac'
assert sha(oldresult) == '6f5697f4c39621ab68a4249553b20d449175f1d59c50bf0b402bd49d110626b2'
old = json.loads(oldresult.read_text())
new = json.loads((OUT/'results.json').read_text())
assert [r['class'] for r in old['classes']] == [r['legacy_case'] for r in new['legacy_cases']]
comparisons = []
for a, b in zip(old['classes'], new['legacy_cases']):
    comparisons.append(dict(case=a['class'], historical_V1=a, manuscript_definition_V2=b))
dump('legacy_comparison.json', comparisons)

fixtures = [(t,p,None) for t in 'HGIEBTSC' for p in 'HGIEBTSC']
seqs = [''.join(s) for s in itertools.product('HEC', repeat=2)]
fixtures += [(t,p,None) for t in seqs for p in seqs]
fixtures += [('HHHH','THHH',None),('HHHEEE','HHEHEE',None),('HHEE','HEEE',None),
             ('HHEE','HEEE',[1,1,0,1]),('HEC','EHC',None),('CEH','CHE',None),
             ('HE','EH',[0,0]),('HE','EH',[1,0]),('','',None)]
checked = []
for t,p,mask in fixtures:
    valid = [True]*len(t) if mask is None else mask
    expected = repair.direct_context(t,p,valid)['qseg']
    expected = float(expected) if expected is not None else None
    observed = clean(qseg_score(list(t),list(p),valid,tuple('HGIEBTSC'))['qseg'])
    assert repair.close(expected, observed), (t,p,mask,expected,observed)
    checked.append(dict(truth=t,prediction=p,mask=valid,expected=expected,observed=observed))
dump('retained_qseg_checks.json', checked)
information_checks = 0
for k, values in [(2,range(3)),(3,range(2))]:
    for flat in itertools.product(values, repeat=k*k):
        c = [list(flat[i:i+k]) for i in range(0,k*k,k)]
        expected = repair.matrix_metrics(c)['qinf']
        observed = clean(information_index_from_confusion(pd.DataFrame(c))['information_index'])
        assert repair.close(expected,observed), (c,expected,observed)
        information_checks += 1
sources = [oldscript, oldresult, SCRIPT, Path(__file__), OUT/'results.json',
           ROOT/'src/ss_upper_limit/secondary_metrics.py', ROOT/'src/ss_upper_limit/constants.py',
           ROOT/'docs/manuscripts/submission/manuscript/manuscript_master.md',
           ROOT/'docs/manuscripts/submission/supplementary/supplementary_master.md']
bindings = [dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in sources]
dump('source_bindings.json', bindings)
for p in sources[-2:]:
    (OUT/(p.stem+'.input.md')).write_bytes(p.read_bytes())
dump('verification.json', dict(status='PASS_TECHNICAL_DEFINITION_CHECKS_ONLY',
     utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), python=sys.version,
     pandas=pd.__version__, retained_qseg_checks=len(checked), retained_qinf_checks=information_checks,
     old_script_and_result_unchanged=True, fixed_legacy_case_names_matched=13,
     manuscript_definition_sections='Main Structural endpoints; SI S1.2 lines 114-146 at captured version',
     legacy_case_limitations={
         'independent_marginal_qinf_near_zero':'Rounded legacy matrix is not exactly independent; exact product fixture added.',
         'confusion_position_permutation_invariant':'Legacy input relabels rows and columns, not sequence positions.',
         'pm1_pm2_boundary_shift':'Counts alone do not encode boundary positions.',
         'gap_zero_denominator_class':'Legacy matrix has no empty margin; actual empty-margin and zero-denominator fixtures added.',
         'reverse_axis':'Legacy fixture reverses class axes; Qseg sequence reversal is not invariant and is separately checked.',
         'qseg_boundary_credit_three_quarter':'Legacy sequence has no reciprocal boundary mismatch; correct score is accuracy 0.75.'},
     scientific_review='DEFERRED_USER_ASTRA', manuscript_results_changed=False,
     production_implementation_modified=False, goal_complete=False))
print((OUT/'verification.json').read_text())
