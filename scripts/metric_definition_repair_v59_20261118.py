#!/usr/bin/env python3
"""V59 versioned definition repair; symbolic checks only, no scientific adoption."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path


def matrix_metrics(c):
    k = len(c)
    assert all(len(row) == k for row in c)
    assert all(isinstance(v, int) and v >= 0 for row in c for v in row)
    n = sum(map(sum, c))
    if not n:
        return dict(n=0, exact=None, mcc=None, qinf=None)
    rows = list(map(sum, c))
    cols = [sum(c[i][j] for i in range(k)) for j in range(k)]
    correct = sum(c[i][i] for i in range(k))
    numerator = n * correct - sum(a*b for a, b in zip(rows, cols))
    denominator2 = (n*n-sum(a*a for a in rows))*(n*n-sum(b*b for b in cols))
    h = -sum((a/n)*math.log(a/n) for a in rows if a)
    mi = sum(c[i][j]/n*math.log(c[i][j]*n/(rows[i]*cols[j]))
             for i in range(k) for j in range(k) if c[i][j])
    if abs(mi) < 1e-12:
        mi = 0.0
    return dict(n=n, exact=correct/n,
                mcc=numerator/math.sqrt(denominator2) if denominator2 else None,
                qinf=min(1., max(0., mi/h)) if h > 0 else None)


def observation_metrics(c):
    """Independent exact centered one-hot covariance and conditional entropy."""
    obs = [(a, b) for a, row in enumerate(c) for b, count in enumerate(row)
           for _ in range(count)]
    n = len(obs)
    if not n:
        return dict(n=0, exact=None, mcc=None, qinf=None)
    k = len(c)
    mt = [Fraction(sum(a == j for a, b in obs), n) for j in range(k)]
    mp = [Fraction(sum(b == j for a, b in obs), n) for j in range(k)]
    cov = vt = vp = Fraction(0)
    for a, b in obs:
        for j in range(k):
            x, y = int(a == j)-mt[j], int(b == j)-mp[j]
            cov += x*y
            vt += x*x
            vp += y*y
    entropy = -sum(float(p)*math.log2(float(p)) for p in mt if p)
    conditional = 0.
    for b in range(k):
        subset = [a for a, pred in obs if pred == b]
        if subset:
            conditional += len(subset)/n * -sum(
                (v/len(subset))*math.log2(v/len(subset)) for v in Counter(subset).values())
    information = entropy-conditional
    if abs(information) < 1e-12:
        information = 0.
    return dict(n=n, exact=sum(a == b for a, b in obs)/n,
                mcc=float(cov)/math.sqrt(float(vt*vp)) if vt*vp else None,
                qinf=min(1., max(0., information/entropy)) if entropy > 0 else None)


def direct_context(t, p, mask=None):
    assert len(t) == len(p)
    mask = [True]*len(t) if mask is None else list(mask)
    assert len(mask) == len(t)
    groups = {x: g for chars, g in [('HGI', 'H'), ('EB', 'E'), ('TSC', 'C')] for x in chars}
    assert all(t[i] in groups and p[i] in groups for i in range(len(t)) if mask[i])
    def context(s, i):
        own = groups[s[i]]
        for j in (i-1, i+1):
            if 0 <= j < len(s) and mask[j] and groups[s[j]] != own:
                return groups[s[j]]
        return own
    n, hit, boundary = sum(mask), 0, 0
    for i in range(len(t)):
        if not mask[i]:
            continue
        if t[i] == p[i]:
            hit += 1
        elif (groups[t[i]] != groups[p[i]] and context(t, i) == groups[p[i]]
              and context(p, i) == groups[t[i]]):
            boundary += 1
    return dict(n=n, correct=hit, boundary=boundary,
                exact=Fraction(hit, n) if n else None,
                qseg=Fraction(4*hit+3*boundary, 4*n) if n else None)


def expanded_context(t, p, mask=None):
    """Independent contiguous-run expanded-label distortion matrix."""
    mask = [True]*len(t) if mask is None else list(mask)
    mapping = dict(H=0, G=0, I=0, E=1, B=1, T=2, S=2, C=2)
    valid_runs, run = [], []
    for index, valid in enumerate(mask):
        if valid:
            run.append(index)
        elif run:
            valid_runs.append(run)
            run = []
    if run:
        valid_runs.append(run)
    counts = Counter()
    for indexes in valid_runs:
        expanded = []
        for sequence in (t, p):
            values = [mapping[sequence[i]] for i in indexes]
            labels = []
            for j, group in enumerate(values):
                ctx = group
                if j+1 < len(values) and values[j+1] != group:
                    ctx = values[j+1]
                if j and values[j-1] != group:
                    ctx = values[j-1]
                labels.append((sequence[indexes[j]], ctx))
            expanded.append(labels)
        counts.update(zip(*expanded))
    loss, n = Fraction(0), sum(counts.values())
    for ((s, c), (u, d)), count in counts.items():
        cost = Fraction(1)
        if s == u:
            cost = Fraction(0)
        elif mapping[s] != mapping[u] and c == mapping[u] and d == mapping[s]:
            cost = Fraction(1, 4)
        loss += count*cost
    return 1-loss/n if n else None


def close(a, b):
    return a is None and b is None or a is not None and b is not None and math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12)


def check_matrix(c):
    a, b = matrix_metrics(c), observation_metrics(c)
    assert all(close(a[key], b[key]) for key in ('n', 'exact', 'mcc', 'qinf')), (c, a, b)
    return a


def check_context(t, p, mask=None):
    a, b = direct_context(t, p, mask), expanded_context(t, p, mask)
    assert a['qseg'] == b, (t, p, mask, a, b)
    if a['n']:
        assert a['exact'] <= b <= Fraction(3, 4)+a['exact']/4
        assert b-a['exact'] == Fraction(3*a['boundary'], 4*a['n'])
    return {k: float(v) if isinstance(v, Fraction) else v for k, v in a.items()}


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    base = [[4,1,0],[0,6,1],[2,0,5]]
    perm = [2,0,1]
    permuted = [[base[perm[i]][perm[j]] for j in range(3)] for i in range(3)]
    original_cases = [
        ('empty_confusion_undefined', []),
        ('zero_entropy_qinf_undefined', [[10,0],[0,0]]),
        ('perfect_diagonal', [[5,0,0],[0,7,0],[0,0,4]]),
        ('constant_prediction', [[3,0,0],[4,0,0],[2,0,0]]),
        ('reversible_permutation_invariant', permuted),
        ('independent_marginal_qinf_near_zero', [[2,4,3],[5,8,7],[8,12,10]]),
        ('confusion_position_permutation_invariant', [[6,0,1],[1,4,0],[0,2,5]]),
        ('pm1_pm2_boundary_shift', [[8,2,0],[1,9,1],[0,2,7]]),
        ('fragmentation_vs_merge_qseg', ('HHHEEE', 'HHEHEE')),
        ('reverse_axis', [[5,0,2],[1,6,0],[0,1,4]]),
        ('gap_zero_denominator_class', [[5,2],[3,4]]),
        ('sparse_support', [[1,0,0,0],[0,0,0,0],[0,0,3,0],[0,0,0,0]]),
        ('qseg_boundary_credit_three_quarter', ('HHHH', 'THHH')),
    ]
    records = []
    for name, fixture in original_cases:
        values = check_context(*fixture) if isinstance(fixture, tuple) else check_matrix(fixture)
        records.append(dict(legacy_case=name, input=fixture, corrected=values))
    assert close(check_matrix(base)['mcc'], 164/math.sqrt(57120))
    assert close(check_matrix(base)['mcc'], check_matrix(permuted)['mcc'])
    assert records[0]['corrected']['exact'] is None
    assert records[1]['corrected']['mcc'] is None and records[1]['corrected']['qinf'] is None
    assert records[2]['corrected']['mcc'] == 1
    assert records[3]['corrected']['mcc'] is None
    assert records[11]['corrected']['mcc'] == 1  # absent classes do not force undefined
    assert records[12]['corrected']['qseg'] == 0.75
    # Old case names do not establish the named property: add real fixed fixtures.
    extra = {
        'exact_product_marginals': check_matrix([[3,5,4],[6,10,8],[9,15,12]]),
        'empty_margin_multiclass_defined': check_matrix([[5,2,0],[3,4,0],[0,0,0]]),
        'true_zero_denominator': check_matrix([[5,0,0],[0,0,0],[0,0,0]]),
        'reciprocal_boundary': check_context('HHEE', 'HEEE'),
        'masked_boundary': check_context('HHEE', 'HEEE', [1,1,0,1]),
        'empty_mask': check_context('HE', 'EH', [0,0]),
        'same_group_wrong_state': check_context('HH', 'GG'),
        'left_precedence_forward': check_context('HEC', 'EHC'),
        'left_precedence_reverse': check_context('CEH', 'CHE'),
    }
    assert extra['exact_product_marginals']['qinf'] == 0
    assert extra['empty_margin_multiclass_defined']['mcc'] is not None
    assert extra['true_zero_denominator']['mcc'] is None
    assert extra['reciprocal_boundary']['qseg'] == 0.9375
    assert extra['masked_boundary']['qseg'] == 2/3
    assert extra['same_group_wrong_state']['qseg'] == 0
    # Deterministic implementation checks, not training seeds or experimental design.
    matrix_checks = 0
    for cells in itertools.product(range(3), repeat=4):
        check_matrix([list(cells[:2]), list(cells[2:])]); matrix_checks += 1
    for cells in itertools.product(range(2), repeat=9):
        check_matrix([list(cells[i:i+3]) for i in (0,3,6)]); matrix_checks += 1
    context_checks = 0
    for n in range(5):
        seqs = list(itertools.product('HEC', repeat=n))
        for t in seqs:
            for p in seqs:
                for mask in itertools.product((False,True), repeat=n):
                    check_context(t, p, mask); context_checks += 1
    for t in itertools.product('HGIEBTSC', repeat=2):
        for p in itertools.product('HGIEBTSC', repeat=2):
            check_context(t, p); context_checks += 1
    result = dict(schema='V59_MANUSCRIPT_DEFINITION_REPAIR_V2', technical_checks_pass=True,
                  legacy_cases=records, supplementary_fixed_checks=extra,
                  exhaustive_matrix_checks=matrix_checks, exhaustive_context_checks=context_checks,
                  scope='symbolic metric implementation verification only',
                  scientific_acceptance=False, new_predictions=False,
                  legacy_V1_reclassified=False, manuscript_estimates_changed=False)
    (out/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('legacy_cases','supplementary_fixed_checks')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
