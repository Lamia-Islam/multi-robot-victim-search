#!/usr/bin/env python3
"""Generates paper/table2.csv: taskH campaign (M1 vs B2, n=8, debris world,
240s cap, suppression_mode=hard), same column convention as paper/table1.csv
so the two tables typeset side by side.

Methodology matched to table1.csv (verified by reproducing table1's taskG
Holm numbers from raw_p before trusting this on taskH):
  - exact two-sided Wilcoxon signed-rank over non-zero paired differences
  - Holm step-down within the metric family (M1 vs B2 only here, so
    family_size = number of metrics with a defined test, not metrics x
    baselines)
  - canonical row per (mode, seed) = the last attempt on disk for that
    cell (base run_id, or highest _retryN), same convention as
    scripts/analyze_taskH.py and paper/table1.csv's taskE/taskG rows.

One addition beyond table1's columns: `paired_n`, the number of seeds
where BOTH modes have a defined value for that metric (used by the
Wilcoxon test itself). table1 didn't need this column because none of
its metrics were asymmetrically censored across a comparison the way
time_to_first_victim is here (M1 n=5, B2 n=7, but only 4 seeds have
both).
"""
import csv
import os
import statistics as st
import subprocess
import sys

CSV = 'logs/taskH_campaign.csv'
OUT = 'paper/table2.csv'
CAMPAIGN = 'taskH'
N_SEEDS = 8
CAP_S = 240
COMPARISON = 'M1 vs B2'
SEEDS = [1, 2, 3, 4, 5, 6, 7, 8]
METRICS = ['coverage_pct_final', 'victims_found', 'time_to_first_victim',
           'stagnation_warnings', 'reassignment_events_total']


def canonical_rows(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        base = r['run_id'].split('_retry')[0]
        out[base] = r
    return out


def count_reassignments(csv_path, run_id):
    log = f'{csv_path}.{run_id}.log'
    if not os.path.exists(log):
        return None
    n = 0
    for pat in ('reassignment accepted', 'reassignment REJECTED'):
        r = subprocess.run(['grep', '-c', pat, log], capture_output=True, text=True)
        n += int(r.stdout.strip() or 0)
    return n


def fval(row, key):
    v = row.get(key, '')
    if v is None or v == '':
        return None
    try:
        return float(v)
    except ValueError:
        return None


def wilcoxon(diffs):
    d = [x for x in diffs if x != 0]
    n = len(d)
    if n == 0:
        return None, 0
    mag = sorted((abs(x), i) for i, x in enumerate(d))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and mag[j + 1][0] == mag[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[mag[k][1]] = avg
        i = j + 1
    w_plus = sum(ranks[i] for i in range(n) if d[i] > 0)
    w_minus = sum(ranks[i] for i in range(n) if d[i] < 0)
    w = min(w_plus, w_minus)
    count = 0
    total = 1 << n
    base = list(range(1, n + 1))
    for mask in range(total):
        s = sum(base[b] for b in range(n) if mask >> b & 1)
        if s <= w:
            count += 1
    p = min(1.0, 2.0 * count / total)
    return p, n


def holm(raw_ps):
    """raw_ps: dict metric -> p (float) or None (undefined, excluded).
    Returns dict metric -> holm_p, and the family size used."""
    defined = [(m, p) for m, p in raw_ps.items() if p is not None]
    defined.sort(key=lambda mp: mp[1])
    m = len(defined)
    holm_p = {}
    running_max = 0.0
    for rank, (metric, p) in enumerate(defined, start=1):
        adj = min(1.0, p * (m - rank + 1))
        running_max = max(running_max, adj)
        holm_p[metric] = running_max
    for metric, p in raw_ps.items():
        if p is None:
            holm_p[metric] = None
    return holm_p, m


def main():
    canon = canonical_rows(CSV)
    data = {'M1': {}, 'B2': {}}
    for mode in ('M1', 'B2'):
        for seed in SEEDS:
            row = canon.get(f'{mode}_seed{seed}')
            if row is None:
                continue
            rec = {k: fval(row, k) for k in METRICS if k != 'reassignment_events_total'}
            rec['reassignment_events_total'] = count_reassignments(CSV, row['run_id'])
            data[mode][seed] = rec

    raw_p = {}
    stats = {}
    per_seed_diffs = {}
    for metric in METRICS:
        m1_vals = [data['M1'][s][metric] for s in SEEDS
                   if s in data['M1'] and data['M1'][s][metric] is not None]
        b2_vals = [data['B2'][s][metric] for s in SEEDS
                   if s in data['B2'] and data['B2'][s][metric] is not None]
        paired = [(s, data['M1'][s][metric], data['B2'][s][metric]) for s in SEEDS
                  if s in data['M1'] and s in data['B2']
                  and data['M1'][s][metric] is not None
                  and data['B2'][s][metric] is not None]
        per_seed_diffs[metric] = paired

        m1_mean = st.mean(m1_vals) if m1_vals else None
        m1_std = st.stdev(m1_vals) if len(m1_vals) > 1 else (0.0 if m1_vals else None)
        b2_mean = st.mean(b2_vals) if b2_vals else None
        b2_std = st.stdev(b2_vals) if len(b2_vals) > 1 else (0.0 if b2_vals else None)

        if not paired:
            p = None
        else:
            diffs = [a - b for (_s, a, b) in paired]
            p, _n_nonzero = wilcoxon(diffs)
            if p is None:
                # all paired diffs are exactly zero -- a real, defined result
                # (p=1.0), not an undefined test; keep it in the Holm family.
                p = 1.0

        raw_p[metric] = p
        stats[metric] = dict(
            m1_mean=m1_mean, m1_std=m1_std, m1_n=len(m1_vals),
            b2_mean=b2_mean, b2_std=b2_std, b2_n=len(b2_vals),
            paired_n=len(paired),
        )

    holm_p, family_size = holm(raw_p)

    fieldnames = ['campaign', 'n', 'cap_s', 'comparison', 'metric',
                  'M1_mean', 'M1_std', 'M1_n', 'baseline_mean', 'baseline_std',
                  'baseline_n', 'paired_n', 'raw_p', 'holm_p', 'family_size',
                  'seed', 'diff_M1_minus_B2', 'sign']
    rows_out = []
    for metric in METRICS:
        s = stats[metric]
        rp = raw_p[metric]
        hp = holm_p[metric]
        rows_out.append({
            'campaign': CAMPAIGN, 'n': N_SEEDS, 'cap_s': CAP_S,
            'comparison': COMPARISON, 'metric': metric,
            'M1_mean': f'{s["m1_mean"]:.3f}' if s['m1_mean'] is not None else '',
            'M1_std': f'{s["m1_std"]:.3f}' if s['m1_std'] is not None else '',
            'M1_n': s['m1_n'],
            'baseline_mean': f'{s["b2_mean"]:.3f}' if s['b2_mean'] is not None else '',
            'baseline_std': f'{s["b2_std"]:.3f}' if s['b2_std'] is not None else '',
            'baseline_n': s['b2_n'],
            'paired_n': s['paired_n'],
            'raw_p': f'{rp:.4f}' if rp is not None else 'UNDEFINED',
            'holm_p': f'{hp:.4f}' if hp is not None else 'UNDEFINED',
            'family_size': family_size,
            'seed': '', 'diff_M1_minus_B2': '', 'sign': '',
        })

    for metric in METRICS:
        for (seed, a, b) in per_seed_diffs[metric]:
            d = a - b
            rows_out.append({
                'campaign': CAMPAIGN, 'n': '', 'cap_s': CAP_S,
                'comparison': f'{COMPARISON} (per-seed)', 'metric': metric,
                'M1_mean': '', 'M1_std': '', 'M1_n': '',
                'baseline_mean': '', 'baseline_std': '', 'baseline_n': '',
                'paired_n': '', 'raw_p': '', 'holm_p': '', 'family_size': '',
                'seed': seed,
                'diff_M1_minus_B2': f'{d:+.3f}' if isinstance(d, float) else d,
                'sign': '+' if d > 0 else ('-' if d < 0 else '0'),
            })

    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)

    print(f'wrote {OUT}: {len(rows_out)} rows, family_size={family_size}')
    for metric in METRICS:
        print(f'  {metric}: raw_p={raw_p[metric]} holm_p={holm_p[metric]}')


if __name__ == '__main__':
    sys.exit(main())
