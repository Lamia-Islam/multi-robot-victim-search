#!/usr/bin/env python3
"""taskI analysis: M1(geodesic) vs the EXISTING taskH B2 data (no B2 re-run,
per instruction). M1 comes from logs/taskI_campaign.csv (kernel_mode=
geodesic, 8 seeds scheduled, debris world, 240s, suppression_mode=hard);
B2 comes from logs/taskH_campaign.csv (same conditions, kernel_mode=
euclidean is irrelevant to B2 since c=0 zeroes the victim-prior term for
every non-M1 mode -- see coordinator_node.py's _c()).

M1_seed1 exhausted all 4 attempts in taskI (startup-gate failure every
time, sim never progressed past ~25-28s of the 180s startup window -- the
same intermittent startup race documented throughout run_pilot.py's
history, not a geodesic-kernel-specific failure). Treated as missing, not
as a real "0 victims" data point -- excluded from M1's stats and from the
pairing, same as table1.csv/table2.csv exclude undefined cells rather than
counting a harness failure as a result. n=7 for M1, paired n<=7.

Reassignment events counted the same way as taskH: 'reassignment accepted'
+ 'reassignment REJECTED' INFO lines in that run's own log, same
definition as Table I / table2.csv.
"""
import csv
import math
import os
import statistics as st
import subprocess
import sys

M1_CSV = 'logs/taskI_campaign.csv'
B2_CSV = 'logs/taskH_campaign.csv'
SEEDS = [1, 2, 3, 4, 5, 6, 7, 8]
METRICS = [
    ('coverage_pct_final', 'coverage (%)', 'higher'),
    ('victims_found', 'victims found (of 10)', 'higher'),
    ('time_to_first_victim', 't_first (s)', 'lower'),
    ('stagnation_warnings', 'stagnation events', 'lower'),
    ('reassignment_events', 'reassignment events', 'lower'),
]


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


def load(csv_path, mode):
    canon = canonical_rows(csv_path)
    out = {}
    for seed in SEEDS:
        row = canon.get(f'{mode}_seed{seed}')
        if row is None:
            continue
        if row.get('aborted', 'False') == 'True':
            continue  # harness failure, not a real outcome -- excluded
        rec = {k: fval(row, k) for k, _l, _d in METRICS if k != 'reassignment_events'}
        rec['reassignment_events'] = count_reassignments(csv_path, row['run_id'])
        out[seed] = rec
    return out


def main():
    m1 = load(M1_CSV, 'M1')
    b2 = load(B2_CSV, 'B2')
    excluded_m1 = sorted(set(SEEDS) - set(m1))
    print(f'M1 (taskI, geodesic): {len(m1)}/8 seeds valid, excluded: {excluded_m1}')
    print(f'B2 (taskH, existing): {len(b2)}/8 seeds valid\n')

    for key, label, direction in METRICS:
        print(f'=== {label}  (better = {direction}) ===')
        for name, data in (('M1(geodesic)', m1), ('B2', b2)):
            vals = [data[s][key] for s in SEEDS if s in data and data[s][key] is not None]
            if vals:
                sd = st.stdev(vals) if len(vals) > 1 else 0.0
                print(f'  {name}: {st.mean(vals):8.3f} +/- {sd:7.3f}  (n={len(vals)})')
            else:
                print(f'  {name}: no data')

        paired = [(s, m1[s][key], b2[s][key]) for s in SEEDS
                  if s in m1 and s in b2
                  and m1[s][key] is not None and b2[s][key] is not None]
        if not paired:
            print('  no complete pairs\n')
            continue
        diffs = [a - b for (_s, a, b) in paired]
        p, n_nonzero = wilcoxon(diffs)
        print(f'  paired on {len(paired)} seeds')
        print('  per-seed signed difference (M1 - B2):')
        for (s, a, b) in paired:
            d = a - b
            better = ('M1' if ((d > 0) == (direction == 'higher')) else 'B2') if d != 0 else 'tie'
            print(f'    seed {s}: M1={a:8.3f}  B2={b:8.3f}  diff={d:+8.3f}  -> {better}')
        favour_m1 = sum(1 for (_s, a, b) in paired
                        if ((a - b) > 0) == (direction == 'higher') and a != b)
        print(f'  M1 better in {favour_m1}/{len(paired)} paired seeds')
        if p is None:
            print('  Wilcoxon: all differences zero, undefined\n')
        else:
            floor = 2.0 / (1 << n_nonzero) if n_nonzero else 1.0
            print(f'  Wilcoxon two-sided p = {p:.4f} '
                  f'(n_nonzero={n_nonzero}, smallest attainable p = {min(1.0, floor):.4f})\n')


if __name__ == '__main__':
    sys.exit(main())
