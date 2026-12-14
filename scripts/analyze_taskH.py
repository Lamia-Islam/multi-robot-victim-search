"""taskH analysis: M1 vs B2, 8 paired seeds, 240 s, hard suppression,
obstacle world, 10 victims.

Reports mean +/- std, paired Wilcoxon signed-rank, and the per-seed signed
differences so directional consistency is visible rather than hidden behind
a p-value that cannot reach significance at this n.

Canonical row per (mode, seed) = the last attempt on disk for that cell,
matching the convention used for taskE/taskG in paper/results_table.csv.
Reassignment events are not a CSV column; they are counted from that run's
own log, as 'reassignment accepted' + 'reassignment REJECTED' (every cycle
in which a reassignment was evaluated), the same definition as Table I.
"""
import csv
import math
import os
import statistics as st
import subprocess
import sys

CSV = sys.argv[1] if len(sys.argv) > 1 else 'logs/taskH_campaign.csv'
MODES = ['M1', 'B2']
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
        out[base] = r          # later attempts overwrite earlier ones
    return out, rows


def count_reassignments(csv_path, run_id):
    log = f'{csv_path}.{run_id}.log'
    if not os.path.exists(log):
        return None
    n = 0
    for pat in ('reassignment accepted', 'reassignment REJECTED'):
        try:
            r = subprocess.run(['grep', '-c', pat, log],
                               capture_output=True, text=True)
            n += int(r.stdout.strip() or 0)
        except (ValueError, OSError):
            return None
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
    """Two-sided exact Wilcoxon signed-rank over non-zero differences."""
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
    # exact null: enumerate all 2^n sign assignments of ranks 1..n
    count = 0
    total = 1 << n
    base = list(range(1, n + 1))
    for mask in range(total):
        s = sum(base[b] for b in range(n) if mask >> b & 1)
        if s <= w:
            count += 1
    p = min(1.0, 2.0 * count / total)
    return p, n


def main():
    canon, all_rows = canonical_rows(CSV)
    print(f'rows on disk: {len(all_rows)}, canonical cells: {len(canon)}\n')

    data = {m: {} for m in MODES}
    for mode in MODES:
        for seed in SEEDS:
            rid = f'{mode}_seed{seed}'
            row = canon.get(rid)
            if row is None:
                print(f'  MISSING: {rid}')
                continue
            rec = {k: fval(row, k) for k, _l, _d in METRICS
                   if k != 'reassignment_events'}
            rec['reassignment_events'] = count_reassignments(
                CSV, row['run_id'])
            rec['aborted'] = row.get('aborted')
            rec['attempt_id'] = row['run_id']
            data[mode][seed] = rec

    ab = [(m, s) for m in MODES for s in SEEDS
          if data[m].get(s, {}).get('aborted') == 'True']
    if ab:
        print(f'ABORTED cells still present after retries: {ab}\n')

    for key, label, direction in METRICS:
        print(f'=== {label}  (better = {direction}) ===')
        summ = {}
        for mode in MODES:
            vals = [data[mode][s][key] for s in SEEDS
                    if s in data[mode] and data[mode][s][key] is not None]
            summ[mode] = vals
            if vals:
                sd = st.stdev(vals) if len(vals) > 1 else 0.0
                print(f'  {mode}: {st.mean(vals):8.3f} +/- {sd:7.3f}  (n={len(vals)})')
            else:
                print(f'  {mode}: no data')

        paired = [(s, data['M1'][s][key], data['B2'][s][key]) for s in SEEDS
                  if s in data['M1'] and s in data['B2']
                  and data['M1'][s][key] is not None
                  and data['B2'][s][key] is not None]
        dropped = len(SEEDS) - len(paired)
        if not paired:
            print('  no complete pairs\n')
            continue
        diffs = [a - b for (_s, a, b) in paired]
        p, n_nonzero = wilcoxon(diffs)
        print(f'  paired on {len(paired)}/{len(SEEDS)} seeds'
              + (f' ({dropped} dropped: metric undefined for one side)' if dropped else ''))
        print(f'  per-seed signed difference (M1 - B2):')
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

    print('NOTE: with 8 paired seeds the smallest attainable two-sided p is '
          '0.0078; significance is reachable here, unlike at n=5.')


if __name__ == '__main__':
    sys.exit(main())
