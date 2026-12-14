#!/usr/bin/env python3
"""Task 5: summarize a run CSV (run_trial.py's schema) -- mean +/- std per
mode per metric, Wilcoxon signed-rank M1 vs each baseline (paired by
seed), Holm-corrected across the metric family.

This is written for the PILOT (n=3 seeds): with that few pairs the
Wilcoxon test has essentially no statistical power (a paired test needs
roughly n>=6-8 just to ever reach p<0.05 in the best case, and 3! = 6
possible sign patterns caps the smallest achievable p-value well above
that). It still runs and reports real numbers, but effect DIRECTION and
MAGNITUDE are the honest read at this sample size, not significance --
that's stated explicitly in the output, not left for a reader to
discover by noticing all the p-values are large.

Usage: analyze.py <csv_path>
"""
import csv
import math
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

MODES = ['M1', 'B1', 'B2', 'B3']
BASELINES = ['B1', 'B2', 'B3']

# (column, label, lower_is_better, inf_sentinel_for_ranking)
METRICS = [
    ('time_to_first_victim', 'time_to_first_victim_s', True, 600.0),
    ('time_to_all_victims', 'time_to_all_victims_s', True, 600.0),
    ('coverage_pct_final', 'coverage_pct_final', False, None),
    ('victim_localisation_error_m', 'victim_localisation_error_m', True, 5.0),
    ('path_overlap_ratio', 'path_overlap_ratio', True, None),
]
FAMILY_SIZE = len(METRICS) * len(BASELINES)


def load_rows(csv_path):
    with open(csv_path) as f:
        return list(csv.DictReader(f))


def parse_metric(row, col, inf_sentinel):
    v = row.get(col, '')
    if v is None or v == '':
        return inf_sentinel if inf_sentinel is not None else math.nan
    try:
        return float(v)
    except ValueError:
        return inf_sentinel if inf_sentinel is not None else math.nan


def mean_std(values):
    vals = [v for v in values if not math.isnan(v)]
    if not vals:
        return math.nan, math.nan, 0
    arr = np.array(vals)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(vals) > 1 else 0.0, len(vals)


def holm_correct(pvals):
    """Standard Holm step-down. Returns adjusted p-values in the ORIGINAL
    order of `pvals` (a list of (key, p) pairs)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i][1])
    adjusted = [None] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        p = pvals[idx][1]
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[idx] = running_max
    return adjusted


def main():
    csv_path = sys.argv[1]
    rows = load_rows(csv_path)
    if not rows:
        print(f'no rows in {csv_path}')
        return

    by_mode = defaultdict(list)
    for r in rows:
        by_mode[r['mode']].append(r)

    print('=' * 70)
    print('TASK 5 PILOT ANALYSIS -- n per mode is small (pilot only, see')
    print('note at bottom). Every p-value here is PILOT-ONLY, not evidence')
    print('of significance -- see the power note before citing any of them.')
    print('=' * 70)

    # ---- top-line question ------------------------------------------------
    print('\n--- Does M1 reach victims sooner than B2? ---')
    for col, label in [('time_to_first_victim', 'time_to_first_victim'),
                        ('time_to_all_victims', 'time_to_all_victims')]:
        m1_vals = [parse_metric(r, col, 600.0) for r in by_mode.get('M1', [])]
        b2_vals = [parse_metric(r, col, 600.0) for r in by_mode.get('B2', [])]
        m1_mean, m1_std, m1_n = mean_std(m1_vals)
        b2_mean, b2_std, b2_n = mean_std(b2_vals)
        if math.isnan(m1_mean) or math.isnan(b2_mean):
            print(f'  {label}: insufficient data (M1 n={m1_n}, B2 n={b2_n})')
            continue
        direction = 'SOONER' if m1_mean < b2_mean else ('LATER' if m1_mean > b2_mean else 'TIED')
        print(f'  {label}: M1={m1_mean:.1f}+/-{m1_std:.1f}s (n={m1_n}) vs '
              f'B2={b2_mean:.1f}+/-{b2_std:.1f}s (n={b2_n}) -> M1 is {direction} '
              f'by {abs(m1_mean - b2_mean):.1f}s '
              f'(values at the 600s sentinel mean "not found within the run")')

    # ---- summary table ------------------------------------------------
    print('\n--- Summary: mean +/- std per mode per metric ---')
    header = f'{"metric":32s}' + ''.join(f'{m:>18s}' for m in MODES)
    print(header)
    for col, label, _lib, sentinel in METRICS:
        line = f'{label:32s}'
        for mode in MODES:
            vals = [parse_metric(r, col, sentinel) for r in by_mode.get(mode, [])]
            mean, std, n = mean_std(vals)
            cell = 'n/a' if math.isnan(mean) else f'{mean:.2f}+/-{std:.2f}(n={n})'
            line += f'{cell:>18s}'
        print(line)

    # also report victims_found, false_confirmations, mean_rtf, stagnation as
    # plain means -- not part of the Wilcoxon family, just descriptive.
    print('\n--- Descriptive only (not in the Wilcoxon family) ---')
    for col, label in [('victims_found', 'victims_found (/5)'),
                        ('false_confirmations', 'false_confirmations'),
                        ('mean_rtf', 'mean_rtf'),
                        ('stagnation_warnings', 'stagnation_warnings')]:
        line = f'{label:32s}'
        for mode in MODES:
            vals = [parse_metric(r, col, None) for r in by_mode.get(mode, [])]
            mean, std, n = mean_std(vals)
            cell = 'n/a' if math.isnan(mean) else f'{mean:.2f}+/-{std:.2f}(n={n})'
            line += f'{cell:>18s}'
        print(line)

    # ---- Wilcoxon signed-rank, M1 vs each baseline, paired by seed --------
    print(f'\n--- Wilcoxon signed-rank, M1 vs each baseline, paired by seed ---')
    print(f'Family size = {len(METRICS)} metrics x {len(BASELINES)} baselines '
          f'= {FAMILY_SIZE}. Holm correction applied across all {FAMILY_SIZE} '
          f'tests together (most conservative pooling, not per-baseline).')

    m1_by_seed = {r['seed']: r for r in by_mode.get('M1', [])}
    raw_results = []  # (baseline, metric_label, n_pairs, stat, p, direction)
    for baseline in BASELINES:
        base_by_seed = {r['seed']: r for r in by_mode.get(baseline, [])}
        common_seeds = sorted(set(m1_by_seed) & set(base_by_seed))
        for col, label, lower_is_better, sentinel in METRICS:
            m1_vals = [parse_metric(m1_by_seed[s], col, sentinel) for s in common_seeds]
            base_vals = [parse_metric(base_by_seed[s], col, sentinel) for s in common_seeds]
            n_pairs = len(common_seeds)
            if n_pairs < 2 or all(a == b for a, b in zip(m1_vals, base_vals)):
                raw_results.append((baseline, label, n_pairs, None, 1.0, 'n/a (identical or n<2)'))
                continue
            try:
                stat, p = wilcoxon(m1_vals, base_vals)
            except ValueError as e:
                raw_results.append((baseline, label, n_pairs, None, 1.0, f'n/a ({e})'))
                continue
            m1_mean = np.mean(m1_vals)
            base_mean = np.mean(base_vals)
            if lower_is_better:
                direction = 'M1 better' if m1_mean < base_mean else 'M1 worse'
            else:
                direction = 'M1 better' if m1_mean > base_mean else 'M1 worse'
            raw_results.append((baseline, label, n_pairs, stat, p, direction))

    pvals_for_holm = [((b, lbl), p) for (b, lbl, _n, _s, p, _d) in raw_results]
    adjusted = holm_correct(pvals_for_holm)

    print(f'\n{"baseline":8s}{"metric":32s}{"n":>4s}{"stat":>8s}{"p_raw":>10s}'
          f'{"p_holm":>10s}  direction')
    for (baseline, label, n_pairs, stat, p, direction), p_adj in zip(raw_results, adjusted):
        stat_s = f'{stat:.2f}' if stat is not None else 'n/a'
        print(f'{baseline:8s}{label:32s}{n_pairs:>4d}{stat_s:>8s}{p:>10.4f}'
              f'{p_adj:>10.4f}  {direction}')

    print('\n--- Power note (READ BEFORE CITING ANY p-VALUE ABOVE) ---')
    print('n=3 seeds per mode gives a paired Wilcoxon test only 2^3=8 possible')
    print('sign patterns (6 non-trivial), so the smallest achievable p-value')
    print('is ~0.25 even for a perfectly consistent effect across all 3 seeds --')
    print('these tests CANNOT reach conventional significance at this n by')
    print('construction, regardless of the true effect size. Read the summary')
    print('table\'s mean/std and the raw per-seed direction, not the p-values,')
    print('as the pilot\'s actual result. This is a pilot for pipeline')
    print('correctness and effect-direction sanity-checking, not a powered')
    print('experiment -- the full design is 10 seeds x 3 worlds x 4')
    print('methods = 120 runs for that.')


if __name__ == '__main__':
    main()
