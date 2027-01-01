#!/usr/bin/env python3
"""Rerun of the paper's M1 against B2 comparison on the repaired robot.

    run_m1_rerun.py run <out_csv>        resumable
    run_m1_rerun.py report <out_csv>

Plan, fixed before the first trial:
  seeds 1-10, 240 s, 10 victims at the same places in both arenas
  cluttered: B2, M1 (euclidean), M1 (geodesic)      open: B2, M1 (euclidean)
  Q1 coverage and victims, M1 - B2, in each arena
  Q2 the reversal: (M1 - B2 open) - (M1 - B2 cluttered), coverage
  Q3 geodesic - euclidean M1, cluttered
Paired by seed, 95% bootstrap interval. An interval containing 0 is not a result.
Runs are repeated only if the harness aborts. All seeds are run; no early stop.
"""
import csv
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COND = {'B2': ('B2', 'euclidean'), 'M1e': ('M1', 'euclidean'), 'M1g': ('M1', 'geodesic')}
PLAN = [('debris', 'usar_world.sdf', ['B2', 'M1e', 'M1g']),
        ('open', 'usar_world_open.sdf', ['B2', 'M1e'])]
SEEDS = range(1, 11)
METRICS = ['coverage_pct_final', 'victims_found', 'time_to_first_victim', 'stagnation_warnings']


def good_rows(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {r['run_id'].split('_retry')[0]: r for r in csv.DictReader(f)
                if r['aborted'] == 'False'}


def run(out):
    for arena, world, names in PLAN:
        for seed in SEEDS:
            k = seed % len(names)
            for name in names[k:] + names[:k]:      # rotate order across seeds
                mode, kernel = COND[name]
                run_id = f'{arena}_{name}_seed{seed}'
                for attempt in (1, 2, 3):
                    if run_id in good_rows(out):
                        break
                    subprocess.run([os.path.join(HERE, 'clean_env.sh')])
                    subprocess.run([
                        sys.executable, os.path.join(HERE, 'run_trial.py'), mode, '240', out,
                        run_id if attempt == 1 else f'{run_id}_retry{attempt}',
                        str(seed), arena, '', 'hard', kernel, f'world:={world}',
                        'latch_occupied:=false', 'clear_traversed:=true'])


def report(out):
    rows, rng = good_rows(out), np.random.default_rng(0)

    def get(arena, name, metric):
        v = [rows.get(f'{arena}_{name}_seed{s}', {}).get(metric) or 'nan' for s in SEEDS]
        return np.array(v, dtype=float)

    def line(label, d):
        d = d[np.isfinite(d)]
        if len(d):
            lo, hi = np.percentile(d[rng.integers(0, len(d), (20000, len(d)))].mean(1), [2.5, 97.5])
            print(f'  {label}: {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] n={len(d)} '
                  f'up in {(d > 0).sum()}, down in {(d < 0).sum()}')

    for metric in METRICS:
        print(metric)
        for arena, _, names in PLAN:
            for n in names:
                v = get(arena, n, metric)
                if np.isfinite(v).any():
                    print(f'  {arena} {n}: {np.nanmean(v):.2f} (sd {np.nanstd(v, ddof=1):.2f})')
        d = {(a, n): get(a, n, metric) for a, _, ns in PLAN for n in ns}
        line('cluttered M1e - B2', d['debris', 'M1e'] - d['debris', 'B2'])
        line('cluttered M1g - B2', d['debris', 'M1g'] - d['debris', 'B2'])
        line('cluttered M1g - M1e', d['debris', 'M1g'] - d['debris', 'M1e'])
        line('open M1e - B2', d['open', 'M1e'] - d['open', 'B2'])
        line('reversal', (d['open', 'M1e'] - d['open', 'B2'])
             - (d['debris', 'M1e'] - d['debris', 'B2']))


if __name__ == '__main__':
    {'run': run, 'report': report}[sys.argv[1]](sys.argv[2])
