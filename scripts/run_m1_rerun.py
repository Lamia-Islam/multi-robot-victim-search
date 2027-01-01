#!/usr/bin/env python3
"""Rerun of the paper's M1 against B2 comparison on the repaired robot.

    run_m1_rerun.py run <out_csv>        resumable
    run_m1_rerun.py report <out_csv>

Plan, fixed before the first trial:
  seeds 1-10, 240 s, 10 victims at the same places in both arenas
  cluttered: B2, M1 (euclidean), M1 (geodesic)      open: B2, M1 (euclidean)
  Primary measure: coverage averaged over the first 120 s (speed of exploring).
  Final coverage is about 98% for any policy once the robots work, so it cannot
  separate them. Secondary: victims found by 120 s, final coverage and victims.
  Q1 M1 - B2 in each arena
  Q2 the reversal: (M1 - B2 open) - (M1 - B2 cluttered)
  Q3 geodesic - euclidean M1, cluttered
Paired by seed, 95% bootstrap interval. An interval containing 0 is not a result.
Runs are repeated only if the harness aborts. All seeds are run; no early stop.
A robot is lost if its estimated position is ever over 0.5 m from the true one.
Lost robots are counted per policy, and no trial is dropped for it.

This is the second version of the plan. The first campaign (30 cluttered trials)
was stopped because robots pushed into walls, lost their position and produced
false maps. All trials now use safe_drive:=true. When the measures were chosen,
only B2 had been run on the fixed robot (three trials), never M1.
It was restarted once more after 7 trials, before comparing policies: in one the
map never grew, because first goals were too close for SLAM to take a second
scan. Every robot now drives 0.7 m ahead first. Measures are unchanged.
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
METRICS = ['mean_coverage_120s', 'victims_by_120s', 'coverage_pct_final', 'victims_found', 'time_to_first_victim', 'stagnation_warnings']


def good_rows(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {r['run_id'].split('_retry')[0]: r for r in csv.DictReader(f)
                if r['aborted'] == 'False'}


def add_timeline(out, rows):
    for name, row in rows.items():
        z = np.load(f"{out}.{row['run_id']}.npz")
        t = np.arange(0, 121)
        # last known value carried forward; 0 before the first map
        idx = np.searchsorted(z['cov_t'], t, side='right') - 1
        row['mean_coverage_120s'] = np.where(idx >= 0, z['cov'][np.maximum(idx, 0)], 0).mean()
        row['victims_by_120s'] = z['vic'][z['vic_t'] == 120][0]
        row['lost_robots'] = sum(
            np.nanmax(np.hypot(*(z[r] - z[f'true_{r}']).T)) > 0.5 for r in ('r0', 'r1', 'r2'))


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
                        'latch_occupied:=false', 'clear_traversed:=true', 'safe_drive:=true'])


def report(out):
    rows, rng = good_rows(out), np.random.default_rng(0)

    def get(arena, name, metric):
        v = [rows.get(f'{arena}_{name}_seed{s}', {}).get(metric, '') for s in SEEDS]
        return np.array(['nan' if x == '' else x for x in v], dtype=float)   # 0 is a value

    def line(label, d):
        d = d[np.isfinite(d)]
        if len(d):
            lo, hi = np.percentile(d[rng.integers(0, len(d), (20000, len(d)))].mean(1), [2.5, 97.5])
            print(f'  {label}: {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] n={len(d)} '
                  f'up in {(d > 0).sum()}, down in {(d < 0).sum()}')

    add_timeline(out, rows)
    for arena, _, names in PLAN:
        for n in names:
            print(f"{arena} {n}: {np.nansum(get(arena, n, 'lost_robots')):.0f} lost robots "
                  f"in {np.isfinite(get(arena, n, 'lost_robots')).sum()} trials")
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
