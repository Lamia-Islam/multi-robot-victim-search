"""Policy comparison in the fast simulator, paired by seed.

    python -m fastsim.campaign run     [--seeds 20] [--out logs/fastsim_campaign.csv]
    python -m fastsim.campaign report  [--out logs/fastsim_campaign.csv]

Decided before the first campaign was run:
  PRIMARY    victims_pct at 240 s, random arenas, S1+prior vs B2
  PRIOR      victims_pct, random arenas, S1+prior vs S1 (is the prior itself useful?)
  Everything else is exploratory. Differences are paired by seed with a 95%
  bootstrap interval; an interval that includes 0 is not a result.
"""
import argparse
import csv
import os
from multiprocessing import Pool

import numpy as np

FIXED = dict(latch_occupied=False)
CONDITIONS = {
    'B2': dict(mode='B2'),
    'M1 euclidean': dict(mode='M1', kernel_mode='euclidean'),
    'M1 geodesic': dict(mode='M1', kernel_mode='geodesic'),
    'M1 geodesic_los': dict(mode='M1', kernel_mode='geodesic_los'),
    'S1': dict(mode='S1', c=0.0),
    'S1+prior': dict(mode='S1', kernel_mode='geodesic_los'),
    'B2 nolatch': dict(mode='B2', merger=FIXED),
    'S1+prior nolatch': dict(mode='S1', kernel_mode='geodesic_los', merger=FIXED),
}
METRICS = ['victims_pct', 'searched', 'coverage_60s', 't_cover90', 't_first',
           'false_confirmations', 'flip_pct', 'phantom_cells', 'distance']
PAIRS = [('S1+prior', 'B2'), ('S1+prior', 'S1'), ('S1', 'B2'), ('M1 euclidean', 'B2'),
         ('M1 geodesic', 'B2'), ('M1 geodesic_los', 'B2'), ('B2 nolatch', 'B2'),
         ('S1+prior nolatch', 'S1+prior')]


def _one(job):
    name, arena, n_victims, seed = job
    from fastsim.sim import run_trial
    row = run_trial(arena=arena, n_victims=n_victims, seed=seed, **CONDITIONS[name])
    return dict(condition=name, **row)


def run(seeds, out):
    jobs = [(c, a, 10, s) for s in range(1, seeds + 1)
            for a in ('random', 'debris', 'open') for c in CONDITIONS]
    # Completes the paper's missing 2x2: obstacles x victim count.
    jobs += [(c, a, 5, s) for s in range(1, seeds + 1)
             for a in ('debris', 'open') for c in ('B2', 'M1 euclidean')]
    with Pool(os.cpu_count()) as pool, open(out, 'w', newline='') as f:
        writer = None
        for i, row in enumerate(pool.imap_unordered(_one, jobs), 1):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if i % 40 == 0:
                print(f'{i}/{len(jobs)}', flush=True)


def paired(rows, metric, a, b, arena, n_victims, rng):
    def by_seed(cond):
        return {r['seed']: float(r[metric]) for r in rows if r['condition'] == cond
                and r['arena'] == arena and int(r['n_victims']) == n_victims}
    x, y = by_seed(a), by_seed(b)
    d = np.array([x[s] - y[s] for s in x if s in y])
    d = d[np.isfinite(d)]
    if not len(d):
        return None
    boot = d[rng.integers(0, len(d), (10000, len(d)))].mean(axis=1)
    return d.mean(), *np.percentile(boot, [2.5, 97.5]), len(d)


def report(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    rng = np.random.default_rng(0)
    for arena, nv in sorted({(r['arena'], int(r['n_victims'])) for r in rows}, reverse=True):
        print(f'\n### {arena} arena, {nv} victims (mean)\n')
        print('| condition | n | ' + ' | '.join(METRICS) + ' |')
        print('|---' * (len(METRICS) + 2) + '|')
        for c in CONDITIONS:
            sel = [r for r in rows if (r['condition'], r['arena'], int(r['n_victims'])) == (c, arena, nv)]
            if sel:
                vals = [np.nanmean([float(r[m]) for r in sel]) for m in METRICS]
                print(f'| {c} | {len(sel)} | ' + ' | '.join(f'{v:.1f}' for v in vals) + ' |')
        print('\npaired difference [95% bootstrap CI]; * = excludes 0')
        for a, b in PAIRS:
            cells = []
            for m in ('victims_pct', 'searched', 'coverage_60s', 't_cover90'):
                p = paired(rows, m, a, b, arena, nv, rng)
                if p:
                    star = '*' if p[1] > 0 or p[2] < 0 else ''
                    cells.append(f'{m} {p[0]:+.1f} [{p[1]:+.1f}, {p[2]:+.1f}]{star}')
            if cells:
                print(f'- {a} - {b}: ' + '; '.join(cells))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['run', 'report'])
    ap.add_argument('--seeds', type=int, default=20)
    ap.add_argument('--out', default='logs/fastsim_campaign.csv')
    args = ap.parse_args()
    if args.action == 'run':
        run(args.seeds, args.out)
    report(args.out)
