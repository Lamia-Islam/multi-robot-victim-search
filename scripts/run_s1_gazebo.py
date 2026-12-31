#!/usr/bin/env python3
"""S1 against B2 in Gazebo, debris arena, paired by seed. Resumable.

Usage: run_s1_gazebo.py <out_csv> <seed> [<seed> ...] [-- launch_arg:=value ...]
"""
import csv
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CONDITIONS = [('B2', 'euclidean'), ('S1', 'geodesic_los')]
ATTEMPTS = 3


def done(path, run_id):
    """A run is repeated only if the harness aborted, never for its outcome."""
    if not os.path.exists(path):
        return False
    with open(path) as f:
        return any(r['run_id'].split('_retry')[0] == run_id and r['aborted'] == 'False'
                   for r in csv.DictReader(f))


def main():
    args = sys.argv[1:]
    extra = args[args.index('--') + 1:] if '--' in args else []
    if extra:
        args = args[:args.index('--')]
    out = args[0]
    for i, seed in enumerate(args[1:]):
        # Alternate the order so drift in machine load cannot favour one policy.
        for mode, kernel in CONDITIONS if i % 2 == 0 else CONDITIONS[::-1]:
            run_id = f'{mode}_seed{seed}'
            for attempt in range(1, ATTEMPTS + 1):
                if done(out, run_id):
                    break
                subprocess.run([os.path.join(HERE, 'clean_env.sh')])
                name = run_id if attempt == 1 else f'{run_id}_retry{attempt}'
                subprocess.run([sys.executable, os.path.join(HERE, 'run_trial.py'), mode, '240',
                                out, name, seed, 'debris', '', 'hard', kernel, *extra])


if __name__ == '__main__':
    main()
