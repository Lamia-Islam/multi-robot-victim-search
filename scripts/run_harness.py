#!/usr/bin/env python3
"""Run N trials, clean_env.sh before each, abort+flag any run whose mean RTF
falls more than 30% below the session's first run. A silently degraded run
is worse than a missing one.

Usage: run_harness.py <mode> <n_runs> <max_sim_sec> <out_csv>
"""
import csv
import subprocess
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEGRADATION_THRESHOLD = 0.30


def read_last_row(csv_path):
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else None


def main():
    mode = sys.argv[1]
    n_runs = int(sys.argv[2])
    max_sim_sec = sys.argv[3]
    out_csv = sys.argv[4]

    first_rtf = None
    for i in range(1, n_runs + 1):
        run_id = f'{mode}_run{i}'
        print(f'=== {run_id}: clean_env.sh ===', flush=True)
        subprocess.run([f'{SCRIPT_DIR}/clean_env.sh'], check=True)

        print(f'=== {run_id}: trial ===', flush=True)
        subprocess.run(
            ['python3', f'{SCRIPT_DIR}/run_trial.py', mode, max_sim_sec, out_csv, run_id],
            check=True,
        )

        row = read_last_row(out_csv)
        rtf = float(row['mean_rtf'])
        stagnation = int(row.get('stagnation_warnings', 0) or 0)
        if stagnation:
            sys.exit(f'ABORT: run {i} fired {stagnation} STAGNATION warning(s) -- '
                      f'a silently stalled run is worse than a missing one')

        if first_rtf is None:
            first_rtf = rtf
            print(f'{run_id}: mean_rtf={rtf:.3f} (baseline)')
            continue

        drop = (first_rtf - rtf) / first_rtf
        flag = drop > DEGRADATION_THRESHOLD
        print(f'{run_id}: mean_rtf={rtf:.3f} '
              f'(baseline={first_rtf:.3f}, drop={drop*100:.1f}%) '
              f'{"*** DEGRADED -- ABORTING ***" if flag else "OK"}')
        if flag:
            sys.exit(f'ABORT: run {i} mean_rtf {rtf:.3f} is {drop*100:.1f}% below '
                      f'baseline {first_rtf:.3f} (threshold 30%)')


if __name__ == '__main__':
    main()
