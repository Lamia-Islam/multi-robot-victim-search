#!/usr/bin/env python3
"""Task F (08-21, user direction, FINAL campaign for this pilot): does the
victim prior help when the detector is clean, and at what false-positive
rate does it start to hurt?

M1 only, 5 seeds each, at false_positive_rate_hz in {0.000, 0.005}. Combined
with the existing M1 (fp_rate=0.02, taskE_campaign.csv) and B2 (c=0,
taskE_campaign.csv) data this gives a four-point comparison, not a fifth
mode -- everything else (R_det=2.0m, victim placement, c=0.8,
confirm_cluster_radius/window, 240s cap) is identical to taskE.

Reuses taskE's proven mechanics (90s inter-run cooldown, per-run
clean_env.sh, up to 4 retries on aborted/coverage<5%, run_trial.py's own
startup-gate + wall-clock watchdog) verbatim -- see run_pilot.py for the
history behind each of those. This script only adds fp_rate as a swept
axis alongside seed, writing to its own CSV so it never touches
taskE_campaign.csv.

Per explicit instruction: this is the LAST campaign. No further sweeps
regardless of outcome.
"""
import csv
import os
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from run_trial import FIELDNAMES  # noqa: E402

MODE = 'M1'
FP_RATES = [0.000, 0.005]
SEEDS = [1, 2, 3, 4, 5]
WORLD = 'sparse'
MAX_SIM_SEC = 240
INTER_RUN_COOLDOWN_SEC = 90
SUBPROCESS_TIMEOUT_SEC = MAX_SIM_SEC * 20 + 60 + 300
MIN_PLAUSIBLE_COVERAGE_PCT = 5.0
MAX_ATTEMPTS_PER_RUN = 4


def read_last_row(csv_path):
    if not os.path.exists(csv_path):
        return None
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else None


def write_fallback_row(out_csv, run_id, fp_rate, seed, reason):
    new_file = not os.path.exists(out_csv)
    row = {f: '' for f in FIELDNAMES}
    row.update(run_id=run_id, mode=MODE, world=WORLD, seed=seed,
               victims_found=0, false_confirmations=0,
               coverage_pct_at_300s=0.0, coverage_pct_final=0.0,
               path_overlap_ratio=0.0, exploration_complete=False,
               mean_rtf=0.0, stagnation_warnings=0,
               aborted=True, abort_reason=reason)
    row['fp_rate'] = fp_rate
    with open(out_csv, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES + ['fp_rate'])
        if new_file:
            w.writeheader()
        w.writerow(row)


def run_one(fp_rate, seed, out_csv, run_id):
    print(f'=== {run_id}: cooldown ===', flush=True)
    time.sleep(INTER_RUN_COOLDOWN_SEC)

    print(f'=== {run_id}: clean_env.sh ===', flush=True)
    try:
        subprocess.run([f'{SCRIPT_DIR}/clean_env.sh'], check=True, timeout=60)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        print(f'{run_id}: clean_env.sh itself failed ({e}) -- proceeding anyway', flush=True)

    print(f'=== {run_id}: trial (mode={MODE} seed={seed} fp_rate={fp_rate}) ===', flush=True)
    try:
        subprocess.run(
            ['python3', f'{SCRIPT_DIR}/run_trial.py', MODE, str(MAX_SIM_SEC), out_csv,
             run_id, str(seed), WORLD, str(fp_rate)],
            check=True, timeout=SUBPROCESS_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        reason = (f'pilot supervisor: run_trial.py itself unresponsive past the outer '
                   f'{SUBPROCESS_TIMEOUT_SEC:.0f}s backstop')
        print(f'{run_id}: {reason}', flush=True)
        write_fallback_row(out_csv, run_id, fp_rate, seed, reason)
    except subprocess.CalledProcessError as e:
        reason = f'pilot supervisor: run_trial.py exited with code {e.returncode}'
        print(f'{run_id}: {reason}', flush=True)
        row = read_last_row(out_csv)
        if row is None or row.get('run_id') != run_id:
            write_fallback_row(out_csv, run_id, fp_rate, seed, reason)
    except Exception as e:  # noqa: BLE001
        reason = f'pilot supervisor: unexpected error launching trial: {e}'
        print(f'{run_id}: {reason}', flush=True)
        write_fallback_row(out_csv, run_id, fp_rate, seed, reason)

    row = read_last_row(out_csv)
    # run_trial.py doesn't know about fp_rate -- stamp it onto the row here
    # so downstream analysis can group by it directly from the CSV.
    # Unconditional, not just "if missing": run_trial.py's own _write_csv_row
    # writes a header only on file creation, so once _stamp_fp_rate has
    # widened the header for an earlier run_id, a LATER run_id's row (written
    # directly by run_trial.py, one field shorter than the widened header)
    # gets padded to fp_rate=None by DictReader, not a missing key -- an
    # "if 'fp_rate' not in row" check would wrongly treat that as already-set.
    if row is not None and row.get('run_id') == run_id and row.get('fp_rate') != str(fp_rate):
        _stamp_fp_rate(out_csv, run_id, fp_rate)
        row = read_last_row(out_csv)
    return row


def _stamp_fp_rate(out_csv, run_id, fp_rate):
    with open(out_csv) as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)
    if 'fp_rate' not in fieldnames:
        fieldnames = fieldnames + ['fp_rate']
    for r in rows:
        if r['run_id'] == run_id:
            r['fp_rate'] = fp_rate
        else:
            r.setdefault('fp_rate', '')
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def needs_retry(row):
    if row is None:
        return True
    aborted = row.get('aborted', 'False') == 'True'
    coverage = float(row.get('coverage_pct_final', 0.0) or 0.0)
    return bool(aborted or coverage < MIN_PLAUSIBLE_COVERAGE_PCT)


def describe_retry_reason(row):
    if row is None:
        return 'missing row'
    if row.get('aborted', 'False') == 'True':
        return 'aborted'
    return f'low coverage ({row.get("coverage_pct_final")}% < {MIN_PLAUSIBLE_COVERAGE_PCT}%)'


def main():
    out_csv = sys.argv[1]
    scheduled = [(fp, s) for fp in FP_RATES for s in SEEDS]
    total = len(scheduled)
    still_bad = []

    for i, (fp_rate, seed) in enumerate(scheduled, 1):
        run_id = f'M1_fp{fp_rate}_seed{seed}'
        print(f'\n----- run {i}/{total}: {run_id} -----', flush=True)
        row = run_one(fp_rate, seed, out_csv, run_id)
        attempt = 1
        while needs_retry(row) and attempt < MAX_ATTEMPTS_PER_RUN:
            attempt += 1
            reason = describe_retry_reason(row)
            retry_id = f'{run_id}_retry{attempt}'
            print(f'{run_id}: {reason} -- retrying as {retry_id} '
                  f'(attempt {attempt}/{MAX_ATTEMPTS_PER_RUN})', flush=True)
            row = run_one(fp_rate, seed, out_csv, retry_id)
        if needs_retry(row):
            reason = describe_retry_reason(row)
            print(f'{run_id}: still bad after {attempt} attempts ({reason}) -- '
                  f'giving up, kept in the CSV as-is', flush=True)
            still_bad.append(run_id)
        elif attempt > 1:
            print(f'{run_id}: succeeded on attempt {attempt}/{MAX_ATTEMPTS_PER_RUN}', flush=True)

    print(f'\nfp sweep complete: {total}/{total} scheduled runs attempted, '
          f'{len(still_bad)} still bad: {still_bad or "none"} -- written to {out_csv}')


if __name__ == '__main__':
    main()
