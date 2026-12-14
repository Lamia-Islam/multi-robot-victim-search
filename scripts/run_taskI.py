#!/usr/bin/env python3
"""Task I (08-26): geodesic-kernel campaign. M1 only, kernel_mode=geodesic,
8 seeds, debris world, 240s cap, suppression_mode=hard -- identical to
taskH's M1 condition except for kernel_mode. B2 is NOT re-run (per user
direction); the comparison is against the existing logs/taskH_campaign.csv
B2 rows.

Same harness structure as run_pilot.py (cooldown, clean_env.sh, retry-on-
abort-or-low-coverage, resumable), not reused by import because
run_pilot.py's MODES/WORLD/etc are taskH-specific module constants, not
parameters -- duplicating this ~100-line supervisor loop for a single new
mode is simpler and safer than threading extra parameters through a script
that reproduces a specific already-published campaign.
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
SEEDS = [1, 2, 3, 4, 5, 6, 7, 8]
WORLD = 'debris'
MAX_SIM_SEC = 240
FP_RATE = '0.02'
SUPPRESSION_MODE = 'hard'
KERNEL_MODE = 'geodesic'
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


def write_fallback_row(out_csv, run_id, seed, reason):
    new_file = not os.path.exists(out_csv)
    row = {f: '' for f in FIELDNAMES}
    row.update(run_id=run_id, mode=MODE, world=WORLD, seed=seed,
               victims_found=0, false_confirmations=0,
               coverage_pct_at_300s=0.0, coverage_pct_final=0.0,
               path_overlap_ratio=0.0, exploration_complete=False,
               mean_rtf=0.0, stagnation_warnings=0,
               aborted=True, abort_reason=reason)
    with open(out_csv, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if new_file:
            w.writeheader()
        w.writerow(row)


def run_one(seed, out_csv, run_id):
    print(f'=== {run_id}: cooldown ===', flush=True)
    time.sleep(INTER_RUN_COOLDOWN_SEC)

    print(f'=== {run_id}: clean_env.sh ===', flush=True)
    try:
        subprocess.run([f'{SCRIPT_DIR}/clean_env.sh'], check=True, timeout=60)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        print(f'{run_id}: clean_env.sh itself failed ({e}) -- proceeding anyway',
              flush=True)

    print(f'=== {run_id}: trial (mode={MODE} seed={seed} kernel_mode={KERNEL_MODE}) ===',
          flush=True)
    try:
        subprocess.run(
            ['python3', f'{SCRIPT_DIR}/run_trial.py', MODE, str(MAX_SIM_SEC), out_csv,
             run_id, str(seed), WORLD, FP_RATE, SUPPRESSION_MODE, KERNEL_MODE],
            check=True, timeout=SUBPROCESS_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        reason = (f'pilot supervisor: run_trial.py itself unresponsive past the outer '
                   f'{SUBPROCESS_TIMEOUT_SEC:.0f}s backstop')
        print(f'{run_id}: {reason}', flush=True)
        write_fallback_row(out_csv, run_id, seed, reason)
    except subprocess.CalledProcessError as e:
        reason = f'pilot supervisor: run_trial.py exited with code {e.returncode}'
        print(f'{run_id}: {reason}', flush=True)
        row = read_last_row(out_csv)
        if row is None or row.get('run_id') != run_id:
            write_fallback_row(out_csv, run_id, seed, reason)
    except Exception as e:  # noqa: BLE001
        reason = f'pilot supervisor: unexpected error launching trial: {e}'
        print(f'{run_id}: {reason}', flush=True)
        write_fallback_row(out_csv, run_id, seed, reason)

    return read_last_row(out_csv)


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
    return (f'suspiciously low coverage ({row.get("coverage_pct_final")}% < '
            f'{MIN_PLAUSIBLE_COVERAGE_PCT}%)')


def _existing_rows_by_run_id(out_csv):
    if not os.path.exists(out_csv):
        return {}
    with open(out_csv) as f:
        return {row['run_id']: row for row in csv.DictReader(f)}


def _resume_state(seed, existing):
    base_run_id = f'{MODE}_seed{seed}'
    row = existing.get(base_run_id)
    if row is None:
        return 0, None
    last_attempt, last_row = 1, row
    while True:
        next_row = existing.get(f'{base_run_id}_retry{last_attempt + 1}')
        if next_row is None:
            break
        last_attempt += 1
        last_row = next_row
    return last_attempt, last_row


def main():
    out_csv = sys.argv[1]
    total = len(SEEDS)
    still_bad = []
    existing = _existing_rows_by_run_id(out_csv)

    for i, seed in enumerate(SEEDS, 1):
        run_id = f'{MODE}_seed{seed}'
        done_attempt, done_row = _resume_state(seed, existing)
        if done_attempt and not needs_retry(done_row):
            print(f'\n----- run {i}/{total}: {run_id} -- already succeeded '
                  f'(attempt {done_attempt}), skipping -----', flush=True)
            continue
        if done_attempt >= MAX_ATTEMPTS_PER_RUN:
            print(f'\n----- run {i}/{total}: {run_id} -- already exhausted '
                  f'{done_attempt} attempts, skipping -----', flush=True)
            still_bad.append(run_id)
            continue

        print(f'\n----- run {i}/{total}: {run_id} -----', flush=True)
        if done_attempt:
            print(f'{run_id}: resuming after {done_attempt} attempt(s) already on disk',
                  flush=True)
            attempt, row = done_attempt, done_row
        else:
            row = run_one(seed, out_csv, run_id)
            attempt = 1
        while needs_retry(row) and attempt < MAX_ATTEMPTS_PER_RUN:
            attempt += 1
            reason = describe_retry_reason(row)
            retry_id = f'{run_id}_retry{attempt}'
            print(f'{run_id}: {reason} -- retrying as {retry_id} '
                  f'(attempt {attempt}/{MAX_ATTEMPTS_PER_RUN})', flush=True)
            row = run_one(seed, out_csv, retry_id)
        if needs_retry(row):
            reason = describe_retry_reason(row)
            print(f'{run_id}: still bad after {attempt} attempts ({reason}) -- '
                  f'giving up, kept in the CSV as-is', flush=True)
            still_bad.append(run_id)
        elif attempt > 1:
            print(f'{run_id}: succeeded on attempt {attempt}/{MAX_ATTEMPTS_PER_RUN}',
                  flush=True)

    print(f'\ntaskI complete: {total}/{total} scheduled runs attempted '
          f'(each up to {MAX_ATTEMPTS_PER_RUN}x), {len(still_bad)} still bad: '
          f'{still_bad or "none"} -- written to {out_csv}')


if __name__ == '__main__':
    main()
