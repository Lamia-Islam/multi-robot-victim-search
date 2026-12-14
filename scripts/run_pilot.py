#!/usr/bin/env python3
"""Task G (08-22, FINAL campaign, user direction -- code freeze after this):
M1 (soft suppression) x 10 seeds, B2 x 10 seeds, 400s cap. Nothing else --
B1/B3 not included. 400s (not 240s): 3 of 5 victims were unreachable in
240s in taskE. 10 seeds (not 5): at n=5 the minimum two-sided Wilcoxon
signed-rank p is 0.0625, unreachable significance; at n=10 it's ~0.002.

Task E (08-21): M1/B2 re-run after FIX 1-4 (detection_range_m 5.0->2.0m,
victim re-placement, c=2.0->0.8, hard suppression -- since replaced by
soft, see victim_prior_node.py), 5 seeds, 240s cap, plus B1/B3 re-run under
the same fix for a valid 4-mode comparison. See taskE_campaign.csv
for that data; not reused here except as background.

Task D (08-19, superseded): 1 world (existing sparse, 12x12 m -- see
usar_world.sdf) x 4 modes x 5 seeds = 20 runs, 240s sim cap each. NOT the
full 120-run design (the harness spec) -- that's ~50 hours; this is
a pilot to sanity-check the pipeline and get a first read on effect
direction before committing to the full sweep.

clean_env.sh before every run.

FIX 4 (08-17): a trial that raised used to crash the whole supervisor --
`subprocess.run(..., check=True)` with no exception handling meant one bad
run (a launch-time crash, or the process becoming unresponsive) took down
all remaining scheduled runs with it. Every trial is now wrapped: a
failure writes an aborted=True row with a reason (run_trial.py's own
watchdog -- see run_trial.py -- should already have written one in the
normal case; the fallback here covers run_trial.py itself never getting
that far) and the sweep continues regardless.

Retries are now a separate pass after all 12 scheduled runs have been
attempted once, not inline -- a stagnating run 3/12 retried immediately
used to delay every later run by however long that retry itself took
(confirmed live: one retry ran over 4 hours before being killed by hand).
Now the full sweep gets one honest pass first; retries are batched at the
end, where a stuck retry can't cascade delay onto unrelated runs. Each
run gets at most one retry, kept regardless of the retry's own outcome.
"""
import csv
import os
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from run_trial import FIELDNAMES  # noqa: E402

MODES = ['M1', 'B2']  # 08-22 Task G (FINAL): nothing else, per user direction
# 08-25 taskH: 8 seeds per mode, 240 s cap, hard suppression. This is the
# first campaign run against the obstacle world (7 debris slabs, 23.8% floor
# occupancy) and the 10-victim placement -- see usar_world.sdf and
# victims.yaml, both frozen before this campaign started and not tuned
# against any result from it.
SEEDS = [1, 2, 3, 4, 5, 6, 7, 8]
WORLD = 'debris'
MAX_SIM_SEC = 240
FP_RATE = '0.02'          # unchanged from every prior campaign
SUPPRESSION_MODE = 'hard'  # the Table I rule, per user direction
# 08-19: settle time before every trial (including the first), not just
# clean_env.sh's DDS-shm clear -- see run_one(). Started at 20s; confirmed
# live that was nowhere near enough (10/10 first-pass runs failed with load
# average sitting at 18-25 on an 8-core box -- 2-3x oversubscribed -- while
# the campaign itself was the only thing running). 90s is still cheap next
# to a 240s trial and gives the 1-minute load average real room to decay
# between runs instead of compounding.
INTER_RUN_COOLDOWN_SEC = 90
# Outer backstop only -- run_trial.py's own internal watchdog (max_wall_sec
# = MAX_SIM_SEC*20+60 = 6060s, on top of its startup_gate_sec=180s) should
# always fire first and exit cleanly with its own aborted=True row. This
# exists for the case that run_trial.py's own process is unresponsive at
# the OS level (its watchdog thread itself wedged, the interpreter starved
# of any scheduling at all) -- generous margin over run_trial's own
# deadline, not a tight bound.
SUBPROCESS_TIMEOUT_SEC = MAX_SIM_SEC * 20 + 60 + 300


def read_last_row(csv_path):
    if not os.path.exists(csv_path):
        return None
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else None


def write_fallback_row(out_csv, run_id, mode, seed, reason):
    """run_trial.py never got to write its own row (crashed before reaching
    its own exception-guarded finish(), or was killed by the outer
    subprocess timeout above) -- write a minimal aborted row ourselves so
    this run isn't silently missing from the CSV."""
    new_file = not os.path.exists(out_csv)
    row = {f: '' for f in FIELDNAMES}
    row.update(run_id=run_id, mode=mode, world=WORLD, seed=seed,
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


def run_one(mode, seed, out_csv, run_id):
    # 08-19: clean_env.sh only clears FastRTPS shm + restarts the ros2
    # daemon -- confirmed live this session that launching trials back-to-
    # back with no gap beyond that is not enough to avoid an intermittent
    # startup race (map_merge_node/SLAM not caught up when the coordinator's
    # first replan cycle runs, or the FIX-2 startup gate timing out
    # outright), even though the identical config runs cleanly in isolation
    # after the system has had a moment to settle. A brief cooldown here is
    # the one lever that's actually helped when done manually; cheap insurance
    # against a failure mode this run's own retry-on-low-coverage check
    # below now also has to spend a whole extra trial recovering from.
    print(f'=== {run_id}: cooldown ===', flush=True)
    time.sleep(INTER_RUN_COOLDOWN_SEC)

    print(f'=== {run_id}: clean_env.sh ===', flush=True)
    try:
        subprocess.run([f'{SCRIPT_DIR}/clean_env.sh'], check=True, timeout=60)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        print(f'{run_id}: clean_env.sh itself failed ({e}) -- proceeding anyway',
              flush=True)

    print(f'=== {run_id}: trial (mode={mode} seed={seed}) ===', flush=True)
    try:
        subprocess.run(
            ['python3', f'{SCRIPT_DIR}/run_trial.py', mode, str(MAX_SIM_SEC), out_csv,
             run_id, str(seed), WORLD, FP_RATE, SUPPRESSION_MODE],
            check=True, timeout=SUBPROCESS_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        reason = (f'pilot supervisor: run_trial.py itself unresponsive past the outer '
                   f'{SUBPROCESS_TIMEOUT_SEC:.0f}s backstop (its own watchdog should '
                   f'have fired well before this and did not)')
        print(f'{run_id}: {reason}', flush=True)
        write_fallback_row(out_csv, run_id, mode, seed, reason)
    except subprocess.CalledProcessError as e:
        reason = f'pilot supervisor: run_trial.py exited with code {e.returncode}'
        print(f'{run_id}: {reason}', flush=True)
        # run_trial.py's own finish() writes a row even on its watchdog-
        # triggered aborts -- a non-zero exit is usually exactly that
        # (os._exit(1)), so check whether the row already landed before
        # assuming it's missing.
        row = read_last_row(out_csv)
        if row is None or row.get('run_id') != run_id:
            write_fallback_row(out_csv, run_id, mode, seed, reason)
    except Exception as e:  # noqa: BLE001 -- must never take the whole sweep down
        reason = f'pilot supervisor: unexpected error launching trial: {e}'
        print(f'{run_id}: {reason}', flush=True)
        write_fallback_row(out_csv, run_id, mode, seed, reason)

    return read_last_row(out_csv)


# 08-19: observed live -- an intermittent startup race (map_merge_node/SLAM
# not caught up yet when the coordinator's first replan cycle runs) can let
# detect_frontiers() read 0 frontiers off a still-nearly-empty map. The
# coordinator now requires that reading to persist across several
# consecutive replan cycles before latching exploration_complete (see
# coordinator_node.py's _zero_frontier_streak), but that raises the bar,
# it doesn't guarantee elimination -- confirmed the race can still persist
# long enough to trip it. The resulting row looks like a clean success to
# the OLD needs_retry() check (aborted=False, stagnation_warnings=0): it's
# exploration_complete=True with coverage frozen near its starting value.
# 08-21: dropped 15.0->5.0 (user direction) -- 15% was calibrated against a
# 20x20m/R_det=5.0m arena where any real run cleared it easily; it no longer
# has that meaning post-FIX-1/2. The startup-race artifact this exists to
# catch plateaus at ~1.4-1.6%, so 5% still catches it with margin.
MIN_PLAUSIBLE_COVERAGE_PCT = 5.0


def needs_retry(row):
    # 08-21: victims_found==0 REMOVED as a retry trigger (user direction) --
    # it was systematically biasing the comparison. Under R_det=2.0m (FIX 1)
    # with victims re-placed 4.3-9.5m from spawn (FIX 2), finding zero
    # victims in a 240s run is a real, legitimate outcome, not a broken run --
    # and retrying on it discards exactly the WORST runs, disproportionately
    # from whichever mode explores least effectively. Confirmed live:
    # B1_seed4 had two real completed attempts (27.73% and 45.15% coverage,
    # 0 victims each) thrown away and replaced with an all-zeros aborted row
    # after exhausting retries; B3_seed1 the same. That selectively removes
    # bad outcomes from the baselines while M1's victim-seeking bias makes
    # it less likely to ever hit 0 -- rigging the comparison in the
    # contribution's favor. stagnation_warnings was removed earlier for the
    # same class of reason (see git history) -- the only conditions that
    # actually mean "this row isn't usable data" are: the harness itself
    # gave up (aborted), or coverage is implausibly low (the startup-race
    # false-complete described above).
    if row is None:
        return True
    aborted = row.get('aborted', 'False') == 'True'
    coverage = float(row.get('coverage_pct_final', 0.0) or 0.0)
    return bool(aborted or coverage < MIN_PLAUSIBLE_COVERAGE_PCT)


# 08-19: was a single retry pass at the end. Confirmed live the intermittent
# startup race (see MIN_PLAUSIBLE_COVERAGE_PCT above) fails ~80-90% of
# individual attempts even with the coordinator-side mitigations in place
# (min_startup_free_cells gate, zero_frontier_streak) -- one retry only
# gets a cell to ~1-(0.85)^2 = 23% odds of landing valid data, nowhere near
# enough for a 20-cell campaign. Retrying inline up to MAX_ATTEMPTS per cell
# instead: each failed attempt is fast (~60-90s, confirmed via wall_elapsed
# in the failing rows) since the race is caught within the first few
# seconds of sim time, so the "stuck retry delays everything" risk the
# original single-retry-at-the-end design was built around doesn't apply
# here the way it did for FIX 4's multi-hour-hang failure mode (already
# fixed separately by run_trial.py's own watchdog, FIX 1/2) -- this fails
# fast, not slow.
MAX_ATTEMPTS_PER_RUN = 4


def describe_retry_reason(row):
    if row is None:
        return 'missing row'
    if row.get('aborted', 'False') == 'True':
        return 'aborted'
    return (f'suspiciously low coverage ({row.get("coverage_pct_final")}% < '
            f'{MIN_PLAUSIBLE_COVERAGE_PCT}% -- likely the startup-race '
            f'false-complete)')


def _existing_rows_by_run_id(out_csv):
    if not os.path.exists(out_csv):
        return {}
    with open(out_csv) as f:
        return {row['run_id']: row for row in csv.DictReader(f)}


# 08-20: resumability after the machine lost power mid-campaign (interrupted
# at run 8/20, B1_seed3's 3rd retry, no row ever written for that attempt
# since the process died before either run_trial.py's finish() or
# run_pilot.py's own fallback-row writer got to run). Re-running main() from
# scratch used to always start at M1_seed1 and re-append duplicate rows for
# every (mode,seed) that had already completed -- wasteful (each run costs
# 90s cooldown + up to ~15-50 min of sim/wall time) and would have corrupted
# the CSV with duplicate run_ids for analyze.py to sort out. Instead, for
# each scheduled (mode,seed), replay the same attempt-numbering scheme
# (base run_id = attempt 1, f'{base}_retry{n}' = attempt n) against rows
# already on disk to find where that cell's retry loop actually left off,
# and either skip it (already succeeded or already exhausted all retries)
# or resume the while-loop at the next attempt instead of attempt 1.
def _resume_state(mode, seed, existing):
    base_run_id = f'{mode}_seed{seed}'
    attempt = 1
    row = existing.get(base_run_id)
    if row is None:
        return 0, None  # nothing done yet -- attempt=0 signals "run attempt 1 fresh"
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

    scheduled = [(mode, seed) for mode in MODES for seed in SEEDS]
    total = len(scheduled)
    still_bad = []
    existing = _existing_rows_by_run_id(out_csv)

    for i, (mode, seed) in enumerate(scheduled, 1):
        run_id = f'{mode}_seed{seed}'
        done_attempt, done_row = _resume_state(mode, seed, existing)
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
            print(f'{run_id}: resuming after {done_attempt} attempt(s) already on disk '
                  f'from before the interruption', flush=True)
            attempt, row = done_attempt, done_row
        else:
            row = run_one(mode, seed, out_csv, run_id)
            attempt = 1
        while needs_retry(row) and attempt < MAX_ATTEMPTS_PER_RUN:
            attempt += 1
            reason = describe_retry_reason(row)
            retry_id = f'{run_id}_retry{attempt}'
            print(f'{run_id}: {reason} -- retrying as {retry_id} '
                  f'(attempt {attempt}/{MAX_ATTEMPTS_PER_RUN})', flush=True)
            row = run_one(mode, seed, out_csv, retry_id)
        if needs_retry(row):
            reason = describe_retry_reason(row)
            print(f'{run_id}: still bad after {attempt} attempts ({reason}) -- '
                  f'giving up, kept in the CSV as-is', flush=True)
            still_bad.append(run_id)
        elif attempt > 1:
            print(f'{run_id}: succeeded on attempt {attempt}/{MAX_ATTEMPTS_PER_RUN}',
                  flush=True)

    print(f'\npilot complete: {total}/{total} scheduled runs attempted '
          f'(each up to {MAX_ATTEMPTS_PER_RUN}x), {len(still_bad)} still bad '
          f'after exhausting retries: {still_bad or "none"} -- written to {out_csv}')


if __name__ == '__main__':
    main()
