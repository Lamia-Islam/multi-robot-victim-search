#!/usr/bin/env python3
"""Run one exploration trial: launch the full stack, monitor sim time, RTF,
coverage, victim confirmations, and robot paths, tear down, append a CSV row.

Usage: run_trial.py <mode: M1|B1|B2|B3|S1> <max_sim_sec> <out_csv> [run_id] [seed] [world]
                    [fp_rate] [suppression_mode] [kernel_mode] [launch_arg:=value ...]

Also saves the final merged map and robot paths to <out_csv>.<run_id>.npz.
"""
import csv
import math
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque

import numpy as np
import rclpy
import tf2_ros
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseArray
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'usar_nodes'))
from usar_nodes import ground_truth_map as gtm  # noqa: E402

MAP_QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)

ROBOT_NAMES = ['r0', 'r1', 'r2']
TRUE_MAP_RES = 0.05
WORLD_SIZE_M = 12.0  # 08-19: 12x12 m arena (was 20x20)
ROBOT_RADIUS_M = 0.15
VISIT_RADIUS_M = 0.5     # path_overlap_ratio: visitation footprint per trace point
VISIT_GRID_RES_M = 0.5   # coarse grid for path_overlap_ratio -- doesn't need map resolution
CONFIRM_MATCH_RADIUS_M = 2.0  # confirmed-centroid -> true-victim matching tolerance
POSE_SAMPLE_PERIOD_SEC = 1.0  # sim-time spacing between path-trace samples


def coverage_pct_old(grid):
    """Pre-Task-4 definition: known cells / fixed 400 m^2, kept only for the
    one-run old-vs-new comparison Task 4a asked for."""
    if grid is None:
        return 0.0
    a = np.array(grid.data, dtype=np.int8)
    known = np.count_nonzero(a != -1)
    known_m2 = known * grid.info.resolution * grid.info.resolution
    return 100.0 * known_m2 / (WORLD_SIZE_M * WORLD_SIZE_M)


def coverage_pct_new(reachable_cells, true_ox, true_oy, true_res, grid):
    """Task 4a: denominator is ground-truth REACHABLE free cells (flood
    fill from the staging pose on the TRUE grid, robot-radius inflated),
    not the fixed world area -- a run that finds every reachable cell is
    100%, not capped below it by unreachable pockets, and not inflated by
    an oversized denominator either. Numerator: how many of those cells
    the merged map has actually marked FREE. Looked up by world
    coordinates, not shared indexing, since the merged grid's origin can
    drift from the nominal one (Task 1's known incomplete pre-allocation
    fix)."""
    if not reachable_cells or grid is None:
        return 0.0
    a = np.array(grid.data, dtype=np.int8).reshape(grid.info.height, grid.info.width)
    mres = grid.info.resolution
    mox = grid.info.origin.position.x
    moy = grid.info.origin.position.y
    mh, mw = a.shape

    n = len(reachable_cells)
    rows = np.fromiter((rc[0] for rc in reachable_cells), dtype=np.int64, count=n)
    cols = np.fromiter((rc[1] for rc in reachable_cells), dtype=np.int64, count=n)
    wx = true_ox + (cols + 0.5) * true_res
    wy = true_oy + (rows + 0.5) * true_res
    mcol = np.floor((wx - mox) / mres).astype(np.int64)
    mrow = np.floor((wy - moy) / mres).astype(np.int64)
    valid = (mrow >= 0) & (mrow < mh) & (mcol >= 0) & (mcol < mw)

    known_free = np.zeros(n, dtype=bool)
    known_free[valid] = a[mrow[valid], mcol[valid]] == 0  # FREE
    return 100.0 * known_free.sum() / n


class TrialMonitor(Node):
    def __init__(self, true_victims):
        super().__init__('run_trial_monitor')
        self.sim_time = None
        self.complete_sim_time = None
        self.latest_map = None
        self.map_history = []  # [(sim_time, map)], scored after the trial

        self.true_victims = true_victims  # [(x, y), ...]
        self.confirmed_seen = []  # [(x, y, sim_time_seen)], de-duped by proximity

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.traces = {n: [] for n in ROBOT_NAMES}  # name -> [(x, y), ...]
        self._last_pose_sample_sim_t = None
        self.truth = {}                                  # name -> (x, y) from Gazebo
        self.true_traces = {n: [] for n in ROBOT_NAMES}  # sampled with traces
        threading.Thread(target=self._read_truth, daemon=True).start()

        self.create_subscription(Clock, '/clock', self._clock_cb, 10)
        self.create_subscription(String, '/exploration_complete', self._complete_cb, 10)
        self.create_subscription(OccupancyGrid, '/map', self._map_cb, MAP_QOS)
        self.create_subscription(PoseArray, '/victims_confirmed', self._confirmed_cb, 10)

    def _read_truth(self):
        """Actual robot positions, so that a trial in which SLAM got lost can
        be recognised. Never fed back to the robots."""
        while True:
            p = subprocess.Popen(
                ['ign', 'topic', '-e', '-t', '/world/usar_world/dynamic_pose/info'],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            name, section, xy = None, None, {}
            for raw in p.stdout:
                s = raw.strip()
                if s.startswith('name:'):
                    name, section, xy = s[7:-1], None, {}
                elif name not in ROBOT_NAMES:
                    continue
                elif s.startswith('position'):
                    section = 'position'
                elif section == 'position' and s[:2] in ('x:', 'y:'):
                    xy[s[0]] = float(s[3:])
                elif section == 'position' and s == '}':
                    self.truth[name] = (xy.get('x', 0.0), xy.get('y', 0.0))
                    section = None
            p.wait()
            if self.truth:
                return          # it had been running: the trial is being torn down
            time.sleep(1.0)

    def _clock_cb(self, msg):
        self.sim_time = msg.clock.sec + msg.clock.nanosec / 1e9
        self._maybe_sample_poses()

    def _complete_cb(self, msg):
        if self.complete_sim_time is None:
            self.complete_sim_time = self.sim_time

    def _map_cb(self, msg):
        self.latest_map = msg
        if self.sim_time is not None and (
                not self.map_history or self.sim_time - self.map_history[-1][0] >= 2.0):
            self.map_history.append((self.sim_time, msg))

    def _confirmed_cb(self, msg):
        for pose in msg.poses:
            x, y = pose.position.x, pose.position.y
            if any(math.hypot(x - sx, y - sy) < 0.3 for (sx, sy, _t) in self.confirmed_seen):
                continue  # already recorded this one
            self.confirmed_seen.append((x, y, self.sim_time if self.sim_time is not None else 0.0))

    def _maybe_sample_poses(self):
        if self.sim_time is None:
            return
        if self._last_pose_sample_sim_t is not None \
                and (self.sim_time - self._last_pose_sample_sim_t) < POSE_SAMPLE_PERIOD_SEC:
            return
        self._last_pose_sample_sim_t = self.sim_time
        for name in ROBOT_NAMES:
            try:
                t = self.tf_buffer.lookup_transform(
                    'world', f'{name}/base_footprint', rclpy.time.Time())
                self.traces[name].append(
                    (t.transform.translation.x, t.transform.translation.y))
                self.true_traces[name].append(self.truth.get(name, (math.nan, math.nan)))
            except Exception:
                pass


def path_overlap_ratio(traces):
    """cells visited by >1 robot / total cells visited, on a
    VISIT_GRID_RES_M grid, each trace point stamping a VISIT_RADIUS_M disk
    -- world-frame TF traces, not raw odom (odom is spawn-zeroed local,
    confirmed wrong for exactly this kind of absolute-position use in
    Task 3's victim_sensor_node bug)."""
    half = WORLD_SIZE_M / 2.0
    res = VISIT_GRID_RES_M
    n = int(math.ceil(WORLD_SIZE_M / res))
    radius_cells = max(1, int(math.ceil(VISIT_RADIUS_M / res)))
    yy, xx = np.ogrid[-radius_cells:radius_cells + 1, -radius_cells:radius_cells + 1]
    disk = (xx * xx + yy * yy) <= radius_cells * radius_cells

    per_robot = {}
    for name, pts in traces.items():
        visited = np.zeros((n, n), dtype=bool)
        for (x, y) in pts:
            col = int(math.floor((x + half) / res))
            row = int(math.floor((y + half) / res))
            r0, r1 = max(0, row - radius_cells), min(n, row + radius_cells + 1)
            c0, c1 = max(0, col - radius_cells), min(n, col + radius_cells + 1)
            if r0 >= r1 or c0 >= c1:
                continue
            dr0, dc0 = r0 - (row - radius_cells), c0 - (col - radius_cells)
            sub_disk = disk[dr0:dr0 + (r1 - r0), dc0:dc0 + (c1 - c0)]
            visited[r0:r1, c0:c1] |= sub_disk
        per_robot[name] = visited

    if not per_robot:
        return 0.0
    stacked = np.stack(list(per_robot.values()))
    visited_by_n = stacked.sum(axis=0)
    total_visited = int((visited_by_n >= 1).sum())
    overlap = int((visited_by_n >= 2).sum())
    if total_visited == 0:
        return 0.0
    return overlap / total_visited


def score_victims(confirmed_seen, true_victims):
    """Match confirmed centroids to true victims within
    CONFIRM_MATCH_RADIUS_M (greedy nearest, each true victim claimed at
    most once). Returns (victims_found, false_confirmations,
    time_to_first_victim, time_to_all_victims, mean_localisation_error_m)."""
    unmatched_true = list(enumerate(true_victims))
    matches = []  # (confirmed_x, confirmed_y, sim_t, true_x, true_y)
    false_confirmations = 0

    for (cx, cy, ct) in sorted(confirmed_seen, key=lambda c: c[2]):
        best_idx, best_d = None, CONFIRM_MATCH_RADIUS_M
        for k, (idx, (tx, ty)) in enumerate(unmatched_true):
            d = math.hypot(cx - tx, cy - ty)
            if d < best_d:
                best_idx, best_d = k, d
        if best_idx is None:
            false_confirmations += 1
            continue
        idx, (tx, ty) = unmatched_true.pop(best_idx)
        matches.append((cx, cy, ct, tx, ty))

    victims_found = len(matches)
    if not matches:
        return 0, false_confirmations, math.inf, math.inf, math.inf

    matches_by_time = sorted(matches, key=lambda m: m[2])
    time_to_first_victim = matches_by_time[0][2]
    time_to_all_victims = (matches_by_time[-1][2]
                            if victims_found == len(true_victims) else math.inf)
    errors = [math.hypot(cx - tx, cy - ty) for (cx, cy, _t, tx, ty) in matches]
    mean_error = sum(errors) / len(errors)
    return victims_found, false_confirmations, time_to_first_victim, time_to_all_victims, mean_error


FIELDNAMES = [
    'run_id', 'mode', 'world', 'seed',
    'time_to_first_victim', 'time_to_all_victims', 'victims_found',
    'false_confirmations', 'coverage_pct_at_300s', 'coverage_pct_final',
    'path_overlap_ratio', 'victim_localisation_error_m',
    'exploration_complete', 'sim_time_to_complete', 'mean_rtf',
    'stagnation_warnings', 'aborted', 'abort_reason',
]

# Testability hooks only -- unset in real use. Confirmed live (08-17) that
# `while time.time() < deadline: rclpy.spin_once(timeout_sec=0.2)` is NOT a
# safety net: spin_once can block far past its timeout (a stuck DDS/rmw
# layer, a slam_toolbox solver thrashing), so the deadline is never
# re-evaluated. One pilot run sat at sim_time~16s for 4+ hours before this
# was noticed and killed by hand. These env vars let the watchdog behavior
# below be exercised with a fake, deliberately-hanging launch command and
# short deadlines instead of waiting out the real ones.
_TEST_LAUNCH_CMD = os.environ.get('RUN_TRIAL_TEST_LAUNCH_CMD')
_TEST_STARTUP_GATE_SEC = os.environ.get('RUN_TRIAL_TEST_STARTUP_GATE_SEC')
_TEST_MAX_WALL_SEC = os.environ.get('RUN_TRIAL_TEST_MAX_WALL_SEC')


def _write_csv_row(out_csv, row):
    new_file = not os.path.exists(out_csv)
    with open(out_csv, 'a', newline='') as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(FIELDNAMES)
        w.writerow(row)


def _kill_sim_stack(proc):
    """Independent of rclpy/ROS entirely -- OS-level process teardown only.
    Safe to call from any thread, safe to call twice (idempotent)."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    time.sleep(1)
    subprocess.run(
        "ps aux | grep -E 'ign gazebo|ign topic -e|slam_toolbox|map_merge_node|controller_node|"
        "coordinator_node|victim_sensor_node|victim_prior_node|parameter_bridge|"
        "robot_state_publisher|cmd_vel_watchdog' "
        "| grep -v grep | awk '{print $2}' | xargs -r kill -9",
        shell=True,
    )


def main():
    mode = sys.argv[1]
    max_sim_sec = float(sys.argv[2])
    out_csv = sys.argv[3]
    run_id = sys.argv[4] if len(sys.argv) > 4 else mode
    seed = int(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] != '' else 0
    world = sys.argv[6] if len(sys.argv) > 6 else 'sparse'
    fp_rate = sys.argv[7] if len(sys.argv) > 7 and sys.argv[7] != '' else '0.02'
    # 08-25: 'hard' for the taskH campaign (the Table I suppression rule,
    # restored behind victim_prior_node's suppression_mode parameter).
    # Default stays 'soft' so an ad-hoc single trial reproduces taskG.
    suppression_mode = sys.argv[8] if len(sys.argv) > 8 and sys.argv[8] != '' else 'soft'
    # 08-26: 'geodesic' for the taskI campaign. Default stays 'euclidean' so
    # an ad-hoc single trial reproduces taskE/taskG/taskH unchanged.
    kernel_mode = sys.argv[9] if len(sys.argv) > 9 and sys.argv[9] != '' else 'euclidean'
    # Anything further is handed to ros2 launch as is, e.g. latch_occupied:=false c:=0.0
    extra_launch_args = sys.argv[10:]
    world_file = next((a.split(':=')[1] for a in extra_launch_args
                       if a.startswith('world:=')), 'usar_world.sdf')

    pkg_share = get_package_share_directory('usar_sim')
    with open(os.path.join(pkg_share, 'config', 'victims.yaml')) as f:
        true_victims = [(v['x'], v['y']) for v in yaml.safe_load(f)['victims']]
    with open(os.path.join(pkg_share, 'config', 'deploy_poses.yaml')) as f:
        poses = yaml.safe_load(f)['robots']
    staging_x = sum(p['x'] for p in poses.values()) / len(poses)
    staging_y = sum(p['y'] for p in poses.values()) / len(poses)

    true_grid, true_ox, true_oy = gtm.load_true_grid(
        os.path.join(pkg_share, 'worlds', world_file), TRUE_MAP_RES, WORLD_SIZE_M)
    reachable_cells = gtm.flood_fill_reachable(
        true_grid, staging_x, staging_y, true_ox, true_oy, TRUE_MAP_RES, ROBOT_RADIUS_M)

    env = dict(os.environ)
    env['QT_QPA_PLATFORM'] = 'offscreen'
    log_path = out_csv + f'.{run_id}.log'
    log_file = open(log_path, 'w')
    launch_cmd = (
        _TEST_LAUNCH_CMD.split(' ') if _TEST_LAUNCH_CMD else
        ['ros2', 'launch', 'usar_sim', 'exploration.launch.py',
         f'mode:={mode}', f'seed:={seed}', f'fp_rate:={fp_rate}',
         f'suppression_mode:={suppression_mode}', f'kernel_mode:={kernel_mode}',
         *extra_launch_args]
    )
    proc = subprocess.Popen(
        launch_cmd, env=env, preexec_fn=os.setsid,
        stdout=log_file, stderr=subprocess.STDOUT,
    )

    rclpy.init()
    node = TrialMonitor(true_victims)

    def spin_for(wall_sec):
        t_end = time.time() + wall_sec
        while rclpy.ok() and time.time() < t_end:
            rclpy.spin_once(node, timeout_sec=0.1)

    spin_for(8.0)  # let the stack come up
    wall_start = time.time()
    sim_start = node.sim_time if node.sim_time is not None else 0.0

    # FIX 1: the watchdog is a plain background thread on its own
    # `time.sleep`-driven timer, entirely independent of rclpy/the ROS
    # executor -- it does not call spin_once, does not touch DDS, and does
    # not care whether the main thread is stuck. It kills the sim stack and
    # hard-exits the whole process (os._exit, not sys.exit -- guaranteed to
    # terminate even if the main thread is wedged inside a blocking rclpy
    # call and would otherwise never let the interpreter shut down
    # normally) if the main thread hasn't already finished by its deadline.
    # `finish()` is guarded so only one of {watchdog, main thread} actually
    # writes the CSV row, whichever gets there first.
    finish_lock = threading.Lock()
    finished = {'done': False}

    def finish(aborted, abort_reason):
        with finish_lock:
            if finished['done']:
                return
            finished['done'] = True

            _kill_sim_stack(proc)

            def safe(fn, default):
                try:
                    return fn()
                except Exception:
                    return default

            wall_end = time.time()
            sim_end = safe(lambda: node.sim_time, None)
            sim_end = sim_end if sim_end is not None else sim_start
            mean_rtf = (sim_end - sim_start) / max(1e-6, (wall_end - wall_start))
            sim_to_complete = safe(
                lambda: (node.complete_sim_time - sim_start
                         if node.complete_sim_time is not None else None), None)
            cov_old = safe(lambda: coverage_pct_old(node.latest_map), 0.0)
            cov_new_final = safe(
                lambda: coverage_pct_new(reachable_cells, true_ox, true_oy,
                                          TRUE_MAP_RES, node.latest_map), 0.0)
            coverage_at_300s = safe(lambda: _coverage_at_300s_holder[0], None)
            if coverage_at_300s is None:
                coverage_at_300s = cov_new_final
            overlap_ratio = safe(lambda: path_overlap_ratio(node.traces), 0.0)
            victims_found, false_confirmations, t_first, t_all, loc_err = safe(
                lambda: score_victims(node.confirmed_seen, true_victims),
                (0, 0, math.inf, math.inf, math.inf))
            exploration_complete = safe(lambda: node.complete_sim_time is not None, False)

            print(f'[{run_id}] mode={mode} mean_rtf={mean_rtf:.3f} '
                  f'sim_to_complete={sim_to_complete} coverage_pct_new={cov_new_final:.1f} '
                  f'(old={cov_old:.1f}) victims_found={victims_found}/{len(true_victims)} '
                  f'false_confirmations={false_confirmations} t_first={t_first} t_all={t_all} '
                  f'loc_err={loc_err} overlap={overlap_ratio:.3f} '
                  f'sim_elapsed={sim_end - sim_start:.1f} wall_elapsed={wall_end - wall_start:.1f} '
                  f'aborted={aborted}' + (f' reason={abort_reason}' if abort_reason else ''))

            try:
                log_file.close()
            except Exception:
                pass
            stagnation_count = 0
            try:
                with open(log_path) as f:
                    stagnation_count = sum(1 for line in f if 'STAGNATION' in line)
            except OSError:
                pass
            if stagnation_count:
                print(f'[{run_id}] *** {stagnation_count} STAGNATION warning(s) fired -- '
                      f'see {log_path}')

            _write_csv_row(out_csv, [
                run_id, mode, world, seed,
                '' if math.isinf(t_first) else f'{t_first:.2f}',
                '' if math.isinf(t_all) else f'{t_all:.2f}',
                victims_found, false_confirmations,
                f'{coverage_at_300s:.2f}', f'{cov_new_final:.2f}',
                f'{overlap_ratio:.4f}',
                '' if math.isinf(loc_err) else f'{loc_err:.3f}',
                exploration_complete,
                '' if sim_to_complete is None else f'{sim_to_complete:.2f}',
                f'{mean_rtf:.4f}', stagnation_count, aborted, abort_reason or '',
            ])

            if node.latest_map is not None:
                info = node.latest_map.info
                safe(lambda: np.savez_compressed(
                    out_csv + f'.{run_id}.npz',
                    map=np.array(node.latest_map.data, dtype=np.int8).reshape(
                        info.height, info.width),
                    origin=[info.origin.position.x, info.origin.position.y],
                    # progress over time, in sim seconds since Gazebo started
                    cov_t=[t for t, _ in node.map_history],
                    cov=[coverage_pct_new(reachable_cells, true_ox, true_oy, TRUE_MAP_RES, m)
                         for _, m in node.map_history],
                    vic_t=np.arange(0, 301, 5),
                    vic=[score_victims([c for c in node.confirmed_seen if c[2] <= t],
                                       true_victims)[0] for t in range(0, 301, 5)],
                    **{n: np.array(t) for n, t in node.traces.items()},
                    **{f'true_{n}': np.array(t) for n, t in node.true_traces.items()}), None)

            if aborted and abort_reason and 'watchdog' in abort_reason:
                # The main thread may be permanently wedged inside a
                # blocking rclpy call -- os._exit terminates the whole
                # process immediately regardless, unlike sys.exit (which
                # only raises SystemExit on the calling thread and would
                # leave a wedged main thread running forever).
                os._exit(1)

    _coverage_at_300s_holder = [None]

    max_wall_sec = (float(_TEST_MAX_WALL_SEC) if _TEST_MAX_WALL_SEC
                    else max_sim_sec * 20 + 60)  # safety net if RTF collapses
    startup_gate_sec = (float(_TEST_STARTUP_GATE_SEC) if _TEST_STARTUP_GATE_SEC
                         else 180.0)

    main_watchdog = threading.Timer(
        max_wall_sec, finish, kwargs=dict(
            aborted=True,
            abort_reason=f'watchdog: exceeded max_wall_sec={max_wall_sec:.0f}s'))
    main_watchdog.daemon = True
    main_watchdog.start()

    # FIX 2: fail fast if the run never actually starts. Confirmed live: a
    # robot's TF can simply never connect to `world` ("two or more
    # unconnected trees") while slam_toolbox's solver thrashes -- sim time
    # sits at a few seconds forever. Waiting out the full max_wall_sec
    # deadline for that is an hour-plus wasted on a run that was never
    # going anywhere. Give it startup_gate_sec of wall time to reach 30s of
    # real sim progress with all three robots' world TF present; abort now
    # if not.
    def _tf_ok():
        for name in ROBOT_NAMES:
            try:
                node.tf_buffer.lookup_transform(
                    'world', f'{name}/base_footprint', rclpy.time.Time())
            except Exception:
                return False
        return True

    startup_watchdog = threading.Timer(
        startup_gate_sec, finish, kwargs=dict(
            aborted=True,
            abort_reason=(
                f'watchdog: startup gate not satisfied within '
                f'{startup_gate_sec:.0f}s (sim time never reached 30s progress '
                f'with all 3 robot TFs present)')))
    startup_watchdog.daemon = True
    startup_watchdog.start()

    startup_gate_deadline = time.time() + startup_gate_sec
    startup_ok = False
    while rclpy.ok() and time.time() < startup_gate_deadline and not finished['done']:
        rclpy.spin_once(node, timeout_sec=0.2)
        sim_elapsed_startup = (node.sim_time - sim_start) if node.sim_time is not None else 0.0
        if sim_elapsed_startup >= 30.0 and _tf_ok():
            startup_ok = True
            break
    startup_watchdog.cancel()

    if not startup_ok:
        sim_elapsed_startup = (node.sim_time - sim_start) if node.sim_time is not None else 0.0
        if sim_elapsed_startup < 30.0:
            reason = (f'startup gate failed: sim_time only reached '
                       f'{sim_elapsed_startup:.1f}s of 30s required within '
                       f'{startup_gate_sec:.0f}s wall')
        else:
            reason = 'startup gate failed: robot TF(s) never connected to world'
        finish(aborted=True, abort_reason=reason)
    else:
        while rclpy.ok() and not finished['done']:
            rclpy.spin_once(node, timeout_sec=0.2)
            sim_elapsed = (node.sim_time - sim_start) if node.sim_time is not None else 0.0
            if _coverage_at_300s_holder[0] is None and sim_elapsed >= 300.0:
                _coverage_at_300s_holder[0] = coverage_pct_new(
                    reachable_cells, true_ox, true_oy, TRUE_MAP_RES, node.latest_map)
            if node.complete_sim_time is not None:
                break
            if sim_elapsed >= max_sim_sec:
                break
        main_watchdog.cancel()
        finish(aborted=False, abort_reason=None)

    try:
        node.destroy_node()
        rclpy.shutdown()
    except Exception:
        pass


if __name__ == '__main__':
    main()
