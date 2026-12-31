"""One exploration trial: real nodes + 2D kinematics + a lidar/SLAM stand-in.

What is simplified, and therefore what this CANNOT tell you: poses are exact
(no SLAM drift), wheels are kinematic, communication is perfect, the world is
2D. Use it to compare policies quickly; confirm anything important in Gazebo.
"""
import math
import random
import tempfile
import types

import numpy as np

from fastsim import ros_shim

ros_shim.install()

from fastsim import kernels, worlds                                  # noqa: E402
from usar_nodes import ground_truth_map as gtm                       # noqa: E402
from usar_nodes.controller_node import ControllerNode                # noqa: E402
from usar_nodes.coordinator_node import CoordinatorNode              # noqa: E402
from usar_nodes.map_merge_node import MapMergeNode                   # noqa: E402
from usar_nodes.victim_prior_node import VictimPriorNode             # noqa: E402
from usar_nodes.victim_sensor_node import VictimSensorNode           # noqa: E402

kernels.patch()

ROBOTS = ['r0', 'r1', 'r2']
DT = 0.1
RES = 0.05
BODY_RADIUS = 0.125
SENSOR_RANGE = 2.0


class Robot:
    """Differential drive plus the per-robot slam_toolbox stand-in."""

    def __init__(self, name, pose, truth, body_blocked, rng):
        self.name = name
        self.home = pose
        self.x, self.y, self.yaw = pose
        self.v = self.w = 0.0
        self.truth, self.body_blocked, self.rng = truth, body_blocked, rng
        n = truth.shape[0]
        self.passes = np.zeros((n, n), np.int32)
        self.hits = np.zeros((n, n), np.int32)
        self.last_scan = None
        self.delay = rng.uniform(0.0, 2.0)   # nodes never start in lockstep

    def cmd(self, msg):
        self.v, self.w = msg.linear.x, msg.angular.z

    def move(self, t):
        if t < self.delay:
            return
        v = self.v * (1.0 + self.rng.normal(0, 0.05))
        w = self.w * (1.0 + self.rng.normal(0, 0.05))
        self.yaw += w * DT
        nx = self.x + v * math.cos(self.yaw) * DT
        ny = self.y + v * math.sin(self.yaw) * DT
        r, c = gtm.world_to_cell(nx, ny, -6.0, -6.0, RES)
        if not self.body_blocked[r, c]:
            self.x, self.y = nx, ny

    def maybe_scan(self, t, others):
        # slam_toolbox: 0.5 s and (0.3 m or 0.3 rad) between accepted scans
        if self.last_scan is not None:
            lt, lx, ly, lyaw = self.last_scan
            if t - lt < 0.5 or (math.hypot(self.x - lx, self.y - ly) < 0.3
                                and abs(self.yaw - lyaw) < 0.3):
                return
        self.last_scan = (t, self.x, self.y, self.yaw)
        kernels.lidar(self.truth, -6.0, -6.0, RES, self.x, self.y, self.yaw, others,
                      self.rng.normal(0, 0.01, 180), self.passes, self.hits, 180, 8.0, 7.5)

    def grid(self):
        """Karto rule: >2 passes to be known, >10% hits to be occupied."""
        known = self.passes > 2
        occ = known & (self.hits > 0.1 * self.passes)
        return np.where(occ, 100, np.where(known, 0, -1)).astype(np.int8)


def _grid_msg(a, name, home):
    """The robot's grid, expressed in its own map frame (yaw = +90 deg)."""
    msg = ros_shim.Msg()
    # world = R(+90) local + home  ->  local x = world y, local y = -world x
    msg.info = types.SimpleNamespace(
        resolution=RES, width=a.shape[0], height=a.shape[1],
        origin=types.SimpleNamespace(position=types.SimpleNamespace(
            x=-6.0 - home[1], y=-(6.0 - home[0]))))
    msg.data = a.T[::-1].ravel()
    return msg


def run_trial(arena='debris', n_victims=10, seed=0, duration=240.0, mode='M1',
              kernel_mode='euclidean', suppression_mode='hard', c=0.8,
              coordinator=None, merger=None, record=False):
    """Returns a dict of metrics; with record=True also the trace for plotting."""
    bus = ros_shim.reset()
    rng = np.random.default_rng(seed)
    tmp = tempfile.TemporaryDirectory()
    sdf, vic = worlds.build(arena, n_victims, seed, tmp.name)
    truth, ox, oy = gtm.load_true_grid(sdf, RES, 12.0)

    # Same denominator as run_trial.py's coverage_pct_final.
    reach = np.array(sorted(gtm.flood_fill_reachable(truth, 0.0, -4.5, ox, oy, RES, 0.15)))
    rr, rc = reach[:, 0], reach[:, 1]
    from scipy.ndimage import distance_transform_edt
    body = distance_transform_edt(truth != 100) * RES < BODY_RADIUS

    def make(cls, **params):
        bus.params = params
        node = cls()
        bus.params = {}
        return node

    robots = {}
    for name, p in worlds.deploy_poses().items():
        robots[name] = Robot(name, (p['x'], p['y'], p['yaw']), truth, body, rng)
        bus.poses[name] = robots[name].home
    merge = make(MapMergeNode, deploy_poses_yaml=worlds.DEPLOY, **(merger or {}))
    prior = make(VictimPriorNode, suppression_mode=suppression_mode, kernel_mode=kernel_mode)
    for name in ROBOTS:
        make(VictimSensorNode, robot_name=name, seed=seed, victims_yaml=vic, world_sdf=sdf)
        make(ControllerNode, robot_name=name)
        bus.subs[f'/{name}/cmd_vel_raw'] = [robots[name].cmd]
    random.seed(seed)
    np.random.seed(seed)
    coord = make(CoordinatorNode, mode=mode, seed=seed, c=c, **(coordinator or {}))

    # Decision audit: on the SAME state, would dropping the victim term have
    # changed the assignment? This is the direct test of whether it does work.
    audit = types.SimpleNamespace(cycles=0, flips=0, spread=[])
    solve = coord._hungarian_assign

    def audited(rl, fr, pc):
        result = solve(rl, fr, pc)
        if coord._c() > 0:
            keep = coord._params['c']
            coord._params['c'] = 0.0
            without, _ = solve(rl, fr, pc)
            coord._params['c'] = keep
            audit.cycles += 1
            audit.flips += any(result[0][n][0] is not without[n][0] for n in result[0])
            vals = [coord._victim_prior_cache.get(id(f), 0.0) for f in fr]
            audit.spread.append(keep * (max(vals) - min(vals)))
        return result
    coord._hungarian_assign = audited

    victims = np.array([(v['x'], v['y']) for v in _load(vic)])
    trace, cov_curve = {n: [] for n in ROBOTS}, []
    searched = np.zeros(len(reach), bool)
    wx, wy = ox + (rc + .5) * RES, oy + (rr + .5) * RES
    sub = np.arange(0, len(reach), 7)        # search-coverage sample points

    for k in range(int(duration / DT)):
        t = k * DT
        pos = {n: (r.x, r.y) for n, r in robots.items()}
        for name, r in robots.items():
            r.move(t)
            bus.poses[name] = (r.x, r.y, r.yaw)
            r.maybe_scan(t, np.array([p for n, p in pos.items() if n != name]))
            if k % 50 == 0:                  # map_update_interval: 5.0 s
                bus.publish(f'/{name}/map', _grid_msg(r.grid(), name, r.home))
        bus.drain()
        bus.step(int(DT * 1e9))
        if k % 10 == 0:
            for name, r in robots.items():
                trace[name].append((r.x, r.y))
                near = sub[(np.hypot(wx[sub] - r.x, wy[sub] - r.y) < SENSOR_RANGE)
                           & ~searched[sub]]
                for i in near:
                    searched[i] = gtm.los_clear(truth, ox, oy, RES, r.x, r.y, wx[i], wy[i])
        if k % 50 == 0:
            cov_curve.append((t, 100.0 * (_arena(merge)[rr, rc] == 0).mean()))

    found, false_conf, times, unmatched = 0, 0, [], list(range(len(victims)))
    for cx, cy, _ in prior._confirmed:
        d = [(math.hypot(cx - victims[i][0], cy - victims[i][1]), i) for i in unmatched]
        if d and min(d)[0] < 2.0:            # CONFIRM_MATCH_RADIUS_M in run_trial.py
            unmatched.remove(min(d)[1])
            found += 1
        else:
            false_conf += 1
    for t, _n, _l, text in bus.log:
        if text.startswith('CONFIRMED'):
            times.append(t)
    merged = _arena(merge)
    phantom = int(((merged == 100) & ~_near_wall(truth)).sum())
    # Coverage saturates in this simulator, so speed is the useful comparison.
    t90 = next((t for t, v in cov_curve if v >= 90.0), duration)
    out = dict(
        arena=arena, n_victims=n_victims, seed=seed, mode=mode, c=c, kernel=kernel_mode,
        coverage=100.0 * (merged[rr, rc] == 0).mean(),
        coverage_60s=float(np.interp(60.0, *zip(*cov_curve))), t_cover90=float(t90),
        latch=bool(merge._latch_occupied),
        searched=100.0 * searched[sub].mean(),
        victims_found=found, victims_pct=100.0 * found / len(victims),
        false_confirmations=false_conf, t_first=times[0] if times else math.nan,
        stagnation=sum('STAGNATION' in l[3] for l in bus.log),
        flip_pct=100.0 * audit.flips / audit.cycles if audit.cycles else 0.0,
        victim_term_spread=float(np.mean(audit.spread)) if audit.spread else 0.0,
        phantom_cells=phantom,
        distance=sum(math.dist(a, b) for p in trace.values() for a, b in zip(p, p[1:])))
    tmp.cleanup()
    if record:
        out.update(trace=trace, truth=truth, merged=merged.copy(), victims=victims,
                   curve=cov_curve, confirmed=list(prior._confirmed), log=list(bus.log))
    return out


def _arena(merge):
    """The merged grid pads itself outward; cut it back to the 12 m arena."""
    c = int(round((-6.0 - merge._origin_x) / RES))
    r = int(round((-6.0 - merge._origin_y) / RES))
    return merge._merged[r:r + 240, c:c + 240]


def _load(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)['victims']


def _near_wall(truth, cells=3):
    from scipy.ndimage import binary_dilation
    return binary_dilation(truth == 100, iterations=cells)
