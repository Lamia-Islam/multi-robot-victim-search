"""Run with: python -m pytest tests -q     (no ROS needed)"""
import math
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastsim import ros_shim                                          # noqa: E402

ros_shim.install()
from usar_nodes import frontier, planner                              # noqa: E402

PURE_RAYCAST = frontier._ray_cast_info_gain          # before sim.py patches them
PURE_WAVEFRONT = planner.GridPlanner.wavefront
from fastsim import kernels, sim                                      # noqa: E402
from usar_nodes.map_merge_node import MapMergeNode                    # noqa: E402
from usar_nodes.search_map import SearchMap                           # noqa: E402
from usar_nodes.victim_prior_node import (                            # noqa: E402
    geodesic_kernel_window, reachable_kernel_window)

RES, N, O, SIGMA = 0.2, 60, -6.0, 0.6


def make_planner(a):
    p = planner.GridPlanner()
    p.update_map(types.SimpleNamespace(data=a.ravel(), info=types.SimpleNamespace(
        height=N, width=N, resolution=RES,
        origin=types.SimpleNamespace(position=types.SimpleNamespace(x=O, y=O)))))
    return p


def euclidean(x, y, r0, r1, c0, c1):
    rows, cols = np.mgrid[r0:r1, c0:c1]
    d2 = (O + (cols + .5) * RES - x) ** 2 + (O + (rows + .5) * RES - y) ** 2
    return np.exp(-d2 / (2 * SIGMA ** 2)), np.sqrt(d2)


def window(fn, a, x, y):
    return fn(make_planner(a), x, y, SIGMA, 1.0, RES, O, O, (N, N))


def random_grid(seed):
    rng = np.random.default_rng(seed)
    return rng.choice([0, -1, 100], size=(N, N), p=[.6, .25, .15]).astype(np.int8)


# ---- the fast loops must equal the originals ------------------------------
@pytest.mark.parametrize('seed', range(5))
def test_fast_raycast_matches_original(seed):
    a = random_grid(seed)
    args = (a, O, O, RES, 0.3, -0.7, 5.0, 60)
    assert kernels.ray_cast_info_gain(*args) == PURE_RAYCAST(*args)


@pytest.mark.parametrize('seed', range(5))
@pytest.mark.parametrize('kw', [{}, {'max_dist': 2.0}, {'unknown_cost_mult': 1.0}])
def test_fast_wavefront_matches_original(seed, kw):
    p = make_planner(random_grid(seed))
    np.testing.assert_allclose(p.wavefront((0.3, -0.7), **kw),
                               PURE_WAVEFRONT(p, (0.3, -0.7), **kw))


def test_cluster_speedup_keeps_cells_and_order():
    from scipy import ndimage
    mask = random_grid(3) == 0
    labeled, n = ndimage.label(mask, structure=frontier._FOUR_CONN)
    want = [c for c in (np.argwhere(labeled == i) for i in range(1, n + 1)) if len(c) >= 4]
    got = frontier._cluster(mask, 4)
    assert len(got) == len(want)
    assert all((g == w).all() for g, w in zip(got, want))


# ---- the kernel ------------------------------------------------------------
def test_published_geodesic_kernel_loses_belief_on_unknown_cells():
    """Documents the defect: no obstacles, yet >90% of the mass is gone."""
    a = np.zeros((N, N), np.int8)
    a[30:] = -1
    r0, r1, c0, c1, k = window(geodesic_kernel_window, a, 0.1, -0.5)
    want, _ = euclidean(0.1, -0.5, r0, r1, c0, c1)
    unknown = a[r0:r1, c0:c1] == -1
    assert k[unknown].sum() < 0.1 * want[unknown].sum()


def test_corrected_kernel_is_exactly_euclidean_without_obstacles():
    a = np.zeros((N, N), np.int8)
    a[30:] = -1
    r0, r1, c0, c1, k = window(reachable_kernel_window, a, 0.1, -0.5)
    want, d = euclidean(0.1, -0.5, r0, r1, c0, c1)
    inside = d <= 3 * SIGMA
    np.testing.assert_allclose(k[inside], want[inside])


def test_corrected_kernel_respects_walls():
    sealed = np.zeros((N, N), np.int8)
    sealed[29:32] = 100
    r0, _, c0, _, k = window(reachable_kernel_window, sealed, 0.1, -0.5)
    assert k[33 - r0:].sum() == 0.0                  # nothing beyond a full wall
    gap = sealed.copy()
    gap[29:32, 32:] = 0                              # opening 0.4 m to the right
    r0, r1, c0, c1, k = window(reachable_kernel_window, gap, 0.1, -0.5)
    want, _ = euclidean(0.1, -0.5, r0, r1, c0, c1)
    i, j = 32 - r0, 30 - c0
    assert 0.0 < k[i, j] < want[i, j]                # reached, by the longer way


# ---- map fusion -------------------------------------------------------------
@pytest.mark.parametrize('latch,expected', [(True, 100), (False, 0)])
def test_phantom_obstacle_clears_only_without_latch(latch, expected):
    bus = ros_shim.reset()
    bus.params = dict(deploy_poses_yaml=sim.worlds.DEPLOY, latch_occupied=latch)
    m = MapMergeNode()
    seen = np.zeros((240, 240), np.int8)
    ghost = seen.copy()
    ghost[100, 100] = 100
    home = (0.0, -4.5)
    for grid in (ghost, seen):                       # teammate there, then gone
        for name in sim.ROBOTS:
            m._robot_tf[name] = (math.cos(math.pi / 2), 1.0, *home)
            m._on_map(name, sim._grid_msg(grid, name, home))
        m._merge_and_publish()
    assert sim._arena(m)[100, 100] == expected


def test_floor_a_robot_drove_over_is_never_an_obstacle():
    bus = ros_shim.reset()
    bus.poses = {n: (-0.98, -0.98, 0.0) for n in sim.ROBOTS}
    bus.params = dict(deploy_poses_yaml=sim.worlds.DEPLOY, clear_traversed=True)
    m = MapMergeNode()
    grid = np.zeros((240, 240), np.int8)
    grid[100, 100] = grid[130, 130] = 100            # one on the track, one real
    for name in sim.ROBOTS:
        m._robot_tf[name] = (math.cos(math.pi / 2), 1.0, 0.0, -4.5)
        m._on_map(name, sim._grid_msg(grid, name, (0.0, -4.5)))
    m._record_poses()
    m._merge_and_publish()
    assert sim._arena(m)[100, 100] == 0 and sim._arena(m)[130, 130] == 100


# ---- search map ---------------------------------------------------------------
def test_search_map_marks_only_what_is_visible():
    blocked = np.zeros((N, N), bool)
    blocked[30] = True
    s = SearchMap()
    s.update_grid(blocked, np.zeros_like(blocked), RES, O, O)
    s.mark(0.1, -0.5)
    assert s.searched[27, 30] and not s.searched[32, 30]
    before = s.searched.sum()
    s.update_grid(np.pad(blocked, 5), np.zeros((N + 10, N + 10), bool), RES, O - 1, O - 1)
    assert s.searched.sum() == before and s.searched[32, 35]   # survives re-anchoring


# ---- whole system ---------------------------------------------------------------
def test_trial_is_deterministic_and_explores():
    a, b = (sim.run_trial(seed=3, duration=40, mode='S1', kernel_mode='geodesic_los')
            for _ in range(2))
    assert str(a) == str(b)
    assert a['coverage'] > 25


@pytest.mark.parametrize('safe', [False, True])
def test_target_behind_robot_facing_a_wall(safe):
    """Wall at x=0, robot 0.35 m from it and facing it, target straight behind."""
    from types import SimpleNamespace as NS
    from usar_nodes.controller_node import ControllerNode
    bus = ros_shim.reset()
    bus.params = {'robot_name': 'r0', 'safe_drive': safe, 'robot_names': ['r0'],
                  'startup_drive_m': 0.0}
    x, y, yaw = -0.35, 0.0, 0.02
    bus.poses['r0'] = (x, y, yaw)
    node = ControllerNode()
    node.planner.line_is_free = lambda *a: True
    out = []
    node.cmd_pub = NS(publish=out.append)
    node._on_goal(NS(pose=NS(position=NS(x=-2.0, y=0.0))))
    node.path = [(-0.35 - 0.05 * i, 0.0) for i in range(34)]
    closest = 0.35
    for k in range(200):
        if k % 2 == 0:      # 5 Hz lidar
            ang = [-math.pi + 2 * math.pi * i / 179 for i in range(180)]
            rng = [(-x / math.cos(a + yaw) if math.cos(a + yaw) > 1e-6 else math.inf) for a in ang]
            if safe:
                node._on_scan(NS(angle_min=-math.pi, angle_increment=2 * math.pi / 179,
                                 ranges=rng, range_min=0.08))
        bus.now_ns += 100_000_000
        node._control_step()
        if node.goal is None:
            break
        x += out[-1].linear.x * math.cos(yaw) * 0.1
        y += out[-1].linear.x * math.sin(yaw) * 0.1
        yaw += out[-1].angular.z * 0.1
        bus.poses['r0'] = (x, y, yaw)
        closest = min(closest, -x)
        if closest <= 0.125:
            break
    if safe:
        assert closest > 0.125 and node.goal is None and x < -1.6
    else:
        assert closest <= 0.125      # the published controller drives into the wall


def test_first_goal_is_preceded_by_a_straight_drive():
    """slam_toolbox needs 0.27 m of travel, so a goal 0.14 m away must not be
    taken literally at the start of a trial."""
    from types import SimpleNamespace as NS
    from usar_nodes.controller_node import ControllerNode
    bus = ros_shim.reset()
    bus.params = {'robot_name': 'r0', 'safe_drive': True, 'robot_names': ['r0']}
    bus.poses['r0'] = (0.0, 0.0, 0.0)
    node, out, x = ControllerNode(), [], 0.0
    node.cmd_pub = NS(publish=out.append)
    node._on_goal(NS(pose=NS(position=NS(x=0.0, y=0.14))))
    node.path = [(0.0, 0.07), (0.0, 0.14)]
    while not node._started and len(out) < 200:
        bus.now_ns += 100_000_000
        node._control_step()
        if not node._started:
            x += out[-1].linear.x * 0.1
            bus.poses['r0'] = (x, 0.0, 0.0)
    assert 0.68 < x < 0.75
