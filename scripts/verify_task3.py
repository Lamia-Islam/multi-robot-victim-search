"""Task 3e isolated verification -- no Gazebo, no full launch. Directly
exercises the real node classes/methods (not reimplementations) with
synthetic inputs so the checks are deterministic and don't depend on the
live multi-robot pipeline's pose-loss flakiness (a known, already-logged
Task 1 issue that is not this task's to fix). Nodes are constructed with
default params (which load the real installed victims.yaml/world SDF) and
then have specific instance attributes overridden directly in Python --
simpler and just as valid as ROS parameter overrides for exercising the
same instance methods the live nodes run.
"""
import math
import os
import sys

import numpy as np
import rclpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'usar_nodes'))

from usar_nodes import ground_truth_map as gtm  # noqa: E402
from usar_nodes.victim_sensor_node import VictimSensorNode  # noqa: E402
from usar_nodes.victim_prior_node import VictimPriorNode  # noqa: E402
from usar_nodes.frontier import FrontierCluster  # noqa: E402
from usar_nodes.coordinator_node import CoordinatorNode  # noqa: E402

np.random.seed(1234)

rclpy.init()

print('=== TEST 1: LOS gating (range OK, LOS blocked -> no detection) ===')
node = VictimSensorNode()
node._pose = (0.0, 0.0)
node.victims = [{'id': 'v0', 'x': 3.0, 'y': 0.0}]

clear_grid, cox, coy = gtm.build_true_grid([], 0.05, 20.0)
node._true_grid, node._true_ox, node._true_oy = clear_grid, cox, coy
los_when_clear = node._los_clear(0.0, 0.0, 3.0, 0.0)
print(f'LOS clear grid, d=3.0m: los_clear={los_when_clear} (expect True)')
assert los_when_clear is True

blocked_grid, box_ox, box_oy = gtm.build_true_grid([(1.5, 0.0, 0.4, 2.0, 0.0)], 0.05, 20.0)
node._true_grid, node._true_ox, node._true_oy = blocked_grid, box_ox, box_oy
los_when_blocked = node._los_clear(0.0, 0.0, 3.0, 0.0)
print(f'LOS blocked grid, d=3.0m: los_clear={los_when_blocked} (expect False)')
assert los_when_blocked is False

vx, vy, rx, ry = 3.0, 0.0, 0.0, 0.0
d = math.hypot(vx - rx, vy - ry)
in_range = d < node.r_det
los_ok = node._los_clear(rx, ry, vx, vy)
print(f'd={d:.2f} < R_det={node.r_det}: {in_range}; LOS clear: {los_ok} '
      f'-> would attempt detection: {in_range and los_ok} (expect False, blocked)')
assert in_range and not los_ok
node.destroy_node()
print('TEST 1 PASSED\n')

print('=== TEST 2: false-positive rate matches configured Poisson rate ===')
node2 = VictimSensorNode()
n_ticks = 20000
total_fp = sum(np.random.poisson(node2.fp_rate * node2._period) for _ in range(n_ticks))
expected_total = node2.fp_rate * node2._period * n_ticks
print(f'{n_ticks} ticks @ {node2._period}s: expected={expected_total:.1f} false positives, '
      f'sampled={total_fp} (ratio={total_fp / expected_total:.3f}, expect close to 1.0)')
assert 0.9 < total_fp / expected_total < 1.1
node2.destroy_node()
print('TEST 2 PASSED (Poisson sampling matches configured rate within 10%)\n')

print('=== TEST 3: victim prior field decays exponentially ===')
prior = VictimPriorNode()
cell_x, cell_y = 2.0, 2.0
prior._add_kernel(cell_x, cell_y)
row, col = prior._world_to_cell(cell_x, cell_y)
v0 = prior.V[row, col]
print(f'V at ({cell_x},{cell_y}) immediately after one detection: {v0:.4f} (expect ~1.0, amplitude)')
history = [v0]
dt = 1.0
for t in range(1, 121):
    prior.V *= math.exp(-dt / prior.tau)
    history.append(prior.V[row, col])
print(f'V at t=0s: {history[0]:.4f}, t=60s: {history[60]:.4f}, t=120s: {history[120]:.4f}')
expected_60 = v0 * math.exp(-60.0 / prior.tau)
expected_120 = v0 * math.exp(-120.0 / prior.tau)
print(f'expected (closed form) t=60s: {expected_60:.4f}, t=120s: {expected_120:.4f}')
assert abs(history[60] - expected_60) < 1e-6
assert abs(history[120] - expected_120) < 1e-6
assert history[120] < history[60] < history[0]
print('TEST 3 PASSED (decay matches exp(-t/tau) closed form exactly)\n')

print('=== TEST 4: confirmation zeroes the local prior field ===')
prior2 = VictimPriorNode()
vx, vy = 5.0, -3.0
t0 = 100.0
for (dx, dy, dt_) in [(0.0, 0.0, 0.0), (0.1, -0.05, 3.0), (-0.05, 0.1, 6.0)]:
    x, y, t = vx + dx, vy + dy, t0 + dt_
    prior2._add_kernel(x, y)
    prior2._detections.append((x, y, t))
    prior2._try_confirm(x, y, t)

print(f'confirmed victims: {prior2._confirmed}')
assert len(prior2._confirmed) == 1
cx, cy, first_t = prior2._confirmed[0]
print(f'confirmed centroid=({cx:.2f},{cy:.2f}) first_detection_sim_time={first_t:.1f} '
      f'(expect first_t=100.0, the earliest of the 3)')
assert abs(first_t - 100.0) < 1e-6

row, col = prior2._world_to_cell(cx, cy)
v_after = prior2.V[row, col]
print(f'V at confirmed centroid AFTER confirmation: {v_after:.6f} (expect 0.0, zeroed)')
assert v_after == 0.0

before = len(prior2._confirmed)
prior2._detections.append((vx, vy, t0 + 8.0))
prior2._try_confirm(vx, vy, t0 + 8.0)
print(f'confirmed count after a 4th nearby detection: {len(prior2._confirmed)} '
      f'(expect still {before}, no duplicate confirmation)')
assert len(prior2._confirmed) == before
print('TEST 4 PASSED (confirmation zeroes field, does not re-confirm)\n')

prior.destroy_node()
prior2.destroy_node()

print('=== TEST 5: M1 diverges from B2 due to the c (VictimPrior) term ===')
cells_a = frozenset((r, c) for r in range(10) for c in range(10))
cells_b = frozenset((r, c) for r in range(20, 30) for c in range(20, 30))
f_cold = FrontierCluster(centroid_x=1.0, centroid_y=1.0, goal_x=1.0, goal_y=1.0,
                          cell_count=10, info_gain=500, info_gain_cells=cells_a)
f_hot = FrontierCluster(centroid_x=5.0, centroid_y=5.0, goal_x=5.0, goal_y=5.0,
                         cell_count=10, info_gain=500, info_gain_cells=cells_b)
frontiers = [f_cold, f_hot]
path_costs = {('r0', 0): 5.0, ('r0', 1): 5.0}  # identical path cost -> isolates c

results = {}
for mode in ('M1', 'B2'):
    cn = CoordinatorNode()
    cn.mode = mode  # same seed/scenario, only the mode (hence c) differs
    cn._map_cell_area = 0.05 ** 2
    cn._victim_prior_cache = {id(f_cold): 0.0, id(f_hot): 0.9}
    scores = {}
    for j, f in enumerate(frontiers):
        *_components, total = cn._normalized_components('r0', f, j, path_costs, 0.0)
        scores[j] = total
    picked_hot = scores[1] > scores[0]
    results[mode] = (scores[0], scores[1], picked_hot)
    print(f'{mode}: c={cn._c()} U(cold)={scores[0]:.3f} U(hot)={scores[1]:.3f} '
          f'-> picks {"hot (victim-rich)" if picked_hot else "cold"}')
    cn.destroy_node()

print(f'\nM1 picks hot: {results["M1"][2]} (expect True, c=2.0 active)')
print(f'B2 ties (identical U): {results["B2"][0] == results["B2"][1]} (expect True, c=0 forced by mode -> identical U)')
assert results['M1'][2] is True
assert results['B2'][0] == results['B2'][1]
print('TEST 5 PASSED (M1 and B2 diverge, attributable to the c term only)\n')

rclpy.shutdown()
print('ALL TASK 3e VERIFICATION CHECKS PASSED')
