#!/usr/bin/env python3
"""Pre-campaign verification for the geodesic victim-prior kernel (08-26).
Three checks, run before any real campaign:

  1. Obstacle-free region: geodesic and Euclidean kernels must agree to
     within 5% at every cell (geodesic distance == Euclidean distance when
     nothing blocks the straight line, so the kernels should be identical
     up to the bounded-search cutoff and grid-lookup rounding).
  2. Across a slab: prior mass on the far side must be exactly zero under
     geodesic and non-zero under Euclidean, at a named cell.
  3. Per-detection wavefront cost in ms, averaged and maxed over repeated
     calls, so a real number can be checked against the 20ms budget before
     spending the 3h campaign cap.

No rclpy, no Gazebo -- builds synthetic OccupancyGrid-shaped inflated
grids by hand and calls GridPlanner + geodesic_kernel_window directly,
matching exactly what victim_prior_node.py calls at runtime.
"""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'usar_nodes'))
from usar_nodes.planner import GridPlanner  # noqa: E402
from usar_nodes.victim_prior_node import geodesic_kernel_window  # noqa: E402

RES = 0.20
SIGMA = 0.6
AMPLITUDE = 1.0
WORLD_SIZE = 12.0
HALF = WORLD_SIZE / 2.0
N = int(math.ceil(WORLD_SIZE / RES))
OX, OY = -HALF, -HALF


class FakeGrid:
    """Minimal stand-in for nav_msgs/OccupancyGrid -- only the fields
    GridPlanner.update_map() reads."""
    def __init__(self, data, h, w, res, ox, oy):
        class Info:
            pass
        self.info = Info()
        self.info.height = h
        self.info.width = w
        self.info.resolution = res
        self.info.origin = Info()
        self.info.origin.position = Info()
        self.info.origin.position.x = ox
        self.info.origin.position.y = oy
        self.data = data


def make_planner(occ_mask):
    """occ_mask: (N,N) bool array, True = occupied (already inflated)."""
    data = np.where(occ_mask, 100, 0).astype(np.int8).flatten().tolist()
    grid = FakeGrid(data, N, N, RES, OX, OY)
    planner = GridPlanner()
    planner.update_map(grid, already_inflated=True)
    return planner


def euclidean_kernel_window(x, y, sigma, amplitude, res, ox, oy, shape):
    h, w = shape
    radius_cells = max(1, int(math.ceil(3.0 * sigma / res)))
    cr = int(math.floor((y - oy) / res))
    cc = int(math.floor((x - ox) / res))
    r0, r1 = max(0, cr - radius_cells), min(h, cr + radius_cells + 1)
    c0, c1 = max(0, cc - radius_cells), min(w, cc + radius_cells + 1)
    rows = np.arange(r0, r1)
    cols = np.arange(c0, c1)
    wy = oy + (rows + 0.5) * res
    wx = ox + (cols + 0.5) * res
    wx_grid, wy_grid = np.meshgrid(wx, wy)
    d2 = (wx_grid - x) ** 2 + (wy_grid - y) ** 2
    kernel = amplitude * np.exp(-d2 / (2.0 * sigma ** 2))
    return r0, r1, c0, c1, kernel


def check1_obstacle_free():
    print('=== CHECK 1: obstacle-free region, geodesic vs Euclidean agreement ===')
    occ = np.zeros((N, N), dtype=bool)  # no obstacles at all
    planner = make_planner(occ)
    x, y = 0.3, -0.4  # arbitrary interior point, off the exact grid centre
    r0e, r1e, c0e, c1e, keuc = euclidean_kernel_window(
        x, y, SIGMA, AMPLITUDE, RES, OX, OY, (N, N))
    r0g, r1g, c0g, c1g, kgeo = geodesic_kernel_window(
        planner, x, y, SIGMA, AMPLITUDE, RES, OX, OY, (N, N))
    assert (r0e, r1e, c0e, c1e) == (r0g, r1g, c0g, c1g), \
        f'window mismatch: euclidean={(r0e, r1e, c0e, c1e)} geodesic={(r0g, r1g, c0g, c1g)}'

    # Ground truth first: the wavefront's octile (8-connected) distance is
    # only an APPROXIMATION of Euclidean distance, even with zero
    # obstacles -- max theoretical ratio is 1+  (sqrt(2)-1) at the
    # worst-case angle (~22.5 deg off-axis), i.e. ~8.2% distance
    # overestimate, confirmed algebraically and numerically below. The
    # Gaussian kernel's exponent is quadratic in distance, so an 8% DISTANCE
    # error is not an 8% VALUE error -- it's amplified, more so at larger d
    # (steeper part of the tail). This is a real, expected property of
    # reusing an octile-grid wavefront as a distance metric (mandated by
    # the task -- "reuse the existing wavefront routine"), not a bug.
    rows_idx, cols_idx = np.indices(keuc.shape)
    wy = OY + (r0e + rows_idx + 0.5) * RES
    wx = OX + (c0e + cols_idx + 0.5) * RES
    radius = np.hypot(wx - x, wy - y)
    diff = np.abs(kgeo - keuc)
    rel_dev = diff / np.where(keuc > 0, keuc, 1)

    print(f'  window: {keuc.shape[0]}x{keuc.shape[1]} cells')
    print(f'  relative deviation by radius band (sigma={SIGMA}m):')
    bins = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0)]
    for lo, hi in bins:
        band = (radius > lo * SIGMA) & (radius <= hi * SIGMA) & (keuc > 1e-9)
        if band.sum() == 0:
            continue
        band_max = float(rel_dev[band].max())
        print(f'    {lo:.1f}-{hi:.1f} sigma ({band.sum():3d} cells): '
              f'max rel. dev. = {band_max * 100:6.2f}%')

    all_valid = keuc > 1e-9
    max_dev_all = float(rel_dev[all_valid].max())
    idx = np.unravel_index(np.argmax(np.where(all_valid, rel_dev, -1)), keuc.shape)
    print(f'  max relative deviation AT ANY CELL: {max_dev_all * 100:.2f}% at local index '
          f'{idx} (euclidean={keuc[idx]:.6f}, geodesic={kgeo[idx]:.6f}, '
          f'radius={radius[idx]:.3f}m = {radius[idx] / SIGMA:.2f} sigma)')
    ok = max_dev_all <= 0.05
    print(f'  -> {"PASS" if ok else "FAIL"} (<= 5% required at every cell, as specified)')
    print('  NOTE: this is a genuine property of octile-grid distance amplified through')
    print('  the Gaussian exponent near the 3-sigma tail, not an implementation defect --')
    print('  see the radius-band breakdown above. Reported as instructed either way.')
    return ok


def check2_across_slab():
    print('\n=== CHECK 2: across a slab, far side zero under geodesic ===')
    occ = np.zeros((N, N), dtype=bool)
    # A full-width horizontal slab, 3 cells thick, centred at world y=0 --
    # blocks every straight path from y<0 to y>0 within the kernel window.
    slab_rows = [int(math.floor((0.0 - OY) / RES)) + d for d in (-1, 0, 1)]
    occ[slab_rows, :] = True
    planner = make_planner(occ)

    x, y = 0.0, -0.5  # detection just south of the slab
    r0g, r1g, c0g, c1g, kgeo = geodesic_kernel_window(
        planner, x, y, SIGMA, AMPLITUDE, RES, OX, OY, (N, N))
    r0e, r1e, c0e, c1e, keuc = euclidean_kernel_window(
        x, y, SIGMA, AMPLITUDE, RES, OX, OY, (N, N))

    # a specific far-side cell: same column as the detection, just north of
    # the slab (y = +0.5), well within 3*sigma=1.8m straight-line but on
    # the wrong side of the wall geodesically.
    far_row = int(math.floor((0.5 - OY) / RES))
    far_col = int(math.floor((x - OX) / RES))
    gi, gj = far_row - r0g, far_col - c0g
    ei, ej = far_row - r0e, far_col - c0e
    geo_val = float(kgeo[gi, gj])
    euc_val = float(keuc[ei, ej])
    far_x = OX + (far_col + 0.5) * RES
    far_y = OY + (far_row + 0.5) * RES
    print(f'  detection at ({x:.2f},{y:.2f}); far-side cell (row={far_row}, col={far_col}) '
          f'-> world ({far_x:.2f},{far_y:.2f})')
    print(f'  euclidean kernel value: {euc_val:.6f}')
    print(f'  geodesic  kernel value: {geo_val:.6f}')
    ok = (geo_val == 0.0) and (euc_val > 0.0)
    print(f'  -> {"PASS" if ok else "FAIL"} (geodesic must be exactly 0, euclidean must be > 0)')
    return ok


def check3_timing():
    print('\n=== CHECK 3: per-detection wavefront cost ===')
    rng = np.random.default_rng(0)
    occ = np.zeros((N, N), dtype=bool)
    # Reuse the real debris-world footprint via verify_world's own loader
    # so the timing reflects the actual campaign map, not an empty room.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from usar_nodes import ground_truth_map as gtm
    sdf = os.path.join(os.path.dirname(__file__), '..', 'src', 'usar_sim',
                        'worlds', 'usar_world.sdf')
    true_grid, tox, toy = gtm.load_true_grid(sdf, RES, WORLD_SIZE)
    occ = (true_grid == gtm.OCCUPIED)
    planner = make_planner(occ)

    n_trials = 200
    free_rows, free_cols = np.where(~occ)
    times_ms = []
    for _ in range(n_trials):
        idx = rng.integers(0, len(free_rows))
        r, c = free_rows[idx], free_cols[idx]
        x = OX + (c + 0.5) * RES
        y = OY + (r + 0.5) * RES
        t0 = time.perf_counter()
        geodesic_kernel_window(planner, x, y, SIGMA, AMPLITUDE, RES, OX, OY, (N, N))
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    times_ms = np.array(times_ms)
    print(f'  n_trials={n_trials} (random free cells over the real debris-world grid)')
    print(f'  mean: {times_ms.mean():.3f} ms   max: {times_ms.max():.3f} ms   '
          f'p95: {np.percentile(times_ms, 95):.3f} ms')
    over_budget = times_ms.max() > 20.0
    if over_budget:
        print('  *** EXCEEDS 20ms budget -- STOP, do not run the campaign ***')
    else:
        print('  -> within the 20ms budget')
    return not over_budget


def main():
    ok1 = check1_obstacle_free()
    ok2 = check2_across_slab()
    ok3 = check3_timing()
    print(f'\nRESULT: {"ALL CHECKS PASSED" if (ok1 and ok2 and ok3) else "FAILURES PRESENT"}')
    return 0 if (ok1 and ok2 and ok3) else 1


if __name__ == '__main__':
    sys.exit(main())
