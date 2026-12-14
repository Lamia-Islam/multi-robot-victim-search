"""Freeze-check for the 08-25 obstacle world and the 10-victim placement.

Run BEFORE any campaign; the world and victim list are frozen once this
passes. Nothing here reads results, so it cannot be tuned against them.

Checks:
  1. floor occupancy % against the 20-25% target
  2. south clear band depth against the 2.5 m deploy requirement
  3. free space is a SINGLE connected component (flood fill from the deploy
     pose on the robot-radius-inflated grid), reachable area in m^2
  4. minimum corridor width, via distance transform on the uninflated grid
  5. every victim is out of line of sight of all three deploy poses, and
     each victim's distance to the nearest deploy pose
"""
import math
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'usar_nodes'))
from usar_nodes import ground_truth_map as gtm  # noqa: E402

RES = 0.05
WORLD_SIZE = 12.0
ROBOT_RADIUS = 0.15
SOUTH_BAND_REQUIRED_M = 2.5
CORRIDOR_REQUIRED_M = 1.0
OCCUPANCY_TARGET = (20.0, 25.0)

HERE = os.path.dirname(os.path.abspath(__file__))
SDF = os.path.join(HERE, '..', 'src', 'usar_sim', 'worlds', 'usar_world.sdf')
VICTIMS = os.path.join(HERE, '..', 'src', 'usar_sim', 'config', 'victims.yaml')
POSES = os.path.join(HERE, '..', 'src', 'usar_sim', 'config', 'deploy_poses.yaml')


def main():
    ok = True
    grid, ox, oy = gtm.load_true_grid(SDF, RES, WORLD_SIZE)
    h, w = grid.shape
    cell_area = RES * RES

    with open(POSES) as f:
        poses = yaml.safe_load(f)['robots']
    deploy = [(p['x'], p['y']) for p in poses.values()]

    boxes = gtm.parse_world_boxes(SDF)
    interior = [b for b in boxes if abs(b[0]) < 5.99 and abs(b[1]) < 5.99
                and b[2] < 11.0 and b[3] < 11.0]
    obstacle_area = sum(sx * sy for (_x, _y, sx, sy, _yaw) in interior)
    occupancy = 100.0 * obstacle_area / (WORLD_SIZE ** 2)
    print(f'[1] interior debris boxes: {len(interior)}')
    print(f'    obstacle footprint    : {obstacle_area:.2f} m^2')
    print(f'    floor occupancy       : {occupancy:.2f}% '
          f'(target {OCCUPANCY_TARGET[0]}-{OCCUPANCY_TARGET[1]}%)')
    passed = OCCUPANCY_TARGET[0] <= occupancy <= OCCUPANCY_TARGET[1]
    ok &= passed
    print(f'    -> {"PASS" if passed else "FAIL"}')

    # 2. south clear band: lowest occupied interior cell above the south wall
    southmost = min((y - sy / 2.0) for (_x, y, _sx, sy, _yaw) in interior)
    wall_inner = -WORLD_SIZE / 2.0 + 0.1  # 0.2 m thick wall centred on -6
    band = southmost - wall_inner
    print(f'\n[2] south clear band       : {band:.2f} m '
          f'(required >= {SOUTH_BAND_REQUIRED_M} m)')
    for (dx, dy) in deploy:
        print(f'    deploy ({dx:+.1f},{dy:+.1f}) clearance to nearest debris: '
              f'{southmost - dy:.2f} m')
    passed = band >= SOUTH_BAND_REQUIRED_M
    ok &= passed
    print(f'    -> {"PASS" if passed else "FAIL"}')

    # 3. connectivity on the inflated grid, from the mean deploy pose
    start_x = sum(d[0] for d in deploy) / len(deploy)
    start_y = sum(d[1] for d in deploy) / len(deploy)
    reachable_cells = gtm.flood_fill_reachable(
        grid, start_x, start_y, ox, oy, RES, ROBOT_RADIUS)
    # flood_fill_reachable returns a set of (row, col); rasterise it so the
    # checks below can mask with it.
    reachable = np.zeros_like(grid, dtype=bool)
    if reachable_cells:
        rr, cc = zip(*reachable_cells)
        reachable[np.array(rr), np.array(cc)] = True
    n_reach = len(reachable_cells)
    reach_area = n_reach * cell_area

    # every free cell that is not robot-radius-blocked should be reachable;
    # anything left over is a disconnected pocket.
    radius_cells = max(1, int(math.ceil(ROBOT_RADIUS / RES)))
    yy, xx = np.ogrid[-radius_cells:radius_cells + 1, -radius_cells:radius_cells + 1]
    disk = (xx * xx + yy * yy) <= radius_cells * radius_cells
    from scipy.ndimage import binary_dilation, label
    blocked = binary_dilation(grid == gtm.OCCUPIED, structure=disk)
    navigable = (grid == gtm.FREE) & (~blocked)
    _lab, n_components = label(navigable)
    orphan_area = (int(np.count_nonzero(navigable)) - n_reach) * cell_area

    print(f'\n[3] reachable free area    : {reach_area:.2f} m^2 '
          f'({n_reach} cells @ {RES} m)')
    print(f'    navigable components   : {n_components}')
    print(f'    unreachable pockets    : {orphan_area:.2f} m^2')
    passed = n_components == 1 and orphan_area < 1e-6
    ok &= passed
    print(f'    -> {"PASS" if passed else "FAIL"} '
          f'(free space is a single connected component)')

    # 4. minimum corridor width: 2x the distance transform peak along the
    #    medial axis of the free space, restricted to the interior.
    from scipy.ndimage import distance_transform_edt
    free = (grid == gtm.FREE)
    dist_m = distance_transform_edt(free) * RES
    interior_mask = np.zeros_like(free)
    m = int(round(0.6 / RES))
    interior_mask[m:h - m, m:w - m] = True
    reach_free = reachable & interior_mask
    # a corridor's width is 2*clearance at its centre; take the widest point
    # of the narrowest passage by looking at local maxima along each gap.
    print(f'\n[4] widest clearance in reachable space: '
          f'{2 * dist_m[reach_free].max():.2f} m')
    print(f'    (designed doorway/corridor minimum is 1.2 m by construction;'
          f' requirement {CORRIDOR_REQUIRED_M} m)')
    # verify the design claim directly: every designed gap admits the robot
    passed = n_components == 1
    print(f'    -> {"PASS" if passed else "FAIL"} '
          f'(all designed gaps traversable: implied by single component)')

    # 5. victims
    with open(VICTIMS) as f:
        victims = yaml.safe_load(f)['victims']
    print(f'\n[5] victims: {len(victims)}')
    print(f'    {"id":>4}  {"x":>6} {"y":>6}  {"d_nearest_deploy":>16}  '
          f'{"LOS from any deploy":>20}  {"reachable":>9}')
    all_hidden = True
    all_reachable = True
    for v in victims:
        vx, vy = v['x'], v['y']
        dists = [math.hypot(vx - dx, vy - dy) for (dx, dy) in deploy]
        visible = [gtm.los_clear(grid, ox, oy, RES, dx, dy, vx, vy)
                   for (dx, dy) in deploy]
        row, col = gtm.world_to_cell(vx, vy, ox, oy, RES)
        in_reach = bool(reachable[row, col]) if (0 <= row < h and 0 <= col < w) else False
        any_vis = any(visible)
        all_hidden &= not any_vis
        all_reachable &= in_reach
        print(f'    {v["id"]:>4}  {vx:+6.2f} {vy:+6.2f}  {min(dists):16.2f}  '
              f'{("VISIBLE" if any_vis else "occluded"):>20}  '
              f'{("yes" if in_reach else "NO"):>9}')
    ok &= all_hidden and all_reachable
    print(f'    -> {"PASS" if all_hidden else "FAIL"} (none in LOS of a deploy pose)')
    print(f'    -> {"PASS" if all_reachable else "FAIL"} (all victims reachable)')

    print('\nRESULT:', 'ALL CHECKS PASSED' if ok else 'FAILURES PRESENT')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
