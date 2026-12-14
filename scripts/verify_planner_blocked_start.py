#!/usr/bin/env python3
"""Unit tests for GridPlanner's blocked-start-cell recovery in planner.py
(wavefront() + plan()/A*, both driven by the shared _resolve_blocked_start()).

Isolated, no Gazebo, no rclpy.init() -- nav_msgs/OccupancyGrid is a plain
message class, and GridPlanner itself has no ROS dependency (see its module
docstring), so this only needs the message type for a duck-typed grid.

Three cases, matching the fix's three-way recovery order:
  1. A free cell exists within BLOCKED_START_SEARCH_RADIUS_M (1.0 m) ->
     wavefront/A* recover via that cell, most of the grid stays reachable.
  2. No free cell within 1.0 m, but tunneling exactly one blocked step from
     the start reaches free space just past the search radius -> recovers.
  3. Genuinely enclosed (blocked well beyond 1.0 m in every direction) ->
     all-unreachable / no path, logged loudly, not silently.
"""
import logging
import os
import sys

import numpy as np
from nav_msgs.msg import OccupancyGrid

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'usar_nodes'))

from usar_nodes.planner import GridPlanner  # noqa: E402

OCCUPIED, FREE, UNKNOWN = 100, 0, -1

logging.basicConfig(level=logging.WARNING)


def make_grid(arr, res, ox=0.0, oy=0.0):
    h, w = arr.shape
    msg = OccupancyGrid()
    msg.info.height = h
    msg.info.width = w
    msg.info.resolution = res
    msg.info.origin.position.x = ox
    msg.info.origin.position.y = oy
    msg.data = arr.flatten().astype(np.int8).tolist()
    return msg


def world_of(planner, row, col):
    return planner._cell_to_world(row, col)


def check(label, cond):
    status = 'PASS' if cond else 'FAIL'
    print(f'  [{status}] {label}')
    assert cond, label


print('=== TEST 1: free cell within 1.0m -> recovers, most of grid reachable ===')
# 21x21 @ 0.1m (2.1x2.1m). Start at center (10,10), boxed in by a 3x3
# occupied blob, but free space begins immediately outside that blob --
# well within the 1.0m search radius.
res = 0.1
a = np.full((21, 21), FREE, dtype=np.int8)
a[9:12, 9:12] = OCCUPIED  # 3x3 blob centered on the start cell
grid = make_grid(a, res)
p = GridPlanner(robot_radius_m=0.0)
p.update_map(grid, already_inflated=True)
start_world = world_of(p, 10, 10)
dist = p.wavefront(start_world)
reachable = int(np.isfinite(dist).sum())
check(f'most of the grid is reachable ({reachable}/{21*21} cells, not just the seed)',
      reachable > 100)
far_world = world_of(p, 1, 1)  # a corner, well outside the blob
check('a far corner cell is reachable',
      p.cost_at(dist, far_world) < 100.0)
path, length = p.plan(start_world, far_world)
check('A* also recovers and finds a path to the far corner',
      path is not None and length < 100.0)

print('\n=== TEST 2: no free cell within 1.0m, but one tunnel step escapes ===')
# Coarse grid (res=0.6m) so BLOCKED_START_SEARCH_RADIUS_M (1.0m) only covers
# the 8 immediate neighbors (radius_cells=2, but the 1.0m circular cutoff at
# this resolution excludes offset-2 cells like (0,2) at 1.2m). Block exactly
# the 8 immediate neighbors (so the plain nearest-free search finds nothing)
# but leave (0,+2) free -- one high-cost tunnel step through a blocked
# neighbor, then normal expansion, reaches it.
res = 0.6
a = np.full((21, 21), OCCUPIED, dtype=np.int8)  # default blocked; carve out free space
sr, sc = 10, 10
a[sr, sc] = OCCUPIED               # the start cell itself
for dr in (-1, 0, 1):
    for dc in (-1, 0, 1):
        if (dr, dc) != (0, 0):
            a[sr + dr, sc + dc] = OCCUPIED  # all 8 immediate neighbors blocked
a[sr, sc + 2] = FREE                # just past the 1.0m circular cutoff
a[sr, sc + 3] = FREE
grid = make_grid(a, res)
p = GridPlanner(robot_radius_m=0.0)
p.update_map(grid, already_inflated=True)
start_world = world_of(p, sr, sc)
nearest = p._nearest_free_cell(sr, sc)
check('plain nearest-free-within-1.0m search finds nothing (sets up the escape case)',
      nearest is None)
dist = p.wavefront(start_world)
escape_world = world_of(p, sr, sc + 2)
check('the cell just past the 1.0m boundary is reachable via the escape tunnel',
      np.isfinite(p.cost_at(dist, escape_world)))
path, length = p.plan(start_world, escape_world)
check('A* also escapes via the same tunnel and finds a path',
      path is not None)

print('\n=== TEST 3: genuinely enclosed -> all-unreachable, not a silent lie ===')
# Same coarse grid, but now blocked well beyond what one escape step could
# ever clear (a solid blocked square from -5..+5 cells, i.e. +/-3.0m at
# res=0.6m -- no free cell within 1.0m AND no free cell reachable via one
# extra tunnel hop either).
res = 0.6
a = np.full((21, 21), FREE, dtype=np.int8)
sr, sc = 10, 10
a[sr - 5:sr + 6, sc - 5:sc + 6] = OCCUPIED
grid = make_grid(a, res)
p = GridPlanner(robot_radius_m=0.0)
p.update_map(grid, already_inflated=True)
start_world = world_of(p, sr, sc)
dist = p.wavefront(start_world)
reachable = int(np.isfinite(dist).sum())
free_reachable = int((np.isfinite(dist) & (~p._blocked)).sum())
check(f'no genuinely FREE cell is reachable ({free_reachable} free cells reached, '
      f'{reachable} total incl. dead-end tunnel hops into still-blocked neighbors)',
      free_reachable == 0)
far_world = world_of(p, 0, 0)
path, length = p.plan(start_world, far_world)
check('A* correctly reports no path (not a silent wrong answer)',
      path is None and length == float('inf'))
print('  (the WARNING logged above, from both wavefront() and plan(), is expected -- '
      'this is the "log it loudly" case)')

print('\nAll blocked-start recovery tests passed.')
