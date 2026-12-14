"""Ground-truth occupancy grid, built once from the world SDF's static box
geometry (walls today; future denser worlds are still "boxes with a pose",
following the plan to vary obstacle density within one base world).

Plain importable module, no ROS node -- same pattern as frontier.py. Used
by victim_sensor_node (line-of-sight ray-casting against the TRUE map, not
the noisy SLAM-built /map) and, later, Task 4's coverage denominator and
Task 6's ingress precision/recall, all of which need the same "what is
actually there" answer that no single robot's sensor can give directly.

Only <collision><box> geometry with a <pose> is read. Visual-only markers
(victims) and the ground_plane (floor, not an obstacle) are skipped
automatically since they either have no <collision> or aren't a box.
"""
import math
import xml.etree.ElementTree as ET

import numpy as np

OCCUPIED = 100
FREE = 0
UNKNOWN = -1


def _parse_pose(pose_text):
    vals = [float(v) for v in pose_text.split()]
    while len(vals) < 6:
        vals.append(0.0)
    x, y, z, roll, pitch, yaw = vals[:6]
    return x, y, yaw


def parse_world_boxes(sdf_path):
    """Returns a list of (cx, cy, size_x, size_y, yaw) for every model with a
    box collision. z / roll / pitch / size_z are ignored -- this is a 2D
    footprint, matching what a horizontally-scanning lidar or the victim
    sensor's line-of-sight check actually cares about."""
    tree = ET.parse(sdf_path)
    root = tree.getroot()
    boxes = []
    for model in root.iter('model'):
        if model.get('name') == 'ground_plane':
            continue
        model_pose_el = model.find('pose')
        mx, my, myaw = _parse_pose(model_pose_el.text) if model_pose_el is not None else (0.0, 0.0, 0.0)
        for link in model.findall('link'):
            for collision in link.findall('collision'):
                box = collision.find('geometry/box/size')
                if box is None:
                    continue
                sx, sy, _sz = [float(v) for v in box.text.split()]
                link_pose_el = link.find('pose')
                lx, ly, lyaw = _parse_pose(link_pose_el.text) if link_pose_el is not None else (0.0, 0.0, 0.0)
                # link pose is relative to the model pose; compose them.
                cth, sth = math.cos(myaw), math.sin(myaw)
                wx = mx + cth * lx - sth * ly
                wy = my + sth * lx + cth * ly
                boxes.append((wx, wy, sx, sy, myaw + lyaw))
    return boxes


def build_true_grid(boxes, resolution, world_size):
    """Rasterize the box list into an OccupancyGrid-convention array
    (FREE=0 / OCCUPIED=100), centered on the origin, world_size x world_size
    meters. Returns (grid, origin_x, origin_y)."""
    half = world_size / 2.0
    n = max(1, int(math.ceil(world_size / resolution)))
    grid = np.full((n, n), FREE, dtype=np.int8)
    ox, oy = -half, -half

    cols = np.arange(n)
    rows = np.arange(n)
    wx = ox + (cols + 0.5) * resolution
    wy = oy + (rows + 0.5) * resolution
    wx_grid, wy_grid = np.meshgrid(wx, wy)  # (n, n)

    for (cx, cy, sx, sy, yaw) in boxes:
        cth, sth = math.cos(-yaw), math.sin(-yaw)
        dx = wx_grid - cx
        dy = wy_grid - cy
        # rotate world-frame offsets into the box's own frame
        lx = cth * dx - sth * dy
        ly = sth * dx + cth * dy
        inside = (np.abs(lx) <= sx / 2.0) & (np.abs(ly) <= sy / 2.0)
        grid[inside] = OCCUPIED

    return grid, ox, oy


def load_true_grid(sdf_path, resolution, world_size):
    boxes = parse_world_boxes(sdf_path)
    return build_true_grid(boxes, resolution, world_size)


def world_to_cell(x, y, ox, oy, res):
    col = int(math.floor((x - ox) / res))
    row = int(math.floor((y - oy) / res))
    return row, col


def flood_fill_reachable(grid, start_x, start_y, ox, oy, res, robot_radius_m):
    """BFS from (start_x, start_y) over robot-radius-inflated FREE space on
    the TRUE grid. Task 4a's coverage denominator: what a robot could
    *actually* reach, not the raw free-cell count (which includes cells
    behind walls no path leads to, and would let coverage_pct exceed the
    true ceiling on a room with disconnected pockets)."""
    from collections import deque

    from scipy.ndimage import binary_dilation

    radius_cells = max(1, int(math.ceil(robot_radius_m / res)))
    yy, xx = np.ogrid[-radius_cells:radius_cells + 1, -radius_cells:radius_cells + 1]
    disk = (xx * xx + yy * yy) <= radius_cells * radius_cells
    blocked = binary_dilation(grid == OCCUPIED, structure=disk)

    h, w = grid.shape
    sr, sc = world_to_cell(start_x, start_y, ox, oy, res)
    if not (0 <= sr < h and 0 <= sc < w) or blocked[sr, sc]:
        return set()

    visited = {(sr, sc)}
    dq = deque([(sr, sc)])
    while dq:
        r, c = dq.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in visited and not blocked[nr, nc]:
                visited.add((nr, nc))
                dq.append((nr, nc))
    return visited


def los_clear(grid, ox, oy, res, x0, y0, x1, y1):
    """True if a straight ray from (x0,y0) to (x1,y1) crosses no OCCUPIED
    cell. Steps at the grid resolution, same ray-march pattern used for
    info-gain in frontier.py -- deliberately not a Bresenham line, so a
    diagonal ray can't "skip through" a cell corner an axis-aligned line
    would have caught."""
    h, w = grid.shape
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-9:
        return True
    n_steps = max(1, int(math.ceil(dist / res)))
    dx, dy = (x1 - x0) / n_steps, (y1 - y0) / n_steps
    last_rc = None
    for s in range(1, n_steps):  # exclude s=0 (sensor's own cell) and the
        # final step (the victim's own cell) -- neither should be able to
        # self-block the ray.
        wx, wy = x0 + dx * s, y0 + dy * s
        row, col = world_to_cell(wx, wy, ox, oy, res)
        if not (0 <= row < h and 0 <= col < w):
            continue
        if (row, col) == last_rc:
            continue
        last_rc = (row, col)
        if grid[row, col] == OCCUPIED:
            return False
    return True
