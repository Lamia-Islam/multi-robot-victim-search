"""Frontier detection against a merged nav_msgs/OccupancyGrid (world frame).

Plain importable module, no ROS node here -- frontier_detector_node uses it
to publish /frontier_markers for RViz, and coordinator_node imports this same
module directly to get the identical frontier list in-process. No custom
message package: the only ROS-facing output of frontier detection is a
MarkerArray for visualization; the coordinator never subscribes to it.
"""
import math
from dataclasses import dataclass, field
from typing import List

import numpy as np
from scipy import ndimage

OCCUPIED = 100
FREE = 0
UNKNOWN = -1

_FOUR_CONN = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])


@dataclass
class FrontierCluster:
    centroid_x: float
    centroid_y: float
    # goal_x/goal_y is what a robot should actually be sent to -- centroid_x/y
    # sits on the FREE side of the boundary (already-sensed space), so
    # driving to the centroid reveals nothing. goal_x/y is the centroid
    # pushed past the boundary into UNKNOWN space. Callers that need the
    # frontier's own identity (matching across replan cycles, redundancy
    # overlap) should use centroid_x/y; callers that need somewhere to
    # actually drive (PathCost, goal dispatch) should use goal_x/y.
    goal_x: float
    goal_y: float
    cell_count: int
    info_gain: int
    push_failed: bool = False  # True: no free/unknown cell found along the
    # normal, goal_x/y fell back to the centroid -- caller should treat this
    # frontier as low priority (it will look "reached" without exploring
    # anything new, same failure mode this field exists to flag).
    cells_rc: List[tuple] = field(default_factory=list, repr=False)
    # The actual set of UNKNOWN (row, col) cells the ray-cast saw -- this
    # frontier's info-gain "footprint". Task 2: Redundancy(f) is defined as
    # overlap_cells / info_gain_cells against frontiers already assigned
    # this cycle, which needs the real cell set, not just its size.
    info_gain_cells: frozenset = field(default_factory=frozenset, repr=False)


def _to_array(grid):
    return np.array(grid.data, dtype=np.int8).reshape(grid.info.height, grid.info.width)


def _frontier_mask(a: np.ndarray) -> np.ndarray:
    """FREE cells 4-connected-adjacent to an UNKNOWN cell.

    4-connectivity only: diagonal adjacency would flag frontiers across a
    corner gap too narrow for the robot footprint to actually pass through.
    """
    free = a == FREE
    unknown = a == UNKNOWN
    # pad with False so off-grid neighbors never count as unknown
    up_ = np.pad(unknown, 1, constant_values=False)
    neighbor_unknown = (
        up_[0:-2, 1:-1] | up_[2:, 1:-1] | up_[1:-1, 0:-2] | up_[1:-1, 2:]
    )
    return free & neighbor_unknown


def _cluster(mask: np.ndarray, min_cells: int):
    labeled, n = ndimage.label(mask, structure=_FOUR_CONN)
    clusters = []
    # Look only inside each label's bounding box. Scanning the whole grid once
    # per label was the single largest cost of a replan cycle.
    for label, box in enumerate(ndimage.find_objects(labeled), start=1):
        cells = np.argwhere(labeled[box] == label)
        if len(cells) < min_cells:
            continue
        clusters.append(cells + [box[0].start, box[1].start])
    return clusters


def _ray_cast_info_gain(a: np.ndarray, origin_x, origin_y, res,
                         cx_world, cy_world, radius_m, n_rays):
    """Count unique UNKNOWN cells visible from (cx_world, cy_world) within
    radius_m, blocked by OCCUPIED cells (real raycasting, not a disc scan --
    a disc counts unknown cells behind walls and overvalues frontiers that
    sit next to obstacles)."""
    h, w = a.shape
    seen = set()
    n_steps = max(1, int(radius_m / res))
    for i in range(n_rays):
        theta = 2.0 * math.pi * i / n_rays
        dx, dy = math.cos(theta), math.sin(theta)
        last_rc = None
        for s in range(1, n_steps + 1):
            wx = cx_world + dx * s * res
            wy = cy_world + dy * s * res
            col = int(math.floor((wx - origin_x) / res))
            row = int(math.floor((wy - origin_y) / res))
            if not (0 <= row < h and 0 <= col < w):
                break
            if (row, col) == last_rc:
                continue
            last_rc = (row, col)
            v = a[row, col]
            if v == OCCUPIED:
                break
            if v == UNKNOWN:
                seen.add((row, col))
            # FREE: keep going: it doesn't block the ray or add info gain
    return seen


def _outward_normal(a: np.ndarray, cells_rc):
    """Average direction from the cluster's free cells toward their
    adjacent UNKNOWN cells -- i.e. which way is "into the unexplored"."""
    h, w = a.shape
    dx_sum = dy_sum = 0.0
    for (r, c) in cells_rc:
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and a[nr, nc] == UNKNOWN:
                dy_sum += dr
                dx_sum += dc
    norm = math.hypot(dx_sum, dy_sum)
    if norm < 1e-9:
        return None
    return dx_sum / norm, dy_sum / norm


def _push_goal(blocked, ox, oy, res, cx, cy, nx, ny, push_distance_m):
    """Project (cx, cy) push_distance_m along (nx, ny); if that cell is
    blocked, walk back in 0.1 m steps toward the centroid and take the
    furthest unblocked cell. Falls back to the centroid (push_failed=True)
    if even the centroid's own cell is somehow blocked, or no normal could
    be computed at all.

    `blocked` must be the ROBOT-RADIUS-INFLATED occupied mask, not the raw
    OCCUPIED cells -- checking raw occupancy here was a real bug: a push
    point can clear the actual wall cell yet still sit inside the wall's
    inflation buffer, which is exactly where frontiers cluster (they form
    right at the edge of what a robot could safely see), so most goals near
    a wall came out unreachable and every robot stalled at once.
    """
    h, w = blocked.shape

    def is_blocked(x, y):
        col = int(math.floor((x - ox) / res))
        row = int(math.floor((y - oy) / res))
        if not (0 <= row < h and 0 <= col < w):
            return True
        return bool(blocked[row, col])

    if nx is None:
        return cx, cy, True

    step = 0.1
    dist = push_distance_m
    while dist > 0.0:
        gx, gy = cx + nx * dist, cy + ny * dist
        if not is_blocked(gx, gy):
            return gx, gy, False
        dist -= step

    return cx, cy, True


def detect_frontiers(grid, min_cluster_cells: int = 16,
                      info_gain_radius_m: float = 8.0,
                      n_rays: int = 60,
                      push_distance_m: float = 1.0,
                      robot_radius_m: float = 0.15,
                      max_frontiers: int = None,
                      info_gain_cache=None,
                      cache_res_m: float = 0.20,
                      cache_max_size: int = 500,
                      stats: dict = None) -> List[FrontierCluster]:
    """max_frontiers: keep only the N largest clusters by cell count before
    any raycasting (Task 5 FIX C) -- caller can inspect stats['cap_bound'] to
    see how often this actually drops a frontier.

    info_gain_cache: an OrderedDict (caller-owned, so its invalidation policy
    lives with the caller, e.g. coordinator_node's changed-region tracking)
    mapping (round(cx/cache_res_m), round(cy/cache_res_m)) -> (info_gain_cells,
    raw_info_gain). When given, a cluster whose rounded centroid is already
    cached skips its raycast entirely (Task 5 FIX B) -- the push_failed
    priority penalty below is still applied fresh every call since it's a
    cheap, cycle-local check, not part of what's cached.
    """
    a = _to_array(grid)
    res = grid.info.resolution
    ox = grid.info.origin.position.x
    oy = grid.info.origin.position.y

    mask = _frontier_mask(a)
    clusters = _cluster(mask, min_cluster_cells)

    n_before_cap = len(clusters)
    if max_frontiers is not None and n_before_cap > max_frontiers:
        clusters = sorted(clusters, key=len, reverse=True)[:max_frontiers]
    if stats is not None:
        stats['clusters_before_cap'] = n_before_cap
        stats['clusters_after_cap'] = len(clusters)
        stats['cap_bound'] = n_before_cap > len(clusters)

    # Inflated once here, for goal push-back only -- frontier detection
    # itself must stay on the raw FREE/UNKNOWN classification.
    radius_cells = max(1, int(math.ceil(robot_radius_m / res)))
    yy, xx = np.ogrid[-radius_cells:radius_cells + 1, -radius_cells:radius_cells + 1]
    disk = (xx * xx + yy * yy) <= radius_cells * radius_cells
    blocked = ndimage.binary_dilation(a == OCCUPIED, structure=disk)

    out = []
    for cells in clusters:
        mean_row, mean_col = cells.mean(axis=0)
        cx = ox + (mean_col + 0.5) * res
        cy = oy + (mean_row + 0.5) * res
        cells_rc = [tuple(c) for c in cells]

        normal = _outward_normal(a, cells_rc)
        nx, ny = normal if normal is not None else (None, None)
        gx, gy, push_failed = _push_goal(blocked, ox, oy, res, cx, cy, nx, ny, push_distance_m)

        if info_gain_cache is not None:
            cache_key = (round(cx / cache_res_m), round(cy / cache_res_m))
            cached = info_gain_cache.get(cache_key)
            if cached is not None:
                info_gain_cells, raw_info_gain = cached
                info_gain_cache.move_to_end(cache_key)
                if stats is not None:
                    stats['cache_hits'] = stats.get('cache_hits', 0) + 1
            else:
                info_gain_cells = _ray_cast_info_gain(a, ox, oy, res, cx, cy,
                                                       info_gain_radius_m, n_rays)
                raw_info_gain = len(info_gain_cells)
                info_gain_cache[cache_key] = (info_gain_cells, raw_info_gain)
                info_gain_cache.move_to_end(cache_key)
                if len(info_gain_cache) > cache_max_size:
                    info_gain_cache.popitem(last=False)
                if stats is not None:
                    stats['cache_misses'] = stats.get('cache_misses', 0) + 1
        else:
            info_gain_cells = _ray_cast_info_gain(a, ox, oy, res, cx, cy,
                                                   info_gain_radius_m, n_rays)
            raw_info_gain = len(info_gain_cells)

        info_gain = raw_info_gain
        if push_failed:
            info_gain = max(1, info_gain // 10)  # low priority, not zeroed out

        out.append(FrontierCluster(
            centroid_x=cx, centroid_y=cy, goal_x=gx, goal_y=gy,
            cell_count=len(cells), info_gain=info_gain, push_failed=push_failed,
            cells_rc=cells_rc, info_gain_cells=frozenset(info_gain_cells),
        ))
    return out
