"""Numba versions of the hot loops, checked cell-for-cell against the
originals in tests/test_fastsim.py. They change speed, not behaviour."""
import heapq
import math

import numpy as np
from numba import njit

_SQ2 = math.sqrt(2.0)


@njit(cache=True)
def _info_gain(a, ox, oy, res, cx, cy, radius, n_rays):
    h, w = a.shape
    seen = np.zeros((h, w), np.bool_)
    n_steps = max(1, int(radius / res))
    for i in range(n_rays):
        th = 2.0 * math.pi * i / n_rays
        dx, dy = math.cos(th), math.sin(th)
        for s in range(1, n_steps + 1):
            c = int(math.floor((cx + dx * s * res - ox) / res))
            r = int(math.floor((cy + dy * s * res - oy) / res))
            if not (0 <= r < h and 0 <= c < w) or a[r, c] == 100:
                break
            if a[r, c] == -1:
                seen[r, c] = True
    return seen


def ray_cast_info_gain(a, ox, oy, res, cx, cy, radius_m, n_rays):
    rows, cols = np.nonzero(_info_gain(a, ox, oy, res, cx, cy, radius_m, n_rays))
    return set(zip(rows.tolist(), cols.tolist()))


@njit(cache=True)
def dijkstra(blocked, unknown, sr, sc, escape, res, max_dist, unknown_mult, escape_mult):
    h, w = blocked.shape
    dist = np.full((h, w), np.inf)
    done = np.zeros((h, w), np.bool_)
    dist[sr, sc] = 0.0
    heap = [(0.0, sr, sc)]
    while heap:
        g, r, c = heapq.heappop(heap)
        if g > max_dist:
            break
        if done[r, c]:
            continue
        done[r, c] = True
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if (dr == 0 and dc == 0) or not (0 <= nr < h and 0 <= nc < w) or done[nr, nc]:
                    continue
                cost = (_SQ2 if dr != 0 and dc != 0 else 1.0) * res
                if blocked[nr, nc]:
                    if not (escape and r == sr and c == sc):
                        continue
                    cost *= escape_mult
                elif unknown[nr, nc]:
                    cost *= unknown_mult
                if g + cost < dist[nr, nc]:
                    dist[nr, nc] = g + cost
                    heapq.heappush(heap, (g + cost, nr, nc))
    return dist


@njit(cache=True)
def lidar(truth, ox, oy, res, x, y, yaw, others, noise, passes, hits,
          n_beams, r_sensor, r_map):
    """One 360-degree scan into Karto-style pass/hit counters.

    Matches slam_toolbox: a return past r_map only clears cells up to r_map,
    a beam with no return inside r_sensor is discarded entirely.
    `others` are teammates, seen as 3.5 cm lidar housings at the same height.
    """
    h, w = truth.shape
    step = res * 0.5
    n = int(r_sensor / step)
    for b in range(n_beams):
        th = yaw - math.pi + 2.0 * math.pi * b / n_beams
        dx, dy = math.cos(th), math.sin(th)
        rng = np.inf
        for s in range(1, n + 1):
            c = int(math.floor((x + dx * s * step - ox) / res))
            r = int(math.floor((y + dy * s * step - oy) / res))
            if not (0 <= r < h and 0 <= c < w) or truth[r, c] == 100:
                rng = s * step
                break
        for k in range(others.shape[0]):
            px, py = others[k, 0] - x, others[k, 1] - y
            along = px * dx + py * dy
            perp2 = px * px + py * py - along * along
            if along > 0 and perp2 < 0.035 ** 2 and along - 0.035 < rng:
                rng = along - 0.035
        if rng >= r_sensor:
            continue
        hit = rng < r_map
        rng = min(rng + noise[b], r_map)
        lr = lc = -1
        for s in range(0, int(rng / step) + 1):
            c = int(math.floor((x + dx * s * step - ox) / res))
            r = int(math.floor((y + dy * s * step - oy) / res))
            if not (0 <= r < h and 0 <= c < w):
                break
            if r != lr or c != lc:
                passes[r, c] += 1
                lr, lc = r, c
        if hit and lr >= 0:
            hits[lr, lc] += 1


def patch():
    """Swap the fast loops into the already-imported node modules."""
    from usar_nodes import frontier, planner

    def wavefront(self, start_world, max_dist=None, blocked_start_search_radius_m=None,
                  unknown_cost_mult=planner.UNKNOWN_COST_MULT):
        if self._blocked is None:
            return None
        r, c = self._world_to_cell(*start_world)
        if not (0 <= r < self._h and 0 <= c < self._w):
            return np.full((self._h, self._w), math.inf)
        radius = blocked_start_search_radius_m
        if radius is None:
            radius = planner.BLOCKED_START_SEARCH_RADIUS_M
        r, c, esc = self._resolve_blocked_start(r, c, radius)
        return dijkstra(self._blocked, self._unknown, r, c, esc is not None, self._res,
                        math.inf if max_dist is None else max_dist,
                        unknown_cost_mult, planner.BLOCKED_ESCAPE_COST_MULT)

    frontier._ray_cast_info_gain = ray_cast_info_gain
    planner.GridPlanner.wavefront = wavefront
