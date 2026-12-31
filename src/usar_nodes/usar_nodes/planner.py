"""A* over the merged /map occupancy grid. Plain Python, no ROS dependency --
coordinator_node calls GridPlanner.plan() directly as a function call, not
an action, which is the whole point: it removes the action-server round
trip that made caching necessary under Nav2.

Obstacles are inflated by the robot radius once per map update and cached;
callers must call update_map() when a new grid arrives and can then call
plan() as many times as they like (once per (robot, frontier) pair per
cycle) against that same cached inflation.
"""
import heapq
import logging
import math

import numpy as np
from scipy.ndimage import binary_dilation

_log = logging.getLogger('usar_nodes.planner')

OCCUPIED = 100
FREE = 0
UNKNOWN = -1

# UNKNOWN is traversable (frontier goals sit AT the unknown boundary --
# blocking it outright makes every frontier unreachable) but penalized so
# A* prefers routing through known-free space when a comparable route exists.
UNKNOWN_COST_MULT = 4.0

# A blocked START cell is normal, not exceptional: inflation makes it true
# whenever a robot is within robot_radius of ANY occupied cell (confirmed
# live -- a robot's own position reads OCCUPIED in /map_inflated purely from
# 4x downsampling + dilation pulling in a nearby cell, not from being inside
# a real wall). Treating it as "no path exists anywhere" was the actual
# stagnation bug: a robot boxed in by its own inflation footprint went
# permanently idle since every frontier came back unreachable. Recovery,
# in order: (1) start the search from the nearest free cell within this
# radius instead, at distance 0 -- cheap and correct for the overwhelmingly
# common case of "just inside an inflation boundary". (2) if nothing free is
# that close, seed from the blocked start anyway and allow exactly one
# escape step through a blocked neighbor at high cost, then behave normally.
# (3) only if neither recovers anything is the robot treated as genuinely
# enclosed -- logged loudly, since that should be rare.
BLOCKED_START_SEARCH_RADIUS_M = 1.0
BLOCKED_ESCAPE_COST_MULT = 10.0

_SQRT2 = math.sqrt(2.0)
_NEIGHBORS = [
    (-1, -1, _SQRT2), (-1, 0, 1.0), (-1, 1, _SQRT2),
    (0, -1, 1.0), (0, 1, 1.0),
    (1, -1, _SQRT2), (1, 0, 1.0), (1, 1, _SQRT2),
]


class GridPlanner:

    def __init__(self, robot_radius_m: float = 0.15):
        self.robot_radius_m = robot_radius_m
        self._blocked = None       # bool array, True = impassable
        self._unknown = None       # bool array, True = unknown (cost penalty)
        self._res = None
        self._ox = None
        self._oy = None
        self._w = None
        self._h = None

    def update_map(self, grid, already_inflated: bool = True) -> None:
        """Consume a fresh nav_msgs/OccupancyGrid. Call once per new map
        message, not once per plan()/wavefront() query.

        already_inflated=True (the default) means `grid` is /map_inflated
        from map_merge_node -- OCCUPIED cells are already robot-radius
        dilated, so this just reads the array directly with no further
        dilation. Pass already_inflated=False only for a raw /map (mainly
        useful in tests) to inflate locally as a fallback.
        """
        h, w = grid.info.height, grid.info.width
        a = np.array(grid.data, dtype=np.int8).reshape(h, w)
        self._res = grid.info.resolution
        self._ox = grid.info.origin.position.x
        self._oy = grid.info.origin.position.y
        self._w, self._h = w, h

        occupied = a == OCCUPIED
        if already_inflated:
            self._blocked = occupied
        else:
            radius_cells = max(1, int(math.ceil(self.robot_radius_m / self._res)))
            yy, xx = np.ogrid[-radius_cells:radius_cells + 1, -radius_cells:radius_cells + 1]
            disk = (xx * xx + yy * yy) <= radius_cells * radius_cells
            self._blocked = binary_dilation(occupied, structure=disk)
        self._unknown = (a == UNKNOWN) & ~self._blocked

    def _world_to_cell(self, x, y):
        col = int(math.floor((x - self._ox) / self._res))
        row = int(math.floor((y - self._oy) / self._res))
        return row, col

    def _cell_to_world(self, row, col):
        x = self._ox + (col + 0.5) * self._res
        y = self._oy + (row + 0.5) * self._res
        return x, y

    def _nearest_free_cell(self, sr, sc, radius_m=BLOCKED_START_SEARCH_RADIUS_M):
        """Nearest non-blocked cell to (sr, sc) within radius_m, by Euclidean
        distance in world units. Returns (row, col) or None if nothing free
        is that close."""
        radius_cells = int(math.ceil(radius_m / self._res))
        best = None
        best_d = math.inf
        for dr in range(-radius_cells, radius_cells + 1):
            for dc in range(-radius_cells, radius_cells + 1):
                nr, nc = sr + dr, sc + dc
                if not (0 <= nr < self._h and 0 <= nc < self._w):
                    continue
                if self._blocked[nr, nc]:
                    continue
                d = math.hypot(dr, dc) * self._res
                if d <= radius_m and d < best_d:
                    best_d = d
                    best = (nr, nc)
        return best

    def _resolve_blocked_start(self, sr, sc, radius_m=BLOCKED_START_SEARCH_RADIUS_M):
        """Returns (start_row, start_col, escape_from) for a search that
        must begin at (sr, sc). escape_from is non-None only when (sr, sc)
        itself must be used as the seed despite being blocked (no free cell
        found nearby) -- callers give that one cell's neighbor-expansion a
        one-time high-cost pass through a blocked neighbor."""
        if not self._blocked[sr, sc]:
            return sr, sc, None
        nearest = self._nearest_free_cell(sr, sc, radius_m)
        if nearest is not None:
            return nearest[0], nearest[1], None
        return sr, sc, (sr, sc)

    def plan(self, start_world, goal_world):
        """8-connected A*, euclidean heuristic. Returns (path_world, length)
        where path_world is a list of (x, y) world points from start to goal,
        or (None, math.inf) if no path exists (blocked goal, a genuinely
        enclosed start, or truly disconnected regions)."""
        if self._blocked is None:
            return None, math.inf

        sr, sc = self._world_to_cell(*start_world)
        gr, gc = self._world_to_cell(*goal_world)
        if not (0 <= sr < self._h and 0 <= sc < self._w):
            return None, math.inf
        if not (0 <= gr < self._h and 0 <= gc < self._w):
            return None, math.inf
        if self._blocked[gr, gc]:
            return None, math.inf

        orig_sr, orig_sc = sr, sc
        sr, sc, escape_from = self._resolve_blocked_start(sr, sc)
        if (sr, sc) == (gr, gc):
            return [start_world], 0.0

        def h(r, c):
            return math.hypot((r - gr), (c - gc)) * self._res

        open_heap = [(h(sr, sc), 0.0, sr, sc)]
        g_score = {(sr, sc): 0.0}
        came_from = {}
        visited = set()

        while open_heap:
            _, g, r, c = heapq.heappop(open_heap)
            if (r, c) in visited:
                continue
            visited.add((r, c))
            if (r, c) == (gr, gc):
                break
            for dr, dc, step in _NEIGHBORS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < self._h and 0 <= nc < self._w):
                    continue
                if (nr, nc) in visited:
                    continue
                if self._blocked[nr, nc]:
                    if (r, c) != escape_from:
                        continue
                    cost = step * self._res * BLOCKED_ESCAPE_COST_MULT
                else:
                    cost = step * self._res
                    if self._unknown[nr, nc]:
                        cost *= UNKNOWN_COST_MULT
                ng = g + cost
                if ng < g_score.get((nr, nc), math.inf):
                    g_score[(nr, nc)] = ng
                    came_from[(nr, nc)] = (r, c)
                    heapq.heappush(open_heap, (ng + h(nr, nc), ng, nr, nc))

        if (gr, gc) not in came_from and (sr, sc) != (gr, gc):
            if escape_from is not None and not any(
                    not self._blocked[r, c] for (r, c) in visited):
                _log.warning(
                    f'plan(): start cell ({orig_sr},{orig_sc}) for '
                    f'start_world={start_world} is blocked and genuinely '
                    f'enclosed -- no free cell within '
                    f'{BLOCKED_START_SEARCH_RADIUS_M}m and no escape route '
                    f'found even allowing one high-cost step through a '
                    f'blocked neighbor. Returning no path; this should be rare.'
                )
            return None, math.inf

        cell_path = [(gr, gc)]
        cur = (gr, gc)
        while cur != (sr, sc):
            cur = came_from[cur]
            cell_path.append(cur)
        cell_path.reverse()

        world_path = [self._cell_to_world(r, c) for r, c in cell_path]
        world_path[0] = start_world
        world_path[-1] = goal_world

        length = 0.0
        for i in range(1, len(world_path)):
            length += math.hypot(world_path[i][0] - world_path[i - 1][0],
                                  world_path[i][1] - world_path[i - 1][1])
        return world_path, length

    def wavefront(self, start_world, max_dist=None, blocked_start_search_radius_m=None,
                  unknown_cost_mult=UNKNOWN_COST_MULT):
        """Single-source Dijkstra from start_world over the WHOLE grid.

        Replaces N separate A* calls (one per frontier) with ONE search that
        produces a distance-to-every-cell field; PathCost for each frontier
        is then a single array lookup via cost_at(). Same cost model as
        plan() (8-connected, UNKNOWN_COST_MULT penalty) so the two stay
        consistent. Returns a (h, w) float array, np.inf where unreached, or
        None if update_map() hasn't been called yet (caller must check --
        see cost_at(), which treats None the same as "unreachable").

        max_dist, if given, stops expansion once the cheapest remaining
        frontier in the heap exceeds it -- valid because heap pops are
        non-decreasing in g, so the first pop past max_dist guarantees
        every cell with true shortest distance <= max_dist has already been
        finalized. Cells beyond the bound are left at math.inf (same as a
        genuinely unreachable cell); callers that need a hard cutoff should
        still treat any returned distance > max_dist as unreached, since a
        cell can be eagerly relaxed to a finite (but not yet final, and not
        necessarily <= max_dist) value before the search stops. Default
        None preserves the original unbounded behaviour for every existing
        caller (coordinator_node's PathCost scoring).

        blocked_start_search_radius_m, if given, overrides
        BLOCKED_START_SEARCH_RADIUS_M for this call's blocked-start
        recovery only -- default None uses the module constant, unchanged
        for existing callers.

        unknown_cost_mult: the default penalises unknown cells, which is right
        for choosing a route but wrong for measuring a distance. Pass 1.0 to
        get plain metres.
        """
        if self._blocked is None:
            return None

        dist = np.full((self._h, self._w), math.inf, dtype=np.float64)
        orig_sr, orig_sc = self._world_to_cell(*start_world)
        if not (0 <= orig_sr < self._h and 0 <= orig_sc < self._w):
            return dist

        radius_m = (blocked_start_search_radius_m
                    if blocked_start_search_radius_m is not None
                    else BLOCKED_START_SEARCH_RADIUS_M)
        sr, sc, escape_from = self._resolve_blocked_start(orig_sr, orig_sc, radius_m)

        dist[sr, sc] = 0.0
        open_heap = [(0.0, sr, sc)]
        visited = np.zeros((self._h, self._w), dtype=bool)

        while open_heap:
            g, r, c = heapq.heappop(open_heap)
            if max_dist is not None and g > max_dist:
                break
            if visited[r, c]:
                continue
            visited[r, c] = True
            for dr, dc, step in _NEIGHBORS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < self._h and 0 <= nc < self._w):
                    continue
                if visited[nr, nc]:
                    continue
                if self._blocked[nr, nc]:
                    if (r, c) != escape_from:
                        continue
                    cost = step * self._res * BLOCKED_ESCAPE_COST_MULT
                else:
                    cost = step * self._res
                    if self._unknown[nr, nc]:
                        cost *= unknown_cost_mult
                ng = g + cost
                if ng < dist[nr, nc]:
                    dist[nr, nc] = ng
                    heapq.heappush(open_heap, (ng, nr, nc))

        if escape_from is not None and not (np.isfinite(dist) & ~self._blocked).any():
            _log.warning(
                f'wavefront(): start cell ({orig_sr},{orig_sc}) for '
                f'start_world={start_world} is blocked and genuinely enclosed '
                f'-- no free cell within {BLOCKED_START_SEARCH_RADIUS_M}m and '
                f'no escape route found even allowing one high-cost step '
                f'through a blocked neighbor. Returning an all-unreachable '
                f'field; this should be rare.'
            )
        return dist

    def line_is_free(self, x0, y0, x1, y1):
        """True if the straight segment crosses no blocked cell."""
        n = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / (0.5 * self._res))))
        for i in range(1, n + 1):
            r, c = self._world_to_cell(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n)
            if not (0 <= r < self._h and 0 <= c < self._w) or self._blocked[r, c]:
                return False
        return True

    def path_from_field(self, dist_field, start_world, goal_world):
        """Reconstruct a path by gradient descent on a distance field from
        wavefront(), walking from goal back to start along strictly
        decreasing distance. This is the SAME field wavefront() already
        produced to score PathCost for this (robot, frontier) pair -- using
        it for the actual driven path too (rather than a second, separately
        re-planned A* in controller_node) means the coordinator's
        reachability decision and the robot's executed path can never
        disagree by construction. Returns (path_world, length), or
        (None, math.inf) if goal_world is unreachable in this field."""
        if dist_field is None:
            return None, math.inf
        gr, gc = self._world_to_cell(*goal_world)
        if not (0 <= gr < self._h and 0 <= gc < self._w):
            return None, math.inf
        if not math.isfinite(dist_field[gr, gc]):
            return None, math.inf
        sr, sc = self._world_to_cell(*start_world)

        cell_path = [(gr, gc)]
        r, c = gr, gc
        max_steps = self._h * self._w
        for _ in range(max_steps):
            if (r, c) == (sr, sc):
                break
            best, best_d = None, dist_field[r, c]
            for dr, dc, _step in _NEIGHBORS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < self._h and 0 <= nc < self._w):
                    continue
                d = dist_field[nr, nc]
                if d < best_d:
                    best_d = d
                    best = (nr, nc)
            if best is None:
                # Local minimum that isn't the start -- shouldn't happen for
                # a field wavefront() itself produced, but bail rather than
                # loop; the partial path from here to the goal is still
                # valid, it just won't reach start_world exactly.
                break
            r, c = best
            cell_path.append((r, c))

        cell_path.reverse()
        world_path = [self._cell_to_world(rr, cc) for rr, cc in cell_path]
        world_path[0] = start_world
        world_path[-1] = goal_world

        length = 0.0
        for i in range(1, len(world_path)):
            length += math.hypot(world_path[i][0] - world_path[i - 1][0],
                                  world_path[i][1] - world_path[i - 1][1])
        return world_path, length

    def is_path_blocked(self, path_world, near_world=None):
        """True if any point on path_world now falls in a blocked cell of
        the CURRENT map. Used by controller_node to detect a path that's
        gone stale under it (map updated after the coordinator computed the
        path) without re-planning locally -- the coordinator's wavefront
        stays the single source of reachability truth; the controller only
        ever needs to say "this is no longer valid, send me a fresh one."

        near_world, when given (the robot's current pose), excludes path
        points within BLOCKED_START_SEARCH_RADIUS_M of it from the check --
        the same tolerance _resolve_blocked_start() applies to a blocked
        START cell, and for the same reason: a robot's own immediate
        vicinity flips FREE/OCCUPIED under inflation noise routinely (this
        is normal, confirmed live, not a real obstacle), and without this
        exclusion that flicker alone was enough to false-trigger
        path_blocked more often than the two-planner disagreement this
        mechanism replaced -- confirmed empirically (323 path_blocked
        events on a run that had 0 no_path events by construction)."""
        if self._blocked is None:
            return False
        for x, y in path_world:
            if near_world is not None:
                if math.hypot(x - near_world[0], y - near_world[1]) <= \
                        BLOCKED_START_SEARCH_RADIUS_M:
                    continue
            r, c = self._world_to_cell(x, y)
            if not (0 <= r < self._h and 0 <= c < self._w):
                continue
            if self._blocked[r, c]:
                return True
        return False

    def cost_at(self, dist_field, goal_world):
        """Look up PathCost for goal_world in a distance field from
        wavefront(). Returns math.inf if goal is off-grid, blocked, was
        never reached, or dist_field is None (no map yet)."""
        if dist_field is None:
            return math.inf
        gr, gc = self._world_to_cell(*goal_world)
        if not (0 <= gr < self._h and 0 <= gc < self._w):
            return math.inf
        return float(dist_field[gr, gc])
