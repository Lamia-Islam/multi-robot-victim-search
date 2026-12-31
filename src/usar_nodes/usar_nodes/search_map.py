"""Which floor has been SEARCHED, as opposed to merely mapped.

The lidar maps out to 8 m but the victim sensor only reaches 2 m, so a room
can be fully mapped, produce no more frontiers, and still never have been
checked for people. This module tracks the second thing and proposes
viewpoints that would close the gap. Plain Python, no ROS dependency.
"""
import math

import numpy as np

from usar_nodes.frontier import FrontierCluster


class SearchMap:

    def __init__(self, radius_m=1.5, n_rays=48, min_gain=0.08, max_candidates=15):
        # 1.5 m, not the sensor's full 2.0 m: detection probability falls to
        # 0.1 at the rim, too low to call a cell searched after one pass.
        self.radius_m = radius_m
        self.min_gain = min_gain
        self.max_candidates = max_candidates
        self.searched = None
        self._geom = None
        self._angles = np.arange(n_rays) * (2.0 * math.pi / n_rays)

    def update_grid(self, blocked, unknown, res, ox, oy):
        """Take the planner's current grid, carrying searched cells across if
        the merged map has been re-anchored since the last call."""
        geom = (blocked.shape, res, ox, oy)
        if geom != self._geom:
            fresh = np.zeros(blocked.shape, dtype=bool)
            if self.searched is not None:
                _, old_res, old_ox, old_oy = self._geom
                rows, cols = np.nonzero(self.searched)
                r = np.floor((old_oy + (rows + 0.5) * old_res - oy) / res).astype(int)
                c = np.floor((old_ox + (cols + 0.5) * old_res - ox) / res).astype(int)
                ok = (r >= 0) & (r < fresh.shape[0]) & (c >= 0) & (c < fresh.shape[1])
                fresh[r[ok], c[ok]] = True
            self.searched, self._geom = fresh, geom
        self._blocked = blocked
        self._free = ~blocked & ~unknown

    def _visible(self, xs, ys):
        """(n, cells) bool: free cells in view within radius of each point."""
        (h, w), res, ox, oy = self._geom
        steps = np.arange(0.0, self.radius_m + 1e-9, res / 2.0)
        dx = np.outer(np.cos(self._angles), steps)
        dy = np.outer(np.sin(self._angles), steps)
        c = np.floor((np.asarray(xs)[:, None, None] + dx - ox) / res).astype(int)
        r = np.floor((np.asarray(ys)[:, None, None] + dy - oy) / res).astype(int)
        inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        r, c = np.where(inside, r, 0), np.where(inside, c, 0)
        stop = ~inside | self._blocked[r, c]
        stop[:, :, 0] = False     # a robot hugging a wall can still see out
        clear = ~np.logical_or.accumulate(stop, axis=2)
        out = np.zeros((len(xs), h * w), dtype=bool)
        which = np.broadcast_to(np.arange(len(xs))[:, None, None], r.shape)
        out[which[clear], (r * w + c)[clear]] = True
        return out & self._free.ravel()

    def mark(self, x, y):
        """A robot is at (x, y): everything it can see nearby is searched."""
        if self._geom is not None:
            self.searched |= self._visible([x], [y])[0].reshape(self.searched.shape)

    def searched_fraction(self):
        n = int(self._free.sum())
        return float((self.searched & self._free).sum()) / n if n else 0.0

    def candidates(self, map_res, info_gain_max_cells, weight):
        """Viewpoints worth visiting, in the coordinator's own frontier type
        so the existing cost, redundancy and victim-prior terms apply as is."""
        (h, w), res, ox, oy = self._geom
        todo = self._free & ~self.searched
        rows, cols = np.nonzero(todo)
        lattice = (rows % 2 == 0) & (cols % 2 == 0)
        rows, cols = rows[lattice], cols[lattice]
        if not len(rows):
            return []
        xs, ys = ox + (cols + 0.5) * res, oy + (rows + 0.5) * res
        gains = self._visible(xs, ys) & todo.ravel()
        frac = gains.sum(axis=1) / (math.pi * (self.radius_m / res) ** 2)

        # planning-grid cell -> the merged-map cell at its centre
        k = max(1, int(round(res / map_res)))
        out = []
        while len(out) < self.max_candidates:
            i = int(np.argmax(frac))
            if frac[i] < self.min_gain:
                break
            gr, gc = np.divmod(np.nonzero(gains[i])[0], w)
            cells = frozenset(zip((gr * k + k // 2).tolist(), (gc * k + k // 2).tolist()))
            x, y = float(xs[i]), float(ys[i])
            out.append(FrontierCluster(
                centroid_x=x, centroid_y=y, goal_x=x, goal_y=y, cell_count=len(cells),
                info_gain=int(weight * min(1.0, frac[i]) * info_gain_max_cells),
                info_gain_cells=cells))
            frac = np.where(np.hypot(xs - x, ys - y) < 1.0, 0.0, frac)
        return out
