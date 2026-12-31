"""Victim prior field V(x,y): a time-decayed kernel-density map seeded by
victim_sensor_node detections from all three robots (Task 3c).

One global instance (like map_merge_node), not per-robot -- the whole point
is a single shared belief the coordinator scores frontiers against.

Confirmation and suppression are a design claim, not just bookkeeping:
without them the utility function keeps rewarding frontiers near a victim
robots have already found, so all three robots converge on and loiter at
the first detection instead of continuing to explore. Confirming a victim
is what lets M1's c-term actually pay off across the whole run instead of
stalling exploration at victim 1.

08-22 SOFT SUPPRESSION (replaces the earlier hard-suppression FIX 4): on
confirmation, subtract only the confirming cluster's OWN decay-adjusted
kernel contribution (each detection's contribution is deterministic and
decays multiplicatively, so it can be reversed exactly from its original
(x, y) and elapsed time -- see _try_confirm) and refuse only further
detections that match back to that SAME confirmed victim by proximity (see
_is_refractory). This does NOT zero a radius and does NOT block unrelated
mass (a different, not-yet-confirmed victim's signal, or false-positive
mass) that happens to sit nearby -- the earlier hard version's blanket
radius zero could wipe that out as collateral damage, which is exactly
what this replaces.

08-25 SUPPRESSION MODE PARAMETER. The paper's primary campaign (taskE,
5 seeds x 4 modes x 240 s -- the source of Table I) ran under the HARD
rule, which at that point existed only in the working tree: it was never
committed on its own, and was overwritten by the soft rule in 06dde24
before anything was pushed. `git log` therefore has no revision that
reproduces Table I -- 1798eff is the last commit with hard suppression,
but it also predates R_det 5.0->2.0, c 2.0->0.8, sigma_V 1.0->0.6, the
confirm radius/window widening, and the victim re-placement, so checking
it out reproduces a materially different system, not the taskE one.

Rather than lose reproducibility of the paper's headline table, the hard
rule is restored here behind `suppression_mode` ('soft' default = current
published behaviour and the taskG campaign; 'hard' = the taskE/Table I
behaviour). Every other taskE parameter is already the committed default,
verified against that campaign's own startup log lines --
`logs/taskE_campaign.csv.*.log` records `confirm=3 detections within 1.0m
in 15.0s`, `tau=60.0s`, `grid=60x60@0.2m`, `a=1.0 b=1.0 c=0.8 d=0.5` and
`R_det=2.0` -- so `suppression_mode:=hard` is the only override needed.

08-26 GEODESIC KERNEL. The Euclidean kernel seeds prior mass by straight-
line distance, which in the debris world places mass on cells that are
near a detection in a straight line but far (or unreachable) by any
traversable path -- e.g. the far side of a debris slab. `kernel_mode`
('euclidean' default = unchanged behaviour; 'geodesic' = new) switches the
kernel's distance metric to geodesic distance over /map_inflated, computed
by GridPlanner.wavefront() (planner.py) -- the SAME routine
coordinator_node uses for PathCost, not a second implementation, bounded
at 3*sigma_V via wavefront()'s new max_dist parameter so it stays cheap.
See _geodesic_kernel_window() below. Soft suppression's exact-reversal
subtraction (_try_confirm) reuses _add_kernel with sign=-1, so it
automatically re-derives the same geodesic window rather than trying to
Euclidean-subtract a geodesically-added kernel -- the two must use the
same metric or soft suppression's cancellation stops being exact. Hard
suppression's _zero_radius is untouched: it wipes a plain circular disc in
world coordinates regardless of how the mass under it was shaped, so it
needs no kernel_mode awareness.
"""
import math
import os

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from usar_nodes.planner import GridPlanner


def geodesic_kernel_window(planner, x, y, sigma, amplitude, res, ox, oy, shape,
                            max_dist_mult=3.0, blocked_search_radius_m=0.5):
    """Kernel window using geodesic distance over planner's current
    inflated grid, bounded at max_dist_mult*sigma. Returns (r0, r1, c0, c1,
    kernel) in the SAME (V-grid) index convention as the Euclidean path in
    _add_kernel, so the two are drop-in interchangeable. Cells unreached by
    the bounded wavefront (or beyond the bound -- wavefront() can leave a
    few eagerly-relaxed cells just past max_dist, see its docstring) get
    exactly 0.0, not a small value. If planner has no map yet, returns an
    all-zero window (no contribution) rather than guessing.

    Pure function (no Node/rclpy dependency) so it's directly unit-testable
    -- see scripts/verify_geodesic_kernel.py.
    """
    h, w = shape
    max_dist = max_dist_mult * sigma
    radius_cells = max(1, int(math.ceil(max_dist / res)))
    cr = int(math.floor((y - oy) / res))
    cc = int(math.floor((x - ox) / res))
    r0, r1 = max(0, cr - radius_cells), min(h, cr + radius_cells + 1)
    c0, c1 = max(0, cc - radius_cells), min(w, cc + radius_cells + 1)
    kernel = np.zeros((max(0, r1 - r0), max(0, c1 - c0)), dtype=np.float64)
    if r0 >= r1 or c0 >= c1:
        return r0, r1, c0, c1, kernel

    dist_field = planner.wavefront(
        (x, y), max_dist=max_dist, blocked_start_search_radius_m=blocked_search_radius_m)
    if dist_field is None:
        return r0, r1, c0, c1, kernel  # no /map_inflated yet -- zero, not a guess

    for i, row in enumerate(range(r0, r1)):
        wy = oy + (row + 0.5) * res
        for j, col in enumerate(range(c0, c1)):
            wx = ox + (col + 0.5) * res
            d = planner.cost_at(dist_field, (wx, wy))
            if math.isfinite(d) and d <= max_dist:
                kernel[i, j] = amplitude * math.exp(-(d * d) / (2.0 * sigma ** 2))
    return r0, r1, c0, c1, kernel


def reachable_kernel_window(planner, x, y, sigma, amplitude, res, ox, oy, shape,
                            max_dist_mult=3.0, blocked_search_radius_m=0.5):
    """Corrected geodesic kernel ('geodesic_los').

    'geodesic' has two defects that this removes:
      1. It inherits the route planner's 4x penalty on UNKNOWN cells, so
         belief collapses there even with no obstacle anywhere. The
         coordinator reads the prior ONLY on unknown cells, so in practice
         that kernel switches the victim term off.
      2. Eight-connected distance overestimates by up to 8%.
    Here distance is exact Euclidean where the straight line is free, and
    path length in plain metres where an obstacle forces a detour. With no
    obstacles it equals the Euclidean kernel exactly.
    """
    h, w = shape
    bound = max_dist_mult * sigma
    n = max(1, int(math.ceil(bound / res)))
    cr, cc = int(math.floor((y - oy) / res)), int(math.floor((x - ox) / res))
    r0, r1 = max(0, cr - n), min(h, cr + n + 1)
    c0, c1 = max(0, cc - n), min(w, cc + n + 1)
    kernel = np.zeros((max(0, r1 - r0), max(0, c1 - c0)))
    if not kernel.size:
        return r0, r1, c0, c1, kernel
    # 1.09: grid distance runs up to 8.3% long, so search slightly further
    # than the bound or cells near the rim would be missed.
    field = planner.wavefront((x, y), max_dist=1.09 * bound + res,
                              blocked_start_search_radius_m=blocked_search_radius_m,
                              unknown_cost_mult=1.0)
    if field is None:
        return r0, r1, c0, c1, kernel
    for i in range(r1 - r0):
        wy = oy + (r0 + i + 0.5) * res
        for j in range(c1 - c0):
            wx = ox + (c0 + j + 0.5) * res
            path = planner.cost_at(field, (wx, wy))
            if not math.isfinite(path):
                continue
            straight = math.hypot(wx - x, wy - y)
            if planner.line_is_free(x, y, wx, wy):
                path = straight
            elif path > bound:
                continue
            kernel[i, j] = amplitude * math.exp(-max(path, straight) ** 2 / (2.0 * sigma ** 2))
    return r0, r1, c0, c1, kernel


KERNELS = {'geodesic': geodesic_kernel_window, 'geodesic_los': reachable_kernel_window}

# Matches map_merge_node's /map QoS -- coordinator_node subscribes to both
# with the same TRANSIENT_LOCAL profile so it gets the latest field
# immediately on startup instead of waiting for the next publish tick.
MAP_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    depth=1,
)


class VictimPriorNode(Node):

    def __init__(self):
        super().__init__('victim_prior_node')
        self.declare_parameter('robot_names', ['r0', 'r1', 'r2'])
        self.declare_parameter('resolution_m', 0.20)
        self.declare_parameter('world_size_m', 12.0)  # 08-19: 12x12 m (was 20x20)
        # 08-21 FIX 1: was 1.0, rescaled to match detection_range_m 5.0->2.0
        # (victim_sensor_node/exploration.launch.py) -- keep these two in
        # sync, the kernel footprint should track the sensor's own range.
        self.declare_parameter('kernel_sigma_m', 0.6)
        self.declare_parameter('kernel_amplitude', 1.0)
        self.declare_parameter('decay_tau_sec', 60.0)
        self.declare_parameter('decay_period_sec', 1.0)
        self.declare_parameter('publish_rate_hz', 1.0)
        self.declare_parameter('confirm_min_detections', 3)
        # 08-20: widened from 0.5m/10s -- at long range (sigma = 0.15 +
        # 0.10*d) three detections rarely landed within the old radius/window,
        # so the three deep victims confirmed in only ~1% of raw DETECT
        # events vs near-instant for the near-spawn ones. NOT mode-gated
        # (affects victims_found/false_confirmations for every mode), so this
        # must stay fixed across an entire campaign for victims_found to be
        # comparable between rows -- do not flip it mid-campaign.
        self.declare_parameter('confirm_cluster_radius_m', 1.0)
        self.declare_parameter('confirm_window_sec', 15.0)
        # 08-22: matching radius for "is this detection/new cluster the same
        # victim we already confirmed" -- used both to refuse a duplicate
        # confirmation (_try_confirm) and to gate _is_refractory (soft
        # suppression, below). 3*sigma, derived from the sigma actually in
        # effect so the two can't silently drift apart.
        _sigma_for_defaults = self.get_parameter('kernel_sigma_m').value
        self.declare_parameter('already_confirmed_radius_m', 3.0 * _sigma_for_defaults)
        # 08-25: 'soft' (default) = the 08-22 rule described above and used
        # by the taskG campaign. 'hard' = the taskE/Table I rule: on
        # confirmation zero the field within confirm_zero_radius_m of the
        # confirmation point outright, instead of subtracting the confirming
        # cluster's own contribution. The refractory gate is identical in
        # both modes (same proximity test, same radius) -- the ONLY
        # difference is what happens to already-accumulated mass at the
        # moment of confirmation.
        self.declare_parameter('suppression_mode', 'soft')
        # 3*sigma_V = 1.8 m at the committed sigma_V of 0.6 m. Derived from
        # sigma rather than hard-coded so it tracks the kernel, matching
        # already_confirmed_radius_m above. The 08-22 pre-registered
        # prediction states FIX 4 "zeroes a 3*sigma radius around a confirmed
        # victim and permanently blocks any future kernel addition in that
        # whole radius", and names "3*sigma (1.8m)" explicitly, which is what
        # this reconstructs. Note 1798eff -- the last COMMITTED hard-
        # suppression revision, from before FIX 4 -- instead used a
        # hard-coded 1.5 m and had no permanent block; that is an earlier
        # rule than the one taskE ran, so do not treat 1798eff as the
        # reference for this value.
        self.declare_parameter('confirm_zero_radius_m', 3.0 * _sigma_for_defaults)
        # 08-26: 'euclidean' (default) = unchanged straight-line kernel.
        # 'geodesic' = distance over /map_inflated via GridPlanner.wavefront(),
        # bounded at 3*sigma_V. Default preserves exact prior behaviour for
        # every already-committed campaign (taskE/taskG/taskH all ran
        # Euclidean; nothing about them is reproduced differently by this
        # parameter's mere existence).
        self.declare_parameter('kernel_mode', 'euclidean')

        robot_names = list(self.get_parameter('robot_names').value)
        self.res = self.get_parameter('resolution_m').value
        self.world_size = self.get_parameter('world_size_m').value
        self.sigma = self.get_parameter('kernel_sigma_m').value
        self.amplitude = self.get_parameter('kernel_amplitude').value
        self.tau = self.get_parameter('decay_tau_sec').value
        self.confirm_n = self.get_parameter('confirm_min_detections').value
        self.confirm_radius = self.get_parameter('confirm_cluster_radius_m').value
        self.confirm_window = self.get_parameter('confirm_window_sec').value
        self.already_confirmed_radius = self.get_parameter('already_confirmed_radius_m').value
        self.suppression_mode = self.get_parameter('suppression_mode').value
        if self.suppression_mode not in ('soft', 'hard'):
            # Fail loudly at construction. A typo here silently selects the
            # wrong published result -- soft is the paper's Section V-D
            # campaign, hard is Table I -- and nothing downstream would flag it.
            raise ValueError(
                f"suppression_mode must be 'soft' or 'hard', got "
                f"{self.suppression_mode!r}")
        self.confirm_zero_radius = self.get_parameter('confirm_zero_radius_m').value
        self.kernel_mode = self.get_parameter('kernel_mode').value
        if self.kernel_mode != 'euclidean' and self.kernel_mode not in KERNELS:
            raise ValueError(
                f"kernel_mode must be 'euclidean' or one of {sorted(KERNELS)}, got "
                f"{self.kernel_mode!r}")

        half = self.world_size / 2.0
        n = max(1, int(math.ceil(self.world_size / self.res)))
        self.V = np.zeros((n, n), dtype=np.float64)
        self.ox, self.oy = -half, -half

        self._detections = []  # list of (x, y, sim_t), pruned to confirm_window
        self._confirmed = []  # list of (x, y, first_detection_sim_t)

        # Geodesic mode needs the planning grid to measure distance over --
        # same /map_inflated map_merge_node already publishes for
        # coordinator_node's PathCost, same GridPlanner class, no second
        # inflation pipeline. Only built/subscribed in geodesic mode so
        # euclidean mode's startup sequence (no map dependency at all) is
        # untouched.
        self.planner = None
        if self.kernel_mode in KERNELS:
            self.planner = GridPlanner()
            self.create_subscription(
                OccupancyGrid, '/map_inflated', self._on_map_inflated, MAP_QOS)

        for name in robot_names:
            self.create_subscription(
                PoseArray, f'/{name}/victim_detections',
                lambda msg, n=name: self._on_detections(n, msg), 10)

        self.prior_pub = self.create_publisher(OccupancyGrid, '/victim_prior', MAP_QOS)
        self.confirmed_pub = self.create_publisher(PoseArray, '/victims_confirmed', 10)

        self.create_timer(self.get_parameter('decay_period_sec').value, self._decay)
        self.create_timer(1.0 / self.get_parameter('publish_rate_hz').value, self._publish_prior)

        self.get_logger().info(
            f'victim_prior_node up: grid={n}x{n}@{self.res}m, tau={self.tau}s, '
            f'confirm={self.confirm_n} detections within {self.confirm_radius}m '
            f'in {self.confirm_window}s, sigma_V={self.sigma}m, '
            f'suppression_mode={self.suppression_mode} '
            f'(zero_radius={self.confirm_zero_radius}m), '
            f'kernel_mode={self.kernel_mode}'
        )

    def _sim_time(self):
        return self.get_clock().now().nanoseconds / 1e9

    def _world_to_cell(self, x, y):
        col = int(math.floor((x - self.ox) / self.res))
        row = int(math.floor((y - self.oy) / self.res))
        return row, col

    def _on_map_inflated(self, msg: OccupancyGrid) -> None:
        self.planner.update_map(msg, already_inflated=True)

    def _add_kernel(self, x, y, sign=1.0):
        h, w = self.V.shape
        if self.kernel_mode in KERNELS:
            r0, r1, c0, c1, kernel = KERNELS[self.kernel_mode](
                self.planner, x, y, self.sigma, self.amplitude, self.res,
                self.ox, self.oy, (h, w))
            if r1 > r0 and c1 > c0:
                self.V[r0:r1, c0:c1] += sign * kernel
            return
        radius_cells = max(1, int(math.ceil(3.0 * self.sigma / self.res)))
        cr, cc = self._world_to_cell(x, y)
        r0, r1 = max(0, cr - radius_cells), min(h, cr + radius_cells + 1)
        c0, c1 = max(0, cc - radius_cells), min(w, cc + radius_cells + 1)
        if r0 >= r1 or c0 >= c1:
            return
        rows = np.arange(r0, r1)
        cols = np.arange(c0, c1)
        wy = self.oy + (rows + 0.5) * self.res
        wx = self.ox + (cols + 0.5) * self.res
        wx_grid, wy_grid = np.meshgrid(wx, wy)
        d2 = (wx_grid - x) ** 2 + (wy_grid - y) ** 2
        kernel = sign * self.amplitude * np.exp(-d2 / (2.0 * self.sigma ** 2))
        self.V[r0:r1, c0:c1] += kernel

    def _zero_radius(self, x, y, radius):
        # Restored verbatim from the pre-06dde24 hard-suppression path for
        # suppression_mode='hard'. Zeroes every cell whose centre lies within
        # `radius` of (x, y) -- a circular mask, not the square bounding box
        # the slice alone would give.
        h, w = self.V.shape
        radius_cells = max(1, int(math.ceil(radius / self.res)))
        cr, cc = self._world_to_cell(x, y)
        r0, r1 = max(0, cr - radius_cells), min(h, cr + radius_cells + 1)
        c0, c1 = max(0, cc - radius_cells), min(w, cc + radius_cells + 1)
        if r0 >= r1 or c0 >= c1:
            return
        rows = np.arange(r0, r1)
        cols = np.arange(c0, c1)
        wy = self.oy + (rows + 0.5) * self.res
        wx = self.ox + (cols + 0.5) * self.res
        wx_grid, wy_grid = np.meshgrid(wx, wy)
        d2 = (wx_grid - x) ** 2 + (wy_grid - y) ** 2
        mask = d2 <= radius ** 2
        sub = self.V[r0:r1, c0:c1]
        sub[mask] = 0.0
        self.V[r0:r1, c0:c1] = sub

    def _is_refractory(self, x, y):
        # 08-22 soft suppression (replaces hard FIX 4's _is_suppressed):
        # same proximity match ("is this the victim we already confirmed"),
        # but ONLY gates whether a future detection may add its own kernel --
        # it never removes mass, so a different, not-yet-confirmed victim's
        # signal or false-positive mass sitting nearby is untouched.
        return any(math.hypot(x - cx, y - cy) <= self.already_confirmed_radius
                   for cx, cy, _t in self._confirmed)

    def _on_detections(self, robot_name, msg: PoseArray):
        t = self._sim_time()
        for pose in msg.poses:
            x, y = pose.position.x, pose.position.y
            if not self._is_refractory(x, y):
                self._add_kernel(x, y)
            self._detections.append((x, y, t))
            self._try_confirm(x, y, t)

        cutoff = t - self.confirm_window
        self._detections = [d for d in self._detections if d[2] >= cutoff]

    def _try_confirm(self, x, y, t):
        # Called after (x, y, t) has already been appended to self._detections
        # in _on_detections, so it's included in this scan -- don't add it twice.
        cutoff = t - self.confirm_window
        nearby = [(dx, dy, dt) for (dx, dy, dt) in self._detections
                  if dt >= cutoff and math.hypot(dx - x, dy - y) <= self.confirm_radius]
        if len(nearby) < self.confirm_n:
            return

        cx = sum(d[0] for d in nearby) / len(nearby)
        cy = sum(d[1] for d in nearby) / len(nearby)
        first_t = min(d[2] for d in nearby)

        for (ex, ey, _et) in self._confirmed:
            if math.hypot(ex - cx, ey - cy) <= self.already_confirmed_radius:
                return  # already confirmed, not a new victim

        self._confirmed.append((cx, cy, first_t))
        self.get_logger().info(
            f'CONFIRMED victim at ({cx:.2f},{cy:.2f}) '
            f'first_detection_sim_time={first_t:.2f} confirmed_sim_time={t:.2f} '
            f'from {len(nearby)} detections'
        )
        if self.suppression_mode == 'hard':
            # taskE / Table I rule: zero the whole disc outright. Collateral
            # damage to unrelated nearby mass is the known cost, and is
            # exactly why the soft rule replaced it -- kept selectable so the
            # published primary campaign remains reproducible.
            self._zero_radius(cx, cy, self.confirm_zero_radius)
        else:
            # 08-22 soft suppression: subtract exactly what THIS cluster's own
            # detections contributed, not a blanket radius. Each detection's
            # kernel contribution decays multiplicatively and uniformly (see
            # _decay), so its currently-remaining share is its original
            # contribution scaled by exp(-(t - dt)/tau) -- reversible exactly,
            # without needing to have tracked per-cell state separately.
            for (dx, dy, dt) in nearby:
                self._add_kernel(dx, dy, sign=-math.exp(-(t - dt) / self.tau))
        self._publish_confirmed()

    def _publish_confirmed(self):
        msg = PoseArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        for (x, y, _t) in self._confirmed:
            p = Pose()
            p.position.x = x
            p.position.y = y
            p.orientation.w = 1.0
            msg.poses.append(p)
        self.confirmed_pub.publish(msg)

    def _decay(self):
        dt = self.get_parameter('decay_period_sec').value
        self.V *= math.exp(-dt / self.tau)

    def _publish_prior(self):
        vmax = float(self.V.max()) if self.V.size else 0.0
        denom = max(1.0, vmax)
        pub = np.clip(self.V / denom * 100.0, 0.0, 100.0).astype(np.int8)

        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.info.resolution = self.res
        h, w = pub.shape
        msg.info.width = w
        msg.info.height = h
        msg.info.origin.position.x = self.ox
        msg.info.origin.position.y = self.oy
        msg.info.origin.orientation.w = 1.0
        msg.data = pub.flatten().tolist()
        self.prior_pub.publish(msg)


def main():
    rclpy.init()
    node = VictimPriorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
