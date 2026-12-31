"""THE CONTRIBUTION. Frontier detection (imported, not subscribed) + utility
scoring + Hungarian assignment + goal dispatch to controller_node (pure
pursuit -- Nav2 was removed after Part D measured RTF ~0.18 even with a
tuned Nav2 stack, since Nav2 was never the dominant cost; see the step 3->4
writeup), replanned every 2.0 s of sim time or on map update.

    U(r,f) = a*InfoGain(f) - b*PathCost(r,f) + c*VictimPrior(f) - d*Redundancy(f)

VictimPrior comes from victim_prior_node's belief field over likely victim
locations.

One implementation, one `mode` parameter selects which terms are active:
    M1 = all terms, including the victim prior
    B1 = nearest-frontier: a=c=d=0, b only
    B2 = info-gain-only baseline: a,b,d active, c=0
    B3 = random frontier, no utility function at all
    S1 = M1 plus search viewpoints: also visits floor that is mapped but has
         never been within victim-sensor range (see search_map.py). Set c=0
         for the same policy without the victim prior.
"""
import math
import random
import time
from collections import OrderedDict

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import PolygonStamped, PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scipy.optimize import linear_sum_assignment
from std_msgs.msg import String

from usar_nodes.frontier import detect_frontiers
from usar_nodes.planner import GridPlanner
from usar_nodes.search_map import SearchMap

MAP_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    depth=1,
)

REDUNDANCY_ITERATIONS = 3
# A large FINITE stand-in for "unreachable", not math.inf: scipy's
# linear_sum_assignment can raise "cost matrix is infeasible" once actual
# infinities appear in the cost matrix (confirmed empirically -- this crashed
# the node on startup, while Nav2/TF was still warming up and every path
# query was failing). A robot that can't reach anything will still get
# assigned its least-bad option instead of crashing the coordinator; the
# resulting Nav2 goal failure is caught and reassigned next cycle anyway.
UNREACHABLE_COST = 1e6

# Task 2: PathCost_norm = path_cost / WORLD_DIAGONAL_M, clamped [0,1] --
# the world's diagonal, so a straight-line-across-the-map path normalizes to
# ~1.0 rather than the wildly larger raw meter values. 08-19: 12x12 m arena
# (was 20x20 m / 28.3) -- see usar_world.sdf for why.
WORLD_DIAGONAL_M = 17.0


def _dist(ax, ay, bx, by):
    return math.hypot(ax - bx, ay - by)


class RobotState:
    def __init__(self, name):
        self.name = name
        self.pose = None                 # (x, y) in world, from TF
        self.assigned_frontier = None     # (fx, fy) or None
        self.assigned_utility = None      # utility value at time of assignment
        self.goal_active = False          # True once a goal_pose has been sent and not yet resolved
        self.goal_failed = False          # set by the /rN/controller_status callback


class CoordinatorNode(Node):

    def __init__(self):
        super().__init__('coordinator_node')

        self.declare_parameter('mode', 'M1')
        # Task 2: all four terms normalized to [0,1] before weighting (see
        # _normalized_components below), so these defaults are now directly
        # comparable -- they weren't before (InfoGain raw was ~0-20000,
        # PathCost raw ~0-28m, so a=0.001 was really "make InfoGain roughly
        # PathCost-sized" duct tape, not a real preference).
        self.declare_parameter('a', 1.0)
        self.declare_parameter('b', 1.0)
        # 08-20: was 2.0, set before Task 2's normalization pass and never
        # revisited. With VictimPrior already clamped to [0,1] (same as
        # InfoGain), c=2.0 let a single confirmed-but-still-locally-elevated
        # victim prior contribute +2.0 -- double InfoGain's own max of +1.0
        # -- so any frontier near a recently-detected victim outweighs any
        # unexplored frontier outright, regardless of information gain.
        # Confirmed live in the taskD pilot campaign: 79.5% of all M1
        # robot-pose readings taken during STAGNATION warnings were within
        # 2.5m of the two near-staging victims (v0/v1), and those two
        # victims alone accounted for 14282 of 15240 total DETECT events
        # across all M1 runs (93.7%) vs 958 for the three deep victims
        # combined -- robots were orbiting the near victims instead of
        # exploring. Lowered below a=1.0 so the prior biases exploration
        # toward victim-rich frontiers without overriding it.
        self.declare_parameter('c', 0.8)
        self.declare_parameter('d', 0.5)
        self.declare_parameter('robot_names', ['r0', 'r1', 'r2'])
        self.declare_parameter('replan_period_sec', 2.0)
        self.declare_parameter('hysteresis_margin', 0.15)
        # Task 5 FIX C: 16 cells (0.8 m) not 8 -- a frontier narrower than 2x
        # robot width isn't worth a trip. max_frontiers caps the candidate
        # set (by cell count, largest first) before any raycasting happens.
        self.declare_parameter('min_cluster_cells', 16)
        # Bootstrap fallback: at spawn, the only frontier segment available
        # can be narrower than min_cluster_cells (observed live: a 15-cell
        # segment against a 16-cell threshold) -- with 0 frontiers, _replan()
        # returns before robots are ever assigned anywhere, the map never
        # grows past its initial bubble, and exploration deadlocks
        # permanently before it starts. Only relaxes the threshold while
        # coverage is still ~0 (i.e. hasn't left the spawn bubble yet); once
        # real exploration is underway the strict min_cluster_cells applies
        # as before.
        self.declare_parameter('bootstrap_min_cluster_cells', 4)
        # 08-19: was 1.0, tuned for the original 20x20 m world (400 m^2) --
        # ROOT CAUSE of the 12x12 m arena's near-100% exploration deadlock,
        # confirmed by directly inspecting a captured failing map: 1.0% of
        # world_area_m2 is an ABSOLUTE known-cell-count threshold in
        # disguise (coverage_pct = known_cells*cell_area/world_area_m2*100),
        # so shrinking world_area_m2 400->144 without rescaling this shrank
        # the bootstrap window from ~1600 known cells down to ~576 -- reached
        # after just the first couple of scans, before the very first real
        # frontier cluster (observed max 14 cells, genuinely below
        # min_cluster_cells=16 but comfortably above
        # bootstrap_min_cluster_cells=4) has had a chance to form. Once
        # coverage crosses this threshold the bootstrap retry at the lower
        # cluster-size threshold stops firing at all, so detect_frontiers()
        # keeps returning 0 clusters and exploration_complete latches
        # permanently at ~1.5% coverage -- this is what actually produced
        # the ~85-90% campaign failure rate blamed on "environmental
        # flakiness" earlier this session; it was not flakiness, it was this.
        # Rescaled to preserve the SAME ~1600-known-cell absolute threshold:
        # 1600 * 0.0025 m^2/cell * 100 / 144 m^2 = 2.78%.
        self.declare_parameter('bootstrap_coverage_threshold_pct', 2.78)
        # 08-19: minimum known-FREE cells before the startup readiness gate
        # releases -- see _startup_gate_ready(). 200 cells @ 0.05 m = 0.5 m^2,
        # small but comfortably past the "still essentially empty" map that
        # causes a spurious 0-frontier reading on the very first replan cycle.
        self.declare_parameter('min_startup_free_cells', 200)
        self.declare_parameter('max_frontiers', 30)
        self.declare_parameter('info_gain_radius_m', 8.0)
        # Task 5 FIX A: 360 -> 60 rays. info_gain is a ranking signal, not a
        # physical measurement -- at 8 m radius, 60 rays is 0.84 m spacing at
        # the far edge, coarser than the robot but still fine for ordering
        # frontiers. ~6x cheaper. A rank-correlation check confirmed the ordering is preserved.
        self.declare_parameter('n_rays', 60)
        self.declare_parameter('frontier_match_dist_m', 1.0)
        self.declare_parameter('robot_radius_m', 0.15)
        self.declare_parameter('push_distance_m', 1.0)
        self.declare_parameter('search_radius_m', 1.5)   # S1 only
        self.declare_parameter('search_weight', 0.5)     # S1 only
        self.declare_parameter('world_area_m2', 144.0)  # 08-19: 12x12 m (was 20x20)
        self.declare_parameter('stagnation_window_sec', 30.0)
        self.declare_parameter('stagnation_growth_pct', 1.0)
        self.declare_parameter('seed', 0)
        # Task 5 FIX B: info_gain cache, keyed on centroid rounded to this
        # resolution, invalidated by map_merge_node's /map_changed_region.
        self.declare_parameter('info_gain_cache_res_m', 0.20)
        self.declare_parameter('info_gain_cache_max', 500)
        # Task 5: [PROFILE] timing lines are useful data for the paper but
        # would drown a real experiment run's log -- off by default.
        self.declare_parameter('profile', False)

        # Task 5: only B3 (random-frontier) actually consumes randomness
        # here (random.shuffle in _replan_random) -- seeded for reproducible
        # pilot runs.
        random.seed(self.get_parameter('seed').value)

        self.mode = self.get_parameter('mode').value
        self.robot_names = list(self.get_parameter('robot_names').value)
        self.replan_period = self.get_parameter('replan_period_sec').value
        self.hysteresis_margin = self.get_parameter('hysteresis_margin').value
        self.min_cluster_cells = self.get_parameter('min_cluster_cells').value
        self.bootstrap_min_cluster_cells = self.get_parameter('bootstrap_min_cluster_cells').value
        self.bootstrap_coverage_threshold_pct = self.get_parameter(
            'bootstrap_coverage_threshold_pct').value
        self.min_startup_free_cells = self.get_parameter('min_startup_free_cells').value
        self.max_frontiers = self.get_parameter('max_frontiers').value
        self.info_gain_radius = self.get_parameter('info_gain_radius_m').value
        self.n_rays = self.get_parameter('n_rays').value
        self.frontier_match_dist = self.get_parameter('frontier_match_dist_m').value
        self.push_distance_m = self.get_parameter('push_distance_m').value
        self.world_area_m2 = self.get_parameter('world_area_m2').value
        self.stagnation_window_sec = self.get_parameter('stagnation_window_sec').value
        self.stagnation_growth_pct = self.get_parameter('stagnation_growth_pct').value
        self.profile = self.get_parameter('profile').value
        self._area_history = []  # list of (sim_time_sec, coverage_pct)

        # Task 5 FIX B: info_gain cache (LRU via OrderedDict), invalidated by
        # /map_changed_region rather than time- or cycle-based expiry, so a
        # frontier whose surroundings genuinely haven't changed keeps paying
        # for its raycast exactly once no matter how many replan cycles pass.
        self._info_gain_cache = OrderedDict()
        self._cache_res_m = self.get_parameter('info_gain_cache_res_m').value
        self._cache_max_size = self.get_parameter('info_gain_cache_max').value
        self._pending_invalidation_bboxes = []
        self._cache_hits_total = 0
        self._cache_misses_total = 0

        self.robots = {name: RobotState(name) for name in self.robot_names}

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.robot_radius_m = self.get_parameter('robot_radius_m').value

        # Shared A* planner for PathCost scoring -- a plain function call now,
        # not an action round trip. Each controller_node keeps its own
        # separate instance for path execution; this one is only ever used
        # for utility-matrix evaluation here.
        self.planner = GridPlanner(robot_radius_m=self.robot_radius_m)

        # Readiness gate (08-18): wait for /map_inflated plus all 3 robots'
        # world TF before the first replan, instead of racing ahead on
        # whatever partial state happens to exist yet. Checked once per
        # _replan() call until satisfied, then never again -- per-cycle
        # pose availability after startup is already handled independently
        # by _update_robot_poses()/available_robots below.
        self._startup_gate_passed = False
        self._startup_gate_logged = False
        self._map_inflated_ready = False

        self.goal_pubs = {
            name: self.create_publisher(PoseStamped, f'/{name}/goal_pose', 10)
            for name in self.robot_names
        }
        # The actual driven path, extracted from the same wavefront field
        # PathCost was scored from -- controller_node no longer runs its own
        # A*, it just pure-pursuits this. See planner.GridPlanner.path_from_field.
        self.path_pubs = {
            name: self.create_publisher(Path, f'/{name}/path', 10)
            for name in self.robot_names
        }
        for name in self.robot_names:
            self.create_subscription(
                String, f'/{name}/controller_status',
                lambda msg, n=name: self._on_controller_status(n, msg), 10)

        self.latest_map = None
        self._map_cell_area = None  # set from the first /map msg's resolution
        self.exploration_complete = False
        self._zero_frontier_streak = 0
        self._last_replan_sim_time = None

        self.latest_victim_prior = None  # Task 3d: /victim_prior OccupancyGrid
        self._victim_prior_cache = {}    # id(frontier) -> [0,1] mean, rebuilt once per cycle

        self.complete_pub = self.create_publisher(String, '/exploration_complete', 10)

        self.create_subscription(OccupancyGrid, '/map', self._on_map, MAP_QOS)
        self.create_subscription(
            OccupancyGrid, '/map_inflated', self._on_map_inflated, MAP_QOS)
        self.create_subscription(
            OccupancyGrid, '/victim_prior', self._on_victim_prior, MAP_QOS)
        self.create_subscription(
            PolygonStamped, '/map_changed_region', self._on_changed_region, 10)
        self.create_timer(self.replan_period, self._replan)
        self.search = None
        if self.mode == 'S1':
            self.search = SearchMap(radius_m=self.get_parameter('search_radius_m').value)
            self.create_timer(1.0, self._mark_searched)

        self.get_logger().info(
            f'coordinator_node up: mode={self.mode} a={self._a()} b={self._b()} '
            f'c={self._c()} d={self._d()} robots={self.robot_names}'
        )

    # ---- mode -> active weights -----------------------------------------
    def _a(self):
        w = self.get_parameter('a').value
        return 0.0 if self.mode in ('B1', 'B3') else w

    def _b(self):
        w = self.get_parameter('b').value
        return 0.0 if self.mode == 'B3' else w

    def _c(self):
        # Task 3: VictimPrior is active for M1 only -- B1 (nearest-frontier)
        # and B3 (random) never use utility terms beyond what defines them,
        # and B2 is *defined* as "info-gain-only, c=0" in the experiment design, not just
        # "c happens to be small".
        w = self.get_parameter('c').value
        return w if self.mode in ('M1', 'S1') else 0.0

    def _d(self):
        w = self.get_parameter('d').value
        return 0.0 if self.mode in ('B1', 'B3') else w

    # ---- ROS callbacks ----------------------------------------------------
    def _on_map(self, msg: OccupancyGrid) -> None:
        # Raw merged grid, used for frontier detection only -- inflating it
        # would corrupt the FREE/UNKNOWN classification frontiers rely on.
        self.latest_map = msg
        self._map_cell_area = msg.info.resolution ** 2
        # Task 5 FIX E: same minimum interval as the timer below (was 0.5 s,
        # looser than replan_period_sec, so this path alone fired _replan()
        # roughly once per sim-second regardless of the intended 2.0 s
        # cadence -- one interval, whichever trigger (map update or timer)
        # comes first).
        now = self.get_clock().now()
        if self._last_replan_sim_time is not None:
            elapsed = (now - self._last_replan_sim_time).nanoseconds / 1e9
            if elapsed < self.replan_period:
                return
        self._replan()

    def _on_map_inflated(self, msg: OccupancyGrid) -> None:
        # Pre-inflated by map_merge_node -- update_map() here just reads the
        # array, no local dilation (see planner.GridPlanner.update_map).
        self.planner.update_map(msg, already_inflated=True)
        self._map_inflated_ready = True

    def _mark_searched(self):
        if not self._startup_gate_passed:
            return
        p = self.planner
        self.search.update_grid(p._blocked, p._unknown, p._res, p._ox, p._oy)
        self._update_robot_poses()
        for rs in self.robots.values():
            if rs.pose is not None:
                self.search.mark(*rs.pose)

    def _search_candidates(self):
        if self.search is None or self.search.searched is None:
            return []
        res = self.latest_map.info.resolution
        full = math.pi * self.info_gain_radius ** 2 / res ** 2
        return self.search.candidates(res, full, self.get_parameter('search_weight').value)

    def _on_victim_prior(self, msg: OccupancyGrid) -> None:
        self.latest_victim_prior = msg

    def _on_changed_region(self, msg: PolygonStamped) -> None:
        # Task 5 FIX B: accumulate since the last cache-invalidation pass --
        # map_merge_node publishes on its own 1 Hz timer, independent of our
        # (now 2.0 s minimum, FIX E) replan cadence, so more than one of
        # these can arrive between cycles.
        if len(msg.polygon.points) < 2:
            return  # 0-point polygon: map_merge_node reporting "no change"
        p0, p1 = msg.polygon.points[0], msg.polygon.points[1]
        self._pending_invalidation_bboxes.append((p0.x, p0.y, p1.x, p1.y))

    def _invalidate_info_gain_cache(self):
        if not self._pending_invalidation_bboxes:
            return
        r = self.info_gain_radius
        to_evict = []
        for (gx, gy) in self._info_gain_cache:
            cx = gx * self._cache_res_m
            cy = gy * self._cache_res_m
            for (bx0, by0, bx1, by1) in self._pending_invalidation_bboxes:
                # circle (centroid, r) vs AABB (changed region), expanded by
                # r -- conservative (may evict a couple of cells more than
                # strictly needed at the box corners), cheap, no false negatives.
                if bx0 - r <= cx <= bx1 + r and by0 - r <= cy <= by1 + r:
                    to_evict.append((gx, gy))
                    break
        for key in to_evict:
            del self._info_gain_cache[key]
        self._pending_invalidation_bboxes = []

    # ---- robot world poses via TF -----------------------------------------
    def _update_robot_poses(self):
        for name, rs in self.robots.items():
            try:
                t = self.tf_buffer.lookup_transform(
                    'world', f'{name}/base_footprint', rclpy.time.Time())
                rs.pose = (t.transform.translation.x, t.transform.translation.y)
            except Exception as e:
                self.get_logger().warn(f'no TF world->{name}/base_footprint yet: {e}')
                rs.pose = None

    # ---- PathCost via ONE wavefront (Dijkstra) per robot per cycle, not one
    #      A* search per (robot, frontier) pair. 3 searches total instead of
    #      3xN -- PathCost for every frontier is then a single array lookup
    #      into that robot's distance field. A frontier a wavefront never
    #      reaches is genuinely unreachable and is recorded explicitly (not
    #      just given a large cost) so it can be excluded from that robot's
    #      column below rather than risk being assigned anyway. -------------
    def _compute_path_costs(self, robot_list, frontiers):
        path_costs = {}
        unreachable = set()
        for r in robot_list:
            pose = self.robots[r].pose
            if pose is None:
                for j in range(len(frontiers)):
                    path_costs[(r, j)] = UNREACHABLE_COST
                    unreachable.add((r, j))
                continue
            field = self.planner.wavefront(pose)
            for j, f in enumerate(frontiers):
                cost = self.planner.cost_at(field, (f.goal_x, f.goal_y))
                if math.isinf(cost):
                    path_costs[(r, j)] = UNREACHABLE_COST
                    unreachable.add((r, j))
                else:
                    path_costs[(r, j)] = cost
        return path_costs, unreachable

    # ---- redundancy: overlap_cells / info_gain_cells against frontiers
    #      already assigned this cycle -- real cell-set intersection, not a
    #      distance proxy, so it's [0,1] by construction (Task 2). --------
    @staticmethod
    def _redundancy(frontier, assigned_cells_union):
        if not assigned_cells_union or not frontier.info_gain_cells:
            return 0.0
        overlap = len(frontier.info_gain_cells & assigned_cells_union)
        return overlap / len(frontier.info_gain_cells)

    def _normalized_components(self, robot, frontier, j, path_costs, redundancy):
        """The four terms, each clamped to [0,1] before weighting -- on raw
        scales InfoGain (~0-20000 cells) and PathCost (~0-28m) were nowhere
        near comparable, so a/b/c/d weren't actually choosing a tradeoff,
        just fighting the scale mismatch. Returns (info_norm, path_norm,
        victim_prior, redundancy_norm, total_U)."""
        cell_area = self._map_cell_area if self._map_cell_area else 0.05 ** 2
        info_gain_max_cells = math.pi * self.info_gain_radius ** 2 / cell_area
        info_norm = max(0.0, min(1.0, frontier.info_gain / info_gain_max_cells))

        path_norm = max(0.0, min(1.0, path_costs[(robot, j)] / WORLD_DIAGONAL_M))

        # Task 3d: mean of the victim prior field over this frontier's own
        # info-gain ray-cast footprint -- already [0,1] by construction
        # (victim_prior_node publishes V/max(1,V.max()) scaled 0-100, we
        # divide back down). Precomputed once per replan cycle in
        # _refresh_victim_prior_cache, not per (robot, frontier) call --
        # each footprint can be tens of thousands of cells and this is
        # evaluated many times per cycle across robots and Hungarian
        # iterations.
        victim_prior = self._victim_prior_cache.get(id(frontier), 0.0)

        redundancy_norm = max(0.0, min(1.0, redundancy))

        a, b, c, d = self._a(), self._b(), self._c(), self._d()
        total = a * info_norm - b * path_norm + c * victim_prior - d * redundancy_norm
        return info_norm, path_norm, victim_prior, redundancy_norm, total

    def _build_utility_matrix(self, robot_list, frontiers, path_costs, redundancy):
        n_r, n_f = len(robot_list), len(frontiers)
        U = [[0.0] * n_f for _ in range(n_r)]
        for i, r in enumerate(robot_list):
            for j, f in enumerate(frontiers):
                *_components, total = self._normalized_components(
                    r, f, j, path_costs, redundancy[j])
                U[i][j] = total
        return U

    def _log_components(self, robot_list, frontiers, path_costs, redundancy):
        for i, r in enumerate(robot_list):
            for j, f in enumerate(frontiers):
                info_n, path_n, victim, red_n, total = self._normalized_components(
                    r, f, j, path_costs, redundancy[j])
                self.get_logger().debug(
                    f'[{self.mode}] {r} f{j}({f.centroid_x:.2f},{f.centroid_y:.2f}): '
                    f'info={info_n:.3f} path={path_n:.3f} victim={victim:.3f} '
                    f'redund={red_n:.3f} U={total:.3f}'
                )

    def _hungarian_assign(self, robot_list, frontiers, path_costs):
        """M1/B1/B2 share this: iterative Hungarian with redundancy scored
        against the previous iteration's provisional assignment (frontiers
        'already assigned this cycle'). Returns (result, U_final) -- Task 5
        FIX D: callers that need a second, constrained assignment (the
        hysteresis "kept" alternative) should slice U_final and run
        linear_sum_assignment directly rather than calling this a second
        time, which would redo the whole REDUNDANCY_ITERATIONS refinement."""
        n_f = len(frontiers)
        redundancy = [0.0] * n_f
        row_ind, col_ind = [], []
        for _ in range(REDUNDANCY_ITERATIONS):
            U = self._build_utility_matrix(robot_list, frontiers, path_costs, redundancy)
            cost = -np.array(U)
            row_ind, col_ind = linear_sum_assignment(cost)
            assigned_idx = set(col_ind.tolist())

            new_redundancy = [0.0] * n_f
            for j in range(n_f):
                others = assigned_idx - {j}
                cells_union = set()
                for j2 in others:
                    cells_union |= frontiers[j2].info_gain_cells
                new_redundancy[j] = self._redundancy(frontiers[j], cells_union)
            redundancy = new_redundancy

        U_final = self._build_utility_matrix(robot_list, frontiers, path_costs, redundancy)
        self._log_components(robot_list, frontiers, path_costs, redundancy)
        result = {}
        for i, j in zip(row_ind, col_ind):
            result[robot_list[i]] = (frontiers[j], U_final[i][j])
        return result, U_final

    # ---- matching a robot's current frontier against the fresh list ------
    def _match_existing(self, rs, frontiers):
        if rs.assigned_frontier is None:
            return None
        fx, fy = rs.assigned_frontier
        best, best_d = None, self.frontier_match_dist
        for f in frontiers:
            d = _dist(fx, fy, f.centroid_x, f.centroid_y)
            if d < best_d:
                best, best_d = f, d
        return best

    # ---- goal dispatch ------------------------------------------------------
    def _publish_path(self, robot, path_world):
        msg = Path()
        msg.header.frame_id = 'world'
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in path_world:
            p = PoseStamped()
            p.header.frame_id = 'world'
            p.pose.position.x = x
            p.pose.position.y = y
            p.pose.orientation.w = 1.0
            msg.poses.append(p)
        self.path_pubs[robot].publish(msg)

    def _send_goal(self, robot, goal_x, goal_y, centroid_x, centroid_y, utility):
        # goal_x/y (pushed past the frontier boundary into unknown space) is
        # what gets published -- driving to the centroid itself (still-sensed
        # free space) is the stall this whole mechanism exists to avoid.
        # centroid_x/y is what gets remembered for matching this assignment
        # against next cycle's fresh frontier list (frontier identity, not
        # drive target -- the pushed goal point can drift more cycle to
        # cycle than the sensed boundary itself does).
        rs = self.robots[robot]
        goal = PoseStamped()
        goal.header.frame_id = 'world'
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x = goal_x
        goal.pose.position.y = goal_y
        goal.pose.orientation.w = 1.0
        self.goal_pubs[robot].publish(goal)

        # Extract the actual path to drive from THIS robot's own wavefront
        # field, recomputed here (cheap -- one Dijkstra, only on an actual
        # reassignment, not every replan cycle; hysteresis-kept robots never
        # reach this line). Using a stale/cached field from earlier in the
        # cycle would reopen the exact coordinator/controller map-snapshot
        # race this mechanism exists to close.
        if rs.pose is not None:
            field = self.planner.wavefront(rs.pose)
            path_world, _length = self.planner.path_from_field(
                field, rs.pose, (goal_x, goal_y))
            if path_world is not None:
                self._publish_path(robot, path_world)
            else:
                # Should be rare: this frontier was scored reachable moments
                # ago in _compute_path_costs against the same map. Possible
                # if the map changed between that check and this dispatch.
                # Not fatal -- goal_pose above still updates rs state; the
                # robot will report path_blocked (no path arrived) and get
                # reassigned next cycle.
                self.get_logger().warn(
                    f'[{self.mode}] {robot}: goal ({goal_x:.2f},{goal_y:.2f}) '
                    f'became unreachable between assignment and path extraction'
                )

        rs.assigned_frontier = (centroid_x, centroid_y)
        rs.assigned_utility = utility
        rs.goal_active = True
        rs.goal_failed = False
        self.get_logger().info(
            f'[{self.mode}] {robot} -> frontier ({centroid_x:.2f},{centroid_y:.2f}) '
            f'goal=({goal_x:.2f},{goal_y:.2f}) U={utility:.3f}'
        )

    def _on_controller_status(self, robot, msg: String) -> None:
        status = msg.data
        rs = self.robots[robot]
        if status == 'goal_reached':
            rs.goal_active = False
            rs.assigned_frontier = None
            rs.assigned_utility = None
        elif status in ('path_blocked', 'no_progress', 'timeout'):
            self.get_logger().warn(
                f'{robot}: controller status={status} -- will be reassigned next replan cycle')
            rs.goal_active = False
            rs.goal_failed = True

    def _cancel_goal(self, robot):
        # No action server to cancel against -- commanding the robot to its
        # own current position makes the controller immediately report
        # goal_reached and stop, which is the "hold position" we want for
        # idle robots (N < 3 case).
        rs = self.robots[robot]
        if rs.pose is not None:
            goal = PoseStamped()
            goal.header.frame_id = 'world'
            goal.header.stamp = self.get_clock().now().to_msg()
            goal.pose.position.x = rs.pose[0]
            goal.pose.position.y = rs.pose[1]
            goal.pose.orientation.w = 1.0
            self.goal_pubs[robot].publish(goal)
            self._publish_path(robot, [rs.pose, rs.pose])
        rs.goal_active = False
        rs.assigned_frontier = None
        rs.assigned_utility = None

    # ---- main replan --------------------------------------------------------
    def _coverage_pct(self):
        """Known (non-UNKNOWN) cells against the fixed world area -- the
        same coarse definition _check_stagnation always used. Not the
        reachability-based coverage_pct_new run_trial.py reports for the
        paper; this one only needs to answer "has anything left the spawn
        bubble yet" cheaply, every replan cycle."""
        a = np.array(self.latest_map.data, dtype=np.int8)
        known = int(np.count_nonzero(a != -1))
        cell_area = self.latest_map.info.resolution ** 2
        return 100.0 * known * cell_area / self.world_area_m2

    def _check_stagnation(self):
        """Log a WARNING (visible to the harness, not silent) if explored
        area hasn't grown by more than stagnation_growth_pct percentage
        points of the world area over the last stagnation_window_sec of sim
        time. This is what caught the near-spawn stall in the first place."""
        coverage_pct = self._coverage_pct()

        now_sec = self.get_clock().now().nanoseconds / 1e9
        self._area_history.append((now_sec, coverage_pct))
        cutoff = now_sec - max(60.0, self.stagnation_window_sec * 2)
        self._area_history = [(t, p) for t, p in self._area_history if t >= cutoff]

        old = None
        for t, p in self._area_history:
            if now_sec - t >= self.stagnation_window_sec:
                old = (t, p)
            else:
                break
        if old is None:
            return
        growth = coverage_pct - old[1]
        if growth < self.stagnation_growth_pct:
            details = '; '.join(
                f'{n}: pose={self.robots[n].pose}, '
                f'assigned_frontier={self.robots[n].assigned_frontier}, '
                f'goal_active={self.robots[n].goal_active}'
                for n in self.robot_names
            )
            self.get_logger().warning(
                f'STAGNATION: coverage grew only {growth:.2f}pp over the last '
                f'{now_sec - old[0]:.1f}s (now {coverage_pct:.2f}%). {details}'
            )

    def _startup_gate_ready(self):
        if not self._map_inflated_ready:
            if not self._startup_gate_logged:
                self.get_logger().info(
                    f'[{self.mode}] readiness gate: waiting for /map_inflated')
                self._startup_gate_logged = True
            return False
        missing_tf = []
        for name in self.robot_names:
            try:
                self.tf_buffer.lookup_transform(
                    'world', f'{name}/base_footprint', rclpy.time.Time())
            except Exception:
                missing_tf.append(name)
        if missing_tf:
            if not self._startup_gate_logged:
                self.get_logger().info(
                    f'[{self.mode}] readiness gate: /map_inflated present, '
                    f'waiting for TF from {missing_tf}')
                self._startup_gate_logged = True
            return False
        # 08-19: /map_inflated existing and TF connecting says the topics
        # are wired up -- it says nothing about whether SLAM/map_merge_node
        # have actually produced a merged map with real content yet.
        # Confirmed live: the coordinator's first replan cycle can pass both
        # checks above against a map that's still almost entirely UNKNOWN
        # (map_merge_node publishes as soon as all 3 /rN/map exist and are
        # non-empty, which can be true after just the very first partial
        # scan), detect_frontiers() then legitimately finds 0 clusters (not
        # a bug in detect_frontiers -- there's genuinely no free/unknown
        # boundary yet), and the coordinator latches exploration_complete
        # permanently at ~1.5% coverage. Requiring a small floor of known
        # FREE cells here blocks the very first replan from running at all
        # until there's real content to detect frontiers against, closing
        # this off before _replan()'s 0-frontier path is ever reached
        # (rather than reacting to it after the fact, which a consecutive-
        # reading streak requirement tried and did not reliably catch --
        # confirmed live, still failed with load settled and the streak
        # fix in place).
        if self.latest_map is None:
            return False
        free_cells = int((np.array(self.latest_map.data, dtype=np.int8) == 0).sum())
        if free_cells < self.min_startup_free_cells:
            if not self._startup_gate_logged:
                self.get_logger().info(
                    f'[{self.mode}] readiness gate: /map_inflated and TF present, '
                    f'waiting for real map content ({free_cells} free cells, '
                    f'need {self.min_startup_free_cells})')
                self._startup_gate_logged = True
            return False
        return True

    def _replan(self):
        if self.latest_map is None:
            return

        if not self._startup_gate_passed:
            if not self._startup_gate_ready():
                return
            self._startup_gate_passed = True
            self.get_logger().info(
                f'[{self.mode}] readiness gate released -- /map_inflated and all '
                f'3 robot TFs present, starting replanning')

        self._check_stagnation()
        self._last_replan_sim_time = self.get_clock().now()

        self._invalidate_info_gain_cache()
        _t0 = time.perf_counter()
        stats = {}
        frontiers = detect_frontiers(
            self.latest_map, min_cluster_cells=self.min_cluster_cells,
            info_gain_radius_m=self.info_gain_radius, n_rays=self.n_rays,
            push_distance_m=self.push_distance_m, robot_radius_m=self.robot_radius_m,
            max_frontiers=self.max_frontiers, info_gain_cache=self._info_gain_cache,
            cache_res_m=self._cache_res_m, cache_max_size=self._cache_max_size,
            stats=stats,
        )
        self._cache_hits_total += stats.get('cache_hits', 0)
        self._cache_misses_total += stats.get('cache_misses', 0)
        if stats.get('cap_bound'):
            self.get_logger().info(
                f'[M1] frontier cap bound: {stats["clusters_before_cap"]} clusters '
                f'-> {stats["clusters_after_cap"]} (max_frontiers={self.max_frontiers})')

        if not frontiers and self._coverage_pct() < self.bootstrap_coverage_threshold_pct:
            # Cold-start deadlock: at spawn the only frontier segment
            # available can be narrower than min_cluster_cells (observed
            # live: 15 cells against a 16-cell threshold), so 0 frontiers
            # survive, no robot is ever assigned anywhere, and the map never
            # grows past its initial bubble -- coverage_pct then stays below
            # the threshold forever, so this only fires while genuinely
            # stuck at spawn, not once real exploration is underway.
            frontiers = detect_frontiers(
                self.latest_map, min_cluster_cells=self.bootstrap_min_cluster_cells,
                info_gain_radius_m=self.info_gain_radius, n_rays=self.n_rays,
                push_distance_m=self.push_distance_m, robot_radius_m=self.robot_radius_m,
                max_frontiers=self.max_frontiers, info_gain_cache=self._info_gain_cache,
                cache_res_m=self._cache_res_m, cache_max_size=self._cache_max_size,
            )
            if frontiers:
                self.get_logger().info(
                    f'[{self.mode}] bootstrap: 0 frontiers at min_cluster_cells='
                    f'{self.min_cluster_cells}, retried at '
                    f'{self.bootstrap_min_cluster_cells} -> {len(frontiers)} found '
                    f'(coverage={self._coverage_pct():.2f}%)')

        if self.profile:
            total_seen = self._cache_hits_total + self._cache_misses_total
            hit_rate = self._cache_hits_total / total_seen if total_seen else 0.0
            self.get_logger().info(
                f'[PROFILE] detect_frontiers: {time.perf_counter() - _t0:.3f}s, '
                f'{len(frontiers)} frontiers, cache_hit_rate={hit_rate:.3f} '
                f'(hits={self._cache_hits_total} misses={self._cache_misses_total})')

        frontiers = frontiers + self._search_candidates()

        if not frontiers:
            # 08-19: a single 0-frontier reading is not trustworthy enough to
            # declare exploration complete and permanently cancel every
            # robot's goal. Confirmed live (12x12 m arena): an occasional
            # race lets the coordinator's very first replan cycle run
            # against a map that's still nearly empty (map_merge_node/SLAM
            # haven't caught up yet, independent of real exploration
            # progress) -- one bad reading at coverage=1.4% was enough to
            # latch exploration_complete and freeze the whole run, on 17/17
            # back-to-back campaign launches, even though a fresh low-load
            # launch of the IDENTICAL config explored normally past 40%
            # coverage. Requiring the SAME 0-frontier verdict on 2
            # consecutive replan cycles (~replan_period_sec apart) costs a
            # true completion nothing but one extra cycle's delay, while
            # filtering out a transient sparse-map blip that self-corrects
            # by the next cycle once the map has actually grown.
            self._zero_frontier_streak += 1
            if self._zero_frontier_streak < 2:
                return
            if not self.exploration_complete:
                self.exploration_complete = True
                sim_t = self.get_clock().now().nanoseconds / 1e9
                msg = String()
                msg.data = f'exploration complete at sim_t={sim_t:.3f}'
                self.complete_pub.publish(msg)
                self.get_logger().info(msg.data)
                for name in self.robot_names:
                    self._cancel_goal(name)
            return
        self._zero_frontier_streak = 0
        self.exploration_complete = False

        self._update_robot_poses()
        available_robots = [n for n in self.robot_names if self.robots[n].pose is not None]
        if not available_robots:
            return

        # a robot whose last goal failed must be reassigned regardless of hysteresis
        for name in available_robots:
            if self.robots[name].goal_failed:
                self.robots[name].assigned_frontier = None

        if self.mode == 'B3':
            self._replan_random(available_robots, frontiers)
            return

        self._replan_utility(available_robots, frontiers)

    def _replan_random(self, robots, frontiers):
        # stability without a utility function: keep whatever's still valid,
        # only touch robots whose frontier vanished or who have none yet.
        still_valid = set()
        for name in robots:
            rs = self.robots[name]
            m = self._match_existing(rs, frontiers)
            if m is not None:
                still_valid.add((round(m.centroid_x, 3), round(m.centroid_y, 3)))
            else:
                rs.assigned_frontier = None

        free_frontiers = [f for f in frontiers
                          if (round(f.centroid_x, 3), round(f.centroid_y, 3)) not in still_valid]
        random.shuffle(free_frontiers)
        needing = [n for n in robots if self.robots[n].assigned_frontier is None]
        for name, f in zip(needing, free_frontiers):
            self._send_goal(name, f.goal_x, f.goal_y, f.centroid_x, f.centroid_y, 0.0)
        for name in needing[len(free_frontiers):]:
            self._cancel_goal(name)  # N < 3: idle, hold position

    def _refresh_victim_prior_cache(self, frontiers):
        """VictimPrior(f) = mean of the prior field V over the same cells
        frontier.info_gain_cells already names (the info-gain ray-cast
        footprint, reused rather than casting a second time). Computed once
        per replan cycle, keyed by id(frontier) since FrontierCluster isn't
        hashable and these are the same live objects across every call this
        cycle (the free-robot subset in _replan_utility is a sublist of the
        same objects, not copies)."""
        self._victim_prior_cache = {}
        if self.latest_victim_prior is None or self.latest_map is None:
            return

        prior_msg = self.latest_victim_prior
        pres = prior_msg.info.resolution
        p_ox = prior_msg.info.origin.position.x
        p_oy = prior_msg.info.origin.position.y
        ph, pw = prior_msg.info.height, prior_msg.info.width
        pdata = np.array(prior_msg.data, dtype=np.float64).reshape(ph, pw)

        map_res = self.latest_map.info.resolution
        map_ox = self.latest_map.info.origin.position.x
        map_oy = self.latest_map.info.origin.position.y

        for f in frontiers:
            if not f.info_gain_cells:
                self._victim_prior_cache[id(f)] = 0.0
                continue
            rows = np.fromiter((rc[0] for rc in f.info_gain_cells), dtype=np.int64,
                                count=len(f.info_gain_cells))
            cols = np.fromiter((rc[1] for rc in f.info_gain_cells), dtype=np.int64,
                                count=len(f.info_gain_cells))
            wx = map_ox + (cols + 0.5) * map_res
            wy = map_oy + (rows + 0.5) * map_res
            p_col = np.floor((wx - p_ox) / pres).astype(np.int64)
            p_row = np.floor((wy - p_oy) / pres).astype(np.int64)
            valid = (p_row >= 0) & (p_row < ph) & (p_col >= 0) & (p_col < pw)
            if not np.any(valid):
                self._victim_prior_cache[id(f)] = 0.0
                continue
            values = pdata[p_row[valid], p_col[valid]] / 100.0  # published 0-100 -> [0,1]
            self._victim_prior_cache[id(f)] = float(np.mean(values))

    def _replan_utility(self, robots, frontiers):
        _t0 = time.perf_counter()
        self._refresh_victim_prior_cache(frontiers)
        _t1 = time.perf_counter()

        # cache PathCost per (robot, frontier) exactly once this cycle --
        # 3 wavefronts total (one per robot), not 3xN A* searches.
        path_costs, unreachable = self._compute_path_costs(robots, frontiers)
        _t2 = time.perf_counter()

        unconstrained, U_final = self._hungarian_assign(robots, frontiers, path_costs)
        _t3 = time.perf_counter()
        total_new = sum(u for (_, u) in unconstrained.values())

        # constrained: robots with a still-valid current frontier are pinned to it.
        # Task 5 FIX D: pinned utility and the free-robot "kept" alternative
        # both read off U_final (already computed above) instead of
        # rebuilding a utility matrix / re-solving Hungarian a second time --
        # same cost matrix, same result, half the solve cost per cycle.
        pinned = {}
        free_robots = []
        for name in robots:
            rs = self.robots[name]
            m = self._match_existing(rs, frontiers)
            if m is not None and not rs.goal_failed:
                i = robots.index(name)
                j = frontiers.index(m)
                pinned[name] = (m, U_final[i][j])
            else:
                free_robots.append(name)

        if free_robots:
            free_frontier_idx = [j for j, f in enumerate(frontiers)
                                 if f not in [m for (m, _) in pinned.values()]]
            free_assignment = {}
            if free_frontier_idx:
                row_idx = [robots.index(r) for r in free_robots]
                sub_U = np.array([[U_final[i][j] for j in free_frontier_idx] for i in row_idx])
                sub_row_ind, sub_col_ind = linear_sum_assignment(-sub_U)
                for ri, ci in zip(sub_row_ind, sub_col_ind):
                    f = frontiers[free_frontier_idx[ci]]
                    free_assignment[free_robots[ri]] = (f, float(sub_U[ri][ci]))
        else:
            free_assignment = {}
        _t4 = time.perf_counter()

        if self.profile:
            self.get_logger().info(
                f'[PROFILE] victim_prior_cache={_t1-_t0:.3f}s path_costs={_t2-_t1:.3f}s '
                f'hungarian_unconstrained={_t3-_t2:.3f}s free_assignment={_t4-_t3:.3f}s '
                f'({len(robots)}r x {len(frontiers)}f)')

        total_kept = sum(u for (_, u) in pinned.values()) + \
            sum(u for (_, u) in free_assignment.values())

        # Utilities here are usually negative (U = -b*PathCost dominates for
        # most weight choices), so a *= (1+margin) scaling flips sign of the
        # effect: it needed to be a magnitude-relative threshold on the
        # improvement, not a multiplicative scaling of a possibly-negative
        # total. Confirmed by hand: with the old formula, a *perfectly tied*
        # total_new == total_kept == -0.675 registered as "> -0.675*1.15
        # (=-0.776)" and triggered a reassignment every single cycle even
        # though nothing had changed, which defeats the whole point of
        # hysteresis (goal churn / redundant replanning on every cycle).
        improvement = total_new - total_kept
        threshold = self.hysteresis_margin * max(abs(total_kept), abs(total_new), 1e-6)
        use_unconstrained = improvement > threshold

        if use_unconstrained:
            final = unconstrained
            self.get_logger().info(
                f'[{self.mode}] reassignment accepted: improvement={improvement:.4f} '
                f'> threshold={threshold:.4f} (total_new={total_new:.3f}, total_kept={total_kept:.3f})'
            )
        else:
            final = dict(pinned)
            final.update(free_assignment)
            self.get_logger().info(
                f'[{self.mode}] reassignment REJECTED by hysteresis margin: '
                f'improvement={improvement:.4f} <= threshold={threshold:.4f} '
                f'(total_new={total_new:.3f}, total_kept={total_kept:.3f})'
            )

        assigned_robots = set(final.keys())
        for name in robots:
            if name not in assigned_robots:
                self._cancel_goal(name)  # N < 3: idle, hold position
                continue
            f, u = final[name]
            j = frontiers.index(f)
            if (name, j) in unreachable:
                # Hungarian is forced to produce a complete matching even when
                # every option for this robot is UNREACHABLE_COST -- catch
                # that here rather than sending it toward a frontier its own
                # wavefront never reached. Idle beats a goal it can't arrive at.
                self.get_logger().info(
                    f'[{self.mode}] {name}: no reachable frontier this cycle, idling'
                )
                self._cancel_goal(name)
                continue
            rs = self.robots[name]
            # A robot kept on its existing pin (hysteresis held, goal still in
            # flight) does not need a new goal sent -- centroids drift a few
            # cm cycle to cycle as the map fills in, so comparing coordinates
            # would resend every cycle and defeat the point of hysteresis.
            was_kept = (not use_unconstrained) and (name in pinned) and rs.goal_active
            if was_kept:
                rs.assigned_frontier = (f.centroid_x, f.centroid_y)
                rs.assigned_utility = u
                continue
            self._send_goal(name, f.goal_x, f.goal_y, f.centroid_x, f.centroid_y, u)


def main():
    # Task 5 FIX F: tf2_ros.TransformListener already puts its own /tf and
    # /tf_static subscriptions in a dedicated ReentrantCallbackGroup (see
    # tf2_ros/transform_listener.py) precisely so TF intake isn't blocked by
    # other callbacks in the same group -- but that only matters with an
    # executor that can actually run more than one callback at a time. A
    # plain rclpy.spin() defaults to a SingleThreadedExecutor, which drains
    # one callback queue at a time regardless of grouping, so a slow
    # _replan() (in the node's default mutually-exclusive group) still fully
    # blocked TF intake -- the direct cause of the "extrapolation into the
    # past" errors under load. MultiThreadedExecutor lets the TF group's
    # thread keep the buffer current while _replan() runs on another.
    rclpy.init()
    node = CoordinatorNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
