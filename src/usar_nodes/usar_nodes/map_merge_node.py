"""Merges the three robots' slam_toolbox grids into one /map.

Uses KNOWN initial poses (config/deploy_poses.yaml -- the same file the spawn
launch file uses, not a second copy) rather than scan-matching registration:
robots deploy from a common staging point, so world -> rN/map is exactly the
robot's spawn pose. This is the realistic-for-USAR assumption stated in the
architecture doc and must be stated as such in the paper.

Cell priority when grids disagree: OCCUPIED > FREE > UNKNOWN. A false free
cell can send a rescue team into rubble; a false occupied cell only costs a
detour. That asymmetry is deliberate, not an oversight.
"""
import math

import numpy as np
import rclpy
import tf2_ros
import yaml
from geometry_msgs.msg import Point32, PolygonStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scipy.ndimage import binary_dilation
from tf2_ros import StaticTransformBroadcaster

MAP_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    depth=1,
)

OCCUPIED = 100
FREE = 0
UNKNOWN = -1


class MapMergeNode(Node):

    def __init__(self):
        super().__init__('map_merge_node')
        self.declare_parameter('deploy_poses_yaml', '')
        self.declare_parameter('robot_names', ['r0', 'r1', 'r2'])
        self.declare_parameter('publish_rate_hz', 1.0)
        self.declare_parameter('grid_pad_m', 1.0)
        self.declare_parameter('robot_radius_m', 0.15)
        self.declare_parameter('planning_resolution_m', 0.20)
        self.declare_parameter('world_size_m', 12.0)  # 08-19: 12x12 m (was 20x20)
        self.declare_parameter('map_resolution_m', 0.05)
        # True (published behaviour): once ANY robot has reported a cell
        # occupied it stays occupied for the rest of the run, even after that
        # robot's own map clears it. Robots see each other's lidar housings,
        # so a passing teammate can leave a permanent phantom wall.
        # False: fuse only the latest map from each robot, so a cell clears as
        # soon as no robot still believes it is occupied.
        self.declare_parameter('latch_occupied', True)
        # True: floor a robot has driven over is free, whatever the scans say.
        # Teammates show up in each other's scans, and slam_toolbox keeps some
        # of those hits, so clearing the latch alone does not remove them.
        self.declare_parameter('clear_traversed', False)

        poses_path = self.get_parameter('deploy_poses_yaml').value
        self._robot_names = list(self.get_parameter('robot_names').value)
        self._pad = self.get_parameter('grid_pad_m').value
        self._robot_radius = self.get_parameter('robot_radius_m').value
        self._planning_res = self.get_parameter('planning_resolution_m').value
        self._world_size = self.get_parameter('world_size_m').value
        self._map_res = self.get_parameter('map_resolution_m').value
        self._latch_occupied = self.get_parameter('latch_occupied').value

        with open(poses_path) as f:
            poses = yaml.safe_load(f)['robots']

        # world -> rN/map static transform: robots share a staging point, so
        # rN/map (origin = robot's pose at first scan) equals the known spawn pose.
        self._robot_tf = {}
        transforms = []
        broadcaster = StaticTransformBroadcaster(self)
        for name in self._robot_names:
            p = poses[name]
            yaw = p['yaw']
            self._robot_tf[name] = (math.cos(yaw), math.sin(yaw), p['x'], p['y'])

            t = TransformStamped()
            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id = 'world'
            t.child_frame_id = f'{name}/map'
            t.transform.translation.x = float(p['x'])
            t.transform.translation.y = float(p['y'])
            t.transform.translation.z = float(p['z'])
            t.transform.rotation.z = math.sin(yaw / 2.0)
            t.transform.rotation.w = math.cos(yaw / 2.0)
            transforms.append(t)
        broadcaster.sendTransform(transforms)
        self._static_tf_broadcaster = broadcaster  # keep alive

        # Readiness gate (08-18): publish nothing until all 3 robots' /rN/map
        # exist AND are non-empty (not still all-UNKNOWN) -- publishing a
        # partial/empty merge let downstream consumers (coordinator's
        # wavefront, each controller's A*) start reasoning about a map that
        # wasn't actually assembled yet.
        self._startup_gate_passed = False
        self._startup_gate_logged = False

        self._latest = {name: None for name in self._robot_names}
        for name in self._robot_names:
            self.create_subscription(
                OccupancyGrid, f'/{name}/map',
                lambda msg, n=name: self._on_map(n, msg), MAP_QOS,
            )

        # Task 1(d): pre-allocate the full 20x20 m world extent at startup
        # instead of lazily growing from the first small scan bubble --
        # growth means reallocation + a full recopy on every expansion,
        # which was a real cost as robots explored outward. _ensure_bounds
        # below is now normally a same-shape no-op for this world; it's kept
        # as a defensive fallback in case a future world exceeds this extent.
        half = self._world_size / 2.0
        n_cells = max(1, int(math.ceil(self._world_size / self._map_res)))
        self._merged = np.full((n_cells, n_cells), UNKNOWN, dtype=np.int8)
        self._res = self._map_res
        self._origin_x = -half
        self._origin_y = -half

        self._map_pub = self.create_publisher(OccupancyGrid, '/map', MAP_QOS)
        self._inflated_pub = self.create_publisher(OccupancyGrid, '/map_inflated', MAP_QOS)
        # Task 5 FIX B: which world-frame region changed this cycle, so
        # coordinator_node can invalidate only the info_gain cache entries
        # that overlap it instead of re-raycasting every frontier every
        # replan. Plain world-frame AABB as two corner points, not a new
        # message package -- PolygonStamped already exists in geometry_msgs.
        self._driven = set()   # 0.05 m world cells robot centres have crossed
        if self.get_parameter('clear_traversed').value:
            self.tf_buffer = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
            self.create_timer(0.2, self._record_poses)
        self._changed_region_pub = self.create_publisher(
            PolygonStamped, '/map_changed_region', 10)
        rate = self.get_parameter('publish_rate_hz').value
        self.create_timer(1.0 / rate, self._merge_and_publish)

        self.get_logger().info(
            f'map_merge_node up: robots={self._robot_names}, '
            f'poses from {poses_path}'
        )

    def _record_poses(self):
        for name in self._robot_names:
            try:
                t = self.tf_buffer.lookup_transform(
                    'world', f'{name}/base_footprint', rclpy.time.Time()).transform.translation
            except Exception:
                continue   # SLAM not up yet
            self._driven.add((round(t.x / 0.05), round(t.y / 0.05)))

    def _clear_driven(self):
        if not self._driven:
            return
        h, w = self._merged.shape
        xy = np.array(sorted(self._driven)) * 0.05
        c = np.floor((xy[:, 0] - self._origin_x) / self._res).astype(int)
        r = np.floor((xy[:, 1] - self._origin_y) / self._res).astype(int)
        ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        n = int(round(self._robot_radius / self._res))
        yy, xx = np.ogrid[-n:n + 1, -n:n + 1]
        track = np.zeros((h, w), dtype=bool)
        track[r[ok], c[ok]] = True
        track = binary_dilation(track, structure=xx * xx + yy * yy <= n * n)
        self._merged[track & (self._merged == OCCUPIED)] = FREE

    def _on_map(self, name, msg):
        self._latest[name] = msg

    def _world_corners(self, name, msg):
        cth, sth, tx, ty = self._robot_tf[name]
        ox = msg.info.origin.position.x
        oy = msg.info.origin.position.y
        w = msg.info.width * msg.info.resolution
        h = msg.info.height * msg.info.resolution
        corners = [(ox, oy), (ox + w, oy), (ox, oy + h), (ox + w, oy + h)]
        world = []
        for lx, ly in corners:
            wx = cth * lx - sth * ly + tx
            wy = sth * lx + cth * ly + ty
            world.append((wx, wy))
        return world

    def _ensure_bounds(self, min_x, max_x, min_y, max_y, res):
        min_x -= self._pad
        min_y -= self._pad
        max_x += self._pad
        max_y += self._pad

        if self._merged is None:
            w = max(1, int(math.ceil((max_x - min_x) / res)))
            h = max(1, int(math.ceil((max_y - min_y) / res)))
            self._merged = np.full((h, w), UNKNOWN, dtype=np.int8)
            self._res = res
            self._origin_x = min_x
            self._origin_y = min_y
            return

        cur_h, cur_w = self._merged.shape
        cur_max_x = self._origin_x + cur_w * res
        cur_max_y = self._origin_y + cur_h * res

        new_min_x = min(self._origin_x, min_x)
        new_min_y = min(self._origin_y, min_y)
        new_max_x = max(cur_max_x, max_x)
        new_max_y = max(cur_max_y, max_y)

        if (new_min_x == self._origin_x and new_min_y == self._origin_y
                and new_max_x == cur_max_x and new_max_y == cur_max_y):
            return  # current grid already covers the new data

        new_w = max(1, int(math.ceil((new_max_x - new_min_x) / res)))
        new_h = max(1, int(math.ceil((new_max_y - new_min_y) / res)))
        new_grid = np.full((new_h, new_w), UNKNOWN, dtype=np.int8)

        off_x = int(round((self._origin_x - new_min_x) / res))
        off_y = int(round((self._origin_y - new_min_y) / res))
        new_grid[off_y:off_y + cur_h, off_x:off_x + cur_w] = self._merged

        self._merged = new_grid
        self._origin_x = new_min_x
        self._origin_y = new_min_y

    def _startup_gate_ready(self, received):
        missing = [n for n in self._robot_names if n not in received]
        if missing:
            if not self._startup_gate_logged:
                self.get_logger().info(
                    f'map_merge_node: readiness gate: waiting for /rN/map from {missing}')
                self._startup_gate_logged = True
            return False
        empty = [n for n, m in received.items()
                 if not (np.array(m.data, dtype=np.int8) != UNKNOWN).any()]
        if empty:
            if not self._startup_gate_logged:
                self.get_logger().info(
                    f'map_merge_node: readiness gate: all 3 /rN/map topics present '
                    f'but still empty (all-UNKNOWN) from {empty}')
                self._startup_gate_logged = True
            return False
        return True

    def _merge_and_publish(self):
        received = {n: m for n, m in self._latest.items() if m is not None}
        if not received:
            return

        if not self._startup_gate_passed:
            if not self._startup_gate_ready(received):
                return
            self._startup_gate_passed = True
            self.get_logger().info(
                'map_merge_node: readiness gate released -- all 3 /rN/map non-empty, '
                'publishing')

        res = next(iter(received.values())).info.resolution
        for name, msg in received.items():
            if abs(msg.info.resolution - res) > 1e-6:
                self.get_logger().warn(
                    f'{name}/map resolution {msg.info.resolution} != {res}: '
                    'merge will be misaligned.'
                )

        min_x = min_y = math.inf
        max_x = max_y = -math.inf
        for name, msg in received.items():
            for wx, wy in self._world_corners(name, msg):
                min_x, max_x = min(min_x, wx), max(max_x, wx)
                min_y, max_y = min(min_y, wy), max(max_y, wy)

        prev_origin = (self._origin_x, self._origin_y)
        prev_shape = None if self._merged is None else self._merged.shape
        self._ensure_bounds(min_x, max_x, min_y, max_y, res)
        reallocated = (
            self._merged.shape != prev_shape
            or (self._origin_x, self._origin_y) != prev_origin
        )

        previous = None
        if not self._latch_occupied:
            previous = self._merged
            self._merged = np.full_like(previous, UNKNOWN)

        changed_bbox = None
        for name, msg in received.items():
            bbox = self._merge_one(name, msg)
            if bbox is None:
                continue
            if changed_bbox is None:
                changed_bbox = list(bbox)
            else:
                changed_bbox[0] = min(changed_bbox[0], bbox[0])
                changed_bbox[1] = min(changed_bbox[1], bbox[1])
                changed_bbox[2] = max(changed_bbox[2], bbox[2])
                changed_bbox[3] = max(changed_bbox[3], bbox[3])

        self._clear_driven()

        if previous is not None:
            # _merge_one compared against a blank grid; redo it against last cycle's.
            rows, cols = np.nonzero(self._merged != previous)
            changed_bbox = None if not rows.size else [
                self._origin_x + cols.min() * self._res,
                self._origin_y + rows.min() * self._res,
                self._origin_x + (cols.max() + 1) * self._res,
                self._origin_y + (rows.max() + 1) * self._res]

        if reallocated:
            # Origin/shape shift invalidates absolute-world-coordinate cache
            # keys everywhere, not just where cells actually changed value --
            # signal that by covering the whole new grid extent, reusing the
            # same bbox-intersection invalidation path rather than a special case.
            h, w = self._merged.shape
            changed_bbox = [self._origin_x, self._origin_y,
                             self._origin_x + w * self._res, self._origin_y + h * self._res]

        self._publish()
        self._publish_inflated()
        self._publish_changed_region(changed_bbox)

    def _merge_one(self, name, msg):
        cth, sth, tx, ty = self._robot_tf[name]
        w, h = msg.info.width, msg.info.height
        res = msg.info.resolution
        ox = msg.info.origin.position.x
        oy = msg.info.origin.position.y

        data = np.array(msg.data, dtype=np.int8).reshape(h, w)

        cols = np.arange(w)
        rows = np.arange(h)
        lx = ox + (cols + 0.5) * res            # (w,)
        ly = oy + (rows + 0.5) * res             # (h,)
        lx_grid, ly_grid = np.meshgrid(lx, ly)   # (h, w) each

        wx = cth * lx_grid - sth * ly_grid + tx
        wy = sth * lx_grid + cth * ly_grid + ty

        gx = np.floor((wx - self._origin_x) / self._res).astype(np.int64)
        gy = np.floor((wy - self._origin_y) / self._res).astype(np.int64)

        mh, mw = self._merged.shape
        valid = (gx >= 0) & (gx < mw) & (gy >= 0) & (gy < mh)

        occ = valid & (data == OCCUPIED)
        free = valid & (data == FREE)
        # UNKNOWN cells never overwrite anything -- lowest priority, skip entirely.

        gy_occ, gx_occ = gy[occ], gx[occ]
        changed_occ = self._merged[gy_occ, gx_occ] != OCCUPIED
        self._merged[gy_occ, gx_occ] = OCCUPIED

        gy_free, gx_free = gy[free], gx[free]
        cur = self._merged[gy_free, gx_free]
        keep = cur != OCCUPIED   # occupied wins over free from another robot
        changed_free = keep & (cur != FREE)
        self._merged[gy_free[keep], gx_free[keep]] = FREE

        changed_gy = np.concatenate([gy_occ[changed_occ], gy_free[changed_free]])
        changed_gx = np.concatenate([gx_occ[changed_occ], gx_free[changed_free]])
        if changed_gy.size == 0:
            return None
        min_gx, max_gx = int(changed_gx.min()), int(changed_gx.max())
        min_gy, max_gy = int(changed_gy.min()), int(changed_gy.max())
        return (
            self._origin_x + min_gx * self._res,
            self._origin_y + min_gy * self._res,
            self._origin_x + (max_gx + 1) * self._res,
            self._origin_y + (max_gy + 1) * self._res,
        )

    def _publish(self):
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.info.resolution = self._res
        h, w = self._merged.shape
        msg.info.width = w
        msg.info.height = h
        msg.info.origin.position.x = self._origin_x
        msg.info.origin.position.y = self._origin_y
        msg.info.origin.orientation.w = 1.0
        msg.data = self._merged.flatten().tolist()
        self._map_pub.publish(msg)

    @staticmethod
    def _downsample(arr, factor):
        """Aggregate factor x factor blocks: OCCUPIED > UNKNOWN > FREE, same
        priority principle as the merge itself -- coarsening must never
        hide an obstacle or manufacture certainty that isn't there."""
        h, w = arr.shape
        pad_h, pad_w = (-h) % factor, (-w) % factor
        if pad_h or pad_w:
            arr = np.pad(arr, ((0, pad_h), (0, pad_w)), constant_values=UNKNOWN)
        h2, w2 = arr.shape
        blocks = arr.reshape(h2 // factor, factor, w2 // factor, factor)
        occ = (blocks == OCCUPIED).any(axis=(1, 3))
        unk = (blocks == UNKNOWN).any(axis=(1, 3))
        return np.where(occ, OCCUPIED, np.where(unk, UNKNOWN, FREE)).astype(np.int8)

    def _publish_inflated(self):
        # Computed ONCE here per map update, not once per (robot, frontier)
        # PathCost query -- every consumer (coordinator's wavefronts, each
        # controller's A*) subscribes to this instead of inflating locally.
        #
        # Deliberately coarser than the 0.05 m merged /map: a single
        # wavefront (full single-source Dijkstra, not a targeted A*) over a
        # large 0.05 m grid measured 2-3 s wall-clock in isolation, and
        # three of those per coordinator replan cycle dropped RTF to
        # ~0.1. Downsampling by 2x cuts cell count 4x before the search ever
        # runs. Frontier detection and the published /map stay at 0.05 m --
        # only the planning input is coarsened.
        factor = max(1, round(self._planning_res / self._res))
        planning_grid = self._downsample(self._merged, factor) if factor > 1 else self._merged
        planning_res = self._res * factor

        occupied = planning_grid == OCCUPIED
        radius_cells = max(1, int(math.ceil(self._robot_radius / planning_res)))
        yy, xx = np.ogrid[-radius_cells:radius_cells + 1, -radius_cells:radius_cells + 1]
        disk = (xx * xx + yy * yy) <= radius_cells * radius_cells
        blocked = binary_dilation(occupied, structure=disk)

        inflated = np.where(blocked, OCCUPIED,
                             np.where(planning_grid == UNKNOWN, UNKNOWN, FREE)).astype(np.int8)

        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.info.resolution = planning_res
        h, w = inflated.shape
        msg.info.width = w
        msg.info.height = h
        msg.info.origin.position.x = self._origin_x
        msg.info.origin.position.y = self._origin_y
        msg.info.origin.orientation.w = 1.0
        msg.data = inflated.flatten().tolist()
        self._inflated_pub.publish(msg)

    def _publish_changed_region(self, bbox):
        # bbox is (min_x, min_y, max_x, max_y) in world coords, or None if
        # nothing changed this cycle -- an empty (0-point) polygon signals
        # "no invalidation needed" rather than skipping the publish, so a
        # subscriber can tell "no change" apart from "haven't received one yet".
        msg = PolygonStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        if bbox is not None:
            min_x, min_y, max_x, max_y = bbox
            msg.polygon.points = [
                Point32(x=float(min_x), y=float(min_y), z=0.0),
                Point32(x=float(max_x), y=float(max_y), z=0.0),
            ]
        self._changed_region_pub.publish(msg)


def main():
    rclpy.init()
    node = MapMergeNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
