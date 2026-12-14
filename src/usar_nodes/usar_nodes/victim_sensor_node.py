"""Simulates one robot's acoustic/CO2 victim sniffer (Task 3b).

Not a perfect oracle: detection is range+LOS gated and probabilistic, the
reported position is noisy, and the sensor occasionally lies (false
positives). A perfect sensor would make the victim-prior contribution
trivial to score well on -- the noise is the point.

One instance per robot (namespaced via the 'robot_name' param, same launch
pattern as controller_node), 2 Hz. Publishes plain geometry_msgs/PoseArray
on /rN/victim_detections -- real hits and false positives are
indistinguishable in the published message (that's realistic: the
downstream victim_prior_node can't know which is which either, only that
detections cluster or don't). This node's own log lines *do* tag ground
truth for verification purposes (Task 3e) -- that tagging never reaches
the topic.
"""
import math
import os
import random

import numpy as np
import rclpy
import tf2_ros
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose, PoseArray
from rclpy.node import Node

from usar_nodes import ground_truth_map as gtm


class VictimSensorNode(Node):

    def __init__(self):
        super().__init__('victim_sensor_node')
        self.declare_parameter('robot_name', 'r0')
        self.declare_parameter('victims_yaml', '')
        self.declare_parameter('world_sdf', '')
        self.declare_parameter('rate_hz', 2.0)
        # 08-21: was 5.0 (set for the original 20x20m arena, never rescaled
        # after the 12x12m shrink -- see exploration.launch.py's override,
        # which must stay in sync with this default).
        self.declare_parameter('detection_range_m', 2.0)
        self.declare_parameter('false_positive_rate_hz', 0.02)
        self.declare_parameter('true_map_resolution_m', 0.05)
        self.declare_parameter('world_size_m', 12.0)  # 08-19: 12x12 m (was 20x20)
        self.declare_parameter('seed', 0)

        self.robot_name = self.get_parameter('robot_name').value
        self.r_det = self.get_parameter('detection_range_m').value
        self.fp_rate = self.get_parameter('false_positive_rate_hz').value
        rate_hz = self.get_parameter('rate_hz').value
        self._period = 1.0 / rate_hz

        # Task 5: reproducible-per-seed noise/false-positive sampling. Offset
        # by robot_name so the 3 robots don't sample identical sequences --
        # same base seed, different stream.
        base_seed = self.get_parameter('seed').value
        robot_offset = sum(ord(c) for c in self.robot_name)
        self._rng_seed = base_seed * 1000 + robot_offset
        random.seed(self._rng_seed)
        np.random.seed(self._rng_seed % (2 ** 32 - 1))

        victims_path = self.get_parameter('victims_yaml').value
        if not victims_path:
            victims_path = os.path.join(
                get_package_share_directory('usar_sim'), 'config', 'victims.yaml')
        with open(victims_path) as f:
            self.victims = yaml.safe_load(f)['victims']

        sdf_path = self.get_parameter('world_sdf').value
        if not sdf_path:
            sdf_path = os.path.join(
                get_package_share_directory('usar_sim'), 'worlds', 'usar_world.sdf')
        res = self.get_parameter('true_map_resolution_m').value
        world_size = self.get_parameter('world_size_m').value
        self._true_grid, self._true_ox, self._true_oy = gtm.load_true_grid(
            sdf_path, res, world_size)
        self._true_res = res

        # World-frame pose via TF, NOT raw /rN/odom -- odom is a local,
        # zeroed-at-spawn frame (confirmed by controller_node/coordinator_node,
        # both of which only ever read odom for velocity and get position from
        # `world -> rN/base_footprint`). Victim positions in victims.yaml are
        # world-frame; comparing them against raw odom silently offsets every
        # distance by the robot's spawn translation.
        self._pose = None  # (x, y), set once the TF lookup first succeeds
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.pub = self.create_publisher(
            PoseArray, f'/{self.robot_name}/victim_detections', 10)

        self.create_timer(self._period, self._tick)

        self.get_logger().info(
            f'victim_sensor_node up for {self.robot_name}: '
            f'{len(self.victims)} victims loaded from {victims_path}, '
            f'R_det={self.r_det}, fp_rate={self.fp_rate}/s'
        )

    def _update_pose(self):
        try:
            t = self.tf_buffer.lookup_transform(
                'world', f'{self.robot_name}/base_footprint', rclpy.time.Time())
            self._pose = (t.transform.translation.x, t.transform.translation.y)
        except Exception:
            self._pose = None

    def _los_clear(self, x0, y0, x1, y1):
        return gtm.los_clear(self._true_grid, self._true_ox, self._true_oy,
                              self._true_res, x0, y0, x1, y1)

    def _random_free_point_within(self, cx, cy, radius, max_attempts=50):
        for _ in range(max_attempts):
            angle = random.uniform(0.0, 2.0 * math.pi)
            r = radius * math.sqrt(random.uniform(0.0, 1.0))
            x, y = cx + r * math.cos(angle), cy + r * math.sin(angle)
            row, col = gtm.world_to_cell(x, y, self._true_ox, self._true_oy, self._true_res)
            h, w = self._true_grid.shape
            if 0 <= row < h and 0 <= col < w and self._true_grid[row, col] == gtm.FREE:
                return x, y
        return None

    def _tick(self):
        self._update_pose()
        if self._pose is None:
            return
        rx, ry = self._pose
        sim_t = self.get_clock().now().nanoseconds / 1e9

        poses = []

        for v in self.victims:
            vx, vy = v['x'], v['y']
            d = math.hypot(vx - rx, vy - ry)
            if d >= self.r_det:
                continue
            if not self._los_clear(rx, ry, vx, vy):
                continue
            p = max(0.1, min(0.95, 1.0 - d / self.r_det))
            if random.random() >= p:
                continue
            sigma = 0.15 + 0.10 * d
            nx, ny = np.random.normal(0.0, sigma, size=2)
            rep_x, rep_y = vx + nx, vy + ny
            self.get_logger().info(
                f'[{self.robot_name}] DETECT {v["id"]} true=({vx:.2f},{vy:.2f}) '
                f'd={d:.2f} p={p:.2f} reported=({rep_x:.2f},{rep_y:.2f}) t={sim_t:.2f}'
            )
            poses.append((rep_x, rep_y))

        expected = self.fp_rate * self._period
        n_fp = np.random.poisson(expected)
        for _ in range(n_fp):
            pt = self._random_free_point_within(rx, ry, self.r_det)
            if pt is None:
                continue
            fx, fy = pt
            self.get_logger().info(
                f'[{self.robot_name}] FALSE_POSITIVE pos=({fx:.2f},{fy:.2f}) t={sim_t:.2f}'
            )
            poses.append((fx, fy))

        msg = PoseArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        for (x, y) in poses:
            pose = Pose()
            pose.position.x = x
            pose.position.y = y
            pose.orientation.w = 1.0
            msg.poses.append(pose)
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = VictimSensorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
