"""Pure-pursuit path follower, one per robot, replacing Nav2's
controller_server + planner_server + bt_navigator for that robot.

Does NOT plan. It pure-pursuits whatever path arrives on /rN/path, computed
by coordinator_node from the same wavefront field that scored this frontier's
PathCost -- there used to be a second, independent planner.GridPlanner A*
here, re-deciding reachability against this node's own, separately-updated
/map_inflated snapshot. That let the coordinator's assignment decision and
this node's own plan attempt disagree about whether a goal was reachable
(most often right at a frontier's boundary cell, which is exactly the kind
of cell most likely to flip FREE/UNKNOWN/OCCUPIED as the map keeps merging
between the two), which showed up as high-frequency no_path/reassignment
churn and stalled coverage in practice. Now there is exactly one planner
(the coordinator's), so that disagreement cannot happen by construction.
This node keeps a GridPlanner purely as a cheap "has the map changed under
me" check (is_path_blocked), not to re-plan.

Reports terminal status (goal_reached / path_blocked / no_progress / timeout)
on /rN/controller_status so the coordinator can reassign a stuck robot --
plain std_msgs/String, no custom message.

Publishes /rN/cmd_vel_raw into the existing cmd_vel_watchdog, not directly
to the gz-bound cmd_vel topic.

safe_drive (default False, the behaviour of every campaign before it) keeps
the robot off walls. Without it, a target nearly behind the robot gives a
steering command near zero and a forward command of 0.12 m/s, so the robot
drives metres the wrong way; lookahead also cuts corners. In Gazebo that
ended with robots pushing against walls with spinning wheels, which broke
odometry and then SLAM. With it: turn on the spot until roughly facing the
target, aim only along clear lines, and use the lidar to slow down, stop and
back off before contact. Each robot also starts by driving startup_drive_m
straight ahead: slam_toolbox ignores new scans until a robot has moved 0.27 m
(turning does not count), so first goals closer than that leave the map, and
therefore the goals, unchanged for the whole trial.
"""
import math

import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from usar_nodes.planner import GridPlanner

MAP_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    depth=1,
)


def forward_clearance(points, body_radius, margin):
    """Distance a round robot can drive along +x before its body comes within
    margin of any point. points is an iterable of (x, y, extra_radius) in the
    robot frame; negative means already too close to something ahead."""
    clear = math.inf
    for px, py, extra in points:
        reach = body_radius + margin + extra
        if px > 0.0 and abs(py) < reach:
            clear = min(clear, px - math.sqrt(reach * reach - py * py))
    return clear


class ControllerNode(Node):

    def __init__(self):
        super().__init__('controller_node')
        self.declare_parameter('robot_name', 'r0')
        self.declare_parameter('lookahead_m', 0.5)
        self.declare_parameter('max_linear', 0.4)
        self.declare_parameter('max_angular', 1.2)
        self.declare_parameter('goal_tolerance_m', 0.3)
        self.declare_parameter('control_rate_hz', 10.0)
        self.declare_parameter('replan_period_sec', 2.0)
        self.declare_parameter('no_progress_timeout_sec', 5.0)
        self.declare_parameter('no_progress_min_delta_m', 0.1)
        self.declare_parameter('goal_timeout_sec', 60.0)
        self.declare_parameter('robot_radius_m', 0.15)
        self.declare_parameter('min_movement_to_arrive_m', 0.2)
        self.declare_parameter('min_lookahead_m', 0.15)
        self.declare_parameter('lookahead_path_fraction', 0.6)
        self.declare_parameter('log_velocity', False)
        self.declare_parameter('safe_drive', False)
        self.declare_parameter('body_radius_m', 0.125)
        self.declare_parameter('safety_margin_m', 0.03)
        self.declare_parameter('turn_in_place_rad', 0.8)
        self.declare_parameter('brake_time_sec', 0.7)   # speed <= clearance / this
        self.declare_parameter('robot_names', ['r0', 'r1', 'r2'])
        self.declare_parameter('startup_drive_m', 0.7)

        self.robot_name = self.get_parameter('robot_name').value
        self.lookahead = self.get_parameter('lookahead_m').value
        self.max_linear = self.get_parameter('max_linear').value
        self.max_angular = self.get_parameter('max_angular').value
        self.goal_tolerance = self.get_parameter('goal_tolerance_m').value
        self.no_progress_timeout = self.get_parameter('no_progress_timeout_sec').value
        self.no_progress_min_delta = self.get_parameter('no_progress_min_delta_m').value
        self.goal_timeout = self.get_parameter('goal_timeout_sec').value
        self.min_movement_to_arrive = self.get_parameter('min_movement_to_arrive_m').value
        self.min_lookahead = self.get_parameter('min_lookahead_m').value
        self.lookahead_path_fraction = self.get_parameter('lookahead_path_fraction').value
        self.log_velocity = self.get_parameter('log_velocity').value

        self.safe_drive = self.get_parameter('safe_drive').value
        self.body_radius = self.get_parameter('body_radius_m').value
        self.safety_margin = self.get_parameter('safety_margin_m').value
        self.turn_in_place = self.get_parameter('turn_in_place_rad').value
        self.brake_time = self.get_parameter('brake_time_sec').value
        self.peers = [n for n in self.get_parameter('robot_names').value
                      if n != self.robot_name]
        self.startup_drive = self.get_parameter('startup_drive_m').value
        self._startup_from = None    # (x, y, time) at the first goal
        self._started = not self.safe_drive
        self._scan_points = []       # (x, y) in the robot frame, nearby returns only

        self.planner = GridPlanner(
            robot_radius_m=self.get_parameter('robot_radius_m').value)
        self.have_map = False

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.goal = None            # (x, y) world, or None
        self.path = None            # list of (x, y) world, or None
        self.goal_set_time = None
        self.goal_issue_pos = None   # pose at the moment the goal was issued
        self.last_progress_time = None
        self.last_progress_pos = None
        self._last_status = None
        self._achieved_linear = 0.0  # from odom, for J2 commanded-vs-achieved logging
        self._log_counter = 0

        self.cmd_pub = self.create_publisher(Twist, f'/{self.robot_name}/cmd_vel_raw', 10)
        self.status_pub = self.create_publisher(
            String, f'/{self.robot_name}/controller_status', 10)

        self.create_subscription(OccupancyGrid, '/map_inflated', self._on_map, MAP_QOS)
        self.create_subscription(
            PoseStamped, f'/{self.robot_name}/goal_pose', self._on_goal, 10)
        self.create_subscription(
            Path, f'/{self.robot_name}/path', self._on_path, 10)
        self.create_subscription(Odometry, f'/{self.robot_name}/odom', self._on_odom, 10)

        if self.safe_drive:
            self.create_subscription(
                LaserScan, f'/{self.robot_name}/scan', self._on_scan, 10)

        self.create_timer(1.0 / self.get_parameter('control_rate_hz').value, self._control_step)
        self.create_timer(
            self.get_parameter('replan_period_sec').value, self._check_path_blocked)

        self.get_logger().info(f'controller_node up for {self.robot_name}')

    # ---- helpers -----------------------------------------------------------
    def _current_pose(self):
        try:
            t = self.tf_buffer.lookup_transform(
                'world', f'{self.robot_name}/base_footprint', rclpy.time.Time())
        except Exception:
            return None
        q = t.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        return (t.transform.translation.x, t.transform.translation.y, yaw)

    def _publish_status(self, status):
        if status == self._last_status:
            return
        self._last_status = status
        msg = String()
        msg.data = status
        self.status_pub.publish(msg)
        self.get_logger().info(f'{self.robot_name}: status -> {status}')

    def _stop(self):
        self.cmd_pub.publish(Twist())

    def _clear_goal(self):
        self.goal = None
        self.path = None
        self.goal_set_time = None
        self.goal_issue_pos = None
        self.last_progress_time = None
        self.last_progress_pos = None

    # ---- ROS callbacks ------------------------------------------------------
    def _on_map(self, msg: OccupancyGrid) -> None:
        # /map_inflated is already robot-radius dilated by map_merge_node --
        # no local inflation here (see planner.GridPlanner.update_map). Kept
        # only for the cheap is_path_blocked() check below, not for planning.
        self.planner.update_map(msg, already_inflated=True)
        self.have_map = True
        self._check_path_blocked()

    def _on_goal(self, msg: PoseStamped) -> None:
        self.goal = (msg.pose.position.x, msg.pose.position.y)
        now = self.get_clock().now()
        self.goal_set_time = now
        self.last_progress_time = now
        pose = self._current_pose()
        self.last_progress_pos = (pose[0], pose[1]) if pose else None
        # A goal within tolerance at issue time is not an arrival -- see
        # _control_step's goal_reached check, which also requires having
        # moved min_movement_to_arrive since this pose.
        self.goal_issue_pos = (pose[0], pose[1]) if pose else None
        self._last_status = None
        # Path arrives separately on /rN/path (usually right after this
        # message) -- clear the old one so _control_step holds position
        # rather than pure-pursuing a path meant for the PREVIOUS goal.
        self.path = None

    def _on_path(self, msg: Path) -> None:
        self.path = [(p.pose.position.x, p.pose.position.y) for p in msg.poses] or None

    def _on_odom(self, msg: Odometry) -> None:
        self._achieved_linear = msg.twist.twist.linear.x

    def _on_scan(self, msg: LaserScan) -> None:
        # The lidar sits over the robot's centre, facing forward.
        self._scan_points = [
            (d * math.cos(msg.angle_min + i * msg.angle_increment),
             d * math.sin(msg.angle_min + i * msg.angle_increment))
            for i, d in enumerate(msg.ranges) if msg.range_min < d < 1.0]

    def _obstacles(self, x, y, yaw):
        points = [(px, py, 0.0) for px, py in self._scan_points]
        # The lidar sees only a teammate's lidar post, which is narrower than
        # its body, so add teammates as whole robots.
        for name in self.peers:
            try:
                t = self.tf_buffer.lookup_transform(
                    'world', f'{name}/base_footprint', rclpy.time.Time()).transform.translation
            except Exception:
                continue
            dx, dy = t.x - x, t.y - y
            if math.hypot(dx, dy) < 1.0:
                points.append((math.cos(yaw) * dx + math.sin(yaw) * dy,
                               -math.sin(yaw) * dx + math.cos(yaw) * dy, self.body_radius))
        return points

    def _make_safe(self, x, y, yaw, alpha, linear, angular):
        """Adjust a pure-pursuit command so that the robot does not touch
        anything. Turning on the spot is always safe for a round robot."""
        if abs(alpha) > self.turn_in_place:
            linear, angular = 0.0, math.copysign(self.max_angular, alpha)
        points = self._obstacles(x, y, yaw)
        ahead = forward_clearance(points, self.body_radius, self.safety_margin)
        if ahead <= 0.0:
            behind = forward_clearance(
                [(-px, -py, e) for px, py, e in points], self.body_radius, self.safety_margin)
            linear = -0.08 if behind > 0.05 else 0.0
        elif linear > ahead / self.brake_time:
            linear = ahead / self.brake_time
        return linear, angular

    def _check_path_blocked(self) -> None:
        if not (self.path and self.have_map):
            return
        pose = self._current_pose()
        near = (pose[0], pose[1]) if pose else None
        if self.planner.is_path_blocked(self.path, near_world=near):
            self.path = None
            self._publish_status('path_blocked')

    # ---- control loop --------------------------------------------------------
    def _control_step(self) -> None:
        if self.goal is None:
            self._stop()
            return

        pose = self._current_pose()
        if pose is None:
            self._stop()
            return
        x, y, yaw = pose
        now = self.get_clock().now()

        if not self._started:
            if self._startup_from is None:
                self._startup_from = (x, y, now)
            sx, sy, since = self._startup_from
            if math.hypot(x - sx, y - sy) < self.startup_drive \
                    and (now - since).nanoseconds / 1e9 < 6.0:
                cmd = Twist()
                cmd.linear.x, cmd.angular.z = self._make_safe(
                    x, y, yaw, 0.0, 0.5 * self.max_linear, 0.0)
                self.cmd_pub.publish(cmd)
                self.last_progress_time = now
                return
            self._started = True

        dist_to_goal = math.hypot(self.goal[0] - x, self.goal[1] - y)
        moved_since_issue = (
            math.hypot(x - self.goal_issue_pos[0], y - self.goal_issue_pos[1])
            if self.goal_issue_pos is not None else 0.0
        )
        if dist_to_goal < self.goal_tolerance and moved_since_issue >= self.min_movement_to_arrive:
            self._stop()
            self._publish_status('goal_reached')
            self._clear_goal()
            return

        if (now - self.goal_set_time).nanoseconds / 1e9 >= self.goal_timeout:
            self._stop()
            self._publish_status('timeout')
            self._clear_goal()
            return

        if self.last_progress_pos is not None:
            moved = math.hypot(x - self.last_progress_pos[0], y - self.last_progress_pos[1])
            if moved >= self.no_progress_min_delta:
                self.last_progress_pos = (x, y)
                self.last_progress_time = now
            elif (now - self.last_progress_time).nanoseconds / 1e9 >= self.no_progress_timeout:
                self._stop()
                self._publish_status('no_progress')
                self._clear_goal()
                return

        if not self.path:
            self._stop()
            return

        self._pure_pursuit(x, y, yaw)

    def _pure_pursuit(self, x, y, yaw):
        path = self.path
        nearest_i = min(range(len(path)),
                         key=lambda i: math.hypot(path[i][0] - x, path[i][1] - y))

        remaining_path_length = 0.0
        for i in range(nearest_i, len(path) - 1):
            remaining_path_length += math.hypot(
                path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])

        # A fixed 0.5 m lookahead on a short remaining path lands at or past
        # the endpoint, forcing a big turn-in-place near the goal and
        # collapsing linear velocity (cos(alpha) -> 0). Shrink the lookahead
        # with the remaining path instead.
        effective_lookahead = max(
            self.min_lookahead, min(self.lookahead,
                                     self.lookahead_path_fraction * remaining_path_length))

        look_x, look_y = path[-1]
        acc = 0.0
        for i in range(nearest_i, len(path) - 1):
            seg = math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
            acc += seg
            if self.safe_drive and i > nearest_i and not self.planner.line_is_free(
                    x, y, *path[i + 1]):
                look_x, look_y = path[i]    # do not cut the corner
                break
            if acc >= effective_lookahead:
                look_x, look_y = path[i + 1]
                break

        dx, dy = look_x - x, look_y - y
        target_heading = math.atan2(dy, dx)
        alpha = target_heading - yaw
        alpha = math.atan2(math.sin(alpha), math.cos(alpha))  # normalize to [-pi, pi]

        linear = self.max_linear * max(0.3, math.cos(alpha))
        lookahead_dist = max(0.05, math.hypot(dx, dy))
        curvature = 2.0 * math.sin(alpha) / lookahead_dist
        angular = curvature * linear
        angular = max(-self.max_angular, min(self.max_angular, angular))

        if self.safe_drive:
            linear, angular = self._make_safe(x, y, yaw, alpha, linear, angular)

        cmd = Twist()
        cmd.linear.x = linear
        cmd.angular.z = angular
        self.cmd_pub.publish(cmd)

        if self.log_velocity:
            self._log_counter += 1
            if self._log_counter % 10 == 0:  # ~1 Hz at a 10 Hz control loop
                self.get_logger().info(
                    f'{self.robot_name}: cmd_linear={linear:.3f} '
                    f'achieved_linear={self._achieved_linear:.3f} '
                    f'lookahead={effective_lookahead:.2f} remaining_path={remaining_path_length:.2f}'
                )


def main():
    rclpy.init()
    node = ControllerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
