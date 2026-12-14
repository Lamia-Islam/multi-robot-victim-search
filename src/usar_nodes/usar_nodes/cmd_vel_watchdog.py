"""Zero-velocity watchdog for the gz DiffDrive plugin, as an inline relay.

The gz-sim DiffDrive system latches the last received cmd_vel indefinitely --
there is no built-in timeout. A robot that receives one command and then loses
its commander (planner crash, replan gap, end of a teleop burst) coasts
forever.

Topology (deliberately NOT a self-loop on one topic -- a single-topic
loopback self-triggers on its own zero-publish and would race a real
controller writing to the same topic):

    controller -> /rN/cmd_vel_raw -> [this node] -> /rN/cmd_vel -> gz bridge

Every message on cmd_vel_raw is relayed to cmd_vel immediately. If nothing
arrives on cmd_vel_raw for `timeout_sec` of sim time, this node publishes a
zero Twist on cmd_vel itself and keeps re-asserting it at that cadence for as
long as cmd_vel_raw stays silent.
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class CmdVelWatchdog(Node):

    def __init__(self):
        super().__init__('cmd_vel_watchdog')
        self.declare_parameter('robot_name', 'r0')
        self.declare_parameter('timeout_sec', 0.5)
        self.declare_parameter('check_rate_hz', 20.0)

        robot_name = self.get_parameter('robot_name').value
        self._timeout = self.get_parameter('timeout_sec').value
        check_rate_hz = self.get_parameter('check_rate_hz').value

        in_topic = f'/{robot_name}/cmd_vel_raw'
        out_topic = f'/{robot_name}/cmd_vel'
        self._pub = self.create_publisher(Twist, out_topic, 10)
        self.create_subscription(Twist, in_topic, self._on_cmd_vel_raw, 10)

        self._last_msg_time = self.get_clock().now()
        self.create_timer(1.0 / check_rate_hz, self._check_timeout)

        self.get_logger().info(
            f'watchdog relaying {in_topic} -> {out_topic}: '
            f'timeout={self._timeout}s (sim time)'
        )

    def _on_cmd_vel_raw(self, msg: Twist) -> None:
        self._last_msg_time = self.get_clock().now()
        self._pub.publish(msg)

    def _check_timeout(self) -> None:
        elapsed = (self.get_clock().now() - self._last_msg_time).nanoseconds / 1e9
        if elapsed >= self._timeout:
            self._pub.publish(Twist())


def main():
    rclpy.init()
    node = CmdVelWatchdog()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
