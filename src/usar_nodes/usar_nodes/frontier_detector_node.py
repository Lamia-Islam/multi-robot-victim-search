"""Publishes /frontier_markers for RViz. Runs on /map update, capped at 1 Hz.

This node exists for visualization only. coordinator_node does NOT subscribe
to /frontier_markers -- it imports usar_nodes.frontier directly and calls
detect_frontiers() itself, so both always see the identical frontier set
without a custom message round-trip.
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from visualization_msgs.msg import Marker, MarkerArray

from usar_nodes.frontier import detect_frontiers

MAP_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    depth=1,
)


class FrontierDetectorNode(Node):

    def __init__(self):
        super().__init__('frontier_detector_node')
        self.declare_parameter('min_cluster_cells', 8)
        self.declare_parameter('info_gain_radius_m', 8.0)
        self.declare_parameter('n_rays', 360)
        self.declare_parameter('min_period_sec', 1.0)  # max 1 Hz

        self._min_cluster_cells = self.get_parameter('min_cluster_cells').value
        self._radius = self.get_parameter('info_gain_radius_m').value
        self._n_rays = self.get_parameter('n_rays').value
        self._min_period = self.get_parameter('min_period_sec').value

        self._last_run = None
        self._pub = self.create_publisher(MarkerArray, '/frontier_markers', 10)
        self.create_subscription(OccupancyGrid, '/map', self._on_map, MAP_QOS)

        self.get_logger().info('frontier_detector_node up, subscribed to /map')

    def _on_map(self, msg: OccupancyGrid) -> None:
        now = self.get_clock().now()
        if self._last_run is not None:
            elapsed = (now - self._last_run).nanoseconds / 1e9
            if elapsed < self._min_period:
                return
        self._last_run = now

        clusters = detect_frontiers(
            msg, min_cluster_cells=self._min_cluster_cells,
            info_gain_radius_m=self._radius, n_rays=self._n_rays,
        )
        self._publish_markers(clusters, msg.info.resolution,
                               msg.info.origin.position.x, msg.info.origin.position.y)

    def _publish_markers(self, clusters, res, ox, oy):
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)

        max_gain = max((c.info_gain for c in clusters), default=1) or 1

        cells_marker = Marker()
        cells_marker.header.frame_id = 'world'
        cells_marker.header.stamp = self.get_clock().now().to_msg()
        cells_marker.ns = 'frontier_cells'
        cells_marker.id = 0
        cells_marker.type = Marker.POINTS
        cells_marker.action = Marker.ADD
        cells_marker.scale.x = 0.04
        cells_marker.scale.y = 0.04
        cells_marker.color.r = 0.1
        cells_marker.color.g = 0.6
        cells_marker.color.b = 1.0
        cells_marker.color.a = 0.6
        for c in clusters:
            for (row, col) in c.cells_rc:
                p = Point()
                p.x = ox + (col + 0.5) * res
                p.y = oy + (row + 0.5) * res
                cells_marker.points.append(p)
        arr.markers.append(cells_marker)

        for i, c in enumerate(clusters):
            m = Marker()
            m.header.frame_id = 'world'
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns = 'frontier_centroids'
            m.id = i + 1
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = c.centroid_x
            m.pose.position.y = c.centroid_y
            m.pose.orientation.w = 1.0
            scale = 0.15 + 0.35 * (c.info_gain / max_gain)
            m.scale.x = m.scale.y = m.scale.z = scale
            frac = c.info_gain / max_gain
            m.color.r = 1.0 - frac
            m.color.g = frac
            m.color.b = 0.0
            m.color.a = 0.9
            arr.markers.append(m)

        self._pub.publish(arr)


def main():
    rclpy.init()
    node = FrontierDetectorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
