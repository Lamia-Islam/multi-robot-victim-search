"""Minimal in-process stand-in for the parts of rclpy the usar_nodes use.

The point is fidelity: map_merge_node, victim_prior_node, victim_sensor_node,
coordinator_node and controller_node are imported and run UNMODIFIED, so a
result here is a result about the code that runs on the robots, not about a
re-implementation of it. Only transport, clock and TF are replaced.

Call install() before importing anything from usar_nodes.
"""
import math
import os
import sys
import types
from collections import deque

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Msg:
    """Attribute bag: nested fields spring into existence on first access."""

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        value = Msg()
        object.__setattr__(self, name, value)
        return value


def _msg_type(name, **factories):
    def __init__(self, **kw):
        for key, make in factories.items():
            setattr(self, key, make())
        for key, value in kw.items():
            setattr(self, key, value)
    return type(name, (Msg,), {'__init__': __init__})


class Stamp:
    def __init__(self, ns=0):
        self.nanoseconds = int(ns)

    def __sub__(self, other):
        return Stamp(self.nanoseconds - other.nanoseconds)

    def to_msg(self):
        return self


class Bus:
    """One simulated ROS graph. Messages are queued, never delivered
    re-entrantly, so callbacks run one at a time as under an executor."""

    def __init__(self):
        self.now_ns = 0
        self.subs = {}
        self.queue = deque()
        self.timers = []
        self.poses = {}      # robot name -> (x, y, yaw), the TF ground truth
        self.params = {}     # overrides for the next node constructed
        self.log = []        # (sim_time, node, level, text)

    def publish(self, topic, msg):
        self.queue.append((topic, msg))

    def drain(self):
        while self.queue:
            topic, msg = self.queue.popleft()
            for cb in self.subs.get(topic, ()):
                cb(msg)

    def step(self, dt_ns):
        self.now_ns += dt_ns
        for timer in self.timers:
            while self.now_ns >= timer[0]:
                timer[0] += timer[1]
                timer[2]()
                self.drain()


BUS = Bus()


def reset():
    """Fresh graph for a new trial."""
    BUS.__init__()
    return BUS


class _Logger:
    def __init__(self, node):
        self._node = node

    def _add(self, level, text):
        BUS.log.append((BUS.now_ns / 1e9, self._node, level, text))

    def info(self, text):
        self._add('INFO', text)

    def warning(self, text):
        self._add('WARN', text)

    warn = warning
    error = warning

    def debug(self, text):
        pass


class Node:
    def __init__(self, name):
        self._name = name
        self._params = {}
        self._overrides = dict(BUS.params)
        self._logger = _Logger(name)

    def declare_parameter(self, name, default=None):
        self._params[name] = self._overrides.get(name, default)

    def get_parameter(self, name):
        return types.SimpleNamespace(value=self._params[name])

    def create_publisher(self, _type, topic, _qos):
        return types.SimpleNamespace(publish=lambda m, t=topic: BUS.publish(t, m))

    def create_subscription(self, _type, topic, cb, _qos, **_kw):
        BUS.subs.setdefault(topic, []).append(cb)

    def create_timer(self, period, cb):
        ns = int(period * 1e9)
        BUS.timers.append([BUS.now_ns + ns, ns, cb])

    def get_clock(self):
        return types.SimpleNamespace(now=lambda: Stamp(BUS.now_ns))

    def get_logger(self):
        return self._logger

    def destroy_node(self):
        pass


class _Buffer:
    def lookup_transform(self, _target, source, _time):
        x, y, yaw = BUS.poses[source.split('/')[0]]
        t = Msg()
        t.transform.translation.x, t.transform.translation.y = x, y
        t.transform.rotation.x = t.transform.rotation.y = 0.0
        t.transform.rotation.z = math.sin(yaw / 2.0)
        t.transform.rotation.w = math.cos(yaw / 2.0)
        return t


def install():
    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    class _Any:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, _name):
            return lambda *a, **k: None

    enum = types.SimpleNamespace(RELIABLE=1, TRANSIENT_LOCAL=1)
    module('rclpy', init=lambda *a, **k: None, spin=None, shutdown=None, __path__=[],
           time=module('rclpy.time', Time=Stamp))
    module('rclpy.node', Node=Node)
    module('rclpy.executors', MultiThreadedExecutor=_Any)
    module('rclpy.qos', QoSProfile=_Any, DurabilityPolicy=enum, ReliabilityPolicy=enum)
    module('tf2_ros', Buffer=_Buffer, TransformListener=_Any, StaticTransformBroadcaster=_Any)
    module('ament_index_python', __path__=[])
    module('ament_index_python.packages',
           get_package_share_directory=lambda p: os.path.join(REPO, 'src', p))
    for pkg in ('geometry_msgs', 'nav_msgs', 'std_msgs'):
        module(pkg, __path__=[])
    module('geometry_msgs.msg',
           Pose=_msg_type('Pose'), PoseArray=_msg_type('PoseArray', poses=list),
           PoseStamped=_msg_type('PoseStamped'), Point32=_msg_type('Point32'),
           PolygonStamped=_msg_type(
               'PolygonStamped', polygon=lambda: types.SimpleNamespace(points=[])),
           TransformStamped=_msg_type('TransformStamped'),
           Twist=_msg_type(
               'Twist', linear=lambda: types.SimpleNamespace(x=0.0),
               angular=lambda: types.SimpleNamespace(z=0.0)))
    module('nav_msgs.msg', OccupancyGrid=_msg_type('OccupancyGrid'),
           Odometry=_msg_type('Odometry'), Path=_msg_type('Path', poses=list))
    module('sensor_msgs.msg', LaserScan=_msg_type('LaserScan', ranges=list))
    module('std_msgs.msg', String=_msg_type('String'))
    src = os.path.join(REPO, 'src', 'usar_nodes')
    if src not in sys.path:
        sys.path.insert(0, src)
