"""Step 2: 3 namespaced robots (/r0 /r1 /r2) in the base world.

Singleton infrastructure (exactly one instance, outside the per-robot loop):
  - Gazebo server (headless: -r -s)
  - /clock bridge
  - TF bridge: relays each robot's own gz odom->base_footprint transform
    (published per-robot by that robot's DiffDrive plugin on gz topic
    /rN/tf) into the single shared ROS /tf topic. This is one bridge
    process handling all three robots, not three competing bridges.
    robot_state_publisher cannot publish this edge itself (base_footprint
    has no parent joint in the URDF), so there is exactly one publisher
    per TF edge -- see the verification notes in the PR/commit message.

Per-robot (one instance each, inside the loop):
  - robot_state_publisher (namespaced), owns base_footprint -> {base_link,
    caster_link, lidar_link, wheels} from the URDF + /rN/joint_states.
  - spawn entity at the pose from config/deploy_poses.yaml (single source
    of truth -- map_merge_node reads the same file for its known initial
    transforms).
  - bridge for /rN/scan, /rN/odom, /rN/cmd_vel, /rN/joint_states. Note the
    bridge's ROS-side cmd_vel topic is /rN/cmd_vel -- the *output* of the
    per-robot cmd_vel watchdog below, not something external nodes should
    publish to directly. External commanders (Nav2, manual test scripts)
    write to /rN/cmd_vel_raw instead.

Every node runs with use_sim_time: true.
"""
import os

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro

ROBOT_NAMES = ['r0', 'r1', 'r2']


def generate_launch_description():
    pkg_share = get_package_share_directory('usar_sim')
    # usar_world.sdf (cluttered) or usar_world_open.sdf (walls only)
    world_dir = os.path.join(pkg_share, 'worlds') + '/'
    xacro_path = os.path.join(pkg_share, 'urdf', 'robot.urdf.xacro')
    poses_path = os.path.join(pkg_share, 'config', 'deploy_poses.yaml')

    with open(poses_path) as f:
        poses = yaml.safe_load(f)['robots']

    # ---------------- SINGLETON: Gazebo server ----------------
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py'
            )
        ),
        launch_arguments={'gz_args': [world_dir, LaunchConfiguration('world'), ' -r -s']}.items(),
    )

    # ---------------- SINGLETON: /clock bridge ----------------
    clock_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='clock_bridge',
        arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    # ---------------- SINGLETON: TF bridge (all 3 robots, one process) ----------------
    tf_bridge_args = [
        f'/{name}/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V' for name in ROBOT_NAMES
    ]
    tf_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='tf_bridge',
        arguments=tf_bridge_args,
        remappings=[(f'/{name}/tf', '/tf') for name in ROBOT_NAMES],
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    nodes = [DeclareLaunchArgument('world', default_value='usar_world.sdf'),
             gz_sim, clock_bridge, tf_bridge]

    # ---------------- PER ROBOT ----------------
    for name in ROBOT_NAMES:
        pose = poses[name]

        robot_description_config = xacro.process_file(xacro_path, mappings={'robot_name': name})
        robot_description = {'robot_description': robot_description_config.toxml()}

        robot_state_publisher = Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            namespace=name,
            name='robot_state_publisher',
            output='screen',
            parameters=[robot_description, {'use_sim_time': True}],
        )

        spawn_robot = Node(
            package='ros_gz_sim',
            executable='create',
            name=f'spawn_{name}',
            arguments=[
                '-name', name,
                '-topic', f'{name}/robot_description',
                '-x', str(pose['x']),
                '-y', str(pose['y']),
                '-z', str(pose['z']),
                '-Y', str(pose['yaw']),
            ],
            parameters=[{'use_sim_time': True}],
            output='screen',
        )

        robot_bridge = Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name=f'{name}_bridge',
            arguments=[
                f'/{name}/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
                f'/{name}/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
                f'/{name}/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
                f'/{name}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            ],
            parameters=[{'use_sim_time': True}],
            output='screen',
        )

        # gz DiffDrive latches the last cmd_vel with no timeout -- one watchdog per robot.
        cmd_vel_watchdog = Node(
            package='usar_nodes',
            executable='cmd_vel_watchdog',
            name=f'{name}_cmd_vel_watchdog',
            parameters=[{'robot_name': name, 'timeout_sec': 0.5, 'use_sim_time': True}],
            output='screen',
        )

        nodes += [robot_state_publisher, spawn_robot, robot_bridge, cmd_vel_watchdog]

    return LaunchDescription(nodes)
