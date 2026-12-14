"""Step 1: one robot in the base world. Headless by default (-s -r).

Usage:
  ros2 launch usar_sim spawn_single_robot.launch.py
  ros2 launch usar_sim spawn_single_robot.launch.py headless:=false   # for RViz/video capture
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    LaunchConfiguration,
    PathJoinSubstitution,
    PythonExpression,
)
from launch_ros.actions import Node
import xacro


def generate_launch_description():
    pkg_share = get_package_share_directory('usar_sim')

    robot_name = LaunchConfiguration('robot_name')
    headless = LaunchConfiguration('headless')

    declare_robot_name = DeclareLaunchArgument('robot_name', default_value='r0')
    declare_headless = DeclareLaunchArgument('headless', default_value='true')

    world_path = os.path.join(pkg_share, 'worlds', 'usar_world.sdf')
    xacro_path = os.path.join(pkg_share, 'urdf', 'robot.urdf.xacro')

    # NOTE: robot_name is baked into the URDF at launch-processing time (xacro arg),
    # so this only works cleanly for a single robot_name value per launch invocation.
    robot_description_config = xacro.process_file(
        xacro_path, mappings={'robot_name': 'r0'}
    )
    robot_description = {'robot_description': robot_description_config.toxml()}

    gz_flags = PythonExpression(["'-r -s' if '", headless, "' == 'true' else '-r'"])

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py'
            )
        ),
        launch_arguments={
            'gz_args': [world_path, ' ', gz_flags],
        }.items(),
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        namespace=robot_name,
        output='screen',
        parameters=[robot_description, {'use_sim_time': True}],
    )

    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name', robot_name,
            '-topic', PathJoinSubstitution([robot_name, 'robot_description']),
            '-x', '0.0', '-y', '0.0', '-z', '0.05',
        ],
        output='screen',
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            # DiffDrive's tf_topic is namespaced (${robot_name}/tf) in the
            # xacro since step 2's 3-robot singleton-bridge design -- this
            # single-robot launch file was never updated to match, so it was
            # silently bridging a gz topic nothing publishes to. Found via
            # slam_toolbox's "message filter queue full" drops: r0/odom ->
            # r0/base_footprint was simply never arriving on /tf.
            '/r0/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
            '/r0/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/r0/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
            '/r0/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            '/r0/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
        ],
        remappings=[('/r0/tf', '/tf')],
        output='screen',
        parameters=[{'use_sim_time': True}],
    )

    # gz DiffDrive latches the last cmd_vel with no timeout -- see step 2 writeup.
    cmd_vel_watchdog = Node(
        package='usar_nodes',
        executable='cmd_vel_watchdog',
        name='cmd_vel_watchdog',
        parameters=[{'robot_name': 'r0', 'timeout_sec': 0.5, 'use_sim_time': True}],
        output='screen',
    )

    return LaunchDescription([
        declare_robot_name,
        declare_headless,
        gz_sim,
        robot_state_publisher,
        spawn_robot,
        bridge,
        cmd_vel_watchdog,
    ])
