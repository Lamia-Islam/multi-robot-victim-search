"""Pure-pursuit controller_node x3, replacing nav2_stack.launch.py.

Nav2 measured RTF ~0.18-0.19 with the full stack even after the Part D
tuning pass -- barely different from Nav2-idle, meaning Nav2's standing
overhead (3x costmaps + BT ticking + lifecycle management) was never the
dominant cost, but it's still ~15 extra processes and a redundant A*/DWB
stack per robot for a 0.25 m robot in a 20x20 m room. Removed entirely.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ROBOT_NAMES = ['r0', 'r1', 'r2']


def generate_launch_description():
    # Default reproduces the published campaigns; see controller_node.py.
    nodes = [DeclareLaunchArgument('safe_drive', default_value='false')]
    safe_drive = ParameterValue(LaunchConfiguration('safe_drive'), value_type=bool)
    for name in ROBOT_NAMES:
        nodes.append(Node(
            package='usar_nodes',
            executable='controller_node',
            name=f'{name}_controller_node',
            output='screen',
            parameters=[{
                'robot_name': name,
                'lookahead_m': 0.5,
                'max_linear': 0.4,
                'max_angular': 1.2,
                'goal_tolerance_m': 0.3,
                'control_rate_hz': 10.0,
                'replan_period_sec': 2.0,
                'no_progress_timeout_sec': 5.0,
                'no_progress_min_delta_m': 0.1,
                'goal_timeout_sec': 60.0,
                'robot_radius_m': 0.15,
                'safe_drive': safe_drive,
                'use_sim_time': True,
            }],
        ))
    return LaunchDescription(nodes)
