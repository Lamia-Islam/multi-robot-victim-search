"""Step 3: spawn_three_robots + slam_toolbox x3 + map_merge_node.

Each slam_toolbox instance is namespaced (namespace=rN), so its relative
'map' topic publishes to /rN/map automatically -- nothing publishes to the
bare /map except map_merge_node. Frame names (map_frame/odom_frame/
base_frame) are set per-robot so the TF forest grows to three more disjoint
trees rooted at rN/map, on top of the rN/odom trees from spawn_three_robots.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ROBOT_NAMES = ['r0', 'r1', 'r2']


def generate_launch_description():
    pkg_share = get_package_share_directory('usar_sim')
    slam_params_path = os.path.join(pkg_share, 'config', 'slam_toolbox_params.yaml')
    poses_path = os.path.join(pkg_share, 'config', 'deploy_poses.yaml')

    spawn_robots = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_share, 'launch', 'spawn_three_robots.launch.py')
        ),
    )

    nodes = [spawn_robots]

    for name in ROBOT_NAMES:
        slam = Node(
            package='slam_toolbox',
            executable='async_slam_toolbox_node',
            name='slam_toolbox',
            namespace=name,
            output='screen',
            parameters=[
                slam_params_path,
                {
                    'odom_frame': f'{name}/odom',
                    'map_frame': f'{name}/map',
                    'base_frame': f'{name}/base_footprint',
                    'scan_topic': f'/{name}/scan',
                    'use_sim_time': True,
                },
            ],
            # slam_toolbox publishes/subscribes '/map' and '/map_metadata' as
            # absolute topic names internally, so node namespacing alone does
            # NOT namespace them -- without this remap all three robots would
            # collide on the bare /map topic. Confirmed via `ros2 node info`.
            remappings=[
                ('/map', f'/{name}/map'),
                ('/map_metadata', f'/{name}/map_metadata'),
            ],
        )
        nodes.append(slam)

    map_merge = Node(
        package='usar_nodes',
        executable='map_merge_node',
        name='map_merge_node',
        output='screen',
        parameters=[{
            'deploy_poses_yaml': poses_path,
            'robot_names': ROBOT_NAMES,
            'publish_rate_hz': 1.0,
            'robot_radius_m': 0.15,
            # /map_inflated (coordinator wavefronts + controller A*) is
            # deliberately coarser than the 0.05 m merged /map: a single
            # wavefront over the full-res grid measured 2-3s wall-clock and
            # brought RTF to ~0.1 with three per coordinator cycle. 0.20 m
            # cuts cell count 16x and holds steady-state RTF at 0.8-1.0.
            # See step G4 profiling notes.
            'planning_resolution_m': 0.20,
            # false = a cell clears once no robot still reports it occupied
            'latch_occupied': ParameterValue(
                LaunchConfiguration('latch_occupied'), value_type=bool),
            # true = floor a robot has driven over is never an obstacle
            'clear_traversed': ParameterValue(
                LaunchConfiguration('clear_traversed'), value_type=bool),
            'use_sim_time': True,
        }],
    )
    nodes.append(map_merge)

    return LaunchDescription(
        [DeclareLaunchArgument('latch_occupied', default_value='true'),
         DeclareLaunchArgument('clear_traversed', default_value='false'), *nodes])
