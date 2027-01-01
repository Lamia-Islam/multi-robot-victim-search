"""Full stack, one entry point: spawn_three_robots + slam x3 + map_merge +
controller_node x3 + coordinator_node. No Nav2 (removed in step 3->4 Part E
after it capped RTF at ~0.18-0.24 even tuned; see mapping.launch.py /
nav2_stack.launch.py history for the isolation numbers).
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
    victims_path = os.path.join(pkg_share, 'config', 'victims.yaml')
    declare_world = DeclareLaunchArgument('world', default_value='usar_world.sdf')
    world_sdf_path = ParameterValue(
        [os.path.join(pkg_share, 'worlds') + '/', LaunchConfiguration('world')], value_type=str)

    mapping = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_share, 'launch', 'mapping.launch.py')
        ),
    )
    controllers = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_share, 'launch', 'controllers.launch.py')
        ),
    )

    seed = LaunchConfiguration('seed')
    declare_seed = DeclareLaunchArgument('seed', default_value='0')
    seed_param = ParameterValue(seed, value_type=int)

    # 08-21: false-positive-rate sweep (user direction) -- default preserves
    # the 0.02/s used by every prior run in this campaign.
    fp_rate = LaunchConfiguration('fp_rate')
    declare_fp_rate = DeclareLaunchArgument('fp_rate', default_value='0.02')
    fp_rate_param = ParameterValue(fp_rate, value_type=float)

    victim_sensors = [
        Node(
            package='usar_nodes',
            executable='victim_sensor_node',
            name=f'{name}_victim_sensor_node',
            output='screen',
            parameters=[{
                'robot_name': name,
                'victims_yaml': victims_path,
                'world_sdf': world_sdf_path,
                'rate_hz': 2.0,
                # 08-21: was 5.0, set for the original 20x20m arena and never
                # rescaled after the 12x12m shrink -- a 5m radius covers over
                # half the 12m arena from spawn, so victims were detected
                # before any allocation policy could act (t_first ~1.5-2s
                # flat across all 4 modes in the taskD pilot). Must stay in
                # sync with victim_prior_node's kernel_sigma_m (0.6m here).
                'detection_range_m': 2.0,
                'false_positive_rate_hz': fp_rate_param,
                'seed': seed_param,
                'use_sim_time': True,
            }],
        )
        for name in ROBOT_NAMES
    ]

    # 08-25: 'soft' (default) is the committed 08-22 rule and the taskG
    # campaign reported in Section V-D. 'hard' restores the taskE rule that
    # produced Table I, which existed only in the working tree at the time
    # and was never committed on its own -- see victim_prior_node.py's
    # module docstring. Reproducing Table I is
    #   ros2 launch usar_sim exploration.launch.py suppression_mode:=hard
    # with every other parameter left at its committed default.
    suppression_mode = LaunchConfiguration('suppression_mode')
    declare_suppression_mode = DeclareLaunchArgument(
        'suppression_mode', default_value='soft')

    # 08-26: 'euclidean' (default) is unchanged behaviour -- every
    # already-run campaign (taskE/taskG/taskH) reproduces identically.
    # 'geodesic' switches the victim-prior kernel to geodesic distance over
    # /map_inflated (see victim_prior_node.py's module docstring).
    kernel_mode = LaunchConfiguration('kernel_mode')
    declare_kernel_mode = DeclareLaunchArgument(
        'kernel_mode', default_value='euclidean')

    victim_prior = Node(
        package='usar_nodes',
        executable='victim_prior_node',
        name='victim_prior_node',
        output='screen',
        parameters=[{
            'robot_names': ROBOT_NAMES,
            'suppression_mode': suppression_mode,
            'kernel_mode': kernel_mode,
            'use_sim_time': True,
        }],
    )

    # Weight of the victim prior. mode:=S1 c:=0.0 is search-aware allocation
    # without the prior.
    c = LaunchConfiguration('c')
    declare_c = DeclareLaunchArgument('c', default_value='0.8')
    mode = LaunchConfiguration('mode')
    declare_mode = DeclareLaunchArgument('mode', default_value='M1')
    profile = LaunchConfiguration('profile')
    declare_profile = DeclareLaunchArgument('profile', default_value='false')
    profile_param = ParameterValue(profile, value_type=bool)

    coordinator = Node(
        package='usar_nodes',
        executable='coordinator_node',
        name='coordinator_node',
        output='screen',
        # Task 2: per-frontier normalized-component logging lives at DEBUG
        # level in the node -- left off by default here (120 experiment runs
        # would drown in it). `ros2 launch` doesn't accept a trailing
        # --ros-args for per-node log level, so to turn it on for a
        # weight-sweep session, temporarily re-add:
        #   arguments=['--ros-args', '--log-level', 'coordinator_node:=debug']
        # (verified working in logs/task2_verify3.log).
        parameters=[{
            'mode': mode,
            # Task 2: raw-scale weights (a=0.001 was duct tape to shrink
            # InfoGain's ~0-20000 raw range down near PathCost's ~0-28m
            # range). All four terms are now normalized to [0,1] in
            # coordinator_node before weighting, so these are directly
            # comparable and match the node's own declared defaults.
            'a': 1.0,
            'b': 1.0,
            # 08-20: was 2.0 -- see coordinator_node.py's declare_parameter('c', ...)
            # comment. Confirmed live to cause M1 robots to orbit near-staging
            # victims instead of exploring; must be kept in sync with that default.
            'c': ParameterValue(c, value_type=float),
            'd': 0.5,
            'robot_names': ROBOT_NAMES,
            'replan_period_sec': 2.0,
            'hysteresis_margin': 0.15,
            'robot_radius_m': 0.15,
            'seed': seed_param,
            'profile': profile_param,
            'use_sim_time': True,
        }],
    )

    return LaunchDescription(
        [declare_world, declare_c, declare_mode, declare_seed, declare_profile, declare_fp_rate,
         declare_suppression_mode, declare_kernel_mode, mapping, controllers,
         *victim_sensors, victim_prior, coordinator]
    )
