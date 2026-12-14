"""Nav2 per robot, namespaced. No amcl/map_server -- slam_toolbox owns
localisation (rN/map -> rN/odom TF); costmaps get obstacles from the merged
/map (static layer) plus each robot's own /rN/scan (obstacle layer).

controller_server's cmd_vel output is remapped to cmd_vel_raw -- the input
side of that robot's cmd_vel_watchdog (see step 3->4, part A2), not the
final gz-bound cmd_vel topic.

One shared tuning file (config/nav2_params.yaml) with an __ROBOT__ token for
the frame IDs that can't be namespaced automatically; this launch file's only
job re: that file is the token substitution, not re-declaring the tuning.
"""
import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

ROBOT_NAMES = ['r0', 'r1', 'r2']
LIFECYCLE_NODES = ['controller_server', 'planner_server', 'behavior_server', 'bt_navigator']


def generate_launch_description():
    pkg_share = get_package_share_directory('usar_sim')
    base_params_path = os.path.join(pkg_share, 'config', 'nav2_params.yaml')
    with open(base_params_path) as f:
        base_params_text = f.read()

    nodes = []
    for name in ROBOT_NAMES:
        robot_params_text = base_params_text.replace('__ROBOT__', name)
        # Each node here is namespaced (namespace=name below), so its fully
        # qualified name is /<name>/<node_name> -- a bare "controller_server:"
        # top-level key in the params file does NOT match that and Nav2
        # silently (or, for required params like DWB's critics list, fatally)
        # falls back to defaults. Wrapping the whole parsed file under a
        # single top-level "<name>:" key reproduces exactly what nav2_common's
        # RewrittenYaml(root_key=namespace) does for the standard nav2_bringup
        # launch files, giving each nested ros__parameters block the correct
        # fully-qualified node identity.
        parsed = yaml.safe_load(robot_params_text)
        wrapped = {name: parsed}
        tmp = tempfile.NamedTemporaryFile(
            mode='w', suffix=f'_{name}_nav2_params.yaml', delete=False,
        )
        yaml.safe_dump(wrapped, tmp)
        tmp.close()
        params_path = tmp.name

        controller_server = Node(
            package='nav2_controller',
            executable='controller_server',
            name='controller_server',
            namespace=name,
            output='screen',
            parameters=[params_path],
            remappings=[('cmd_vel', 'cmd_vel_raw')],
        )

        planner_server = Node(
            package='nav2_planner',
            executable='planner_server',
            name='planner_server',
            namespace=name,
            output='screen',
            parameters=[params_path],
        )

        behavior_server = Node(
            package='nav2_behaviors',
            executable='behavior_server',
            name='behavior_server',
            namespace=name,
            output='screen',
            parameters=[params_path],
        )

        bt_navigator = Node(
            package='nav2_bt_navigator',
            executable='bt_navigator',
            name='bt_navigator',
            namespace=name,
            output='screen',
            parameters=[params_path],
        )

        lifecycle_manager = Node(
            package='nav2_lifecycle_manager',
            executable='lifecycle_manager',
            name='lifecycle_manager_navigation',
            namespace=name,
            output='screen',
            parameters=[{
                'use_sim_time': True,
                'autostart': True,
                'node_names': LIFECYCLE_NODES,
            }],
        )

        nodes += [controller_server, planner_server, behavior_server,
                  bt_navigator, lifecycle_manager]

    return LaunchDescription(nodes)
