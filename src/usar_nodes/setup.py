from setuptools import find_packages, setup

package_name = 'usar_nodes'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Lamia Islam',
    maintainer_email='lamiaislamzy@gmail.com',
    description='Custom rclpy nodes for multi-robot USAR exploration',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'cmd_vel_watchdog = usar_nodes.cmd_vel_watchdog:main',
            'map_merge_node = usar_nodes.map_merge_node:main',
            'frontier_detector_node = usar_nodes.frontier_detector_node:main',
            'coordinator_node = usar_nodes.coordinator_node:main',
            'controller_node = usar_nodes.controller_node:main',
            'victim_sensor_node = usar_nodes.victim_sensor_node:main',
            'victim_prior_node = usar_nodes.victim_prior_node:main',
        ],
    },
)
