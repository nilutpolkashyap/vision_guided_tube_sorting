"""Destination rack at a random reachable pose: rack_sim.launch.py with rack_pose:=random.

    ros2 launch tube_insertion_baseline random_rack_sim.launch.py seed:=7
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    names = ('seed', 'rviz', 'gz_args')
    return LaunchDescription([
        DeclareLaunchArgument('seed', default_value='random'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('gz_args', default_value=''),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('tube_insertion_baseline'), 'launch', 'rack_sim.launch.py')),
            launch_arguments={'rack_pose': 'random', **{n: LaunchConfiguration(n) for n in names}}.items(),
        ),
    ])
