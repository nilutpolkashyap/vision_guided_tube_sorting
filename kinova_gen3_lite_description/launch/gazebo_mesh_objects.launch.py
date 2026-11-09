"""Run the previous detailed rack collision configuration for comparison."""

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                FindPackageShare('kinova_gen3_lite_description'),
                'launch', 'gazebo_camera.launch.py',
            ])),
            launch_arguments={'rack_collision': 'mesh'}.items(),
        ),
    ])
