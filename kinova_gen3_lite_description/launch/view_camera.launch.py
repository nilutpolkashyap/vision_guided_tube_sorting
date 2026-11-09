"""View the arm, gripper, and solid D405 housing with joint sliders."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = FindPackageShare('kinova_gen3_lite_description')
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('prefix', default_value=''),
        DeclareLaunchArgument('xacro_args', default_value='',
                              description='Extra xacro arguments, e.g. camera_xyz:="0 0 0.05".'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([share, 'launch', 'rviz.launch.py'])),
            launch_arguments={
                'description_file': 'gen3_lite_d405.urdf.xacro',
                'gui': LaunchConfiguration('gui'),
                'prefix': LaunchConfiguration('prefix'),
                'xacro_args': LaunchConfiguration('xacro_args'),
            }.items(),
        ),
    ])
