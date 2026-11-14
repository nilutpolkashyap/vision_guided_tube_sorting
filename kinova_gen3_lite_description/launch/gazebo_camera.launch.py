"""Simulate the wrist-mounted D405 approximation and bridge RGB-D topics."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = FindPackageShare('kinova_gen3_lite_description')
    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('scanner_camera', default_value='true',
                              description='Add the fixed RGB inspection camera.'),
        DeclareLaunchArgument('scanner_config', default_value=PathJoinSubstitution([
            share, 'config', 'scanner_camera.yaml',
        ])),
        DeclareLaunchArgument(
            'objects_config', default_value=PathJoinSubstitution([share, 'config', 'tabletop_objects.yaml']),
        ),
        DeclareLaunchArgument('rack_collision', default_value='simplified',
                              choices=['simplified', 'mesh']),
        DeclareLaunchArgument('xacro_args', default_value='',
                              description='Extra camera xacro arguments.'),
        DeclareLaunchArgument('gz_args', default_value=[
            '-r -v 3 ', PathJoinSubstitution([share, 'worlds', 'camera.sdf']),
            ' --physics-engine gz-physics-bullet-featherstone-plugin',
        ]),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([share, 'launch', 'gazebo.launch.py'])),
            launch_arguments={
                'description_file': 'gen3_lite_d405.urdf.xacro',
                'rviz_config': 'gen3_lite_camera.rviz',
                'rviz': LaunchConfiguration('rviz'),
                'gz_args': LaunchConfiguration('gz_args'),
                'xacro_args': LaunchConfiguration('xacro_args'),
                'rack_collision': LaunchConfiguration('rack_collision'),
                'objects_config': LaunchConfiguration('objects_config'),
            }.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                share, 'launch', 'scanner_camera.launch.py',
            ])),
            condition=IfCondition(LaunchConfiguration('scanner_camera')),
            launch_arguments={'scanner_config': LaunchConfiguration('scanner_config')}.items(),
        ),
        Node(
            package='ros_gz_bridge', executable='parameter_bridge',
            name='d405_bridge', output='screen',
            parameters=[{
                'config_file': PathJoinSubstitution([share, 'config', 'd405_bridge.yaml']),
                'use_sim_time': True,
            }],
        ),

        Node(
            package='ros_gz_bridge', executable='parameter_bridge',
            name='d405_cloud_bridge', output='screen',
            parameters=[{
                'config_file': PathJoinSubstitution([share, 'config', 'd405_cloud_bridge.yaml']),
                'override_frame_id': 'camera_link',
                'use_sim_time': True,
            }],
        ),
    ])
