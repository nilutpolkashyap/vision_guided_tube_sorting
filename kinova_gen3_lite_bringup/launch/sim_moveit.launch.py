"""Launch the camera-equipped Gazebo scene and MoveIt with one RViz window."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def launch_setup(context):
    """Keep Gazebo arguments available to its asynchronous startup callbacks."""
    description_share = FindPackageShare('kinova_gen3_lite_description')
    bringup_share = FindPackageShare('kinova_gen3_lite_bringup')
    # Includes set launch configurations in their context. Capture the desired
    # RViz flag now, before the camera include sets rviz=false. Avoid scoped
    # groups: its delayed spawn callbacks also need child-declared arguments.
    moveit_rviz = LaunchConfiguration('rviz').perform(context)
    shared = {
        key: LaunchConfiguration(key).perform(context)
        for key in ['xacro_args', 'rack_collision', 'objects_config', 'gz_args',
                    'scanner_camera', 'scanner_config']
    }
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                description_share, 'launch', 'gazebo_camera.launch.py',
            ])),
            launch_arguments={**shared, 'rviz': 'false'}.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                bringup_share, 'launch', 'moveit.launch.py',
            ])),
            launch_arguments={
                'rviz': moveit_rviz,
                'description_file': 'gen3_lite_d405.urdf.xacro',
                'xacro_args': shared['xacro_args'],
            }.items(),
        ),
    ]


def generate_launch_description():
    description_share = FindPackageShare('kinova_gen3_lite_description')
    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='true',
                              description='Start the MoveIt RViz window.'),
        DeclareLaunchArgument('scanner_camera', default_value='true'),
        DeclareLaunchArgument('scanner_config', default_value=PathJoinSubstitution([
            description_share, 'config', 'scanner_camera.yaml',
        ])),
        DeclareLaunchArgument('xacro_args', default_value='',
                              description='Camera overrides applied to both robot descriptions.'),
        DeclareLaunchArgument('rack_collision', default_value='simplified',
                              choices=['simplified', 'mesh']),
        DeclareLaunchArgument(
            'objects_config', default_value=PathJoinSubstitution([
                description_share, 'config', 'tabletop_objects.yaml',
            ]),
        ),
        DeclareLaunchArgument('gz_args', default_value=[
            '-r -v 3 ', PathJoinSubstitution([description_share, 'worlds', 'camera.sdf']),
            ' --physics-engine gz-physics-bullet-featherstone-plugin',
        ]),
        OpaqueFunction(function=launch_setup),
    ])
