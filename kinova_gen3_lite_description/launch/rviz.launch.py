"""Display the Gen3 Lite and its gripper, with optional joint sliders."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = FindPackageShare('kinova_gen3_lite_description')
    description = ParameterValue(Command([
        FindExecutable(name='xacro'), ' ',
        PathJoinSubstitution([share, 'urdf', LaunchConfiguration('description_file')]),
        ' prefix:=', LaunchConfiguration('prefix'),
        ' ', LaunchConfiguration('xacro_args'),
    ]), value_type=str)
    return LaunchDescription([
        DeclareLaunchArgument('description_file', default_value='gen3_lite.urdf.xacro'),
        DeclareLaunchArgument('xacro_args', default_value=''),
        DeclareLaunchArgument('rviz_config', default_value='gen3_lite.rviz'),
        DeclareLaunchArgument('gui', default_value='true', description='Show joint sliders.'),
        DeclareLaunchArgument('prefix', default_value='', description='Link and joint name prefix.'),
        Node(
            package='robot_state_publisher', executable='robot_state_publisher',
            parameters=[{'robot_description': description}], output='screen',
        ),
        Node(
            package='joint_state_publisher_gui', executable='joint_state_publisher_gui',
            condition=IfCondition(LaunchConfiguration('gui')),
        ),
        Node(
            package='joint_state_publisher', executable='joint_state_publisher',
            condition=UnlessCondition(LaunchConfiguration('gui')),
        ),
        Node(
            package='rviz2', executable='rviz2',
            arguments=['-d', PathJoinSubstitution([share, 'rviz', LaunchConfiguration('rviz_config')])],
            output='screen',
        ),
    ])
