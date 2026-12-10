"""Run standalone insertion with reference reacquisition and centre alignment."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def launch_node(context):
    def value(name):
        return LaunchConfiguration(name).perform(context).strip()

    def boolean(name):
        result = value(name).lower()
        if result not in ('true', 'false'):
            raise ValueError(f'{name} must be true or false')
        return result == 'true'

    arguments = ['--config', value('config_file')]
    for name, flag in [('destination_rack_cache_file', '--destination-cache'), ('target_cell', '--cell')]:
        if value(name):
            arguments += [flag, value(name)]
    if not boolean('execute'):
        arguments.append('--no-execute')
    if not boolean('show_view'):
        arguments.append('--no-view')
    for name, flag in [('no_release', '--no-release'), ('no_home', '--no-home')]:
        if boolean(name):
            arguments.append(flag)
    # The implementation already names its motion node. A global __node remap
    # would also rename its camera worker, creating duplicate 'insertion' nodes.
    return [Node(package='test_tube_sorting', executable='insertion',
                 arguments=arguments, output='screen')]


def generate_launch_description():
    config = PathJoinSubstitution([FindPackageShare('test_tube_sorting'), 'config', 'insertion.yaml'])
    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value=config),
        DeclareLaunchArgument('destination_rack_cache_file', default_value='',
            description="Empty reads this package's destination cache, rewritten by rack_localization"),
        DeclareLaunchArgument('target_cell', default_value='', description='Empty uses the cell in insertion.yaml'),
        DeclareLaunchArgument('execute', default_value='true', description='false fits/displays the current view without motion'),
        DeclareLaunchArgument('show_view', default_value='true'),
        DeclareLaunchArgument('no_release', default_value='false'),
        DeclareLaunchArgument('no_home', default_value='false'),
        OpaqueFunction(function=launch_node),
    ])
