"""Run the corrected insertion adapter without starting grasping or scanning."""
import sys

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

    transfer_file = value('transfer_config_file')
    from test_tube_sorting.transfer_motion import load_profile
    load_profile(transfer_file)
    arguments = ['-m', 'test_tube_sorting.transfer_motion', 'insertion',
                 '--transfer-config', transfer_file, '--config', value('config_file')]
    for name, flag in [('destination_rack_cache_file', '--destination-cache'),
                       ('target_cell', '--cell')]:
        if value(name):
            arguments += [flag, value(name)]
    for name, flag in [('no_release', '--no-release'), ('no_home', '--no-home')]:
        if boolean(name):
            arguments.append(flag)
    if not boolean('execute'):
        arguments.append('--no-execute')
    if not boolean('show_view'):
        arguments.append('--no-view')
    return [Node(executable=sys.executable,
                 arguments=arguments, output='screen')]


def generate_launch_description():
    share = FindPackageShare('test_tube_sorting')
    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value=PathJoinSubstitution([
            share, 'config', 'insertion.yaml'])),
        DeclareLaunchArgument('transfer_config_file', default_value=PathJoinSubstitution([
            share, 'config', 'transfer_speeds.yaml'])),
        DeclareLaunchArgument('destination_rack_cache_file', default_value=''),
        DeclareLaunchArgument('target_cell', default_value=''),
        DeclareLaunchArgument('execute', default_value='true'),
        DeclareLaunchArgument('show_view', default_value='true'),
        DeclareLaunchArgument('no_release', default_value='false'),
        DeclareLaunchArgument('no_home', default_value='false'),
        OpaqueFunction(function=launch_node),
    ])
