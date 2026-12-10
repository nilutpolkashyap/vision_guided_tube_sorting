"""Pick one tube using the source-rack snapshot saved by rack localization."""
import signal

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import matches_action
from launch.events.process import SignalProcess
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def launch_nodes(context):
    filename = LaunchConfiguration('config_file').perform(context)
    with open(filename, encoding='utf-8') as stream:
        parameters = dict(yaml.safe_load(stream)['tube_grasp']['ros__parameters'])
    cache = LaunchConfiguration('rack_cache_file').perform(context).strip()
    if cache:
        parameters['rack_cache_file'] = cache
    elif not parameters.get('rack_cache_file'):
        parameters['rack_cache_file'] = PathJoinSubstitution([
            FindPackageShare('test_tube_sorting'), 'cache', 'hardware_rack_pose.yaml']).perform(context)
    grasp = Node(
        package='test_tube_sorting', executable='tube_grasp', name='tube_grasp', output='screen',
        additional_env={'PYTHONFAULTHANDLER': '1'}, parameters=[parameters, {
            'use_sim_time': False,
            'execute': ParameterValue(LaunchConfiguration('execute'), value_type=bool),
        }])
    show_view = LaunchConfiguration('show_grasp_view').perform(context).strip().lower()
    if show_view not in ('true', 'false'):
        raise ValueError('show_grasp_view must be true or false')
    if show_view == 'false':
        return [grasp]
    monitor = Node(
        package='test_tube_sorting', executable='grasp_monitor', name='grasp_monitor', output='screen',
        parameters=[{
            'grasp_node': '/tube_grasp', 'show_view': True,
            'image_topic': parameters.get('image_topic', '/camera/camera/color/image_raw'),
            'camera_info_topic': parameters.get('camera_info_topic', '/camera/camera/color/camera_info'),
            'reference_frame': parameters.get('reference_frame', 'base_link'),
            'cap_diameter': parameters.get('tube_diameter', 0.028),
            'csv_file': ParameterValue(LaunchConfiguration('grasp_csv_file'), value_type=str),
        }])
    stop_monitor = RegisterEventHandler(OnProcessExit(
        target_action=grasp, on_exit=[EmitEvent(event=SignalProcess(
            signal_number=signal.SIGINT, process_matcher=matches_action(monitor)))]))
    return [stop_monitor, monitor, grasp]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value=PathJoinSubstitution([
            FindPackageShare('test_tube_sorting'), 'config', 'tube_grasp.yaml']),
            description='Grasp, RGB-D, IBVS, gripper, lift and scan-pose settings'),
        DeclareLaunchArgument('rack_cache_file', default_value='',
            description='Source-rack snapshot; empty uses this package cache/hardware_rack_pose.yaml'),
        DeclareLaunchArgument('execute', default_value='true'),
        DeclareLaunchArgument('show_grasp_view', default_value='true'),
        DeclareLaunchArgument('grasp_csv_file', default_value=''),
        OpaqueFunction(function=launch_nodes),
    ])
