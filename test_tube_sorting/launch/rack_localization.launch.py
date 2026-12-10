"""Visit both rack observation poses, save localization and return the arm home."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
import yaml


def launch_node(context):
    with open(LaunchConfiguration('config_file').perform(context), encoding='utf-8') as stream:
        parameters = dict(yaml.safe_load(stream)['rack_localization']['ros__parameters'])
    # The shared ArUco helper also declares a single-view pose/ID. Derive them
    # from the source so users only edit the two actual observation poses/IDs.
    parameters['observation_pose'] = parameters['source_observation_pose']
    parameters['marker_id'] = parameters['source_marker_id']
    for key, filename in [('source_rack_cache_file', 'hardware_rack_pose.yaml'),
                          ('destination_rack_cache_file', 'hardware_destination_rack_pose.yaml'),
                          ('observation_joint_cache_file', 'hardware_observation_joints.yaml')]:
        if not parameters.get(key):
            parameters[key] = PathJoinSubstitution([
                FindPackageShare('test_tube_sorting'), 'cache', filename]).perform(context)
    overrides = {'use_sim_time': False,
                 'execute': ParameterValue(LaunchConfiguration('execute'), value_type=bool)}
    return [Node(package='test_tube_sorting', executable='rack_localization',
                 name='rack_localization', output='screen', parameters=[parameters, overrides])]


def generate_launch_description():
    share = FindPackageShare('test_tube_sorting')
    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value=PathJoinSubstitution([
            share, 'config', 'rack_localization.yaml']),
            description='All rack-localization poses, motion, camera, marker and geometry settings'),
        DeclareLaunchArgument('execute', default_value='true'),
        OpaqueFunction(function=launch_node),
    ])
