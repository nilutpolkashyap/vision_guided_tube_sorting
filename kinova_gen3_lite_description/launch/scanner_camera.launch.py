"""Add a fixed inspection camera to an already starting/running Gazebo world."""

import math
import xml.etree.ElementTree as ET

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

def launch_setup(context):
    share = get_package_share_directory('kinova_gen3_lite_description')

    with open(LaunchConfiguration('scanner_config').perform(context), encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    pose = [float(v) for v in config['pose']]
    if len(pose) != 6 or not all(math.isfinite(v) for v in pose):
        raise ValueError('scanner camera pose must contain six finite XYZ/RPY values')
    width, height = config['width'], config['height']
    if any(type(v) is not int or v <= 0 for v in [width, height]):
        raise ValueError('scanner camera width and height must be positive integers')
    fps, fov, near, far = [float(config[key]) for key in
                            ['fps', 'horizontal_fov', 'near', 'far']]
    if (not all(math.isfinite(v) for v in [fps, fov, near, far])
            or fps <= 0 or not 0 < fov < math.pi or not 0 < near < far):
        raise ValueError('Invalid scanner camera FPS, FOV, or clipping distances')
    root = ET.parse(f'{share}/models/scanner_camera/model.sdf').getroot()
    # ros_gz_sim create supplies an entity pose even when its flags are omitted,
    # overriding the model pose. Place the entity explicitly via spawn flags.
    root.find('model/pose').text = '0 0 0 0 0 0'
    sensor = root.find('model/link/sensor')
    for path, value in {
        'update_rate': fps, 'camera/horizontal_fov': fov,
        'camera/image/width': width, 'camera/image/height': height,
        'camera/clip/near': near, 'camera/clip/far': far,
    }.items():
        sensor.find(path).text = str(value)
    x, y, z, roll, pitch, yaw = map(str, pose)
    return [
        Node(package='ros_gz_sim', executable='create', name='spawn_scanner_camera',
             output='screen', arguments=[
                 '-string', ET.tostring(root, encoding='unicode'),
                 '-name', 'scanner_camera', '-allow_renaming', 'false',
                 '-x', x, '-y', y, '-z', z,
                 '-R', roll, '-P', pitch, '-Y', yaw,
             ]),
        Node(package='ros_gz_bridge', executable='parameter_bridge',
             name='scanner_camera_bridge', output='screen', parameters=[{
                 'config_file': f'{share}/config/scanner_camera_bridge.yaml',
                 'override_frame_id': 'scanner_camera_optical_frame',
                 'use_sim_time': True,
             }]),
        Node(package='tf2_ros', executable='static_transform_publisher',
             name='scanner_camera_world_tf', arguments=[
                 '--x', x, '--y', y, '--z', z,
                 '--roll', roll, '--pitch', pitch, '--yaw', yaw,
                 '--frame-id', 'world', '--child-frame-id', 'scanner_camera_link',
             ], parameters=[{'use_sim_time': True}]),
        Node(package='tf2_ros', executable='static_transform_publisher',
             name='scanner_camera_optical_tf', arguments=[
                 '--roll', str(-math.pi/2), '--pitch', '0', '--yaw', str(-math.pi/2),
                 '--frame-id', 'scanner_camera_link',
                 '--child-frame-id', 'scanner_camera_optical_frame',
             ], parameters=[{'use_sim_time': True}]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('scanner_config', default_value=PathJoinSubstitution([
            FindPackageShare('kinova_gen3_lite_description'), 'config', 'scanner_camera.yaml',
        ])),
        OpaqueFunction(function=launch_setup),
    ])
