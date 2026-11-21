"""Stack for the automatic hand-eye calibration (started by scripts/auto_hand_eye.py).

Kinova Gen3 Lite driver + MoveIt (+ RViz), the RealSense D405 and the hand-eye static transform
end_effector_link -> camera_link read from config/hand_eye.yaml. No HW7 nodes, no second hand-eye
transform. Can also be launched on its own:

    ros2 launch kinova_gen3_lite_bringup hand_eye_calibration.launch.py [robot_ip:=...] [launch_rviz:=false]
"""
import os

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

# realpath: works from the source tree and from the (symlinked) install
HAND_EYE_FILE = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', 'config', 'hand_eye.yaml')

# Same camera settings as the sessions so far (848x480 default profile, aligned depth, filters)
REALSENSE = {
    'camera_name': 'camera',
    'camera_namespace': 'camera',
    'pointcloud.enable': 'false',
    'align_depth.enable': 'true',
    'decimation_filter.enable': 'true',
    'spatial_filter.enable': 'true',
    'temporal_filter.enable': 'true',
    'hole_filling_filter.enable': 'true',
}


def hand_eye_node():
    with open(HAND_EYE_FILE) as f:
        he = yaml.safe_load(f)
    args = []
    for k in ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'):
        args += [f'--{k}', str(he[k])]
    return Node(package='tf2_ros', executable='static_transform_publisher', name='hand_eye_tf',
                output='screen', arguments=args + ['--frame-id', he['parent'], '--child-frame-id', he['child']])


def generate_launch_description():
    L = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument('robot_ip', default_value='192.168.1.10'),
        DeclareLaunchArgument('launch_rviz', default_value='true'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution(
                [FindPackageShare('kinova_gen3_lite_moveit_config'), 'launch', 'robot.launch.py'])),
            launch_arguments={'robot_ip': L('robot_ip'), 'launch_rviz': L('launch_rviz')}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution(
                [FindPackageShare('realsense2_camera'), 'launch', 'rs_launch.py'])),
            launch_arguments=REALSENSE.items()),
        hand_eye_node(),
    ])
