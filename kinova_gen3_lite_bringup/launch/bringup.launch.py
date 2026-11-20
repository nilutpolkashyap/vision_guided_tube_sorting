"""Launch the Kinova arm hardware, RealSense camera, and camera mounting transform."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'robot_ip', default_value='192.168.1.10',
            description='IP address of the Kinova robot.',
        ),
        DeclareLaunchArgument(
            'pointcloud_target_frame', default_value='base_link',
            description='Stationary frame for the transformed point cloud.',
        ),
        DeclareLaunchArgument(
            'pointcloud_input_topic', default_value='/camera/camera/depth/color/points',
            description='RealSense PointCloud2 topic.',
        ),
        DeclareLaunchArgument(
            'pointcloud_output_topic', default_value='/camera/points_base',
            description='PointCloud2 topic expressed in the target frame.',
        ),
        DeclareLaunchArgument(
            'table_urdf',
            default_value=PathJoinSubstitution([
                EnvironmentVariable('HOME'), 'workspace', 'kinova_ws', 'src',
                'hw7_package', 'urdf', 'table.urdf',
            ]),
            description='Table URDF to load into the MoveIt planning scene.',
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                FindPackageShare('kinova_gen3_lite_moveit_config'),
                'launch', 'robot.launch.py',
            ])),
            launch_arguments={'robot_ip': LaunchConfiguration('robot_ip')}.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                FindPackageShare('realsense2_camera'), 'launch', 'rs_launch.py',
            ])),
            launch_arguments={
                'pointcloud.enable': 'true',
                'align_depth.enable': 'true',
                'decimation_filter.enable': 'true',
                'hole_filling_filter.enable': 'true',
                'spatial_filter.enable': 'true',
                'temporal_filter.enable': 'true',
            }.items(),
        ),
        # Node(
        #     package='kinova_gen3_lite_bringup',
        #     executable='pointcloud_transform_node',
        #     output='screen',
        #     parameters=[{
        #         'target_frame': LaunchConfiguration('pointcloud_target_frame'),
        #         'input_topic': LaunchConfiguration('pointcloud_input_topic'),
        #         'output_topic': LaunchConfiguration('pointcloud_output_topic'),
        #     }],
        # ),
        # Node(
        #     package='tf2_ros',
        #     executable='static_transform_publisher',
        #     name='end_effector_to_camera',
        #     output='screen',
        #     arguments=[
        #         '--x', '-0.05996z', '--y', '0.01561', '--z', '0.04815',
        #         '--qx', '-0.003040', '--qy', '-0.703660',
        #         '--qz', '-0.015836', '--qw', '0.710354',
        #         '--frame-id', 'end_effector_link',
        #         '--child-frame-id', 'camera_link',
        #     ],
        # ),
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='end_effector_to_camera',
            output='screen',
            # Hand-eye calibration 2026-11-19 (rbe_vbm_test/tools/hand_eye_calibration.py,
            # 17 samples, consistency mean 4.4 mm, max 8.5 mm).
            arguments=[
                '--x', '0.06020', '--y', '-0.00902', '--z', '0.05666',
                '--qx', '0.707211', '--qy', '-0.010456',
                '--qz', '0.706921', '--qw', '0.002608',
                '--frame-id', 'end_effector_link',
                '--child-frame-id', 'camera_link',
            ],
        ),
        Node(
            package='hw7_package',
            executable='table_from_urdf',
            name='table_from_urdf',
            output='screen',
            arguments=['--urdf', LaunchConfiguration('table_urdf')],
        ),
    ])

