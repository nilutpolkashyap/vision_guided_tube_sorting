"""Rotate joint 6 in steps, scanning the existing camera topic at each angle."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    options = {
        'start_degrees': ('-140.0', float, 'Absolute starting joint-6 angle in degrees'),
        'end_degrees': ('140.0', float, 'Absolute final joint-6 angle in degrees'),
        'step_degrees': ('20.0', float, 'Positive angular increment; direction is chosen automatically'),
        'joint_speed_deg_s': ('30.0', float, 'Maximum rotation speed in degrees per second'),
        'settle_seconds': ('0.3', float, 'Wait after each verified move before scanning'),
        'scan_seconds': ('1.0', float, 'Stationary scanning time at each angle'),
        'confirm_frames': ('2', int, 'Consecutive matching processed frames needed to confirm a code'),
        'decode_rate': ('8.0', float, 'Maximum barcode decoding rate in Hz'),
        'stop_on_read': ('false', bool, 'Stop at the first confirmed code instead of scanning all angles'),
        'image_topic': ('/scanner_camera/image_raw', str, 'Existing scanner camera image topic'),
        'show_window': ('true', bool, 'Display the live camera, angle and barcode results'),
        'keep_window_open': ('true', bool, 'Keep the results window open after the last angle'),
        'csv_file': ('', str, 'Optional CSV output file; overwritten at startup'),
    }
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=value[0], description=value[2])
          for name, value in options.items()],
        Node(package='test_tube_sorting', executable='barcode_step_scan',
             name='barcode_step_scan', output='screen', parameters=[{
                 name: ParameterValue(LaunchConfiguration(name), value_type=value[1])
                 for name, value in options.items()
             }]),
    ])
