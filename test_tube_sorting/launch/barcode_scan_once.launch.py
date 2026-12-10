"""Headless Code 128 scan: -140 to +140 deg, stop and exit on first read."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    options = {
        'start_degrees': ('-140.0', float),
        'end_degrees': ('140.0', float),
        'step_degrees': ('20.0', float),
        'scan_seconds': ('1.0', float),
        'joint_speed_deg_s': ('30.0', float),
        'image_topic': ('/scanner_camera/image_raw', str),
        'csv_file': ('/tmp/barcode_angles.csv', str),
    }
    parameters = {name: ParameterValue(LaunchConfiguration(name), value_type=value[1])
                  for name, value in options.items()}
    parameters.update(show_window=False, keep_window_open=False, stop_on_read=True, confirm_frames=1)
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=value[0]) for name, value in options.items()],
        Node(package='test_tube_sorting', executable='barcode_scan_once',
             name='barcode_scan_once', output='screen', parameters=[parameters]),
    ])
