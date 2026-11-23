"""Simulated project stack: Gazebo + MoveIt, the real 8 x 3 rack at a FIXED, known pose, and the wrist
D405 mounted as on a real bot (its hand-eye calibration), so the real-robot scripts run unchanged.

    ros2 launch kinova_gen3_lite_bringup sim_stack.launch.py                        # Bot 3 camera, default rack spot
    ros2 launch kinova_gen3_lite_bringup sim_stack.launch.py rack_pose:=0.33,-0.10,5
    ros2 launch kinova_gen3_lite_bringup sim_stack.launch.py bot:=bot2 rviz:=false
    ros2 launch kinova_gen3_lite_bringup sim_stack.launch.py gui:=false rviz:=false   # headless (server only)

What it adds to sim_moveit.launch.py (which it includes, without the old baseline racks / tubes):
  - camera: end_effector_link -> camera_link from config/hand_eye_setups/<bot>.yaml (so the sim camera
    sits where the TF says: a perfect hand-eye), 1280 x 720, D405 field of view
  - rack: models/real_rack (CAD, plate top PLATE_TOP above the table) at rack_pose = "x,y,yaw_deg" of the
    plate-top centre in base_link (the tabletop is base_link z = 0 in this sim)
  - the topics / frames of the real stack: depth also on /camera/camera/aligned_depth_to_color/image_raw
    (the sim RGB-D camera is registered already), camera_color_optical_frame (= the sim optical frame)
  - config/session.yaml with bot 'sim:<bot>', table_flat true and the TRUE rack pose (rack_truth), which
    scripts/rack_aruco_viz.py --fixed sim publishes as TF base_link -> rack (no marker needed)
  - rack_viz:=true (default) starts that visualiser too
"""
import math
import os
import time

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction, \
    SetLaunchConfiguration, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

HERE = os.path.dirname(os.path.realpath(__file__))
CONFIG = os.path.normpath(os.path.join(HERE, '..', 'config'))
SCRIPTS = os.path.normpath(os.path.join(HERE, '..', '..', 'scripts'))
SESSION_FILE = os.path.join(CONFIG, 'session.yaml')
TABLETOP_Z = 0.7654          # world z of base_link = the tabletop (gen3_lite.urdf.xacro)
PLATE_TOP = 0.068            # m, plate top above the table (user, 2026-11-22; CAD walls give 0.062)
DEFAULT_RACK_POSE = '0.30,-0.12,0'
WIDTH, HEIGHT = 1280, 720
FX_1280 = 435.04 * WIDTH / 848          # D405 colour fx (Bot 3 factory intrinsics at 848x480), scaled
HFOV = 2 * math.atan(WIDTH / 2 / FX_1280)


def quat_to_rpy(x, y, z, w):
    """URDF rpy (R = Rz(yaw) Ry(pitch) Rx(roll))."""
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def setup(context):
    L = LaunchConfiguration
    bot = L('bot').perform(context).strip()
    path = os.path.join(CONFIG, 'hand_eye_setups', f'{bot}.yaml')
    with open(path) as f:
        he = yaml.safe_load(f)
    rpy = quat_to_rpy(he['qx'], he['qy'], he['qz'], he['qw'])
    x, y, yaw_deg = (float(v) for v in L('rack_pose').perform(context).split(','))
    xacro_args = (f"camera_xyz:='{he['x']} {he['y']} {he['z']}' camera_rpy:='{rpy[0]} {rpy[1]} {rpy[2]}' "
                  f"camera_width:={WIDTH} camera_height:={HEIGHT} camera_hfov:={HFOV:.6f} camera_far:=1.0")
    session = {'bot': f'sim:{bot}', 'hand_eye_file': path, 'table_flat': True,
               'camera_profile': f'{WIDTH},{HEIGHT},30', 'sim': True,
               'rack_truth': {'x': x, 'y': y, 'z': PLATE_TOP, 'yaw_deg': yaw_deg},
               'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(SESSION_FILE, 'w') as f:
        f.write('# written by sim_stack.launch.py at start-up: the setup of the running (simulated) stack\n')
        yaml.safe_dump(session, f, sort_keys=False)
    print(f'[sim_stack] camera of {bot} ({path}), {WIDTH}x{HEIGHT} hfov {math.degrees(HFOV):.1f} deg; '
          f'rack plate-top centre at x {x:.3f} y {y:.3f} z {PLATE_TOP:.3f} yaw {yaw_deg:.1f} deg (base_link)')
    desc = get_package_share_directory('kinova_gen3_lite_description')
    # Objects file for the robot description (its gripper gets one tube-attach plugin per listed tube)
    # and the baseline spawner (switched off): no tubes yet, else the plugins warn every step.
    with open(os.path.join(desc, 'config', 'tabletop_objects.yaml')) as f:
        objects = yaml.safe_load(f)
    objects['test_tubes'] = []
    objects_file = os.path.expanduser('~/.ros/sim_stack_objects.yaml')
    os.makedirs(os.path.dirname(objects_file), exist_ok=True)
    with open(objects_file, 'w') as f:
        yaml.safe_dump(objects, f, sort_keys=False)
    world = os.path.join(desc, 'worlds', 'camera.sdf')
    gui = L('gui').perform(context).lower() in ('true', '1', 'yes')
    gz_args = (f'-r -v 3 {world}' if gui else f'-s -r -v 3 --headless-rendering {world}') + \
        ' --physics-engine gz-physics-bullet-featherstone-plugin'
    actions = [
        SetLaunchConfiguration('spawn_table_objects', 'false'),     # no baseline racks / tubes
        SetLaunchConfiguration('gz_args', gz_args),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('kinova_gen3_lite_bringup'), 'launch', 'sim_moveit.launch.py')),
            launch_arguments={'rviz': L('rviz').perform(context), 'xacro_args': xacro_args,
                              'objects_config': objects_file}.items()),
        Node(package='ros_gz_sim', executable='create', name='spawn_real_rack', output='screen',
             arguments=['-file', os.path.join(desc, 'models', 'real_rack', 'model.sdf'), '-name', 'real_rack',
                        '-allow_renaming', 'false', '-x', str(x), '-y', str(y), '-z', str(TABLETOP_Z + PLATE_TOP),
                        '-Y', str(math.radians(yaw_deg))]),
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='d405_aligned_depth_bridge',
             output='screen', arguments=['/d405/depth_image@sensor_msgs/msg/Image[gz.msgs.Image'],
             remappings=[('/d405/depth_image', '/camera/camera/aligned_depth_to_color/image_raw')],
             parameters=[{'use_sim_time': True}]),
        Node(package='tf2_ros', executable='static_transform_publisher', name='sim_color_optical_tf',
             arguments=['--frame-id', 'camera_depth_optical_frame', '--child-frame-id', 'camera_color_optical_frame']),
    ]
    if L('rack_viz').perform(context).lower() in ('true', '1', 'yes'):
        actions.append(TimerAction(period=15.0, actions=[ExecuteProcess(
            cmd=['python3', os.path.join(SCRIPTS, 'rack_aruco_viz.py'), '--fixed', 'sim'],
            name='rack_viz', output='screen')]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('bot', default_value='bot3', description='whose camera mount to simulate'),
        DeclareLaunchArgument('rack_pose', default_value=DEFAULT_RACK_POSE,
                              description='plate-top centre "x,y,yaw_deg" in base_link'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('gui', default_value='true', description='Gazebo window (false: server only)'),
        DeclareLaunchArgument('rack_viz', default_value='true',
                              description='start scripts/rack_aruco_viz.py --fixed sim (TF + RViz + collision)'),
        OpaqueFunction(function=setup),
    ])
