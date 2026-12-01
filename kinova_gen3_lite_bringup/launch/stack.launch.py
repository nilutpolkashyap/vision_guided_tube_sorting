"""Project robot stack: Kinova Gen3 Lite driver + MoveIt (+ RViz), RealSense D405, hand-eye TF.

    ros2 launch kinova_gen3_lite_bringup stack.launch.py                # Bot 3 (the default bot)
    ros2 launch kinova_gen3_lite_bringup stack.launch.py launch_rviz:=false robot_ip:=192.168.1.10
    ros2 launch kinova_gen3_lite_bringup stack.launch.py bot:=bot2      # config/hand_eye_setups/bot2.yaml
    ros2 launch kinova_gen3_lite_bringup stack.launch.py bot:= hand_eye_file:=<any calibration yaml>
    ros2 launch kinova_gen3_lite_bringup stack.launch.py camera_profile:=848,480,30   # override (e.g. USB 2)

Started by scripts/auto_hand_eye.py for the standalone calibration; use it for the other scripts
too (instead of the HW7 launch, which publishes its own, hard-coded hand-eye transform).

hand-eye: end_effector_link -> camera_link of the bot in use: config/hand_eye_setups/<bot>.yaml with
bot:=... (default bot3, the arm in use), or with bot:= (empty) hand_eye_file:=... (default
config/hand_eye.yaml). Camera: colour + depth at camera_profile (default 1280x720 at 30 Hz, needs
USB 3), depth aligned to colour, no decimation (full resolution for the hole / square fits).
The bot file can carry the bot's camera_profile and table_flat (true: the table is level in
base_link, so the scripts take the plate normal as base_link z).

Rack (rack:=...): saved (default) = if config/rack_poses/<bot>.yaml exists, start
scripts/rack_aruco_viz.py --fixed saved (TF base_link -> rack, RViz geometry, collision object; the rack is
taped down, so no marker each run); aruco = rack_aruco_viz.py with the marker (live); none = neither.
Re-measure the saved pose with `python3 scripts/locate_rack.py` when the rack or the arm's mount moves.

Writes config/session.yaml (gitignored): which bot / calibration file this stack runs with,
table_flat and the camera profile. The scripts read it through scripts/session.py.
"""
import os
import time

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction, \
    TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

# realpath: works from the source tree and from the (symlinked) install
CONFIG = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', 'config')
HAND_EYE_FILE = os.path.normpath(os.path.join(CONFIG, 'hand_eye.yaml'))
SETUPS = os.path.normpath(os.path.join(CONFIG, 'hand_eye_setups'))
SESSION_FILE = os.path.normpath(os.path.join(CONFIG, 'session.yaml'))
SCRIPTS = os.path.normpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', 'scripts'))
DEFAULT_PROFILE = '1280,720,30'


def hand_eye_path(context):
    bot = LaunchConfiguration('bot').perform(context).strip()
    if not bot:
        return LaunchConfiguration('hand_eye_file').perform(context)
    path = os.path.join(SETUPS, bot if bot.endswith('.yaml') else bot + '.yaml')
    if not os.path.exists(path):
        known = sorted(f[:-5] for f in os.listdir(SETUPS) if f.endswith('.yaml'))
        raise RuntimeError(f'no calibration for bot {bot!r} ({path}); known: {known}')
    return path


def hand_eye_node(path):
    with open(path) as f:
        he = yaml.safe_load(f)
    args = []
    for k in ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'):
        args += [f'--{k}', str(he[k])]
    return Node(package='tf2_ros', executable='static_transform_publisher', name='hand_eye_tf',
                output='screen', arguments=args + ['--frame-id', he['parent'], '--child-frame-id', he['child']])


def setup(context):
    L = LaunchConfiguration
    path = hand_eye_path(context)
    with open(path) as f:
        he = yaml.safe_load(f)
    profile = L('camera_profile').perform(context).strip() or str(he.get('camera_profile', DEFAULT_PROFILE))
    bot = L('bot').perform(context).strip()
    session = {'bot': bot or 'default', 'hand_eye_file': path, 'table_flat': bool(he.get('table_flat', False)),
               'camera_profile': profile, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(SESSION_FILE, 'w') as f:
        f.write('# written by stack.launch.py at start-up: the setup of the running stack\n')
        yaml.safe_dump(session, f, sort_keys=False)
    print(f'[stack] bot {session["bot"]}: {path}, camera {profile}, table_flat {session["table_flat"]}')
    realsense = {
        'camera_name': 'camera',
        'camera_namespace': 'camera',
        'depth_module.color_profile': profile,      # the D405 colour stream comes from its depth module
        'depth_module.depth_profile': profile,
        'pointcloud.enable': 'false',
        'align_depth.enable': 'true',
        'decimation_filter.enable': 'false',
        'spatial_filter.enable': 'true',
        'temporal_filter.enable': 'true',
        'hole_filling_filter.enable': 'true',
    }
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution(
                [FindPackageShare('kinova_gen3_lite_moveit_config'), 'launch', 'robot.launch.py'])),
            launch_arguments={'robot_ip': L('robot_ip'), 'launch_rviz': L('launch_rviz')}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution(
                [FindPackageShare('realsense2_camera'), 'launch', 'rs_launch.py'])),
            launch_arguments=realsense.items()),
        hand_eye_node(path),
    ] + rack_viz(L('rack').perform(context).strip(), bot)


def rack_viz(mode, bot):
    """rack_aruco_viz.py: saved pose of this bot (if any), live marker, or nothing."""
    script = os.path.join(SCRIPTS, 'rack_aruco_viz.py')
    saved = os.path.join(CONFIG, 'rack_poses', f'{bot}.yaml')
    if mode == 'saved':
        if not bot or not os.path.exists(saved):
            print(f'[stack] rack: no saved pose for bot {bot or "(none)"} ({saved}); start rack_aruco_viz.py yourself')
            return []
        args = ['--fixed', 'saved']
        print(f'[stack] rack: fixed pose from {saved}')
    elif mode == 'aruco':
        args = []
    else:
        return []
    # after MoveIt is up, so the collision object reaches the planning scene
    return [TimerAction(period=10.0, actions=[ExecuteProcess(cmd=['python3', script] + args, name='rack_viz',
                                                             output='screen')])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robot_ip', default_value='192.168.1.10'),
        DeclareLaunchArgument('launch_rviz', default_value='true'),
        DeclareLaunchArgument('bot', default_value='bot3',
                              description='bot in use (default bot3) = config/hand_eye_setups/<bot>.yaml; '
                                          'empty: use hand_eye_file'),
        DeclareLaunchArgument('hand_eye_file', default_value=HAND_EYE_FILE,
                              description='hand-eye calibration yaml (default: the active config/hand_eye.yaml)'),
        DeclareLaunchArgument('camera_profile', default_value='',
                              description='D405 colour + depth "width,height,fps"; default: the bot file\'s '
                                          'camera_profile, else 1280,720,30 (848,480,30 on USB 2)'),
        DeclareLaunchArgument('rack', default_value='saved',
                              description='saved: rack_aruco_viz.py --fixed saved if config/rack_poses/<bot>.yaml '
                                          'exists; aruco: live marker; none'),
        OpaqueFunction(function=setup),
    ])
