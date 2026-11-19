"""Gazebo + MoveIt with the destination rack at a chosen (or random) reachable pose.

    ros2 launch tube_insertion_baseline rack_sim.launch.py                       # fixed default spot
    ros2 launch tube_insertion_baseline rack_sim.launch.py rack_pose:=0.30,-0.12,10
    ros2 launch tube_insertion_baseline rack_sim.launch.py rack_pose:=random seed:=7

``rack_pose`` is "x,y,yaw_deg" in base_link (checked against the reach / overlap
rules of tube_insertion_baseline.workspace) or "random" (sampled with ``seed``).
Writes the scene file to ``scene_dir`` (default ~/.ros/tube_insertion) plus a
``latest_scene.yaml`` copy and starts kinova_gen3_lite_bringup/sim_moveit.launch.py
with it. That file is the ground truth, used only to spawn the sim and to score
results -- the controller still finds the rack by its ArUco marker.
"""

import math
import os
import random
import shutil

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

from tube_insertion_baseline import geometry as geo
from tube_insertion_baseline import workspace as ws


# Convenient spot: in front of the robot, right of the source rack, marker facing
# the base, every cell 0.245-0.428 m from the base axis.
DEFAULT_RACK_POSE = '0.31,-0.13,0'


def setup(context):
    desc = get_package_share_directory('kinova_gen3_lite_description')
    scene_dir = os.path.expanduser(LaunchConfiguration('scene_dir').perform(context))
    os.makedirs(scene_dir, exist_ok=True)
    layout = geo.parse_rack_sdf(os.path.join(desc, 'models', 'test_tube_rack', 'model.sdf'))
    template = LaunchConfiguration('template').perform(context)
    rack_pose = LaunchConfiguration('rack_pose').perform(context).strip()
    if rack_pose == 'random':
        seed = LaunchConfiguration('seed').perform(context)
        seed = random.SystemRandom().randrange(10 ** 6) if seed == 'random' else int(seed)
        out = os.path.join(scene_dir, f'random_scene_seed{seed}.yaml')
        x, y, yaw = ws.write_random_scene(template, out, layout, seed)
        tag = f'seed {seed}'
    else:
        px, py, pyaw = (float(v) for v in rack_pose.split(','))
        out = os.path.join(scene_dir, 'fixed_scene.yaml')
        x, y, yaw = ws.write_fixed_scene(template, out, layout, (px, py, math.radians(pyaw)))
        tag = 'fixed pose'
    shutil.copyfile(out, os.path.join(scene_dir, 'latest_scene.yaml'))
    # Pass gz_args explicitly: an empty value set here would otherwise override
    # sim_moveit's default (launch configurations are shared with included files)
    # and Gazebo would start with no world.
    gz_args = LaunchConfiguration('gz_args').perform(context).strip() or (
        f"-r -v 3 {os.path.join(desc, 'worlds', 'camera.sdf')} "
        '--physics-engine gz-physics-bullet-featherstone-plugin')
    args = {'rviz': LaunchConfiguration('rviz').perform(context) or 'true', 'gz_args': gz_args}
    return [
        LogInfo(msg=f'[rack_sim] {tag}: destination rack at x={x:.3f} y={y:.3f} '
                    f'yaw={yaw * 57.29578:.1f} deg (base_link) -> {out}'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('kinova_gen3_lite_bringup'), 'launch', 'sim_moveit.launch.py')),
            launch_arguments={'objects_config': out, **args}.items(),
        ),
    ]


def generate_launch_description():
    desc = get_package_share_directory('kinova_gen3_lite_description')
    return LaunchDescription([
        DeclareLaunchArgument('rack_pose', default_value=DEFAULT_RACK_POSE,
                              description="Destination rack 'x,y,yaw_deg' in base_link, or 'random'."),
        DeclareLaunchArgument('seed', default_value='random',
                              description="With rack_pose:=random: integer seed, or 'random'."),
        DeclareLaunchArgument('template', default_value=os.path.join(desc, 'config', 'tabletop_objects.yaml'),
                              description='Scene file whose destination rack is moved.'),
        DeclareLaunchArgument('scene_dir', default_value='~/.ros/tube_insertion'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('gz_args', default_value='',
                              description='Passed to sim_moveit.launch.py if not empty.'),
        OpaqueFunction(function=setup),
    ])
