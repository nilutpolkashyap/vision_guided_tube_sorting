"""Run MoveIt against the already running custom Gen3 Lite Gazebo simulation."""

from pathlib import Path
import shlex
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def launch_setup(context):
    description_share = Path(get_package_share_directory('kinova_gen3_lite_description'))
    bringup_share = Path(get_package_share_directory('kinova_gen3_lite_bringup'))
    
    description_file = LaunchConfiguration('description_file').perform(context)
    mappings = {}
    for argument in shlex.split(LaunchConfiguration('xacro_args').perform(context)):
        key, separator, value = argument.partition(':=')
        if not separator:
            raise ValueError('xacro_args must contain name:=value arguments')
        mappings[key] = value
    # Gazebo owns all hardware interfaces and the controller manager. MoveIt
    # only needs geometry and must use unprefixed names matching its controllers.
    mappings.update({'sim_gazebo': 'false', 'prefix': ''})
    config = (
        MoveItConfigsBuilder(
            'gen3_lite_gen3_lite_2f', package_name='kinova_gen3_lite_moveit_config',
        )
        .robot_description(
            file_path=description_share / 'urdf' / description_file, mappings=mappings,
        )
        # the Kortex SRDF + camera_link <-> gripper_base_link (the sim camera is bolted to the gripper)
        .robot_description_semantic(file_path=bringup_share / 'config' / 'gen3_lite_d405.srdf')
        .trajectory_execution(file_path='config/moveit_controllers.yaml',
                              moveit_manage_controllers=False)
        .planning_scene_monitor(
            publish_robot_description=False, publish_robot_description_semantic=True,
        )
        # Pilz PTP (straight line in joint space) for free moves; OMPL as the
        # fallback when that line collides. Pilz needs the Cartesian limits too.
        .planning_pipelines(default_planning_pipeline='ompl',
                            pipelines=['ompl', 'pilz_industrial_motion_planner'])
        .pilz_cartesian_limits(file_path='config/pilz_cartesian_limits.yaml')
        .to_moveit_configs()
    )
    # The upstream SRDF names a different robot variant and accidentally lists
    # the arm as its own end effector. Adapt semantics for this description.
    semantic = ET.fromstring(config.robot_description_semantic['robot_description_semantic'])
    semantic.set('name', ET.fromstring(config.robot_description['robot_description']).attrib['name'])
    for end_effector in semantic.findall('end_effector'):
        end_effector.set('group', 'gripper')
        end_effector.set('parent_group', 'arm')
    config.robot_description_semantic['robot_description_semantic'] = ET.tostring(
        semantic, encoding='unicode')
    # The upstream 5 ms KDL timeout often fails on exact 6-DOF pose goals (IK
    # requests, Cartesian paths). 50 ms is still fast enough for interactive use.
    kinematics = config.robot_description_kinematics['robot_description_kinematics']['arm']
    kinematics['kinematics_solver_timeout'] = 0.05

    parameters = config.to_dict()
    parameters.update({
        'use_sim_time': True,
        'allow_trajectory_execution': True,
        'moveit_controller_manager': 'moveit_simple_controller_manager/MoveItSimpleControllerManager',
        'publish_planning_scene': True,
        'publish_geometry_updates': True,
        'publish_state_updates': True,
        'publish_transforms_updates': True,
    })
    return [
        Node(
            package='moveit_ros_move_group', executable='move_group',
            output='screen', parameters=[parameters],
        ),
        Node(
            package='rviz2', executable='rviz2', output='screen',
            arguments=['-d', str(bringup_share / 'config' / 'moveit.rviz')],
            parameters=[
                config.robot_description, config.robot_description_semantic,
                config.robot_description_kinematics, config.planning_pipelines,
                config.joint_limits, {'use_sim_time': True},
            ],
            condition=IfCondition(LaunchConfiguration('rviz')),
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument(
            'description_file', default_value='gen3_lite_d405.urdf.xacro',
            choices=['gen3_lite_d405.urdf.xacro', 'gen3_lite.urdf.xacro'],
            description='Use the same robot variant as the Gazebo launch.',
        ),
        DeclareLaunchArgument(
            'xacro_args', default_value='',
            description='Use the same camera overrides as the Gazebo launch, if any.',
        ),
        OpaqueFunction(function=launch_setup),
    ])
