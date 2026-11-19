"""Simulate the Gen3 Lite and gripper with Gazebo Harmonic and ros2_control."""

import os
import math
import re
import xml.etree.ElementTree as ET

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable, DeclareLaunchArgument, EmitEvent, ExecuteProcess, TimerAction,
    IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def after_success(actions):
    """Start dependents only if the preceding process succeeded."""
    def callback(event, context):
        if event.returncode != 0:
            return [EmitEvent(event=Shutdown(reason='Robot spawn or controller startup failed.'))]
        return actions
    return callback


def compose_poses(parent, child):
    """Compose XYZ/RPY poses without adding runtime TF dependencies."""
    def rotation(pose):
        r, p, y = pose[3:]
        cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
        return [
            [cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
            [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
            [-sp, cp*sr, cp*cr],
        ]
    a, b = rotation(parent), rotation(child)
    xyz = [parent[i] + sum(a[i][k]*child[k] for k in range(3)) for i in range(3)]
    rot = [[sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    cp = math.hypot(rot[0][0], rot[1][0])
    pitch = math.atan2(-rot[2][0], cp)
    if cp > 1e-10:
        roll, yaw = math.atan2(rot[2][1], rot[2][2]), math.atan2(rot[1][0], rot[0][0])
    else:
        roll, yaw = math.atan2(-rot[1][2], rot[1][1]), 0.0
    return xyz + [roll, pitch, yaw]


def build_tube_sdf(model_file, tube, colors):
    """Apply a named palette color to a tube instance without editing its STL."""
    name = tube['name']
    if not isinstance(name, str) or re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', name) is None:
        raise ValueError('Tube names must start with a letter and contain letters, numbers, or underscores')
    color_name = tube.get('color', 'red')
    if not isinstance(color_name, str) or color_name not in colors:
        raise ValueError(f'Unknown color {color_name!r} for tube {name}; choose a name from colors')
    rgba = colors[color_name]
    if not isinstance(rgba, (list, tuple)) or len(rgba) != 4:
        raise ValueError(f'Color {color_name} must have four RGBA channels in [0, 1]')
    try:
        values = [float(value) for value in rgba]
    except (TypeError, ValueError) as error:
        raise ValueError(f'Color {color_name} must have four numeric RGBA channels') from error
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
        raise ValueError(f'Color {color_name} channels must be finite and in [0, 1]')
    root = ET.parse(model_file).getroot()
    root.find('model').set('name', name)
    for visual in root.findall('model/link/visual'):
        material = visual.find('material')
        if material is None:
            material = ET.SubElement(visual, 'material')
        for channel in ['ambient', 'diffuse']:
            element = material.find(channel)
            if element is None:
                element = ET.SubElement(material, channel)
            element.text = ' '.join(str(value) for value in values)
    # Publish the tube's world pose on /model/<name>/pose (bridged to ROS as
    # geometry_msgs/PoseStamped). Ground truth for grasping and success checks.
    publisher = ET.SubElement(root.find('model'), 'plugin', {
        'filename': 'gz-sim-pose-publisher-system', 'name': 'gz::sim::systems::PosePublisher'})
    for key, value in [('publish_link_pose', 'false'), ('publish_visual_pose', 'false'),
                       ('publish_collision_pose', 'false'), ('publish_sensor_pose', 'false'),
                       ('publish_nested_model_pose', 'false'), ('publish_model_pose', 'true'),
                       ('use_pose_vector_msg', 'false'), ('update_frequency', '50')]:
        ET.SubElement(publisher, key).text = value
    barcode = tube.get('barcode', {})
    if barcode and barcode.get('enabled', True):
        payload = barcode['id']
        if not isinstance(payload, str) or re.fullmatch(r'(?:[0-9]{2}){1,16}', payload) is None:
            raise ValueError('Barcode ID must be a quoted, even-length numeric string (2–32 digits)')
        texture = f'code128_{payload}.png'
        texture_file = os.path.join(os.path.dirname(model_file), '..', 'barcodes', 'textures', texture)
        if not os.path.isfile(texture_file):
            raise ValueError(f'Missing barcode texture {texture}; run scripts/generate_tube_barcodes.py')
        height, yaw = float(barcode.get('z', 0.09)), float(barcode.get('yaw', -math.pi/2))
        if not math.isfinite(height) or not math.isfinite(yaw) or not 0.02 <= height <= 0.12:
            raise ValueError('Barcode centre z must be 0.02–0.12 m above tube bottom; yaw must be finite')
        # Same rigid body as the tube; no added collisions, joints, or inertia.
        visual = ET.SubElement(root.find('model/link'), 'visual', {'name': 'barcode_label'})
        ET.SubElement(visual, 'pose').text = f'0 0 {height} 0 0 {yaw}'
        ET.SubElement(visual, 'cast_shadows').text = 'false'
        mesh = ET.SubElement(ET.SubElement(visual, 'geometry'), 'mesh')
        ET.SubElement(mesh, 'uri').text = (
            'package://kinova_gen3_lite_description/models/barcodes/curved_label.dae')
        material = ET.SubElement(visual, 'material')
        ET.SubElement(material, 'ambient').text = '1 1 1 1'
        ET.SubElement(material, 'diffuse').text = '1 1 1 1'
        metal = ET.SubElement(ET.SubElement(material, 'pbr'), 'metal')
        ET.SubElement(metal, 'albedo_map').text = (
            f'package://kinova_gen3_lite_description/models/barcodes/textures/{texture}')
        ET.SubElement(metal, 'metalness').text = '0'
        ET.SubElement(metal, 'roughness').text = '1'
    return ET.tostring(root, encoding='unicode')


def build_rack_sdf(model_file, name, markers, role):
    """Add a distinct textured marker and backing plate to a rack instance."""
    root = ET.parse(model_file).getroot()
    model = root.find('model')
    model.set('name', name)
    if not markers.get('enabled', False):
        return ET.tostring(root, encoding='unicode')
    if markers.get('dictionary') != 'DICT_4X4_50':
        raise ValueError('Bundled marker textures use DICT_4X4_50')
    ids = [markers[key]['id'] for key in ['source', 'destination']]
    if any(type(value) is not int or value not in [0, 1] for value in ids) or ids[0] == ids[1]:
        raise ValueError('Rack marker IDs must be distinct; bundled IDs are 0 and 1')
    length = float(markers['marker_length'])
    if not math.isfinite(length) or length <= 0:
        raise ValueError('marker_length must be finite and positive')
    config = markers[role]
    pose = config['pose']
    if len(pose) != 6 or not all(math.isfinite(float(v)) for v in pose):
        raise ValueError('Marker pose must contain six finite XYZ/RPY values')
    # The black square occupies 6/8 of the image; the rest is a white margin.
    board_size = length * 8 / 6
    backing_pose = compose_poses(pose, [0, 0, -0.0011, 0, 0, 0])
    link = model.find('link')

    def set_pose(element, values):
        ET.SubElement(element, 'pose').text = ' '.join(str(v) for v in values)

    # The print is 0.1 mm above the backing face to avoid z-fighting.
    for kind in ['visual', 'collision']:
        board = ET.SubElement(link, kind, {'name': f'aruco_backing_{kind}'})
        set_pose(board, backing_pose)
        box = ET.SubElement(ET.SubElement(board, 'geometry'), 'box')
        ET.SubElement(box, 'size').text = f'{board_size} {board_size} 0.002'
        if kind == 'visual':
            material = ET.SubElement(board, 'material')
            ET.SubElement(material, 'ambient').text = '1 1 1 1'
            ET.SubElement(material, 'diffuse').text = '1 1 1 1'
    printed = ET.SubElement(link, 'visual', {'name': 'aruco_print'})
    set_pose(printed, pose)
    plane = ET.SubElement(ET.SubElement(printed, 'geometry'), 'plane')
    ET.SubElement(plane, 'normal').text = '0 0 1'
    ET.SubElement(plane, 'size').text = f'{board_size} {board_size}'
    material = ET.SubElement(printed, 'material')
    ET.SubElement(material, 'ambient').text = '1 1 1 1'
    ET.SubElement(material, 'diffuse').text = '1 1 1 1'
    metal = ET.SubElement(ET.SubElement(material, 'pbr'), 'metal')
    ET.SubElement(metal, 'albedo_map').text = (
        'package://kinova_gen3_lite_description/models/markers/textures/'
        f"aruco_4x4_50_{config['id']}.png")
    ET.SubElement(metal, 'metalness').text = '0'
    ET.SubElement(metal, 'roughness').text = '1'
    return ET.tostring(root, encoding='unicode')


def spawn_tabletop_models(context):
    """Insert full and empty fixed racks, with four tubes in the first rack."""
    table_x = float(LaunchConfiguration('table_x').perform(context))
    table_y = float(LaunchConfiguration('table_y').perform(context))
    tabletop_z = (float(LaunchConfiguration('table_z').perform(context)) +
                  float(LaunchConfiguration('tabletop_height').perform(context)))
    share = get_package_share_directory('kinova_gen3_lite_description')
    with open(LaunchConfiguration('objects_config').perform(context), encoding='utf-8') as stream:
        placements = yaml.safe_load(stream)
    rack_pose = placements['rack_pose']
    rack_collision = LaunchConfiguration('rack_collision').perform(context)
    rack_model = 'test_tube_rack_mesh' if rack_collision == 'mesh' else 'test_tube_rack'
    markers = placements.get('aruco_markers', {'enabled': False})
    def make_rack(name, pose, role):
        if len(pose) != 6 or not all(math.isfinite(float(v)) for v in pose):
            raise ValueError('Each rack pose must contain six finite XYZ/RPY values')
        return Node(
            package='ros_gz_sim', executable='create', output='screen',
            name=f'spawn_{name}',
            arguments=[
                '-string', build_rack_sdf(
                    os.path.join(share, 'models', rack_model, 'model.sdf'), name, markers, role),
                '-name', name, '-allow_renaming', 'false',
                '-x', str(table_x + pose[0]), '-y', str(table_y + pose[1]),
                '-z', str(tabletop_z + pose[2]),
                '-R', str(pose[3]), '-P', str(pose[4]), '-Y', str(pose[5]),
            ],
        )

    rack = make_rack('test_tube_rack', rack_pose, 'source')
    empty_rack = make_rack('test_tube_rack_empty', placements['empty_rack_pose'], 'destination')
    tubes = []
    rack_world_pose = [table_x + rack_pose[0], table_y + rack_pose[1],
                       tabletop_z + rack_pose[2], *rack_pose[3:]]
    # Resolve the configured rack-relative poses before spawning each tube.
    # No fixed joint is added: tubes remain dynamic after spawning.
    names = {'test_tube_rack', 'test_tube_rack_empty', 'table'}
    for tube in placements['test_tubes']:
        pose = tube['pose']
        if len(pose) != 6 or not all(math.isfinite(float(v)) for v in pose):
            raise ValueError('Each test tube pose must contain six finite XYZ/RPY values')
        world_pose = compose_poses(rack_world_pose, pose)
        tube_sdf = build_tube_sdf(
            os.path.join(share, 'models', 'test_tube', 'model.sdf'), tube, placements['colors'])
        if tube['name'] in names:
            raise ValueError(f"Duplicate or reserved object name: {tube['name']}")
        names.add(tube['name'])
        spawn_tube = Node(
            package='ros_gz_sim', executable='create', output='screen',
            name=f"spawn_{tube['name']}",
            arguments=[
                '-string', tube_sdf,
                '-name', tube['name'], '-allow_renaming', 'false',
                '-x', str(world_pose[0]), '-y', str(world_pose[1]), '-z', str(world_pose[2]),
                '-R', str(world_pose[3]), '-P', str(world_pose[4]), '-Y', str(world_pose[5]),
            ],
        )
        # The gripper's DetachableJoint (urdf/tube_grasp.xacro) welds each tube as
        # soon as it appears; release it so the sim starts with free tubes. Repeat
        # the publish in case gz-transport discovery is still in progress.
        detach_topic = f"/tube_grasp/{tube['name']}/detach"
        release = ExecuteProcess(
            cmd=['bash', '-c', 'for i in 1 2 3; do gz topic -t ' + detach_topic +
                 " -m gz.msgs.Empty -p ' '; sleep 0.5; done"],
            output='log',
        )
        tubes += [
            RegisterEventHandler(OnProcessExit(target_action=spawn_tube, on_exit=after_success([
                TimerAction(period=2.0, actions=[release]),
            ]))),
            spawn_tube,
        ]
    # Tube grasp (DetachableJoint) control topics and ground-truth tube poses.
    # See urdf/tube_grasp.xacro and the PosePublisher added in build_tube_sdf.
    bridge_args = []
    for tube in placements['test_tubes']:
        topic = f"/tube_grasp/{tube['name']}"
        bridge_args += [f'{topic}/attach@std_msgs/msg/Empty]gz.msgs.Empty',
                        f'{topic}/detach@std_msgs/msg/Empty]gz.msgs.Empty',
                        f'{topic}/state@std_msgs/msg/String[gz.msgs.StringMsg',
                        f"/model/{tube['name']}/pose@geometry_msgs/msg/PoseStamped[gz.msgs.Pose"]
    grasp_bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge', name='tube_grasp_bridge',
        output='screen', arguments=bridge_args, parameters=[{'use_sim_time': True}],
    )
    return [
        RegisterEventHandler(OnProcessExit(target_action=rack, on_exit=after_success(tubes))),
        rack,
        empty_rack,
        grasp_bridge,
    ]


def generate_launch_description():
    share = FindPackageShare('kinova_gen3_lite_description')
    controllers = PathJoinSubstitution([share, 'config', 'ros2_controllers.yaml'])
    description = ParameterValue(Command([
        FindExecutable(name='xacro'), ' ',
        PathJoinSubstitution([share, 'urdf', LaunchConfiguration('description_file')]),
        ' sim_gazebo:=true controllers_file:=', controllers,
        ' objects_config:=', LaunchConfiguration('objects_config'),
        ' ', LaunchConfiguration('xacro_args'),
    ]), value_type=str)
    spawn = Node(
        package='ros_gz_sim', executable='create', output='screen',
        arguments=['-topic', '/robot_description', '-name', 'gen3_lite',
                   '-allow_renaming', 'false'],
    )
    table = Node(
        package='ros_gz_sim', executable='create', output='screen',
        name='spawn_table',
        condition=IfCondition(LaunchConfiguration('spawn_table')),
        arguments=[
            '-file', PathJoinSubstitution([share, 'models', 'table', 'model.sdf']),
            '-name', 'table', '-allow_renaming', 'false',
            '-x', LaunchConfiguration('table_x'),
            '-y', LaunchConfiguration('table_y'),
            '-z', LaunchConfiguration('table_z'),
        ],
    )

    def spawner(name):
        return Node(
            package='controller_manager', executable='spawner', output='screen',
            arguments=[name, '-c', '/controller_manager',
                       '--controller-manager-timeout', '120'],
        )

    joint_states = spawner('joint_state_broadcaster')
    arm = spawner('joint_trajectory_controller')
    gripper = spawner('gen3_lite_2f_gripper_controller')
    return LaunchDescription([
        DeclareLaunchArgument('description_file', default_value='gen3_lite.urdf.xacro'),
        DeclareLaunchArgument('xacro_args', default_value=''),
        DeclareLaunchArgument('rviz_config', default_value='gen3_lite.rviz'),
        DeclareLaunchArgument(
            'objects_config', default_value=PathJoinSubstitution([share, 'config', 'tabletop_objects.yaml']),
            description='YAML file containing rack poses, tube poses, and named colors.',
        ),
        DeclareLaunchArgument('rack_collision', default_value='simplified',
                              choices=['simplified', 'mesh'],
                              description='Simplified rack physics or the previous detailed mesh collisions.'),
        DeclareLaunchArgument('spawn_table', default_value='true',
                              description='Spawn the custom table.stl model.'),
        DeclareLaunchArgument('spawn_table_objects', default_value='true',
                              description='Spawn two fixed racks and four tubes after the table is ready.'),
        DeclareLaunchArgument('table_x', default_value='0.50'),
        DeclareLaunchArgument('table_y', default_value='0.0'),
        DeclareLaunchArgument('table_z', default_value='0.0',
                              description='Height of the table feet above the world origin.'),
        DeclareLaunchArgument('tabletop_height', default_value='0.7654',
                              description='Tabletop height above table origin, used to place the racks.'),
        DeclareLaunchArgument(
            'gz_args',
            default_value='-r -v 3 empty.sdf --physics-engine gz-physics-bullet-featherstone-plugin',
            description='Gazebo arguments; add -s for server only.',
        ),
        DeclareLaunchArgument('rviz', default_value='true', description='Also start RViz.'),        # package://kortex_description/... resolves from its containing share directory.
        AppendEnvironmentVariable(
            'GZ_SIM_RESOURCE_PATH',
            os.path.dirname(get_package_share_directory('kortex_description')),
        ),
        AppendEnvironmentVariable(
            'GZ_SIM_RESOURCE_PATH',
            os.path.dirname(get_package_share_directory('kinova_gen3_lite_description')),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                FindPackageShare('ros_gz_sim'), 'launch', 'gz_sim.launch.py',
            ])),
            launch_arguments={'gz_args': LaunchConfiguration('gz_args')}.items(),
        ),
        Node(
            package='ros_gz_bridge', executable='parameter_bridge', output='screen',
            arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
        ),
        Node(
            package='robot_state_publisher', executable='robot_state_publisher',
            parameters=[{'robot_description': description, 'use_sim_time': True}],
            output='screen',
        ),
        RegisterEventHandler(OnProcessExit(
            target_action=spawn, on_exit=after_success([table, joint_states]),
        )),
        RegisterEventHandler(OnProcessExit(
            target_action=joint_states, on_exit=after_success([arm]),
        )),
        RegisterEventHandler(OnProcessExit(
            target_action=arm, on_exit=after_success([gripper]),
        )),
        # Racks and tubes are spawned only once all controllers are up. Models
        # created while gz_ros2_control is still initialising inside the server
        # exist in physics but are often never sent to the Gazebo GUI (missing
        # from its entity tree and 3D view). The table is up long before this.
        RegisterEventHandler(OnProcessExit(
            target_action=gripper, on_exit=after_success([
                OpaqueFunction(
                    function=spawn_tabletop_models,
                    condition=IfCondition(LaunchConfiguration('spawn_table_objects')),
                ),
            ]),
        )),
        spawn,
        Node(
            package='rviz2', executable='rviz2',
            arguments=['-d', PathJoinSubstitution([share, 'rviz', LaunchConfiguration('rviz_config')])],
            parameters=[{'use_sim_time': True}],
            condition=IfCondition(LaunchConfiguration('rviz')),
        ),
    ])
