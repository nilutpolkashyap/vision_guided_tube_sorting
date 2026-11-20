"""Build the MuJoCo tube sorting scene from the same YAML the Gazebo launch uses."""

from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'models'
DEFAULT_LAYOUT = ROOT.parent / 'kinova_gen3_lite_description' / 'config' / 'tabletop_objects.yaml'

# Gazebo launch defaults: table origin at (0.5, 0, 0), robot and racks on the tabletop.
TABLE_XY = (0.5, 0.0)
TABLETOP_Z = 0.7654

TUBE_RADIUS = 0.0125
TUBE_LENGTH = 0.14
TUBE_MASS = 0.015

# Simplified rack collision from models/test_tube_rack/model.sdf: (centre, half size).
RACK_BOXES = [
    ((0, 0, 0.003), (0.1025, 0.0615, 0.003)),
    ((-0.0995, 0, 0.042), (0.003, 0.0615, 0.036)),
    ((-0.0615, 0, 0.042), (0.006, 0.0615, 0.036)),
    ((-0.0205, 0, 0.042), (0.006, 0.0615, 0.036)),
    ((0.0205, 0, 0.042), (0.006, 0.0615, 0.036)),
    ((0.0615, 0, 0.042), (0.006, 0.0615, 0.036)),
    ((0.0995, 0, 0.042), (0.003, 0.0615, 0.036)),
    ((0, -0.0585, 0.042), (0.1025, 0.003, 0.036)),
    ((0, -0.0205, 0.042), (0.1025, 0.006, 0.036)),
    ((0, 0.0205, 0.042), (0.1025, 0.006, 0.036)),
    ((0, 0.0585, 0.042), (0.1025, 0.003, 0.036)),
]
RACK_RGBA = (0.15, 0.40, 0.75, 1)


def rpy_to_quat(roll, pitch, yaw):
    """Fixed-axis XYZ (URDF/SDF convention) to a wxyz quaternion."""
    quat = np.zeros(4)
    mujoco.mju_euler2Quat(quat, np.array([roll, pitch, yaw], dtype=float), 'XYZ')
    return quat


def load_layout(path=None):
    with open(path or DEFAULT_LAYOUT, encoding='utf-8') as stream:
        return yaml.safe_load(stream)


def rack_world_pose(pose):
    pos = np.array([TABLE_XY[0] + pose[0], TABLE_XY[1] + pose[1], TABLETOP_Z + pose[2]])
    return pos, rpy_to_quat(*pose[3:])


def in_rack(rack_pose, local_pose):
    """World position of a point given in rack coordinates."""
    pos, quat = rack_world_pose(rack_pose)
    offset = np.zeros(3)
    mujoco.mju_rotVecQuat(offset, np.asarray(local_pose[:3], dtype=float), quat)
    return pos + offset


def add_rack(spec, name, pose):
    pos, quat = rack_world_pose(pose)
    rack = spec.worldbody.add_body(name=name, pos=pos, quat=quat)
    rack.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname='test_tube_rack',
                  pos=(0.082, 0.041, 0.0205), rgba=RACK_RGBA,
                  contype=0, conaffinity=0, group=2)
    for centre, half in RACK_BOXES:
        rack.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=centre, size=half, group=3,
                      rgba=RACK_RGBA)
    return rack


def add_tube(spec, tube, colors, rack_pose):
    pos = in_rack(rack_pose, tube['pose'])
    _, rack_quat = rack_world_pose(rack_pose)
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, rack_quat, rpy_to_quat(*tube['pose'][3:]))
    rgba = colors[tube.get('color', 'red')]

    body = spec.worldbody.add_body(name=tube['name'], pos=pos, quat=quat)
    body.add_freejoint(name=f"{tube['name']}_free")
    # Same inertia as the SDF model: solid cylinder about the centre.
    body.mass = TUBE_MASS
    body.ipos = (0, 0, TUBE_LENGTH / 2)
    body.inertia = (2.50859375e-05, 2.50859375e-05, 1.171875e-06)
    body.explicitinertial = True
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname='test_tube', pos=(0, 0, TUBE_RADIUS),
                  rgba=rgba, contype=0, conaffinity=0, group=2)
    body.add_geom(name=f"{tube['name']}_collision", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  pos=(0, 0, TUBE_LENGTH / 2), size=(TUBE_RADIUS, TUBE_LENGTH / 2, 0),
                  rgba=rgba, group=3, condim=4, friction=(1.0, 0.01, 0.001))
    body.add_site(name=f"{tube['name']}_top", pos=(0, 0, TUBE_LENGTH), size=(0.004, 0, 0),
                  rgba=(1, 1, 1, 0.5), group=4)


def build(layout_path=None):
    """Return an uncompiled MjSpec with robot, table, both racks and the tubes."""
    layout = load_layout(layout_path)
    spec = mujoco.MjSpec.from_file(str(MODELS / 'scene.xml'))
    for name in ['test_tube', 'test_tube_rack']:
        spec.add_mesh(name=name, file=f'objects/{name}.stl', scale=(0.001, 0.001, 0.001))

    add_rack(spec, 'source_rack', layout['rack_pose'])
    target = add_rack(spec, 'target_rack', layout['empty_rack_pose'])
    for tube in layout['test_tubes']:
        add_tube(spec, tube, layout['colors'], layout['rack_pose'])
        target.add_site(name=f"{tube['name']}_goal", pos=tube['pose'][:3], size=(0.006, 0, 0),
                        rgba=(0, 1, 0, 0.4), group=4)
    return spec


def tube_names(layout_path=None):
    return [tube['name'] for tube in load_layout(layout_path)['test_tubes']]


def load_model(layout_path=None):
    return build(layout_path).compile()
