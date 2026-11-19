"""Pure geometry for the tube insertion baseline (no ROS imports; unit-testable).

Conventions
-----------
* Quaternions are numpy arrays in ROS order ``[x, y, z, w]``.
* Poses are ``(position[3], quaternion[4])`` tuples in the ``world`` frame.
* A tube's frame has its origin at the tube *bottom* centre and +z along the tube
  axis (this matches models/test_tube/model.sdf).
* Rack cells are indexed ``(row, col)``: ``row`` runs along the rack's y axis,
  ``col`` along its x axis, both starting at the most negative side.
"""

from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET

import numpy as np


# --------------------------------------------------------------------------- quaternions
IDENTITY_Q = np.array([0.0, 0.0, 0.0, 1.0])


def quat_multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def quat_from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    s = math.sin(angle / 2.0)
    return np.array([*(axis * s), math.cos(angle / 2.0)])


def quat_from_rpy(roll, pitch, yaw):
    """Fixed-axis XYZ (URDF/SDF convention): R = Rz(yaw) Ry(pitch) Rx(roll)."""
    return quat_multiply(
        quat_from_axis_angle([0, 0, 1], yaw),
        quat_multiply(quat_from_axis_angle([0, 1, 0], pitch),
                      quat_from_axis_angle([1, 0, 0], roll)))


def quat_to_matrix(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat(m):
    """Rotation matrix -> quaternion [x, y, z, w] (Shepperd's method)."""
    m = np.asarray(m, dtype=float)
    t = np.trace(m)
    if t > 0:
        s = 2.0 * math.sqrt(t + 1.0)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
        q = [0.0, 0.0, 0.0, (m[k, j] - m[j, k]) / s]
        q[i] = 0.25 * s
        q[j] = (m[j, i] + m[i, j]) / s
        q[k] = (m[k, i] + m[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def quat_inverse(q):
    return np.array([-q[0], -q[1], -q[2], q[3]]) / np.dot(q, q)


def rotate(q, v):
    return quat_to_matrix(q) @ np.asarray(v, dtype=float)


def compose(parent, child):
    """parent * child for (position, quaternion) poses."""
    p_pos, p_q = parent
    c_pos, c_q = child
    return p_pos + rotate(p_q, c_pos), quat_multiply(p_q, c_q)


def inverse(pose):
    pos, q = pose
    qi = quat_inverse(q)
    return -rotate(qi, pos), qi


def tilt_angle(q):
    """Angle (rad) between the frame's +z axis and world +z."""
    return math.acos(max(-1.0, min(1.0, quat_to_matrix(q)[2, 2])))


# --------------------------------------------------------------------------- gripper
# tool_frame orientation for a top-down grasp: tool +z points straight down and
# the fingers (which close along tool +x) close along world y. Closing along y
# avoids the neighbouring tubes, which sit in the same rack row along x.
TOOL_DOWN = quat_multiply(quat_from_axis_angle([1, 0, 0], math.pi),
                          quat_from_axis_angle([0, 0, 1], math.pi / 2))


def tool_orientation(yaw=0.0, tilt_x=0.0, tilt_y=0.0):
    """Top-down tool orientation, optionally yawed about world z and tilted.

    Tilts are small rotations about the world x / y axes (radians), applied
    after the yaw. They are used to inject orientation error in trials.
    """
    q = quat_multiply(quat_from_axis_angle([0, 0, 1], yaw), TOOL_DOWN)
    if tilt_x or tilt_y:
        q = quat_multiply(quat_from_rpy(tilt_x, tilt_y, 0.0), q)
    return q


def nominal_tube_in_tool(pad_offset, grasp_height):
    """Tube frame in tool_frame for the nominal top-down grasp.

    The tube hangs along tool +z (which points down) with its bottom
    ``grasp_height`` below the finger-pad centre, and the pad centre is
    ``pad_offset`` beyond tool_frame. The tube's own +z points up, i.e. it is
    rotated 180 deg about tool x. This is the *assumed* grasp: nothing senses it.
    """
    return (np.array([0.0, 0.0, pad_offset + grasp_height]),
            quat_from_axis_angle([1, 0, 0], math.pi))


def offset_grasp(tube_in_tool, pad_offset, dx=0.0, dy=0.0, dz=0.0, tilt_x=0.0, tilt_y=0.0):
    """Apply a grasp error to a tube-in-tool pose, in the tool frame.

    Tilts (rad) rotate the tube about tool x / y, pivoting at the finger-pad
    centre (where a real tube would rotate in the fingers); then the tube is
    shifted by (dx, dy, dz) metres.
    """
    pad = np.array([0.0, 0.0, pad_offset])
    tilt = quat_from_rpy(tilt_x, tilt_y, 0.0)
    pos, q = tube_in_tool
    pos = pad + rotate(tilt, np.asarray(pos) - pad) + np.array([dx, dy, dz])
    return pos, quat_multiply(tilt, q)


# --------------------------------------------------------------------------- rack
@dataclass
class RackLayout:
    """Cell layout of a rack in the rack's own frame, parsed from its SDF."""
    col_centres: list       # x of each column centre
    row_centres: list       # y of each row centre
    col_widths: list        # free width of each column (x)
    row_widths: list        # free width of each row (y)
    floor_z: float          # top of the base plate
    rim_z: float            # top of the walls
    boxes: list             # [(name, centre_xyz, size_xyz)] collision boxes

    @property
    def shape(self):
        return len(self.row_centres), len(self.col_centres)

    def cell_centre(self, row, col):
        """Cell centre on the floor, in the rack frame."""
        return np.array([self.col_centres[col], self.row_centres[row], self.floor_z])

    def cells(self):
        rows, cols = self.shape
        return [(r, c) for r in range(rows) for c in range(cols)]


def _gaps(walls):
    """Free intervals between consecutive (centre, thickness) walls."""
    walls = sorted(walls)
    centres, widths = [], []
    for (c0, t0), (c1, t1) in zip(walls, walls[1:]):
        lo, hi = c0 + t0 / 2.0, c1 - t1 / 2.0
        centres.append((lo + hi) / 2.0)
        widths.append(hi - lo)
    return centres, widths


def parse_rack_sdf(path):
    """Read the simplified rack model (models/test_tube_rack/model.sdf)."""
    root = ET.parse(path).getroot()
    boxes, cols, rows = [], [], []
    floor_z = rim_z = None
    for col in root.iter('collision'):
        size = col.find('geometry/box/size')
        if size is None:
            continue
        name = col.get('name')
        pose = [float(v) for v in col.find('pose').text.split()]
        size = [float(v) for v in size.text.split()]
        if any(abs(a) > 1e-9 for a in pose[3:]):
            raise ValueError(f'Rack collision {name} is rotated; only axis-aligned boxes are supported')
        boxes.append((name, np.array(pose[:3]), np.array(size)))
        if name.startswith('column_wall'):
            cols.append((pose[0], size[0]))
            rim_z = pose[2] + size[2] / 2.0
        elif name.startswith('row_wall'):
            rows.append((pose[1], size[1]))
        elif name == 'base':
            floor_z = pose[2] + size[2] / 2.0
    if floor_z is None or rim_z is None or len(cols) < 2 or len(rows) < 2:
        raise ValueError(f'{path} does not look like the simplified tube rack model')
    col_centres, col_widths = _gaps(cols)
    row_centres, row_widths = _gaps(rows)
    return RackLayout(col_centres, row_centres, col_widths, row_widths, floor_z, rim_z, boxes)


# --------------------------------------------------------------------------- scene
@dataclass
class Scene:
    """World poses of the racks, read from tabletop_objects.yaml + table placement."""
    layout: RackLayout
    racks: dict              # name -> (position, quaternion) of rack origin in world
    table_top_z: float
    table_xy: tuple

    def rack_pose(self, rack):
        return self.racks[rack]

    def cell_floor_world(self, rack, row, col):
        return compose(self.racks[rack], (self.layout.cell_centre(row, col), np.array([0, 0, 0, 1.0])))[0]

    def rim_z_world(self, rack):
        return self.racks[rack][0][2] + self.layout.rim_z

    def locate_cell(self, rack, point_world):
        """Return (row, col, offset_xy) of the cell nearest to a world point."""
        local = compose(inverse(self.racks[rack]), (np.asarray(point_world, float), np.array([0, 0, 0, 1.0])))[0]
        col = int(np.argmin([abs(local[0] - c) for c in self.layout.col_centres]))
        row = int(np.argmin([abs(local[1] - r) for r in self.layout.row_centres]))
        offset = local[:2] - self.layout.cell_centre(row, col)[:2]
        return row, col, offset


def build_scene(objects_yaml, rack_sdf, table_x=0.5, table_y=0.0, table_z=0.0, tabletop_height=0.7654):
    """Mirror the placement logic of kinova_gen3_lite_description/launch/gazebo.launch.py."""
    import yaml
    with open(objects_yaml, encoding='utf-8') as stream:
        placements = yaml.safe_load(stream)
    top = table_z + tabletop_height

    def world(pose):
        return (np.array([table_x + pose[0], table_y + pose[1], top + pose[2]]),
                quat_from_rpy(*pose[3:]))

    racks = {
        'test_tube_rack': world(placements['rack_pose']),
        'test_tube_rack_empty': world(placements['empty_rack_pose']),
    }
    return Scene(parse_rack_sdf(rack_sdf), racks, top, (table_x, table_y)), placements
