"""Quaternion and top-down tool geometry copied from the working insertion."""
import math
import numpy as np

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
