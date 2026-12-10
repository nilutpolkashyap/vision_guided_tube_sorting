"""Point-feature and fixed-yaw centre IBVS calculations used by insertion."""
import math
import numpy as np
from . import image_geometry as hf
from . import geometry as geo

def project(K, T_opt_base, P):
    """Pixels and depths of base_link points P (Nx3)."""
    Q = (T_opt_base[:3, :3] @ np.asarray(P, float).T).T + T_opt_base[:3, 3]
    return np.array([hf.project(K, q)[0] for q in Q]), Q[:, 2]


def desired_corners(plan, T_tool_opt, K):
    """s*: the reference corners (px) and depths with tool_frame exactly at the planned pre-grasp."""
    T_base_tool = np.eye(4)
    T_base_tool[:3, :3] = geo.quat_to_matrix(plan['quaternion'])
    T_base_tool[:3, 3] = plan['cell']['tool']
    return project(K, np.linalg.inv(T_base_tool @ T_tool_opt), plan['reference']['square'])


def interaction(K, uv, Z):
    """Stacked point-feature interaction matrix (normalised image coordinates), camera twist."""
    rows = []
    for (u, v), z in zip(uv, Z):
        x, y = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
        rows.append([-1 / z, 0, x / z, x * y, -(1 + x * x), y])
        rows.append([0, -1 / z, y / z, 1 + y * y, -x * y, -x])
    return np.array(rows)


def centre_translation(K, measured, desired, depths, tool_camera):
    """Centre error and XY interaction matrix with the wrist angle held fixed.

    Round tubes need lateral centring, not a match to the square's apparent
    scale/shear. Normalized corner-centre differences have the same derivative
    as the mean of the point-feature interaction matrices.
    """
    measured, desired, depths = map(np.asarray, (measured, desired, depths))
    error = (measured.mean(0) - desired.mean(0)) / [K[0, 0], K[1, 1]]
    full = interaction(K, measured, depths) @ tool_to_camera_twist(tool_camera)[:, :2]
    jacobian = full.reshape(-1, 2, 2).mean(0)
    return error, jacobian, float(np.linalg.norm(error) * np.mean(depths))


def tool_to_camera_twist(T_tool_opt):
    """6x6 W: camera twist (camera frame) = W @ tool twist (tool frame), rigid mount."""
    R_ct = T_tool_opt[:3, :3].T                          # tool vectors -> optical frame
    p = T_tool_opt[:3, 3]                                # camera origin in the tool frame
    px = np.array([[0, -p[2], p[1]], [p[2], 0, -p[0]], [-p[1], p[0], 0]])
    W = np.zeros((6, 6))
    W[:3, :3] = R_ct
    W[:3, 3:] = -R_ct @ px
    W[3:, 3:] = R_ct
    return W


def level(plan, R_now, dyaw=0.0):
    """The plan's straight-down orientation turned to the current yaw (+ dyaw about tool z): the
    measured tilt is NOT carried over, else the arm's small orientation errors add up step by step
    (seen on Bot 3 holding a tube: 3.4 deg after ~15 moves = ~14 mm of view shift at 0.27 m)."""
    R_plan = geo.quat_to_matrix(plan['quaternion'])
    xp, xn = R_plan[:2, 0], R_now[:2, 0]
    phi = math.atan2(xp[0] * xn[1] - xp[1] * xn[0], xp @ xn)       # about base z, plan -> now
    a = phi - dyaw                                                  # tool z points down: +dyaw = -base z
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return Rz @ R_plan
