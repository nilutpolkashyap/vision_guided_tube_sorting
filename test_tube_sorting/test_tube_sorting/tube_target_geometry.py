"""Tube-top target and tool goals expressed as a TF tree; no ROS dependencies."""
import math

from .hardware_pregrasp_geometry import tip_target
from .rack_geometry import inverse, multiply, pose_matrix


def tube_targets(top, yaw, tool_to_tip, hover_height, grasp_depth):
    """Cap origin with +Z up; tool-goal children point the fingers down.

    hover_height is the absolute fingertip height in the reference frame.
    Grasp depth is measured down from the detected cap, with TCP compensation.
    """
    if (len(top) != 3 or len(tool_to_tip) != 3 or
            not all(math.isfinite(value) for value in [*top, *tool_to_tip, yaw, hover_height, grasp_depth]) or
            hover_height <= top[2] or grasp_depth <= 0):
        raise ValueError('Need finite tube/offset XYZ, a hover above the cap and positive grasp depth')
    cap = pose_matrix([*top, 0., 0., yaw])
    hover = tip_target(top, yaw, tool_to_tip, hover_height-top[2])
    grasp = tip_target(top, yaw, tool_to_tip, -grasp_depth)
    return {'cap': cap, 'hover': hover, 'grasp': grasp}


def target_tree(targets):
    """Return reference<-cap and cap<-tool-goal transforms."""
    parent = inverse(targets['cap'])
    return {'cap': targets['cap'], 'hover': multiply(parent, targets['hover']),
            'grasp': multiply(parent, targets['grasp'])}
