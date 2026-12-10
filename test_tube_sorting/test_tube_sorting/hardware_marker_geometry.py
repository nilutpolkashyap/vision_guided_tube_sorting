"""Camera-centred hover geometry; no ROS or vision dependencies."""

import math
from .rack_geometry import inverse, multiply


def camera_hover_target(marker, tool_camera, height, yaw_offset=0.0):
    """Return reference<-tool and reference<-optical targets.

    Height is along reference +Z. Optical +Z points down. Optical +X follows
    marker +X projected horizontally (marker +Y if +X is vertical).
    tool_camera is the calibrated tool<-image-optical transform.
    """
    if not math.isfinite(height) or height <= 0 or not math.isfinite(yaw_offset):
        raise ValueError('Camera height must be positive; yaw must be finite')
    for matrix in [marker, tool_camera]:
        if not all(math.isfinite(v) for row in matrix for v in row):
            raise ValueError('Transforms must be finite')
    axis = 0 if math.hypot(marker[0][0], marker[1][0]) >= 0.2 else 1
    yaw = math.atan2(marker[1][axis], marker[0][axis]) + yaw_offset
    c, s = math.cos(yaw), math.sin(yaw)
    camera = [[c, s, 0.0, marker[0][3]],
              [s, -c, 0.0, marker[1][3]],
              [0.0, 0.0, -1.0, marker[2][3]+height],
              [0.0, 0.0, 0.0, 1.0]]
    return multiply(camera, inverse(tool_camera)), camera
