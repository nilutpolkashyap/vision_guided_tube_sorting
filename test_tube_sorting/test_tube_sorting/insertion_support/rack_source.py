"""Load this package's destination snapshot and construct the marker hover."""
from pathlib import Path
import math

import numpy as np
import yaml

from ..hardware_pregrasp_geometry import nearest_jaw_yaw
from ..hardware_rack_cache import cache_context, read_cache
from ..hardware_rack_geometry import short_end_marker_mount, stack_rack_plates
from ..rack_geometry import multiply, pose_matrix
from . import rack_layout as rl


def load_layout(args, settings):
    """Use the saved marker/rack transforms without reading another config."""
    path = Path(args.destination_cache).expanduser()
    document = yaml.safe_load(path.read_text())
    context = cache_context(document['context'])
    if context['reference_frame'] != settings['reference_frame']:
        raise ValueError('Destination cache reference frame differs from insertion.yaml')
    if context['marker_id'] != settings['destination_marker_id']:
        raise ValueError('Destination cache marker ID differs from insertion.yaml')
    geometry = stack_rack_plates(context['rack_plate_size'], context['rack_plate_bottom_heights'])
    mount = short_end_marker_mount(geometry['size'], context['marker_center_height'], context['marker_standoff'])
    marker, centre, _ = read_cache(path, context, mount)
    offset = np.eye(4)
    offset[2, 3] = geometry['size'][2]/2
    plate = np.asarray(multiply(centre, offset))
    motion = dict(settings, rack_plate_size=context['rack_plate_size'])
    return motion, marker, plate, rl.Layout(plate), str(path)


def gripper_hover_target(marker, rack, current_tool, height):
    """Same working hover: gripper XY over marker, fingers down, jaws across rack."""
    width_yaw = math.atan2(rack[1][1], rack[0][1])
    current_yaw = math.atan2(current_tool[1][0], current_tool[0][0])
    yaw = nearest_jaw_yaw(width_yaw, current_yaw)
    return pose_matrix([marker[0][3], marker[1][3], marker[2][3]+height,
                        math.pi, 0., yaw])
