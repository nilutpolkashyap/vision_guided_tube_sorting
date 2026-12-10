"""Config-driven rack wireframes and marker-to-rack geometry; no file loading."""

import math
from .rack_geometry import inverse, multiply, pose_matrix


def rack_center_from_marker(reference_marker, rack_marker_pose):
    """Marker mounting pose is rack-centre <- printed-marker (XYZ/RPY)."""
    return multiply(reference_marker, inverse(pose_matrix(rack_marker_pose)))


def stack_rack_plates(plate_size, elevations):
    """Build three rectangular plate outlines from dimensions in metres.

    Elevations locate bottom surfaces; the frame is the assembly's geometric
    centre. This geometry is entirely parameter-based.
    """
    if (len(elevations) != 3 or elevations[0] != 0 or
            not all(math.isfinite(v) and v >= 0 for v in elevations)):
        raise ValueError('rack_plate_bottom_heights needs three finite heights starting at zero')
    plate_vertices, plate_edges = bounding_box(plate_size)
    thickness = plate_size[2]
    if any(b-a < thickness for a, b in zip(elevations, elevations[1:])):
        raise ValueError('Rack plates must be ordered and must not overlap')
    height = elevations[-1]+thickness
    vertices, edges = [], []
    for elevation in elevations:
        start = len(vertices)
        vertices.extend((x, y, z+elevation+thickness/2-height/2)
                        for x, y, z in plate_vertices)
        edges.extend((a+start, b+start) for a, b in plate_edges)
    return {'size': list(plate_size[:2])+[height], 'vertices': vertices, 'edges': edges,
            'center_height': height/2}


def short_end_marker_mount(size, marker_center_height, standoff=0.0001):
    """Geometric rack centre <- marker centred on negative-X width face.

    marker_center_height is measured from the assembly's bottom surface.
    Printed +Y is up, printed +Z points outward along rack -X.
    """
    if (not math.isfinite(marker_center_height) or not 0 <= marker_center_height <= size[2]
            or not math.isfinite(standoff) or standoff < 0):
        raise ValueError('Marker centre must lie within rack height; standoff must be nonnegative')
    return [-size[0]/2-standoff, 0.0, marker_center_height-size[2]/2,
            math.pi/2, 0.0, -math.pi/2]


def rack_hover_target(rack_center, marker_camera_target, tool_camera):
    """Translate camera over rack centre, preserving marker hover height/yaw."""
    camera = [row[:] for row in marker_camera_target]
    camera[0][3], camera[1][3] = rack_center[0][3], rack_center[1][3]
    return multiply(camera, inverse(tool_camera)), camera


def bounding_box(size):
    if len(size) != 3 or not all(math.isfinite(v) and v > 0 for v in size):
        raise ValueError('rack_plate_size must contain three finite positive dimensions')
    vertices = [(x*size[0]/2, y*size[1]/2, z*size[2]/2)
                for x in [-1, 1] for y in [-1, 1] for z in [-1, 1]]
    edges = [(i, j) for i in range(8) for j in range(i+1, 8)
             if sum(vertices[i][axis] != vertices[j][axis] for axis in range(3)) == 1]
    return vertices, edges
