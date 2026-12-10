"""Measured-cap grasp ranking and tip-compensated targets; no ROS or mesh files."""
import math
from .rack_geometry import inverse, pose_matrix


def point_in_frame(matrix, point):
    return [sum(matrix[i][j]*point[j] for j in range(3))+matrix[i][3] for i in range(3)]


def rack_top_height(rack, size):
    """Highest modeled top-plate corner in the reference frame, including tilt."""
    return max(point_in_frame(rack, [x, y, size[2]/2])[2]
               for x in [-size[0]/2, size[0]/2] for y in [-size[1]/2, size[1]/2])


def nearest_jaw_yaw(yaw, current_yaw):
    """Choose the nearest tool yaw for a jaw line with 180-degree symmetry."""
    if current_yaw is None:
        return yaw
    return current_yaw+(yaw-current_yaw+math.pi/2) % math.pi-math.pi/2


def finger_clearance(top, neighbours, yaw, opening, thickness, width, padding):
    """Minimum cap-disc to two rectangular finger-pad footprints in the XY plane.

    Dimensions are measured/estimated config values, not collision certificates.
    Include all observed neighbours, including not-yet-stable cap hypotheses.
    """
    c, s = math.cos(yaw), math.sin(yaw)
    clearance = float('inf')
    for other in neighbours:
        if math.dist(top['xyz'], other['xyz']) < 0.010:
            continue  # Same cap observed again, not an adjacent tube.
        dx, dy = other['xyz'][0]-top['xyz'][0], other['xyz'][1]-top['xyz'][1]
        x, y = c*dx+s*dy, -s*dx+c*dy
        for sign in [-1, 1]:
            centre = sign*(opening+thickness)/2
            distance = math.hypot(max(abs(x-centre)-thickness/2, 0.),
                                  max(abs(y)-width/2, 0.))
            clearance = min(clearance, distance-other['diameter']/2-padding)
    return clearance


def rank_hover_pregrasps(tops, neighbours, rack, tool, settings, current_yaw=None):
    """Rank visible rack caps for a hover; insertion clearance is only a score.

    This makes no claim that the selected jaw orientation can descend into the
    rack. A hover does not require the cap to fit between the fingers yet.
    """
    rack_inverse = inverse(rack)
    # Jaw angle zero follows the rack's width (local +Y), projected into XY.
    rack_width_yaw = math.atan2(rack[1][1], rack[0][1])
    ranked = []
    for top in tops:
        local = point_in_frame(rack_inverse, top['xyz'])
        if (abs(local[0]) > settings['rack_size'][0]/2+settings['rack_roi_padding'] or
                abs(local[1]) > settings['rack_size'][1]/2+settings['rack_roi_padding']):
            continue
        for degrees in settings['jaw_angles_degrees']:
            yaw = nearest_jaw_yaw(rack_width_yaw+math.radians(degrees), current_yaw)
            clearance = finger_clearance(top, neighbours, yaw, settings['entry_opening'],
                                         settings['finger_thickness'], settings['finger_width'],
                                         settings['neighbour_padding'])
            ranked.append({'top': top, 'yaw': yaw, 'angle_degrees': degrees,
                           'yaw_turn_degrees': 0. if current_yaw is None else math.degrees(yaw-current_yaw),
                           'clearance': clearance, 'distance': math.dist(top['xyz'], tool)})
    return sorted(ranked, key=lambda item: (-round(min(item['clearance'], 1.)/.001),
                                           item['distance'], abs(item['yaw_turn_degrees']), item['angle_degrees']))


def rank_pregrasps(tops, neighbours, rack, tool, settings, diagnostics=None, current_yaw=None):
    rack_inverse = inverse(rack)
    # Use the same width reference for clearance scoring and the tool target.
    rack_width_yaw = math.atan2(rack[1][1], rack[0][1])
    ranked = []
    for top in tops:
        local = point_in_frame(rack_inverse, top['xyz'])
        size, pad = settings['rack_size'], settings['rack_roi_padding']
        required_opening = top['diameter']+2*settings['opening_margin']
        tilt = math.degrees(math.acos(max(-1., min(1., top['normal'][2]))))
        height = local[2]-size[2]/2
        height_tolerance = settings.get('rack_height_tolerance', 0.)
        nominal_height = settings['minimum_cap_height'] <= height <= settings['maximum_cap_height']
        reasons = []
        if required_opening > settings['entry_opening']:
            reasons.append('opening')
        if tilt > settings['max_target_tilt']:
            reasons.append('tilt')
        if abs(local[0]) > size[0]/2+pad or abs(local[1]) > size[1]/2+pad:
            reasons.append('rack_xy')
        if not settings['minimum_cap_height']-height_tolerance <= height <= settings['maximum_cap_height']+height_tolerance:
            reasons.append('cap_height')
        angles = []
        for degrees in settings['jaw_angles_degrees']:
            yaw = nearest_jaw_yaw(rack_width_yaw+math.radians(degrees), current_yaw)
            clearance = finger_clearance(top, neighbours, yaw, settings['entry_opening'],
                                         settings['finger_thickness'], settings['finger_width'],
                                         settings['neighbour_padding'])
            angles.append({'degrees': degrees, 'clearance_mm': None if math.isinf(clearance) else clearance*1000})
            if reasons:
                continue
            if clearance < settings['minimum_clearance']:
                continue
            ranked.append({'top': top, 'yaw': yaw, 'angle_degrees': degrees,
                           'yaw_turn_degrees': 0. if current_yaw is None else math.degrees(yaw-current_yaw),
                           'clearance': clearance, 'distance': math.dist(top['xyz'], tool)})
        if not any(item['clearance_mm'] is None or item['clearance_mm'] >= settings['minimum_clearance']*1000
                   for item in angles):
            reasons.append('clearance')
        if diagnostics is not None:
            diagnostics.append({'id': top['id'], 'diameter_mm': top['diameter']*1000,
                                'required_opening_mm': required_opening*1000,
                                'configured_opening_mm': settings['entry_opening']*1000,
                                'tilt_degrees': tilt, 'rack_xyz_mm': [v*1000 for v in local],
                                'height_above_plate_mm': height*1000,
                                'height_tolerance_mm': height_tolerance*1000,
                                'height_within_nominal_range': nominal_height,
                                'reasons': reasons, 'jaw_angles': angles})
    # Score feasible observed candidates. Reachability is checked separately.
    return sorted(ranked, key=lambda item: (-round(min(item['clearance'], 1.)/0.001),
                                           item['distance'], abs(item['yaw_turn_degrees']), item['angle_degrees']))


def tip_target(top, yaw, tool_to_tip, clearance):
    target = pose_matrix([0., 0., 0., math.pi, 0., yaw])
    for i in range(3):
        target[i][3] = top[i]+(clearance if i == 2 else 0.)-sum(
            target[i][j]*tool_to_tip[j] for j in range(3))
    return target


def stop_target(actual_tool, top_z, tool_to_tip, clearance):
    """Preserve actual tool XY/rotation: the requested approach is vertical."""
    target = [row[:] for row in actual_tool]
    target[2][3] = top_z+clearance-sum(actual_tool[2][j]*tool_to_tip[j] for j in range(3))
    return target


def same_top(anchor, observed, xy_limit, z_limit):
    matches = [top for top in observed if math.hypot(top['xyz'][0]-anchor[0], top['xyz'][1]-anchor[1])
               <= xy_limit and abs(top['xyz'][2]-anchor[2]) <= z_limit]
    if len(matches) != 1:
        raise ValueError('Need one fresh unambiguous observation of the selected tube; target swap refused')
    return matches[0]


def merge_obstacles(old, new):
    result = list(old)
    for top in new:
        matches = [i for i, other in enumerate(result) if math.dist(top['xyz'], other['xyz']) < 0.010]
        if matches:
            result[matches[0]] = top
        else:
            result.append(top)
    return result


def replace_selected_obstacle(old, previous_top, current_top):
    """Update the known selected cap before combining independent close-view tracks.

    The caller has already matched the same cap unambiguously. Only its previous
    exact observation is replaced; nearby distinct caps are never removed.
    """
    return [cap for cap in old if math.dist(cap['xyz'], previous_top['xyz']) > 1e-6]+[current_top]
