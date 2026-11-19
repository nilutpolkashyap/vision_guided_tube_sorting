"""Where a rack may be placed, and random placements for experiments (no ROS).

All poses here are *planar*: ``(x, y, yaw)`` of the rack origin in the robot's
``base_link`` frame, with the rack standing flat on the table. base_link sits on
the table top, so a rack's base_link z is 0.

Placement rules for a destination rack (`RackPlacementRules`):

* every cell centre lies inside the arm's top-down reach annulus
  ``min_reach <= r <= max_reach`` around the base (the Gen3 Lite's top-down
  reach shrinks with height; an IK check of 25 sampled racks found cells at
  0.45 m unreachable with the tube 9 cm above the rim, hence 0.44 m);
* the rack is in front of the robot: its centre's bearing from the base x axis
  is within ``max_bearing``;
* the ArUco marker, which is mounted on the rack's -x face, faces the robot to
  within ``max_marker_angle``, so the wrist camera can see it;
* the rack footprint does not overlap any rack already placed (``margin`` gap).
"""

from dataclasses import dataclass
import math

import numpy as np

from . import geometry as geo


# --------------------------------------------------------------------------- planar poses
def planar_to_pose(x, y, yaw, z=0.0):
    """(x, y, yaw) -> (position, quaternion)."""
    return np.array([x, y, z], dtype=float), geo.quat_from_axis_angle([0, 0, 1], yaw)


def yaw_of(quaternion):
    """Heading of a frame's x axis projected on the horizontal plane."""
    r = geo.quat_to_matrix(quaternion)
    return math.atan2(r[1, 0], r[0, 0])


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rack_points(layout, x, y, yaw, local_points):
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    return np.asarray(local_points, float) @ rot.T + [x, y]


def cell_centres_xy(layout, x, y, yaw):
    """Cell centre (x, y) in the parent frame for every (row, col), in layout order."""
    local = [layout.cell_centre(r, c)[:2] for r, c in layout.cells()]
    return rack_points(layout, x, y, yaw, local)


def footprint_half_size(layout):
    """Half extents (x, y) of the rack's collision boxes in its own frame."""
    lo = np.min([c[:2] - s[:2] / 2 for _, c, s in layout.boxes], axis=0)
    hi = np.max([c[:2] + s[:2] / 2 for _, c, s in layout.boxes], axis=0)
    return np.maximum(np.abs(lo), np.abs(hi))


def rectangles_overlap(a, b, half_a, half_b, margin=0.0):
    """Separating-axis test for two oriented rectangles a=(x, y, yaw), b=(x, y, yaw)."""
    def axes(yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([c, s]), np.array([-s, c])

    ax_a, ax_b = axes(a[2]), axes(b[2])
    d = np.array(b[:2]) - np.array(a[:2])
    ha, hb = np.asarray(half_a) + margin / 2, np.asarray(half_b) + margin / 2
    for axis in (*ax_a, *ax_b):
        ra = ha[0] * abs(ax_a[0] @ axis) + ha[1] * abs(ax_a[1] @ axis)
        rb = hb[0] * abs(ax_b[0] @ axis) + hb[1] * abs(ax_b[1] @ axis)
        if abs(d @ axis) > ra + rb:
            return False
    return True


# --------------------------------------------------------------------------- rules
@dataclass
class RackPlacementRules:
    min_reach: float = 0.22                     # m, cell centres from the base axis
    max_reach: float = 0.44                     # m
    max_bearing: float = math.radians(90)       # rack centre direction vs base +x
    max_marker_angle: float = math.radians(30)  # marker normal vs direction to base
    margin: float = 0.03                        # m, free gap to other racks
    marker_normal_local: tuple = (-1.0, 0.0)    # marker faces the rack's -x


def marker_angle(x, y, yaw, rules=RackPlacementRules()):
    """Angle between the marker's outward normal and the direction to the base."""
    c, s = math.cos(yaw), math.sin(yaw)
    nx, ny = rules.marker_normal_local
    normal = np.array([c * nx - s * ny, s * nx + c * ny])
    to_base = -np.array([x, y]) / max(1e-9, math.hypot(x, y))
    return math.acos(float(np.clip(normal @ to_base, -1.0, 1.0)))


def placement_problems(layout, pose, others=(), rules=RackPlacementRules()):
    """List the rules that a planar rack pose breaks (empty list = valid)."""
    x, y, yaw = pose
    problems = []
    if abs(math.atan2(y, x)) > rules.max_bearing:
        problems.append(f'behind the robot (bearing {math.degrees(math.atan2(y, x)):.0f} deg)')
    r = np.linalg.norm(cell_centres_xy(layout, x, y, yaw), axis=1)
    if r.max() > rules.max_reach:
        problems.append(f'farthest cell at {r.max():.3f} m > max_reach {rules.max_reach}')
    if r.min() < rules.min_reach:
        problems.append(f'nearest cell at {r.min():.3f} m < min_reach {rules.min_reach}')
    angle = marker_angle(x, y, yaw, rules)
    if angle > rules.max_marker_angle:
        problems.append(f'marker turned {math.degrees(angle):.0f} deg away from the robot')
    half = footprint_half_size(layout)
    for other in others:
        if rectangles_overlap(pose, other, half, half, rules.margin):
            problems.append(f'overlaps rack at {np.round(other, 3).tolist()}')
    return problems


def sample_rack_pose(layout, rng, others=(), rules=RackPlacementRules(), max_tries=20000):
    """Uniformly sample a valid planar rack pose (rejection sampling).

    Position is drawn uniformly over the reach annulus, the yaw so that the
    marker faces the robot within ``max_marker_angle``.
    """
    lo, hi = rules.min_reach, rules.max_reach
    for _ in range(max_tries):
        r = math.sqrt(rng.uniform(lo ** 2, hi ** 2))
        bearing = rng.uniform(-rules.max_bearing, rules.max_bearing)
        x, y = r * math.cos(bearing), r * math.sin(bearing)
        # Rack yaw for which the marker (rack -x) points straight at the base, plus
        # a random turn within the visibility limit.
        yaw = wrap_angle(bearing + rng.uniform(-rules.max_marker_angle, rules.max_marker_angle))
        if not placement_problems(layout, (x, y, yaw), others, rules):
            return x, y, yaw
    raise RuntimeError('No valid rack placement found; are the rules satisfiable?')


# --------------------------------------------------------------------------- scene files
DEST_KEY = 'empty_rack_pose'      # destination rack entry in tabletop_objects.yaml
SOURCE_KEY = 'rack_pose'


def table_relative(x, y, yaw, table_xy):
    """base_link planar pose -> the 6-vector used in tabletop_objects.yaml
    (relative to the table centre; z relative to the table top = base_link z)."""
    return [round(float(x - table_xy[0]), 5), round(float(y - table_xy[1]), 5), 0.0,
            0.0, 0.0, round(float(yaw), 6)]


def write_random_scene(template_yaml, out_yaml, layout, seed, table_xy=(0.5, 0.0),
                       rules=RackPlacementRules()):
    """Copy ``template_yaml`` with the destination rack moved to a random valid pose.

    The source rack is kept where the template has it. Returns the sampled planar
    pose (x, y, yaw) in base_link. The written file is the simulator's ground
    truth: it may be used to *spawn* and to *score*, never by the controller.
    """
    config, source = _load_template(template_yaml, table_xy)
    pose = sample_rack_pose(layout, np.random.default_rng(seed), [source], rules)
    return _write_scene(config, out_yaml, pose, table_xy, {'seed': int(seed)})


def write_fixed_scene(template_yaml, out_yaml, layout, pose, table_xy=(0.5, 0.0),
                      rules=RackPlacementRules()):
    """Like write_random_scene, with the destination rack at the given planar pose
    (x, y, yaw in base_link). Raises ValueError if the pose breaks a placement rule."""
    config, source = _load_template(template_yaml, table_xy)
    problems = placement_problems(layout, pose, [source], rules)
    if problems:
        raise ValueError(f'rack pose {pose} is not valid: ' + '; '.join(problems))
    return _write_scene(config, out_yaml, pose, table_xy, {'fixed': True})


def _load_template(template_yaml, table_xy):
    import yaml
    with open(template_yaml, encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    sx, sy, _, _, _, syaw = config[SOURCE_KEY]
    return config, (sx + table_xy[0], sy + table_xy[1], syaw)


def _write_scene(config, out_yaml, pose, table_xy, info):
    import yaml
    config[DEST_KEY] = table_relative(*pose, table_xy)
    config['random_scene'] = {
        **info,
        'destination_base_link_xy_yaw': [round(float(v), 5) for v in pose],
        'note': 'Ground truth for spawning and scoring only.',
    }
    with open(out_yaml, 'w', encoding='utf-8') as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    return tuple(pose)
