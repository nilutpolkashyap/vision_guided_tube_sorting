"""ArUco detection and rack localisation from a marker (OpenCV only, no ROS).

Frames
------
* camera: ROS optical frame (z forward, x right, y down), as in the image header.
* marker: OpenCV's marker frame -- origin at the marker centre, x to the right
  of the printed pattern, y up, z out of the marker towards the viewer.
* base:   the robot's base_link (z up, table top at z = 0).

A single square marker seen at an angle has two pose solutions that both fit
the image (the planar "flip" ambiguity). The rack stands upright on the table,
so its marker's face is vertical: we keep the solution whose marker normal is
most horizontal in the base frame, and estimate only the rack's x, y and yaw.

A single marker's *distance* (from its apparent size) is its least accurate
quantity: a quarter-pixel corner bias is several millimetres at 25 cm. The
marker centre is at a known height above the table, so instead we intersect the
camera ray through the marker centre pixel with that horizontal plane; the
position then rests on the pixel direction and the arm's kinematics, and the
PnP solution only supplies the marker's orientation (the rack yaw).
"""

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from . import geometry as geo


@dataclass
class Detection:
    marker_id: int
    corners: np.ndarray              # 4x2 pixel corners (TL, TR, BR, BL of the pattern)
    candidates: list                 # [(pose_in_camera, reprojection_error_px)], best first
    side_px: float                   # mean side length in pixels (size in the image)
    centre_ray: np.ndarray = None    # unit ray through the marker centre, camera frame


@dataclass
class RackEstimate:
    """Planar rack pose in base_link from one or more marker observations."""
    marker_id: int
    x: float
    y: float
    yaw: float
    n: int = 1                        # number of observations fused
    spread_xy: float = 0.0            # m, max distance of an observation from the result
    spread_yaw: float = 0.0           # rad, max yaw deviation
    residual_z: float = 0.0           # m, marker-implied rack height above the table
    residual_tilt: float = 0.0        # rad, marker-implied rack tilt (should be ~0)
    observations: list = field(default_factory=list)

    @property
    def pose(self):
        """(position, quaternion) in base_link, rack standing on the table (z = 0)."""
        return (np.array([self.x, self.y, 0.0]), geo.quat_from_axis_angle([0, 0, 1], self.yaw))


def get_dictionary(name):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def marker_object_points(length):
    h = length / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)


def _rvec_tvec_to_pose(rvec, tvec):
    rot, _ = cv2.Rodrigues(rvec)
    return np.asarray(tvec, float).reshape(3), geo.matrix_to_quat(rot)


def detect_markers(image, camera_matrix, dist_coeffs, dictionary, length, wanted=None):
    """Detect markers and solve both pose candidates for each (camera frame).

    ``image`` is grey or RGB. ``wanted`` optionally restricts the marker ids.
    """
    grey = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    params = cv2.aruco.DetectorParameters_create()
    # AprilTag-style refinement had the smallest corner bias on rendered markers
    # (mean 1.8 mm vs 2.3 mm for SUBPIX in a synthetic test, distance from size).
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    # Sample each bit cell at 8x8 px (default 4) and ignore 20 % of its margin:
    # needed to decode small, oblique markers on the rack's shaded side in Gazebo.
    params.perspectiveRemovePixelPerCell = 8
    params.perspectiveRemoveIgnoredMarginPerCell = 0.2
    corners, ids, _ = cv2.aruco.detectMarkers(grey, dictionary, parameters=params)
    detections = []
    if ids is None:
        return detections
    obj = marker_object_points(length)
    k = np.asarray(camera_matrix, float)
    d = np.zeros(5) if dist_coeffs is None else np.asarray(dist_coeffs, float)
    for c, marker_id in zip(corners, ids.flatten()):
        if wanted is not None and int(marker_id) not in wanted:
            continue
        pts = c.reshape(4, 2).astype(np.float64)
        n, rvecs, tvecs, errors = cv2.solvePnPGeneric(obj, pts, k, d, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        cands = sorted(((_rvec_tvec_to_pose(r, t), float(e)) for r, t, e in
                        zip(rvecs, tvecs, np.asarray(errors).reshape(-1))), key=lambda ce: ce[1])
        side = float(np.mean([np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]))
        centre = _diagonal_intersection(pts)
        ray = np.linalg.solve(k, [*cv2.undistortPoints(centre.reshape(1, 1, 2), k, d, P=k).reshape(2), 1.0])
        detections.append(Detection(int(marker_id), pts, cands, side, ray / np.linalg.norm(ray)))
    return detections


def _diagonal_intersection(pts):
    """Image of the marker centre: where the corner diagonals cross (exact under
    perspective, unlike the corner mean)."""
    p0, p1, p2, p3 = pts
    a = np.array([p2 - p0, p1 - p3]).T
    s, _ = np.linalg.solve(a, p1 - p0) if abs(np.linalg.det(a)) > 1e-9 else (0.5, 0.5)
    return p0 + s * (p2 - p0)


def marker_in_base(detection, camera_in_base, plane_z=None, max_error_px=2.0):
    """Marker pose in base_link: the candidate with the most vertical marker face.

    Candidates whose reprojection error is much worse than the best are dropped.
    If ``plane_z`` (the marker centre's known height in base_link) is given, the
    position is replaced by the centre ray's intersection with that plane.
    Returns (pose, tilt) where tilt is how far the marker normal is from horizontal.
    """
    best_err = detection.candidates[0][1]
    choices = []
    for pose_cam, err in detection.candidates:
        if err > max(max_error_px, 3 * best_err):
            continue
        pose = geo.compose(camera_in_base, pose_cam)
        normal = geo.quat_to_matrix(pose[1])[:, 2]
        tilt = abs(math.asin(float(np.clip(normal[2], -1, 1))))
        choices.append((tilt, pose))
    tilt, pose = min(choices, key=lambda tp: tp[0])
    if plane_z is not None:
        origin, q_cam = camera_in_base
        direction = geo.rotate(q_cam, detection.centre_ray)
        if direction[2] > -0.17:            # ray within ~10 deg of horizontal: unreliable
            raise ValueError('camera looks too flat at the marker for the plane intersection')
        t = (plane_z - origin[2]) / direction[2]
        pose = (origin + t * direction, pose[1])
    return pose, tilt


def rack_from_marker(marker_pose_base, marker_in_rack, marker_id=-1):
    """Rack pose implied by one marker pose; projected onto the table plane."""
    pos, q = geo.compose(marker_pose_base, geo.inverse(marker_in_rack))
    r = geo.quat_to_matrix(q)
    yaw = math.atan2(r[1, 0], r[0, 0])
    tilt = math.acos(float(np.clip(r[2, 2], -1, 1)))
    return RackEstimate(marker_id, float(pos[0]), float(pos[1]), yaw,
                        residual_z=float(pos[2]), residual_tilt=tilt)


def fuse(estimates):
    """Combine observations of the same rack: median position, circular-mean yaw."""
    if not estimates:
        raise ValueError('nothing to fuse')
    xy = np.array([[e.x, e.y] for e in estimates])
    yaws = np.array([e.yaw for e in estimates])
    centre = np.median(xy, axis=0)
    yaw = math.atan2(np.mean(np.sin(yaws)), np.mean(np.cos(yaws)))
    dyaw = np.abs((yaws - yaw + math.pi) % (2 * math.pi) - math.pi)
    return RackEstimate(
        estimates[0].marker_id, float(centre[0]), float(centre[1]), yaw, n=len(estimates),
        spread_xy=float(np.max(np.linalg.norm(xy - centre, axis=1))), spread_yaw=float(dyaw.max()),
        residual_z=float(np.median([e.residual_z for e in estimates])),
        residual_tilt=float(np.median([e.residual_tilt for e in estimates])),
        observations=list(estimates))
