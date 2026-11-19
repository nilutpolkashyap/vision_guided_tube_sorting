import math
import os

import cv2
import numpy as np

from tube_insertion_baseline import aruco
from tube_insertion_baseline import geometry as geo

TEXTURES = os.path.join(os.path.dirname(__file__), '..', '..', 'kinova_gen3_lite_description',
                        'models', 'markers', 'textures')
K = np.array([[337.0, 0, 320.0], [0, 337.0, 240.0], [0, 0, 1]])   # ~ the sim D405 (87 deg hfov)
LENGTH = 0.04
DICT = aruco.get_dictionary('DICT_4X4_50')


def render(marker_id, marker_in_camera, size=(480, 640)):
    """Draw the marker texture (white margin included, 8/6 of the black square)
    on a grey background, as a pinhole camera at the origin would see it.
    Texture convention: image top = marker +y, image right = marker +x."""
    tex = cv2.imread(os.path.join(TEXTURES, f'aruco_4x4_50_{marker_id}.png'), cv2.IMREAD_GRAYSCALE)
    h = LENGTH * 8 / 6 / 2
    board = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    pos, q = marker_in_camera
    pts = (geo.quat_to_matrix(q) @ board.T).T + pos
    px = (K @ (pts / pts[:, 2:3]).T).T[:, :2].astype(np.float32)
    th, tw = tex.shape
    # Pixel centres sit at integer coordinates, so the texture's outer edges are at -0.5.
    src = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]) - 0.5
    hom = cv2.getPerspectiveTransform(src, px)
    out = np.full(size, 110, np.uint8)
    warped = cv2.warpPerspective(tex, hom, size[::-1], flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full_like(tex, 255), hom, size[::-1]) > 127
    out[mask] = warped[mask]
    return out


def facing_camera(distance, yaw_deg=0.0, pitch_deg=0.0, offset=(0.0, 0.0)):
    """Marker in front of the camera, turned by yaw/pitch away from facing it."""
    # Facing the camera: marker z towards the camera (-z optical), marker y up (-y optical).
    base = geo.quat_from_axis_angle([1, 0, 0], math.pi)
    turn = geo.quat_from_rpy(math.radians(pitch_deg), math.radians(yaw_deg), 0.0)
    return np.array([offset[0], offset[1], distance]), geo.quat_multiply(turn, base)


def test_detects_frontal_marker_pose():
    truth = facing_camera(0.25)
    (det,) = aruco.detect_markers(render(1, truth), K, None, DICT, LENGTH)
    pose, err = det.candidates[0]
    assert det.marker_id == 1 and err < 0.5
    # Sideways the marker is located to better than a millimetre ...
    assert np.linalg.norm(pose[0][:2] - truth[0][:2]) < 0.001
    # ... but its distance (from apparent size) is biased by a few millimetres at
    # 25 cm: the reason aruco.marker_in_base can use the known marker height instead.
    assert abs(pose[0][2] - truth[0][2]) < 0.006


def test_oblique_view_and_flip_disambiguation():
    # Camera looking 50 deg down at an upright marker: the base frame has z up; the
    # camera optical z points forward-down. The upright prior must pick the right pose.
    cam_in_base = (np.array([0.0, 0.0, 0.0]),
                   geo.quat_multiply(geo.quat_from_axis_angle([0, 1, 0], math.pi / 2),   # look along +x
                                     geo.quat_from_axis_angle([0, 0, 1], -math.pi / 2)))
    tilt_down = geo.quat_from_axis_angle([0, 1, 0], math.radians(50))
    cam_in_base = (cam_in_base[0], geo.quat_multiply(tilt_down, cam_in_base[1]))
    # Upright marker 0.25 m ahead along the camera ray, facing back towards the camera
    # horizontally (normal = -x), pattern +y = up.
    ray = geo.rotate(cam_in_base[1], [0, 0, 1])
    m_pos = ray * 0.25
    m_q = geo.quat_multiply(geo.quat_from_axis_angle([0, 0, 1], -math.pi / 2),
                            geo.quat_from_axis_angle([1, 0, 0], math.pi / 2))
    assert np.allclose(geo.quat_to_matrix(m_q)[:, 2], [-1, 0, 0], atol=1e-9)
    truth_cam = geo.compose(geo.inverse(cam_in_base), (m_pos, m_q))
    (det,) = aruco.detect_markers(render(1, truth_cam), K, None, DICT, LENGTH)
    pose, tilt = aruco.marker_in_base(det, cam_in_base)
    assert math.degrees(tilt) < 2.0
    assert np.linalg.norm(pose[0] - m_pos) < 0.002
    # Position from the centre ray and the marker's known height instead of its size.
    on_plane, _ = aruco.marker_in_base(det, cam_in_base, plane_z=m_pos[2])
    assert np.linalg.norm(on_plane[0] - m_pos) < 0.002
    normal = geo.quat_to_matrix(pose[1])[:, 2]
    assert math.degrees(math.acos(normal @ [-1, 0, 0])) < 2.0


def test_rack_from_marker_and_fuse():
    marker_in_rack = (np.array([-0.1026, 0.0, 0.039]), geo.quat_from_rpy(math.pi / 2, 0, -math.pi / 2))
    rack_true = (np.array([0.30, -0.12, 0.0]), geo.quat_from_axis_angle([0, 0, 1], math.radians(-25)))
    marker = geo.compose(rack_true, marker_in_rack)
    est = aruco.rack_from_marker(marker, marker_in_rack, 1)
    assert np.allclose([est.x, est.y], [0.30, -0.12], atol=1e-9)
    assert math.isclose(math.degrees(est.yaw), -25, abs_tol=1e-6)
    assert abs(est.residual_z) < 1e-9 and est.residual_tilt < 1e-6
    a = aruco.RackEstimate(1, 0.30, -0.12, math.radians(179))
    b = aruco.RackEstimate(1, 0.31, -0.12, math.radians(-179))
    fused = aruco.fuse([a, b])
    assert math.isclose(abs(math.degrees(fused.yaw)), 180, abs_tol=1e-6)   # wraps correctly


def test_matrix_quat_roundtrip():
    for rpy in [(0.1, -0.4, 2.0), (math.pi, 0, 0), (0, math.pi, 0.3), (2.0, 1.5, -2.5)]:
        q = geo.quat_from_rpy(*rpy)
        q2 = geo.matrix_to_quat(geo.quat_to_matrix(q))
        assert np.allclose(geo.quat_to_matrix(q2), geo.quat_to_matrix(q), atol=1e-9)
