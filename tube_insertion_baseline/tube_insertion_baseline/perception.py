"""Rack localisation with the wrist camera (D405) and ArUco markers.

    locate(marker_ids):
        SCAN    move the camera through fixed viewpoints that cover the workspace
                in front of the robot; at each, grab frames and detect markers
        COARSE  first estimate of every rack whose marker was seen
        REFINE  for each rack, move the camera to a close, oblique view of its
                marker (planned from the coarse estimate); grab several frames
        FUSE    median position / circular-mean yaw of the refined observations

Everything is expressed in base_link. Only the camera image, its calibration
(camera_info), the arm's TF and the known rack/marker model are used -- no
simulator state. The camera pose for each image is looked up in TF at the
image's own timestamp, after the arm has come to rest.
"""

from dataclasses import dataclass
import math
import threading
import time

import numpy as np
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image

from . import aruco
from . import geometry as geo
from .moveit_client import MotionError, OMPL, joint_travel


@dataclass
class MarkerModel:
    """How a rack carries its marker (rack model knowledge, not a measurement)."""
    marker_id: int
    length: float                 # m, black square side
    marker_in_rack: tuple         # (position, quaternion) of the marker frame in the rack frame


def look_at(camera_position, target, roll=0.0):
    """Optical-frame orientation (z forward, x right, y down) looking at ``target``
    with the image's up direction as close to world up as possible, then rolled
    by ``roll`` about the viewing axis."""
    f = np.asarray(target, float) - np.asarray(camera_position, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, [0.0, 0.0, 1.0])
    if np.linalg.norm(x) < 1e-6:             # looking straight down
        x = np.array([0.0, -1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(f, x)
    q = geo.matrix_to_quat(np.column_stack([x, y, f]))
    return geo.quat_multiply(q, geo.quat_from_axis_angle([0, 0, 1], roll))


class Camera:
    """Latest colour image + calibration from the (simulated) D405."""

    def __init__(self, node, image_topic='/camera/camera/color/image_raw',
                 info_topic='/camera/camera/color/camera_info'):
        self.node = node
        self._lock = threading.Lock()
        self._image = None
        self._info = None
        node.create_subscription(Image, image_topic, self._on_image, 2)
        node.create_subscription(CameraInfo, info_topic, self._on_info, 2)

    def _on_image(self, msg):
        with self._lock:
            self._image = msg

    def _on_info(self, msg):
        with self._lock:
            self._info = msg

    def grab(self, newer_than_ns, timeout=5.0):
        """First image stamped after ``newer_than_ns`` (sim time), as
        (rgb array, K, D, frame_id, stamp)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                msg, info = self._image, self._info
            if msg is not None and info is not None and \
                    Time.from_msg(msg.header.stamp).nanoseconds > newer_than_ns:
                return (_to_rgb(msg), np.array(info.k).reshape(3, 3), np.array(info.d),
                        msg.header.frame_id, msg.header.stamp)
            time.sleep(0.02)
        raise TimeoutError('no new camera image')


def _to_rgb(msg):
    channels = {'rgb8': 3, 'bgr8': 3, 'mono8': 1}[msg.encoding]
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * channels]
    a = a.reshape(msg.height, msg.width, channels)
    if msg.encoding == 'bgr8':
        a = a[:, :, ::-1]
    return a if channels == 3 else a[:, :, 0]


class RackLocator:
    def __init__(self, node, markers, dictionary='DICT_4X4_50', base_frame='base_link',
                 use_marker_height=True, log=None):
        """``node`` is the TubeInsertion node (MoveIt client, TF, sim-time sleep)."""
        self.node = node
        self.markers = {m.marker_id: m for m in markers}
        self.dictionary = aruco.get_dictionary(dictionary)
        self.base_frame = base_frame
        self.use_marker_height = use_marker_height
        self.camera = Camera(node)
        self.log = log or node.get_logger()
        p = node.declare_parameter
        # Coarse scan: camera `scan_height` above the table at `scan_radius` from the
        # base axis, looking at the table `scan_target_radius` out, for each bearing.
        p('scan_bearings_deg', [-70.0, -35.0, 0.0, 35.0, 70.0])
        p('scan_radius', 0.12)
        p('scan_height', 0.30)
        p('scan_target_radius', 0.30)
        p('scan_rolls_deg', [90.0, -90.0, 180.0, 0.0])   # image rotation does not matter
        # Refinement views of each marker (tried in order until one has an IK solution).
        p('refine_distances', [0.24, 0.20, 0.28, 0.32])
        p('refine_elevations_deg', [40.0, 50.0, 30.0, 60.0])
        p('refine_azimuths_deg', [0.0, 20.0, -20.0, 40.0, -40.0])
        p('refine_rolls_deg', [0.0, 90.0, -90.0, 180.0])
        p('frames_per_view', 5)
        p('camera_settle_time', 0.5)

    # ------------------------------------------------------------------ frames
    def _lookup(self, target, source, stamp=None, timeout=1.0):
        tf = self.node.tf_buffer.lookup_transform(
            target, source, Time() if stamp is None else Time.from_msg(stamp),
            timeout=_duration(timeout))
        t, r = tf.transform.translation, tf.transform.rotation
        return np.array([t.x, t.y, t.z]), np.array([r.x, r.y, r.z, r.w])

    def base_in_world(self):
        return self._lookup('world', self.base_frame)

    # ------------------------------------------------------------------ motion
    def _camera_target_to_tool(self, camera_pose_base, optical_frame):
        """tool_frame pose (world) that puts the optical frame at ``camera_pose_base``."""
        tool_cam = self._lookup('tool_frame', optical_frame)
        tool_base = geo.compose(camera_pose_base, geo.inverse(tool_cam))
        return geo.compose(self.base_in_world(), tool_base)

    def camera_ik(self, camera_pose_base, optical_frame, attempts=4):
        """Arm joints (nearest the current ones) that put the camera at the pose."""
        pos, q = self._camera_target_to_tool(camera_pose_base, optical_frame)
        return self.node.moveit.best_ik(pos, q, attempts=attempts)

    def move_camera(self, camera_pose_base, optical_frame, check_only=False):
        pos, q = self._camera_target_to_tool(camera_pose_base, optical_frame)
        if check_only:
            self.node.moveit.best_ik(pos, q, attempts=3)
            return
        v = self.node.param('free_velocity')
        self.node.moveit.move_to_pose(pos, q, OMPL, v, v)

    # ------------------------------------------------------------------ observing
    def observe(self, wanted, frames):
        """Grab ``frames`` images at the current (static) arm pose and return
        {marker_id: [RackEstimate per frame]}."""
        self.node.sleep(self.param('camera_settle_time'))
        since = self.node.get_clock().now().nanoseconds
        found = {}
        for _ in range(frames):
            rgb, k, d, frame, stamp = self.camera.grab(since)
            since = Time.from_msg(stamp).nanoseconds
            cam = self._lookup(self.base_frame, frame, stamp)
            for det in aruco.detect_markers(rgb, k, d, self.dictionary,
                                            self._length(wanted), wanted=set(wanted)):
                model = self.markers[det.marker_id]
                plane_z = model.marker_in_rack[0][2] if self.use_marker_height else None
                try:
                    marker, tilt = aruco.marker_in_base(det, cam, plane_z=plane_z)
                except ValueError:
                    continue
                est = aruco.rack_from_marker(marker, model.marker_in_rack, det.marker_id)
                est.observations = [{'side_px': det.side_px, 'tilt': tilt,
                                     'reproj_px': det.candidates[0][1]}]
                found.setdefault(det.marker_id, []).append(est)
        return found, frame

    def _length(self, wanted):
        lengths = {self.markers[i].length for i in wanted}
        if len(lengths) != 1:
            raise ValueError('markers of different sizes must be detected separately')
        return lengths.pop()

    def param(self, name):
        return self.node.get_parameter(name).value

    # ------------------------------------------------------------------ viewpoints
    def scan_viewpoints(self):
        r, h, tr = self.param('scan_radius'), self.param('scan_height'), self.param('scan_target_radius')
        views = []
        for b in self.param('scan_bearings_deg'):
            c, s = math.cos(math.radians(b)), math.sin(math.radians(b))
            pos = np.array([r * c, r * s, h])
            views.append([(pos, look_at(pos, [tr * c, tr * s, 0.0], math.radians(roll)))
                          for roll in self.param('scan_rolls_deg')])
        return views     # one list of alternative rolls per scan direction

    def refine_viewpoints(self, estimate):
        """Close views of a marker, ordered by preference, from a rack estimate.
        Each entry lists the same camera position at every roll in ``refine_rolls_deg``."""
        model = self.markers[estimate.marker_id]
        marker = geo.compose(estimate.pose, model.marker_in_rack)
        normal = geo.quat_to_matrix(marker[1])[:, 2]
        normal = np.array([normal[0], normal[1], 0.0]) / max(1e-9, math.hypot(normal[0], normal[1]))
        views = []
        for d in self.param('refine_distances'):
            for e in self.param('refine_elevations_deg'):
                for a in self.param('refine_azimuths_deg'):
                    rot = geo.quat_from_axis_angle([0, 0, 1], math.radians(a))
                    horiz = geo.rotate(rot, normal)
                    e_r = math.radians(e)
                    pos = marker[0] + d * (math.cos(e_r) * horiz + [0, 0, math.sin(e_r)])
                    views.append([(pos, look_at(pos, marker[0], math.radians(roll)))
                                  for roll in self.param('refine_rolls_deg')])
        return views     # one list of alternative rolls per camera position

    # ------------------------------------------------------------------ main entry
    def locate(self, marker_ids, on_coarse=None, max_positions=15):
        """Find the racks carrying ``marker_ids``. Returns {marker_id: RackEstimate}
        for the racks found. ``on_coarse(estimates)`` is called after the scan, e.g.
        to add the roughly known racks to the planning scene before moving close."""
        wanted = list(marker_ids)
        frames = self.param('frames_per_view')
        optical = None
        coarse = {}
        for i, alternatives in enumerate(self.scan_viewpoints()):
            optical = optical or self._optical_frame()
            if self._move_to_nearest([alternatives], optical) is None:
                self.log.warn(f'scan view {i}: no reachable camera pose')
                continue
            seen, _ = self.observe(wanted, 2)
            for mid, ests in seen.items():
                coarse.setdefault(mid, []).extend(ests)
            self.log.info(f'scan view {i}: saw {sorted(seen)}')
            if all(m in coarse for m in wanted):
                break
        coarse = {m: aruco.fuse(e) for m, e in coarse.items()}
        for m, e in coarse.items():
            self.log.info(f'coarse rack {m}: x={e.x:.4f} y={e.y:.4f} yaw={math.degrees(e.yaw):.1f} deg')
        if on_coarse:
            on_coarse(coarse)

        final = {}
        for mid, est in coarse.items():
            refined = []
            views = self.refine_viewpoints(est)[:max_positions]
            while views and not refined:
                moved = self._move_to_nearest(views, optical)
                if moved is None:
                    break
                views = views[moved + 1:]
                seen, _ = self.observe([mid], frames)
                refined = seen.get(mid, [])
            if refined:
                final[mid] = aruco.fuse(refined)
                tag = 'refined'
            else:
                final[mid] = est
                tag = 'coarse only (no refinement view worked)'
            e = final[mid]
            self.log.info(f'rack {mid} [{tag}]: x={e.x:.4f} y={e.y:.4f} yaw={math.degrees(e.yaw):.2f} deg '
                          f'n={e.n} spread={e.spread_xy * 1000:.1f} mm/{math.degrees(e.spread_yaw):.2f} deg '
                          f'z_resid={e.residual_z * 1000:.1f} mm')
        return final

    def _move_to_nearest(self, positions, optical):
        """Go to the first camera position (in preference order) that the arm can
        reach, at whichever of its roll alternatives is nearest the current joints:
        the image rotation does not matter for marker detection, a wrist flip does.
        Returns the index of the position used, or None."""
        v = self.node.param('free_velocity')
        for i, alternatives in enumerate(positions):
            current = self.node.moveit.current_joints()
            options = []
            for view in alternatives:
                try:
                    joints = self.camera_ik(view, optical)
                except MotionError:
                    continue                     # no IK solution at this roll
                travel = joint_travel(current, joints)[0] if current else 0.0
                options.append((travel, joints))
            if not options:
                continue
            travel, joints = min(options, key=lambda o: o[0])
            try:
                self.node.moveit.move_to_joints(joints, v, v)
            except MotionError as error:
                self.log.warn(f'camera view has IK but the move failed: {error}')
                continue
            m = self.node.moveit.last_free_move
            self.log.info(f"camera move [{m['planner']}]: {len(options)}/{len(alternatives)} rolls "
                          f"reachable, joint travel {m['travel']:.2f} rad (largest {m['largest']:.2f})")
            return i
        return None

    def _optical_frame(self):
        _, _, _, frame, _ = self.camera.grab(0)
        return frame


def _duration(seconds):
    from rclpy.duration import Duration
    return Duration(seconds=seconds)
