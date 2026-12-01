#!/usr/bin/env python3
"""Show the rack, located from its end-face ArUco marker, in RViz.

The rack frame is built from the marker alone:
  x = into the rack, away from the marker's end face (minus the marker normal)
  z = up (the marker's printed "up" axis; the marker is upright on a vertical face); on a bot whose
      table is flat (session table_flat, Bots 2 and 3) z = base_link z exactly and x is made
      horizontal, so the marker only gives position and yaw (its tilt estimate is noisy)
  origin = centre of the top plate's upper surface, at a fixed offset from the marker
The CAD meshes (test_tube_assembly/*.stl, millimetres) are placed in that frame.

Publishes:
  TF            base_link -> rack                      (median of the last few detections)
  /rack_geometry visualization_msgs/MarkerArray          (plate, end walls, cell centres, marker)
  /collision_object  moveit_msgs/CollisionObject 'rack'  (shows up in the MoveIt display of RViz
                                                          without changing its config)
/rack_geometry also draws the pre-grasp target from pregrasp_plan.json (orange arrow) and its
reference cell (cyan square) if present. Cell labels use rack_layout numbering (r0 = row nearest the robot).

MARKER holds the marker size and its offset to the plate: estimated from depth on 34 frames,
not measured. Replace them with ruler values.

    python3 rack_aruco_viz.py                 # needs the camera + robot TF running
    python3 rack_aruco_viz.py --no-collision  # do not add the rack to the planning scene
    python3 rack_aruco_viz.py --marker-id 0   # the rack carries marker id 0 instead of 1
    python3 rack_aruco_viz.py --no-flat       # take the tilt from the marker even if the bot's table is flat
    python3 rack_aruco_viz.py --fixed 0.30,-0.12,0          # known rack pose, no marker (x, y, yaw deg)
    python3 rack_aruco_viz.py --fixed saved     # the pose saved for this bot (config/rack_poses/<bot>.yaml), no marker
    python3 rack_aruco_viz.py --save            # measure with the marker, save it for this bot (rack taped down)
    python3 rack_aruco_viz.py --fixed sim --prior-error=-4,3,1   # sim truth, shifted -4 / 3 mm, 1 deg (use = when it starts with -)
"""
import argparse
import math
import os
import signal
import struct
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import yaml
import rclpy
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Point, Pose, TransformStamped
from moveit_msgs.msg import CollisionObject
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from shape_msgs.msg import Mesh, MeshTriangle
from std_msgs.msg import ColorRGBA
from tf2_ros import Buffer, TransformBroadcaster, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hole_finder as hf  # noqa: E402
import rack_layout as rl  # noqa: E402
import session  # noqa: E402

BASE_FRAME = 'base_link'
RACK_FRAME = 'rack'
CAD_DIR = os.path.join(os.path.dirname(HERE), 'test_tube_assembly')

MARKER = {
    'dictionary': cv2.aruco.DICT_4X4_50,
    'id': 1,
    'length': 0.0529,     # black square side, m (from depth on head-on frames; sim config says 0.04)
    # plate-top centre relative to the marker centre, in the rack frame (estimated from 34 frames):
    'along': 0.126,       # into the rack (half the 247 mm plate + the end-face / card offset)
    'across': 0.0114,     # sideways (+y of the rack frame)
    'height': 0.035,      # plate top above the marker centre
}
# CAD (mm) -> rack frame: the CAD plate spans x -226..21, y -84..19 (cell grid centred at
# (-102.5, -32.5)), end wall (Part 3) at x 18..21 = the marker end. Rack x points away from
# the marker end, so CAD -> rack is a 180 deg turn about z plus a shift.
CAD_CENTRE = np.array([-102.5, -32.5])
PLATE_THICK, WALL_HEIGHT = 3.0, 59.0     # mm (CAD); plate sits on top of the end walls
# The real plate top is ~68 mm above the table (rack_layout.PLATE_TOP): the walls are drawn stretched to it.
WALL_SCALE = (rl.PLATE_TOP * 1000 - PLATE_THICK) / WALL_HEIGHT


def load_stl(path):
    b = open(path, 'rb').read()
    n = struct.unpack('<I', b[80:84])[0]
    a = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
    return a['v'].astype(float)                                     # (n, 3, 3) mm


def cad_to_rack(tris_mm, z_top_mm, mirror=False, z_scale=1.0):
    """CAD triangles (mm) -> rack frame (m). ``mirror``: the copy at the far end (turned 180 deg)."""
    t = tris_mm.copy()
    t[..., 2] *= z_scale
    z_top_mm *= z_scale
    t[..., 0] -= CAD_CENTRE[0]
    t[..., 1] -= CAD_CENTRE[1]
    t[..., 2] -= z_top_mm
    if not mirror:                                                  # marker end -> rack x < 0
        t[..., 0] *= -1
        t[..., 1] *= -1
    return t / 1000.0


def detect_marker(rgb, K):
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    up = 2 if grey.shape[1] < 600 else 1
    if up > 1:
        grey = cv2.resize(grey, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    p = cv2.aruco.DetectorParameters_create()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.detectMarkers(grey, cv2.aruco.getPredefinedDictionary(MARKER['dictionary']),
                                              parameters=p)
    if ids is None or MARKER['id'] not in ids.ravel():
        return None
    pts = corners[list(ids.ravel()).index(MARKER['id'])].reshape(4, 2).astype(float) / up
    h = MARKER['length'] / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
    _, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, pts, K, np.zeros(5), flags=cv2.SOLVEPNP_IPPE_SQUARE)
    k = int(np.argmin(np.ravel(errs)))
    R, _ = cv2.Rodrigues(rvecs[k])
    return R, tvecs[k].ravel(), pts, float(np.ravel(errs)[k])


def rack_pose_in_base(R_cm, t_cm, T_base_cam, flat=False):
    """Marker pose (camera optical frame) -> rack frame in base_link as a 4x4. flat: the table is level
    in base_link, so up = base z and only the marker's yaw is used."""
    Rb = T_base_cam[:3, :3] @ R_cm
    t = T_base_cam[:3, :3] @ t_cm + T_base_cam[:3, 3]
    e1 = -Rb[:, 2]                                    # away from the end face, into the rack
    if flat:
        up = np.array([0.0, 0.0, 1.0])
        e1 = e1 - (e1 @ up) * up
        e1 /= np.linalg.norm(e1)
    else:
        up = Rb[:, 1]
        up = up - (up @ e1) * e1
        up /= np.linalg.norm(up)
        if up[2] < 0:
            up = -up
    e2 = np.cross(up, e1)
    origin = t + MARKER['height'] * up + MARKER['along'] * e1 + MARKER['across'] * e2
    T = np.eye(4)
    T[:3, :3] = np.stack([e1, e2, up], axis=1)
    T[:3, 3] = origin
    return T


def fixed_pose(x, y, z, yaw):
    """Rack frame (level) at plate-top centre (x, y, z), long side at ``yaw`` (rad), in base_link."""
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = [x, y, z]
    return T


def matrix_to_pose(T):
    q = rot_to_quat(T[:3, :3])
    p = Pose()
    p.position.x, p.position.y, p.position.z = map(float, T[:3, 3])
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = map(float, q)
    return p


def rot_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def average_pose(Ts):
    """Median position; axes from the mean of the axis vectors, re-orthonormalised."""
    pos = np.median([T[:3, 3] for T in Ts], axis=0)
    e1 = np.mean([T[:3, 0] for T in Ts], axis=0)
    up = np.mean([T[:3, 2] for T in Ts], axis=0)
    up /= np.linalg.norm(up)
    e1 -= (e1 @ up) * up
    e1 /= np.linalg.norm(e1)
    T = np.eye(4)
    T[:3, :3] = np.stack([e1, np.cross(up, e1), up], axis=1)
    T[:3, 3] = pos
    return T


class RackViz(Node):
    def __init__(self, collision=True, flat=True, fixed=None, save_bot=None):
        super().__init__('rack_aruco_viz')
        self.save_bot = save_bot
        self.collision, self.flat = collision, flat
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_pub = TransformBroadcaster(self)
        self.marker_pub = self.create_publisher(MarkerArray, '/rack_geometry', 1)
        self.co_pub = self.create_publisher(CollisionObject, '/collision_object', 1)
        self.K = None
        if fixed is None:
            self.create_subscription(CameraInfo, hf.INFO_TOPIC, self.on_info, qos_profile_sensor_data)
            # reliable: best-effort 1280x720 images lose fragments (2 Hz instead of ~23 Hz, Bot 3 2026-11-23)
            self.create_subscription(Image, hf.COLOR_TOPIC, self.on_image,
                                     QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE))
        self.history = deque(maxlen=10)
        self.rack_T = None
        self.lock = threading.Lock()
        self.busy = False
        plate = load_stl(os.path.join(CAD_DIR, 'test_tube_assembly - Part 2.stl'))
        wall = load_stl(os.path.join(CAD_DIR, 'test_tube_assembly - Part 3.stl'))
        self.parts = {
            'plate': cad_to_rack(plate, PLATE_THICK),
            'wall_marker_end': cad_to_rack(wall, WALL_HEIGHT + PLATE_THICK / WALL_SCALE, z_scale=WALL_SCALE),
            'wall_far_end': cad_to_rack(wall, WALL_HEIGHT + PLATE_THICK / WALL_SCALE, mirror=True, z_scale=WALL_SCALE),
        }
        self.create_timer(0.1, self.publish_tf)
        self.create_timer(1.0, self.publish_geometry)
        self.n_seen = 0
        if fixed is not None:
            self.rack_T = fixed
            p = fixed[:3, 3]
            self.get_logger().info(f'FIXED rack pose (no marker): plate-top centre x {p[0]:.4f} y {p[1]:.4f} z {p[2]:.4f} m, '
                                   f'yaw {np.degrees(np.arctan2(fixed[1, 0], fixed[0, 0])):.2f} deg')
        else:
            self.get_logger().info(f'waiting for marker id {MARKER["id"]} ({MARKER["length"] * 1000:.1f} mm) ...')

    def save(self, err):
        T = self.rack_T
        pose = {'x': round(float(T[0, 3]), 6), 'y': round(float(T[1, 3]), 6), 'z': round(float(T[2, 3]), 6),
                'yaw_deg': round(float(np.degrees(np.arctan2(T[1, 0], T[0, 0]))), 3),
                'measured': time.strftime('%Y-%m-%d %H:%M'),
                'method': f'aruco marker id {MARKER["id"]}, {len(self.history)} averaged, reproj {err:.2f} px, '
                          f'table {"flat" if self.flat else "from the marker"}'}
        path = session.save_rack_pose(pose, self.save_bot,
                                      f'# {self.save_bot}: rack pose in base_link (plate-top centre), saved by '
                                      'rack_aruco_viz.py --save. Used by --fixed saved.\n')
        self.get_logger().info(f'SAVED rack pose to {path}: {pose}')
        self.save_bot = None

    def on_info(self, msg):
        self.K = np.array(msg.k).reshape(3, 3)

    def on_image(self, msg):
        if self.K is None or self.busy:
            return
        self.busy = True
        try:
            rgb = hf.image_to_numpy(msg)
            det = detect_marker(rgb, self.K)
            if det is None:
                return
            R, t, _, err = det
            try:
                tf = self.tf_buffer.lookup_transform(BASE_FRAME, msg.header.frame_id, Time.from_msg(msg.header.stamp),
                                                     timeout=Duration(seconds=0.1))
            except Exception:
                try:
                    tf = self.tf_buffer.lookup_transform(BASE_FRAME, msg.header.frame_id, Time())
                except Exception as e:
                    self.get_logger().warn(f'no TF {BASE_FRAME} <- {msg.header.frame_id}: {e}', throttle_duration_sec=5)
                    return
            T = rack_pose_in_base(R, t, hf.transform_to_matrix(tf.transform), self.flat)
            with self.lock:
                if self.history and np.linalg.norm(self.history[-1][:3, 3] - T[:3, 3]) > 0.02:
                    self.history.clear()                     # rack or camera jumped: start over
                self.history.append(T)
                self.rack_T = average_pose(list(self.history))
            self.n_seen += 1
            if self.save_bot and len(self.history) == self.history.maxlen:
                self.save(err)
            if self.n_seen % 30 == 1:
                p = self.rack_T[:3, 3]
                yaw = np.degrees(np.arctan2(self.rack_T[1, 0], self.rack_T[0, 0]))
                self.get_logger().info(f'rack in {BASE_FRAME}: x {p[0]:.3f} y {p[1]:.3f} z {p[2]:.3f} m, '
                                       f'yaw {yaw:.1f} deg (reproj {err:.2f} px, {len(self.history)} averaged)')
        finally:
            self.busy = False

    def watch_saved(self, path):
        """--fixed saved: reload the pose when the file changes (locate_rack.py re-measured the rack)."""
        self._saved = (path, os.path.getmtime(path))

        def check():
            p, mtime = self._saved
            try:
                m = os.path.getmtime(p)
            except OSError:
                return
            if m == mtime:
                return
            self._saved = (p, m)
            try:
                with open(p) as f:
                    t = yaml.safe_load(f)
                float(t['x']), float(t['y']), float(t['z']), float(t['yaw_deg'])
            except Exception as e:                     # half-written: try again next second
                self._saved = (p, mtime)
                self.get_logger().warn(f'could not read {p} yet: {e}')
                return
            with self.lock:
                self.rack_T = fixed_pose(t['x'], t['y'], t['z'], math.radians(t['yaw_deg']))
            self.get_logger().info(f'saved rack pose changed ({p}): x {t["x"]:.4f} y {t["y"]:.4f} z {t["z"]:.4f} m, '
                                   f'yaw {t["yaw_deg"]:.2f} deg')
        self.create_timer(1.0, check)

    def publish_tf(self):
        with self.lock:
            T = self.rack_T
        if T is None:
            return
        m = TransformStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id, m.child_frame_id = BASE_FRAME, RACK_FRAME
        p = matrix_to_pose(T)
        m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = \
            p.position.x, p.position.y, p.position.z
        m.transform.rotation = p.orientation
        self.tf_pub.sendTransform(m)

    def publish_geometry(self):
        with self.lock:
            T = self.rack_T
        if T is None:
            return
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        colours = {'plate': (0.95, 0.95, 0.95, 0.9), 'wall_marker_end': (0.8, 0.8, 0.8, 0.9),
                   'wall_far_end': (0.8, 0.8, 0.8, 0.9)}
        for i, (name, tris) in enumerate(self.parts.items()):
            m = Marker()
            m.header.frame_id, m.header.stamp = RACK_FRAME, stamp
            m.ns, m.id, m.type, m.action = name, i, Marker.TRIANGLE_LIST, Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 1.0
            m.color = ColorRGBA(r=colours[name][0], g=colours[name][1], b=colours[name][2], a=colours[name][3])
            m.points = [Point(x=float(v[0]), y=float(v[1]), z=float(v[2])) for v in tris.reshape(-1, 3)]
            arr.markers.append(m)
        # cell centres on the plate top (insertion points) + labels, rack_layout numbering
        # (r0 = the row nearest the robot; white = to fill, grey = last row, reference only)
        layout = rl.Layout(T)
        cells = Marker()
        cells.header.frame_id, cells.header.stamp = RACK_FRAME, stamp
        cells.ns, cells.id, cells.type, cells.action = 'cells', 10, Marker.SPHERE_LIST, Marker.ADD
        cells.pose.orientation.w = 1.0
        cells.scale.x = cells.scale.y = cells.scale.z = 0.008
        cells.color = ColorRGBA(r=0.1, g=0.9, b=0.1, a=1.0)
        for r in range(rl.N_ROWS):
            for c in range(rl.N_COLS):
                x, y = layout.xy(r, c)
                cells.points.append(Point(x=float(x), y=float(y), z=0.002))
                t = Marker()
                t.header.frame_id, t.header.stamp = RACK_FRAME, stamp
                t.ns, t.id, t.type, t.action = 'labels', 100 + r * rl.N_COLS + c, Marker.TEXT_VIEW_FACING, Marker.ADD
                t.pose.position.x, t.pose.position.y, t.pose.position.z = float(x), float(y), 0.015
                t.pose.orientation.w = 1.0
                t.scale.z = 0.008
                grey = 0.5 if rl.reference(r, c) is None else 1.0
                t.color = ColorRGBA(r=grey, g=grey, b=grey, a=1.0)
                t.text = rl.label(r, c)
                arr.markers.append(t)
        arr.markers.append(cells)
        # the marker itself on the end face
        mk = Marker()
        mk.header.frame_id, mk.header.stamp = RACK_FRAME, stamp
        mk.ns, mk.id, mk.type, mk.action = 'aruco', 20, Marker.CUBE, Marker.ADD
        mk.pose.position.x = -MARKER['along'] - 0.001
        mk.pose.position.y = -MARKER['across']
        mk.pose.position.z = -MARKER['height']
        mk.pose.orientation.w = 1.0
        mk.scale.x, mk.scale.y, mk.scale.z = 0.002, MARKER['length'], MARKER['length']
        mk.color = ColorRGBA(r=0.05, g=0.05, b=0.05, a=1.0)
        arr.markers.append(mk)
        # pre-grasp target from pregrasp_check.py plan (base_link): arrow from the pre-grasp
        # tool_frame point down to the hole's rim centre
        plan_file = os.path.join(HERE, 'pregrasp_plan.json')
        if os.path.exists(plan_file):
            import json
            plan = json.load(open(plan_file))
            c = plan['cell']
            ref = plan.get('reference')
            if ref:                                     # reference square outline (cyan)
                o = Marker()
                o.header.frame_id, o.header.stamp = BASE_FRAME, stamp
                o.ns, o.id, o.type, o.action = 'pregrasp', 32, Marker.LINE_STRIP, Marker.ADD
                o.pose.orientation.w = 1.0
                o.scale.x = 0.002
                o.color = ColorRGBA(r=0.0, g=0.9, b=1.0, a=1.0)
                o.points = [Point(x=p[0], y=p[1], z=p[2] + 0.001) for p in ref['square'] + ref['square'][:1]]
                arr.markers.append(o)
            a = Marker()
            a.header.frame_id, a.header.stamp = BASE_FRAME, stamp
            a.ns, a.id, a.type, a.action = 'pregrasp', 30, Marker.ARROW, Marker.ADD
            a.points = [Point(x=c['tool'][0], y=c['tool'][1], z=c['tool'][2]),
                        Point(x=c['rim'][0], y=c['rim'][1], z=c['rim'][2])]
            a.scale.x, a.scale.y, a.scale.z = 0.004, 0.010, 0.015
            a.color = ColorRGBA(r=1.0, g=0.3, b=0.0, a=1.0)
            arr.markers.append(a)
            s = Marker()
            s.header.frame_id, s.header.stamp = BASE_FRAME, stamp
            s.ns, s.id, s.type, s.action = 'pregrasp', 31, Marker.SPHERE, Marker.ADD
            s.pose.position.x, s.pose.position.y, s.pose.position.z = c['tool']
            s.pose.orientation.w = 1.0
            s.scale.x = s.scale.y = s.scale.z = 0.015
            s.color = ColorRGBA(r=1.0, g=0.3, b=0.0, a=1.0)
            arr.markers.append(s)
        self.marker_pub.publish(arr)

        if self.collision:
            co = CollisionObject()
            co.header.frame_id, co.header.stamp = BASE_FRAME, stamp
            co.id, co.operation = 'rack', CollisionObject.ADD
            co.pose.orientation.w = 1.0                       # object frame = base_link (mesh poses are absolute)
            for tris in self.parts.values():
                mesh = Mesh()
                v = tris.reshape(-1, 3)
                mesh.vertices = [Point(x=float(a[0]), y=float(a[1]), z=float(a[2])) for a in v]
                mesh.triangles = [MeshTriangle(vertex_indices=[3 * k, 3 * k + 1, 3 * k + 2]) for k in range(len(tris))]
                co.meshes.append(mesh)
                co.mesh_poses.append(matrix_to_pose(T))
            self.co_pub.publish(co)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--marker-id', type=int, default=MARKER['id'], help='ArUco id on the rack (DICT_4X4_50)')
    ap.add_argument('--no-collision', action='store_true', help='do not add the rack to the MoveIt planning scene')
    ap.add_argument('--no-flat', action='store_true', help='rack tilt from the marker even if the table is flat')
    ap.add_argument('--fixed', help='no marker: publish this rack pose, "x,y,yaw_deg[,z]" of the plate-top centre in '
                                    'base_link (z default: rack_layout.PLATE_TOP), "saved" = config/rack_poses/<bot>.yaml, '
                                    'or "sim" = the true pose of the sim')
    ap.add_argument('--save', action='store_true',
                    help='marker mode: once 10 detections are averaged, save the pose as this bot\'s fixed rack pose')
    ap.add_argument('--prior-error', default='0,0,0',
                    help='with --fixed: shift the published pose by "dx_mm,dy_mm,dyaw_deg" (base_link; write --prior-error=-4,3,1 '
                         'when it starts with a minus), to test '
                         'that the visual servo corrects a wrong prior')
    args = ap.parse_args()
    sess = session.load()
    flat = sess['table_flat'] and not args.no_flat
    fixed = None
    if args.fixed:
        if args.fixed == 'sim':
            if 'rack_truth' not in sess:
                raise SystemExit('--fixed sim: no rack_truth in session.yaml (start sim_stack.launch.py)')
            t = sess['rack_truth']
            x, y, yaw, z = t['x'], t['y'], t['yaw_deg'], t['z']
        elif args.fixed == 'saved':
            t = session.load_rack_pose(sess['bot'])
            if t is None:
                raise SystemExit(f'--fixed saved: no {session.rack_pose_file(sess["bot"])}; measure it once with --save')
            x, y, yaw, z = t['x'], t['y'], t['yaw_deg'], t['z']
        else:
            v = [float(a) for a in args.fixed.split(',')]
            x, y, yaw = v[:3]
            z = v[3] if len(v) > 3 else rl.PLATE_TOP
        dx, dy, dyaw = (float(a) for a in args.prior_error.split(','))
        fixed = fixed_pose(x + dx / 1000, y + dy / 1000, z, math.radians(yaw + dyaw))
    MARKER['id'] = args.marker_id
    # Own SIGINT/SIGTERM handling: rclpy's default handler shuts the context down first, and then
    # the REMOVE of the collision object below can no longer be published (the rack stayed in the
    # planning scene).
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = RackViz(collision=not args.no_collision, flat=flat, fixed=fixed,
                   save_bot=sess['bot'] if args.save and fixed is None else None)
    if args.fixed == 'saved':
        node.watch_saved(session.rack_pose_file(sess['bot']))
    if fixed is not None and args.prior_error != '0,0,0':
        node.get_logger().warn(f'prior error injected: {args.prior_error} (dx mm, dy mm, dyaw deg)')
    node.get_logger().info(session.describe(sess) + ('' if flat else ' -> rack tilt from the marker'))
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    while not stop.is_set() and spinner.is_alive():
        stop.wait(0.5)
    if node.collision:
        co = CollisionObject()
        co.header.frame_id, co.id, co.operation = BASE_FRAME, 'rack', CollisionObject.REMOVE
        node.co_pub.publish(co)
        time.sleep(0.5)                                   # let move_group receive it
        node.get_logger().info('rack removed from the planning scene')
    ex.shutdown(timeout_sec=2.0)
    spinner.join(2.0)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
