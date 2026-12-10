#!/usr/bin/env python3
"""Read-only camera view with grasp status, IBVS alignment boxes/arrows and an error graph.

Overlay (same convention as reference_insertion/servo_view.py):
green box + cross = target (where the cap must appear for a vertical grasp),
cyan box = last measured cap, orange box = previous measurement,
red arrows = image correction still required (measured -> target).
Detected caps (yellow) and the selected target cap (magenta) are remembered in
base_link and re-projected into every live camera frame through TF, so they stay
visible while detection is paused during arm motion.
"""
from collections import deque
import csv
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rcl_interfaces.msg import Log
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener


BG, PANEL = (24, 20, 18), (43, 36, 32)
WHITE, MUTED = (240, 240, 235), (170, 164, 155)
CYAN, GREEN, ORANGE, RED = (255, 210, 70), (100, 225, 110), (80, 175, 255), (90, 90, 255)
YELLOW, MAGENTA = (0, 230, 255), (255, 80, 255)
# Target phases from gripper closure onwards: the tube is grasped, hide cap circles.
GRASPED_PHASES = ('GRIPPER CLOSING', 'VERTICAL LIFT', 'LIFT COMPLETE', 'TEST LIFT COMPLETE',
                  'MOVING TO SCANNER', 'AT SCANNER')


def transform_matrix(transform):
    t, q = transform.transform.translation, transform.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), t.x],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), t.y],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y), t.z],
                     [0., 0., 0., 1.]])


def project_disc(base_camera, intrinsic, distortion, centre, diameter, samples=32):
    """Project a horizontal base_link disc; returns (centre uv, outline uv) or None if behind."""
    angles = np.linspace(0., 2*math.pi, samples, endpoint=False)
    r = diameter/2.
    points = np.vstack([np.asarray(centre, dtype=float),
                        np.column_stack([centre[0]+r*np.cos(angles), centre[1]+r*np.sin(angles),
                                         np.full(samples, centre[2])])])
    camera_base = np.linalg.inv(base_camera)
    camera = points @ camera_base[:3, :3].T+camera_base[:3, 3]
    if (camera[:, 2] <= .02).any():
        return None
    uv, _ = cv2.projectPoints(camera, np.zeros(3), np.zeros(3), intrinsic, distortion)
    uv = uv.reshape(-1, 2)
    if not np.isfinite(uv).all():
        return None
    return uv[0], uv[1:]


def label(canvas, text, xy, colour=WHITE, scale=.48):
    cv2.putText(canvas, str(text), xy, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def number(value, unit='', digits=1):
    if isinstance(value, (int, float)) and math.isfinite(value):
        return f'{value:.{digits}f}{unit}'
    return '--'


def backplate(canvas, rect, opacity=.8):
    """Keep the camera visible beneath text and graph backgrounds."""
    x, y, w, h = rect
    area = canvas[y:y+h, x:x+w]
    shade = np.full_like(area, PANEL)
    cv2.addWeighted(shade, opacity, area, 1.-opacity, 0., dst=area)


def chart(canvas, rect, title, samples, colours, legends, xlabel, threshold=None):
    """Samples are (x, y1, ...); no interpolated/fabricated sensor samples."""
    x, y, w, h = rect
    backplate(canvas, rect)
    label(canvas, title, (x+12, y+22))
    if not samples:
        label(canvas, 'Waiting for measurements', (x+14, y+h//2), MUTED)
        return
    data = np.asarray(samples, dtype=float)
    lo, hi = min(0., float(data[:, 1:].min())), max(0., float(data[:, 1:].max()))
    if threshold is not None:
        hi = max(hi, threshold)
    margin = max((hi-lo)*.12, .02 if hi < 1 else .2)
    lo, hi = lo-margin if lo < 0 else 0., hi+margin
    left, right, top, bottom = x+55, x+w-16, y+42, y+h-39
    xmin, xmax = float(data[0, 0]), max(float(data[-1, 0]), float(data[0, 0])+1.)

    def pixel(vx, vy):
        return (round(left+(vx-xmin)/(xmax-xmin)*(right-left)),
                round(bottom-(vy-lo)/(hi-lo)*(bottom-top)))

    for value in np.linspace(lo, hi, 4):
        py = pixel(xmin, value)[1]
        cv2.line(canvas, (left, py), (right, py), (65, 57, 50), 1)
        label(canvas, f'{value:.1f}', (x+5, py+4), MUTED, .36)
    if threshold is not None:
        py = pixel(xmin, threshold)[1]
        cv2.line(canvas, (left, py), (right, py), GREEN, 1)
        label(canvas, f'tolerance {threshold:g} px', (left+5, py-5), GREEN, .36)
    for index, colour in enumerate(colours, 1):
        points = np.asarray([pixel(row[0], row[index]) for row in data], np.int32)
        if len(points) > 1:
            cv2.polylines(canvas, [points], False, colour, 2, cv2.LINE_AA)
        cv2.circle(canvas, tuple(points[-1]), 3, colour, -1)
        label(canvas, legends[index-1], (left+105*(index-1), y+36), colour, .35)
    label(canvas, f'{xmin:g}', (left, bottom+16), MUTED, .36)
    label(canvas, f'{data[-1, 0]:g}', (right-35, bottom+16), MUTED, .36)
    label(canvas, xlabel, (left+85, y+h-6), MUTED, .36)


def box(centre, half):
    u, v = centre
    return np.asarray([[u-half, v-half], [u+half, v-half], [u+half, v+half], [u-half, v+half]], dtype=float)


def outlined(canvas, text, xy, colour=WHITE, scale=.5):
    cv2.putText(canvas, str(text), xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    label(canvas, text, xy, colour, scale)


def draw_alignment(canvas, scale, measured, desired, previous, radius, aligned):
    """Draw target/measured boxes and corner arrows; inputs are raw image pixels."""
    half = max(8., radius*scale*1.15)
    target, actual = box(np.asarray(desired)*scale, half), box(np.asarray(measured)*scale, half)

    def poly(corners, colour, width):
        cv2.polylines(canvas, [np.round(corners).astype(np.int32)], True, colour, width, cv2.LINE_AA)

    if previous is not None:
        poly(box(np.asarray(previous)*scale, half), ORANGE, 1)
    poly(target, GREEN, 3)
    centre = tuple(int(round(v)) for v in np.asarray(desired)*scale)
    cv2.drawMarker(canvas, centre, GREEN, cv2.MARKER_CROSS, int(2*half), 2, cv2.LINE_AA)
    poly(actual, GREEN if aligned else CYAN, 2)
    if not aligned:
        for a, b in zip(actual, target):
            a, b = tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b)
            if a != b:
                cv2.arrowedLine(canvas, a, b, RED, 2, cv2.LINE_AA, tipLength=.3)
        a = tuple(int(round(v)) for v in np.asarray(measured)*scale)
        if a != centre:
            cv2.arrowedLine(canvas, a, centre, RED, 1, cv2.LINE_AA, tipLength=.2)
    return np.asarray(desired)*scale, half


def zoom_inset(canvas, centre, half, size=240):
    """Bottom-left zoom of the target region, cropped before any text is drawn on it."""
    r = int(2.2*half)
    h, w = canvas.shape[:2]
    x0, y0 = max(int(centre[0])-r, 0), max(int(centre[1])-r, 0)
    crop = canvas[y0:min(int(centre[1])+r, h), x0:min(int(centre[0])+r, w)]
    side = min(size, h-20, w-20)
    if not crop.size or side <= 0:
        return None
    return cv2.resize(crop, (side, side), interpolation=cv2.INTER_LINEAR)


class GraspMonitor(Node):
    def __init__(self):
        super().__init__('grasp_monitor')
        defaults = {'grasp_node': '/hardware_tube_pregrasp', 'show_view': True,
                    'publish_rate': 4., 'history_length': 60, 'csv_file': '',
                    'overlay_hold_seconds': 5.0,
                    'image_topic': '/camera/camera/color/image_raw',
                    'camera_info_topic': '/camera/camera/color/camera_info',
                    'reference_frame': 'base_link', 'cap_diameter': 0.028}
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.p = {key: self.get_parameter(key).value for key in defaults}
        if not 0 < self.p['publish_rate'] <= 10 or not 2 <= self.p['history_length'] <= 1000:
            raise ValueError('Need publish_rate in (0, 10] and history_length in [2, 1000]')
        self.source = '/'+self.p['grasp_node'].strip('/')
        self.bridge = CvBridge()
        self.target, self.ibvs = {}, {}
        self.target_at = self.ibvs_at = None
        self.previous_measured = None
        # Last stable detections in base_link: {id: (xyz, diameter)}; kept during motion.
        self.caps, self.caps_at, self.info, self.image_pose = {}, None, None, None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.phase, self.last_error = 'Waiting for grasp node', ''
        self.errors = deque(maxlen=self.p['history_length'])
        self.pending_image, self.image, self.image_at = None, None, None
        self.viewer, self.csv_stream, self.csv_writer = None, None, None
        if self.p['csv_file']:
            filename = Path(self.p['csv_file']).expanduser()
            filename.parent.mkdir(parents=True, exist_ok=True)
            self.csv_stream = filename.open('w', newline='', encoding='utf-8')
            self.csv_writer = csv.writer(self.csv_stream)
            self.csv_writer.writerow(['capture_stamp_ns', 'iteration', 'measured_u_px', 'measured_v_px',
                                      'desired_u_px', 'desired_v_px', 'error_px', 'tolerance_px',
                                      'proposed_dx_mm', 'proposed_dy_mm', 'phase'])
        # Raw colour stream keeps the view live while cap detection is paused for motion.
        self.create_subscription(Image, self.p['image_topic'], self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, self.p['camera_info_topic'], self.on_info, qos_profile_sensor_data)
        for suffix, callback in [('ibvs_status', self.on_ibvs), ('target_status', self.on_target),
                                 ('selection', self.on_selection),
                                 ('detections', self.on_detections)]:
            self.create_subscription(String, self.source+'/'+suffix,
                                     lambda msg, cb=callback: self.read_json(msg, cb), 10)
        self.create_subscription(Log, '/rosout', self.on_log, qos_profile_sensor_data)
        self.pub = self.create_publisher(Image, '/grasp/image', 1)
        self.create_timer(1/self.p['publish_rate'], self.tick)
        self.get_logger().info(f'Read-only dashboard: /grasp/image; observing {self.source}')
        if self.p['show_view']:
            if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
                self.get_logger().warning('No display available; view /grasp/image in RViz or rqt_image_view')
            else:
                try:
                    self.viewer = subprocess.Popen(
                        ['ros2', 'run', 'rqt_image_view', 'rqt_image_view', '/grasp/image'],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                except OSError as error:
                    self.get_logger().warning(f'Could not open viewer: {error}; /grasp/image is still available')

    def read_json(self, msg, callback):
        try:
            value = json.loads(msg.data)
            if isinstance(value, dict):
                callback(value)
        except (ValueError, KeyError, TypeError, IndexError) as error:
            self.get_logger().warning(f'Ignoring invalid monitor status: {error}', throttle_duration_sec=5.)

    def on_image(self, msg):
        self.pending_image, self.image_at = msg, time.monotonic()

    def on_info(self, msg):
        self.info = msg

    def on_detections(self, data):
        if data.get('status') != 'ok' or not data.get('detections'):
            return  # Paused/stale/empty frames keep the remembered caps on screen.
        caps = {}
        for cap in data['detections']:
            xyz = cap.get('xyz_base')
            if xyz is not None and len(xyz) == 3 and all(math.isfinite(float(v)) for v in xyz):
                caps[cap.get('id')] = ([float(v) for v in xyz], float(cap.get('diameter', self.p['cap_diameter'])))
        if caps:
            self.caps, self.caps_at = caps, time.monotonic()

    def camera_pose(self, msg):
        """reference<-optical at the image time (latest TF as a fallback), else None."""
        frame = (self.info.header.frame_id if self.info is not None and self.info.header.frame_id
                 else msg.header.frame_id)
        for stamp in (Time.from_msg(msg.header.stamp), Time()):
            try:
                return transform_matrix(self.tf_buffer.lookup_transform(self.p['reference_frame'], frame, stamp))
            except TransformException:
                continue
        return None

    def draw_caps(self, canvas, base_camera, scale):
        """Draw remembered caps and the selected target; returns False if projection unavailable."""
        if self.info is None or base_camera is None:
            return False
        intrinsic = np.asarray(self.info.k, dtype=float).reshape(3, 3)
        distortion = np.asarray(self.info.d, dtype=float)
        fresh = self.caps_at is not None and time.monotonic()-self.caps_at < 1.5
        target_id, target_xyz = self.target.get('observed_id'), self.target.get('cap_xyz')
        for cap_id, (xyz, diameter) in self.caps.items():
            if cap_id == target_id and target_xyz:
                continue  # Drawn below as the frozen grasp target.
            result = project_disc(base_camera, intrinsic, distortion, xyz, diameter)
            if result is None:
                continue
            centre, outline = result[0]*scale, result[1]*scale
            cv2.polylines(canvas, [np.round(outline).astype(np.int32)], True, YELLOW, 2 if fresh else 1, cv2.LINE_AA)
            c = tuple(int(round(v)) for v in centre)
            cv2.drawMarker(canvas, c, YELLOW, cv2.MARKER_CROSS, 10, 1)
        if target_xyz is not None and len(target_xyz) == 3:
            diameter = self.caps.get(target_id, (None, self.p['cap_diameter']))[1]
            result = project_disc(base_camera, intrinsic, distortion, target_xyz, diameter)
            if result is not None:
                centre, outline = result[0]*scale, result[1]*scale
                cv2.polylines(canvas, [np.round(outline).astype(np.int32)], True, MAGENTA, 3, cv2.LINE_AA)
                c = tuple(int(round(v)) for v in centre)
                arm = int(max(14, np.ptp(outline[:, 0])*.8))
                cv2.drawMarker(canvas, c, MAGENTA, cv2.MARKER_TILTED_CROSS, arm, 2, cv2.LINE_AA)
        return True

    def on_target(self, data):
        self.target, self.target_at = data, time.monotonic()
        self.phase = data.get('phase', self.phase)

    def on_selection(self, data):
        if self.target_at is None:
            self.phase = data.get('phase', self.phase)

    def on_ibvs(self, data):
        if data.get('capture_stamp_ns') == self.ibvs.get('capture_stamp_ns'):
            return
        iteration, error, tolerance = int(data['iteration']), float(data['error_pixels']), float(data['pixel_tolerance'])
        step = [1000*float(v) for v in data['correction_base_xy_m']]
        measured, desired = data['measured_pixel'], data['desired_pixel']
        if (len(step) != 2 or len(measured) != 2 or len(desired) != 2 or
                not all(math.isfinite(v) for v in [error, tolerance, *step, *measured, *desired])):
            raise ValueError('Invalid IBVS sample')
        if iteration == 0:
            self.errors.clear()
            self.previous_measured = None
        else:
            self.previous_measured = self.ibvs.get('measured_pixel')
        # A converged measurement computes a hypothetical correction but sends none.
        requested = [0., 0.] if data.get('phase') == 'ALIGNED' else step
        self.errors.append((iteration, error))
        self.ibvs, self.ibvs_at = data, time.monotonic()
        if self.csv_writer:
            self.csv_writer.writerow([data['capture_stamp_ns'], iteration, *measured, *desired,
                                      error, tolerance, *requested, data.get('phase', '')])
            self.csv_stream.flush()

    def on_log(self, msg):
        if msg.name.strip('/') != self.source.strip('/'):
            return
        if msg.level >= Log.ERROR:
            self.last_error = msg.msg

    @staticmethod
    def age(stamp):
        return '--' if stamp is None else f'{time.monotonic()-stamp:.1f}s'

    def tick(self):
        msg, self.pending_image = self.pending_image, None
        if msg is not None:
            try:
                self.image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                self.image_pose = self.camera_pose(msg)
            except (CvBridgeError, ValueError) as error:
                self.get_logger().warning(f'Image conversion: {error}', throttle_duration_sec=5.)
        # Fill the output with the camera image, preserving its aspect ratio.
        # Status text, upper-right error graph, alignment boxes/arrows and zoom inset.
        width = 1280
        if self.image is None:
            canvas = np.full((720, width, 3), BG, np.uint8)
            label(canvas, 'Waiting for camera image...', (20, 220), MUTED, .6)
        else:
            height = max(1, round(width*self.image.shape[0]/self.image.shape[1]))
            canvas = cv2.resize(self.image, (width, height), interpolation=cv2.INTER_AREA)
        b = self.ibvs
        inset = None
        grasped = str(self.target.get('phase', '')).startswith(GRASPED_PHASES)
        if self.image is not None and not grasped:
            self.draw_caps(canvas, self.image_pose, width/self.image.shape[1])
        fresh = (self.image is not None and self.ibvs_at is not None and
                 time.monotonic()-self.ibvs_at <= self.p['overlay_hold_seconds'])
        if fresh:
            scale = width/self.image.shape[1]
            radius = float(b.get('cap_radius_pixels', 14.))
            centre, half = draw_alignment(canvas, scale, b['measured_pixel'], b['desired_pixel'],
                                          self.previous_measured, radius, b.get('phase') == 'ALIGNED')
            inset = zoom_inset(canvas, centre, half)
        rows = [self.phase[:90]]
        if fresh:
            u, v = (float(b['desired_pixel'][i])-float(b['measured_pixel'][i]) for i in range(2))
            rows.append(f'{b.get("phase", "")} step {b.get("iteration", "--")}: move image '
                        f'{u:+.1f} px (u), {v:+.1f} px (v), {self.age(self.ibvs_at)} ago')
        if self.last_error:
            rows.append('ERROR: '+self.last_error[:85])
        backplate(canvas, (12, 12, 824, 18+len(rows)*25), opacity=.65)
        for index, text in enumerate(rows):
            colour = RED if text.startswith('ERROR:') else GREEN if index == 0 else WHITE
            label(canvas, text, (24, 38+index*25), colour, .50)
        # Adapt overlay heights to the incoming camera aspect ratio as well.
        graph_height = min(185, max(100, (canvas.shape[0]-60)//2))
        graph_x, graph_width = width-412, 400
        chart(canvas, (graph_x, 12, graph_width, graph_height), 'IBVS cap-centre error (pixels)', list(self.errors),
              [CYAN], ['error norm'], 'Alignment iteration', b.get('pixel_tolerance'))
        footer_y = 12+graph_height
        h = canvas.shape[0]
        if inset is not None:
            side = inset.shape[0]
            x, y = 12, h-12-side
            canvas[y:y+side, x:x+side] = inset
            cv2.rectangle(canvas, (x, y), (x+side-1, y+side-1), WHITE, 1)
            outlined(canvas, 'zoom on target', (x+6, y+18), WHITE, .45)
        backplate(canvas, (graph_x, footer_y, graph_width, 24))
        label(canvas, f'History | last IBVS sample {self.age(self.ibvs_at)} ago',
              (graph_x+10, footer_y+17), MUTED, .38)
        msg = self.bridge.cv2_to_imgmsg(canvas, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        self.pub.publish(msg)

    def close(self):
        if self.viewer is not None and self.viewer.poll() is None:
            # ros2 run/rqt has its own process group; never signal the robot launch.
            try:
                os.killpg(self.viewer.pid, signal.SIGTERM)
                self.viewer.wait(timeout=2.)
            except subprocess.TimeoutExpired:
                os.killpg(self.viewer.pid, signal.SIGKILL)
                self.viewer.wait(timeout=2.)
            except ProcessLookupError:
                pass
        if self.csv_stream is not None:
            self.csv_stream.close()


def main(args=None):
    stopping = False
    previous_handlers = {}
    node = executor = None

    def request_stop(signum, frame):
        nonlocal stopping
        # Keep the ROS context alive until any current subscription callback
        # finishes. The launch sends SIGINT when the grasp sequence exits.
        stopping = True

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(signum, request_stop)
        rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
        executor = SingleThreadedExecutor()
        node = GraspMonitor()
        executor.add_node(node)
        while not stopping and rclpy.ok():
            executor.spin_once(timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if executor is not None:
            executor.shutdown()
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)


if __name__ == '__main__':
    main()
