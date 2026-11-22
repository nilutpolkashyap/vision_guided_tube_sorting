#!/usr/bin/env python3
"""Find the 3x3-dot square on the rack and move there automatically, centring it in the image.

  0. HOME     go to the home pose in config/views.yaml first (wide view); --no-home skips this
  1. SEARCH   wait until the square is detected steadily
  2. MOVE     compute its 3D position (depth + TF) and move so the camera looks straight down at it,
              with the square centre on the image centre
  3. CHECK    look again from the new pose; if the square centre is more than --tol px from the
              image centre, re-measure and correct (closed loop, up to --max-iter moves)
  4. DONE     stays put; press r to run again

--align camera   (default) square centre at the image centre (camera above the square;
                 the gripper is then ~6 cm to the side, the camera is mounted off-axis)
--align gripper  finger tips above the square instead (square then appears below image centre)

Needs running:  robot + MoveIt  (ros2 launch launch/bringup_robot.launch.py)
                camera          (ros2 launch launch/bringup_camera.launch.py)

    python3 square_to_go.py                         # gripper at z = 0.36 m, square centred in the image
    python3 square_to_go.py --ee-z 0.30             # another gripper height
    python3 square_to_go.py --distance 0.20         # or: camera 20 cm from the square
    python3 square_to_go.py --align gripper         # finger tips over the square (gripper z 0.36)

Contact safety is NOT built in: run contact_monitor.py in another terminal (it watches every arm motion).

Keys:  r run again   h home   q quit      (the arm moves WITHOUT asking: keep the e-stop at hand)
"""
import argparse
import fcntl
import os
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from tf2_ros import TransformException
from visualization_msgs.msg import Marker, MarkerArray

from click_to_go import DOWN, FINGER_LENGTH, ClickToGo
from helpers.geometry import quat_to_matrix, transform_to_matrix
from helpers.robot_motion import parse_pose
from helpers.square_marker import draw, find_square

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = 'square_to_go'
STEADY_FRAMES = 8       # detection must hold this many frames ...
STEADY_PX = 3           # ... within this many pixels before it is measured
SETTLE_S = 1.0          # wait after a move before looking again
CAMERA_TIMEOUT_S = 1.0  # no new colour+depth frame for this long = camera frozen, do nothing
HOLE_COLORS = {'empty': (0, 255, 0), 'occupied': (0, 0, 255), 'marker': (170, 170, 170), 'unknown': (0, 200, 255)}
MIN_TIP_CLEARANCE = 0.03


class SquareToGo:
    def __init__(self, node, cfg, args):
        self.n, self.cfg, self.a = node, cfg, args
        self.state, self.iter, self.history = 'SEARCH', 0, []
        self.det, self.settle_until, self.err_px = None, 0.0, None
        self.last_frame_time = float('-inf')
        self.holes, self.holes_lock = {}, threading.Lock()     # id -> (label, status, xyz)
        self.log = node.get_logger()

    def on_holes(self, msg):
        """MarkerArray from rack_holes.py: keep the text markers (label, status, base_link position)."""
        with self.holes_lock:
            for m in msg.markers:
                if m.action == Marker.DELETEALL:
                    self.holes = {}
                elif m.action == Marker.ADD and m.type == Marker.TEXT_VIEW_FACING:
                    p = m.pose.position
                    self.holes[m.id] = (m.text, m.ns.split('/')[-1], (p.x, p.y, p.z - 0.012))

    # ---- geometry ----------------------------------------------------------------
    def ee_goal(self, P):
        """end_effector_link position for a square at P (base_link), gripper pointing down."""
        if self.a.align == 'gripper':
            z = self.a.ee_z if self.a.clearance is None else P[2] + FINGER_LENGTH + self.a.clearance
            return np.array([P[0], P[1], z])
        t = self.n.tf.lookup_transform(self.n.mover.ee_link, self.n.depth_frame, Time(),
                                       timeout=Duration(seconds=0.5))
        T_ee_opt = transform_to_matrix(t.transform)
        R_down = quat_to_matrix(*DOWN)
        h, w = self.n.depth.shape
        ray = np.linalg.inv(self.n.K) @ np.array([w / 2.0, h / 2.0, 1.0])   # ray through the image centre
        ray /= np.linalg.norm(ray)
        ray_base = R_down @ T_ee_opt[:3, :3] @ ray
        offset = R_down @ T_ee_opt[:3, 3]                # gripper -> camera, in base_link
        if self.a.distance is not None:
            d = self.a.distance
        else:                                            # distance that puts the gripper at z = ee_z
            d = (P[2] - offset[2] - self.a.ee_z) / ray_base[2]
        cam = P - d * ray_base                           # camera position that puts P on that ray
        return cam - offset

    def pixel_error(self, det):
        h, w = self.n.depth.shape
        if self.a.align == 'camera':
            ref = np.array([w / 2.0, h / 2.0])
        else:                                             # where the point below the fingers appears
            return None
        return float(np.linalg.norm(np.array(det['center']) - ref))

    # ---- state machine (called every frame) ----------------------------------------
    def step(self, raw):
        if self.state in ('MOVING', 'DONE', 'FAILED') or self.n.moving:
            return
        if self.state == 'SETTLE_HOME':                   # at home: wait, then search
            if time.time() < self.settle_until:
                return
            self.state = 'SEARCH'
        if self.state == 'SETTLE':
            if time.time() < self.settle_until:
                self.n.status = f'Move {self.iter}: settling ...'
                return
            self.state, self.history = 'CHECK', []
        # never act on a frozen image: the camera must be sending both colour and depth
        if self.n.camera_age() > CAMERA_TIMEOUT_S:
            self.history = []
            self.n.status = (f'Camera stopped sending images ({self.n.camera_age():.0f} s) - '
                             'restart the camera launch; waiting ...')
            return
        # use each camera frame once, and after a move only frames taken after the arm settled
        if self.n.color_time <= self.last_frame_time or self.n.color_time < self.settle_until:
            return
        self.last_frame_time = self.n.color_time
        det = find_square(raw)
        self.det = det
        if det is None:
            self.history = []
            self.n.status = ('Square not in view - h = home, or move the rack' if self.state == 'SEARCH'
                             else f'Lost the square after move {self.iter}; press r to retry')
            if self.state == 'CHECK':
                self.state = 'FAILED'
            return
        self.history = (self.history + [det['center']])[-STEADY_FRAMES:]
        if len(self.history) < STEADY_FRAMES or np.ptp(np.array(self.history), axis=0).max() > STEADY_PX:
            self.n.status = f'Square found, holding steady ({len(self.history)}/{STEADY_FRAMES}) ...'
            return
        self.err_px = self.pixel_error(det)
        if self.state == 'CHECK' and (self.a.align == 'gripper' or self.err_px <= self.a.tol):
            self.state = 'DONE'
            self.n.status = (f'DONE after {self.iter} move(s): square {self.err_px:.1f} px from image centre'
                             if self.err_px is not None else f'DONE: finger tips above the square')
            self.log.info(self.n.status)
            return
        if self.iter >= self.a.max_iter:
            self.state = 'FAILED'
            self.n.status = f'Still {self.err_px:.1f} px off after {self.iter} moves; press r to retry'
            return
        self.measure_and_move(det)

    def measure_and_move(self, det):
        self.n.pick(*det['center'])                       # 3D point, same as clicking it
        if self.n.target is None:
            self.history = []
            return
        P = self.n.target['point']
        try:
            ee = self.ee_goal(P)
        except TransformException as e:
            self.n.status = f'TF error: {e}'
            return
        if ee[2] - FINGER_LENGTH < P[2] + MIN_TIP_CLEARANCE:
            self.state, self.n.status = 'FAILED', 'Goal would put the finger tips into the rack; raise --ee-z'
            return
        ok, why = self.n.reachable(ee)
        if not ok:
            self.state, self.n.status = 'FAILED', f'Square out of reach ({why})'
            return
        self.iter += 1
        err = '' if self.err_px is None else f', square {self.err_px:.0f} px from centre'
        self.log.info(f'Move {self.iter}: square at {np.round(P, 3).tolist()}{err} -> ee {np.round(ee, 3).tolist()}')
        self.n.status = f'Move {self.iter}: going ...'
        self.state = 'MOVING'
        # first move: planner; corrections are small: straight line (planner if that fails)
        self.n.mover.motion = 'rrtconnect' if self.iter == 1 else 'cartesian'
        self.n.mover.cartesian_fallback = True

        def run():
            result = self.move(list(ee) + DOWN)
            self.n.target = None
            if result == 'ok':
                self.state, self.settle_until = 'SETTLE', time.time() + SETTLE_S
            elif result == 'failed':
                self.state, self.n.status = 'FAILED', f'Move {self.iter} failed (see terminal); press r'
        threading.Thread(target=run, daemon=True).start()

    def move(self, pose):
        """Blocking move. Returns 'ok' or 'failed'."""
        self.n.moving = True
        try:
            return 'ok' if self.n.mover.move_to(pose) else 'failed'
        finally:
            self.n.moving = False

    def reset(self):
        self.state, self.iter, self.history, self.det, self.err_px = 'SEARCH', 0, [], None, None
        self.n.target, self.n.status = None, 'Looking for the square ...'

    def overlay(self, img):
        h, w = img.shape[:2]
        if self.a.align == 'camera':
            cv2.drawMarker(img, (w // 2, h // 2), (255, 0, 255), cv2.MARKER_CROSS, 30, 1)   # image centre
        if self.det is not None and self.state not in ('MOVING',):
            draw(img, self.det, (0, 255, 0) if self.state == 'DONE' else (0, 200, 255))
        with self.holes_lock:                     # hole labels from rack_holes.py (3D -> live image)
            holes = list(self.holes.values())
        for label, status, xyz in holes:
            uv = self.n.project(np.array(xyz))
            if uv is None or not (0 <= uv[0] < w and 0 <= uv[1] < h):
                continue
            color = HOLE_COLORS.get(status, (255, 255, 255))
            if status == 'marker':
                cv2.drawMarker(img, uv, color, cv2.MARKER_TILTED_CROSS, 10, 2)
            else:
                cv2.circle(img, uv, 4, color, -1)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            org = (uv[0] - tw // 2, uv[1] - 7)
            cv2.rectangle(img, (org[0] - 1, org[1] - th - 1), (org[0] + tw + 1, org[1] + 2), (0, 0, 0), -1)
            cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)
        if holes:
            cv2.putText(img, 'holes: green empty  red occupied  grey X square (not usable)  yellow unknown',
                        (6, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        cv2.putText(img, f'[{self.state}]  r: run again  h: home  q: quit', (6, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--align', choices=['camera', 'gripper'], default='camera')
    ap.add_argument('--ee-z', type=float, default=0.36,
                    help='gripper (end_effector_link) height in base_link (m); default 0.36')
    ap.add_argument('--distance', type=float, default=None,
                    help='instead of --ee-z: camera-to-square distance (m), --align camera')
    ap.add_argument('--clearance', type=float, default=None,
                    help='instead of --ee-z: finger tips above the square (m), --align gripper')
    ap.add_argument('--tol', type=float, default=5.0, help='accepted square-to-image-centre error (px)')
    ap.add_argument('--max-iter', type=int, default=4, help='max moves (1 + corrections)')
    ap.add_argument('--no-home', action='store_true', help='search from the current pose instead of going home first')
    ap.add_argument('--config', default=os.path.join(HERE, 'config', 'views.yaml'))
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # only one copy may drive the arm: two copies cancel each other's moves
    lock = open(os.path.join(os.environ.get('XDG_RUNTIME_DIR', '/tmp'), 'square_to_go.lock'), 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print('square_to_go.py is already running in another terminal - close that one first (q).')
        return 1

    print('The arm moves automatically once the square is found. Keys: r run again, h home, q quit')
    rclpy.init()
    node = ClickToGo(cfg, args.clearance or 0.10)
    node.help_text = f'square_to_go: AUTO-MOVE, align {args.align}'
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()
    app = SquareToGo(node, cfg, args)
    node.create_subscription(MarkerArray, '/rack_holes/markers', app.on_holes,
                             QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                        durability=DurabilityPolicy.TRANSIENT_LOCAL))
    app.reset()

    def go_home():
        """Move to the home pose (wide view), then start searching."""
        app.reset()
        app.state = 'MOVING'
        node.status = 'Going home before searching ...'
        node.mover.motion = 'rrtconnect'

        def run():
            if not node.mover.wait_until_ready(timeout=30.0):
                app.state, node.status = 'FAILED', 'MoveIt not available - is the robot launch running?'
                return
            result = app.move(parse_pose(cfg['home'], 'home'))
            if result == 'ok':
                app.reset()
                app.state, app.settle_until = 'SETTLE_HOME', time.time() + SETTLE_S
                node.status = 'Home reached, settling ...'
            elif result == 'failed':
                app.state, node.status = 'FAILED', 'Could not reach home (see terminal); press h to retry'
        threading.Thread(target=run, daemon=True).start()

    if cfg.get('home') and not args.no_home:
        go_home()
    last_state = None
    try:
        cv2.namedWindow(WIN)
        while True:
            with node.lock:
                raw = None if node.color is None else node.color.copy()
            if raw is None or node.K is None or node.depth is None:
                img = np.zeros((480, 848, 3), np.uint8)
                cv2.putText(img, 'Waiting for camera ... (is the camera launch running?)', (20, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            else:
                app.step(raw)
                img = app.overlay(node.frame())
            if app.state != last_state:              # print every state change + its reason
                if app.state == 'FAILED':            # rclpy: one severity per call site, so two calls
                    node.get_logger().error(f'[FAILED] {node.status}')
                else:
                    node.get_logger().info(f'[{app.state}] {node.status}')
                last_state = app.state
            cv2.imshow(WIN, img)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord('q'), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if node.moving:
                continue
            if key == ord('r'):
                app.reset()
            elif key == ord('h') and cfg.get('home'):
                go_home()
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        ex.shutdown()
        spinner.join(timeout=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
