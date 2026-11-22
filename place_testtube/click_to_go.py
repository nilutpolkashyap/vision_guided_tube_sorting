#!/usr/bin/env python3
# Click a point in the wrist-camera image -> the gripper moves above it (MoveIt).
#
# Needs running:  robot + MoveIt  (ros2 launch launch/bringup_robot.launch.py)
#                 camera          (ros2 launch launch/bringup_camera.launch.py)
#
#   python3 click_to_go.py                    # finger tips stop 5 cm above the clicked point
#   python3 click_to_go.py --clearance 0.10   # stop 10 cm above
#
# In the window:
#   left click   pick a target (shows its 3D position in base_link; nothing moves yet)
#   g            go to the picked target
#   h            go home (home pose in config/views.yaml)
#   c            clear target
#   q / Esc      quit
#
# How it works: depth at the pixel (median of a 7x7 patch, aligned to colour, mm) + camera intrinsics
# -> 3D point in camera_color_optical_frame -> TF -> base_link -> end_effector_link target
# = point + (0.13 m finger length + clearance) straight up, gripper pointing down.

import argparse
import os
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from moveit_msgs.srv import GetPositionIK
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

from helpers.geometry import transform_to_matrix
from helpers.robot_motion import ArmMover, parse_pose

HERE = os.path.dirname(os.path.abspath(__file__))
CAM = '/camera/camera'
FINGER_LENGTH = 0.130          # end_effector_link -> tool_frame (finger tips), from the Gen3 Lite URDF
DOWN = [1.0, 0.0, 0.0, 0.0]    # gripper pointing straight down
PATCH = 3                      # 7x7 depth patch
WIN = 'click_to_go'
KEYS = ('In the window:\n  left click  pick a target (nothing moves yet)\n  g           go to the target\n'
        '  h           go home\n  c           clear target\n  q / Esc     quit')


class ClickToGo(Node):
    def __init__(self, cfg, clearance):
        super().__init__('click_to_go')
        self.cfg, self.clearance = cfg, clearance
        self.base = cfg.get('base_frame', 'base_link')
        self.bridge = CvBridge()
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.lock = threading.Lock()
        self.color = self.depth = self.K = None
        self.depth_frame, self.depth_stamp = None, None
        self.color_time = self.depth_time = float('-inf')   # wall time of the last frame received
        self.create_subscription(Image, f'{CAM}/color/image_raw', self.on_color, 2)
        self.create_subscription(Image, f'{CAM}/aligned_depth_to_color/image_raw', self.on_depth, 2)
        self.create_subscription(CameraInfo, f'{CAM}/color/camera_info', self.on_info, 2)
        self.mover = ArmMover(self, ee_link=cfg.get('ee_link', 'end_effector_link'), base_frame=self.base,
                              speed=cfg.get('speed', 0.1), motion='rrtconnect')
        self.ik_client = self.create_client(GetPositionIK, 'compute_ik')
        self.target = None          # dict(pixel, point, ee)
        self.status = 'Click a point in the image'
        self.moving = False
        self.mouse = None
        self.help_text = 'click: pick  g: go  h: home  c: clear  q: quit'

    # --- camera ---------------------------------------------------------------
    def on_color(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        with self.lock:
            self.color, self.color_time = img, time.time()

    def on_depth(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg)        # 16UC1, millimetres
        with self.lock:
            self.depth, self.depth_frame, self.depth_stamp = img, msg.header.frame_id, msg.header.stamp
            self.depth_time = time.time()

    def camera_age(self):
        """Seconds since the older of the last colour / depth frame arrived (inf if never)."""
        return time.time() - min(self.color_time, self.depth_time)

    def on_info(self, msg):
        self.K = np.array(msg.k).reshape(3, 3)

    def depth_at(self, u, v):
        with self.lock:
            if self.depth is None:
                return None, None, None
            h, w = self.depth.shape
            patch = self.depth[max(0, v - PATCH):min(h, v + PATCH + 1), max(0, u - PATCH):min(w, u + PATCH + 1)]
            frame, stamp = self.depth_frame, self.depth_stamp
        valid = patch[patch > 0]
        if valid.size < 5:
            return None, frame, stamp
        return float(np.median(valid)) / 1000.0, frame, stamp

    # --- click -> 3D ------------------------------------------------------------
    def pick(self, u, v):
        if self.K is None:
            self.status = 'No camera_info yet'
            return
        z, frame, stamp = self.depth_at(u, v)
        if z is None:
            self.status = f'No depth at ({u},{v}) - too close (<7 cm), too far, or shiny; try another spot'
            return
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        p_cam = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z, 1.0])
        try:   # camera pose at the image time; fall back to the latest if that is not in the buffer
            try:
                t = self.tf.lookup_transform(self.base, frame, Time.from_msg(stamp), timeout=Duration(seconds=0.3))
            except TransformException:
                t = self.tf.lookup_transform(self.base, frame, Time(), timeout=Duration(seconds=0.5))
        except TransformException as e:
            self.status = f'No TF {self.base} -> {frame}: is the robot launch running? ({e})'
            return
        p = (transform_to_matrix(t.transform) @ p_cam)[:3]
        ee = [p[0], p[1], p[2] + FINGER_LENGTH + self.clearance]
        ok, why = self.reachable(ee)
        self.target = dict(pixel=(u, v), point=p, ee=ee, ok=ok)
        self.status = (f'Point ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) m  depth {z * 100:.1f} cm  ->  '
                       + ('press g to go' if ok else f'NOT reachable: {why}'))
        self.get_logger().info(self.status + f'  [ee target {np.round(ee, 3).tolist()}]')

    def project(self, p_base):
        """Pixel where a base_link point appears in the current colour image (None if not visible)."""
        if self.K is None or self.depth_frame is None:
            return None
        try:
            t = self.tf.lookup_transform(self.depth_frame, self.base, Time(), timeout=Duration(seconds=0.05))
        except TransformException:
            return None
        x, y, z = (transform_to_matrix(t.transform) @ np.append(p_base, 1.0))[:3]
        if z <= 0.01:
            return None
        u = int(round(self.K[0, 0] * x / z + self.K[0, 2]))
        v = int(round(self.K[1, 1] * y / z + self.K[1, 2]))
        return (u, v) if 0 <= u < 4000 and 0 <= v < 4000 else None

    def reachable(self, ee, quat=DOWN):
        """Safety box from views.yaml, then ask MoveIt's IK whether the arm can actually get there."""
        box = self.cfg.get('reach')
        if box:
            for name, v, (lo, hi) in zip('xyz', ee, (box['x'], box['y'], box['z'])):
                if not lo <= v <= hi:
                    return False, f'ee {name}={v:.3f} outside reach box [{lo}, {hi}]'
        if not self.ik_client.wait_for_service(timeout_sec=2.0):
            return True, ''                     # no IK service: let MoveIt decide when planning
        for _ in range(3):                      # KDL starts from random seeds: retry
            req = GetPositionIK.Request()
            r = req.ik_request
            r.group_name, r.ik_link_name, r.avoid_collisions = self.mover.group, self.mover.ee_link, True
            r.robot_state.is_diff = True
            r.timeout = Duration(seconds=0.2).to_msg()
            r.pose_stamped.header.frame_id = self.base
            p = r.pose_stamped.pose
            p.position.x, p.position.y, p.position.z = (float(v) for v in ee)
            p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = (float(v) for v in quat)
            fut = self.ik_client.call_async(req)
            t0 = time.time()
            while not fut.done() and time.time() - t0 < 2.0:
                time.sleep(0.005)
            if fut.done() and fut.result().error_code.val == 1:
                return True, ''
        return False, f'no IK solution for ee {np.round(ee, 3).tolist()} (arm cannot reach it pointing down)'

    # --- motion (worker thread so the window stays live) ------------------------
    def go(self, pose, label):
        if self.moving:
            return
        self.moving = True
        self.status = f'Moving to {label} ...'

        def run():
            ok = self.mover.move_to(pose)
            self.status = f'Reached {label}. Click a new point.' if ok else f'Move to {label} FAILED (see terminal)'
            if ok:
                try:   # commanded vs actual gripper position
                    t = self.tf.lookup_transform(self.base, self.mover.ee_link, Time(), timeout=Duration(seconds=1.0))
                    a = transform_to_matrix(t.transform)[:3, 3]
                    err = (a - np.array(pose[:3])) * 1000
                    self.get_logger().info(f'{label}: commanded ee {np.round(pose[:3], 3).tolist()}, actual '
                                           f'{np.round(a, 3).tolist()}, error {np.round(err, 1).tolist()} mm')
                except TransformException:
                    pass
                if self.target and label == 'target':
                    self.target['pixel'] = None     # old pixel is meaningless; frame() reprojects the 3D point
                    self.status = ('Reached. Yellow circle = clicked point seen from here (camera is off-axis, '
                                   'so it is not at image centre)')
                else:
                    self.target = None
            self.moving = False
        threading.Thread(target=run, daemon=True).start()

    # --- drawing ---------------------------------------------------------------------
    def frame(self):
        with self.lock:
            if self.color is None:
                return None
            img = self.color.copy()
        if self.mouse:
            u, v = self.mouse
            z, _, _ = self.depth_at(u, v)
            cv2.drawMarker(img, (u, v), (255, 255, 0), cv2.MARKER_CROSS, 14, 1)
            cv2.putText(img, f'{z * 100:.1f} cm' if z else 'no depth', (u + 8, v - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        if self.target and self.target['pixel']:
            color = (0, 255, 0) if self.target['ok'] else (0, 0, 255)
            cv2.drawMarker(img, self.target['pixel'], color, cv2.MARKER_TILTED_CROSS, 22, 2)
        elif self.target:                   # after a move: where the clicked 3D point should appear now
            uv = self.project(self.target['point'])
            if uv:
                cv2.circle(img, uv, 12, (0, 255, 255), 2)
                cv2.putText(img, 'clicked point', (uv[0] + 14, uv[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (0, 255, 255), 1)
        cv2.rectangle(img, (0, img.shape[0] - 26), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
        cv2.putText(img, self.status[:120], (6, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1)
        cv2.putText(img, self.help_text, (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        return img


def main():
    ap = argparse.ArgumentParser(description='Click a point in the camera image, the gripper moves above it.')
    ap.add_argument('--clearance', type=float, default=0.05, help='finger tips above the clicked point (m)')
    ap.add_argument('--config', default=os.path.join(HERE, 'config', 'views.yaml'))
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print(KEYS)
    rclpy.init()
    node = ClickToGo(cfg, args.clearance)
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()

    def on_mouse(event, u, v, *_):
        node.mouse = (u, v)
        if event == cv2.EVENT_LBUTTONDOWN and not node.moving:
            node.pick(u, v)

    try:
        cv2.namedWindow(WIN)
        cv2.setMouseCallback(WIN, on_mouse)
        while True:
            img = node.frame()
            if img is None:
                img = np.zeros((480, 848, 3), np.uint8)
                cv2.putText(img, f'Waiting for {CAM}/color/image_raw ... (is the camera launch running?)',
                            (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.imshow(WIN, img)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord('q'), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord('c'):
                node.target, node.status = None, 'Click a point in the image'
            elif key == ord('g'):
                if node.target and node.target['ok']:
                    node.go(node.target['ee'] + DOWN, 'target')
                elif node.target:
                    node.status = 'Target not reachable - click another point'
            elif key == ord('h') and cfg.get('home'):
                node.go(parse_pose(cfg['home'], 'home'), 'home')
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        ex.shutdown()
        spinner.join(timeout=2.0)
        node.destroy_node()
        if rclpy.ok():              # Ctrl+C already shut ROS down
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
