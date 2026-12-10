#!/usr/bin/env python3
"""Step joint 6 through absolute angles and read Code 128 while stationary."""
import csv
import json
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from cv_bridge import CvBridge, CvBridgeError
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .hardware_joint_observation_motion import JointObservationMotion


class ScanCancelled(Exception):
    pass


def scan_angles(start, end, step):
    """Inclusive, in either direction; include a shorter final step if needed."""
    if not all(math.isfinite(v) for v in (start, end, step)) or step <= 0:
        raise ValueError('start/end angles must be finite; step_degrees must be positive')
    count = math.floor(abs(end-start)/step+1e-9)
    if count > 360:
        raise ValueError('Use no more than 361 scan positions')
    sign = 1 if end >= start else -1
    result = [start+sign*i*step for i in range(count+1)]
    if abs(result[-1]-end) > 1e-8:
        result.append(end)
    return result


def decode_frame(bgr, decode):
    """Try the native image, contrast/threshold variants, then +/-25 deg tilt."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    symbols = decode(gray)
    variant, rectangles = 'raw', True
    if not symbols:
        equalized = cv2.createCLAHE(clipLimit=3., tileGridSize=(8, 8)).apply(gray)
        symbols, variant = decode(equalized), 'contrast'
        if not symbols:
            binary = cv2.threshold(equalized, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
            symbols, variant = decode(binary), 'threshold'
        for angle in (-25, 25):
            if symbols:
                break
            h, w = equalized.shape
            transform = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.)
            c, s = abs(transform[0, 0]), abs(transform[0, 1])
            nw, nh = math.ceil(h*s+w*c), math.ceil(h*c+w*s)
            transform[0, 2] += (nw-w)/2
            transform[1, 2] += (nh-h)/2
            rotated = cv2.warpAffine(equalized, transform, (nw, nh), borderValue=255)
            symbols, variant, rectangles = decode(rotated), f'rotated {angle:+d} deg', False
    payloads = sorted({symbol.data.decode('utf-8', errors='replace') for symbol in symbols})
    # Coordinates from rotated images must not be drawn on the original frame.
    boxes = [tuple(symbol.rect) for symbol in symbols] if rectangles else []
    return payloads, boxes, variant


class BarcodeStepScan(JointObservationMotion, Node):
    def __init__(self, *, node_name='barcode_step_scan', default_overrides=None):
        super().__init__(node_name)
        defaults = {
            'start_degrees': -45., 'end_degrees': 45., 'step_degrees': 5.,
            'joint_speed_deg_s': 10., 'settle_seconds': .3, 'scan_seconds': 1.5,
            'decode_rate': 8., 'confirm_frames': 2, 'stop_on_read': False,
            'image_topic': '/scanner_camera/image_raw', 'max_image_age': 1.,
            'show_window': True, 'keep_window_open': True, 'csv_file': '',
            'planning_group': 'arm', 'reference_frame': 'base_link', 'tool_link': 'tool_frame',
            'controller_action': '/joint_trajectory_controller/follow_joint_trajectory',
            'startup_timeout': 30., 'action_timeout': 120., 'verification_timeout': 5.,
            'velocity_scaling': .15, 'acceleration_scaling': .10,
        }
        defaults.update(default_overrides or {})
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.p = {key: self.get_parameter(key).value for key in defaults}
        self.angles = scan_angles(self.p['start_degrees'], self.p['end_degrees'], self.p['step_degrees'])
        for key in ['joint_speed_deg_s', 'scan_seconds', 'decode_rate', 'max_image_age',
                    'startup_timeout', 'action_timeout', 'verification_timeout',
                    'velocity_scaling', 'acceleration_scaling']:
            if not math.isfinite(self.p[key]) or self.p[key] <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if (self.p['joint_speed_deg_s'] > 30 or self.p['decode_rate'] > 30 or
                self.p['velocity_scaling'] > 1 or self.p['acceleration_scaling'] > 1):
            raise ValueError('Use joint speed <=30 deg/s, decode rate <=30 Hz and scaling <=1')
        if not math.isfinite(self.p['settle_seconds']) or self.p['settle_seconds'] < 0:
            raise ValueError('settle_seconds must be finite and nonnegative')
        if type(self.p['confirm_frames']) is not int or self.p['confirm_frames'] < 1:
            raise ValueError('confirm_frames must be a positive integer')
        if self.p['scan_seconds']*self.p['decode_rate'] < self.p['confirm_frames']:
            raise ValueError('scan_seconds/decode_rate must allow enough confirmation frames')
        if self.p['show_window'] and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            raise ValueError('No GUI display available; use show_window:=false and view ~/image in RViz')
        try:
            from pyzbar.pyzbar import decode, ZBarSymbol
        except (ImportError, OSError) as error:
            raise RuntimeError('Install python3-pyzbar and libzbar0 inside the ROS container') from error
        self.decode = lambda image: decode(image, symbols=[ZBarSymbol.CODE128])
        self.init_joint_observation_motion()
        self.controller = ActionClient(self, FollowJointTrajectory, self.p['controller_action'])
        self.bridge, self.frame, self.header = CvBridge(), None, None
        self.image_received = None
        self.frame_stamp = self.box_stamp = -1
        self.boxes, self.current_codes, self.rows = [], [], []
        self.phase, self.detail = 'STARTING', 'Waiting for robot and scanner camera'
        self.index, self.target_angle, self.anchor = 0, None, None
        self.stop_requested, self.active_goal, self.send_future = False, None, None
        self.csv_stream, self.csv_writer = None, None
        self.window = 'Code 128 step scan - Q / Esc to stop'
        self.create_subscription(Image, self.p['image_topic'], self.on_image, qos_profile_sensor_data)
        self.image_pub = self.create_publisher(Image, '~/image', 1)
        self.status_pub = self.create_publisher(String, '~/status', 10)
        self.results_pub = self.create_publisher(String, '~/results', 10)
        self.confirmed_pub = self.create_publisher(String, '/barcode_scanner/confirmed', 10)
        self.create_timer(.125, self.render)
        if self.p['show_window']:
            cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window, 1280, 720)
        self.get_logger().info(
            f'{len(self.angles)} absolute joint-6 angles: {self.angles}; '
            f'scan {self.p["scan_seconds"]:g}s per position; only Code 128; '
            f'camera={self.p["image_topic"]}; stop_on_read={self.p["stop_on_read"]}')

    def wait_until(self, predicate, timeout, description):
        deadline = time.monotonic()+timeout
        while rclpy.ok() and time.monotonic() < deadline:
            if self.stop_requested:
                raise ScanCancelled()
            if predicate():
                return
            rclpy.spin_once(self, timeout_sec=.03)
        raise RuntimeError(f'Timed out: {description}')

    def wait_future(self, future, timeout, description):
        self.wait_until(future.done, timeout, description)
        return future.result()

    def pause(self, seconds):
        until = time.monotonic()+seconds
        self.wait_until(lambda: time.monotonic() >= until, seconds+1., 'settling')

    def on_image(self, message):
        try:
            self.frame = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
            self.header = message.header
            self.frame_stamp = Time.from_msg(message.header.stamp).nanoseconds
            self.image_received = time.monotonic()
        except (CvBridgeError, cv2.error) as error:
            self.get_logger().warning(f'Cannot convert scanner image: {error}', throttle_duration_sec=5.)

    def fresh_image(self, after=0):
        if self.frame is None or self.image_received is None:
            return False
        age = (self.get_clock().now().nanoseconds-self.frame_stamp)*1e-9
        return (self.frame_stamp > after and -.1 <= age <= self.p['max_image_age'] and
                time.monotonic()-self.image_received <= self.p['max_image_age'])

    def actual_angle(self):
        message = self.observation_joints
        if message is None:
            return None
        positions = dict(zip(message.name, message.position))
        return math.degrees(positions['joint_6'])

    def status(self, phase, detail):
        self.phase, self.detail = phase, detail
        self.get_logger().info(f'{phase}: {detail}')
        self.status_pub.publish(String(data=json.dumps({
            'phase': phase, 'detail': detail, 'step': self.index, 'total_steps': len(self.angles),
            'target_degrees': self.target_angle, 'actual_degrees': self.actual_angle(),
            'payloads': self.current_codes})))

    def move_to_angle(self, angle):
        state = self.observation_state()
        positions = self.arm_positions(state)
        if max(abs(a-b) for a, b in zip(positions[:5], self.anchor[:5])) > .02:
            raise RuntimeError('Joints 1-5 changed since scan startup; no further rotation sent')
        target = list(self.anchor)
        target[5] = math.radians(angle)
        if max(abs(a-b) for a, b in zip(positions, target)) < math.radians(.2):
            return
        path = self.direct_observation_path(state, target,
                                            max_joint_speed=math.radians(self.p['joint_speed_deg_s']))
        # Path checking spins ROS; reject a stale start rather than execute it.
        current = self.arm_positions(self.observation_state())
        if max(abs(a-b) for a, b in zip(current, positions)) > .02:
            raise RuntimeError('Arm moved while checking the rotation; no trajectory sent')
        goal = FollowJointTrajectory.Goal(trajectory=path.joint_trajectory)
        self.send_future = self.controller.send_goal_async(goal)
        self.send_future.add_done_callback(self.late_goal)
        self.active_goal = self.wait_future(self.send_future, self.p['startup_timeout'], 'rotation acknowledgement')
        if not self.active_goal.accepted:
            raise RuntimeError('Joint controller rejected the rotation')
        seconds = path.joint_trajectory.points[-1].time_from_start
        duration = seconds.sec+seconds.nanosec*1e-9
        response = self.wait_future(self.active_goal.get_result_async(),
                                    max(self.p['action_timeout'], duration+10.), 'rotation result')
        if (response.status != GoalStatus.STATUS_SUCCEEDED or
                response.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL):
            raise RuntimeError(f'Rotation failed: status={response.status}; {response.result.error_string}')
        self.active_goal = self.send_future = None
        self.verify_observation_joints(target, 'JOINT 6 ROTATION')

    def scan_at_angle(self):
        # Frames exposed before settling cannot count toward this angle's read.
        after = self.get_clock().now().nanoseconds
        until, last, frames = time.monotonic()+self.p['scan_seconds'], -1, 0
        streaks, confirmed, next_decode = {}, set(), 0.
        self.current_codes = []
        self.status('SCANNING', f'Code 128 at {self.target_angle:+g} deg')
        while rclpy.ok() and time.monotonic() < until:
            if self.stop_requested:
                raise ScanCancelled()
            rclpy.spin_once(self, timeout_sec=.01)
            if time.monotonic() < next_decode or self.frame_stamp == last or not self.fresh_image(after):
                continue
            last = self.frame_stamp
            next_decode = time.monotonic()+1/self.p['decode_rate']
            payloads, self.boxes, variant = decode_frame(self.frame, self.decode)
            self.box_stamp = last
            frames += 1
            streaks = {payload: streaks.get(payload, 0)+1 for payload in payloads}
            new = {payload for payload in payloads if streaks[payload] >= self.p['confirm_frames']}-confirmed
            for payload in sorted(new):
                self.confirmed_pub.publish(String(data=json.dumps({
                    'payload': payload, 'symbology': 'CODE128', 'known_tube': False,
                    'j6_deg': self.actual_angle(), 'target_j6_deg': self.target_angle,
                    'source': self.get_name(), 'wall_time': time.time()})))
                self.get_logger().info(f'READ at {self.target_angle:+g} deg: {payload!r} ({variant})')
            confirmed.update(new)
            self.current_codes = sorted(confirmed)
            self.detail = ('READ: '+', '.join(self.current_codes)) if confirmed else f'Scanning... {frames} frames'
            if confirmed and self.p['stop_on_read']:
                break
        if not frames:
            raise RuntimeError('No fresh post-settle scanner images at this angle; scan stopped')
        return {'target_degrees': self.target_angle, 'actual_degrees': self.actual_angle(),
                'payloads': sorted(confirmed), 'frames': frames, 'read': bool(confirmed),
                'wall_time': time.time()}

    def run(self):
        self.wait_until(lambda: self.fresh_image(), self.p['startup_timeout'],
                        f'fresh images on {self.p["image_topic"]}')
        self.load_observation_model()
        self.anchor = self.arm_positions(self.observation_state())
        lower, upper = self.observation_model[5][:2]
        if any(not lower <= math.radians(angle) <= upper for angle in self.angles):
            raise ValueError(f'Requested angles exceed joint-6 model limits '
                             f'[{math.degrees(lower):.2f}, {math.degrees(upper):.2f}] deg')
        self.wait_until(self.controller.server_is_ready, self.p['startup_timeout'], 'joint trajectory controller')
        if self.p['csv_file']:
            path = Path(self.p['csv_file']).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            self.csv_stream = path.open('w', newline='', encoding='utf-8')
            self.csv_writer = csv.writer(self.csv_stream)
            self.csv_writer.writerow(['target_degrees', 'actual_degrees', 'read', 'payloads', 'frames', 'wall_time'])
        for self.index, angle in enumerate(self.angles, 1):
            self.target_angle, self.current_codes = angle, []
            self.status('MOVING', f'Joint 6 to {angle:+g} deg ({self.index}/{len(self.angles)})')
            self.move_to_angle(angle)
            self.status('SETTLING', f'Holding at {angle:+g} deg')
            self.pause(self.p['settle_seconds'])
            row = self.scan_at_angle()
            self.rows.append(row)
            self.results_pub.publish(String(data=json.dumps(row)))
            if self.csv_writer:
                self.csv_writer.writerow([angle, row['actual_degrees'], row['read'],
                                          json.dumps(row['payloads']), row['frames'], row['wall_time']])
                self.csv_stream.flush()
            self.status('STEP COMPLETE', f'{angle:+g} deg: '+(', '.join(row['payloads']) or 'not read'))
            if row['read'] and self.p['stop_on_read']:
                break
        reads = sum(row['read'] for row in self.rows)
        self.status('COMPLETE', f'{reads}/{len(self.rows)} angles read; holding final angle; Q / Esc to close')

    def late_goal(self, future):
        handle = future.result()
        if self.stop_requested and handle is not None and handle.accepted:
            handle.cancel_goal_async()

    def cancel(self):
        self.stop_requested = True
        if self.active_goal is None and self.send_future is not None:
            end = time.monotonic()+2.
            while rclpy.ok() and not self.send_future.done() and time.monotonic() < end:
                rclpy.spin_once(self, timeout_sec=.03)
            if self.send_future.done():
                self.active_goal = self.send_future.result()
        if self.active_goal is not None and self.active_goal.accepted:
            future = self.active_goal.cancel_goal_async()
            end = time.monotonic()+2.
            while rclpy.ok() and not future.done() and time.monotonic() < end:
                rclpy.spin_once(self, timeout_sec=.03)

    def render(self):
        if self.frame is None:
            view = np.zeros((720, 1280, 3), np.uint8)
        else:
            view = self.frame.copy()
            if self.frame_stamp == self.box_stamp:
                for x, y, w, h in self.boxes:
                    cv2.rectangle(view, (x, y), (x+w, y+h), (0, 255, 0), 2)
            view = cv2.resize(view, (1280, max(480, round(1280*view.shape[0]/view.shape[1]))))
        cover = view[:120].copy()
        cv2.rectangle(cover, (0, 0), (1280, 120), (20, 20, 20), -1)
        view[:120] = cv2.addWeighted(cover, .8, view[:120], .2, 0)
        actual = self.actual_angle()
        angle_text = '--' if actual is None else f'{actual:+.1f}'
        target_text = '--' if self.target_angle is None else f'{self.target_angle:+g}'
        lines = [f'CODE 128 STEP SCAN | {self.phase} | {self.index}/{len(self.angles)}',
                 f'Joint 6: {angle_text} deg | target: {target_text} deg | step: {self.p["step_degrees"]:g} deg',
                 self.detail[:115]]
        for index, text in enumerate(lines):
            colour = (0, 255, 0) if self.current_codes else (0, 220, 255)
            if self.phase == 'ERROR':
                colour = (70, 70, 255)
            cv2.putText(view, text, (15, 29+index*34), cv2.FONT_HERSHEY_SIMPLEX, .65, colour, 2, cv2.LINE_AA)
        if self.image_received is None or time.monotonic()-self.image_received > self.p['max_image_age']:
            cv2.putText(view, 'Waiting for fresh scanner images', (15, 155), cv2.FONT_HERSHEY_SIMPLEX,
                        .65, (0, 0, 255), 2, cv2.LINE_AA)
        if self.rows:
            max_rows = max(1, (view.shape[0]-185)//25)
            rows = self.rows[-max_rows:]
            x, y, h = 880, 135, 38+25*len(rows)
            area = view[y:y+h, x:]
            area[:] = cv2.addWeighted(np.full_like(area, 25), .8, area, .2, 0)
            cv2.putText(view, 'ANGLE       CODE 128', (x+12, y+25), cv2.FONT_HERSHEY_SIMPLEX,
                        .52, (255, 255, 255), 1, cv2.LINE_AA)
            for index, row in enumerate(rows):
                text = f'{row["actual_degrees"]:+6.1f}    '+(', '.join(row['payloads']) or 'not read')
                colour = (80, 240, 100) if row['read'] else (0, 200, 255)
                cv2.putText(view, text[:44], (x+12, y+52+index*25), cv2.FONT_HERSHEY_SIMPLEX,
                            .48, colour, 1, cv2.LINE_AA)
        output = self.bridge.cv2_to_imgmsg(view, encoding='bgr8')
        output.header.stamp = self.get_clock().now().to_msg()
        self.image_pub.publish(output)
        if self.p['show_window']:
            cv2.imshow(self.window, view)
            key = cv2.waitKey(1) & 0xff
            if key in (27, ord('q'), ord('Q')) or cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
                self.stop_requested = True

    def close(self):
        if self.csv_stream:
            self.csv_stream.close()
        if self.p['show_window']:
            cv2.destroyAllWindows()


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node, code = None, 0
    try:
        node = BarcodeStepScan()
        node.run()
        if node.p['keep_window_open']:
            while rclpy.ok() and not node.stop_requested:
                rclpy.spin_once(node, timeout_sec=.05)
    except (KeyboardInterrupt, ScanCancelled, ExternalShutdownException):
        code = 130
        if node is not None:
            node.cancel()
    except Exception as error:
        code = 1
        if node is not None:
            node.cancel()
            node.status('ERROR', str(error))
            node.get_logger().error(f'Step scan stopped: {error}; no automatic retry or release')
        else:
            print(f'Barcode step scan configuration error: {error}')
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    raise SystemExit(code)


if __name__ == '__main__':
    main()
