#!/usr/bin/env python3
"""Closed-loop (look-and-move IBVS) correction of the pre-insertion pose over a rack hole.

Starts from the geometric prior of pregrasp_check.py (`view` -> `plan` -> `go`): the arm is at
the planned pre-grasp pose, top-down over the hole. Then:

    python3 ibvs_preinsert.py detect   # NO motion: measure the hole, print the implied correction
    python3 ibvs_preinsert.py servo    # look-and-move until the hole is where it should be
    python3 ibvs_preinsert.py servo --max-steps 1      # a single capped step

Feature: the hole centre (u, v) and its rim depth Z, measured with hole_finder.find_hole_near()
(depth pit + RGB refinement, no CAD fit). Desired feature s* = (u*, v*, Z*): where the hole centre
must appear when tool_frame is exactly `tool_above_rim` (from the plan, 212 mm) above it, computed
through the hand-eye calibration (TF tool_frame -> camera_color_optical_frame). So the final accuracy
is bounded by that calibration.

Control (point feature, known depth, translation only; the orientation stays the plan's):
    v = -lambda L+ e  gives, per step in the camera optical frame,
    dx = +lambda (u - u*) Z / fx,   dy = +lambda (v - v*) Z / fy,   dz = +lambda (Z - Z*)
(the image point moves opposite to the camera). Each step is capped at 10 mm, rotated to
base_link and executed as a straight Cartesian move of tool_frame with MoveIt at 5 % speed.
Stops when the sideways error < 1 mm (in px at the measured depth) and the depth error < 2 mm; aborts (no further motion) if the
hole is lost twice, the error grows twice in a row, or the total correction exceeds 30 mm.
"""
import argparse
import json
import os
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hole_finder as hf  # noqa: E402
import pregrasp_check as pc  # noqa: E402
from tube_insertion_baseline.moveit_client import MotionError, MoveItClient  # noqa: E402

OPTICAL = 'camera_color_optical_frame'
DEBUG_DIR = os.path.join(HERE, 'ibvs_debug')
STEP_CAP = 0.010            # m per step
TOTAL_CAP = 0.030           # m of total correction from the planned pose
LATERAL_TOL = 0.001         # m sideways at the hole (converted to px at the measured depth)
DEPTH_TOL = 0.002           # m
SETTLE = 1.0                # s after a move before using frames (RealSense temporal filter lag)
FRAMES = 5                  # detections per measurement (median)
STEP_VELOCITY = 0.05


CAMERA_NODE = '/camera/camera'
IMAGE_QOS = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)


class Frames:
    """Latest aligned colour + depth + intrinsics, with the time each colour frame arrived."""

    def __init__(self, node, depth=True):
        self.lock = threading.Lock()
        self.K = None
        self.depth = None
        self.frames = []                                    # [(arrival time, colour msg, depth)]
        # own node + executor thread: the 1280x720 stream (~25 MB/s) must not starve the caller's
        # executor (TF, MoveIt services); images are converted only when asked for
        node = rclpy.create_node(f'{node.get_name()}_frames')
        self.node = node
        self.restarts = 0
        self.created = time.monotonic()
        node.create_subscription(CameraInfo, hf.INFO_TOPIC, self.on_info, qos_profile_sensor_data)
        self.need_depth = depth                  # False: colour only (depth slot None)
        if depth:
            node.create_subscription(Image, hf.DEPTH_TOPIC, self.on_depth, IMAGE_QOS)
        # reliable: best-effort delivery of 1280x720 images loses fragments (Bot 3, 2026-11-23: 2 Hz
        # best effort vs 23 Hz reliable)
        node.create_subscription(Image, hf.COLOR_TOPIC, self.on_color, IMAGE_QOS)
        # spin only once the subscriptions exist (entities added to a spinning executor are not always
        # picked up: no frames until something woke it); later additions call wake()
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(node)
        self._thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._thread.start()

    def wake(self):
        """Call after adding a timer / client / publisher to ``self.node``."""
        self._executor.wake()

    def on_info(self, msg):
        self.K = np.array(msg.k).reshape(3, 3)

    def on_depth(self, msg):
        with self.lock:
            self.depth = hf.image_to_numpy(msg)

    def on_color(self, msg):
        with self.lock:
            if self.need_depth and self.depth is None:
                return
            self.frames.append((time.monotonic(), msg, self.depth))
            self.frames = self.frames[-2 * FRAMES:]

    def latest(self):
        """(arrival time, rgb) of the newest colour frame, or None (no waiting)."""
        with self.lock:
            f = self.frames[-1] if self.frames else None
        return None if f is None else (f[0], hf.image_to_numpy(f[1]))

    def camera(self, timeout=10.0):
        """(K, (width, height)) from a fresh frame (camera watchdog included)."""
        f = self.after(time.monotonic() - 1.0, n=1, timeout=timeout)
        h, w = f[0][1].shape[:2]
        return self.K, (w, h)

    def close(self):
        """Stop the camera thread before rclpy shuts down (else the process aborts on exit)."""
        self._executor.shutdown(timeout_sec=2.0)
        self._thread.join(2.0)
        self.node.destroy_node()

    def restart_camera(self):
        """The D405 driver sometimes stops publishing (Bot 3, 2026-11-22, twice in ~30 min); toggling
        enable_color restarts its depth module (colour comes from it) without restarting the launch."""
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        from rcl_interfaces.srv import SetParameters
        cli = self.node.create_client(SetParameters, CAMERA_NODE + '/set_parameters')
        self.wake()
        if not cli.wait_for_service(timeout_sec=3.0):
            return False
        for v in (False, True):
            req = SetParameters.Request(parameters=[Parameter(name='enable_color', value=ParameterValue(
                type=ParameterType.PARAMETER_BOOL, bool_value=v))])
            fut = cli.call_async(req)
            end = time.monotonic() + 5.0
            while not fut.done() and time.monotonic() < end:
                time.sleep(0.05)
            time.sleep(1.0)
        self.restarts += 1
        self.node.get_logger().warn(f'camera stalled: restarted its sensor (enable_color off/on), #{self.restarts}')
        return True

    def after(self, t0, n=FRAMES, timeout=10.0, stall=4.0):
        """``n`` frames that arrived after monotonic time ``t0``; restarts the camera once if none
        arrives for ``stall`` s."""
        deadline = time.monotonic() + timeout
        restarted = False
        while time.monotonic() < deadline:
            with self.lock:
                fresh = [f for f in self.frames if f[0] > t0]
                newest = self.frames[-1][0] if self.frames else None
            now = time.monotonic()
            # stalled: nothing new for `stall` s (counted from the subscription's start: discovery takes ~1-2 s)
            if not restarted and now - max(newest or self.created + 2.0, t0) > stall:
                restarted = self.restart_camera()
                deadline = time.monotonic() + timeout
                continue
            if len(fresh) >= n and self.K is not None:
                return [(t, hf.image_to_numpy(m), d) for t, m, d in fresh[-n:]]
            time.sleep(0.03)
        raise RuntimeError('no fresh camera frames (is the RealSense running?)')


def desired_feature(buffer, K, tool_above_rim):
    """s* = (u*, v*, Z*): hole centre in the image when tool_frame is exactly above it."""
    T_cam_tool = np.linalg.inv(pc.tf_matrix(buffer, pc.BASE, OPTICAL)) @ pc.tf_matrix(buffer, pc.BASE, 'tool_frame')
    p = (T_cam_tool @ [0.0, 0.0, tool_above_rim, 1.0])[:3]      # tool z points down, to the hole
    u, v = hf.project(K, p)[0]
    return float(u), float(v), float(p[2])


def predicted_pixel(buffer, K, rim_base):
    """The plan's hole centre (base_link) projected into the current image."""
    T_cam_base = np.linalg.inv(pc.tf_matrix(buffer, pc.BASE, OPTICAL))
    p = (T_cam_base @ [*rim_base, 1.0])[:3]
    return hf.project(K, p)[0], float(p[2])


def measure(frames, buffer, plan, tag, t0):
    """Median hole measurement over FRAMES fresh frames, near the plan's predicted pixel."""
    batch = frames.after(t0)
    K = frames.K
    uv_pred, z_pred = predicted_pixel(buffer, K, plan['cell']['rim'])
    radius = 0.9 * hf.RACK['pitch'][0] * K[0, 0] / z_pred           # ~one cell pitch
    hits, dbg = [], None
    for _, rgb, depth in batch:
        h, dbg = hf.find_hole_near(rgb, depth, K, uv_pred, radius)
        if h is not None:
            hits.append(h)
    os.makedirs(DEBUG_DIR, exist_ok=True)
    if dbg is not None:
        cv2.imwrite(os.path.join(DEBUG_DIR, f'{tag}.png'), dbg)
    if len(hits) < (FRAMES + 1) // 2:
        return None, uv_pred
    m = {k: float(np.median([h[k] for h in hits])) for k in ('u', 'v', 'z', 'size_m')}
    m['spread_px'] = float(max(np.hypot(h['u'] - m['u'], h['v'] - m['v']) for h in hits))
    m['source'] = max({h['source'] for h in hits}, key=[h['source'] for h in hits].count)
    return m, uv_pred


def ibvs_step(m, s_star, K, gain):
    """Camera-frame translation (m) for one IBVS step, and the errors."""
    u_s, v_s, z_s = s_star
    eu, ev, ez = m['u'] - u_s, m['v'] - v_s, m['z'] - z_s
    d_cam = gain * np.array([eu * m['z'] / K[0, 0], ev * m['z'] / K[1, 1], ez])
    return d_cam, float(np.hypot(eu, ev)), float(ez)


def report(log, i, m, s_star, uv_pred, e_px, e_z, d_cam):
    log.info(f'[{i}] hole at ({m["u"]:.1f}, {m["v"]:.1f}) px [{m["source"]}, spread {m["spread_px"]:.1f} px, '
             f'{m["size_m"] * 1000:.0f} mm], Z {m["z"] * 1000:.1f} mm | s* ({s_star[0]:.1f}, {s_star[1]:.1f}), '
             f'Z* {s_star[2] * 1000:.1f} mm | prior predicted ({uv_pred[0]:.1f}, {uv_pred[1]:.1f}) | '
             f'error {e_px:.1f} px, {e_z * 1000:+.1f} mm | step (cam) {np.round(d_cam * 1000, 1)} mm')


def run(node, buffer, frames, step, gain, max_steps):
    log = node.get_logger()
    plan = json.load(open(pc.PLAN_FILE))
    q = np.array(plan['quaternion'])
    planned_tool = np.array(plan['cell']['tool'])
    t_start = time.monotonic()
    frames.after(t_start - SETTLE, n=1)                      # wait for the camera
    K = frames.K
    s_star = desired_feature(buffer, K, plan['tool_above_rim'])
    moveit = None
    if step == 'servo':
        moveit = MoveItClient(node, frame=pc.BASE)
        moveit.wait_for_servers(30.0)
        pc.add_table(moveit)
    lost, growing, prev_err, history = 0, 0, None, []
    for i in range(max_steps + 1):
        t0 = time.monotonic() + SETTLE if i else t_start - SETTLE    # after a move: let the filter settle
        m, uv_pred = measure(frames, buffer, plan, f'step{i:02d}', t0)
        if m is None:
            lost += 1
            log.warn(f'[{i}] hole not found near the prediction ({uv_pred[0]:.0f}, {uv_pred[1]:.0f}); '
                     f'debug image in {DEBUG_DIR}')
            if lost >= 2 or step == 'detect':
                log.error('hole lost: stopping')
                return 1
            time.sleep(SETTLE)
            continue
        d_cam, e_px, e_z = ibvs_step(m, s_star, K, gain if step == 'servo' else 1.0)
        report(log, i, m, s_star, uv_pred, e_px, e_z, d_cam)
        T_base_cam = pc.tf_matrix(buffer, pc.BASE, OPTICAL)
        tool = pc.tf_matrix(buffer, pc.BASE, 'tool_frame')[:3, 3]
        history.append({'step': i, 'error_px': e_px, 'error_z_mm': e_z * 1000, 'tool': tool.tolist()})
        if step == 'detect':
            d_base = T_base_cam[:3, :3] @ d_cam
            log.info(f'implied correction of tool_frame (base_link): {np.round(d_base * 1000, 1)} mm '
                     f'({np.linalg.norm(d_base) * 1000:.1f} mm); nothing moved')
            return 0
        if e_px < LATERAL_TOL * K[0, 0] / m['z'] and abs(e_z) < DEPTH_TOL:
            log.info(f'converged after {i} step(s)')
            break
        if i == max_steps:
            log.warn(f'stopped after {max_steps} step(s), not converged')
            break
        growing = growing + 1 if prev_err is not None and e_px > prev_err + 0.5 else 0
        prev_err = e_px
        if growing >= 2:
            log.error('error grew twice in a row: stopping')
            break
        d_base = T_base_cam[:3, :3] @ d_cam
        n = np.linalg.norm(d_base)
        if n > STEP_CAP:
            d_base *= STEP_CAP / n
        target = tool + d_base
        if np.linalg.norm(target - planned_tool) > TOTAL_CAP:
            log.error(f'total correction would exceed {TOTAL_CAP * 1000:.0f} mm from the plan '
                      '(wrong hole?): stopping')
            break
        try:
            moveit.move_linear(target, q, STEP_VELOCITY, STEP_VELOCITY)
        except MotionError as e:
            log.error(f'step failed: {e}')
            break
    tool = pc.tf_matrix(buffer, pc.BASE, 'tool_frame')[:3, 3]
    corr = tool - planned_tool
    log.info(f'final tool_frame ({tool[0]:.4f}, {tool[1]:.4f}, {tool[2]:.4f}) m; correction vs the geometric '
             f'prior {np.round(corr * 1000, 1)} mm ({np.linalg.norm(corr) * 1000:.1f} mm)')
    plan['servoed'] = {'tool': tool.tolist(), 'correction_mm': (corr * 1000).tolist(), 's_star': list(s_star),
                       'history': history, 'time': time.time()}
    json.dump(plan, open(pc.PLAN_FILE, 'w'), indent=2)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['detect', 'servo'])
    ap.add_argument('--gain', type=float, default=0.7)
    ap.add_argument('--max-steps', type=int, default=8)
    args = ap.parse_args()
    rclpy.init()
    node = Node('ibvs_preinsert')
    buffer = Buffer()
    TransformListener(buffer, node)
    frames = Frames(node)
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()
    code = 1
    try:
        code = run(node, buffer, frames, args.step, args.gain, args.max_steps)
    except Exception as e:
        node.get_logger().error(f'{args.step} failed: {e}')
    finally:
        ex.shutdown(timeout_sec=2.0)
        spinner.join(2.0)
        node.destroy_node()
        rclpy.try_shutdown()
    return code


if __name__ == '__main__':
    sys.exit(main())
