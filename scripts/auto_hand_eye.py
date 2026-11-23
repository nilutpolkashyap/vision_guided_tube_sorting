#!/usr/bin/env python3
"""Automatic eye-in-hand calibration (end_effector_link -> camera_link) for the wrist D405.

Same method as the manual tool (rbe_vbm_test/tools/hand_eye_calibration.py: one fixed ArUco,
cv2.calibrateHandEye), but the arm moves itself through the views. Run it whenever the camera
mount may have moved.

STANDALONE (nothing else running; it starts and stops everything itself):

    python3 auto_hand_eye.py                 # launch arm + MoveIt + RViz + camera, calibrate, ask to adopt
    python3 auto_hand_eye.py --robot-ip 192.168.1.10 --no-rviz
    python3 auto_hand_eye.py --use-running   # use a stack that is already up instead of launching one
    python3 auto_hand_eye.py --bot bot3      # calibrate Bot 3: adopting writes config/hand_eye_setups/bot3.yaml

  1. launches kinova_gen3_lite_bringup/launch/stack.launch.py (driver, MoveIt, RViz, RealSense,
     hand-eye TF of the bot: hand_eye_setups/<bot>.yaml if it exists, else config/hand_eye.yaml;
     only a starting guess); its output goes to the run's stack log;
  2. waits for MoveIt, camera frames and TF; if the marker is not in view, offers to move to the last
     calibration's start pose, otherwise waits while you move the arm (RViz or joystick);
  3. plans the views (no motion), asks before moving, collects, solves;
  4. shows the quality and asks whether to adopt: adopting writes hand_eye_setups/<bot>.yaml with
     --bot (stack.launch.py bot:=<bot> reads it), else config/hand_eye.yaml (the default); the
     previous file is kept next to it as <name>.prev_<date>.yaml;
  5. shuts the whole stack down (also on Ctrl-C or an error).
  Everything is logged to scripts/hand_eye_samples/logs/<date>_run.log (+ _stack.log).

Single steps (for debugging, with a stack already running):

    python3 auto_hand_eye.py poses      # NO motion: plan ~18 views around the marker, IK-check them
    python3 auto_hand_eye.py collect    # move through the views (10 % speed), record samples
    python3 auto_hand_eye.py collect --resume   # after an interruption: continue the latest collection
    python3 auto_hand_eye.py solve      # NO motion: solve, reject outliers, compare with the live TF

Before `poses`: put a FLAT marker on the table (default id 0, DICT_4X4_50, 100 mm: measure the
black square with a ruler and pass --length), with no other marker of that id in view (the rack
carries id 0 too: cover it or use another id). Jog the arm so the camera sees the marker from about
30 cm, roughly from above. Nothing else is needed: the current (possibly wrong) calibration only
has to be good enough to aim the camera at the marker (a mount bumped by ~15 deg still works).

Views: camera looking at the marker centre from 0.26 / 0.34 m, tilted 15-35 deg from the marker
normal at spread azimuths, rolled -30..+30 deg about its axis (rotation variety is what the solver
needs). Each sample = TF base_link <- end_effector_link (arm standing still) + marker pose in the
optical frame from the median of 5 fresh frames (rejected if the frames disagree by > 1 mm / 0.3
deg, the reprojection error is > 1 px or the marker touches the image border).

`solve` runs Tsai, Park, Horaud, Andreff and Daniilidis, keeps the one with the smallest spread of
the marker position in base_link, drops outlier samples (at most 20 %), and reports:
  * consistency: where each sample puts the marker in base_link (mean / max mm, rotation deg);
  * the difference to the calibration currently published on TF;
  * the static_transform_publisher command, also written to hand_eye_result.txt.
It does not change the launch file or the running TF: you decide whether to adopt the result.
Good result: mean < 2-3 mm, max < 5 mm, with >= 12 samples.
"""
import argparse
import datetime
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hole_finder as hf  # noqa: E402
import pregrasp_check as pc  # noqa: E402
from tube_insertion_baseline.moveit_client import MotionError, MoveItClient  # noqa: E402

EE = 'end_effector_link'
CAMERA_LINK = 'camera_link'
OPTICAL = 'camera_color_optical_frame'
POSES_FILE = os.path.join(HERE, 'hand_eye_poses.json')
SAMPLES_DIR = os.path.join(HERE, 'hand_eye_samples')
RESULT_FILE = os.path.join(HERE, 'hand_eye_result.txt')
LOG_DIR = os.path.join(SAMPLES_DIR, 'logs')
BRINGUP = os.path.normpath(os.path.join(HERE, '..', 'kinova_gen3_lite_bringup'))
LAUNCH_FILE = os.path.join(BRINGUP, 'launch', 'stack.launch.py')
HAND_EYE_YAML = os.path.join(BRINGUP, 'config', 'hand_eye.yaml')
SETUPS_DIR = os.path.join(BRINGUP, 'config', 'hand_eye_setups')


def calibration_file(bot):
    """The calibration file of ``bot`` (hand_eye_setups/<bot>.yaml), or the default hand_eye.yaml."""
    return os.path.join(SETUPS_DIR, f'{bot}.yaml') if bot else HAND_EYE_YAML
GOOD = {'samples': 8, 'mean_mm': 5.0, 'max_mm': 10.0}   # adopt only above this quality

DISTANCES = (0.26, 0.34)            # m, camera to marker centre
TILTS = (15.0, 25.0, 35.0)          # deg from the marker normal
ROLLS = (-30.0, 0.0, 30.0)          # deg about the viewing axis
N_AZIMUTHS = 6
MIN_CAMERA_HEIGHT = 0.12            # m above the marker plane
VELOCITY = 0.1
SETTLE = 1.5                        # s still before using frames
FRAMES = 5
MAX_FRAME_SPREAD = (0.001, 0.3)     # m, deg between frames of one sample
MAX_REPROJ = 1.0                    # px
BORDER = 8                          # px the marker must keep from the image edge
METHODS = {'tsai': cv2.CALIB_HAND_EYE_TSAI, 'park': cv2.CALIB_HAND_EYE_PARK,
           'horaud': cv2.CALIB_HAND_EYE_HORAUD, 'andreff': cv2.CALIB_HAND_EYE_ANDREFF,
           'daniilidis': cv2.CALIB_HAND_EYE_DANIILIDIS}


class Log:
    """Node logger that also appends to the run log (Log.file) when one is set."""
    file = None

    def __init__(self, node):
        self.logger = node.get_logger()

    def _write(self, level, msg):
        if Log.file:
            with open(Log.file, 'a') as f:
                f.write(f'{datetime.datetime.now():%H:%M:%S} {level} {msg}\n')

    def info(self, msg):
        self.logger.info(msg)
        self._write('INFO ', msg)

    def warn(self, msg):
        self.logger.warn(msg)
        self._write('WARN ', msg)

    def error(self, msg):
        self.logger.error(msg)
        self._write('ERROR', msg)


# ---------------------------------------------------------------- maths
def rot_deg(R):
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))


def axis_angle(axis, deg):
    return cv2.Rodrigues(np.asarray(axis, float) / np.linalg.norm(axis) * math.radians(deg))[0]


def quaternion(R):
    """(x, y, z, w) of a rotation matrix."""
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([x, y, z, w])


def average_pose(Ts):
    """Mean position, rotation = projection of the mean matrix onto SO(3)."""
    U, _, Vt = np.linalg.svd(np.mean([T[:3, :3] for T in Ts], axis=0))
    T = np.eye(4)
    T[:3, :3] = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    T[:3, 3] = np.median([T[:3, 3] for T in Ts], axis=0)
    return T


# ---------------------------------------------------------------- camera / marker
class Camera:
    def __init__(self, node):
        self.lock = threading.Lock()
        self.K = None
        self.D = np.zeros(5)
        self.frames = []                    # [(arrival time, rgb)]
        node.create_subscription(CameraInfo, hf.INFO_TOPIC, self.on_info, qos_profile_sensor_data)
        node.create_subscription(Image, hf.COLOR_TOPIC, self.on_color, qos_profile_sensor_data)

    def on_info(self, msg):
        self.K = np.array(msg.k).reshape(3, 3)
        if len(msg.d):
            self.D = np.array(msg.d, float)

    def on_color(self, msg):
        with self.lock:
            self.frames = (self.frames + [(time.monotonic(), hf.image_to_numpy(msg))])[-FRAMES:]

    def after(self, t0, n=FRAMES, timeout=20.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                fresh = [f[1] for f in self.frames if f[0] > t0]
            if len(fresh) >= n and self.K is not None:
                return fresh[-n:]
            time.sleep(0.05)
        raise RuntimeError('no fresh camera frames (is the RealSense streaming?)')


def detect(rgb, K, D, marker_id, length, dictionary):
    """T optical <- marker, or (None, reason). Marker frame: OpenCV convention, z out of the face."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    corners, ids, _ = cv2.aruco.detectMarkers(grey, cv2.aruco.getPredefinedDictionary(dictionary),
                                              parameters=cv2.aruco.DetectorParameters_create())
    if ids is None or marker_id not in ids.ravel():
        return None, 'marker not found'
    if list(ids.ravel()).count(marker_id) > 1:
        return None, f'{list(ids.ravel()).count(marker_id)} markers with id {marker_id} in view'
    pts = corners[list(ids.ravel()).index(marker_id)].reshape(4, 1, 2).astype(np.float32)
    pts = cv2.cornerSubPix(grey, pts, (5, 5), (-1, -1),
                           (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)).reshape(4, 2)
    h, w = grey.shape
    if pts.min() < BORDER or pts[:, 0].max() > w - BORDER or pts[:, 1].max() > h - BORDER:
        return None, 'marker at the image border'
    s = length / 2
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)
    _, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, pts.astype(float), K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    i = int(np.argmin(np.ravel(errs)))
    if float(np.ravel(errs)[i]) > MAX_REPROJ:
        return None, f'reprojection {float(np.ravel(errs)[i]):.2f} px'
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvecs[i])[0]
    T[:3, 3] = np.ravel(tvecs[i])
    return T, f'{float(np.ravel(errs)[i]):.2f} px'


def measure(cam, args, t0):
    """Median marker pose over FRAMES fresh frames, or (None, reason)."""
    Ts = []
    for rgb in cam.after(t0):
        T, why = detect(rgb, cam.K, cam.D, args.marker_id, args.length, args.dictionary)
        if T is None:
            return None, why
        Ts.append(T)
    T = average_pose(Ts)
    dp = max(np.linalg.norm(X[:3, 3] - T[:3, 3]) for X in Ts)
    dr = max(rot_deg(T[:3, :3].T @ X[:3, :3]) for X in Ts)
    if dp > MAX_FRAME_SPREAD[0] or dr > MAX_FRAME_SPREAD[1]:
        return None, f'frames disagree ({dp * 1000:.1f} mm, {dr:.2f} deg)'
    return T, f'{np.linalg.norm(T[:3, 3]) * 100:.0f} cm, frames within {dp * 1000:.1f} mm / {dr:.2f} deg'


# ---------------------------------------------------------------- steps
def view_poses(T_base_marker, T_base_opt_now):
    """Desired optical-frame poses (base_link) looking at the marker centre, sorted by azimuth."""
    c, n = T_base_marker[:3, 3], T_base_marker[:3, 2]
    if np.dot(n, T_base_opt_now[:3, 3] - c) < 0:
        n = -n                                           # normal towards the camera side
    a = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    x_ref = T_base_opt_now[:3, 0]                        # keep the current image "up" as roll 0
    poses = []
    for k, (d, tilt) in enumerate([(d, t) for d in DISTANCES for t in TILTS]):
        for j in range(N_AZIMUTHS // 2):                 # 3 azimuths per (distance, tilt), staggered
            az = math.radians((j * 360.0 / (N_AZIMUTHS // 2)) + k * 40.0)
            roll = ROLLS[(j + k) % len(ROLLS)]
            t = math.radians(tilt)
            p = c + d * (math.cos(t) * n + math.sin(t) * (math.cos(az) * a + math.sin(az) * b))
            z = (c - p) / np.linalg.norm(c - p)
            x = x_ref - np.dot(x_ref, z) * z
            x = axis_angle(z, roll) @ (x / np.linalg.norm(x))
            T = np.eye(4)
            T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
            T[:3, 3] = p
            if np.dot(p - c, n) >= MIN_CAMERA_HEIGHT:
                poses.append((math.degrees(az) % 360, d, tilt, roll, T))
    return sorted(poses, key=lambda q: q[0])


def step_poses(node, buffer, cam, args):
    T_base_opt = pc.tf_matrix(buffer, pc.BASE, OPTICAL)
    T_m, why = measure(cam, args, time.monotonic())
    if T_m is None:
        raise RuntimeError(f'cannot see the calibration marker from here: {why}')
    T_base_marker = T_base_opt @ T_m
    T_opt_ee = np.linalg.inv(pc.tf_matrix(buffer, EE, OPTICAL))
    moveit = MoveItClient(node, tip_link=EE, frame=pc.BASE)
    moveit.wait_for_servers(30.0)
    pc.add_table(moveit)
    start = moveit.current_joints()
    near, out = start, []
    for az, d, tilt, roll, T_opt in view_poses(T_base_marker, T_base_opt):
        T_ee = T_opt @ T_opt_ee
        try:
            q = moveit.best_ik(T_ee[:3, 3], quaternion(T_ee[:3, :3]), near=near)
        except MotionError:
            Log(node).info(f'  az {az:5.1f} d {d:.2f} tilt {tilt:4.1f} roll {roll:+5.1f}: no IK, skipped')
            continue
        near = q
        out.append({'azimuth': az, 'distance': d, 'tilt': tilt, 'roll': roll, 'joints': q,
                    'ee': T_ee.tolist()})
        Log(node).info(f'  az {az:5.1f} d {d:.2f} tilt {tilt:4.1f} roll {roll:+5.1f}: ok')
    with open(POSES_FILE, 'w') as f:
        json.dump({'time': time.time(), 'start_joints': start, 'marker_in_base': T_base_marker.tolist(),
                   'marker': {'id': args.marker_id, 'length': args.length}, 'views': out}, f, indent=1)
    Log(node).info(f'{len(out)} reachable views -> {POSES_FILE} (nothing moved). Marker in base_link '
                   f'at {np.round(T_base_marker[:3, 3], 3)} m')
    return len(out)


def step_collect(node, buffer, cam, args):
    with open(POSES_FILE) as f:
        plan = json.load(f)
    if plan['marker'] != {'id': args.marker_id, 'length': args.length}:
        raise RuntimeError(f'poses were planned for marker {plan["marker"]}; pass the same --marker-id/--length')
    moveit = MoveItClient(node, tip_link=EE, frame=pc.BASE)
    moveit.wait_for_servers(30.0)
    pc.add_table(moveit)
    log = Log(node)
    samples, done = [], set()
    if args.resume:                                   # continue the latest collection
        out_dir = os.path.join(SAMPLES_DIR, sorted(d for d in os.listdir(SAMPLES_DIR) if d != 'logs')[-1])
        with open(os.path.join(out_dir, 'samples.json')) as f:
            samples = json.load(f)['samples']
        done = {s['index'] for s in samples}
        log.info(f'resuming {out_dir}: {len(samples)} samples, views {sorted(done)} done')
    else:
        out_dir = os.path.join(SAMPLES_DIR, datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
        os.makedirs(out_dir, exist_ok=True)
    for i, v in enumerate(plan['views']):
        if i in done:
            continue
        try:
            moveit.move_to_joints(v['joints'], VELOCITY, VELOCITY)
        except MotionError as e:
            log.warn(f'[{i + 1}/{len(plan["views"])}] move failed ({e}); skipped')
            continue
        try:
            T_m, why = measure(cam, args, time.monotonic() + SETTLE)
        except RuntimeError as e:                     # camera lost (USB dropout): stop, keep what we have
            raise RuntimeError(f'{e} at view {i + 1}; arm left there. {len(samples)} samples kept in '
                               f'{out_dir}. Restart the camera, then: collect --resume') from None
        if T_m is None:
            log.warn(f'[{i + 1}/{len(plan["views"])}] {why}; skipped')
            continue
        T_base_ee = pc.tf_matrix(buffer, pc.BASE, EE)
        samples.append({'index': i, 'base_ee': T_base_ee.tolist(), 'opt_marker': T_m.tolist(), 'joints': moveit.current_joints(),
                        'view': {k: v[k] for k in ('azimuth', 'distance', 'tilt', 'roll')}})
        cv2.imwrite(os.path.join(out_dir, f'{i:02d}.png'), cv2.cvtColor(cam.after(0, 1)[0], cv2.COLOR_RGB2BGR))
        with open(os.path.join(out_dir, 'samples.json'), 'w') as f:      # written after each sample
            json.dump({'marker': plan['marker'], 'K': cam.K.tolist(),
                       'camlink_optical': pc.tf_matrix(buffer, CAMERA_LINK, OPTICAL).tolist(),
                       'samples': samples}, f, indent=1)
        log.info(f'[{i + 1}/{len(plan["views"])}] sample {len(samples)}: {why}')
    log.info('back to the start pose')
    moveit.move_to_joints(plan['start_joints'], VELOCITY, VELOCITY)
    log.info(f'{len(samples)} samples -> {out_dir}/samples.json')
    return os.path.join(out_dir, 'samples.json')


def solve_once(A, B, method):
    R, t = cv2.calibrateHandEye([T[:3, :3] for T in A], [T[:3, 3] for T in A],
                                [T[:3, :3] for T in B], [T[:3, 3] for T in B], method=method)
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = R, np.ravel(t)
    M = [a @ X @ b for a, b in zip(A, B)]                # marker in base_link, per sample
    m = average_pose(M)
    pos = np.array([np.linalg.norm(T[:3, 3] - m[:3, 3]) for T in M])
    rot = np.array([rot_deg(m[:3, :3].T @ T[:3, :3]) for T in M])
    return X, pos, rot


def step_solve(node, buffer, args):
    path = args.samples or os.path.join(SAMPLES_DIR, sorted(d for d in os.listdir(SAMPLES_DIR) if d != 'logs')[-1],
                                        'samples.json')
    with open(path) as f:
        data = json.load(f)
    A = [np.array(s['base_ee']) for s in data['samples']]
    B = [np.array(s['opt_marker']) for s in data['samples']]
    keep = list(range(len(A)))
    if len(keep) < 6:
        raise RuntimeError(f'only {len(keep)} samples in {path}; need >= 6 (12+ recommended)')
    log = Log(node)
    while True:
        results = {}
        for name, method in METHODS.items():
            try:
                results[name] = solve_once([A[i] for i in keep], [B[i] for i in keep], method)
            except cv2.error:
                pass
        best = min(results, key=lambda k: results[k][1].mean())
        X, pos, rot = results[best]
        worst = int(np.argmax(pos))
        if (pos[worst] > max(3 * np.median(pos), 0.003) and len(keep) - 1 >= max(6, 0.8 * len(A))):
            log.info(f'dropping sample {keep[worst]} ({pos[worst] * 1000:.1f} mm off)')
            keep.pop(worst)
            continue
        break
    for name, (_, p, r) in sorted(results.items(), key=lambda kv: kv[1][1].mean()):
        log.info(f'  {name:10s} marker spread mean {p.mean() * 1000:5.2f} mm, max {p.max() * 1000:5.2f} mm, '
                 f'rotation mean {r.mean():.2f} deg')
    T_ee_link = X @ np.linalg.inv(np.array(data['camlink_optical']))
    x, y, z = T_ee_link[:3, 3]
    qx, qy, qz, qw = quaternion(T_ee_link[:3, :3])
    cmd = (f'ros2 run tf2_ros static_transform_publisher --x {x:.5f} --y {y:.5f} --z {z:.5f} '
           f'--qx {qx:.6f} --qy {qy:.6f} --qz {qz:.6f} --qw {qw:.6f} '
           f'--frame-id {EE} --child-frame-id {CAMERA_LINK}')
    summary = (f'{best}, {len(keep)}/{len(A)} samples, marker spread mean {pos.mean() * 1000:.2f} mm, '
               f'max {pos.max() * 1000:.2f} mm, rotation mean {rot.mean():.2f} deg')
    try:
        live = pc.tf_matrix(buffer, EE, CAMERA_LINK, timeout=3.0)
        d = np.linalg.inv(live) @ T_ee_link
        summary += (f'; vs the live TF: {np.linalg.norm(T_ee_link[:3, 3] - live[:3, 3]) * 1000:.1f} mm, '
                    f'{rot_deg(d[:3, :3]):.2f} deg')
    except RuntimeError:
        summary += '; no live TF to compare'
    with open(RESULT_FILE, 'w') as f:
        f.write(f'# {datetime.datetime.now():%Y-%m-%d %H:%M} from {path}\n# {summary}\n{cmd}\n')
    log.info(f'RESULT ({summary}):\n{cmd}\n-> {RESULT_FILE}')
    good = (len(keep) >= GOOD['samples'] and pos.mean() * 1000 < GOOD['mean_mm']
            and pos.max() * 1000 < GOOD['max_mm'])
    return {'x': float(x), 'y': float(y), 'z': float(z), 'qx': float(qx), 'qy': float(qy), 'qz': float(qz),
            'qw': float(qw), 'method': best, 'samples': len(keep), 'collected': len(A),
            'spread_mean_mm': round(float(pos.mean() * 1000), 2), 'spread_max_mm': round(float(pos.max() * 1000), 2),
            'rotation_spread_deg': round(float(rot.mean()), 2), 'source': os.path.relpath(path, HERE),
            'summary': summary, 'good': bool(good)}


# ---------------------------------------------------------------- standalone run
def stack_processes():
    """Running move_group / RealSense driver processes (a stack that is already up)."""
    found = []
    for pid in filter(str.isdigit, os.listdir('/proc')):
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                exe = os.path.basename(f.read().split(b'\0')[0].decode(errors='ignore'))
        except OSError:
            continue
        if exe in ('move_group', 'realsense2_camera_node'):
            found.append(f'{exe} (pid {pid})')
    return found


class Stack:
    """`ros2 launch stack.launch.py` in its own process group, stopped as a whole."""

    def __init__(self, robot_ip, rviz, log_path, camera_profile, bot=''):
        self.log = open(log_path, 'a')
        extra = [f'bot:={bot}'] if bot and os.path.exists(calibration_file(bot)) else []
        self.proc = subprocess.Popen(['ros2', 'launch', LAUNCH_FILE, f'robot_ip:={robot_ip}',
                                      f'launch_rviz:={"true" if rviz else "false"}',
                                      f'camera_profile:={camera_profile}'] + extra,
                                     stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        self.pgid = os.getpgid(self.proc.pid)

    def alive(self):
        try:
            os.killpg(self.pgid, 0)
            return True
        except ProcessLookupError:
            return False

    def stop(self):
        """SIGINT (clean launch shutdown), then SIGTERM, then SIGKILL for anything left in the group."""
        for sig, wait in ((signal.SIGINT, 25.0), (signal.SIGTERM, 8.0), (signal.SIGKILL, 3.0)):
            if not self.alive():
                break
            try:
                os.killpg(self.pgid, sig)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + wait
            while time.monotonic() < deadline and self.alive():
                self.proc.poll()
                time.sleep(0.2)
        self.proc.poll()
        self.log.close()
        return not self.alive()


def ask(question, yes):
    if yes:
        print(f'{question} -> yes (--yes)')
        return True
    try:
        return input(f'\n>>> {question} [y/N] ').strip().lower() in ('y', 'yes')
    except EOFError:
        return False


def wait_for_marker(node, cam, moveit, args, log):
    T, why = measure(cam, args, time.monotonic())
    if T is not None:
        log.info(f'marker in view ({why})')
        return
    log.info(f'marker not in view ({why})')
    last = None
    if os.path.exists(POSES_FILE):
        with open(POSES_FILE) as f:
            last = json.load(f).get('start_joints')
    if last and ask('Move to the start pose of the last calibration (free move, 10 % speed)?', args.yes):
        moveit.move_to_joints(last, VELOCITY, VELOCITY)
        T, why = measure(cam, args, time.monotonic() + SETTLE)
        if T is not None:
            log.info(f'marker in view ({why})')
            return
        log.info(f'still not in view ({why})')
    log.info('Move the arm (RViz MotionPlanning or the Kinova joystick) so the camera sees the marker flat on '
             'the table from about 30 cm, roughly from above. Waiting (Ctrl-C to stop) ...')
    shown = 0.0
    while True:
        T, why = measure(cam, args, time.monotonic() + 0.5)
        if T is not None:
            log.info(f'marker in view ({why}); continuing in 3 s, keep the arm still')
            time.sleep(3.0)
            T, why = measure(cam, args, time.monotonic() + 0.5)
            if T is not None:
                return
        if time.monotonic() - shown > 10.0:
            log.info(f'  waiting for the marker: {why}')
            shown = time.monotonic()


def adopt(result, log, bot=''):
    """Write the bot's calibration file (keeping the old one next to it as <name>.prev_<date>.yaml)."""
    stamp = datetime.datetime.now()
    path = calibration_file(bot)
    if os.path.exists(path):
        backup = path[:-5] + f'.prev_{stamp:%Y%m%d_%H%M%S}.yaml'
        shutil.copy2(path, backup)
        log.info(f'previous calibration kept as {backup}')
    who = f'{bot.upper()}: ' if bot else 'DEFAULT calibration: '
    use = f'stack.launch.py bot:={bot}' if bot else 'bringup.launch.py / stack.launch.py without bot:='
    lines = [f'# {who}hand-eye calibration end_effector_link -> camera_link (wrist camera). Use: {use}',
             '# Written by scripts/auto_hand_eye.py (previous versions: <name>.prev_<date>.yaml next to this file).',
             f'parent: {EE}', f'child: {CAMERA_LINK}']
    lines += [f'{k}: {result[k]:.5f}' for k in ('x', 'y', 'z')]
    lines += [f'{k}: {result[k]:.6f}' for k in ('qx', 'qy', 'qz', 'qw')]
    lines += ['# provenance', f"date: '{stamp:%Y-%m-%d %H:%M}'"]
    lines += [f'{k}: {result[k]}' for k in ('method', 'samples', 'collected', 'spread_mean_mm', 'spread_max_mm',
                                             'rotation_spread_deg', 'source')]
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    log.info(f'ADOPTED -> {path}')


def run(args):
    os.makedirs(LOG_DIR, exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    Log.file = os.path.join(LOG_DIR, f'{stamp}_run.log')
    stack = None
    if not args.use_running:
        running = stack_processes()
        if running:
            print(f'A robot/camera stack is already running: {", ".join(running)}.\n'
                  'Stop it first (this script launches its own), or pass --use-running.')
            return 1
        stack = Stack(args.robot_ip, not args.no_rviz, os.path.join(LOG_DIR, f'{stamp}_stack.log'),
                      args.camera_profile, args.bot)
    rclpy.init()
    node = Node('auto_hand_eye')
    log = Log(node)
    buffer = Buffer()
    TransformListener(buffer, node)
    cam = Camera(node)
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()
    code = 0
    try:
        current = calibration_file(args.bot) if os.path.exists(calibration_file(args.bot)) else HAND_EYE_YAML
        if args.bot and current == HAND_EYE_YAML:
            log.info(f'{args.bot}: no calibration yet ({calibration_file(args.bot)}); starting from the default')
        with open(current) as f:
            log.info(f'calibration in use: {" ".join(l for l in f.read().splitlines() if l[:2] in ("x:", "y:", "z:"))} '
                     f'({current})')
        if stack:
            log.info(f'launched the stack (pid {stack.proc.pid}), output -> {stack.log.name}')
        log.info('waiting for MoveIt ...')
        moveit = MoveItClient(node, tip_link=EE, frame=pc.BASE)
        moveit.wait_for_servers(180.0)
        log.info('waiting for camera frames ...')
        cam.after(time.monotonic(), 1, timeout=90.0)
        pc.tf_matrix(buffer, pc.BASE, OPTICAL, timeout=30.0)
        log.info('stack ready')
        wait_for_marker(node, cam, moveit, args, log)
        n = step_poses(node, buffer, cam, args)
        if n < 6:
            raise RuntimeError(f'only {n} reachable views; start from a pose closer above the marker')
        if not ask(f'Move through {n} views at 10 % speed (about {n * 25 // 60 + 1} min)? Hand on the e-stop.',
                   args.yes):
            log.info('stopped before any motion')
            return 0
        args.resume, args.samples = False, None
        args.samples = step_collect(node, buffer, cam, args)
        result = step_solve(node, buffer, args)
        if result['good']:
            log.info(f'quality OK (>= {GOOD["samples"]} samples, mean < {GOOD["mean_mm"]} mm, '
                     f'max < {GOOD["max_mm"]} mm)')
            target = os.path.relpath(calibration_file(args.bot), BRINGUP)
            if args.adopt or ask(f'Adopt this calibration (write {target})?', False):
                adopt(result, log, args.bot)
                if args.use_running:
                    log.warn('the running stack still publishes the old transform: restart it to use the new one')
            else:
                log.info(f'not adopted; result kept in {RESULT_FILE}')
        else:
            log.warn(f'quality NOT good enough to adopt automatically ({result["summary"]}). Result kept in '
                     f'{RESULT_FILE}; check the marker (flat, size) and the samples, then rerun.')
    except KeyboardInterrupt:
        log.warn('interrupted (Ctrl-C)')
        code = 130
    except Exception as e:
        log.error(f'calibration failed: {e}')
        code = 1
    finally:
        ex.shutdown(timeout_sec=2.0)
        spinner.join(2.0)
        node.destroy_node()
        rclpy.try_shutdown()
        if stack:
            print('shutting down the stack ...')
            ok = stack.stop()
            msg = 'stack stopped' if ok else f'some processes of group {stack.pgid} did not stop'
            print(msg)
            if Log.file:
                with open(Log.file, 'a') as f:
                    f.write(f'{datetime.datetime.now():%H:%M:%S} INFO  {msg}\n')
        print(f'log: {Log.file}')
    return code


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', nargs='?', default='run', choices=['run', 'poses', 'collect', 'solve'],
                    help='run (default): standalone; the others are single steps on a running stack')
    ap.add_argument('--marker-id', type=int, default=0)
    ap.add_argument('--length', type=float, default=0.100, help='black square side, m (measure it)')
    ap.add_argument('--dictionary', type=int, default=cv2.aruco.DICT_4X4_50)
    ap.add_argument('--resume', action='store_true', help='collect: continue the latest collection')
    ap.add_argument('--samples', help='solve: a samples.json (default: the latest collection)')
    ap.add_argument('--robot-ip', default='192.168.1.10', help='run: Kinova IP')
    ap.add_argument('--bot', default='', help='run: bot being calibrated (bot1, bot2, bot3 ...): its file in hand_eye_setups/')
    ap.add_argument('--no-rviz', action='store_true', help='run: launch without RViz')
    ap.add_argument('--camera-profile', default='1280,720,30', help='run: D405 "width,height,fps" (848,480,30 on USB 2)')
    ap.add_argument('--use-running', action='store_true', help='run: use the stack that is already up')
    ap.add_argument('--yes', action='store_true', help='run: answer yes to the motion prompts')
    ap.add_argument('--adopt', action='store_true', help='run: adopt the result without asking (if good)')
    args = ap.parse_args()
    if args.step == 'run':
        return run(args)
    rclpy.init()
    node = Node('auto_hand_eye')
    buffer = Buffer()
    TransformListener(buffer, node)
    cam = Camera(node)
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()
    code = 0
    try:
        if args.step == 'poses':
            step_poses(node, buffer, cam, args)
        elif args.step == 'collect':
            step_collect(node, buffer, cam, args)
        else:
            step_solve(node, buffer, args)
    except Exception as e:
        node.get_logger().error(f'{args.step} failed: {e}')
        code = 1
    finally:
        ex.shutdown(timeout_sec=2.0)
        spinner.join(2.0)
        node.destroy_node()
        rclpy.try_shutdown()
    return code


if __name__ == '__main__':
    sys.exit(main())
