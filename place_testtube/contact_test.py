#!/usr/bin/env python3
"""Test the contact guard: go slowly straight down until the held tube touches what is below it.

Uses the same guard as square_to_go.py (helpers/contact_guard.py): on contact the arm is stopped,
backs off 5 mm, and a red [CONTACT] error is logged. Then it returns to the start pose.

Safety limit: the descent never takes the FINGER TIPS lower than --clearance above the surface the
camera measures under the gripper, so only the tube (sticking out below the fingers) can touch.

Needs running: robot launch + camera launch. Close square_to_go.py first (only one arm script).

    python3 contact_test.py --dry-run        # measure + plan only, the arm does NOT move
    python3 contact_test.py                  # do it (speed 5 %)
    python3 contact_test.py --speed 0.03 --contact-force 2.5
"""
import argparse
import fcntl
import os
import sys
import threading
import time

import numpy as np
import rclpy
from cv_bridge import CvBridge
from moveit_msgs.srv import GetCartesianPath
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

from helpers.contact_guard import ContactGuard, describe
from helpers.geometry import transform_to_matrix
from helpers.robot_motion import ArmMover, list_to_pose

FINGER_LENGTH = 0.130
BACKOFF_M = 0.005
LOCK = os.path.join(os.environ.get('XDG_RUNTIME_DIR', '/tmp'), 'square_to_go.lock')   # shared with square_to_go


def surface_below(node, buf, ee_xy, tip_z, radius=0.03, timeout=10.0):
    """Height (base_link) of the surface under the gripper, from one aligned depth frame."""
    d, br = {}, CvBridge()
    s1 = node.create_subscription(Image, '/camera/camera/aligned_depth_to_color/image_raw', lambda m: d.__setitem__('dep', m), 2)
    s2 = node.create_subscription(CameraInfo, '/camera/camera/color/camera_info', lambda m: d.__setitem__('info', m), 2)
    t0 = time.time()
    while len(d) < 2 and time.time() - t0 < timeout:
        time.sleep(0.05)
    node.destroy_subscription(s1)
    node.destroy_subscription(s2)
    if len(d) < 2:
        raise RuntimeError('no camera frames - is the camera launch running?')
    dep = br.imgmsg_to_cv2(d['dep']).astype(float) / 1000.0
    K = np.array(d['info'].k).reshape(3, 3)
    T = transform_to_matrix(buf.lookup_transform('base_link', d['dep'].header.frame_id, Time(),
                                                 timeout=Duration(seconds=2.0)).transform)
    v, u = np.nonzero(dep > 0)
    z = dep[v, u]
    P = (T[:3, :3] @ np.c_[(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z].T).T + T[:3, 3]
    near = (np.hypot(P[:, 0] - ee_xy[0], P[:, 1] - ee_xy[1]) < radius) & (P[:, 2] < tip_z - 0.02)
    if near.sum() < 50:
        raise RuntimeError('cannot see the surface under the gripper (too few depth points); use --surface-z')
    return float(np.percentile(P[near, 2], 10)), int(near.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dry-run', action='store_true', help='measure and plan only, do not move')
    ap.add_argument('--speed', type=float, default=0.05, help='velocity scaling for the descent (0-1)')
    ap.add_argument('--clearance', type=float, default=0.01, help='finger tips never closer than this to the surface (m)')
    ap.add_argument('--surface-z', type=float, default=None, help='surface height (base_link) instead of measuring it')
    ap.add_argument('--contact-force', type=float, default=3.0, help='stop above this force at the finger tips (N, default 3)')
    ap.add_argument('--stay', action='store_true', help='do not return to the start pose afterwards')
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    lock = open(LOCK, 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print('square_to_go.py (or another arm script) is running - close it first (q).')
        return 1
    own_guard = open(os.path.join(os.environ.get('XDG_RUNTIME_DIR', '/tmp'), 'own_contact_guard.lock'), 'w')
    fcntl.flock(own_guard, fcntl.LOCK_EX)     # tells contact_monitor.py not to back off a second time

    rclpy.init()
    node = rclpy.create_node('contact_test')
    log = node.get_logger()
    buf = Buffer()
    TransformListener(buf, node)
    mover = ArmMover(node, speed=args.speed, motion='cartesian', cartesian_fallback=False)
    guard = ContactGuard(node, force=args.contact_force, direction='up', on_trip=lambda i: log.error(
        f"[CONTACT] {describe(i)} - STOPPING the arm. Joint torque changes: {i['devs']} Nm"))
    mover.abort_check = lambda: guard.tripped
    cart = node.create_client(GetCartesianPath, 'compute_cartesian_path')
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()
    code = 0
    try:
        if not mover.wait_until_ready(timeout=20.0):
            return 1
        t0 = time.time()
        while not guard.ready() and time.time() - t0 < 20.0:
            time.sleep(0.1)
        if not guard.ready():
            log.error('contact guard not ready (joint data not steady, cancel service or robot_description missing) - not moving')
            return 1
        if not guard.has_reference():
            log.warn('no /joint_trajectory_controller/controller_state: friction blanking off, '
                     'false trips at motion start are likely')
        guard.record = []

        tr = buf.lookup_transform('base_link', mover.ee_link, Time(), timeout=Duration(seconds=3.0)).transform
        p, q = tr.translation, tr.rotation
        start = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
        tip_z = p.z - FINGER_LENGTH
        if args.surface_z is None:
            surf, npts = surface_below(node, buf, (p.x, p.y), tip_z)
            log.info(f'surface under the gripper: z = {surf:.3f} m (camera, {npts} points)')
        else:
            surf = args.surface_z
        target_tip = surf + args.clearance
        descent = tip_z - target_tip
        log.info(f'gripper at ({p.x:.3f}, {p.y:.3f}, {p.z:.3f}); finger tips z {tip_z:.3f}; '
                 f'descend {descent * 100:.1f} cm at {args.speed:.0%} speed (finger tips stop {args.clearance * 100:.0f} cm '
                 f'above the surface if nothing is touched)')
        if not 0.005 < descent < 0.30:
            log.error(f'descent {descent * 100:.1f} cm is not sensible - not moving')
            return 1
        goal = list(start)
        goal[2] = p.z - descent

        req = GetCartesianPath.Request()
        req.header.frame_id, req.group_name, req.link_name = 'base_link', mover.group, mover.ee_link
        req.start_state.is_diff = True
        req.waypoints = [list_to_pose(goal)]
        req.max_step, req.avoid_collisions = 0.005, True
        fut = cart.call_async(req)
        t0 = time.time()
        while not fut.done() and time.time() - t0 < 10:
            time.sleep(0.01)
        frac = fut.result().fraction if fut.done() else 0.0
        log.info(f'straight-down plan: {frac:.0%} feasible')
        if frac < 0.999:
            log.error('straight line down is not fully feasible - not moving')
            return 1
        if args.dry_run:
            log.info('dry run: nothing moved')
            return 0

        log.warn('Moving down in 3 s - keep the e-stop at hand')
        time.sleep(3.0)
        guard.arm('descent')
        mover.move_cartesian(goal)
        peak_f, peak_j = guard.disarm()
        z_now = buf.lookup_transform('base_link', mover.ee_link, Time(), timeout=Duration(seconds=1.0)).transform.translation.z
        if guard.tripped:
            time.sleep(0.3)
            z_stop = buf.lookup_transform('base_link', mover.ee_link, Time(), timeout=Duration(seconds=1.0)).transform.translation.z
            up = list(start)
            up[2] = z_stop + BACKOFF_M
            ok = mover.move_cartesian(up)
            moved = p.z - z_stop
            where = (f'the tube tip was ~{(z_stop - FINGER_LENGTH - surf) * 100:.1f} cm below the finger tips '
                     f'if it touched the surface' if moved > 0.01 else
                     'the arm had barely moved - probably a FALSE trip, not the tube touching')
            log.error(f"[CONTACT] stopped after {moved * 100:.1f} cm of descent ({where}). "
                      + ('Backed off 5 mm up.' if ok else 'Back-off FAILED - check the robot!'))
            code = 2
        else:
            log.info(f'no contact: reached the end of the descent (z {z_now:.3f}); guard peak {peak_f:.1f} N '
                     f'(limit {args.contact_force:.1f} N)')
        if guard.record:
            out = os.path.expanduser(f'~/.ros/contact_test_{time.strftime("%Y%m%d_%H%M%S")}.npy')
            np.save(out, np.array(guard.record))
            log.info(f'torque trace saved: {out} (t, effort x6, q x6, force xyz, blanked x6, commanded dir x6)')
        guard.record = None
        if not args.stay:
            log.info('returning to the start pose')
            mover.move_cartesian(start)
    except (RuntimeError, TransformException) as e:
        log.error(str(e))
        code = 1
    except KeyboardInterrupt:
        guard.stop_arm()
        log.error('Ctrl+C - arm stopped')
        code = 1
    finally:
        guard.shutdown()
        ex.shutdown()
        spinner.join(timeout=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return code


if __name__ == '__main__':
    sys.exit(main())
