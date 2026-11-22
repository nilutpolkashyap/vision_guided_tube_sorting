#!/usr/bin/env python3
# Map where the arm can reach, using MoveIt's /compute_ik (pure computation: the arm does NOT move).
# Needs MoveIt running (ros2 launch launch/bringup_robot.launch.py).
#
#   python3 tools/reach_map.py                       # gripper pointing down, default grid
#   python3 tools/reach_map.py --z 0.05 0.15 0.25    # only these heights
#   python3 tools/reach_map.py --step 0.025          # finer grid (slower)
#   python3 tools/reach_map.py --quat qx qy qz qw    # another gripper orientation
#
# Prints a top-down map per height ('#' reachable, '.' not, 'B' robot base) and a suggested
# workspace box you can paste into config/views.yaml.

import argparse
import math
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from moveit_msgs.srv import GetPositionIK
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--z', nargs='+', type=float, default=[0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50])
    ap.add_argument('--step', type=float, default=0.05)
    ap.add_argument('--xmax', type=float, default=0.80)
    ap.add_argument('--ymax', type=float, default=0.60)
    ap.add_argument('--quat', nargs=4, type=float, default=[1.0, 0.0, 0.0, 0.0])
    ap.add_argument('--group', default='arm')
    ap.add_argument('--link', default='end_effector_link')
    ap.add_argument('--frame', default='base_link')
    ap.add_argument('--no-collisions', action='store_true', help='ignore collisions (pure kinematics)')
    args = ap.parse_args()

    rclpy.init()
    node = Node('reach_map')
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    spin = threading.Thread(target=ex.spin, daemon=True)
    spin.start()
    cli = node.create_client(GetPositionIK, 'compute_ik')
    if not cli.wait_for_service(timeout_sec=10.0):
        print('/compute_ik not available: is MoveIt running?')
        return

    def reachable(x, y, z):
        req = GetPositionIK.Request()
        r = req.ik_request
        r.group_name, r.ik_link_name, r.avoid_collisions = args.group, args.link, not args.no_collisions
        r.robot_state.is_diff = True
        r.timeout = Duration(seconds=0.1).to_msg()
        p = PoseStamped()
        p.header.frame_id = args.frame
        p.pose.position.x, p.pose.position.y, p.pose.position.z = x, y, z
        (p.pose.orientation.x, p.pose.orientation.y,
         p.pose.orientation.z, p.pose.orientation.w) = args.quat
        r.pose_stamped = p
        fut = cli.call_async(req)
        t0 = time.time()
        while not fut.done() and time.time() - t0 < 2.0:
            time.sleep(0.002)
        return fut.done() and fut.result().error_code.val == 1

    xs = np.round(np.arange(0.0, args.xmax + 1e-9, args.step), 3)
    ys = np.round(np.arange(args.ymax, -args.ymax - 1e-9, -args.step), 3)   # +y (robot's left) on top
    all_ok = []
    print(f'Orientation quat={args.quat}, link={args.link}, frame={args.frame}, collisions '
          f'{"ignored" if args.no_collisions else "checked"}\n')
    for z in args.z:
        ok = {(x, y): reachable(x, y, z) for y in ys for x in xs}
        pts = [(x, y) for (x, y), v in ok.items() if v]
        all_ok += [(x, y, z) for x, y in pts]
        print(f'z = {z:.2f} m   ({len(pts)} reachable)   x → (0 … {args.xmax}),  rows = y from +{args.ymax} to -{args.ymax}')
        for y in ys:
            row = ''.join('B' if abs(x) < 1e-6 and abs(y) < 1e-6 else ('#' if ok[(x, y)] else '.') for x in xs)
            print(f'  y={y:+.2f} {row}')
        if pts:
            r = [math.hypot(x, y) for x, y in pts]
            front = [x for x, y in pts if abs(y) < 1e-6]
            print(f'  radius {min(r):.2f}–{max(r):.2f} m;  straight ahead (y=0): '
                  f'x {min(front):.2f}–{max(front):.2f} m' if front else f'  radius {min(r):.2f}–{max(r):.2f} m')
        print()

    if all_ok:
        a = np.array(all_ok)
        print('Bounding box of every reachable sample (NOT every point inside it is reachable — check the maps):')
        print('workspace:')
        print(f'  x: [{a[:, 0].min():.2f}, {a[:, 0].max():.2f}]')
        print(f'  y: [{a[:, 1].min():.2f}, {a[:, 1].max():.2f}]')
        print(f'  z: [{a[:, 2].min():.2f}, {a[:, 2].max():.2f}]')

    ex.shutdown()
    spin.join(timeout=2.0)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
