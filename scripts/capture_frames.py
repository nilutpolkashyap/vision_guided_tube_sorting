#!/usr/bin/env python3
"""Capture RGB-D frames + poses over the planned cell (data for the plane / square measurement).

    python3 capture_frames.py                         # NO motion: frames at the current pose
    python3 capture_frames.py --heights 212,180,150,120,95
        # from the pre-grasp pose (pregrasp_check.py plan + go), straight down over the planned cell
        # to each height (tool_frame above the rim, mm) at 5 % speed, capture, then straight back up

Each capture writes scripts/captures/<stamp>/<label>.npz with rgb, depth (m, aligned to colour), K,
T_base_opt (base_link <- camera_color_optical_frame), T_base_tool, and the plan (cell, reference,
squares, rack pose) as JSON text, plus a PNG for a quick look. All frames of a stop are kept (to
measure the noise). The gripper is left as it is (closed, or holding a tube).
Lowest height allowed: 95 mm with the gripper closed and empty (fingertips ~75 mm above the rim);
125 mm with --tube (tube bottom 3 mm above the rim).
"""
import argparse
import datetime
import json
import os
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibvs_preinsert as ib  # noqa: E402
import pregrasp_check as pc  # noqa: E402
from tube_insertion_baseline.moveit_client import MoveItClient  # noqa: E402

OUT_DIR = os.path.join(HERE, 'captures')
MIN_HEIGHT = {False: 0.095, True: 0.125}     # m, tool_frame above the rim: closed gripper / holding a tube
VELOCITY = 0.05


def capture(node, buffer, frames, out_dir, label, plan, n):
    t0 = time.monotonic() + ib.SETTLE
    got = frames.after(t0, n, timeout=20.0)
    T_base_opt = pc.tf_matrix(buffer, pc.BASE, ib.OPTICAL)
    T_base_tool = pc.tf_matrix(buffer, pc.BASE, 'tool_frame')
    for k, (_, rgb, depth) in enumerate(got):
        name = f'{label}_{k}'
        np.savez_compressed(os.path.join(out_dir, name + '.npz'), rgb=rgb, depth=depth, K=frames.K,
                            T_base_opt=T_base_opt, T_base_tool=T_base_tool, plan=json.dumps(plan))
        if k == 0:
            cv2.imwrite(os.path.join(out_dir, label + '.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    node.get_logger().info(f'{label}: {len(got)} frames {got[0][1].shape[1]}x{got[0][1].shape[0]}, tool_frame '
                           f'{np.round(T_base_tool[:3, 3] * 1000, 1)} mm -> {out_dir}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--heights', help='tool_frame heights above the rim, mm, comma separated (moves the arm)')
    ap.add_argument('--frames', type=int, default=5, help='frames per stop')
    ap.add_argument('--tube', action='store_true', help='a tube is in the gripper (raises the lowest height)')
    args = ap.parse_args()
    rclpy.init()
    node = Node('capture_frames')
    buffer = Buffer()
    TransformListener(buffer, node)
    frames = ib.Frames(node)
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    code = 0
    try:
        plan = json.load(open(pc.PLAN_FILE)) if os.path.exists(pc.PLAN_FILE) else {}
        out_dir = os.path.join(OUT_DIR, datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
        os.makedirs(out_dir, exist_ok=True)
        if not args.heights:
            capture(node, buffer, frames, out_dir, 'here', plan, args.frames)
        else:
            heights = [float(h) / 1000 for h in args.heights.split(',')]
            if min(heights) < MIN_HEIGHT[args.tube]:
                raise RuntimeError(f'lowest allowed height is {MIN_HEIGHT[args.tube] * 1000:.0f} mm above the rim'
                                   f'{" with a tube" if args.tube else ""}')
            rim = np.array(plan['cell']['rim'])
            q = np.array(plan['quaternion'])
            moveit = MoveItClient(node, frame=pc.BASE)
            moveit.wait_for_servers(30.0)
            start = pc.tf_matrix(buffer, pc.BASE, 'tool_frame')[:3, 3]
            if np.linalg.norm(start[:2] - rim[:2]) > 0.01 or abs(start[2] - rim[2] - plan['tool_above_rim']) > 0.015:
                raise RuntimeError('not at the pre-grasp pose of the plan (run pregrasp_check.py go first)')
            for h in sorted(heights, reverse=True):
                target = np.array([start[0], start[1], rim[2] + h])
                moveit.move_linear(target, q, VELOCITY, VELOCITY)
                capture(node, buffer, frames, out_dir, f'h{h * 1000:.0f}', plan, args.frames)
            node.get_logger().info('back up to the pre-grasp pose')
            moveit.move_linear(start, q, VELOCITY, VELOCITY)
    except Exception as e:
        node.get_logger().error(f'capture failed: {e}')
        code = 1
    finally:
        ex.shutdown(timeout_sec=2.0)
        node.destroy_node()
        rclpy.try_shutdown()
    return code


if __name__ == '__main__':
    sys.exit(main())
