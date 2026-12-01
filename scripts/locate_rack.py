#!/usr/bin/env python3
"""Locate the rack once from its ArUco marker and save the pose for this bot (step 1 of 2).

    python3 scripts/locate_rack.py                 # arm already where the camera sees the marker
    python3 scripts/locate_rack.py --go-view       # first move to this bot's saved viewing pose (10 % speed)
    python3 scripts/locate_rack.py --dry-run       # measure and print, save nothing

Measures the marker on --frames camera frames (the arm must be still), converts each to the rack
pose in base_link (table flat on Bots 2 / 3: only x, y, yaw from the marker, the plate height from its
offsets), rejects the measurement if the frames disagree (> --max-spread-mm / 1 deg) or reproject
badly, and saves the average to config/rack_poses/<bot>.yaml (previous one kept as .prev_<date>.yaml).
The current joint angles are saved with it as this bot's viewing pose (rack_poses/<bot>_view.json),
for --go-view next time.

Step 2 is insert_tube.py, which only reads the saved pose (through rack_aruco_viz.py --fixed saved,
started by stack.launch.py, which reloads the file when it changes).
"""
import argparse
import json
import math
import os
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener

import ibvs_preinsert as ib
import pregrasp_check as pc
import rack_aruco_viz as rv
import session


def view_file(bot):
    return session.rack_pose_file(bot).replace('.yaml', '_view.json')


def reach(node, buffer, T_rack, which, frames):
    """Which cells the planner can reach with this rack pose: IK at the pre-insertion height (tube bottom
    90 mm above the rim) and at the release height (10 mm), with the gripper yaw the plan would pick."""
    import rack_layout as rl
    from tube_insertion_baseline import geometry as geo
    from tube_insertion_baseline.moveit_client import MotionError, MoveItClient
    log = node.get_logger()
    moveit = MoveItClient(node, frame=pc.BASE)
    moveit.wait_for_servers(30.0)
    L = rl.Layout(T_rack)
    cells = rl.fill_order() if which == 'all' else [rl.parse(c) for c in which.split(',')]
    K, size = frames.camera()
    T_tool_opt = pc.tf_matrix(buffer, 'tool_frame', pc.OPTICAL)
    tube_in_tool = pc.PAD_OFFSET + pc.GRASP_HEIGHT
    ok, bad = [], []
    for cell in cells:
        name = rl.label(*cell)
        try:
            yaw, _ = rl.choose_yaw(L, cell, T_tool_opt, K, size)
        except RuntimeError:
            bad.append(f'{name}(view)')
            continue
        q = geo.tool_orientation(yaw=yaw)
        try:
            for h in (pc.APPROACH_HEIGHT, 0.010):
                moveit.best_ik(L.rim(*cell) + [0, 0, h + tube_in_tool], q, attempts=6)
            ok.append(name)
        except MotionError:
            bad.append(f'{name}(IK)')
    log.info(f'reach: {len(ok)}/{len(cells)} cells OK: {" ".join(ok) or "-"}' + (f' | NOT: {" ".join(bad)}' if bad else ''))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frames', type=int, default=15)
    ap.add_argument('--max-spread-mm', type=float, default=2.0)
    ap.add_argument('--max-reproj-px', type=float, default=2.0)
    ap.add_argument('--marker-id', type=int, default=None,
                    help=f'ArUco id on the rack (DICT_4X4_50; default {rv.MARKER["id"]})')
    ap.add_argument('--plate-z', type=float, default=None,
                    help='plate-top height in base_link (m) instead of the marker\'s: only for a marker other than '
                         'id 1, whose offset to the plate top was never measured')
    ap.add_argument('--go-view', action='store_true', help="first move to this bot's saved viewing pose")
    ap.add_argument('--check', default='r0c0,r0c1,r0c2,r1c0,r1c1,r1c2',
                    help='after saving, check reach (IK, no motion) of these cells (default: the first two rows, '
                         'the demo); "all" = the 21 fill cells (~2-3 min), "none" = skip')
    ap.add_argument('--dry-run', action='store_true', help='measure and print only')
    args = ap.parse_args()
    if args.marker_id is not None:
        rv.MARKER['id'] = args.marker_id
    sess = session.load()
    bot = sess['bot']
    flat = sess['table_flat']

    rclpy.init()
    node = Node('locate_rack')
    log = node.get_logger()
    buffer = Buffer()
    TransformListener(buffer, node)
    joints = {}
    node.create_subscription(JointState, '/joint_states', lambda m: joints.update(zip(m.name, m.position)), 10)
    frames = ib.Frames(node, depth=False)
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()
    code = 1
    try:
        if args.go_view:
            from tube_insertion_baseline.moveit_client import MoveItClient
            path = view_file(bot)
            if not os.path.exists(path):
                raise RuntimeError(f'no saved viewing pose for {bot} ({path}): jog the arm so the marker is seen, '
                                   'then run without --go-view')
            v = json.load(open(path))
            moveit = MoveItClient(node, frame=pc.BASE)
            moveit.wait_for_servers(30.0)
            pc.add_table(moveit)
            moveit.move_to_joints(v['joints'], pc.VELOCITY, pc.VELOCITY)          # {name: rad}, 10 %
            log.info('at the viewing pose')
        K, _ = frames.camera()
        Ts, errs, misses = [], [], 0
        t0 = time.monotonic() + 0.5                       # arm still
        while len(Ts) < args.frames:
            batch = frames.after(t0, n=1)
            t0 = batch[-1][0]
            det = rv.detect_marker(batch[-1][1], K)
            if det is None:
                misses += 1
                if misses >= 30:
                    raise RuntimeError(f'marker id {rv.MARKER["id"]} not found in {misses} frames: move the arm so '
                                       'the camera sees it')
                continue
            R, t, _, err = det
            T_base_cam = pc.tf_matrix(buffer, pc.BASE, pc.OPTICAL)
            Ts.append(rv.rack_pose_in_base(R, t, T_base_cam, flat))
            errs.append(err)
        P = np.array([T[:3, 3] for T in Ts])
        yaws = np.degrees([math.atan2(T[1, 0], T[0, 0]) for T in Ts])
        spread = float(np.max(np.linalg.norm(P - P.mean(0), axis=1))) * 1000
        yaw_spread = float(np.max(np.abs(yaws - yaws.mean())))
        T = rv.average_pose(Ts)
        if args.plate_z is not None:
            log.info(f'plate height: marker says z {T[2, 3]:.4f} m, using --plate-z {args.plate_z:.4f} m')
            T[2, 3] = args.plate_z
        yaw = math.degrees(math.atan2(T[1, 0], T[0, 0]))
        log.info(f'rack ({bot}): x {T[0, 3]:.4f} y {T[1, 3]:.4f} z {T[2, 3]:.4f} m, yaw {yaw:.2f} deg | '
                 f'{len(Ts)} frames, spread {spread:.2f} mm / {yaw_spread:.2f} deg, reprojection '
                 f'{np.mean(errs):.2f} px (max {np.max(errs):.2f})')
        old = session.load_rack_pose(bot)
        if old:
            d = np.array([T[0, 3] - old['x'], T[1, 3] - old['y'], T[2, 3] - old['z']]) * 1000
            log.info(f'vs the saved pose ({old.get("measured")}): {np.round(d, 1)} mm, yaw {yaw - old["yaw_deg"]:+.2f} deg')
        if spread > args.max_spread_mm or yaw_spread > 1.0 or np.max(errs) > args.max_reproj_px:
            raise RuntimeError('measurement not consistent (arm moving? marker seen at a steep angle?): NOT saved')
        if args.dry_run:
            log.info('--dry-run: nothing saved')
        else:
            pose = {'x': round(float(T[0, 3]), 6), 'y': round(float(T[1, 3]), 6), 'z': round(float(T[2, 3]), 6),
                    'yaw_deg': round(yaw, 3), 'measured': time.strftime('%Y-%m-%d %H:%M'),
                    'method': f'locate_rack.py: aruco id {rv.MARKER["id"]}, {len(Ts)} frames, spread {spread:.2f} mm, '
                              f'reproj {np.mean(errs):.2f} px, table {"flat" if flat else "from the marker"}'}
            path = session.save_rack_pose(pose, bot, f'# {bot}: rack pose in base_link (plate-top centre), saved by '
                                                     'locate_rack.py. Read by rack_aruco_viz.py --fixed saved\n'
                                                     '# (started by stack.launch.py). Valid only while the rack stays '
                                                     f'where it was on {pose["measured"][:10]};\n# if it moves, re-run '
                                                     '`python3 scripts/locate_rack.py` from the project root.\n')
            log.info(f'SAVED {path}')
            names = [f'joint_{i}' for i in range(1, 7)]
            arm = {n: float(joints[n]) for n in names} if all(n in joints for n in names) else None
            if arm:
                json.dump({'joints': arm, 'saved': time.strftime('%Y-%m-%d %H:%M')}, open(view_file(bot), 'w'), indent=2)
                log.info(f'viewing pose saved: {view_file(bot)}')
        if args.check != 'none':
            reach(node, buffer, T, args.check, frames)
        code = 0
    except (RuntimeError, TimeoutError) as e:
        log.error(str(e))
    finally:
        frames.close()
        ex.shutdown(timeout_sec=2.0)
        spinner.join(2.0)
        node.destroy_node()
        rclpy.try_shutdown()
    return code


if __name__ == '__main__':
    sys.exit(main())
