#!/usr/bin/env python3
"""One tube into one cell, start to finish, with the visual servo on the reference square.

Start: arm anywhere safe (e.g. home), the tube already gripped (finger pads ~112 mm above the tube
bottom), the stack running (stack.launch.py bot:=<bot>, which publishes the saved rack pose).

    python3 scripts/insert_tube.py                      # r0c0
    python3 scripts/insert_tube.py --cell r1c2
    python3 scripts/insert_tube.py --cell r0c1 --no-release      # stop over the hole, fingers closed

Steps (all straight-down, gripper level, <= 10 % speed):
  1. plan   pre-insertion pose over the cell (tube bottom 90 mm above the rim), reference = next row
  2. go     free move to --approach-raise-mm (35) above the pre-insertion pose (gripper NOT touched)
  3. IBVS   at each stage of --heights (tube bottom mm above the rim; default 90,40,10): straight down
            to the stage, then servo x / y / yaw on the reference square until within tolerance
            (all stages 2 mm: --stage-tol-mm, the last --tol-mm)
  4. open   the gripper: the tube drops the last few mm into the cell (Bot 3, 2026-11-22: releasing
            from 10 mm above the rim after the servo was correct)
  5. lift   straight up to the pre-insertion height (the open fingers clear the tube), then home

Stops without releasing if the rack TF is missing, the plan or a move fails, or the servo does not
converge at a stage (square lost, error growing, > 30 mm from the plan).
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener

import ibvs_preinsert as ib
import ibvs_reference as ir
import pregrasp_check as pc
import servo_view
from tube_insertion_baseline import geometry as geo
from tube_insertion_baseline.moveit_client import MotionError, MoveItClient


def wait_for_rack(buffer, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            return pc.tf_matrix(buffer, pc.BASE, 'rack', timeout=1.0)
        except Exception:
            time.sleep(0.5)
    raise RuntimeError('no TF base_link -> rack: is rack_aruco_viz.py (--fixed saved) running?')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cell', default='r0c0', help='cell to fill (r0 = row nearest the robot)')
    ap.add_argument('--heights', default='90,40,10', help='servo stages: tube bottom mm above the rim')
    ap.add_argument('--tol-mm', type=float, default=2.0, help='last stage: RMS corner error at the plate')
    ap.add_argument('--approach-raise-mm', type=float, default=35.0,
                    help='go stops this much above the pre-insertion pose, then straight down to the first stage')
    ap.add_argument('--no-home', action='store_true', help='after the release, only lift (do not go home)')
    ap.add_argument('--stage-tol-mm', type=float, default=2.0, help='earlier stages')
    ap.add_argument('--max-steps', type=int, default=6, help='servo steps per stage')
    ap.add_argument('--gain', type=float, default=0.7)
    ap.add_argument('--release-to', type=float, default=pc.GRIPPER_OPEN,
                    help=f'finger position to open to (0 open .. 0.85 closed; default {pc.GRIPPER_OPEN}): open only '
                         'part way when neighbouring cells already hold tubes (the fingers open along the row)')
    ap.add_argument('--no-view', action='store_true', help=f'do not open the live servo view ({servo_view.TOPIC})')
    ap.add_argument('--no-release', action='store_true', help='stop over the hole with the fingers closed')
    args = ap.parse_args()
    heights = [float(v) / 1000 for v in args.heights.split(',')]

    rclpy.init()
    node = Node('insert_tube')
    log = node.get_logger()
    buffer = Buffer()
    TransformListener(buffer, node)
    frames = ib.Frames(node, depth=False)
    view = servo_view.ServoView(frames)
    viewer = None
    if not args.no_view:                               # live view: camera + target / measured square + error
        viewer = subprocess.Popen(['ros2', 'run', 'rqt_image_view', 'rqt_image_view', servo_view.TOPIC],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  start_new_session=True)      # own process group: closed with the script
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()
    t0 = time.monotonic()
    marks = []

    def mark(name):
        marks.append((name, time.monotonic()))
        view.update(status=f'{name} done')
        log.info(f'=== {name} done at {time.monotonic() - t0:.1f} s')

    code = 1
    try:
        moveit = MoveItClient(node, frame=pc.BASE)
        moveit.wait_for_servers(30.0)
        pc.add_table(moveit)
        mark('MoveIt')
        wait_for_rack(buffer)
        mark('rack TF')
        camera = frames.camera()                       # camera watchdog: restarts a stalled D405
        mark(f'camera {camera[1][0]}x{camera[1][1]}')
        pc.plan(node, moveit, buffer, args.cell, camera=camera)
        mark('plan')
        view.update(status=f'moving over {args.cell}')
        pc.go(node, buffer, gripper=None, raise_by=args.approach_raise_mm / 1000)
        mark('go')
        plan = json.load(open(pc.PLAN_FILE))
        for k, h in enumerate(heights):
            last = k == len(heights) - 1
            ir.lower_to(node, buffer, moveit, plan, h, view)       # straight down (first: from the raised approach)
            tol = (args.tol_mm if last else args.stage_tol_mm) / 1000
            if ir.run(node, buffer, frames, 'servo', args.gain, args.max_steps, False, tol, height=h, moveit=moveit, view=view):
                raise RuntimeError(f'servo did not converge at {h * 1000:.0f} mm: stopping, tube NOT released')
            mark(f'stage {h * 1000:.0f} mm')
        T = pc.tf_matrix(buffer, pc.BASE, 'tool_frame')
        rim = np.array(plan['cell']['rim'])
        log.info(f'over {plan["cell"]["name"]}: tool ({T[0, 3]:.4f}, {T[1, 3]:.4f}, {T[2, 3]:.4f}) m, '
                 f'correction vs the plan {np.round((T[:2, 3] - plan["cell"]["tool"][:2]) * 1000, 1)} mm, '
                 f'tilt {ir.tilt_deg(T[:3, :3]):.2f} deg')
        if args.no_release:
            log.info('--no-release: stopping over the hole, fingers closed')
        else:
            view.update(status='releasing the tube')
            moveit.gripper(args.release_to, pc.GRIPPER_EFFORT)
            mark('release')
            time.sleep(0.5)
            up = T[:3, 3].copy()
            up[2] = rim[2] + plan['tool_above_rim']
            moveit.move_linear(up, geo.matrix_to_quat(ir.level(plan, T[:3, :3])), ir.STEP_VELOCITY,
                               ir.STEP_VELOCITY, max_cartesian_speed=ir.DESCENT_SPEED)
            mark('lift')
            if not args.no_home:
                view.update(status='going home')
                pc.home(node, buffer, keep_gripper=True)          # fingers stay open
                mark('home')
        code = 0
    except (MotionError, RuntimeError, TimeoutError) as e:
        log.error(f'{e}')
    finally:
        view.update(status='finished' if code == 0 else 'STOPPED (see the terminal)')
        time.sleep(0.5)
        log.info('timing: ' + ', '.join(f'{n} {t - t0:.1f}s' for n, t in marks) + f'; total {time.monotonic() - t0:.1f} s')
        if viewer is not None and viewer.poll() is None:   # close the live view with the script
            time.sleep(2.0)                                # last frame ('finished' / 'STOPPED') stays visible
            try:
                os.killpg(viewer.pid, signal.SIGINT)       # ros2 run + rqt_image_view
                viewer.wait(3.0)
            except subprocess.TimeoutExpired:
                os.killpg(viewer.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        frames.close()
        ex.shutdown(timeout_sec=2.0)
        spinner.join(2.0)
        node.destroy_node()
        rclpy.try_shutdown()
    return code


if __name__ == '__main__':
    sys.exit(main())
