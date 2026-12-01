#!/usr/bin/env python3
"""IBVS of the pre-insertion pose on the REFERENCE square (the next row, same column).

The target cell is not used as the feature (it goes under the gripper / held tube); the reference
cell r(N+1)cX is, because the rack's geometry fixes where it is relative to the target: one row pitch
(29.3 mm) further along the row direction, same column, same plate. So:

  s*  = where the reference square's 4 corners must appear when tool_frame is exactly at the planned
        pre-grasp over the target (plan: cell.tool, quaternion), from the plan's geometry and the
        hand-eye calibration only. It does not depend on where the rack really is.
  s   = the 4 corners measured in the image (square_feature.find_square near the prior's prediction).

Control (look-and-move, classic point-feature IBVS with 4 points = 8 equations): the camera-frame
interaction matrix L (8 x 6, depth of each corner from the plate plane), mapped to the tool twist by
the tool -> camera adjoint, restricted to tool x, y and yaw (rotation about tool z); the height
stays the plan's (arm kinematics + plate height): the square's image size is a weak height sensor
(a 26 mm square is ~56 px at 0.3 m, so 1 px of size error = ~5 mm of height). --with-z adds it. u = -gain * pinv(J) e. Each step is capped (10 mm, 2 deg)
and executed as a straight Cartesian move of tool_frame (MoveIt, 5 % speed).
Stops when the RMS corner error < 1 mm at the plate (px at the corners' depth), or when it no longer
improves while the step is < 0.5 mm (the detection floor); aborts (no further
motion) if the square is lost twice, the error grows twice in a row, or the total correction exceeds
30 mm from the plan (probably the wrong cell).

    python3 ibvs_reference.py detect          # NO motion: measure, print the implied correction
    python3 ibvs_reference.py servo           # look-and-move until converged
    python3 ibvs_reference.py servo --max-steps 1
    python3 ibvs_reference.py servo --heights 60,30,10   # staged: down to each height, servo there
    python3 ibvs_reference.py descend [--to seated|entry|rim|approach]   # straight down (approach = back up)

In the simulation (sim_stack.launch.py; session.yaml has rack_truth) the final pose is also scored
against the TRUE target. Test a wrong prior with rack_aruco_viz.py --fixed sim --prior-error dx,dy,dyaw.
Sim results 2026-11-22 (Bot 3 camera, perfect hand-eye, prior 6.7-11.7 mm off at the target): final
error vs the true pre-grasp 1.08 / 1.03 mm (tol 1 mm, 2 steps) and 0.21 / 0.46 mm (tol 0.4 mm), gripper yaw
within 0.5 deg. The hand-eye calibration's own error is NOT corrected (s* comes through it).
"""
import argparse
import json
import math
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
import hole_finder as hf  # noqa: E402
import ibvs_preinsert as ib  # noqa: E402
import pregrasp_check as pc  # noqa: E402
import rack_layout as rl  # noqa: E402
import session  # noqa: E402
import square_feature as sf  # noqa: E402
from tube_insertion_baseline import geometry as geo  # noqa: E402
from tube_insertion_baseline.moveit_client import MotionError, MoveItClient  # noqa: E402

OPTICAL = ib.OPTICAL
DEBUG_DIR = os.path.join(HERE, 'ibvs_debug')
STEP_CAP = 0.010            # m per step
YAW_CAP = math.radians(2.0)  # rad per step
TOTAL_CAP = 0.030           # m from the planned pose
LATERAL_TOL = 0.001         # m: RMS corner error at the plate, converted to px
FRAMES = 3                  # detections per measurement (median)
STALL_STEP = 0.0005         # m: steps this small with no change in error = at the detection floor (sim: ~1.2 px)
STEP_VELOCITY = 0.10        # velocity / acceleration scaling of the servo and stage moves (real robot: <= 10 %)
SETTLE = 0.3                # s after a move before using frames (colour only: no depth-filter lag)


def project(K, T_opt_base, P):
    """Pixels and depths of base_link points P (Nx3)."""
    Q = (T_opt_base[:3, :3] @ np.asarray(P, float).T).T + T_opt_base[:3, 3]
    return np.array([hf.project(K, q)[0] for q in Q]), Q[:, 2]


def desired_corners(plan, T_tool_opt, K):
    """s*: the reference corners (px) and depths with tool_frame exactly at the planned pre-grasp."""
    T_base_tool = np.eye(4)
    T_base_tool[:3, :3] = geo.quat_to_matrix(plan['quaternion'])
    T_base_tool[:3, 3] = plan['cell']['tool']
    return project(K, np.linalg.inv(T_base_tool @ T_tool_opt), plan['reference']['square'])


def depths_on_plate(K, T_base_opt, uv, plate_z):
    """Depth (camera z) of each pixel's ray where it meets the horizontal plate plane z = plate_z."""
    o = T_base_opt[:3, 3]
    rays = np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))]
    d = (T_base_opt[:3, :3] @ rays.T).T
    t = (plate_z - o[2]) / d[:, 2]                    # camera z of the hit = t (rays have z = 1)
    return t


def interaction(K, uv, Z):
    """Stacked point-feature interaction matrix (normalised image coordinates), camera twist."""
    rows = []
    for (u, v), z in zip(uv, Z):
        x, y = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
        rows.append([-1 / z, 0, x / z, x * y, -(1 + x * x), y])
        rows.append([0, -1 / z, y / z, 1 + y * y, -x * y, -x])
    return np.array(rows)


def tool_to_camera_twist(T_tool_opt):
    """6x6 W: camera twist (camera frame) = W @ tool twist (tool frame), rigid mount."""
    R_ct = T_tool_opt[:3, :3].T                          # tool vectors -> optical frame
    p = T_tool_opt[:3, 3]                                # camera origin in the tool frame
    px = np.array([[0, -p[2], p[1]], [p[2], 0, -p[0]], [-p[1], p[0], 0]])
    W = np.zeros((6, 6))
    W[:3, :3] = R_ct
    W[:3, 3:] = -R_ct @ px
    W[3:, 3:] = R_ct
    return W


def neighbour_squares(plan):
    """Base-frame openings matched together with the reference: its row and the next one (all
    columns; the previous row if the reference is the last), never the target row (gripper / tube)."""
    L = rl.Layout(plan['rack_T'])
    r, c = plan['reference']['row'], plan['reference']['col']
    rows = [rr for rr in (r, r + 1) if rr < rl.N_ROWS]
    if len(rows) == 1 and r - 1 != plan['cell']['row']:
        rows.append(r - 1)
    return [L.square(rr, cc) for rr in rows for cc in range(rl.N_COLS) if (rr, cc) != (r, c)]


def measure(frames, buffer, plan, tag):
    """Median corners of the reference square over FRAMES fresh frames, near the prior's prediction:
    the expected bar / opening pattern of the reference and its neighbours matched to the image
    (square_feature.match_grid); falls back to the single-square contour fit."""
    batch = frames.after(time.monotonic() + SETTLE, n=FRAMES)
    K = frames.K
    T_base_opt = pc.tf_matrix(buffer, pc.BASE, OPTICAL)
    T_opt_base = np.linalg.inv(T_base_opt)
    pred, _ = project(K, T_opt_base, plan['reference']['square'])
    h, w = batch[0][1].shape[:2]
    others = [o for o in (project(K, T_opt_base, sq)[0] for sq in neighbour_squares(plan))
              if (o.min(0) > 40).all() and (o[:, 0] < w - 40).all() and (o[:, 1] < h - 40).all()]
    hits, dbg = [], None
    for _, rgb, _ in batch:
        dbg = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        r = sf.match_grid(rgb, pred, others, debug=dbg)
        if r is not None and r['margin'] < 0.05:
            r = None                                    # another cell matches as well: ambiguous
        if r is None:
            r = sf.find_square(rgb, pred, debug=dbg)
        if r is not None:
            hits.append(r['corners'])
    os.makedirs(DEBUG_DIR, exist_ok=True)
    if dbg is not None:
        cv2.imwrite(os.path.join(DEBUG_DIR, f'ref_{tag}.png'), dbg)
    if len(hits) < (FRAMES + 1) // 2:
        return None, pred, T_base_opt
    return np.median(np.array(hits), axis=0), pred, T_base_opt


def truth_goal(plan):
    """In the sim: the TRUE pre-grasp tool position over the plan's cell (None on a real robot)."""
    s = session.load()
    t = s.get('rack_truth')
    if not t:
        return None
    c, sn = math.cos(math.radians(t['yaw_deg'])), math.sin(math.radians(t['yaw_deg']))
    T = np.eye(4)
    T[:3, :3] = [[c, -sn, 0], [sn, c, 0], [0, 0, 1]]
    T[:3, 3] = [t['x'], t['y'], t['z']]
    rim = rl.Layout(T).rim(plan['cell']['row'], plan['cell']['col'])
    return rim + [0.0, 0.0, plan['tool_above_rim']], math.atan2(T[1, 0], T[0, 0])


def at_height(plan, h):
    """The plan with the goal lowered so the (future) held tube's bottom is ``h`` m above the rim:
    s* is then where the reference square must appear from that height."""
    plan = json.loads(json.dumps(plan))
    tube_in_tool = plan['tool_above_rim'] - plan['tube_bottom_above_rim']
    plan['cell']['tool'][2] = plan['cell']['rim'][2] + h + tube_in_tool
    plan['tool_above_rim'], plan['tube_bottom_above_rim'] = h + tube_in_tool, h
    return plan


def level(plan, R_now, dyaw=0.0):
    """The plan's straight-down orientation turned to the current yaw (+ dyaw about tool z): the
    measured tilt is NOT carried over, else the arm's small orientation errors add up step by step
    (seen on Bot 3 holding a tube: 3.4 deg after ~15 moves = ~14 mm of view shift at 0.27 m)."""
    R_plan = geo.quat_to_matrix(plan['quaternion'])
    xp, xn = R_plan[:2, 0], R_now[:2, 0]
    phi = math.atan2(xp[0] * xn[1] - xp[1] * xn[0], xp @ xn)       # about base z, plan -> now
    a = phi - dyaw                                                  # tool z points down: +dyaw = -base z
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return Rz @ R_plan


def tilt_deg(R):
    return math.degrees(math.acos(float(np.clip(-R[2, 2], -1.0, 1.0))))


def lower_to(node, buffer, moveit, plan, h, view=None):
    """Straight down (base z) to the stage height h, keeping x, y and the orientation."""
    T = pc.tf_matrix(buffer, pc.BASE, 'tool_frame')
    goal = T[:3, 3].copy()
    goal[2] = at_height(plan, h)['cell']['tool'][2]
    node.get_logger().info(f'--- stage: tube bottom {h * 1000:.0f} mm above the rim: tool z {T[2, 3]:.4f} -> '
                           f'{goal[2]:.4f} m ({(goal[2] - T[2, 3]) * 1000:+.1f} mm); tilt {tilt_deg(T[:3, :3]):.2f} deg -> 0')
    if view is not None:
        view.update(status=f'going down to {h * 1000:.0f} mm (tube bottom above the rim)', star=None, meas=None,
                    pred=None, step=None)
    moveit.move_linear(goal, geo.matrix_to_quat(level(plan, T[:3, :3])), STEP_VELOCITY, STEP_VELOCITY,
                       max_cartesian_speed=DESCENT_SPEED)


def run(node, buffer, frames, step, gain, max_steps, with_z=False, tol=LATERAL_TOL, height=None, moveit=None, view=None):
    log = node.get_logger()
    saved = json.load(open(pc.PLAN_FILE))
    plan = saved if height is None else at_height(saved, height)
    planned_tool = np.array(plan['cell']['tool'])
    plate_z = float(np.mean(np.array(plan['reference']['square'])[:, 2]))
    frames.after(time.monotonic() - 5.0, n=1)
    K = frames.K
    T_tool_opt = pc.tf_matrix(buffer, 'tool_frame', OPTICAL)
    dofs = [0, 1, 2, 5] if with_z else [0, 1, 5]               # tool vx, vy, (vz), wz
    W = tool_to_camera_twist(T_tool_opt)[:, dofs]
    s_star, z_star = desired_corners(plan, T_tool_opt, K)
    log.info(f'{session.describe()}; target {plan["cell"]["name"]}, reference {plan["reference"]["name"]}; '
             f's* centre ({s_star[:, 0].mean():.1f}, {s_star[:, 1].mean():.1f}) px at {z_star.mean() * 1000:.0f} mm')
    if view is not None:
        view.update(status='servoing', star=s_star, meas=None, pred=None, step=None, err_px=None,
                    stage=f"{plan['cell']['name']}: tube bottom {plan['tube_bottom_above_rim'] * 1000:.0f} mm above the rim, "
                          f"reference {plan['reference']['name']}")
    if step == 'servo' and moveit is None:
        moveit = MoveItClient(node, frame=pc.BASE)
        moveit.wait_for_servers(30.0)
        pc.add_table(moveit)
    lost, growing, prev, history, failed = 0, 0, None, [], False
    for i in range(max_steps + 1):
        s, pred, T_base_opt = measure(frames, buffer, plan, f'{i:02d}')
        if s is None:
            if view is not None:
                view.update(status='reference square NOT found', pred=pred, meas=None, step=i)
            lost += 1
            log.warn(f'[{i}] reference square not found near ({pred[:, 0].mean():.0f}, {pred[:, 1].mean():.0f}) px; '
                     f'debug image in {DEBUG_DIR}')
            if lost >= 2 or step == 'detect':
                log.error('reference lost: stopping')
                return 1
            continue
        Z = depths_on_plate(K, T_base_opt, s, plate_z)
        e = ((s - s_star) / [K[0, 0], K[1, 1]]).ravel()            # normalised coordinates
        J = interaction(K, s, Z) @ W
        u = -gain * np.linalg.pinv(J) @ e if step == 'servo' else -np.linalg.pinv(J) @ e
        e_px = float(np.sqrt(np.mean(np.sum((s - s_star) ** 2, axis=1))))
        tol_px = tol * K[0, 0] / float(Z.mean())
        T_base_tool = pc.tf_matrix(buffer, pc.BASE, 'tool_frame')
        v_tool = np.array([u[0], u[1], u[2] if with_z else 0.0])
        wz = float(u[-1])
        d_base = T_base_tool[:3, :3] @ v_tool
        log.info(f'[{i}] tilt {tilt_deg(T_base_tool[:3, :3]):.2f} deg | corners rms error {e_px:.2f} px (tol {tol_px:.2f}) | prior predicted them '
                 f'{np.mean(np.linalg.norm(s - pred, axis=1)):.1f} px off | step: tool '
                 f'{np.round(d_base * 1000, 2)} mm (base), yaw {math.degrees(wz):+.2f} deg')
        history.append({'step': i, 'error_px': e_px, 'tool': T_base_tool[:3, 3].tolist()})
        if view is not None:
            view.update(status='measured: moving' if e_px >= tol_px else 'converged', meas=s, pred=pred, step=i,
                        err_px=e_px, err_mm=e_px * float(Z.mean()) / K[0, 0] * 1000, tol_px=tol_px)
        if step == 'detect':
            log.info('nothing moved (detect)')
            break
        if e_px < tol_px:
            log.info(f'converged after {i} step(s)')
            break
        if i == max_steps:
            log.warn(f'stopped after {max_steps} step(s), not converged')
            break
        if prev is not None and abs(e_px - prev) < 0.1 and np.linalg.norm(d_base) < STALL_STEP:
            log.info(f'no further progress ({e_px:.2f} px, step < {STALL_STEP * 1000:.1f} mm): at the detection floor, stopping')
            break
        growing = growing + 1 if prev is not None and e_px > prev + 0.5 else 0
        prev = e_px
        if growing >= 2:
            log.error('error grew twice in a row: stopping')
            failed = True
            break
        n = np.linalg.norm(d_base)
        if n > STEP_CAP:
            d_base *= STEP_CAP / n
        dyaw = float(np.clip(wz, -YAW_CAP, YAW_CAP))
        target = T_base_tool[:3, 3] + d_base
        if not with_z:
            target[2] = planned_tool[2]       # hold the plan's height (else the arm's sag adds up per step)
        if np.linalg.norm(target - planned_tool) > TOTAL_CAP:
            log.error(f'total correction would exceed {TOTAL_CAP * 1000:.0f} mm from the plan (wrong cell?): stopping')
            failed = True
            break
        R_new = level(plan, T_base_tool[:3, :3], dyaw)          # straight down, yaw + dyaw (about tool z)
        try:
            moveit.move_linear(target, geo.matrix_to_quat(R_new), STEP_VELOCITY, STEP_VELOCITY)
        except MotionError as ex:
            log.error(f'step failed: {ex}')
            failed = True
            break
    T_base_tool = pc.tf_matrix(buffer, pc.BASE, 'tool_frame')
    tool = T_base_tool[:3, 3]
    corr = tool - planned_tool
    log.info(f'final tool_frame ({tool[0]:.4f}, {tool[1]:.4f}, {tool[2]:.4f}) m; correction vs the plan '
             f'{np.round(corr * 1000, 1)} mm ({np.linalg.norm(corr) * 1000:.1f} mm)')
    result = {'tool': tool.tolist(), 'correction_mm': (corr * 1000).tolist(), 'history': history,
              'feature': 'reference ' + plan['reference']['name'], 'time': time.time()}
    truth = truth_goal(plan)
    if truth is not None:
        goal, rack_yaw = truth
        err = tool - goal
        # the gripper should turn by as much as the true rack yaw differs from the prior's
        R_plan = geo.quat_to_matrix(plan['quaternion'])
        x_plan, x_now = R_plan[:3, 0], T_base_tool[:3, 0]
        turned = math.atan2(x_plan[0] * x_now[1] - x_plan[1] * x_now[0], x_plan @ x_now)
        needed = rack_yaw - math.radians(plan['rack_yaw_deg'])
        yaw_err = math.degrees(turned - needed)
        log.info(f'SIM TRUTH: final error vs the true pre-grasp over {plan["cell"]["name"]}: '
                 f'{np.round(err * 1000, 2)} mm (xy {np.hypot(*err[:2]) * 1000:.2f} mm), '
                 f'gripper yaw vs the rack {yaw_err:+.2f} deg (prior was off by '
                 f'{np.hypot(*(planned_tool - goal)[:2]) * 1000:.1f} mm)')
        result['sim_error_mm'] = (err * 1000).tolist()
    if step == 'servo':
        result['tube_bottom_above_rim'] = plan['tube_bottom_above_rim']
        saved['servoed'] = result
        saved.setdefault('servo_stages', []).append(result)
        json.dump(saved, open(pc.PLAN_FILE, 'w'), indent=2)
    return 1 if failed else 0


DESCENT_STOPS = {'approach': pc.APPROACH_HEIGHT, 'rim': 0.0, 'entry': -0.005, 'seated': -rl.INSERT_DEPTH}
DESCENT_SPEED = 0.02        # m/s along the straight line


def descend(node, buffer, to):
    """Straight Cartesian move of tool_frame along the plate normal (base z: flat table) from where it is
    (after servo) to the height where the (future) held tube's bottom is at stop ``to`` relative to the
    rim; x, y and the orientation are kept. 'approach' = back up to the pre-grasp height."""
    log = node.get_logger()
    plan = json.load(open(pc.PLAN_FILE))
    rim_z = plan['cell']['rim'][2]
    tube_in_tool = plan['tool_above_rim'] - plan['tube_bottom_above_rim']    # tool above the tube bottom
    T = pc.tf_matrix(buffer, pc.BASE, 'tool_frame')
    start = T[:3, 3]
    goal = start.copy()
    goal[2] = rim_z + DESCENT_STOPS[to] + tube_in_tool
    q = geo.matrix_to_quat(level(plan, T[:3, :3]))
    log.info(f'{to}: tool_frame z {start[2]:.4f} -> {goal[2]:.4f} m ({(goal[2] - start[2]) * 1000:+.1f} mm), '
             f'tube bottom would be {DESCENT_STOPS[to] * 1000:+.0f} mm vs the rim')
    moveit = MoveItClient(node, frame=pc.BASE)
    moveit.wait_for_servers(30.0)
    moveit.move_linear(goal, q, STEP_VELOCITY, STEP_VELOCITY, max_cartesian_speed=DESCENT_SPEED)
    T = pc.tf_matrix(buffer, pc.BASE, 'tool_frame')
    drift = (T[:3, 3] - goal) * 1000
    log.info(f'done: tool_frame ({T[0, 3]:.4f}, {T[1, 3]:.4f}, {T[2, 3]:.4f}) m, {np.round(drift, 2)} mm from the goal')
    truth = truth_goal(plan)
    if truth is not None:
        err = (T[:3, 3] - truth[0])[:2] * 1000
        log.info(f'SIM TRUTH: tool axis vs the true centre of {plan["cell"]["name"]}: {np.round(err, 2)} mm '
                 f'({np.hypot(*err):.2f} mm; cell clearance ~0.45 mm per side for the tube)')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['detect', 'servo', 'descend'])
    ap.add_argument('--to', choices=list(DESCENT_STOPS), default='seated',
                    help='descend: where the held tube bottom ends up vs the rim (approach = back up)')
    ap.add_argument('--gain', type=float, default=0.7)
    ap.add_argument('--max-steps', type=int, default=8)
    ap.add_argument('--with-z', action='store_true', help='also servo the height from the square size')
    ap.add_argument('--heights', default='',
                    help='servo: staged descent, "60,30,10" = tube bottom mm above the rim: at each stage go straight '
                         'down, then servo there (s* for that height); empty = servo at the current plan height only')
    ap.add_argument('--tol-mm', type=float, default=LATERAL_TOL * 1000, help='stop below this RMS corner error at the plate')
    args = ap.parse_args()
    rclpy.init()
    node = Node('ibvs_reference')
    buffer = Buffer()
    TransformListener(buffer, node)
    frames = ib.Frames(node, depth=False)      # the square comes from colour only
    import servo_view
    view = servo_view.ServoView(frames)        # live view on /ibvs/image (rqt_image_view /ibvs/image)
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()
    code = 1
    try:
        if args.step == 'descend':
            code = descend(node, buffer, args.to)
        elif args.step == 'servo' and args.heights:
            moveit = MoveItClient(node, frame=pc.BASE)
            moveit.wait_for_servers(30.0)
            plan = json.load(open(pc.PLAN_FILE))
            for h in (float(v) / 1000 for v in args.heights.split(',')):
                lower_to(node, buffer, moveit, plan, h, view)
                code = run(node, buffer, frames, 'servo', args.gain, args.max_steps, args.with_z,
                           args.tol_mm / 1000, height=h, view=view)
                if code:
                    break
        else:
            code = run(node, buffer, frames, args.step, args.gain, args.max_steps, args.with_z, args.tol_mm / 1000,
                       view=view)
    except Exception as e:
        node.get_logger().error(f'{args.step} failed: {e}')
    finally:
        frames.close()                         # before rclpy shuts down (else the process aborts on exit)
        ex.shutdown(timeout_sec=2.0)
        spinner.join(2.0)
        node.destroy_node()
        rclpy.try_shutdown()
    return code


if __name__ == '__main__':
    sys.exit(main())
