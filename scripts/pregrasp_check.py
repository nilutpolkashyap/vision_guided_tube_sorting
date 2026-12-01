#!/usr/bin/env python3
"""Pre-grasp check above a rack hole on the real robot, one step per call.

Needs the robot + MoveIt, the camera, and rack_aruco_viz.py running (it publishes TF
base_link -> rack). Typical round:

    python3 pregrasp_check.py view       # gripper open; 15 cm above the saved viewing pose, then
                                         # a slow straight descent into it (marker in view)
    python3 pregrasp_check.py plan [--cell r0c1]   # NO motion: the cell's pre-grasp pose + IK, its
                                         # reference cell and the gripper yaw -> pregrasp_plan.json
    python3 pregrasp_check.py home       # gripper open; straight lift if low, then the HW7 home pose
    python3 pregrasp_check.py go         # close the gripper, move to the saved pre-grasp pose

    python3 pregrasp_check.py saveview   # store the current joints as the viewing pose
    go --gripper 0.43                    # finger position to use before moving (0.01 open .. 0.80)

A table box (top 1 cm below base_link) is added to the planning scene; every move runs at
10 % velocity / acceleration scaling.

Cells (rack_layout.py): 8 rows along the long side, r0 nearest the robot, 3 columns; fill order
r0c0, r0c1, r0c2, r1c0, ...; the reference of rNcX is r(N+1)cX (next row, same column).
Pre-grasp = the tool pose that would hold a tube (nominal grasp of tube_insertion_baseline)
with its bottom `approach_height` above the hole's rim, gripper top-down, fingers closing along
the rack's short side; of the two such yaws, the one that keeps the reference cell in the camera's
view down to the tube's entry (depends on the hand-eye calibration). The tube is not modelled.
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
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

from tube_insertion_baseline import geometry as geo
from moveit_msgs.srv import GetPositionFK
from tube_insertion_baseline.moveit_client import MotionError, MoveItClient, OMPL, _wait

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hole_finder as hf  # noqa: E402
import rack_layout as rl  # noqa: E402
import session  # noqa: E402

PLAN_FILE = os.path.join(HERE, 'pregrasp_plan.json')
VIEW_FILE = os.path.join(HERE, 'aruco_view_joints.json')
BASE = 'base_link'
OPTICAL = 'camera_color_optical_frame'
# Same values as tube_insertion_baseline/insertion.py
PAD_OFFSET = 0.010            # finger-pad centre beyond tool_frame
GRASP_HEIGHT = 0.112          # pad centre above the tube bottom
APPROACH_HEIGHT = 0.09        # tube bottom above the rim, over the hole
# HW7 home (views_hw7.yaml): end_effector_link pose in base_link, [x y z qx qy qz qw]
HOME = [0.329, -0.017, 0.391, 1.0, -0.017, -0.012, -0.011]
# Finger positions stay inside MoveIt's bounds [0, 0.85]: at exactly 0.0 the real finger settles
# slightly below 0, and MoveIt then rejects every gripper-group plan (e.g. from RViz) as
# 'start state out of bounds'.
GRIPPER_CLOSED = 0.80
GRIPPER_OPEN = 0.01
GRIPPER_EFFORT = 10.0
VELOCITY = 0.1                # joint velocity / acceleration scaling (slow, real robot)
DESCENT_VELOCITY = 0.05       # last straight 15 cm into the viewing pose
VIEW_APPROACH = 0.15          # m above the viewing pose before descending into it


def tf_matrix(buffer, target, source, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            return hf.transform_to_matrix(buffer.lookup_transform(target, source, Time()).transform)
        except Exception:
            time.sleep(0.1)
    raise RuntimeError(f'no TF {target} <- {source}')


def add_table(moveit):
    """Table top just below base_link z = 0 (the arm's base stands on it)."""
    moveit.apply(world_objects=[moveit.box('table', [0.4, 0.0, -0.01 - 0.025], [0, 0, 0, 1], [1.4, 1.4, 0.05])],
                 check=False)


def camera_info(node, timeout=15.0):
    """(K, (width, height)) from the colour camera_info."""
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo
    got = {}
    sub = node.create_subscription(CameraInfo, hf.INFO_TOPIC, lambda m: got.setdefault('m', m), qos_profile_sensor_data)
    deadline = time.monotonic() + timeout
    while 'm' not in got and time.monotonic() < deadline:
        time.sleep(0.05)
    node.destroy_subscription(sub)
    if 'm' not in got:
        raise RuntimeError(f'no {hf.INFO_TOPIC} (is the camera running?)')
    m = got['m']
    return np.array(m.k).reshape(3, 3), (m.width, m.height)


def plan(node, moveit, buffer, cell_name='r0c0', camera=None):
    """Pre-grasp over ``cell_name`` (rack_layout numbering) + the reference cell, with the gripper
    yaw (fingers along the short side) that keeps the reference visible. No motion."""
    T = tf_matrix(buffer, BASE, 'rack')
    layout = rl.Layout(T)
    cell = rl.parse(cell_name)
    ref = rl.reference(*cell)
    if ref is None:
        raise RuntimeError(f'{cell_name} is in the last row: it has no reference row and stays empty')
    K, size = camera if camera is not None else camera_info(node)     # camera: (K, (w, h)) from the caller
    T_tool_opt = tf_matrix(buffer, 'tool_frame', OPTICAL)
    yaw, view_report = rl.choose_yaw(layout, cell, T_tool_opt, K, size)
    q = geo.tool_orientation(yaw=yaw)
    tube_in_tool = PAD_OFFSET + GRASP_HEIGHT                     # tool_frame above the tube bottom
    rim = layout.rim(*cell)
    tool = rim + [0.0, 0.0, APPROACH_HEIGHT + tube_in_tool]
    joints = moveit.best_ik(tool, q, attempts=8)                 # MotionError if unreachable
    plan = {'cell': {'name': rl.label(*cell), 'row': cell[0], 'col': cell[1], 'rim': rim.tolist(),
                     'tool': tool.tolist(), 'square': layout.square(*cell).tolist()},
            'reference': {'name': rl.label(*ref), 'row': ref[0], 'col': ref[1], 'rim': layout.rim(*ref).tolist(),
                          'square': layout.square(*ref).tolist()},
            'row_direction': layout.row_direction().tolist(), 'rack_normal': layout.normal().tolist(),
            'quaternion': [float(v) for v in q], 'yaw_deg': math.degrees(yaw), 'rack_yaw_deg': math.degrees(layout.yaw),
            'view_check': view_report, 'image_size': list(size),
            'tool_above_rim': APPROACH_HEIGHT + tube_in_tool, 'tube_bottom_above_rim': APPROACH_HEIGHT,
            'ik': joints, 'rack_T': T.tolist(), 'session': session.load(), 'time': time.time()}
    json.dump(plan, open(PLAN_FILE, 'w'), indent=2)
    node.get_logger().info(
        f"{rl.label(*cell)} (reference {rl.label(*ref)}): rim centre ({rim[0]:.3f}, {rim[1]:.3f}, {rim[2]:.3f}) m, "
        f"pre-grasp tool_frame ({tool[0]:.3f}, {tool[1]:.3f}, {tool[2]:.3f}) m = "
        f"{plan['tool_above_rim'] * 1000:.0f} mm above the rim (tube bottom {APPROACH_HEIGHT * 1000:.0f} mm), "
        f"gripper yaw {math.degrees(yaw) % 360:.1f} deg (fingers along the short side); view of the reference: "
        f"{view_report}; IK ok -> {PLAN_FILE}")


def home(node, buffer, keep_gripper=False):
    ee = MoveItClient(node, tip_link='end_effector_link', frame=BASE)
    ee.wait_for_servers(30.0)
    add_table(ee)
    if not keep_gripper:
        try:
            ee.gripper(GRIPPER_OPEN, GRIPPER_EFFORT)
        except TimeoutError:
            node.get_logger().warn('gripper did not report completion; continuing')
    p = tf_matrix(buffer, BASE, 'end_effector_link')
    pos, q = p[:3, 3], geo.matrix_to_quat(p[:3, :3])
    if pos[2] < HOME[2] - 0.05:                                 # low (e.g. looking at the rack): lift first
        for lift in (0.15, 0.10, 0.05):
            try:
                ee.move_linear(pos + [0, 0, lift], q, VELOCITY, VELOCITY)
                node.get_logger().info(f'lifted {lift * 100:.0f} cm')
                break
            except MotionError as e:
                node.get_logger().warn(f'lift {lift * 100:.0f} cm not possible: {e}')
    ee.move_to_pose(np.array(HOME[:3]), np.array(HOME[3:]), OMPL, VELOCITY, VELOCITY)
    node.get_logger().info('at home')


def saveview(node):
    moveit = MoveItClient(node, frame=BASE)
    joints = moveit.current_joints(5.0)
    if joints is None:
        raise RuntimeError('no /joint_states')
    json.dump(joints, open(VIEW_FILE, 'w'), indent=2)
    node.get_logger().info(f'viewing pose saved -> {VIEW_FILE}: ' + ', '.join(f'{v:.3f}' for v in joints.values()))


def view(node, buffer):
    joints = json.load(open(VIEW_FILE))
    moveit = MoveItClient(node, frame=BASE)
    moveit.wait_for_servers(30.0)
    add_table(moveit)
    try:
        moveit.gripper(GRIPPER_OPEN, GRIPPER_EFFORT)
    except TimeoutError:
        node.get_logger().warn('gripper did not report completion; continuing')
    # Two stages: the viewing pose is low and close to the rack, and after the base or rack
    # moved the rack in the planning scene is stale. So: free move to 15 cm straight above the
    # viewing pose (same IK branch), then a slow straight descent into it.
    fk = node.create_client(GetPositionFK, '/compute_fk')
    fk.wait_for_service(timeout_sec=10.0)
    req = GetPositionFK.Request(fk_link_names=['end_effector_link'])
    req.header.frame_id = BASE
    req.robot_state.joint_state.name = list(joints.keys())
    req.robot_state.joint_state.position = [float(v) for v in joints.values()]
    res = _wait(fk.call_async(req), 10.0)
    p = res.pose_stamped[0].pose
    target = np.array([p.position.x, p.position.y, p.position.z])
    q = np.array([p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w])
    ee = MoveItClient(node, tip_link='end_effector_link', frame=BASE)
    ee.wait_for_servers(30.0)
    above = ee.best_ik(target + [0, 0, VIEW_APPROACH], q, near=joints)
    ee.move_to_joints(above, VELOCITY, VELOCITY)
    node.get_logger().info(f'{VIEW_APPROACH * 100:.0f} cm above the viewing pose; descending slowly')
    ee.move_linear(target, q, DESCENT_VELOCITY, DESCENT_VELOCITY)
    moveit.move_to_joints(joints, DESCENT_VELOCITY, DESCENT_VELOCITY)   # exact saved joints (mm-level)
    node.get_logger().info('at the viewing pose')


def go(node, buffer, gripper=GRIPPER_CLOSED, raise_by=0.0):
    plan = json.load(open(PLAN_FILE))
    age = time.time() - plan['time']
    moveit = MoveItClient(node, frame=BASE)                      # tip: tool_frame
    moveit.wait_for_servers(30.0)
    add_table(moveit)
    c = plan['cell']
    node.get_logger().info(f"plan r{c['row']}c{c['col']} from {age / 60:.1f} min ago; gripper -> "
                           + ('unchanged' if gripper is None else f'{gripper:.2f}'))
    if gripper is not None:
        try:
            moveit.gripper(gripper, GRIPPER_EFFORT)
        except TimeoutError:
            node.get_logger().warn('gripper did not report completion; continuing')
    target = np.array(c['tool']) + [0.0, 0.0, raise_by]          # raise_by: stop that much higher
    moveit.move_to_pose(target, np.array(plan['quaternion']), OMPL, VELOCITY, VELOCITY)
    T = tf_matrix(buffer, BASE, 'tool_frame')
    err = np.linalg.norm(T[:3, 3] - target) * 1000
    node.get_logger().info(f"at pre-grasp: tool_frame ({T[0, 3]:.3f}, {T[1, 3]:.3f}, {T[2, 3]:.3f}) m, "
                           f"{err:.1f} mm from target, {(T[2, 3] - c['rim'][2]) * 1000:.0f} mm above the rim")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['plan', 'home', 'go', 'saveview', 'view'])
    ap.add_argument('--gripper', type=float, default=GRIPPER_CLOSED,
                    help=f'go: finger position before moving (0 open .. 0.85 closed; default {GRIPPER_CLOSED})')
    ap.add_argument('--keep-gripper', action='store_true', help='home: leave the fingers as they are')
    ap.add_argument('--cell', default='r0c0',
                    help='plan: cell to fill, rack_layout numbering (r0 = row nearest the robot; default r0c0)')
    args = ap.parse_args()
    rclpy.init()
    node = Node('pregrasp_check')
    buffer = Buffer()
    TransformListener(buffer, node)
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()
    code = 0
    try:
        if args.step == 'plan':
            moveit = MoveItClient(node, frame=BASE)
            moveit.wait_for_servers(30.0)
            add_table(moveit)
            plan(node, moveit, buffer, args.cell)
        elif args.step == 'home':
            home(node, buffer, args.keep_gripper)
        elif args.step == 'saveview':
            saveview(node)
        elif args.step == 'view':
            view(node, buffer)
        else:
            go(node, buffer, args.gripper)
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
