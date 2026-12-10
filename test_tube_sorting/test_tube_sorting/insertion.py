#!/usr/bin/env python3
"""Insert an already held tube using the visually aligned destination grid."""
import argparse
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time


import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TransformStamped
from .ordered_executor import OrderedMultiThreadedExecutor as MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Image
from tf2_ros import Buffer, TransformListener, StaticTransformBroadcaster
import yaml

from .insertion_support.vision import AlignedFrames, RackVision
from .insertion_support import ibvs as ir
from .insertion_support import common as pc
from .insertion_support import rack_layout as rl
from .insertion_support.rack_source import gripper_hover_target, load_layout
from .insertion_support.view import ServoView
from .insertion_support import geometry as geo
from .insertion_support.moveit_client import MoveItClient

TOPIC = '/insertion/image'


class InsertionView(ServoView):
    """Reuse the insertion error graph, with its own topic and numbered grid."""
    def __init__(self, frames):
        self.frames, self.lock, self.last = frames, threading.Lock(), None
        self.state = dict(status='starting', star=None, meas=None, pred=None, meas_time=None,
                          stage='', step=None, err_px=None, err_mm=None, tol_px=None, errors=[])
        self.pub = frames.node.create_publisher(Image, TOPIC, qos_profile_sensor_data)
        frames.node.create_timer(.25, self.tick)
        frames.wake()


class MotionGoals:
    """Cancel this sequence's outstanding goals on timeout, stop or shutdown."""
    def __init__(self, stop, settings):
        self.stop, self.handles, self.lock = stop, [], threading.Lock()
        self.settings = settings

    def wrap(self, client):
        registry = self

        class TrackedAction:
            def __getattr__(self, key):
                return getattr(client, key)

            def send_goal_async(self, goal, **kw):
                if registry.stop.is_set():
                    raise KeyboardInterrupt
                future = client.send_goal_async(goal, **kw)

                def accepted(done):
                    if done.cancelled() or done.exception() is not None:
                        return
                    handle = done.result()
                    if handle.accepted:
                        with registry.lock:
                            registry.handles.append(handle)
                        if registry.stop.is_set():
                            handle.cancel_goal_async()

                future.add_done_callback(accepted)
                return future

        return TrackedAction()

    def client(self, node, **kw):
        kw.setdefault('group', self.settings['planning_group'])
        kw.setdefault('tip_link', self.settings['tool_link'])
        kw.setdefault('gripper_action', self.settings['gripper_action'])
        kw.setdefault('move_group_action', self.settings['move_group_action'])
        client = MoveItClient(node, frame=pc.BASE, **kw)
        for field in ('_move', '_execute', '_gripper'):
            setattr(client, field, self.wrap(getattr(client, field)))
        return client

    def cancel(self):
        self.stop.set()
        with self.lock:
            handles = list(self.handles)
        futures = [h.cancel_goal_async() for h in handles if h.status in (1, 2, 3)]
        deadline = time.monotonic()+2.
        while any(not f.done() for f in futures) and time.monotonic() < deadline:
            time.sleep(.02)


def saved_cache():
    """Read only this package's cache, rewritten by rack_localization."""
    return str(Path(get_package_share_directory('test_tube_sorting'))/'cache/hardware_destination_rack_pose.yaml')


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(get_package_share_directory('test_tube_sorting'))/'config/insertion.yaml'))
    parser.add_argument('--destination-cache', default='')
    parser.add_argument('--cell', default='')
    parser.add_argument('--no-execute', action='store_true')
    parser.add_argument('--no-release', action='store_true')
    parser.add_argument('--no-home', action='store_true')
    parser.add_argument('--no-view', action='store_true')
    args = parser.parse_args(remove_ros_args()[1:])
    cfg = yaml.safe_load(Path(args.config).read_text())
    for key, value in dict(alignment_mode='centre_xy', alignment_step_mm=2.,
                           alignment_confirmations=2, alignment_confirmation_margin_mm=.5,
                           reference_reacquire_timeout=12.,
                           reference_jump_mm=6., reference_identity_fraction=.49,
                           release_height_tolerance_mm=5., final_visual_alignment=False).items():
        cfg.setdefault(key, value)
    if cfg['alignment_mode'] not in ('centre_xy', 'corners'):
        parser.error('alignment_mode must be centre_xy or corners')
    if type(cfg['final_visual_alignment']) is not bool:
        parser.error('final_visual_alignment must be true or false')
    if (type(cfg['alignment_confirmations']) is not int or not 1 <= cfg['alignment_confirmations'] <= 5 or
            not 0 < cfg['alignment_step_mm'] <= 3 or
            not 0 < cfg['reference_jump_mm'] <= 10 or
            not 0 < cfg['reference_identity_fraction'] < .5 or
            not 0 <= cfg['alignment_confirmation_margin_mm'] <= 1. or
            not 0 < cfg['reference_reacquire_timeout'] <= 30 or
            not 0 < cfg['release_height_tolerance_mm'] <= 10):
        parser.error('Invalid reference tracking or alignment settings')
    rl.configure(cfg)
    args.destination_cache = args.destination_cache or cfg.get('destination_rack_cache_file') or saved_cache()
    cfg['target_cell'] = args.cell or cfg['target_cell']
    cell = rl.parse(cfg['target_cell'])
    if rl.reference(*cell) is None:
        parser.error('The last row is reserved for visual reference; select rows 0–6')
    numeric = ('marker_hover_height', 'approach_raise_mm', 'tube_bottom_in_tool_mm', 'gain',
               'tolerance_mm', 'stage_tolerance_mm', 'release_to', 'velocity_scaling',
               'descent_speed_mm_s', 'alignment_timeout', 'max_image_age',
               'max_rack_correction_mm', 'max_rack_fit_error_mm', 'max_plate_height_change_mm',
               'depth_plane_tolerance_mm', 'min_depth_support')
    if any(not math.isfinite(float(cfg[key])) or float(cfg[key]) <= 0 for key in numeric):
        parser.error('All dimensions, tolerances, speeds and timeouts must be finite and positive')
    heights = np.asarray(cfg['heights_mm'], float)
    if (heights.ndim != 1 or not len(heights) or not np.isfinite(heights).all() or
            np.any(heights <= 0) or np.any(np.diff(heights) >= 0) or heights[0] > 150):
        parser.error('heights_mm must decrease, stay above the rim, and start at or below 150 mm')
    if not (.15 <= cfg['marker_hover_height'] <= .60 and 0 < cfg['velocity_scaling'] <= .25 and
            0 < cfg['release_to'] <= .80 and 0 < cfg['gain'] <= 1 and
            0 < cfg['descent_speed_mm_s'] <= 30 and 0 < cfg['max_steps'] <= 20 and
            2 <= cfg['alignment_samples'] <= 5 and 50 <= cfg['tube_bottom_in_tool_mm'] <= 250 and
            cfg['max_rack_correction_mm'] <= 150 and cfg['max_rack_fit_error_mm'] <= 8 and
            cfg['depth_plane_tolerance_mm'] <= 10 and cfg['min_depth_support'] >= 50):
        parser.error('Configuration exceeds the supported motion or rack-fit limits')
    cfg['heights'] = heights*.001
    return args, cfg


class Insertion:
    def __init__(self, node, buffer, frames, view, vision, motion, cfg, goals):
        self.node, self.buffer, self.frames, self.view, self.vision = node, buffer, frames, view, vision
        self.motion, self.cfg, self.goals = motion, cfg, goals
        self.client = goals.client(node)

    def tool(self, link='tool_frame'):
        if self.goals.stop.is_set():
            raise KeyboardInterrupt
        return pc.tf_matrix(self.buffer, pc.BASE, link)

    def verify(self, position, quaternion, link='tool_frame'):
        deadline = time.monotonic()+4.
        while time.monotonic() < deadline:
            pose = self.tool(link)
            error = np.linalg.norm(pose[:3, 3]-position)
            angle = math.acos(float(np.clip((np.trace(geo.quat_to_matrix(quaternion).T @ pose[:3, :3])-1)/2, -1, 1)))
            if error < .008 and angle < .06:
                return
            time.sleep(.1)
        raise RuntimeError(f'Motion endpoint not reached: position={error*1000:.1f}mm, angle={math.degrees(angle):.1f}deg')

    def linear(self, position, quaternion):
        self.check_workspace(position)
        self.client.move_linear(position, quaternion, self.cfg['velocity_scaling'], self.cfg['velocity_scaling'],
                                max_cartesian_speed=self.cfg['descent_speed_mm_s']*.001)
        self.verify(position, quaternion)

    def check_workspace(self, position):
        if not all(lo <= value <= hi for value, lo, hi in zip(position, self.motion['workspace_min'], self.motion['workspace_max'])):
            raise RuntimeError(f'Insertion tool target outside configured workspace: {np.round(position, 4).tolist()}')

    def free_move(self, position, quaternion):
        self.check_workspace(position)
        self.client.move_to_pose(position, quaternion, pc.OMPL, self.cfg['velocity_scaling'], self.cfg['velocity_scaling'])
        self.verify(position, quaternion)

    def plan(self):
        cell = rl.parse(self.cfg['target_cell'])
        ref = rl.reference(*cell)
        camera = self.frames.capture(time.monotonic()+.2)
        tool_camera = pc.tf_matrix(self.buffer, 'tool_frame', self.motion['camera_optical_frame'])
        size = camera['rgb'].shape[1], camera['rgb'].shape[0]
        yaw, report = rl.choose_yaw(self.vision.layout, cell, tool_camera, camera['K'], size)
        rim = self.vision.layout.rim(*cell)
        offset = self.cfg['tube_bottom_in_tool_mm']*.001
        height = self.cfg['heights'][0]
        tool = rim+[0., 0., height+offset]
        self.vision.target, self.vision.reference = cell, ref
        plan = dict(target_cell=cell, reference_cell=ref, quaternion=geo.tool_orientation(yaw=yaw),
                    cell=dict(name=rl.label(*cell), tool=tool, rim=rim),
                    reference=dict(name=rl.label(*ref), square=self.vision.layout.square(*ref)))
        self.node.get_logger().info(f'ALIGNED TARGET {rl.label(*cell)}: rim XYZ={np.round(rim, 4).tolist()}; '
                                    f'reference={rl.label(*ref)}; {report}')
        return plan

    def servo(self, plan, height, tolerance):
        # This gate precedes BOTH centre and corner IBVS. At the last height
        # the main sequence has completed and verified the vertical arm move;
        # camera corner noise must not prevent its subsequent release command.
        if abs(height - self.cfg['heights'][-1]) < 1e-6 and not self.cfg['final_visual_alignment']:
            goal = np.asarray(plan['cell']['rim']) + [0., 0., height + self.cfg['tube_bottom_in_tool_mm']*.001]
            return self.verify_release_height(plan, height, goal)
        if self.cfg['alignment_mode'] == 'centre_xy':
            return self.centre_servo(plan, height, tolerance)
        goal = np.array(plan['cell']['rim'])+[0., 0., height+self.cfg['tube_bottom_in_tool_mm']*.001]
        stage = dict(plan, cell=dict(plan['cell'], tool=goal))
        previous, growing = None, 0
        self.view.update(stage=f'{plan["cell"]["name"]} | bottom {height*1000:.0f}mm above rim | reference {plan["reference"]["name"]}')
        for step in range(self.cfg['max_steps']+1):
            if self.goals.stop.is_set():
                raise KeyboardInterrupt
            measured, predicted, depths, snap = self.vision.measure(plan)
            tool_camera = pc.tf_matrix(self.buffer, 'tool_frame', self.motion['camera_optical_frame'])
            desired, _ = ir.desired_corners(stage, tool_camera, snap['K'])
            error = ((measured-desired)/[snap['K'][0, 0], snap['K'][1, 1]]).ravel()
            rms = float(np.sqrt(np.mean(np.sum((measured-desired)**2, axis=1))))
            tol_px = tolerance*snap['K'][0, 0]/float(depths.mean())
            self.view.update(status='converged' if rms < tol_px else 'aligning reference', star=desired,
                             meas=measured, pred=predicted, step=step, err_px=rms,
                             err_mm=rms*float(depths.mean())/snap['K'][0, 0]*1000, tol_px=tol_px)
            self.node.get_logger().info(f'IBVS {height*1000:.0f}mm [{step}]: corner error={rms:.2f}px; tolerance={tol_px:.2f}px')
            if rms < tol_px:
                self.aligned_stage = dict(cell=plan['cell']['name'], reference=tuple(plan['reference_cell']),
                                          height=height, pose=np.asarray(self.tool()).copy())
                return
            if step == self.cfg['max_steps']:
                break
            growing = growing+1 if previous is not None and rms > previous+.5 else 0
            if growing >= 2:
                raise RuntimeError('Reference error grew twice; holding tube without release')
            previous = rms
            jacobian = ir.interaction(snap['K'], measured, depths) @ ir.tool_to_camera_twist(tool_camera)[:, [0, 1, 5]]
            if not np.isfinite(jacobian).all() or np.linalg.matrix_rank(jacobian) < 3:
                raise RuntimeError('Reference image geometry is singular')
            command = -self.cfg['gain']*np.linalg.pinv(jacobian) @ error
            pose = self.tool()
            delta = pose[:3, :3] @ [command[0], command[1], 0.]
            delta *= min(1., .010/max(np.linalg.norm(delta), 1e-12))
            target = pose[:3, 3]+delta
            target[2] = goal[2]
            if not np.isfinite(target).all() or np.linalg.norm(target-goal) > .030:
                raise RuntimeError('Servo correction would exceed 30mm; holding tube')
            rotation = ir.level(stage, pose[:3, :3], float(np.clip(command[2], -math.radians(2), math.radians(2))))
            self.linear(target, geo.matrix_to_quat(rotation))
        raise RuntimeError('Reference alignment did not converge; tube not released')

    def centre_servo(self, plan, height, tolerance):
        goal = np.asarray(plan['cell']['rim']) + [0., 0., height + self.cfg['tube_bottom_in_tool_mm'] * .001]
        stage = dict(plan, cell=dict(plan['cell'], tool=goal))
        self.view.update(stage=f'{plan["cell"]["name"]} | bottom {height*1000:.0f}mm | centre XY',
                         error_label='IBVS centre error (pixels)')
        confirmations, previous_error, growing = 0, None, 0
        # A last permitted correction may still need stationary confirmation
        # frames; these do not add motion attempts beyond max_steps.
        for step in range(self.cfg['max_steps'] + self.cfg['alignment_confirmations']):
            if self.goals.stop.is_set():
                raise KeyboardInterrupt
            measured, predicted, depths, snap = self.vision.measure(
                plan, timeout=self.cfg['reference_reacquire_timeout'])
            tool_camera = pc.tf_matrix(self.buffer, self.motion['tool_link'], self.motion['camera_optical_frame'])
            desired, _ = ir.desired_corners(stage, tool_camera, snap['K'])
            error, jacobian, centre_error = ir.centre_translation(
                snap['K'], measured, desired, depths, tool_camera)
            if not np.isfinite(error).all() or not np.isfinite(jacobian).all() or np.linalg.cond(jacobian) > 1e4:
                raise RuntimeError('Reference centre geometry is invalid; holding tube')
            corner_error = float(np.sqrt(np.mean(np.sum((measured - desired) ** 2, axis=1))))
            centre_pixels = float(np.linalg.norm(measured.mean(0) - desired.mean(0)))
            # Enter at the requested tolerance, then confirm with a small
            # hysteresis band. Do not reset a 1.98mm pass on a 2.03mm reading
            # and restart tiny moves that disturb the already settled view.
            confirming = confirmations > 0
            confirmation_limit = tolerance + self.cfg['alignment_confirmation_margin_mm']*.001
            accepted_limit = confirmation_limit if confirming else tolerance
            confirmations = confirmations + 1 if centre_error <= accepted_limit else 0
            self.view.update(status='centre aligned' if confirmations >= self.cfg['alignment_confirmations'] else 'aligning centre XY',
                             star=desired, meas=measured, pred=predicted, step=step,
                             err_px=centre_pixels, err_mm=centre_error*1000,
                             tol_px=accepted_limit*snap['K'][0, 0]/float(np.mean(depths)))
            self.node.get_logger().info(
                f'IBVS {height*1000:.0f}mm [{step}]: centre={centre_error*1000:.2f}mm '
                f'(target {tolerance*1000:.2f}mm, confirm {confirmation_limit*1000:.2f}mm); '
                f'raw corners={corner_error:.2f}px; '
                f'confirmation={confirmations}/{self.cfg["alignment_confirmations"]}; wrist yaw fixed')
            if confirmations >= self.cfg['alignment_confirmations']:
                self.aligned_stage = dict(cell=plan['cell']['name'], reference=tuple(plan['reference_cell']),
                                          height=height, pose=np.asarray(self.tool()).copy())
                return
            if confirmations:
                continue
            if step >= self.cfg['max_steps']:
                break
            growing = growing + 1 if previous_error is not None and centre_error > previous_error + .0005 else 0
            if growing >= 2:
                raise RuntimeError('Measured reference centre error grew twice; holding tube')
            previous_error = centre_error
            command = -self.cfg['gain'] * np.linalg.solve(jacobian, error)
            pose = self.tool()
            delta = pose[:3, :3] @ [command[0], command[1], 0.]
            delta *= min(1., self.cfg['alignment_step_mm']*.001/max(np.linalg.norm(delta), 1e-12))
            target = pose[:3, 3] + delta
            target[2] = goal[2]
            if not np.isfinite(target).all() or np.linalg.norm(target - goal) > .025:
                raise RuntimeError('Centre correction exceeds 25mm from the intended slot; holding tube')
            self.linear(target, plan['quaternion'])
        raise RuntimeError('Reference centre did not converge; tube remains held')

    def verify_release_height(self, plan, height, goal):
        """Continue to release once the final, verified move reaches its height.

        linear() already verifies the full motion endpoint. Do not add another
        lateral, yaw or image-convergence gate here. Preview --no-release still
        leaves the gripper unchanged in main().
        """
        aligned = getattr(self, 'aligned_stage', None)
        if (aligned is None or aligned['cell'] != plan['cell']['name'] or
                aligned['reference'] != tuple(plan['reference_cell']) or aligned['height'] <= height):
            raise RuntimeError('No confirmed above-rack alignment for the final descent; holding tube')
        deadline = time.monotonic() + 3.
        settled = 0
        height_tolerance = self.cfg['release_height_tolerance_mm']*.001
        while time.monotonic() < deadline:
            pose = self.tool()
            z_error = abs(float(pose[2, 3] - goal[2]))
            good = np.isfinite(pose).all() and z_error <= height_tolerance
            settled = settled + 1 if good else 0
            if settled >= 2:
                self.view.update(status='release height reached', star=None, meas=None, pred=None)
                actual_height = pose[2, 3] - plan['cell']['rim'][2] - self.cfg['tube_bottom_in_tool_mm']*.001
                self.node.get_logger().info(
                    f'RELEASE HEIGHT REACHED: tube bottom={actual_height*1000:.1f}mm, '
                    f'target={height*1000:.1f}mm, tolerance=+/-{height_tolerance*1000:.1f}mm; '
                    'final IBVS skipped')
                return
            time.sleep(.1)
        raise RuntimeError(f'Release height not reached: Z error={z_error*1000:.2f}mm; holding tube')

    def sequence(self, marker):
        self.client.wait_for_servers(30.)
        pc.add_table(self.client, self.cfg)
        target = np.asarray(gripper_hover_target(marker, self.vision.prior, self.tool(), self.cfg['marker_hover_height']))
        self.node.get_logger().info(
            f'ARUCO HOVER TARGET: saved marker XYZ={np.round(np.asarray(marker)[:3, 3], 5).tolist()}; '
            f'tool_frame XYZ={np.round(target[:3, 3], 5).tolist()} in {pc.BASE}; '
            'gripper XY directly above marker, fingers down')
        self.view.update(status='gripper hover above destination ArUco; fingers unchanged')
        self.free_move(target[:3, 3], geo.matrix_to_quat(target[:3, :3]))
        actual = self.tool()
        self.node.get_logger().info(
            f'ARUCO HOVER VERIFIED: actual tool_frame XYZ={np.round(actual[:3, 3], 5).tolist()}; '
            f'XY error={np.linalg.norm(actual[:2, 3]-np.asarray(marker)[:2, 3])*1000:.1f}mm')
        self.node.get_logger().info('ARUCO HOVER COMPLETE: fitting visible plate and openings')
        details = self.vision.localize(self.cfg['alignment_timeout'], self.cfg['alignment_samples'])
        self.node.get_logger().info(f'RACK IMAGE FIT: {details["matches"]} opening matches; '
                                    f'XYZ shift={np.round(details["shift"]*1000, 1).tolist()}mm; '
                                    f'yaw={math.degrees(details["yaw"]):.2f}deg; residual={details["rms"]*1000:.2f}mm; '
                                    f'top-rim depth support={details["depth_support"]} pixels, '
                                    f'median plane error={details["depth_error"]*1000:.1f}mm')
        if details['large_height_correction']:
            self.node.get_logger().warning('Saved marker-to-rack geometry has a height offset; using the independently depth-confirmed rim pose for this run')
        return self.plan()


def main():
    args, cfg = arguments()
    stop = threading.Event()
    goals = MotionGoals(stop, cfg)
    # Cancel only this node's goals while the executor is still running.
    def interrupted(*_):
        goals.cancel()
    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)}
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node('insertion')
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    frames = view = viewer = None
    code = 1
    try:
        motion, marker, plate, _, cache = load_layout(args, cfg)
        if motion['reference_frame'] != pc.BASE or motion['tool_link'] != 'tool_frame':
            raise ValueError('Insertion requires base_link and tool_frame')
        optical = motion.get('camera_optical_frame', 'camera_color_optical_frame')
        motion['camera_optical_frame'] = optical
        node.get_logger().info(f'Using destination localization: {cache}; no fixed rack XYZ/yaw')
        saved = yaml.safe_load(Path(cache).read_text())
        node.get_logger().info(f'Destination localization saved_at_utc={saved["saved_at_utc"]}; '
                               f'marker ID={saved["context"]["marker_id"]}')
        node.get_logger().info('Boundary-anchored opening identities and known pitch refine the 3D rack pose; hand-eye calibration is retained')
        frames = AlignedFrames(node, buffer, optical, cfg['max_image_age'], settings=cfg)
        frames.stop = stop
        vision = RackVision(frames, plate, motion['rack_plate_size'], cfg['max_rack_correction_mm']*.001,
                            cfg['max_rack_fit_error_mm']*.001, cfg['max_plate_height_change_mm']*.001,
                            cfg['depth_plane_tolerance_mm']*.001, cfg['min_depth_support'])
        view = InsertionView(frames)
        if not args.no_view and (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            viewer = subprocess.Popen(['ros2', 'run', 'rqt_image_view', 'rqt_image_view', TOPIC],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        if args.no_execute:
            details = vision.localize(cfg['alignment_timeout'], cfg['alignment_samples'])
            vision.target = rl.parse(cfg['target_cell'])
            vision.reference = rl.reference(*vision.target)
            node.get_logger().info(f'ALIGNMENT ONLY: fit={details}; target XYZ={vision.layout.rim(*vision.target).tolist()}; no motion or gripper commands')
            view.update(status='alignment only; arm motion disabled')
            while not stop.wait(.1):
                pass
            code = 0
        else:
            insertion = Insertion(node, buffer, frames, view, vision, motion, cfg, goals)
            plan = insertion.sequence(marker)
            # This unique TF does not replace the localizer's rack frames/cache.
            broadcaster = StaticTransformBroadcaster(node)
            tf = TransformStamped()
            tf.header.stamp = node.get_clock().now().to_msg()
            tf.header.frame_id, tf.child_frame_id = pc.BASE, 'insertion_destination_rack_top'
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, vision.plate[:3, 3])
            q = geo.matrix_to_quat(vision.plate[:3, :3])
            tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = map(float, q)
            broadcaster.sendTransform(tf)
            first = cfg['heights'][0]+cfg['approach_raise_mm']*.001
            position = np.asarray(plan['cell']['rim'])+[0., 0., first+cfg['tube_bottom_in_tool_mm']*.001]
            view.update(status=f'moving above {cfg["target_cell"]}; tube held')
            insertion.free_move(position, plan['quaternion'])
            insertion.servo(plan, first, cfg['stage_tolerance_mm']*.001)
            for index, height in enumerate(cfg['heights']):
                pose = insertion.tool()
                target = pose[:3, 3].copy()
                target[2] = plan['cell']['rim'][2]+height+cfg['tube_bottom_in_tool_mm']*.001
                view.update(status=f'vertical descent; bottom {height*1000:.0f}mm above rim', star=None, meas=None, pred=None)
                insertion.linear(target, geo.matrix_to_quat(ir.level(plan, pose[:3, :3])))
                tolerance = cfg['tolerance_mm'] if index == len(cfg['heights'])-1 else cfg['stage_tolerance_mm']
                insertion.servo(plan, height, tolerance*.001)
            if args.no_release:
                node.get_logger().info('FINAL ALIGNMENT COMPLETE: no_release=true; holding over the slot, gripper unchanged')
            else:
                view.update(status='releasing into aligned slot')
                insertion.client.gripper(cfg['release_to'], cfg['gripper_effort'])
                time.sleep(.5)
                pose = insertion.tool()
                up = pose[:3, 3].copy()
                up[2] = plan['cell']['rim'][2]+cfg['heights'][0]+cfg['tube_bottom_in_tool_mm']*.001
                insertion.linear(up, geo.matrix_to_quat(ir.level(plan, pose[:3, :3])))
                if not args.no_home:
                    view.update(status='returning home')
                    home = goals.client(node, tip_link='end_effector_link')
                    home.wait_for_servers(30.)
                    pose = insertion.tool('end_effector_link')
                    if pose[2, 3] < cfg['home_pose'][2]-.05:
                        home.move_linear(pose[:3, 3]+[0., 0., .10], geo.matrix_to_quat(pose[:3, :3]),
                                         cfg['velocity_scaling'], cfg['velocity_scaling'])
                    home.move_to_pose(np.asarray(cfg['home_pose'][:3]), np.asarray(cfg['home_pose'][3:]), pc.OMPL,
                                      cfg['velocity_scaling'], cfg['velocity_scaling'])
            node.get_logger().info(f'ALIGNED INSERTION COMPLETE: {cfg["target_cell"]}')
            code = 0
    except KeyboardInterrupt:
        pass
    except Exception as error:
        node.get_logger().error(f'INSERTION STOPPED: {error}; no automatic release or retry')
    finally:
        goals.cancel()
        if viewer is not None and viewer.poll() is None:
            try:
                os.killpg(viewer.pid, signal.SIGINT)
                viewer.wait(timeout=2.)
            except subprocess.TimeoutExpired:
                os.killpg(viewer.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if frames is not None:
            frames.close()
        executor.shutdown()
        spinner.join()
        node.destroy_node()
        rclpy.try_shutdown()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return code


if __name__ == '__main__':
    sys.exit(main())
