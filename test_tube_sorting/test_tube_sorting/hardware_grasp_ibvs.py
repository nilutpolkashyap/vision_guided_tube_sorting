"""Image-based XY alignment of one selected cap before vertical grasp descent."""
import copy
import json
import math
import time

import cv2
import numpy as np
import rclpy
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .hardware_pregrasp_geometry import merge_obstacles, rack_top_height, replace_selected_obstacle
from .rack_geometry import poses_close


def cap_image_step(top, camera, tool, intrinsic, distortion, tool_to_tip, gain):
    """Map cap-centre pixel error to base XY through the point interaction matrix.

    The desired feature is where the vertical grasp line intersects the cap's
    horizontal plane. It includes the camera/TCP offset and current cap height.
    Tool Z and orientation are held fixed. Depth supplies interaction-matrix scale.
    """
    camera, tool = np.asarray(camera, dtype=float), np.asarray(tool, dtype=float)
    intrinsic, distortion = np.asarray(intrinsic, dtype=float).reshape(3, 3), np.asarray(distortion, dtype=float)
    measured = np.asarray(top['uv'], dtype=float)
    depth = float(top['xyz_camera'][2])
    if not math.isfinite(depth) or depth <= .02:
        raise ValueError('IBVS requires valid measured cap depth')
    tip = tool[:3, :3] @ np.asarray(tool_to_tip, dtype=float)+tool[:3, 3]
    desired_base = np.array([tip[0], tip[1], top['xyz'][2]])
    desired_camera = camera[:3, :3].T @ (desired_base-camera[:3, 3])
    if not np.isfinite(desired_camera).all() or desired_camera[2] <= .02:
        raise ValueError('IBVS grasp-line feature is behind or too close to the camera')
    desired_normalized = desired_camera[:2]/desired_camera[2]
    desired, _ = cv2.projectPoints(desired_camera.reshape(1, 3), np.zeros(3), np.zeros(3),
                                   intrinsic, distortion)
    desired = desired.reshape(2)
    normalized = cv2.undistortPoints(measured.reshape(1, 1, 2), intrinsic, distortion).reshape(2)
    x, y = normalized
    interaction = np.array([[-1./depth, 0., x/depth], [0., -1./depth, y/depth]])
    jacobian = interaction @ camera[:3, :3].T[:, :2]
    if not np.isfinite(jacobian).all() or np.linalg.cond(jacobian) > 100.:
        raise ValueError('IBVS camera view does not constrain base XY reliably')
    step = -gain*np.linalg.solve(jacobian, normalized-desired_normalized)
    error = float(np.linalg.norm(measured-desired))
    if not np.isfinite(step).all() or not math.isfinite(error):
        raise ValueError('IBVS produced a nonfinite correction')
    return step, error, measured, desired


class HardwareGraspIBVS:
    def init_grasp_ibvs(self):
        defaults = {'ibvs_enabled': True, 'ibvs_gain': .5, 'ibvs_pixel_tolerance': 3.5,
                    'ibvs_max_steps': 5, 'ibvs_max_xy_step': .003, 'ibvs_max_total_xy': .020,
                    'ibvs_capture_timeout': 12., 'ibvs_settle_seconds': .25}
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.ibvs = {name: self.get_parameter(name).value for name in defaults}
        if type(self.ibvs['ibvs_enabled']) is not bool:
            raise ValueError('ibvs_enabled must be a bool')
        if type(self.ibvs['ibvs_max_steps']) is not int or not 1 <= self.ibvs['ibvs_max_steps'] <= 12:
            raise ValueError('ibvs_max_steps must be an integer in [1, 12]')
        for name, value in self.ibvs.items():
            if name not in ['ibvs_enabled', 'ibvs_max_steps'] and (not math.isfinite(value) or value <= 0):
                raise ValueError(f'{name} must be finite and positive')
        if (self.ibvs['ibvs_gain'] > 1 or self.ibvs['ibvs_max_xy_step'] > .01 or
                self.ibvs['ibvs_max_total_xy'] > .03 or
                self.ibvs['ibvs_max_xy_step'] > self.ibvs['ibvs_max_total_xy']):
            raise ValueError('IBVS needs gain <=1, step <=10 mm and total correction <=30 mm')
        self.ibvs_image_pub = self.create_publisher(Image, '~/ibvs_image', 1)
        self.ibvs_status_pub = self.create_publisher(String, '~/ibvs_status', 10)

    def publish_grasp_ibvs(self, scene, measured, desired, error, step, iteration, converged, top=None):
        status = {
            'phase': 'ALIGNED' if converged else 'ALIGNING', 'iteration': iteration,
            'capture_stamp_ns': scene['stamp'], 'measured_pixel': measured.tolist(),
            'desired_pixel': desired.tolist(), 'error_pixels': error,
            'correction_base_xy_m': step.tolist(),
            'pixel_tolerance': self.ibvs['ibvs_pixel_tolerance']}
        # Display only: measured cap radius in image pixels, for the monitor's boxes.
        try:
            focal = float(np.asarray(scene['intrinsic'], dtype=float).reshape(3, 3)[0, 0])
            radius = focal*float(top['diameter'])/(2.*float(top['xyz_camera'][2]))
            if math.isfinite(radius) and radius > 0:
                status['cap_radius_pixels'] = radius
        except (TypeError, KeyError, IndexError, ValueError, ZeroDivisionError):
            pass
        self.ibvs_status_pub.publish(String(data=json.dumps(status, allow_nan=False)))
        rgb = scene.get('rgb')
        if rgb is None:
            return
        debug = self.bridge.imgmsg_to_cv2(rgb, desired_encoding='bgr8').copy()
        actual, wanted = tuple(np.rint(measured).astype(int)), tuple(np.rint(desired).astype(int))
        cv2.circle(debug, actual, 7, (0, 255, 255), 2)
        cv2.drawMarker(debug, wanted, (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
        cv2.line(debug, actual, wanted, (255, 255, 0), 1)
        cv2.putText(debug, f'IBVS: {error:.1f}px / {self.ibvs["ibvs_pixel_tolerance"]:.1f}px '
                    f'{"ALIGNED" if converged else "ALIGNING"}', (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 0) if converged else (0, 255, 255), 1, cv2.LINE_AA)
        output = self.bridge.cv2_to_imgmsg(debug, encoding='bgr8')
        output.header = rgb.header
        self.ibvs_image_pub.publish(output)

    def align_cap_ibvs(self, chosen, neighbours):
        p = self.ibvs
        initial = np.asarray(self.tool_now(), dtype=float)
        anchor = list(chosen['top']['xyz'])
        previous_error, increasing = None, 0
        for iteration in range(p['ibvs_max_steps']+1):
            until = time.monotonic()+p['ibvs_settle_seconds']
            while rclpy.ok() and time.monotonic() < until:
                rclpy.spin_once(self, timeout_sec=.05)
            timeout = self.pre['capture_timeout']
            try:
                self.pre['capture_timeout'] = min(timeout, p['ibvs_capture_timeout'])
                observed, current_neighbours = self.observe(anchor)
            finally:
                self.pre['capture_timeout'] = timeout
            previous_top = chosen['top']
            chosen['top'] = observed[0]
            neighbours = replace_selected_obstacle(neighbours, previous_top, chosen['top'])
            neighbours = merge_obstacles(neighbours, current_neighbours)
            scene = self.scene_snapshot
            if scene is None or scene['stamp'] != chosen['top']['stamp_ns']:
                raise RuntimeError('IBVS image and selected cap capture do not match; holding above cap')
            camera = np.asarray(scene['camera_matrix'], dtype=float)
            captured_tool = camera @ np.linalg.inv(np.asarray(self.tool_camera, dtype=float))
            current = self.tool_now()
            if not poses_close(captured_tool, current, self.pre['pose_tolerance'], self.pre['angle_tolerance']):
                raise RuntimeError('Tool moved after the IBVS capture; holding above cap')
            step, error, measured, desired = cap_image_step(
                chosen['top'], camera, captured_tool, scene['intrinsic'], scene['distortion'],
                self.pre['tool_to_tip'], p['ibvs_gain'])
            length = float(np.linalg.norm(step))
            if length > p['ibvs_max_xy_step']:
                step *= p['ibvs_max_xy_step']/length
            converged = error <= p['ibvs_pixel_tolerance']
            self.publish_grasp_ibvs(scene, measured, desired, error, step, iteration, converged, chosen['top'])
            self.get_logger().info(f'GRASP IBVS {iteration}/{p["ibvs_max_steps"]}: '
                                   f'cap pixel error={error:.2f}px; XY correction='
                                   f'{(1000*step).round(2).tolist()} mm; holding Z/yaw fixed')
            if converged:
                self.announce(chosen, 'IBVS ALIGNED / READY FOR DESCENT', current)
                return current, neighbours
            if iteration == p['ibvs_max_steps']:
                raise RuntimeError('Grasp IBVS did not converge; holding above cap, no closure')
            increasing = increasing+1 if previous_error is not None and error > previous_error+1. else 0
            if increasing >= 2:
                raise RuntimeError('Grasp IBVS error increased across two corrections; holding above cap')
            previous_error = error
            target = copy.deepcopy(current)
            target[0][3] += float(step[0])
            target[1][3] += float(step[1])
            if np.linalg.norm(np.asarray(target)[:2, 3]-initial[:2, 3]) > p['ibvs_max_total_xy']:
                raise RuntimeError('Grasp IBVS correction exceeds its configured XY range')
            floor = max([rack_top_height(self.rack_center, self.pre['rack_size'])]+
                        [cap['xyz'][2] for cap in neighbours])
            path = self.linear_plan(self.fresh_state(), target, current, vertical=False,
                                    minimum_height=floor+self.pre['minimum_lateral_clearance'])
            self.execute_path(path, target, 'GRASP IBVS XY ALIGNMENT')
        raise RuntimeError('Grasp IBVS ended without an aligned cap')
