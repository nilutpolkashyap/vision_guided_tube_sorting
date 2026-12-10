#!/usr/bin/env python3
"""Shared cap observation, clearance ranking and pregrasp alignment."""
import copy
import json
import math
import time
from collections import Counter

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.time import Time
from std_msgs.msg import String

from .hardware_tube_top_view import HardwareTubeTopView
from .hardware_pregrasp_geometry import (
    finger_clearance, merge_obstacles, point_in_frame, rank_pregrasps, same_top,
    rack_top_height, rank_hover_pregrasps, replace_selected_obstacle, stop_target, tip_target,
)
from .hardware_pregrasp_motion import HardwarePregraspMotion


class HardwareTubePregrasp(HardwarePregraspMotion, HardwareTubeTopView):
    def __init__(self):
        super().__init__()
        defaults = {
            'pregrasp_only': True,
            'jaw_angles_degrees': [0.0, 45.0, 90.0, -45.0],
            'entry_opening': 0.036, 'opening_margin': 0.002,
            'finger_thickness': 0.012, 'finger_width': 0.024,
            'neighbour_padding': 0.003, 'minimum_clearance': 0.003,
            'rack_roi_padding': 0.030, 'minimum_cap_height': 0.005,
            'rack_height_tolerance': 0.015,
            'maximum_cap_height': 0.15, 'max_target_tilt': 60.0,
            # Estimate only: lowest fingertip reference, NOT the old simulation TCP.
            'tool_to_tip': [0.0, 0.0, 0.050],
            'gripper_box_min': [-0.06, -0.05, -0.13],
            'gripper_box_max': [0.06, 0.05, 0.05],
            'hover_clearance': 0.10, 'stop_clearance': 0.020,
            'minimum_lateral_clearance': 0.040,
            'capture_timeout': 45.0, 'capture_window': 1.0,
            'max_plan_candidates': 16,
            'realign_max_xy_change': 0.015, 'realign_max_z_change': 0.010,
            'realign_xy_tolerance': 0.002, 'realign_max_corrections': 6,
            'realign_gain': 0.65, 'realign_max_step': 0.008,
            'pregrasp_settle_seconds': 0.7,
            'cartesian_step': 0.002, 'cartesian_scaling': 0.05,
            'maximum_tip_speed': 0.015, 'max_joint_step': 0.25,
            'pose_tolerance': 0.003, 'angle_tolerance': 0.03,
            'vertical_xy_tolerance': 0.002, 'pregrasp_verification_timeout': 8.0,
            'gripper_action': '/gen3_lite_2f_gripper_controller/gripper_cmd',
            'gripper_joint': 'right_finger_bottom_joint',
            # Hardware ROS joint-command units. No verified mm conversion is implied.
            'gripper_entry_position': 0.49, 'gripper_position_tolerance': 0.015,
            'gripper_effort': 5.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.pre = {name: self.get_parameter(name).value for name in defaults}
        self.pre['rack_size'] = self.rack_geometry['size']
        self.validate_pregrasp()
        self.init_motion()
        self.pregrasp_started = False
        self.scene_snapshot = None
        self.selected_pub = self.create_publisher(PoseStamped, '~/selected_top', 10)
        self.pregrasp_pub = self.create_publisher(PoseStamped, '~/pregrasp_target', 10)
        self.stop_pub = self.create_publisher(PoseStamped, '~/stop_target', 10)
        self.selection_pub = self.create_publisher(String, '~/selection', 10)

    def validate_pregrasp(self):
        p = self.pre
        for name in ['entry_opening', 'opening_margin', 'finger_thickness', 'finger_width',
                     'neighbour_padding', 'minimum_clearance', 'rack_roi_padding', 'minimum_cap_height',
                     'maximum_cap_height', 'hover_clearance', 'stop_clearance', 'minimum_lateral_clearance',
                     'capture_timeout', 'capture_window', 'realign_max_xy_change', 'realign_max_z_change',
                     'realign_xy_tolerance', 'realign_gain', 'realign_max_step',
                     'pregrasp_settle_seconds', 'cartesian_step', 'cartesian_scaling',
                     'maximum_tip_speed', 'max_joint_step', 'pose_tolerance', 'angle_tolerance',
                     'vertical_xy_tolerance', 'pregrasp_verification_timeout', 'gripper_position_tolerance', 'gripper_effort']:
            if not math.isfinite(p[name]) or p[name] <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if not 0 < p['cartesian_scaling'] <= 1 or not 0 <= p['gripper_entry_position'] <= 0.81:
            raise ValueError('Invalid scaling or hardware gripper entry command (expected 0..0.81)')
        if p['stop_clearance'] < 0.010 or p['hover_clearance'] <= p['stop_clearance']:
            raise ValueError('This approach stops at least 10 mm above caps; hover must be higher')
        if (not math.isfinite(p['rack_height_tolerance']) or
                not 0 <= p['rack_height_tolerance'] <= 0.020 or
                (not p['pregrasp_only'] and p['rack_height_tolerance'] > p['stop_clearance'])):
            raise ValueError('rack_height_tolerance must be 0..20 mm; extended mode also requires it <= stop_clearance')
        if not 0 < p['max_target_tilt'] < 80 or p['minimum_cap_height'] >= p['maximum_cap_height']:
            raise ValueError('Invalid target tilt/height range')
        if not p['jaw_angles_degrees'] or not all(math.isfinite(v) for v in p['jaw_angles_degrees']):
            raise ValueError('Need finite jaw angles')
        for name in ['tool_to_tip', 'gripper_box_min', 'gripper_box_max']:
            if len(p[name]) != 3 or not all(math.isfinite(v) for v in p[name]):
                raise ValueError(f'{name} must contain finite XYZ')
        if any(a >= b for a, b in zip(p['gripper_box_min'], p['gripper_box_max'])):
            raise ValueError('Invalid configured gripper box')
        # The stop reference must bound the lowest finger material when pointing down.
        if p['tool_to_tip'][2] < p['gripper_box_max'][2]:
            raise ValueError('tool_to_tip Z must be at least gripper_box_max Z for the non-contact stop')
        if p['realign_max_corrections'] < 0 or p['max_plan_candidates'] < 1:
            raise ValueError('Invalid correction/candidate limit')
        if p['realign_gain'] > 1:
            raise ValueError('realign_gain must be in (0, 1]')

    def publish_tops(self, confirmed, reference_camera, header):
        super().publish_tops(confirmed, reference_camera, header)
        if reference_camera is None:
            self.scene_snapshot = None
            return
        def in_base(cap):
            normal = [sum(reference_camera[i][j]*cap['normal'][j] for j in range(3)) for i in range(3)]
            return {'xyz': point_in_frame(reference_camera, cap['xyz']), 'normal': normal,
                    'uv': list(cap['uv']), 'xyz_camera': list(cap.get('xyz_raw', cap['xyz'])),
                    'diameter': cap['diameter'], 'id': cap['id'],
                    'protrusion': cap.get('protrusion'), 'plane_rms': cap.get('plane_rms'),
                    'stamp_ns': Time.from_msg(header.stamp).nanoseconds}
        self.scene_snapshot = {'stamp': Time.from_msg(header.stamp).nanoseconds,
                               'camera_matrix': reference_camera,
                               'intrinsic': list(self.info.k), 'distortion': list(self.info.d),
                               'rgb': self.top_capture_rgb,
                               'tops': [in_base(cap) for cap in confirmed],
                               'obstacles': [in_base(cap) for cap in self.tracker.tracks.values()]}

    def verify_camera_hover(self, camera):
        super().verify_camera_hover(camera)
        if self.last_motion_label == 'RACK CENTRE HOVER' and self.p['execute'] and not self.pregrasp_started:
            self.pregrasp_started = True
            self.perform_pregrasp()


    def observe(self, anchor=None):
        self.scene_snapshot = None
        self.enable_top_detection()
        not_before = self.top_enabled_since
        start = time.monotonic()
        first, last, stable_memory = None, 0, []
        latest = None
        while rclpy.ok() and time.monotonic()-start < self.pre['capture_timeout']:
            rclpy.spin_once(self, timeout_sec=0.05)
            scene = self.scene_snapshot
            if scene is None or scene['stamp'] <= max(not_before, last):
                continue
            last = scene['stamp']
            if not 0 <= (self.get_clock().now().nanoseconds-last)*1e-9 <= self.p['max_image_age']:
                continue
            # Retain briefly missing STABLE caps, not every transient hypothesis
            # seen since detection began. Historical noise can mimic neighbours.
            stable_memory = [cap for cap in stable_memory if
                             (last-cap['stamp_ns'])*1e-9 <= self.top['top_max_capture_gap']]
            stable_memory = merge_obstacles(stable_memory, scene['tops'])
            latest = scene['tops']
            if anchor is not None:
                try:
                    latest = [same_top(anchor, latest, self.pre['realign_max_xy_change'], self.pre['realign_max_z_change'])]
                except ValueError:
                    first = None
                    continue
            if not latest:
                first = None
                continue
            if first is None:
                first = scene['stamp']
            window = 0.0 if self.pre['pregrasp_only'] else self.pre['capture_window']
            if (scene['stamp']-first)*1e-9 >= window:
                self.top_enabled = False
                obstacles = merge_obstacles(stable_memory, scene['obstacles'])
                self.get_logger().info(f'OBSERVATION READY: {len(latest)} stable caps, '
                                       f'{len(obstacles)} current/recent stable neighbours')
                return latest, obstacles
        self.top_enabled = False
        raise RuntimeError('No fresh stable unambiguous tube-top observations; no approach sent')

    def pause_and_settle(self):
        self.top_enabled = False
        end = time.monotonic()+self.pre['pregrasp_settle_seconds']
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def clearance(self, top, neighbours, yaw):
        p = self.pre
        return finger_clearance(top, neighbours, yaw, p['entry_opening'], p['finger_thickness'],
                                p['finger_width'], p['neighbour_padding'])

    def announce(self, chosen, phase, target=None):
        top = chosen['top']
        message = {'phase': phase, 'top': top['xyz'], 'observed_id': top['id'],
                   'capture_stamp_ns': top['stamp_ns'],
                   'jaw_degrees_relative_to_rack': chosen['angle_degrees'],
                   'jaw_angle_reference': 'rack_width',
                   'tool_yaw_turn_degrees': chosen.get('yaw_turn_degrees'),
                   'estimated_clearance_mm': None if math.isinf(chosen['clearance']) else chosen['clearance']*1000,
                   'entry_opening_estimate_mm': self.pre['entry_opening']*1000,
                   'stop_clearance_mm': self.pre['stop_clearance']*1000}
        if target is not None:
            message['tool_target'] = [target[i][3] for i in range(3)]
        self.selection_pub.publish(String(data=json.dumps(message, allow_nan=False)))
        self.selected_pub.publish(self.pose_stamped(
            tip_target(top['xyz'], chosen['yaw'], [0., 0., 0.], 0.),
            Time(nanoseconds=top['stamp_ns']).to_msg()))
        self.get_logger().info(f'{phase}: tube #{top["id"]}, jaw={chosen["angle_degrees"]:.0f} deg from rack width, '
                               f'tool yaw change={chosen.get("yaw_turn_degrees", 0.):.1f} deg, '
                               f'estimated pad clearance={chosen["clearance"]*1000:.1f} mm')

    def report_selection(self, diagnostics, neighbour_count):
        counts = Counter(reason for cap in diagnostics for reason in cap['reasons'])
        self.selection_pub.publish(String(data=json.dumps({
            'phase': 'SELECTION DIAGNOSTICS', 'stable_caps': len(diagnostics),
            'neighbours': neighbour_count, 'rejections': dict(counts),
            'candidates': diagnostics}, allow_nan=False)))
        self.get_logger().info(f'SELECTION: {len(diagnostics)} stable caps, {neighbour_count} neighbours; '
                               f'rejection counts={dict(counts)}')
        for cap in diagnostics:
            angles = ', '.join(f'{angle["degrees"]:g}deg:' +
                              ('clear' if angle['clearance_mm'] is None else f'{angle["clearance_mm"]:.1f}mm')
                              for angle in cap['jaw_angles'])
            self.get_logger().info(
                f'CAP #{cap["id"]}: diameter={cap["diameter_mm"]:.1f}mm; '
                f'required gap={cap["required_opening_mm"]:.1f}/{cap["configured_opening_mm"]:.1f}mm; '
                f'tilt={cap["tilt_degrees"]:.1f}deg; rack XYZ(mm)={[round(v, 1) for v in cap["rack_xyz_mm"]]}; '
                f'height above plate={cap["height_above_plate_mm"]:.1f}mm '
                f'(registration tolerance +/-{cap["height_tolerance_mm"]:.1f}mm); '
                f'jaw clearance=[{angles}]; rejected={cap["reasons"] or "none"}')
            if not cap['height_within_nominal_range'] and 'cap_height' not in cap['reasons']:
                self.get_logger().warning(
                    f'CAP #{cap["id"]}: rack/RGB-D height mismatch accepted within the configured '
                    'registration tolerance for this non-contact approach; stop remains above the modeled rack. '
                    'This does not correct rack geometry or camera calibration.')

    def perform_pregrasp(self):
        self.perform_close_pregrasp()

    def perform_close_pregrasp(self):
        p = self.pre
        self.get_logger().info(
            'GRASP: select -> hover -> narrow -> align -> descend -> close -> lift'
            if getattr(self, 'grasping', False) else
            'CLOSE PREGRASP: select -> hover -> remeasure/align -> vertical near-cap stop')
        tops, neighbours = self.observe()
        tool = self.tool_now()
        ranking = self.rank_candidates(tops, neighbours, tool)
        if not ranking:
            raise RuntimeError('No stable cap inside the rack region is visible')
        highest = max([rack_top_height(self.rack_center, p['rack_size'])]+
                      [cap['xyz'][2] for cap in neighbours+tops])
        for chosen in ranking[:p['max_plan_candidates']]:
            top = chosen['top']
            target = tip_target([top['xyz'][0], top['xyz'][1], highest], chosen['yaw'],
                                p['tool_to_tip'], p['hover_clearance'])
            try:
                trajectory, _ = self.plan_pregrasp(target)
                if not trajectory.joint_trajectory.points:
                    raise ValueError('MoveIt returned an empty pregrasp plan')
            except ValueError as error:
                self.get_logger().warning(f'Hover candidate unavailable: {error}')
                continue
            self.pregrasp_pub.publish(self.pose_stamped(target))
            self.announce(chosen, 'SELECTED HOVER', target)
            self.execute_path(trajectory, target, 'PREGRASP')
            self.pause_and_settle()
            observed, current_neighbours = self.observe(list(top['xyz']))
            neighbours = replace_selected_obstacle(neighbours, chosen['top'], observed[0])
            neighbours = merge_obstacles(neighbours, current_neighbours)
            chosen['top'] = observed[0]
            tip = point_in_frame(self.tool_now(), p['tool_to_tip'])
            cap = observed[0]['xyz']
            self.get_logger().info(f'PREGRASP RECHECK: measured cap XYZ={[round(v, 4) for v in cap]}; '
                                   f'fingertip XY error={math.hypot(tip[0]-cap[0], tip[1]-cap[1])*1000:.1f}mm')
            self.approach_cap(chosen, neighbours)
            self.enable_top_detection()
            return
        raise RuntimeError('MoveIt could not plan a hover for the observed tube/jaw candidates')

    def rank_candidates(self, tops, neighbours, tool):
        return rank_hover_pregrasps(tops, neighbours, self.rack_center,
                                   [tool[i][3] for i in range(3)], self.pre,
                                   current_yaw=math.atan2(tool[1][0], tool[0][0]))

    def align_cap(self, chosen, neighbours):
        """Damped position feedback while high; never descend on nonconvergence."""
        p = self.pre
        anchor = list(chosen['top']['xyz'])
        rack_height = rack_top_height(self.rack_center, p['rack_size'])
        for attempt in range(p['realign_max_corrections']+1):
            current = self.tool_now()
            tip = point_in_frame(current, p['tool_to_tip'])
            top = chosen['top']
            error = math.hypot(tip[0]-top['xyz'][0], tip[1]-top['xyz'][1])
            self.get_logger().info(f'ALIGN {attempt}/{p["realign_max_corrections"]}: '
                                   f'averaged cap/fingertip XY error={error*1000:.2f}mm')
            if error <= p['realign_xy_tolerance']:
                break
            if attempt >= p['realign_max_corrections']:
                raise RuntimeError('Pregrasp alignment did not converge; holding above tube')
            corrected = copy.deepcopy(current)
            gain = min(p['realign_gain'], p['realign_max_step']/error)
            corrected[0][3] += gain*(top['xyz'][0]-tip[0])
            corrected[1][3] += gain*(top['xyz'][1]-tip[1])
            highest = max([rack_height]+[cap['xyz'][2] for cap in neighbours])
            path = self.linear_plan(self.fresh_state(), corrected, current, vertical=False,
                                    minimum_height=highest+p['minimum_lateral_clearance'])
            self.execute_path(path, corrected, 'PREGRASP ALIGNMENT')
            self.pause_and_settle()
            observed, current_neighbours = self.observe(anchor)
            neighbours = replace_selected_obstacle(neighbours, top, observed[0])
            neighbours = merge_obstacles(neighbours, current_neighbours)
            chosen['top'] = observed[0]
        return current, neighbours
