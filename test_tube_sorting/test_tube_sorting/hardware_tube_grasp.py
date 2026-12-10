#!/usr/bin/env python3
"""Hardware cap pick: observe, align, descend, close to contact, vertical lift."""
import copy
import math
import time
from collections import deque
from types import SimpleNamespace

import rclpy
from control_msgs.action import GripperCommand
from rclpy.time import Time
from tf2_ros import TransformException

from .hardware_tube_pregrasp import HardwareTubePregrasp
from .hardware_tube_target import HardwareTubeTarget
from .hardware_grasp_ibvs import HardwareGraspIBVS
from .hardware_pregrasp_geometry import (
    merge_obstacles, nearest_jaw_yaw, point_in_frame, rack_top_height, replace_selected_obstacle,
)
from .rack_geometry import pose_matrix, poses_close


class HardwareTubeGrasp(HardwareTubeTarget, HardwareGraspIBVS, HardwareTubePregrasp):
    def __init__(self):
        self.rgbd_pending = deque(maxlen=12)
        super().__init__()
        defaults = {
            'direct_grasp': True, 'require_contact_for_lift': False,
            'direct_hover_motion': True,
            # If the close view reveals a neighbour in the chosen jaw path, rotate
            # in place to another configured jaw angle and realign instead of exiting.
            'jaw_reselect_enabled': True,
            # Neighbours whose tops are more than this far below the fingertips at
            # full grasp depth cannot touch the pads; exclude them from clearance.
            'neighbour_height_margin': 0.005,
            'travel_velocity_scaling': 0.25, 'travel_tip_speed': 0.08,
            'lift_velocity_scaling': 0.15, 'lift_tip_speed': 0.04,
            'grasp_depth': 0.010, 'minimum_grasp_depth': 0.006, 'grasp_surface_margin': 0.003,
            'candidate_acquisition_timeout': 12.0,
            'lift_distance': 0.14,
            'gripper_close_limit': 0.68, 'gripper_close_step': 0.01,
            'gripper_contact_tolerance': 0.004,
            'gripper_min_contact_travel': 0.003, 'gripper_result_timeout': 15.0,
            'gripper_view_position': self.pre['gripper_entry_position'], 'capture_tf_delay': 0.08,
            'gripper_open_feedback_tolerance': 0.05,
            'gripper_settle_time': 0.4, 'gripper_stationary_tolerance': 0.002,
            'selected_tube_frame': 'selected_tube_target',
            'tube_pregrasp_frame': 'tube_pregrasp_target', 'tube_grasp_frame': 'tube_grasp_target',
            'target_tf_rate': 10.0, 'target_tf_timeout': 2.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.grasp = {name: self.get_parameter(name).value for name in defaults}
        self.validate_grasp()
        self.init_grasp_ibvs()
        self.init_tube_target()
        self.grasping = True
        # Reuse the direct-hover/fresh-close-view workflow, then override its
        # final non-contact approach. Old pregrasp launch remains stop-only.
        self.pre['pregrasp_only'] = True

    def validate_grasp(self):
        g = self.grasp
        frame_parameters = ['selected_tube_frame', 'tube_pregrasp_frame', 'tube_grasp_frame']
        flags = ['direct_grasp', 'require_contact_for_lift', 'direct_hover_motion', 'jaw_reselect_enabled']
        if any(type(g[name]) is not bool for name in flags):
            raise ValueError('direct_grasp, require_contact_for_lift, direct_hover_motion and '
                             'jaw_reselect_enabled must be bools')
        if any(not math.isfinite(value) or value <= 0 for name, value in g.items()
               if name not in ['gripper_view_position', *frame_parameters, *flags]):
            raise ValueError('Grasp parameters must be finite and positive')
        if any(g[name] > 1 for name in ['travel_velocity_scaling', 'lift_velocity_scaling']):
            raise ValueError('Travel and lift velocity scaling must be in (0, 1]')
        frames = [g[name] for name in frame_parameters]
        if (any(not isinstance(frame, str) or not frame or frame.startswith('/') or any(c.isspace() for c in frame)
                for frame in frames) or len(set(frames)) != 3 or
                any(frame in [self.p['reference_frame'], self.p['tool_link'], self.p['rack_frame'],
                              self.p['marker_frame']] for frame in frames)):
            raise ValueError('Tube target frames must be three distinct relative TF names, separate from robot/rack frames')
        if (not math.isfinite(g['gripper_view_position']) or
                not 0 < self.pre['gripper_entry_position'] <= g['gripper_view_position'] < g['gripper_close_limit']):
            raise ValueError('Initial opening must be at least the entry command (no wider), '
                             'positive, and below the closing limit; full opening is disabled')
        if not 0 < g['capture_tf_delay'] < self.p['max_image_age']/2:
            raise ValueError('capture_tf_delay must leave time for fresh RGB-D processing')
        if not 0.002 <= g['grasp_depth'] <= 0.015 or not 0.02 <= g['lift_distance'] <= 0.20:
            raise ValueError('Use a 2–15 mm cap engagement and 20–200 mm vertical lift')
        if not 0.002 <= g['minimum_grasp_depth'] <= g['grasp_depth']:
            raise ValueError('minimum_grasp_depth must be between 2 mm and grasp_depth')
        if not self.pre['gripper_entry_position'] < g['gripper_close_limit'] <= 0.80:
            raise ValueError('Gripper close limit must exceed entry position and remain below full closure (0.81)')
        if g['gripper_close_step'] > 0.04:
            raise ValueError('gripper_close_step must be <=0.04 hardware command units')
        if g['gripper_contact_tolerance'] >= g['gripper_close_step']:
            raise ValueError('gripper_contact_tolerance must be smaller than the closing step')
        if not 0 < g['gripper_open_feedback_tolerance'] <= 0.081:
            raise ValueError('gripper_open_feedback_tolerance must be positive and at most 0.081 command units')

    def startup_ready(self):
        if not super().startup_ready():
            return False
        try:
            self.fresh_state()
            self.tool_now()
        except (RuntimeError, TransformException) as error:
            self.warn(f'Waiting for hardware motion feedback: {error}')
            return False
        return True

    def move(self, matrix, label):
        """Use local Cartesian IK for hover transfers instead of free OMPL paths."""
        if not self.grasp['direct_hover_motion'] or label not in ['CAMERA HOVER', 'RACK CENTRE HOVER']:
            return super().move(matrix, label)
        start = self.tool_now()
        state = self.fresh_state()
        self.target_pub.publish(self.pose_stamped(matrix))
        self.get_logger().info(
            f'{label}: planning a direct Cartesian transfer from the current joint state; execute={self.p["execute"]}')
        try:
            path = self.linear_plan(state, matrix, start, vertical=False)
        except ValueError as error:
            raise RuntimeError(f'{label}: direct hover path unavailable: {error}; '
                               'no motion sent and no OMPL detour attempted') from error
        if self.p['execute']:
            self.execute_path(path, matrix, label)
        self.last_motion_label = label
        self.get_logger().info(
            f'{label}: {"motion verified" if self.p["execute"] else "direct plan only completed"}')

    def linear_plan(self, state, target, start, vertical=True, minimum_height=None):
        if not vertical:
            scaling, speed = self.grasp['travel_velocity_scaling'], self.grasp['travel_tip_speed']
        elif target[2][3] > start[2][3]:
            scaling, speed = self.grasp['lift_velocity_scaling'], self.grasp['lift_tip_speed']
        else:
            scaling, speed = self.pre['cartesian_scaling'], self.pre['maximum_tip_speed']
        self.get_logger().info(f'Cartesian speed limit: {speed*1000:.0f} mm/s; '
                               f'joint velocity/acceleration scaling={scaling:.2f}')
        return super().linear_plan(state, target, start, vertical=vertical,
                                   minimum_height=minimum_height,
                                   velocity_scaling=scaling, maximum_tip_speed=speed)

    def plan_pregrasp(self, target):
        if not self.grasp['direct_hover_motion']:
            return super().plan_pregrasp(target)
        start, state = self.tool_now(), self.fresh_state()
        yaw_change = math.atan2(target[1][0], target[0][0])-math.atan2(start[1][0], start[0][0])
        yaw_change = math.atan2(math.sin(yaw_change), math.cos(yaw_change))
        if abs(yaw_change) > math.pi/2+.02:
            raise ValueError('Pregrasp tool yaw would turn more than 90 degrees; no motion sent')
        self.get_logger().info(f'PREGRASP: direct Cartesian transfer; tool yaw change='
                               f'{math.degrees(yaw_change):.1f} deg; no OMPL detour')
        # Cartesian IK is seeded by the actual joints. The existing full-path,
        # collision, joint-jump and endpoint checks apply before execution.
        return self.linear_plan(state, target, start, vertical=False), state

    def enable_top_detection(self):
        self.rgbd_pending.clear()
        super().enable_top_detection()

    def on_rgbd(self, rgb, depth):
        if self.top_enabled and min(Time.from_msg(message.header.stamp).nanoseconds
                                    for message in (rgb, depth)) > self.top_enabled_since:
            self.rgbd_pending.append((rgb, depth))

    def process_tops(self):
        if self.top_enabled:
            now = self.get_clock().now().nanoseconds
            # Robot TF arrives a few milliseconds after the image on hardware.
            # Keep a short queue and choose the newest eligible pair, rather
            # than repeatedly querying TF for the newest not-yet-buffered image.
            def captured(pair):
                return max(Time.from_msg(message.header.stamp).nanoseconds for message in pair)
            eligible = [pair for pair in self.rgbd_pending if
                        self.grasp['capture_tf_delay'] <= (now-captured(pair))*1e-9
                        <= self.p['max_image_age'] and captured(pair) > self.last_top_stamp
                        and all(self.buffer.can_transform(
                            self.p['reference_frame'], message.header.frame_id,
                            Time.from_msg(message.header.stamp)) for message in pair)]
            if eligible:
                self.latest_pair = max(eligible, key=captured)
                used = captured(self.latest_pair)
                self.rgbd_pending = deque((pair for pair in self.rgbd_pending if captured(pair) > used), maxlen=12)
        super().process_tops()

    def perform_pregrasp(self):
        # Rack-centred camera hover has already been verified. Use only the
        # partial entry opening; never command the previous full-open view pose.
        self.fresh_state()
        result = self.command_fingers(self.grasp['gripper_view_position'], 'INITIAL PARTIAL OPENING')
        if not result.reached_goal or result.stalled:
            raise RuntimeError('Gripper did not reach its partial opening; no approach')
        if not self.grasp['direct_grasp']:
            self.pause_and_settle()
        super().perform_pregrasp()

    def perform_close_pregrasp(self):
        """Publish a detected target first, then consume its tool-goal TFs."""
        if self.grasp['direct_grasp']:
            self.get_logger().info('DIRECT GRASP: one detection -> target TF -> hover -> '
                                   + ('image-based XY alignment -> ' if self.ibvs['ibvs_enabled'] else '')
                                   + 'vertical descent -> bounded closure -> vertical lift')
        tops, neighbours, ranking = self.acquire_grasp_candidates()
        highest = max([rack_top_height(self.rack_center, self.pre['rack_size'])]+
                      [cap['xyz'][2] for cap in neighbours+tops])
        hover_height = highest+self.pre['hover_clearance']
        for chosen in ranking[:self.pre['max_plan_candidates']]:
            self.set_tube_target(chosen, hover_height)
            target = self.lookup_tube_target('hover')
            try:
                self.get_logger().info(f'Planning TF hover {self.tube_frames["hover"]}: '
                                       f'XYZ={[round(target[i][3], 4) for i in range(3)]}')
                trajectory, _ = self.plan_pregrasp(target)
                if not trajectory.joint_trajectory.points:
                    raise ValueError('MoveIt returned an empty hover plan')
            except ValueError as error:
                self.get_logger().warning(f'Tube TF candidate unavailable: {error}')
                continue
            self.tube_target_phase('LOCKED FOR APPROACH', locked=True)
            self.pregrasp_pub.publish(self.pose_stamped(target))
            self.announce(chosen, 'SELECTED TF HOVER', target)
            self.execute_path(trajectory, target, 'PREGRASP')
            if not self.grasp['direct_grasp'] and not self.ibvs['ibvs_enabled']:
                self.pause_and_settle()
                observed, current_neighbours = self.observe(list(chosen['top']['xyz']))
                neighbours = replace_selected_obstacle(neighbours, chosen['top'], observed[0])
                neighbours = merge_obstacles(neighbours, current_neighbours)
                chosen['top'] = observed[0]
            self.approach_cap(chosen, neighbours)
            self.enable_top_detection()
            return
        # Keep the best detected target visible even when no candidate could
        # be planned. Publishing TF is not evidence of arm reachability.
        self.set_tube_target(ranking[0], hover_height, 'NO REACHABLE HOVER')
        raise RuntimeError('Tube target TF published, but MoveIt could not plan any eligible hover')

    def acquire_grasp_candidates(self):
        """Retry sensing while stationary, without resuming after a motion error."""
        deadline = time.monotonic()+self.grasp['candidate_acquisition_timeout']
        original_timeout = self.pre['capture_timeout']
        attempt = 0
        try:
            while rclpy.ok() and time.monotonic() < deadline:
                self.pre['capture_timeout'] = min(original_timeout, deadline-time.monotonic())
                tops, neighbours = self.observe()
                ranking = self.rank_candidates(tops, neighbours, self.tool_now(), require_candidate=False)
                if ranking:
                    return tops, neighbours, ranking
                attempt += 1
                self.get_logger().warning(
                    f'No usable grasp in snapshot {attempt}; acquiring fresh caps while stationary '
                    f'({max(0., deadline-time.monotonic()):.1f}s left)')
        finally:
            self.pre['capture_timeout'] = original_timeout
        raise RuntimeError('No measured cap/jaw fits opening, exposed height and clearance within '
                           f'{self.grasp["candidate_acquisition_timeout"]:.1f}s; no approach sent')

    def contact_clearance(self, chosen, neighbours):
        """Check measured cap geometry; do not use a mismatched rack Z as cap Z."""
        p, top = self.pre, chosen['top']
        if top['diameter']+2*p['opening_margin'] > p['entry_opening']:
            raise ValueError(f'opening needs {(top["diameter"]+2*p["opening_margin"])*1000:.1f} mm, '
                             f'configured {p["entry_opening"]*1000:.1f} mm')
        if top['normal'][2] < math.cos(math.radians(p['max_target_tilt'])):
            tilt = math.degrees(math.acos(max(-1., min(1., top['normal'][2]))))
            raise ValueError(f'base-frame cap tilt {tilt:.1f} deg exceeds {p["max_target_tilt"]:.1f} deg')
        protrusion = top.get('protrusion')
        minimum_depth = self.grasp['minimum_grasp_depth']
        if (protrusion is None or not math.isfinite(protrusion) or
                protrusion < minimum_depth+self.grasp['grasp_surface_margin']):
            measured = 'missing' if protrusion is None else f'{protrusion*1000:.1f} mm'
            raise ValueError(f'exposed height {measured}, needs '
                             f'{(minimum_depth+self.grasp["grasp_surface_margin"])*1000:.1f} mm')
        # Use the requested 10 mm when visible height permits it. A shorter
        # exposed cap permits a shallower grasp, preserving the surface margin.
        chosen['grasp_depth'] = min(self.grasp['grasp_depth'], protrusion-self.grasp['grasp_surface_margin'])
        clearance = self.clearance(top, self.reachable_neighbours(top, neighbours, chosen['grasp_depth']),
                                   chosen['yaw'])
        if clearance < p['minimum_clearance']:
            raise ValueError(f'finger clearance {clearance*1000:.1f} mm below '
                             f'{p["minimum_clearance"]*1000:.1f} mm')
        chosen['clearance'] = clearance

    def rank_candidates(self, tops, neighbours, tool, require_candidate=True):
        result, reported = [], set()
        for chosen in super().rank_candidates(tops, neighbours, tool):
            try:
                self.contact_clearance(chosen, neighbours)
                result.append(chosen)
            except ValueError as error:
                rejection = (chosen['top']['id'], str(error))
                if rejection not in reported:
                    self.get_logger().info(f'GRASP CANDIDATE #{chosen["top"]["id"]}, '
                                           f'jaw={chosen["angle_degrees"]:g} deg: {error}')
                    reported.add(rejection)
                continue
        if not result and require_candidate:
            raise RuntimeError('No measured cap/jaw fits the contact opening, exposed height and neighbour clearance')
        return result

    def gripper_position(self):
        state = self.fresh_state()
        positions = dict(zip(state.joint_state.name, state.joint_state.position))
        return positions[self.pre['gripper_joint']]

    def command_fingers(self, position, label):
        if not self.p['execute']:
            raise RuntimeError('Execution disabled; no gripper command sent')
        if not math.isfinite(position) or not 0 <= position <= 0.81:
            raise ValueError('Gripper command must be in 0..0.81')
        goal = GripperCommand.Goal()
        goal.command.position = float(position)
        # This is a controller request, not a calibrated force guarantee. The
        # Kortex hardware interface has its own gripper force/speed parameters.
        goal.command.max_effort = self.pre['gripper_effort']
        result = self.request_action(self.gripper_client, goal, label,
                                     timeout=self.grasp['gripper_result_timeout'])
        tolerance = self.pre['gripper_position_tolerance']
        feedback_min = -self.grasp['gripper_open_feedback_tolerance']
        feedback_max = 0.81+tolerance
        def valid_feedback(value, source):
            if not math.isfinite(value) or not feedback_min <= value <= feedback_max:
                raise RuntimeError(f'{label}: {source}={value!r} outside feedback range '
                                   f'[{feedback_min:.4f}, {feedback_max:.4f}]; target={position:.4f}')
        valid_feedback(result.position, 'controller position')
        self.get_logger().info(f'{label}: controller position={result.position:.4f}, '
                               f'reached={result.reached_goal}, stalled={result.stalled}; '
                               'checking fresh settled joint position')
        # Kortex currently leaves gripper_velocity_ at zero. A controller stall
        # can therefore arrive during an ordinary opening/closing movement.
        # The command remains active after that result. Observe actual position
        # settling instead of treating the intermediate result position as final.
        samples, verified = deque(), None
        def settled():
            nonlocal verified
            actual = self.gripper_position()  # Also enforces fresh joint feedback.
            valid_feedback(actual, 'joint position')
            stamp = self.joint_stamp
            if samples and stamp <= samples[-1][0]:
                return False
            samples.append((stamp, actual))
            window = self.grasp['gripper_settle_time']*1e9
            while len(samples) > 2 and samples[1][0] <= stamp-window:
                samples.popleft()
            if len(samples) < 3 or stamp-samples[0][0] < window:
                return False
            values = [value for _, value in samples]
            if max(values)-min(values) > self.grasp['gripper_stationary_tolerance']:
                return False
            # The free-space position tolerance is too wide to detect contact
            # during small closing steps. Use a separate closing shortfall.
            # A small overshoot is not an obstruction to closing.
            reached = (actual >= position-self.grasp['gripper_contact_tolerance']
                       if label == 'GRIPPER CLOSE' else abs(actual-position) <= tolerance)
            # The raw Kortex motor reading can be negative at the open stop
            # (measured -0.04375). Only a zero VIEW OPENING target accepts this
            # endpoint undershoot. Stability still uses the unmodified samples;
            # entry/hold/closing targets keep their original position checks.
            if label == 'VIEW OPENING' and position == 0.0 and actual < 0.0:
                reached = True
            if label == 'GRIPPER CLOSE' and actual > position+tolerance:
                raise RuntimeError('Gripper feedback overshot its closing command; no lift')
            if not reached and label != 'GRIPPER CLOSE':
                return False
            verified = SimpleNamespace(position=actual, reached_goal=reached, stalled=not reached)
            return True
        self.wait_until(settled, self.grasp['gripper_result_timeout'], f'{label} settled joint feedback')
        if label == 'VIEW OPENING' and verified.position < -tolerance:
            self.get_logger().info(f'VIEW OPENING: settled raw open-end position={verified.position:.5f}; '
                                   'accepted within configured open-feedback tolerance')
        return verified

    def narrow_gripper(self):
        # Verify the actual free-space aperture even if the action declared an
        # early stall from its unusable velocity feedback.
        result = self.command_fingers(self.pre['gripper_entry_position'], 'NARROW OPENING')
        if not result.reached_goal or result.stalled:
            raise RuntimeError('Gripper did not reach the free-space entry position; no descent')

    def close_to_contact(self):
        """Bound closure; distinguish a contact indication from reaching the limit."""
        g = self.grasp
        self.grasp_contact_indicated = False
        initial = self.gripper_position()
        if initial >= g['gripper_close_limit']-g['gripper_min_contact_travel']:
            raise RuntimeError('Gripper has no remaining closing travel; no lift')
        target = initial
        while target < g['gripper_close_limit']-1e-9:
            target = (g['gripper_close_limit'] if g['direct_grasp'] else
                      min(target+g['gripper_close_step'], g['gripper_close_limit']))
            self.get_logger().info(f'GRIPPER CLOSE: target={target:.3f}')
            result = self.command_fingers(target, 'GRIPPER CLOSE')
            if result.stalled and not result.reached_goal:
                if result.position-initial < g['gripper_min_contact_travel']:
                    raise RuntimeError('Gripper stalled without meaningful closure; no lift')
                # A successful stall leaves the old position target active in
                # GripperActionController. Replace it with the contact position.
                held = self.command_fingers(result.position, 'GRIPPER HOLD')
                if not held.reached_goal or held.stalled:
                    raise RuntimeError('Could not hold the observed contact position; no lift')
                self.get_logger().info(f'CONTACT INDICATED: joint={result.position:.3f}; '
                                       'holding position before vertical lift')
                self.grasp_contact_indicated = True
                return result.position
            if (not result.reached_goal or result.stalled or
                    abs(result.position-target) > self.pre['gripper_position_tolerance']):
                raise RuntimeError('Gripper closure result is inconsistent; no lift')
        if g['require_contact_for_lift']:
            raise RuntimeError('Closing limit reached without a contact indication; no lift')
        self.get_logger().warning(
            f'BOUNDED CLOSURE COMPLETE: joint={result.position:.3f}; contact not indicated. '
            f'Proceeding with configured {g["lift_distance"]*1000:.0f} mm test lift; tube retention is unverified')
        return result.position

    def reachable_neighbours(self, top, neighbours, depth=None):
        """Only caps whose tops reach the finger pads' lowest point can block them."""
        depth = self.grasp['grasp_depth'] if depth is None else depth
        floor = top['xyz'][2]-depth-self.grasp['neighbour_height_margin']
        return [other for other in neighbours if other['xyz'][2] >= floor]

    def log_blocking_neighbours(self, chosen, neighbours, error):
        top = chosen['top']
        others = [(math.hypot(o['xyz'][0]-top['xyz'][0], o['xyz'][1]-top['xyz'][1]), o) for o in neighbours
                  if math.dist(top['xyz'], o['xyz']) >= 0.010]
        reachable = [id(o) for o in self.reachable_neighbours(top, neighbours, chosen.get('grasp_depth'))]
        listing = '; '.join(f'#{o.get("id", "?")} at {d*1000:.1f} mm, dZ={(o["xyz"][2]-top["xyz"][2])*1000:+.1f} mm, '
                            f'diameter {o["diameter"]*1000:.1f} mm'
                            + ('' if id(o) in reachable else ' (below fingertips, ignored)')
                            for d, o in sorted(others, key=lambda x: x[0])[:4])
        self.get_logger().warning(f'JAW {chosen["angle_degrees"]:g} deg BLOCKED after close view: {error}. '
                                  f'Nearest neighbours of #{top["id"]}: {listing or "none"}')

    def rotate_to_clear_jaw(self, chosen, neighbours, current, tried):
        """Turn the tool in place above the cap to the best untried clear jaw angle."""
        p, top = self.pre, chosen['top']
        current_yaw = math.atan2(current[1][0], current[0][0])
        rack = self.rack_center
        width_yaw = math.atan2(rack[1][1], rack[0][1])
        options = []
        for degrees in p['jaw_angles_degrees']:
            yaw = nearest_jaw_yaw(width_yaw+math.radians(degrees), current_yaw)
            clearance = self.clearance(top, self.reachable_neighbours(top, neighbours, chosen.get('grasp_depth')), yaw)
            self.get_logger().info(f'JAW RESELECT: {degrees:g} deg -> estimated clearance '
                                   f'{"clear" if math.isinf(clearance) else f"{clearance*1000:.1f} mm"}'
                                   f'{" (already tried)" if degrees in tried else ""}')
            if degrees not in tried and clearance >= p['minimum_clearance']:
                options.append((-round(min(clearance, 1.)/.001), abs(yaw-current_yaw), degrees, yaw, clearance))
        if not options:
            raise RuntimeError('No configured jaw angle clears the neighbours seen in the close view; '
                               'holding above the cap, no descent or closure')
        _, _, degrees, yaw, clearance = min(options)
        tried.add(degrees)
        target = pose_matrix([0., 0., 0., math.pi, 0., yaw])
        for i in range(3):
            target[i][3] = current[i][3]
        floor = max([rack_top_height(self.rack_center, p['rack_size'])]+[cap['xyz'][2] for cap in neighbours])
        self.get_logger().info(f'JAW RESELECT: rotating in place to {degrees:g} deg from rack width '
                               f'(tool yaw change {math.degrees(yaw-current_yaw):+.1f} deg)')
        path = self.linear_plan(self.fresh_state(), target, current, vertical=False,
                                minimum_height=floor+p['minimum_lateral_clearance'])
        self.execute_path(path, target, 'JAW RESELECT ROTATION')
        chosen.update(yaw=yaw, angle_degrees=degrees, clearance=clearance,
                      yaw_turn_degrees=(chosen.get('yaw_turn_degrees') or 0.)+math.degrees(yaw-current_yaw))
        if self.tube_target is not None:
            # Keep the locked target TF (and later close-view updates) on the new jaw yaw.
            self.set_tube_target(chosen, self.tube_target['hover_height'], 'JAW RESELECTED', locked=True)
        self.announce(chosen, 'JAW RESELECTED / REALIGNING', target)
        return self.tool_now()

    def approach_cap(self, chosen, neighbours):
        self.get_logger().info('GRASP: image-based XY alignment -> narrow -> vertical descend -> close -> lift'
                               if self.ibvs['ibvs_enabled'] else
                               ('GRASP: frozen target -> narrow -> vertical descend -> close -> lift'
                                if self.grasp['direct_grasp'] else
                                'GRASP: align with clear camera view -> narrow -> vertical descend -> close -> lift'))
        self.fresh_state()
        if self.ibvs['ibvs_enabled']:
            current, neighbours = self.align_cap_ibvs(chosen, neighbours)
        elif self.grasp['direct_grasp']:
            current = self.tool_now()
            tip = point_in_frame(current, self.pre['tool_to_tip'])
            if math.hypot(tip[0]-chosen['top']['xyz'][0], tip[1]-chosen['top']['xyz'][1]) > self.pre['pose_tolerance']:
                raise RuntimeError('Actual fingertip XY misses the frozen target; no vertical descent')
        else:
            current, neighbours = self.align_cap(chosen, neighbours)
        # Use the actual jaw yaw for the final clearance estimate. The close view
        # can reveal a neighbour the far view missed: try the other jaw angles.
        tried = {chosen['angle_degrees']}
        while True:
            actual = dict(chosen, yaw=math.atan2(current[1][0], current[0][0]))
            try:
                self.contact_clearance(actual, neighbours)
                break
            except ValueError as error:
                if not self.grasp['jaw_reselect_enabled'] or not str(error).startswith('finger clearance'):
                    raise
                self.log_blocking_neighbours(actual, neighbours, error)
                current = self.rotate_to_clear_jaw(chosen, neighbours, current, tried)
                if self.ibvs['ibvs_enabled']:
                    current, neighbours = self.align_cap_ibvs(chosen, neighbours)
        chosen['clearance'] = actual['clearance']
        chosen['grasp_depth'] = actual['grasp_depth']
        self.get_logger().info(f'GRASP DEPTH: {chosen["grasp_depth"]*1000:.1f} mm below cap; '
                               f'exposed height={chosen["top"]["protrusion"]*1000:.1f} mm; '
                               f'surface margin={self.grasp["grasp_surface_margin"]*1000:.1f} mm')
        self.announce(chosen, 'CAP POSE FROZEN / READY FOR DESCENT', current)
        self.narrow_gripper()
        if not self.grasp['direct_grasp']:
            self.pause_and_settle()
        after_entry = self.tool_now()
        if not poses_close(current, after_entry, self.pre['pose_tolerance'], self.pre['angle_tolerance']):
            raise RuntimeError('Tool moved while narrowing the gripper; no descent')
        # The rack/tubes remain stationary. Do not demand a new view through
        # fingers that now occlude the selected cap. Keep the original capture
        # stamp; this frozen target is not relabelled as a fresh measurement.
        current = after_entry
        target = self.grasp_tool_target(current, chosen)
        if target[2][3] >= current[2][3]-self.pre['pose_tolerance']:
            raise RuntimeError('Grasp target is not below the aligned hover; no descent')
        state = self.fresh_state()
        descent = self.linear_plan(state, target, current)
        # Check the full lift on the same IK branch before going into the rack.
        preview_lift = copy.deepcopy(target)
        preview_lift[2][3] += self.grasp['lift_distance']
        self.linear_plan(self.state_after(state, descent), preview_lift, target)
        self.stop_pub.publish(self.pose_stamped(target))
        self.announce(chosen, 'GRASP DESCENT', target)
        self.execute_path(descent, target, 'GRASP DESCENT', vertical=True)
        # Display-only phase; the monitor stops drawing cap circles from here on.
        self.tube_target_phase('GRIPPER CLOSING')
        self.close_to_contact()
        current = self.tool_now()
        lift = copy.deepcopy(current)
        lift[2][3] += self.grasp['lift_distance']
        # Replan using actual arm/gripper feedback after closure.
        path = self.linear_plan(self.fresh_state(), lift, current)
        self.announce(chosen, 'VERTICAL LIFT', lift)
        self.execute_path(path, lift, 'VERTICAL LIFT', vertical=True)
        contact = getattr(self, 'grasp_contact_indicated', False)
        self.announce(chosen, 'LIFT COMPLETE / HOLDING' if contact else
                      'TEST LIFT COMPLETE / RETENTION UNVERIFIED', lift)
        self.get_logger().info(f'LIFT COMPLETE: {self.grasp["lift_distance"]*1000:.0f} mm; '
                               f'contact indicated={contact}; tube retention not verified; '
                               'gripper remains closed; no transport or release commanded')
