"""Adapters that apply a separate speed profile only during free transfers.

Run in a dedicated child process via the fast pipeline launch. The original
motion modules, configuration files, goal cancellation and endpoint checks are
reused. No original files are modified.
"""
import argparse
from contextlib import contextmanager
from functools import partial
import math
from pathlib import Path
import sys

import yaml

from .tube_grasp import TubeGrasp
from .insertion import Insertion
from .cap_validation import DEFAULTS as CAP_DEFAULTS, guarded_detector
from .hardware_pregrasp_motion import IncompleteCartesianPath


def load_profile(filename):
    with open(filename, encoding='utf-8') as stream:
        profile = yaml.safe_load(stream)
    if not isinstance(profile, dict):
        raise ValueError('Transfer speed config must be a YAML mapping')
    result = {}
    for key in ('joint_scaling', 'cartesian_tip_speed'):
        value = profile.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{key} must be finite and positive')
        result[key] = float(value)
    if result['joint_scaling'] > 1:
        raise ValueError('joint_scaling must be in (0, 1]')
    result['source_hover_joint_fallback'] = profile.get('source_hover_joint_fallback', True)
    if type(result['source_hover_joint_fallback']) is not bool:
        raise ValueError('source_hover_joint_fallback must be a bool')
    for section, defaults in (('cap_validation', CAP_DEFAULTS),):
        supplied = profile.get(section, {})
        if not isinstance(supplied, dict) or set(supplied) - set(defaults):
            raise ValueError(f'Invalid {section} settings')
        values = dict(defaults, **supplied)
        for key, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{section}.{key} must be finite and positive')
        result[section] = values
    cap = result['cap_validation']
    if not (cap['minimum_surface_fraction'] <= 1 and cap['minimum_rim_support'] <= 1 and
            type(cap['mesh_hole_limit']) is int and cap['minimum_rack_height_mm'] <= 30 and
            cap['rack_plane_error_mm'] <= 5):
        raise ValueError('Invalid cap validation bounds')
    return result


class TransferTubeGrasp(TubeGrasp):
    """Speed up saved-rack hovers and post-lift presentation only."""

    def __init__(self, *, transfer_profile):
        super().__init__()
        self.transfer_profile = transfer_profile

    @contextmanager
    def transfer_speed(self, label):
        # These dictionaries also serve precision motion, so restore every value
        # before perception, pre-grasp planning, IBVS or descent can begin.
        previous_pose = {key: self.p[key] for key in ('velocity_scaling', 'acceleration_scaling')}
        previous_cartesian = {key: self.grasp[key] for key in ('travel_velocity_scaling', 'travel_tip_speed')}
        scaling = self.transfer_profile['joint_scaling']
        speed = self.transfer_profile['cartesian_tip_speed']
        self.p.update(velocity_scaling=scaling, acceleration_scaling=scaling)
        self.grasp.update(travel_velocity_scaling=scaling, travel_tip_speed=speed)
        self.get_logger().info(f'{label}: transfer joint scaling={scaling:.2f}; Cartesian cap={speed*1000:.0f} mm/s')
        try:
            yield
        finally:
            self.p.update(previous_pose)
            self.grasp.update(previous_cartesian)

    def move(self, matrix, label):
        if label not in ('CAMERA HOVER', 'RACK CENTRE HOVER'):
            return super().move(matrix, label)
        with self.transfer_speed(label):
            if label == 'CAMERA HOVER' and self.grasp['direct_hover_motion']:
                return self.source_marker_transfer(matrix, label)
            return super().move(matrix, label)

    def source_marker_transfer(self, target, label):
        """Try the straight route, then plan to a current-seeded joint goal.

        Only planning failures can select the fallback. Execution is outside the
        try block: a failed/cancelled movement must never trigger another move.
        """
        self.target_pub.publish(self.pose_stamped(target))
        state, start = self.fresh_state(), self.tool_now()
        try:
            path = self.linear_plan(state, target, start, vertical=False)
        except IncompleteCartesianPath as error:
            if not self.transfer_profile['source_hover_joint_fallback']:
                raise
            self.get_logger().warning(
                f'{label}: {error}; planning a collision-checked joint transfer to the same hover target')
            path, state = self.plan_source_hover(target, label)
            self.validate_trajectory(path, state, target)
        if self.p['execute']:
            self.execute_path(path, target, label)
        self.last_motion_label = label
        self.get_logger().info(f'{label}: {"motion verified" if self.p["execute"] else "plan only completed"}')

    def plan_source_hover(self, target, label):
        from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
        from moveit_msgs.srv import GetPositionIK

        if not hasattr(self, 'transfer_ik'):
            self.transfer_ik = self.create_client(GetPositionIK, '/compute_ik')
        state = self.fresh_state()
        request = GetPositionIK.Request()
        ik = request.ik_request
        ik.group_name, ik.ik_link_name = self.p['planning_group'], self.p['tool_link']
        ik.robot_state, ik.pose_stamped, ik.avoid_collisions = state, self.pose_stamped(target), True
        ik.timeout.nanosec = 500_000_000
        solution = self.service_call(self.transfer_ik, request)
        goal = self.goal(target)
        goal.request.start_state = state
        goal.request.planner_id = 'RRTConnectkConfigDefault'
        goal.planning_options.plan_only = True
        if solution.error_code.val == MoveItErrorCodes.SUCCESS:
            values = dict(zip(solution.solution.joint_state.name, solution.solution.joint_state.position))
            names = [f'joint_{i}' for i in range(1, 7)]
            if any(name not in values or not math.isfinite(values[name]) for name in names):
                raise ValueError(f'{label}: IK returned invalid arm joints; no motion sent')
            # Fix the IK branch seeded by actual joints, rather than letting the
            # planner freely sample a different elbow/wrist solution at the goal.
            goal.request.goal_constraints = [Constraints(joint_constraints=[
                JointConstraint(joint_name=name, position=values[name], weight=1.0,
                                tolerance_above=0.001, tolerance_below=0.001)
                for name in names])]
        else:
            self.get_logger().warning(f'{label}: current-seeded IK unavailable; planning the hover pose directly')
        result = self.request_action(self.client, goal, f'{label} JOINT PLAN')
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise ValueError(f'{label}: hover planning failed ({result.error_code.val}); no motion sent')
        return result.planned_trajectory, result.trajectory_start

    def present_to_camera(self):
        # The inherited caller has already completed and verified the slow lift.
        with self.transfer_speed('SCAN POSE TRANSFER'):
            return super().present_to_camera()


class TransferInsertion(Insertion):
    """Speed up the marker transfer; keep the working insertion behavior."""

    def __init__(self, *args, transfer_profile, **kwargs):
        super().__init__(*args, **kwargs)
        self.transfer_profile = transfer_profile
        self.marker_transfer = False

    def sequence(self, marker):
        # The existing sequence makes one free move to the marker, then only
        # localizes/plans. The later slot approach and servo stages run outside
        # this scope and retain the original insertion speed.
        self.marker_transfer = True
        try:
            return super().sequence(marker)
        finally:
            self.marker_transfer = False

    def free_move(self, position, quaternion):
        if not self.marker_transfer:
            return super().free_move(position, quaternion)
        self.check_workspace(position)
        scaling = self.transfer_profile['joint_scaling']
        self.node.get_logger().info(f'DESTINATION ARUCO TRANSFER: joint velocity/acceleration scaling={scaling:.2f}')
        from .insertion_support import common
        self.client.move_to_pose(position, quaternion, common.OMPL, scaling, scaling)
        self.verify(position, quaternion)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('stage', choices=('grasp', 'insertion'))
    parser.add_argument('--transfer-config', required=True)
    options, remaining = parser.parse_known_args()
    profile = load_profile(Path(options.transfer_config).expanduser())
    # Each invocation is a separate process. Substitute its node factory while
    # running the existing main, retaining its tested shutdown/error lifecycle.
    # Restoration also makes importing/calling this adapter safe for tooling.
    replacements = []

    def substitute(module, name, replacement):
        replacements.append((module, name, getattr(module, name)))
        setattr(module, name, replacement)

    if options.stage == 'grasp':
        from . import tube_grasp as workflow
        from . import hardware_tube_top_view as perception
        factory_name, adapter = 'TubeGrasp', TransferTubeGrasp
        substitute(perception, 'detect_silver_tops', partial(
            guarded_detector, perception.detect_silver_tops, profile['cap_validation']))
    else:
        from . import insertion as workflow
        factory_name, adapter = 'Insertion', TransferInsertion
    previous_argv = sys.argv
    substitute(workflow, factory_name, partial(adapter, transfer_profile=profile))
    sys.argv = [previous_argv[0], *remaining]
    try:
        return workflow.main()
    finally:
        for module, name, previous in reversed(replacements):
            setattr(module, name, previous)
        sys.argv = previous_argv


if __name__ == '__main__':
    sys.exit(main())
