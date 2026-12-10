#!/usr/bin/env python3
"""Grasp one tube from saved source-rack data, lift and move to the scan pose."""
import math

import rclpy
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
from rclpy.signals import SignalHandlerOptions

from .hardware_tube_grasp import HardwareTubeGrasp
from .hardware_marker_geometry import camera_hover_target
from .hardware_rack_geometry import rack_hover_target
from .rack_geometry import quaternion_pose_matrix


class SequenceComplete(Exception):
    """Unwind the inherited keep-alive workflow after this single pick/scan."""


class TubeGrasp(HardwareTubeGrasp):
    def __init__(self):
        super().__init__()
        defaults = {
            'camera_presentation_enabled': False,
            'camera_presentation_mode': 'pose',
            'camera_presentation_pose': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            'scan_joint_positions': [0.02819, -0.6271, 0.5156, -1.5385, -1.9538, -1.5784],
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.presentation = {name: self.get_parameter(name).value for name in defaults}
        self.validate_presentation()

    def validate_presentation(self):
        if type(self.presentation['camera_presentation_enabled']) is not bool:
            raise ValueError('camera_presentation_enabled must be a bool')
        if self.presentation['camera_presentation_mode'] not in ('joints', 'pose'):
            raise ValueError('camera_presentation_mode must be joints or pose')
        values = self.presentation['scan_joint_positions']
        if len(values) != 6 or not all(math.isfinite(value) for value in values):
            raise ValueError('scan_joint_positions must contain six finite joint angles in radians')
        self.presentation_target = quaternion_pose_matrix(self.presentation['camera_presentation_pose'])
        if (self.presentation['camera_presentation_enabled'] and
                self.presentation['camera_presentation_mode'] == 'pose'):
            self.check_workspace(self.presentation_target)

    def approach_cap(self, chosen, neighbours):
        # The parent's return means the vertical lift has completed and verified.
        # Any descent, closure or lift exception prevents the camera transfer.
        super().approach_cap(chosen, neighbours)
        self.present_to_camera()
        self.top_enabled = False
        # The parent would otherwise enable cap detection again and spin.
        # Finish the single grasp/transport sequence here.
        raise SequenceComplete

    def present_to_camera(self):
        if not self.presentation['camera_presentation_enabled']:
            self.get_logger().info('Camera presentation disabled; holding at the lifted pose')
            return
        if not self.p['execute']:
            raise RuntimeError('Execution is disabled; no camera presentation sent')
        self.tube_target_phase('MOVING TO SCANNER CAMERA / HOLDING TUBE')
        if self.presentation['camera_presentation_mode'] == 'joints':
            self.move_to_scan_joints()
        else:
            target, start = self.presentation_target, self.tool_now()
            self.get_logger().info(
                f'SCAN POSE: {self.p["tool_link"]} target in {self.p["reference_frame"]}: '
                f'{self.presentation["camera_presentation_pose"]}; keeping the gripper closed')
            path = self.linear_plan(self.fresh_state(), target, start, vertical=False)
            self.execute_path(path, target, 'CAMERA PRESENTATION')
        self.tube_target_phase('AT SCANNER CAMERA / HOLDING TUBE')
        self.get_logger().info('SCAN POSE reached; holding tube with the gripper closed')

    def move_to_scan_joints(self):
        """Move only the arm to the taught scan joints after the verified lift."""
        values = self.presentation['scan_joint_positions']
        names = [f'joint_{index}' for index in range(1, 7)]
        planning_tolerance, arrival_tolerance = 0.001, 0.015
        self.get_logger().info(f'SCAN POSE: arm joint target (rad)={list(values)}; '
                               'keeping the gripper closed')
        goal = MoveGroup.Goal()
        goal.request.group_name, goal.request.pipeline_id = self.p['planning_group'], 'ompl'
        state = self.fresh_state()
        goal.request.start_state = state
        goal.request.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=name, position=float(value), weight=1.,
                            tolerance_above=planning_tolerance, tolerance_below=planning_tolerance)
            for name, value in zip(names, values)])]
        goal.request.num_planning_attempts = 3
        goal.request.allowed_planning_time = self.p['planning_time']
        goal.request.max_velocity_scaling_factor = self.p['velocity_scaling']
        goal.request.max_acceleration_scaling_factor = self.p['acceleration_scaling']
        goal.planning_options.plan_only = True
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True
        result = self.request_action(self.client, goal, 'SCAN POSE PLAN')
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f'SCAN POSE: MoveIt error={result.error_code.val}')
        path = result.planned_trajectory
        if not path.joint_trajectory.points:
            raise RuntimeError('SCAN POSE: MoveIt returned an empty plan')
        planned = dict(zip(path.joint_trajectory.joint_names, path.joint_trajectory.points[-1].positions))
        if (any(name not in planned or not math.isfinite(planned[name]) for name in names) or
                any(abs(planned[name]-value) > planning_tolerance+1e-6 for name, value in zip(names, values))):
            raise RuntimeError('SCAN POSE: planned endpoint misses the configured joints; no execution sent')
        # Verify what was actually planned, rather than comparing measured
        # feedback with an independently sampled nominal constraint centre.
        target = self.fk_pose(self.state_after(state, path))
        self.check_workspace(target)
        self.execute_path(path, target, 'SCAN POSE')
        completed, last, count = self.get_clock().now().nanoseconds, -1, 0

        def arrived():
            nonlocal last, count
            state = self.fresh_state()
            if self.joint_stamp <= max(completed, last):
                return False
            last = self.joint_stamp
            positions = dict(zip(state.joint_state.name, state.joint_state.position))
            close = all(abs(positions[name]-planned[name]) <= arrival_tolerance for name in names)
            count = count+1 if close else 0
            return count >= 3

        self.wait_until(arrived, self.pre['pregrasp_verification_timeout'], 'SCAN POSE fresh final joint positions')
        self.get_logger().info('SCAN POSE: planned endpoint and fresh arm feedback verified')


    def run(self):
        self.get_logger().info(
            'Saved source rack -> marker hover -> rack-centre hover -> RGB-D selection '
            '-> IBVS -> grasp -> vertical lift -> scan pose; localization is separate')
        self.wait_until(self.startup_ready, self.p['startup_timeout'],
                        'MoveIt, camera and wrist-camera TF readiness')
        target, camera = camera_hover_target(
            self.saved_marker, self.tool_camera, self.p['camera_height'], self.p['camera_yaw_offset'])
        self.check_workspace(camera)
        self.camera_pub.publish(self.pose_stamped(camera))
        self.move(target, 'CAMERA HOVER')
        self.verify_camera_hover(camera)
        if not self.p['execute']:
            self.get_logger().info('Marker-hover plan preview complete; no grasp or gripper command sent')
            return
        target, camera = rack_hover_target(self.rack_center, camera, self.tool_camera)
        self.check_workspace(camera)
        self.camera_pub.publish(self.pose_stamped(camera))
        self.move(target, 'RACK CENTRE HOVER')
        # The inherited gate starts tube perception/grasp after the hover verifies.
        self.verify_camera_hover(camera)


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = TubeGrasp()
        node.run()
    except SequenceComplete:
        node.get_logger().info('Sequence complete; stopping node with the gripper held closed')
    except KeyboardInterrupt:
        if node is not None:
            node.cancel()
        raise SystemExit(130)
    except Exception as error:
        if node is None:
            print(f'Tube grasp configuration error: {error}')
            raise SystemExit(1) from error
        node.get_logger().error(f'GRASP STOPPED: {error}; no automatic motion retry or release')
        node.motion_stopped_reason = str(error)
        node.cancel()
        node.tube_target_phase('MOTION STOPPED / NODE EXITING')
        node.top_enabled = False
        raise SystemExit(1) from error
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
