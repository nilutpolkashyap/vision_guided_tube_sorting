"""Hardware MoveIt planning/execution helpers for an open-gripper approach."""
import copy
import math

from action_msgs.msg import GoalStatus
from control_msgs.action import GripperCommand
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import MoveItErrorCodes, RobotState
from moveit_msgs.srv import GetCartesianPath, GetPositionFK
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tf2_ros import TransformException

from .hardware_pregrasp_geometry import point_in_frame
from .rack_geometry import poses_close, quaternion_pose_matrix


class IncompleteCartesianPath(ValueError):
    """Cartesian geometry is incomplete; the partial solution must not execute."""


class TrajectoryTimingError(ValueError):
    """A geometric path has no usable, strictly increasing execution times."""


def trajectory_times(trajectory):
    points = trajectory.joint_trajectory.points
    times = [point.time_from_start.sec+point.time_from_start.nanosec*1e-9 for point in points]
    if (len(times) < 2 or not all(math.isfinite(value) for value in times)
            or times[0] < 0 or times[-1] <= 0):
        raise TrajectoryTimingError('Trajectory is not properly timed: '
                                    f'{len(times)} points, first/last={times[:1]}/{times[-1:]} s')
    for index, (a, b) in enumerate(zip(times, times[1:])):
        if b <= a:
            raise TrajectoryTimingError('Trajectory is not properly timed: '
                                        f'points {index}/{index+1} have times {a:.9f}/{b:.9f} s')
    return times


class HardwarePregraspMotion:
    def init_motion(self):
        self.joints, self.joint_stamp = {}, 0
        self.create_subscription(JointState, '/joint_states', self.on_pregrasp_joints, qos_profile_sensor_data)
        self.cartesian = self.create_client(GetCartesianPath, '/compute_cartesian_path')
        self.fk = self.create_client(GetPositionFK, '/compute_fk')
        self.execution = ActionClient(self, ExecuteTrajectory, '/execute_trajectory')
        self.gripper_client = ActionClient(self, GripperCommand, self.pre['gripper_action'])

    def on_pregrasp_joints(self, message):
        self.joints = dict(zip(message.name, message.position))
        self.joint_stamp = Time.from_msg(message.header.stamp).nanoseconds

    def fresh_state(self):
        age = (self.get_clock().now().nanoseconds-self.joint_stamp)*1e-9
        required = [f'joint_{i}' for i in range(1, 7)]
        if not self.pre.get('pregrasp_only', False) or getattr(self, 'grasping', False):
            required.append(self.pre['gripper_joint'])
        if not self.joint_stamp or not 0 <= age <= 1.0 or any(name not in self.joints for name in required):
            raise RuntimeError('Need fresh required joint_states before pre-grasp motion')
        if not all(math.isfinite(self.joints[name]) for name in required):
            raise RuntimeError('Joint feedback contains nonfinite values')
        state = RobotState()
        state.joint_state.name, state.joint_state.position = list(self.joints), list(self.joints.values())
        return state

    def tool_now(self):
        transform = self.buffer.lookup_transform(self.p['reference_frame'], self.p['tool_link'], Time())
        age = (self.get_clock().now()-Time.from_msg(transform.header.stamp)).nanoseconds*1e-9
        if not 0 <= age <= 1.0:
            raise RuntimeError('Tool TF is stale; approach cancelled')
        return self.matrix(transform)

    def service_call(self, client, request):
        self.wait_until(client.service_is_ready, self.p['startup_timeout'], 'MoveIt service readiness')
        return self.wait_future(client.call_async(request), self.p['action_timeout'], 'MoveIt service response')

    def request_action(self, client, goal, label, timeout=None):
        self.wait_until(client.server_is_ready, self.p['startup_timeout'], f'{label} action server')
        self.send_future = client.send_goal_async(goal)
        self.send_future.add_done_callback(self.late_goal)
        self.active_goal = self.wait_future(self.send_future, self.p['startup_timeout'], f'{label} acknowledgement')
        if not self.active_goal.accepted:
            raise RuntimeError(f'{label}: action rejected')
        response = self.wait_future(self.active_goal.get_result_async(),
                                    self.p['action_timeout'] if timeout is None else timeout, f'{label} result')
        self.active_goal = self.send_future = None
        if response.status != GoalStatus.STATUS_SUCCEEDED:
            code = getattr(getattr(response.result, 'error_code', None), 'val', None)
            raise ValueError(f'{label}: status={response.status}, error={code}')
        return response.result

    def plan_pregrasp(self, target):
        goal = self.goal(target)
        goal.planning_options.plan_only = True
        orientation = goal.request.goal_constraints[0].orientation_constraints[0]
        orientation.absolute_x_axis_tolerance = orientation.absolute_y_axis_tolerance = 0.02
        orientation.absolute_z_axis_tolerance = 0.02
        goal.request.goal_constraints[0].position_constraints[0].constraint_region.primitives[0].dimensions = [0.002]
        result = self.request_action(self.client, goal, 'PREGRASP PLAN')
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise ValueError(f'Pregrasp planning failed: {result.error_code.val}')
        return result.planned_trajectory, result.trajectory_start

    def state_after(self, state, trajectory, narrow=False):
        result = copy.deepcopy(state)
        positions = dict(zip(result.joint_state.name, result.joint_state.position))
        points = trajectory.joint_trajectory.points
        if not points:
            raise ValueError('Empty planned trajectory')
        positions.update(zip(trajectory.joint_trajectory.joint_names, points[-1].positions))
        if narrow:
            positions[self.pre['gripper_joint']] = self.pre['gripper_entry_position']
            for mimic in ['left_finger_bottom_joint', 'left_finger_tip_joint', 'right_finger_tip_joint']:
                positions.pop(mimic, None)  # Let MoveIt's joint model recompute mimic positions.
        result.joint_state.name, result.joint_state.position = list(positions), list(positions.values())
        result.joint_state.velocity, result.joint_state.effort = [], []
        result.is_diff = True
        return result

    def fk_pose(self, state):
        request = GetPositionFK.Request()
        request.header.frame_id = self.p['reference_frame']
        request.fk_link_names, request.robot_state = [self.p['tool_link']], state
        response = self.service_call(self.fk, request)
        if response.error_code.val != MoveItErrorCodes.SUCCESS or len(response.pose_stamped) != 1:
            raise ValueError('Planned trajectory FK failed')
        pose = response.pose_stamped[0].pose
        p, q = pose.position, pose.orientation
        return quaternion_pose_matrix([p.x, p.y, p.z, q.x, q.y, q.z, q.w])

    def validate_trajectory(self, trajectory, state, target, linear_start=None, minimum_height=None):
        points = trajectory.joint_trajectory.points
        names = trajectory.joint_trajectory.joint_names
        if len(points) < 2 or not names:
            raise ValueError('Empty or degenerate trajectory')
        times = trajectory_times(trajectory)
        positions = dict(zip(state.joint_state.name, state.joint_state.position))
        poses, previous = [], None
        for point in points:
            if len(point.positions) != len(names) or not all(math.isfinite(v) for v in point.positions):
                raise ValueError('Invalid trajectory joint positions')
            if (any(len(values) not in [0, len(names)] for values in [point.velocities, point.accelerations]) or
                    not all(math.isfinite(v) for v in [*point.velocities, *point.accelerations])):
                raise ValueError('Invalid trajectory velocity/acceleration')
            if previous is not None and max(abs(a-b) for a, b in zip(point.positions, previous)) > self.pre['max_joint_step']:
                raise ValueError('Trajectory contains a joint jump')
            previous = point.positions
            positions.update(zip(names, point.positions))
            sample = RobotState(is_diff=True)
            sample.joint_state.name, sample.joint_state.position = list(positions), list(positions.values())
            pose = self.fk_pose(sample)
            poses.append(pose)
            if minimum_height is not None and self.lowest_gripper_height(pose) < minimum_height:
                raise ValueError('Planned lateral/orientation move dips too close to observed tube tops')
            if linear_start is not None:
                orientation_reference = copy.deepcopy(linear_start)
                for axis in range(3):
                    orientation_reference[axis][3] = pose[axis][3]
                if (math.hypot(pose[0][3]-linear_start[0][3], pose[1][3]-linear_start[1][3]) > self.pre['vertical_xy_tolerance'] or
                        not poses_close(pose, orientation_reference, 1e-6, self.pre['angle_tolerance'])):
                    raise ValueError('Cartesian path did not preserve vertical XY/orientation')
                lower, upper = sorted([linear_start[2][3], target[2][3]])
                if not lower-0.001 <= pose[2][3] <= upper+0.001:
                    raise ValueError('Vertical trajectory overshoots its requested range')
                direction = 1 if target[2][3] >= linear_start[2][3] else -1
                previous_z = linear_start[2][3] if len(poses) == 1 else poses[-2][2][3]
                if direction*(pose[2][3]-previous_z) < -0.001:
                    raise ValueError('Vertical trajectory reverses its requested direction')
        if not poses_close(poses[-1], target, self.pre['pose_tolerance'], self.pre['angle_tolerance']):
            raise ValueError('Planned IK endpoint misses requested tool pose')
        return times, poses

    def lowest_gripper_height(self, tool):
        low, high = self.pre['gripper_box_min'], self.pre['gripper_box_max']
        return min(point_in_frame(tool, [x, y, z])[2] for x in [low[0], high[0]]
                   for y in [low[1], high[1]] for z in [low[2], high[2]])

    def linear_plan(self, state, target, start, vertical=True, minimum_height=None,
                    velocity_scaling=None, maximum_tip_speed=None):
        scaling = self.pre['cartesian_scaling'] if velocity_scaling is None else velocity_scaling
        tip_speed = self.pre['maximum_tip_speed'] if maximum_tip_speed is None else maximum_tip_speed
        if not math.isfinite(scaling) or not 0 < scaling <= 1:
            raise ValueError('Cartesian velocity scaling must be in (0, 1]')
        if not math.isfinite(tip_speed) or tip_speed <= 0:
            raise ValueError('Cartesian tip speed must be finite and positive')
        self.check_workspace(target)
        request = GetCartesianPath.Request()
        request.header.frame_id = self.p['reference_frame']
        request.group_name, request.link_name = self.p['planning_group'], self.p['tool_link']
        request.start_state = state
        request.waypoints = [self.pose_stamped(target).pose]
        request.max_step, request.avoid_collisions = self.pre['cartesian_step'], True
        request.jump_threshold = 2.0
        if hasattr(request, 'revolute_jump_threshold'):
            request.revolute_jump_threshold = self.pre['max_joint_step']
        scaled = hasattr(request, 'max_velocity_scaling_factor')
        if scaled:
            request.max_velocity_scaling_factor = scaling
            request.max_acceleration_scaling_factor = scaling
        # MoveIt can report fraction=1 and SUCCESS even when TOTG fails and
        # leaves all times at zero. Recompute the plan, never execute that path.
        # Full-limit timing followed by uniform slowing can recover low-scaling
        # integration failures; a finer geometric sample is the last attempt.
        attempts = [(scaling if scaled else 1.0, request.max_step)]
        if scaled and scaling < 1.0:
            attempts.append((1.0, request.max_step))
        attempts.append((1.0, request.max_step/2))
        for index, (timing_scaling, step) in enumerate(attempts):
            request.max_step = step
            if scaled:
                request.max_velocity_scaling_factor = timing_scaling
                request.max_acceleration_scaling_factor = timing_scaling
            result = self.service_call(self.cartesian, request)
            if (result.error_code.val != MoveItErrorCodes.SUCCESS or not math.isfinite(result.fraction)
                    or not 0.999999 <= result.fraction <= 1.000001):
                raise IncompleteCartesianPath(
                    f'Incomplete Cartesian path ({result.fraction:.3f}); no motion sent')
            trajectory = result.solution
            try:
                times, poses = self.validate_trajectory(
                    trajectory, state, target, start if vertical else None, minimum_height)
                break
            except TrajectoryTimingError as error:
                if index == len(attempts)-1:
                    raise
                self.get_logger().warning(
                    f'{error}; recomputing Cartesian timing, then slowing to configured limits; no motion sent')
        # Slow the already time-parameterized path uniformly. Never speed it up.
        # t'=k*t divides velocity by k and acceleration by k^2. Choosing
        # k>=timing_scaling/scaling respects BOTH configured scaled limits.
        scale = max(1.0, timing_scaling/scaling)
        for i in range(1, len(poses)):
            distance = math.dist([poses[i][j][3] for j in range(3)], [poses[i-1][j][3] for j in range(3)])
            scale = max(scale, distance/(times[i]-times[i-1])/tip_speed)
        for point in trajectory.joint_trajectory.points:
            seconds = point.time_from_start.sec+point.time_from_start.nanosec*1e-9
            point.time_from_start.sec, point.time_from_start.nanosec = divmod(int(round(seconds*scale*1e9)), 1_000_000_000)
            point.velocities = [value/scale for value in point.velocities]
            point.accelerations = [value/(scale*scale) for value in point.accelerations]
        final_times = trajectory_times(trajectory)
        if index:
            self.get_logger().info(f'Cartesian timing recovered after {index+1} planning attempts; '
                                   f'duration={final_times[-1]:.1f}s at configured speed limits')
        return trajectory

    def execute_path(self, trajectory, target, label, vertical=False):
        if not self.p['execute']:
            raise RuntimeError('Execution is disabled; no trajectory sent')
        # Reject a plan if another controller/user has changed its start state.
        state = self.fresh_state()
        current = dict(zip(state.joint_state.name, state.joint_state.position))
        first = trajectory.joint_trajectory.points[0]
        if any(abs(current[name]-value) > 0.04 for name, value in zip(
                trajectory.joint_trajectory.joint_names, first.positions)):
            raise RuntimeError(f'{label}: robot moved since planning; no execution sent')
        self.get_logger().info(f'{label}: executing checked trajectory')
        result = self.request_action(self.execution, ExecuteTrajectory.Goal(trajectory=trajectory), label)
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f'{label}: execution error {result.error_code.val}')
        completed = self.get_clock().now().nanoseconds
        count, last = 0, -1
        def arrived():
            nonlocal count, last
            try:
                transform = self.buffer.lookup_transform(self.p['reference_frame'], self.p['tool_link'], Time())
            except TransformException:
                return False
            stamp = Time.from_msg(transform.header.stamp).nanoseconds
            if stamp <= max(completed, last):
                return False
            last = stamp
            actual = self.matrix(transform)
            close = poses_close(actual, target, self.pre['pose_tolerance'], self.pre['angle_tolerance'])
            if vertical:
                close &= math.hypot(actual[0][3]-target[0][3], actual[1][3]-target[1][3]) <= self.pre['vertical_xy_tolerance']
            count = count+1 if close else 0
            return count >= 3
        self.wait_until(arrived, self.pre['pregrasp_verification_timeout'], f'{label} fresh final tool verification')

    def narrow_gripper(self):
        if not self.p['execute']:
            raise RuntimeError('Execution is disabled; no gripper command sent')
        goal = GripperCommand.Goal()
        goal.command.position = self.pre['gripper_entry_position']
        goal.command.max_effort = self.pre['gripper_effort']
        result = self.request_action(self.gripper_client, goal, 'NARROW OPENING')
        if (not result.reached_goal or result.stalled or not math.isfinite(result.position) or
                abs(result.position-goal.command.position) > self.pre['gripper_position_tolerance']):
            raise RuntimeError('Gripper did not reach its free-space entry position; no descent')
        def finger_ready():
            state = self.fresh_state()
            positions = dict(zip(state.joint_state.name, state.joint_state.position))
            return abs(positions[self.pre['gripper_joint']]-goal.command.position) <= self.pre['gripper_position_tolerance']
        self.wait_until(finger_ready, self.pre['pregrasp_verification_timeout'], 'narrow-opening joint feedback')
