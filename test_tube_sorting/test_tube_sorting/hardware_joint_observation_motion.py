"""Posture-preserving observation moves with checked, timed joint interpolation."""
import copy
import hashlib
import math
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes, RobotState, RobotTrajectory
from moveit_msgs.srv import GetPositionFK, GetPositionIK, GetStateValidity
from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint
import yaml

from .rack_geometry import poses_close, quaternion_pose_matrix


def observation_pose_error(actual, target):
    """Return translation distance (m) and relative rotation angle (rad)."""
    position = math.sqrt(sum((actual[i][3]-target[i][3])**2 for i in range(3)))
    trace = sum(actual[i][j]*target[i][j] for i in range(3) for j in range(3))
    angle = math.acos(max(-1., min(1., (trace-1.)/2.)))
    return position, angle


class JointPathBlocked(ValueError):
    pass


class JointObservationMotion:
    def init_joint_observation_motion(self):
        defaults = {'observation_joint_cache_file': '', 'joint_interpolation_step': .01,
                    'joint_goal_tolerance': .01, 'allow_joint_plan_fallback': False}
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.joint_options = {name: self.get_parameter(name).value for name in defaults}
        for name in ['joint_interpolation_step', 'joint_goal_tolerance']:
            value = self.joint_options[name]
            if not math.isfinite(value) or not 0 < value <= .05:
                raise ValueError(f'{name} must be in (0, 0.05] radians')
        if type(self.joint_options['allow_joint_plan_fallback']) is not bool:
            raise ValueError('allow_joint_plan_fallback must be a bool')
        self.arm_joint_names = [f'joint_{index}' for index in range(1, 7)]
        self.observation_joints = None
        self.observation_model = None
        self.create_subscription(JointState, '/joint_states', self.on_observation_joints, qos_profile_sensor_data)
        self.observation_ik = self.create_client(GetPositionIK, '/compute_ik')
        self.observation_fk = self.create_client(GetPositionFK, '/compute_fk')
        self.observation_validity = self.create_client(GetStateValidity, '/check_state_validity')
        self.observation_parameters = self.create_client(GetParameters, '/move_group/get_parameters')
        self.observation_execution = ActionClient(self, ExecuteTrajectory, '/execute_trajectory')

    def on_observation_joints(self, message):
        if (len(message.name) == len(message.position) and
                all(name in message.name for name in self.arm_joint_names) and
                all(math.isfinite(value) for value in message.position)):
            self.observation_joints = message

    def observation_state(self):
        def fresh():
            if self.observation_joints is None:
                return False
            age = (self.get_clock().now().nanoseconds-
                   Time.from_msg(self.observation_joints.header.stamp).nanoseconds)*1e-9
            return 0 <= age <= 1.
        self.wait_until(fresh, self.p['startup_timeout'], 'fresh arm joint feedback')
        return RobotState(joint_state=copy.deepcopy(self.observation_joints), is_diff=False)

    def observation_service(self, client, request):
        self.wait_until(client.service_is_ready, self.p['startup_timeout'], 'MoveIt joint-motion service')
        return self.wait_future(client.call_async(request), self.p['action_timeout'], 'MoveIt joint-motion response')

    def load_observation_model(self):
        if self.observation_model is not None:
            return
        fields = ['max_velocity', 'max_acceleration']
        names = ['robot_description']+[f'robot_description_planning.joint_limits.{joint}.{field}'
                                        for joint in self.arm_joint_names for field in fields]
        response = self.observation_service(self.observation_parameters, GetParameters.Request(names=names))
        description = response.values[0].string_value
        joints = {joint.attrib['name']: joint for joint in ET.fromstring(description).findall('joint')}
        self.observation_model = []
        for index, name in enumerate(self.arm_joint_names):
            joint = joints[name]
            if joint.attrib['type'] != 'revolute':
                raise ValueError(f'{name}: expected a bounded revolute arm joint')
            limit = joint.find('limit').attrib
            velocity, acceleration = response.values[1+2*index:3+2*index]
            velocity = (velocity.double_value if velocity.type == 3 else velocity.integer_value)
            acceleration = (acceleration.double_value if acceleration.type == 3 else acceleration.integer_value)
            bounds = [float(limit['lower']), float(limit['upper']),
                      min(float(limit['velocity']), velocity), acceleration]
            if not all(math.isfinite(v) for v in bounds) or bounds[0] >= bounds[1] or min(bounds[2:]) <= 0:
                self.observation_model = None
                raise ValueError(f'{name}: need valid position, velocity and acceleration limits from MoveIt')
            self.observation_model.append(bounds)
        self.observation_model_hash = hashlib.sha256(description.encode()).hexdigest()

    def arm_positions(self, state):
        positions = dict(zip(state.joint_state.name, state.joint_state.position))
        return [positions[name] for name in self.arm_joint_names]

    def observation_state_at(self, state, positions):
        result = copy.deepcopy(state)
        values = dict(zip(result.joint_state.name, result.joint_state.position))
        values.update(zip(self.arm_joint_names, positions))
        result.joint_state.name, result.joint_state.position = list(values), list(values.values())
        result.joint_state.velocity, result.joint_state.effort = [], []
        return result

    def checked_joint_values(self, values):
        if len(values) != 6 or not all(math.isfinite(v) for v in values):
            raise ValueError('Observation joint positions must contain six finite angles in radians')
        for name, value, (lower, upper, _, _) in zip(self.arm_joint_names, values, self.observation_model):
            if not lower <= value <= upper:
                raise ValueError(f'{name} target {value:.4f} is outside [{lower:.4f}, {upper:.4f}]')
        return list(values)

    def observation_forward_pose(self, state):
        request = GetPositionFK.Request()
        request.header.frame_id = self.p['reference_frame']
        request.fk_link_names, request.robot_state = [self.p['tool_link']], state
        result = self.observation_service(self.observation_fk, request)
        if result.error_code.val != MoveItErrorCodes.SUCCESS or len(result.pose_stamped) != 1:
            raise RuntimeError('Observation forward kinematics failed')
        p, q = result.pose_stamped[0].pose.position, result.pose_stamped[0].pose.orientation
        return quaternion_pose_matrix([p.x, p.y, p.z, q.x, q.y, q.z, q.w])

    def observation_cache(self):
        filename = self.joint_options['observation_joint_cache_file']
        if not filename or not Path(filename).expanduser().exists():
            return {}
        with Path(filename).expanduser().open(encoding='utf-8') as stream:
            document = yaml.safe_load(stream) or {}
        if (document.get('schema_version') != 1 or
                document.get('reference_frame') != self.p['reference_frame'] or
                document.get('tool_link') != self.p['tool_link'] or
                document.get('model_sha256') != self.observation_model_hash):
            return {}
        return document

    def observation_joint_target(self, role, target, state):
        saved = self.observation_cache().get(role, {})
        if saved.get('observation_pose') == list(self.two_racks[f'{role}_observation_pose']):
            values = self.checked_joint_values(saved['joint_positions'])
            pose = self.observation_forward_pose(self.observation_state_at(state, values))
            # The cache must meet the tighter planning goal, leaving margin
            # inside the final verification tolerance for hardware tracking.
            if poses_close(pose, target, self.p['position_tolerance'],
                           self.p['orientation_tolerance']):
                self.get_logger().info(f'{role.upper()}: using saved observation joint configuration')
                return values
            position, angle = observation_pose_error(pose, target)
            self.get_logger().warning(
                f'{role.upper()}: saved observation joints miss the configured pose by '
                f'{position*1000:.2f} mm / {math.degrees(angle):.2f} deg; '
                f'goal limits={self.p["position_tolerance"]*1000:.2f} mm / '
                f'{math.degrees(self.p["orientation_tolerance"]):.2f} deg; '
                'solving fresh IK from the current arm posture')
        current_pose = self.observation_forward_pose(state)
        if poses_close(current_pose, target, self.p['position_tolerance'], self.p['orientation_tolerance']):
            return self.arm_positions(state)
        request = GetPositionIK.Request()
        request.ik_request.group_name = self.p['planning_group']
        request.ik_request.ik_link_name = self.p['tool_link']
        request.ik_request.pose_stamped = self.pose_stamped(target)
        # At destination this seed is the reached SOURCE configuration. Never
        # substitute a fixed joint-1 value or choose the other joints arbitrarily.
        request.ik_request.robot_state = state
        request.ik_request.avoid_collisions = True
        request.ik_request.timeout = Duration(sec=2)
        result = self.observation_service(self.observation_ik, request)
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f'{role.upper()}: no nearby collision-free IK solution, code={result.error_code.val}')
        values = self.checked_joint_values(self.arm_positions(result.solution))
        pose = self.observation_forward_pose(self.observation_state_at(state, values))
        if not poses_close(pose, target, self.p['position_tolerance'], self.p['orientation_tolerance']):
            raise RuntimeError(f'{role.upper()}: IK endpoint does not match the configured observation pose')
        return values

    def save_observation_joints(self, role, state, commanded_positions=None):
        filename = self.joint_options['observation_joint_cache_file']
        if not filename:
            return
        path = Path(filename).expanduser().resolve()
        document = self.observation_cache()
        document.update(schema_version=1, reference_frame=self.p['reference_frame'],
                        tool_link=self.p['tool_link'], model_sha256=self.observation_model_hash)
        reached = self.arm_positions(state)
        # Reusing measured tracking offsets as the next command accumulates
        # drift across runs. Cache the verified command and retain the actual
        # feedback separately for diagnostics.
        document[role] = {'observation_pose': list(self.two_racks[f'{role}_observation_pose']),
                          'joint_positions': list(commanded_positions) if commanded_positions is not None else reached,
                          'reached_joint_positions': reached}
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, encoding='utf-8', delete=False) as stream:
                temporary = stream.name
                yaml.safe_dump(document, stream, sort_keys=False)
            os.replace(temporary, path)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)
        self.get_logger().info(f'Saved verified {role} observation joint configuration to {path}')

    def direct_observation_path(self, state, target, max_joint_speed=None):
        start = self.checked_joint_values(self.arm_positions(state))
        self.checked_joint_values(target)
        delta = [b-a for a, b in zip(start, target)]
        # Quintic blend: zero velocity/acceleration at both ends. Its peak
        # derivatives are 1.875 and 10/sqrt(3), respectively.
        speed_durations = []
        if max_joint_speed is not None:
            if not math.isfinite(max_joint_speed) or max_joint_speed <= 0:
                raise ValueError('max_joint_speed must be finite and positive, radians/second')
            speed_durations = [1.875*abs(d)/max_joint_speed for d in delta]
        duration = max([1.]+speed_durations+[1.875*abs(d)/(limit[2]*self.p['velocity_scaling'])
                             for d, limit in zip(delta, self.observation_model)]+
                       [math.sqrt((10/math.sqrt(3))*abs(d)/(limit[3]*self.p['acceleration_scaling']))
                        for d, limit in zip(delta, self.observation_model)])*1.05
        count = max(2, math.ceil(1.875*max(map(abs, delta))/self.joint_options['joint_interpolation_step']),
                    math.ceil(duration/.1))
        trajectory = RobotTrajectory()
        trajectory.joint_trajectory.joint_names = self.arm_joint_names
        self.get_logger().info(f'Checking direct joint path: {count+1} samples, duration={duration:.1f}s; '
                               f'delta (deg)={[round(math.degrees(d), 2) for d in delta]}')
        for index in range(count+1):
            u = index/count
            blend = 10*u**3-15*u**4+6*u**5
            velocity = 30*u*u*(1-u)**2/duration
            acceleration = (60*u-180*u*u+120*u**3)/(duration*duration)
            positions = [a+blend*d for a, d in zip(start, delta)]
            request = GetStateValidity.Request(robot_state=self.observation_state_at(state, positions),
                                              group_name=self.p['planning_group'])
            result = self.observation_service(self.observation_validity, request)
            if not result.valid:
                contacts = ', '.join(f'{c.contact_body_1}/{c.contact_body_2}' for c in result.contacts[:3])
                raise JointPathBlocked(f'Direct joint path blocked at {100*u:.1f}%'
                                       + (f': {contacts}' if contacts else ' (state rejected by MoveIt)'))
            seconds, nanoseconds = divmod(round(u*duration*1e9), 1_000_000_000)
            trajectory.joint_trajectory.points.append(JointTrajectoryPoint(
                positions=positions, velocities=[velocity*d for d in delta],
                accelerations=[acceleration*d for d in delta],
                time_from_start=Duration(sec=seconds, nanosec=nanoseconds)))
        return trajectory

    def observation_action(self, client, goal, label):
        self.wait_until(client.server_is_ready, self.p['startup_timeout'], f'{label} action server')
        self.send_future = client.send_goal_async(goal)
        self.send_future.add_done_callback(self.late_goal)
        self.active_goal = self.wait_future(self.send_future, self.p['startup_timeout'], f'{label} acknowledgement')
        if not self.active_goal.accepted:
            raise RuntimeError(f'{label}: MoveIt rejected the goal')
        result = self.wait_future(self.active_goal.get_result_async(), self.p['action_timeout'], f'{label} result')
        self.active_goal = self.send_future = None
        if result.status != GoalStatus.STATUS_SUCCEEDED or result.result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f'{label}: MoveIt status={result.status}, error={result.result.error_code.val}')

    def planned_joint_move(self, values, label):
        goal = MoveGroup.Goal()
        goal.request.group_name, goal.request.pipeline_id = self.p['planning_group'], 'ompl'
        goal.request.start_state.is_diff = True
        goal.request.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=name, position=float(position), weight=1.,
                            tolerance_above=self.joint_options['joint_goal_tolerance'],
                            tolerance_below=self.joint_options['joint_goal_tolerance'])
            for name, position in zip(self.arm_joint_names, values)])]
        goal.request.num_planning_attempts, goal.request.allowed_planning_time = 3, self.p['planning_time']
        goal.request.max_velocity_scaling_factor = self.p['velocity_scaling']
        goal.request.max_acceleration_scaling_factor = self.p['acceleration_scaling']
        goal.planning_options.plan_only = not self.p['execute']
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True
        self.observation_action(self.client, goal, label)

    def verify_observation_joints(self, target, label):
        completed, last, count = self.get_clock().now().nanoseconds, -1, 0
        reached = None
        def arrived():
            nonlocal last, count, reached
            message = self.observation_joints
            if message is None:
                return False
            stamp = Time.from_msg(message.header.stamp).nanoseconds
            if stamp <= max(completed, last):
                return False
            last = stamp
            positions = dict(zip(message.name, message.position))
            close = all(abs(positions[name]-value) <= self.joint_options['joint_goal_tolerance']
                        for name, value in zip(self.arm_joint_names, target))
            count = count+1 if close else 0
            if count >= 3:
                reached = RobotState(joint_state=copy.deepcopy(message), is_diff=False)
            return count >= 3
        self.wait_until(arrived, self.p['verification_timeout'], f'{label} fresh final joint positions')
        return reached

    def verify_observation_pose(self, values, target, label):
        """Require three fresh snapshots satisfying both joint and FK goals."""
        completed, last, count = self.get_clock().now().nanoseconds, -1, 0
        reached, errors = None, None

        def arrived():
            nonlocal last, count, reached, errors
            message = self.observation_joints
            if message is None:
                return False
            stamp = Time.from_msg(message.header.stamp).nanoseconds
            if stamp <= max(completed, last):
                return False
            last = stamp
            state = RobotState(joint_state=copy.deepcopy(message), is_diff=False)
            actual = self.observation_forward_pose(state)
            position, angle = observation_pose_error(actual, target)
            joint_error = max(abs(a-b) for a, b in zip(self.arm_positions(state), values))
            errors = (position, angle, joint_error,
                      [(actual[i][3]-target[i][3])*1000 for i in range(3)])
            close = (joint_error <= self.joint_options['joint_goal_tolerance'] and
                     position <= self.p['verification_position_tolerance'] and
                     angle <= self.p['verification_angle_tolerance'])
            count = count+1 if close else 0
            if count >= 3:
                reached = state
            return count >= 3

        try:
            self.wait_until(arrived, self.p['verification_timeout'], f'{label} settled joint/tool pose')
        except RuntimeError as error:
            if errors is None:
                details = 'no fresh post-motion joint/FK samples'
            else:
                position, angle, joint_error, xyz = errors
                details = (f'delta XYZ={[round(v, 2) for v in xyz]} mm; '
                           f'position={position*1000:.2f} mm / '
                           f'{self.p["verification_position_tolerance"]*1000:.2f} mm; '
                           f'angle={math.degrees(angle):.2f} deg / '
                           f'{math.degrees(self.p["verification_angle_tolerance"]):.2f} deg; '
                           f'max joint error={math.degrees(joint_error):.2f} deg')
            raise RuntimeError(f'{label}: observation pose not reached after settling; {details}') from error
        self.get_logger().info(f'{label}: final pose error={errors[0]*1000:.2f} mm / '
                               f'{math.degrees(errors[1]):.2f} deg; fresh joint/FK feedback verified')
        return reached

    def move_observation(self, role, target):
        self.load_observation_model()
        state = self.observation_state()
        values = self.observation_joint_target(role, target, state)
        label = f'{role.upper()} OBSERVATION'
        try:
            trajectory = self.direct_observation_path(state, values)
        except JointPathBlocked as error:
            if not self.joint_options['allow_joint_plan_fallback']:
                raise RuntimeError(f'{error}; no detour executed. Reposition the arm or enable '
                                   'allow_joint_plan_fallback for joint-goal OMPL planning') from error
            self.get_logger().warning(f'{error}; planning a detour to the SAME joint configuration')
            self.planned_joint_move(values, label)
        else:
            if not self.p['execute']:
                self.get_logger().info(f'{label}: direct joint path checked; execution disabled')
                return
            current = self.arm_positions(self.observation_state())
            if any(abs(a-b) > .02 for a, b in zip(current, self.arm_positions(state))):
                raise RuntimeError('Robot moved during path checking; no execution sent')
            self.get_logger().info(f'{label}: executing direct joint path')
            self.observation_action(self.observation_execution,
                                    ExecuteTrajectory.Goal(trajectory=trajectory), label)
        if not self.p['execute']:
            return
        reached = self.verify_observation_pose(values, target, label)
        self.save_observation_joints(role, reached, commanded_positions=values)
        self.get_logger().info(f'{label}: motion verified')
