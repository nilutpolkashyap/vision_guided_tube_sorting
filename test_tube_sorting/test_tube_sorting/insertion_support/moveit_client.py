"""Thin, blocking wrappers around MoveIt's move_group action, the gripper action,
and the planning scene service. Call these from a thread other than the one
spinning the node (see insertion.py)."""

import threading
import time

import numpy as np

from control_msgs.action import GripperCommand
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (
    AttachedCollisionObject, CollisionObject, Constraints, MotionPlanRequest,
    JointConstraint, MoveItErrorCodes, OrientationConstraint, PlanningOptions, PlanningScene,
    PositionConstraint, RobotState,
)
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath, GetPositionIK
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

# Free-space move to a joint goal: Pilz PTP (every joint in a straight line from
# the current configuration, synchronised; smallest, predictable motion), and OMPL
# RRTConnect only if the PTP line is not collision-free.
OMPL = ('ompl', '')
PTP = ('pilz_industrial_motion_planner', 'PTP')
RRT_CONNECT = ('ompl', 'RRTConnectkConfigDefault')
# Error codes that mean "the plan was executed and the execution failed" (the arm
# may have moved): never fall back to another planner after these.
_EXECUTION_ERRORS = {MoveItErrorCodes.CONTROL_FAILED, MoveItErrorCodes.TIMED_OUT,
                     MoveItErrorCodes.PREEMPTED}
# Straight line via /compute_cartesian_path + /execute_trajectory (TOTG timing).
# (Pilz LIN was tried first: with KDL on this arm it rejects small IK jumps between
# samples as joint-acceleration violations, even at 2% acceleration scaling.)
CARTESIAN = ('cartesian', '')

# Gen3 Lite arm joint limits (rad), from the URDF. Used to pick well-conditioned
# IK solutions: KDL returns whatever it finds first, and a solution near a limit
# leaves no room for the straight-line moves that follow.
ARM_LIMITS = {'joint_1': 2.68, 'joint_2': 2.61, 'joint_3': 2.61,
              'joint_4': 2.6, 'joint_5': 2.53, 'joint_6': 2.6}

_ERROR_NAMES = {v: k for k, v in vars(MoveItErrorCodes).items()
                if k.isupper() and isinstance(v, int)}


class MotionError(RuntimeError):
    """A plan or execution request failed."""

    def __init__(self, what, code=None):
        self.code = code
        name = _ERROR_NAMES.get(code, code)
        super().__init__(f'{what} failed' + (f' ({name})' if code is not None else ''))


def make_pose(position, quaternion):
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in position)
    (pose.orientation.x, pose.orientation.y,
     pose.orientation.z, pose.orientation.w) = (float(v) for v in quaternion)
    return pose


def _wait(future, timeout):
    done = threading.Event()
    future.add_done_callback(lambda _: done.set())
    if not done.wait(timeout):
        raise TimeoutError('Timed out waiting for a ROS response')
    return future.result()


class MoveItClient:
    def __init__(self, node, group='arm', tip_link='tool_frame', frame='world',
                 gripper_action='/gen3_lite_2f_gripper_controller/gripper_cmd', move_group_action='/move_action'):
        self.node = node
        self.group = group
        self.tip_link = tip_link
        self.frame = frame
        self._move = ActionClient(node, MoveGroup, move_group_action)
        self._gripper = ActionClient(node, GripperCommand, gripper_action)
        self._scene = node.create_client(ApplyPlanningScene, '/apply_planning_scene')
        self._cartesian = node.create_client(GetCartesianPath, '/compute_cartesian_path')
        self._ik = node.create_client(GetPositionIK, '/compute_ik')
        self._rng = np.random.default_rng(0)
        self._execute = ActionClient(node, ExecuteTrajectory, '/execute_trajectory')
        self._joints = {}
        self._joints_lock = threading.Lock()
        node.create_subscription(JointState, '/joint_states', self._on_joints, 10)
        self.last_free_move = {}      # planner + joint travel of the latest free move

    def _on_joints(self, msg):
        with self._joints_lock:
            self._joints.update(zip(msg.name, msg.position))

    def current_joints(self, timeout=2.0):
        """Latest arm joint positions {name: rad}, or None if not received yet."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._joints_lock:
                if all(j in self._joints for j in ARM_LIMITS):
                    return {j: self._joints[j] for j in ARM_LIMITS}
            time.sleep(0.02)
        return None

    def wait_for_servers(self, timeout=60.0):
        for name, ok in [('move_group', self._move.wait_for_server(timeout_sec=timeout)),
                         ('gripper', self._gripper.wait_for_server(timeout_sec=timeout)),
                         ('planning scene', self._scene.wait_for_service(timeout_sec=timeout)),
                         ('cartesian path', self._cartesian.wait_for_service(timeout_sec=timeout)),
                         ('ik', self._ik.wait_for_service(timeout_sec=timeout)),
                         ('execute trajectory', self._execute.wait_for_server(timeout_sec=timeout))]:
            if not ok:
                raise TimeoutError(f'{name} server not available')

    # ------------------------------------------------------------------ motion
    def move_to_pose(self, position, quaternion, planner=OMPL, velocity=0.3, acceleration=0.3,
                     position_tolerance=0.0005, orientation_tolerance=0.005, planning_time=5.0):
        """Plan and execute a move of ``tip_link`` to a world pose. Blocks until done."""
        if planner is CARTESIAN:
            return self.move_linear(position, quaternion, velocity, acceleration)
        if planner is OMPL:
            t0 = time.monotonic()
            joints = self.best_ik(position, quaternion)
            t1 = time.monotonic()
            self.move_to_joints(joints, velocity, acceleration, planning_time)
            m = self.last_free_move
            self._log(f"free move [{m['planner']}]: ik {t1 - t0:.1f}s, plan+execute "
                      f"{time.monotonic() - t1:.1f}s, joint travel {m['travel']:.2f} rad "
                      f"(largest {m['largest']:.2f} rad)")
            return
        pipeline, planner_id = planner
        target = PoseStamped()
        target.header.frame_id = self.frame
        target.pose = make_pose(position, quaternion)

        region = SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[position_tolerance])
        pc = PositionConstraint(header=target.header, link_name=self.tip_link, weight=1.0)
        pc.constraint_region.primitives.append(region)
        pc.constraint_region.primitive_poses.append(target.pose)
        oc = OrientationConstraint(header=target.header, link_name=self.tip_link,
                                   orientation=target.pose.orientation, weight=1.0,
                                   absolute_x_axis_tolerance=orientation_tolerance,
                                   absolute_y_axis_tolerance=orientation_tolerance,
                                   absolute_z_axis_tolerance=orientation_tolerance)

        request = MotionPlanRequest(
            group_name=self.group, pipeline_id=pipeline, planner_id=planner_id,
            num_planning_attempts=5, allowed_planning_time=planning_time,
            max_velocity_scaling_factor=velocity, max_acceleration_scaling_factor=acceleration,
            goal_constraints=[Constraints(position_constraints=[pc], orientation_constraints=[oc])],
        )
        request.start_state.is_diff = True
        goal = MoveGroup.Goal(request=request, planning_options=PlanningOptions(plan_only=False))
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True

        handle = _wait(self._move.send_goal_async(goal), 30.0)
        if not handle.accepted:
            raise MotionError(f'{pipeline}/{planner_id or "default"} goal rejected')
        result = _wait(handle.get_result_async(), 120.0).result
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise MotionError(f'{pipeline}/{planner_id or "default"} move', result.error_code.val)

    def ik_solutions(self, position, quaternion, attempts=12, timeout=0.1, near=None):
        """Collision-free IK solutions for ``tip_link`` ({name: rad} each, duplicates
        removed). Seeds: ``near`` (default: the current joints), then perturbations of
        it, then uniform random seeds -- the arm has several solutions per tool pose."""
        request = GetPositionIK.Request()
        ik = request.ik_request
        ik.group_name, ik.ik_link_name, ik.avoid_collisions = self.group, self.tip_link, True
        ik.pose_stamped.header.frame_id = self.frame
        ik.pose_stamped.pose = make_pose(position, quaternion)
        ik.timeout.nanosec = int(timeout * 1e9)
        solutions = []
        for i in range(attempts):
            seed = RobotState(is_diff=True)
            if i > 0 or near is not None:
                seed.joint_state.name = list(ARM_LIMITS)
                if near is not None and i == 0:
                    seed.joint_state.position = [float(near[j]) for j in ARM_LIMITS]
                elif near is not None and i < attempts // 2:
                    seed.joint_state.position = [
                        float(np.clip(near[j] + self._rng.normal(0, 0.3), -0.95 * lim, 0.95 * lim))
                        for j, lim in ARM_LIMITS.items()]
                else:
                    seed.joint_state.position = [float(self._rng.uniform(-0.8, 0.8) * lim)
                                                 for lim in ARM_LIMITS.values()]
            ik.robot_state = seed
            response = _wait(self._ik.call_async(request), 10.0)
            if response.error_code.val != MoveItErrorCodes.SUCCESS:
                continue
            state = dict(zip(response.solution.joint_state.name, response.solution.joint_state.position))
            q = {j: state[j] for j in ARM_LIMITS}
            if all(joint_travel(q, other)[1] > 1e-3 for other in solutions):
                solutions.append(q)
        return solutions

    def best_ik(self, position, quaternion, attempts=12, timeout=0.1, min_margin=0.3, near=None):
        """Collision-free IK for ``tip_link``, nearest to ``near`` (default: the
        current joints).

        The arm has several IK solutions per tool pose (base turned, elbow up/down,
        wrist flipped). Choosing the nearest keeps free moves short; solutions closer
        than ``min_margin`` rad to a joint limit are used only if there is no other
        (they leave no room for the straight-line moves that follow)."""
        current = near if near is not None else self.current_joints()
        solutions = self.ik_solutions(position, quaternion, attempts, timeout, near=current)
        if not solutions:
            raise MotionError('IK (no collision-free solution)')
        roomy = [s for s in solutions if limit_margin(s) >= min_margin]
        if current is None or not roomy:
            return max(solutions, key=limit_margin)
        return min(roomy, key=lambda s: joint_travel(current, s)[0])

    def move_to_joints(self, joints, velocity=0.3, acceleration=0.3, planning_time=5.0):
        """Plan + execute to a joint-space goal ``{name: position}``: Pilz PTP first,
        OMPL RRTConnect if PTP finds no valid (collision-free) plan."""
        start = self.current_joints()
        try:
            self._joint_goal(joints, PTP, velocity, acceleration, planning_time)
            used = 'ptp'
        except MotionError as error:
            if error.code in _EXECUTION_ERRORS:
                raise                                  # executed and failed: do not re-plan
            self._log(f'PTP not possible ({error}); falling back to OMPL RRTConnect')
            self._joint_goal(joints, RRT_CONNECT, velocity, acceleration, planning_time)
            used = 'ompl'
        end = self.current_joints() or joints
        travel, largest = joint_travel(start, end) if start else (float('nan'), float('nan'))
        self.last_free_move = {'planner': used, 'travel': travel, 'largest': largest}

    def _joint_goal(self, joints, planner, velocity, acceleration, planning_time):
        pipeline, planner_id = planner
        constraints = Constraints(joint_constraints=[
            JointConstraint(joint_name=j, position=float(v), tolerance_above=0.001,
                            tolerance_below=0.001, weight=1.0) for j, v in joints.items()])
        request = MotionPlanRequest(
            group_name=self.group, pipeline_id=pipeline, planner_id=planner_id,
            num_planning_attempts=1 if pipeline != 'ompl' else 5,
            allowed_planning_time=planning_time, max_velocity_scaling_factor=velocity,
            max_acceleration_scaling_factor=acceleration, goal_constraints=[constraints])
        request.start_state.is_diff = True
        goal = MoveGroup.Goal(request=request, planning_options=PlanningOptions(plan_only=False))
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True
        name = planner_id or pipeline
        handle = _wait(self._move.send_goal_async(goal), 30.0)
        if not handle.accepted:
            raise MotionError(f'{name} joint goal rejected')
        result = _wait(handle.get_result_async(), 120.0).result
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise MotionError(f'{name} joint move', result.error_code.val)

    def move_linear(self, position, quaternion, velocity=0.1, acceleration=0.1,
                    avoid_collisions=True, max_cartesian_speed=0.0, max_step=0.002):
        """Straight-line move of ``tip_link`` to a world pose. Blocks until done."""
        request = GetCartesianPath.Request(
            group_name=self.group, link_name=self.tip_link,
            waypoints=[make_pose(position, quaternion)], max_step=max_step,
            jump_threshold=0.0, avoid_collisions=avoid_collisions,
            max_velocity_scaling_factor=velocity, max_acceleration_scaling_factor=acceleration)
        request.header.frame_id = self.frame
        request.start_state.is_diff = True
        if max_cartesian_speed > 0:
            request.cartesian_speed_limited_link = self.tip_link
            request.max_cartesian_speed = max_cartesian_speed
        t0 = time.monotonic()
        response = _wait(self._cartesian.call_async(request), 30.0)
        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            raise MotionError('cartesian path', response.error_code.val)
        if response.fraction < 0.999:
            raise MotionError(f'cartesian path (only {100 * response.fraction:.0f}% feasible'
                              f'{", collision or IK limit" if avoid_collisions else ", IK limit"})')
        handle = _wait(self._execute.send_goal_async(
            ExecuteTrajectory.Goal(trajectory=response.solution)), 30.0)
        if not handle.accepted:
            raise MotionError('execute trajectory goal rejected')
        result = _wait(handle.get_result_async(), 120.0).result
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise MotionError('cartesian execution', result.error_code.val)
        self._log(f'linear: {time.monotonic() - t0:.1f}s')

    def gripper(self, position, max_effort=10.0, timeout=20.0):
        goal = GripperCommand.Goal()
        goal.command.position = float(position)
        goal.command.max_effort = float(max_effort)
        t0 = time.monotonic()
        handle = _wait(self._gripper.send_goal_async(goal), timeout)
        if not handle.accepted:
            raise MotionError('gripper goal rejected')
        result = _wait(handle.get_result_async(), timeout).result
        # allow_stalling=true: a stalled (blocked) gripper is reported as success.
        self._log(f'gripper -> {position:.2f}: {time.monotonic() - t0:.1f}s')
        return result

    def _log(self, text):
        self.node.get_logger().info(text)

    # ------------------------------------------------------------------ planning scene
    def apply(self, world_objects=(), attached=(), check=True):
        scene = PlanningScene(is_diff=True)
        scene.robot_state.is_diff = True
        scene.world.collision_objects.extend(world_objects)
        scene.robot_state.attached_collision_objects.extend(attached)
        response = _wait(self._scene.call_async(ApplyPlanningScene.Request(scene=scene)), 10.0)
        if check and not response.success:
            raise MotionError('apply planning scene')

    def box(self, name, position, quaternion, size):
        return self._object(name, position, quaternion, SolidPrimitive.BOX, list(size))

    def cylinder(self, name, position, quaternion, length, radius):
        """Cylinder whose ``position`` is its geometric centre."""
        return self._object(name, position, quaternion, SolidPrimitive.CYLINDER, [length, radius])

    def remove(self, name):
        obj = CollisionObject(id=name, operation=CollisionObject.REMOVE)
        obj.header.frame_id = self.frame
        return obj

    def _object(self, name, position, quaternion, kind, dims):
        obj = CollisionObject(id=name, operation=CollisionObject.ADD)
        obj.header.frame_id = self.frame
        obj.primitives.append(SolidPrimitive(type=kind, dimensions=[float(d) for d in dims]))
        obj.primitive_poses.append(make_pose(position, quaternion))
        return obj

    def attach(self, name, link, touch_links):
        """Move an existing world object onto ``link`` (keeps its current pose)."""
        aco = AttachedCollisionObject(link_name=link, touch_links=list(touch_links))
        aco.object.id = name
        aco.object.operation = CollisionObject.ADD
        aco.object.header.frame_id = self.frame
        return aco

    def detach(self, name, link):
        aco = AttachedCollisionObject(link_name=link)
        aco.object.id = name
        aco.object.operation = CollisionObject.REMOVE
        return aco


def joint_travel(a, b):
    """(sum, largest) absolute joint change between two {name: rad} configurations."""
    d = [abs(b[j] - a[j]) for j in ARM_LIMITS]
    return float(sum(d)), float(max(d))


def limit_margin(joints):
    """Smallest distance (rad) of any arm joint to its limit."""
    return min(lim - abs(joints[j]) for j, lim in ARM_LIMITS.items())
