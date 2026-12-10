"""Camera and motion support for grasping from a saved source-rack snapshot.

This class reads rack localization once. It creates no ArUco detector, performs
no observation-pose motion and never writes or broadcasts rack localization.
"""
import math
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
import yaml
from action_msgs.msg import GoalStatus
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, MoveItErrorCodes, OrientationConstraint, PositionConstraint
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from shape_msgs.msg import SolidPrimitive
from tf2_ros import Buffer, TransformException, TransformListener

from .hardware_rack_cache import CONTEXT_KEYS, validate_cache
from .hardware_rack_geometry import short_end_marker_mount, stack_rack_plates
from .rack_geometry import matrix_quaternion, multiply, poses_close, quaternion_matrix


class HardwareGraspView(Node):
    def __init__(self):
        super().__init__('tube_grasp')
        defaults = {
            'reference_frame': 'base_link', 'tool_link': 'tool_frame',
            'image_topic': '/camera/camera/color/image_raw',
            'camera_info_topic': '/camera/camera/color/camera_info',
            'rack_cache_file': '', 'publish_rack_overlay': True,
            'execute': True, 'camera_height': 0.30, 'camera_yaw_offset': 0.0,
            'planning_group': 'arm', 'move_group_action': '/move_action',
            'velocity_scaling': 0.25, 'acceleration_scaling': 0.20,
            'planning_time': 10.0, 'action_timeout': 120.0, 'startup_timeout': 30.0,
            'settle_seconds': 1.0, 'max_image_age': 0.75,
            'position_tolerance': 0.005, 'orientation_tolerance': 0.03,
            'verification_timeout': 5.0, 'verification_position_tolerance': 0.008,
            'verification_angle_tolerance': 0.05,
            'workspace_min': [-0.70, -0.70, 0.05],
            'workspace_max': [0.70, 0.70, 1.30],
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.p = {name: self.get_parameter(name).value for name in defaults}
        self.validate()
        self.load_saved_rack()
        self.last_overlay_stamp = 0
        self.bridge = CvBridge()
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.client = ActionClient(self, MoveGroup, self.p['move_group_action'])
        self.image = self.info = self.optical_frame = None
        self.active_goal = self.send_future = None
        self.stopping = False
        self.create_subscription(Image, self.p['image_topic'], self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, self.p['camera_info_topic'], self.on_info,
                                 qos_profile_sensor_data)
        self.overlay_pub = self.create_publisher(Image, '~/rack_overlay', qos_profile_sensor_data)
        self.target_pub = self.create_publisher(PoseStamped, '~/tool_target', 10)
        self.camera_pub = self.create_publisher(PoseStamped, '~/camera_target', 10)
        self.create_timer(0.2, self.publish_overlay)

    def validate(self):
        p = self.p
        if self.get_parameter('use_sim_time').value:
            raise ValueError('This hardware node requires use_sim_time=false')
        for name in ['reference_frame', 'tool_link', 'move_group_action', 'planning_group',
                     'image_topic', 'camera_info_topic']:
            if not p[name]:
                raise ValueError(f'Invalid {name}')
        if not p['rack_cache_file']:
            raise ValueError('Set rack_cache_file to the source cache written by rack_localization.launch.py')
        for name in ['camera_height', 'planning_time', 'action_timeout', 'startup_timeout',
                     'max_image_age', 'position_tolerance', 'orientation_tolerance',
                     'verification_timeout', 'verification_position_tolerance',
                     'verification_angle_tolerance']:
            if not math.isfinite(p[name]) or p[name] <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ['velocity_scaling', 'acceleration_scaling']:
            if not 0 < p[name] <= 1:
                raise ValueError(f'{name} must be in (0, 1]')
        if not math.isfinite(p['settle_seconds']) or p['settle_seconds'] < 0 or not math.isfinite(
                p['camera_yaw_offset']):
            raise ValueError('Invalid settle_seconds or camera_yaw_offset')
        for name in ['workspace_min', 'workspace_max']:
            if len(p[name]) != 3 or not all(math.isfinite(v) for v in p[name]):
                raise ValueError(f'{name} must contain finite XYZ')
        if any(lo >= hi for lo, hi in zip(p['workspace_min'], p['workspace_max'])):
            raise ValueError('workspace_min must be below workspace_max')

    def load_saved_rack(self):
        """Read the localizer's poses and geometry together; never update them."""
        path = Path(self.p['rack_cache_file']).expanduser()
        try:
            with path.open(encoding='utf-8') as stream:
                document = yaml.safe_load(stream)
            context = {key: document['context'][key] for key in CONTEXT_KEYS}
            if context['reference_frame'] != self.p['reference_frame']:
                raise ValueError('Saved rack and grasp reference_frame differ')
            frames = [context['marker_frame'], context['rack_frame']]
            if (any(not isinstance(frame, str) or not frame or frame.startswith('/') or
                    any(c.isspace() for c in frame) for frame in frames) or
                    len(set(frames)) != 2 or
                    any(frame in [self.p['reference_frame'], self.p['tool_link']] for frame in frames)):
                raise ValueError('Invalid saved rack frame names')
            self.rack_geometry = stack_rack_plates(
                context['rack_plate_size'], context['rack_plate_bottom_heights'])
            mount = short_end_marker_mount(self.rack_geometry['size'],
                                           context['marker_center_height'], context['marker_standoff'])
            self.saved_marker, self.rack_center = validate_cache(document, context, mount)
        except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
            raise ValueError(f'Cannot read source-rack cache {path}: {error}. '
                             'Run rack_localization.launch.py before grasping.') from error
        # Rack dimensions and frame metadata belong to the localization snapshot,
        # so they cannot silently drift between two editable configuration files.
        self.p.update(context)
        self.get_logger().info(
            f'Loaded source rack (marker ID {context["marker_id"]}) from {path}; '
            'saved marker/rack poses only; no observation motion or ArUco detection')

    def check_workspace(self, matrix):
        xyz = [matrix[i][3] for i in range(3)]
        if not all(math.isfinite(v) and lo <= v <= hi for v, lo, hi in zip(
                xyz, self.p['workspace_min'], self.p['workspace_max'])):
            raise RuntimeError(f'Target XYZ {xyz} is outside configured workspace limits')


    def on_image(self, message):
        self.image = message


    def on_info(self, message):
        self.info = message


    @staticmethod
    def matrix(transform):
        t, q = transform.transform.translation, transform.transform.rotation
        return quaternion_matrix([t.x, t.y, t.z], [q.x, q.y, q.z, q.w])


    def warn(self, message):
        self.get_logger().warning(message, throttle_duration_sec=5.0)


    def wait_until(self, predicate, timeout, description):
        deadline = time.monotonic()+timeout
        while rclpy.ok() and time.monotonic() < deadline:
            if predicate():
                return
            rclpy.spin_once(self, timeout_sec=0.05)
        raise RuntimeError(f'Timed out: {description}')


    def wait_future(self, future, timeout, description):
        self.wait_until(future.done, timeout, description)
        return future.result()


    def settle(self):
        until = time.monotonic()+self.p['settle_seconds']
        while rclpy.ok() and time.monotonic() < until:
            rclpy.spin_once(self, timeout_sec=0.05)
        if not rclpy.ok():
            raise RuntimeError('Shutdown during settling')


    def startup_ready(self):
        if not self.client.server_is_ready():
            self.warn(f'Waiting for MoveIt action {self.p["move_group_action"]}; start hardware bringup')
            return False
        if self.info is None or self.image is None:
            self.warn('Waiting for wrist RGB Image and CameraInfo')
            return False
        if self.image.header.frame_id != self.info.header.frame_id or not self.info.header.frame_id:
            self.warn('Image and CameraInfo must use the same optical frame')
            return False
        if abs((self.get_clock().now()-Time.from_msg(self.image.header.stamp)).nanoseconds)*1e-9 > self.p['max_image_age']:
            self.warn('Waiting for a fresh wrist image; check timestamps and camera streaming')
            return False
        try:
            self.optical_frame = self.info.header.frame_id
            self.tool_camera = self.matrix(self.buffer.lookup_transform(
                self.p['tool_link'], self.optical_frame, Time()))
            self.buffer.lookup_transform(self.p['reference_frame'], self.p['tool_link'], Time())
        except TransformException as error:
            self.warn(f'Waiting for robot and calibrated wrist-camera TF: {error}')
            return False
        return True


    def pose_stamped(self, matrix, stamp=None):
        message = PoseStamped()
        message.header.frame_id = self.p['reference_frame']
        message.header.stamp = stamp if stamp is not None else self.get_clock().now().to_msg()
        message.pose.position.x, message.pose.position.y, message.pose.position.z = [float(matrix[i][3]) for i in range(3)]
        q = matrix_quaternion(matrix)
        message.pose.orientation.x, message.pose.orientation.y, message.pose.orientation.z, message.pose.orientation.w = q
        return message


    def publish_overlay(self):
        """Reproject the frozen rack geometry using each fresh image's camera TF."""
        if not self.p['publish_rack_overlay'] or self.rack_center is None or self.image is None or self.info is None:
            return
        image, info = self.image, self.info
        stamp = Time.from_msg(image.header.stamp)
        if stamp.nanoseconds <= self.last_overlay_stamp:
            return
        if not 0 <= (self.get_clock().now()-stamp).nanoseconds*1e-9 <= self.p['max_image_age']:
            return
        if (image.width, image.height, image.header.frame_id) != (info.width, info.height, info.header.frame_id):
            return
        if image.header.frame_id != self.optical_frame or info.distortion_model not in ['', 'plumb_bob', 'rational_polynomial']:
            return
        try:
            camera_reference = self.matrix(self.buffer.lookup_transform(
                self.optical_frame, self.p['reference_frame'], stamp))
        except TransformException:
            self.warn('Rack overlay waiting for camera TF at image timestamp')
            return
        try:
            intrinsic = np.asarray(info.k, dtype=np.float64).reshape(3, 3)
            distortion = np.asarray(info.d or [0.0]*5, dtype=np.float64)
            if not np.isfinite(intrinsic).all() or not np.isfinite(distortion).all() or min(intrinsic[0, 0], intrinsic[1, 1]) <= 0:
                return
            bgr = self.bridge.imgmsg_to_cv2(image, desired_encoding='bgr8').copy()
            camera_rack = np.asarray(multiply(camera_reference, self.rack_center))
            rotation, translation = cv2.Rodrigues(camera_rack[:3, :3])[0], camera_rack[:3, 3]

            def project(points):
                uv = cv2.projectPoints(points, rotation, translation, intrinsic, distortion)[0].reshape(-1, 2)
                depths = (points @ camera_rack[:3, :3].T + translation)[..., 2]
                return uv, depths

            def draw_edges(points, edges, colour, thickness):
                uv, depths = project(points)
                for a, b in edges:
                    # Skip edges crossing the optical near plane. Clip remaining
                    # lines to the image; never connect behind-camera vertices.
                    if min(depths[a], depths[b]) <= 0.01 or not np.isfinite(uv[[a, b]]).all() or np.max(np.abs(uv[[a, b]])) > 1e8:
                        continue
                    start, end = tuple(int(v) for v in uv[a]), tuple(int(v) for v in uv[b])
                    visible, start, end = cv2.clipLine((0, 0, image.width, image.height), start, end)
                    if visible:
                        cv2.line(bgr, start, end, colour, thickness, cv2.LINE_AA)

            length, width, height = self.rack_geometry['size']
            top_z = height/2  # Upper surface in the rack's geometric-centre frame.
            top_plate = np.asarray([
                [-length/2, -width/2, top_z], [length/2, -width/2, top_z],
                [length/2, width/2, top_z], [-length/2, width/2, top_z],
            ], dtype=np.float64)
            draw_edges(top_plate, [(0, 1), (1, 2), (2, 3), (3, 0)], (0, 220, 0), 2)
            uv, depths = project(np.asarray([[0.0, 0.0, top_z]], dtype=np.float64))
            if depths[0] > 0.01 and np.isfinite(uv[0]).all() and 0 <= uv[0, 0] < image.width and 0 <= uv[0, 1] < image.height:
                centre = tuple(int(v) for v in uv[0])
                cv2.drawMarker(bgr, centre, (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
                cv2.putText(bgr, 'TOP PLATE CENTRE', (max(0, centre[0]-60), max(16, centre[1]-12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
            size = ' x '.join(f'{v*1000:.0f}' for v in [length, width])
            cv2.putText(bgr, f'ESTIMATED TOP PLATE | {size} mm', (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 1, cv2.LINE_AA)
            output = self.bridge.cv2_to_imgmsg(bgr, encoding='bgr8')
            output.header = image.header
            self.overlay_pub.publish(output)
            self.last_overlay_stamp = stamp.nanoseconds
        except (cv2.error, CvBridgeError, ValueError, RuntimeError) as error:
            self.warn(f'Rack overlay could not be drawn: {error}')


    def verify_camera_hover(self, camera):
        if self.p['execute']:
            self.settle()
            actual_camera = self.matrix(self.buffer.lookup_transform(
                self.p['reference_frame'], self.optical_frame, Time()))
            if not poses_close(actual_camera, camera, self.p['verification_position_tolerance'],
                               self.p['verification_angle_tolerance']):
                raise RuntimeError('Final optical pose does not match the camera-centred hover target')


    def goal(self, matrix):
        self.check_workspace(matrix)
        p = self.p
        pose = self.pose_stamped(matrix)
        self.target_pub.publish(pose)
        position = PositionConstraint()
        position.header, position.link_name, position.weight = pose.header, p['tool_link'], 1.0
        position.constraint_region.primitives = [SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[p['position_tolerance']])]
        region = Pose()
        region.position, region.orientation.w = pose.pose.position, 1.0
        position.constraint_region.primitive_poses = [region]
        orientation = OrientationConstraint()
        orientation.header, orientation.link_name = pose.header, p['tool_link']
        orientation.orientation, orientation.weight = pose.pose.orientation, 1.0
        orientation.parameterization = OrientationConstraint.ROTATION_VECTOR
        orientation.absolute_x_axis_tolerance = p['orientation_tolerance']
        orientation.absolute_y_axis_tolerance = p['orientation_tolerance']
        orientation.absolute_z_axis_tolerance = p['orientation_tolerance']
        constraints = Constraints(position_constraints=[position], orientation_constraints=[orientation])
        goal = MoveGroup.Goal()
        goal.request.group_name, goal.request.pipeline_id = p['planning_group'], 'ompl'
        goal.request.start_state.is_diff = True
        goal.request.goal_constraints = [constraints]
        goal.request.num_planning_attempts = 3
        goal.request.allowed_planning_time = p['planning_time']
        goal.request.max_velocity_scaling_factor = p['velocity_scaling']
        goal.request.max_acceleration_scaling_factor = p['acceleration_scaling']
        goal.planning_options.plan_only = not p['execute']
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True
        return goal


    def move(self, matrix, label):
        self.get_logger().info(f'{label}: {self.p["tool_link"]} XYZ={[round(matrix[i][3], 4) for i in range(3)]}, execute={self.p["execute"]}')
        self.send_future = self.client.send_goal_async(self.goal(matrix))
        self.send_future.add_done_callback(self.late_goal)
        self.active_goal = self.wait_future(self.send_future, self.p['startup_timeout'], f'{label} goal acknowledgement')
        if not self.active_goal.accepted:
            raise RuntimeError(f'{label}: MoveIt rejected the goal')
        result = self.wait_future(self.active_goal.get_result_async(), self.p['action_timeout'], f'{label} result')
        self.active_goal = self.send_future = None
        if result.status != GoalStatus.STATUS_SUCCEEDED or result.result.error_code.val != MoveItErrorCodes.SUCCESS:
            error = result.result.error_code
            names = [name for name in dir(MoveItErrorCodes)
                     if name.isupper() and getattr(MoveItErrorCodes, name) == error.val]
            name = names[0] if names else 'UNKNOWN'
            details = '; '.join(str(value) for value in
                                [getattr(error, 'source', ''), getattr(error, 'message', '')] if value)
            hint = ('; current robot start state was rejected; inspect move_group for the '
                    'joint name, reported position and allowed bounds'
                    if error.val == getattr(MoveItErrorCodes, 'START_STATE_INVALID', -26)
                    else '; inspect move_group logs')
            raise RuntimeError(
                f'{label}: MoveIt status={result.status}, error={name} ({error.val})'
                + (f'; {details}' if details else '') + hint)
        if self.p['execute']:
            completed = self.get_clock().now().nanoseconds
            count, last_stamp = 0, -1
            actual = None
            def verified():
                nonlocal count, last_stamp, actual
                try:
                    transform = self.buffer.lookup_transform(self.p['reference_frame'], self.p['tool_link'], Time())
                except TransformException:
                    return False
                stamp = Time.from_msg(transform.header.stamp).nanoseconds
                if stamp <= max(completed, last_stamp):
                    return False
                last_stamp = stamp
                actual = self.matrix(transform)
                count = count+1 if poses_close(actual, matrix, self.p['verification_position_tolerance'],
                                               self.p['verification_angle_tolerance']) else 0
                return count >= 3
            try:
                self.wait_until(verified, self.p['verification_timeout'], f'{label} fresh final tool pose')
            except RuntimeError as error:
                xyz = None if actual is None else [round(actual[i][3], 4) for i in range(3)]
                raise RuntimeError(f'{error}; actual tool XYZ={xyz}; sequence stopped') from error
        self.get_logger().info(f'{label}: {"motion verified" if self.p["execute"] else "plan only completed"}')


    def late_goal(self, future):
        if self.stopping and not future.cancelled() and future.exception() is None:
            handle = future.result()
            if handle.accepted:
                handle.cancel_goal_async()


    def cancel(self):
        self.stopping = True
        if self.active_goal is not None and self.active_goal.accepted:
            future = self.active_goal.cancel_goal_async()
            try:
                self.wait_future(future, 3.0, 'motion cancellation')
            except RuntimeError:
                self.get_logger().warning('MoveIt cancellation was not acknowledged')
        elif self.send_future is not None:
            # Allow a delayed acceptance to arrive and be cancelled by late_goal.
            if self.send_future.done():
                self.late_goal(self.send_future)
            end = time.monotonic()+3.0
            while rclpy.ok() and not self.send_future.done() and time.monotonic() < end:
                rclpy.spin_once(self, timeout_sec=0.05)
