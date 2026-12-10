#!/usr/bin/env python3
"""Observe silver tube tops with RGB-D after the saved-rack hover."""

from collections import Counter
import json
import math
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridgeError
from geometry_msgs.msg import Pose, PoseArray
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformException

from .hardware_grasp_view import HardwareGraspView
from .rack_geometry import multiply, poses_close, quaternion_matrix
from .silver_top_geometry import TopTracker, depth_scale, detect_silver_tops, normal_quaternion


class HardwareTubeTopView(HardwareGraspView):
    """Reuse the working motion unchanged; enable new perception after final hover."""
    def __init__(self):
        super().__init__()
        defaults = {
            'depth_topic': '/camera/camera/aligned_depth_to_color/image_raw',
            'depth_info_topic': '/camera/camera/aligned_depth_to_color/camera_info',
            'top_detection_rate': 3.0, 'sync_slop': 0.04,
            'tube_diameter': 0.028, 'diameter_tolerance': 0.008,
            'silver_saturation_max': 90, 'silver_value_min': 65,
            'silver_fraction_min': 0.45, 'min_depth': 0.07, 'max_depth': 0.60,
            'depth_band': 0.008, 'plane_max_error': 0.004, 'plane_min_inlier_fraction': 0.60,
            'min_depth_points': 25, 'min_valid_depth_fraction': 0.25,
            'max_cap_tilt': 60.0, 'require_protrusion': True, 'min_protrusion': 0.004,
            'hough_edge_threshold': 100.0, 'hough_vote_threshold': 24.0,
            'max_candidates': 100, 'top_stable_samples': 3,
            'proposal_image_max_side': 640, 'plane_sample_limit': 400,
            'depth_proposal_layers': 12,
            'top_stability_tolerance': 0.005, 'top_max_capture_gap': 1.5,
            'image_roi': [0, 0, 0, 0],
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.top = {name: self.get_parameter(name).value for name in defaults}
        self.validate_top()
        self.top_enabled = False
        self.top_enabled_since = 0
        self.latest_pair = self.aligned_info = None
        self.last_top_stamp = 0
        self.top_capture_rgb = None
        self.top_last_frame_id = ''
        self.top_outputs_expired = False
        self.last_motion_label = ''
        self.tracker = TopTracker(self.top['top_stable_samples'], self.top['top_stability_tolerance'],
                                  self.top['top_max_capture_gap'])
        self.create_subscription(CameraInfo, self.top['depth_info_topic'], self.on_aligned_info,
                                 qos_profile_sensor_data)
        # A one-message subscriber queue drops unmatched RGB/depth frames while
        # cap fitting occupies this executor. Keep a small matching buffer;
        # processing still selects fresh pairs and enforces max_image_age.
        latest_image_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT,
                                     durability=DurabilityPolicy.VOLATILE)
        self.rgb_sub = Subscriber(self, Image, self.p['image_topic'], qos_profile=latest_image_qos)
        self.depth_sub = Subscriber(self, Image, self.top['depth_topic'], qos_profile=latest_image_qos)
        self.rgbd_sync = ApproximateTimeSynchronizer([self.rgb_sub, self.depth_sub], queue_size=10,
                                                    slop=self.top['sync_slop'])
        self.rgbd_sync.registerCallback(self.on_rgbd)
        # A reliable publisher also serves best-effort subscribers. RViz Image
        # displays default to reliable and could not subscribe to the old stream.
        self.top_debug_pub = self.create_publisher(Image, '~/tube_tops_image', 1)
        self.silver_pub = self.create_publisher(Image, '~/silver_mask', 1)
        self.last_debug_stamp = 0
        self.camera_tops_pub = self.create_publisher(PoseArray, '~/tops_camera', 10)
        self.base_tops_pub = self.create_publisher(PoseArray, '~/tops_base', 10)
        self.top_markers_pub = self.create_publisher(MarkerArray, '~/top_markers', 10)
        self.results_pub = self.create_publisher(String, '~/detections', 10)
        self.create_timer(1/self.top['top_detection_rate'], self.process_tops)
        self.create_timer(0.2, self.publish_camera_preview)
        self.get_logger().info(
            f'Silver cap detector ready: diameter {self.top["tube_diameter"]*1000:.0f} mm; '
            f'aligned depth {self.top["depth_topic"]}; detection starts after rack hover')

    def validate_top(self):
        p = self.top
        for name in ['top_detection_rate', 'sync_slop', 'tube_diameter', 'diameter_tolerance',
                     'min_depth', 'max_depth', 'depth_band', 'plane_max_error', 'min_protrusion',
                     'hough_edge_threshold', 'hough_vote_threshold', 'top_stability_tolerance',
                     'top_max_capture_gap']:
            if not math.isfinite(p[name]) or p[name] <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if p['diameter_tolerance'] >= p['tube_diameter'] or p['min_depth'] >= p['max_depth']:
            raise ValueError('Invalid diameter/depth range')
        for name in ['silver_saturation_max', 'silver_value_min']:
            if not 0 <= p[name] <= 255:
                raise ValueError(f'{name} must be in 0..255')
        for name in ['silver_fraction_min', 'min_valid_depth_fraction']:
            if not 0 < p[name] <= 1:
                raise ValueError(f'{name} must be in (0, 1]')
        if not math.isfinite(p['plane_min_inlier_fraction']) or not .5 < p['plane_min_inlier_fraction'] <= 1:
            raise ValueError('plane_min_inlier_fraction must require a majority in (0.5, 1]')
        if not 0 < p['max_cap_tilt'] < 80 or p['min_depth_points'] < 3:
            raise ValueError('Invalid cap tilt or minimum depth point count')
        if (p['top_stable_samples'] < 2 or p['max_candidates'] < 1 or
                type(p['proposal_image_max_side']) is not int or p['proposal_image_max_side'] < 160 or
                type(p['plane_sample_limit']) is not int or p['plane_sample_limit'] < p['min_depth_points'] or
                type(p['depth_proposal_layers']) is not int or
                not 1 <= p['depth_proposal_layers'] <= 32):
            raise ValueError('Need >=2 stable samples, >=1 candidate, integer proposal side >=160, '
                             'plane sample limit >= minimum depth points, and 1..32 depth layers')
        roi = p['image_roi']
        if len(roi) != 4 or any(type(v) is not int or v < 0 for v in roi):
            raise ValueError('image_roi must be nonnegative integer [x, y, width, height]')
        if roi != [0, 0, 0, 0] and (roi[2] == 0 or roi[3] == 0):
            raise ValueError('image_roi must have positive width and height')
        if not p['depth_topic'] or not p['depth_info_topic']:
            raise ValueError('Aligned depth and CameraInfo topics are required')

    def move(self, matrix, label):
        super().move(matrix, label)
        self.last_motion_label = label

    def verify_camera_hover(self, camera):
        super().verify_camera_hover(camera)
        if self.last_motion_label == 'RACK CENTRE HOVER' and self.p['execute']:
            self.enable_top_detection()

    def enable_top_detection(self):
        self.latest_pair = None
        self.last_top_stamp = 0
        self.top_outputs_expired = False
        self.tracker.reset()
        self.top_enabled_since = self.get_clock().now().nanoseconds
        self.top_enabled = True
        self.get_logger().info(
            'Silver tube-top RGB-D detection enabled. '
            'Camera poses are independent of hand-eye TF; base poses still depend on its accuracy.')

    def publish_camera_preview(self):
        """Keep the image topic alive during pauses without stale detection circles."""
        image = self.image
        if image is None:
            return
        stamp = Time.from_msg(image.header.stamp).nanoseconds
        now = self.get_clock().now().nanoseconds
        if not 0 <= (now-stamp)*1e-9 <= self.p['max_image_age']:
            return
        if self.top_enabled and (now-self.last_debug_stamp)*1e-9 < 1.0:
            return
        try:
            debug = self.bridge.imgmsg_to_cv2(image, desired_encoding='bgr8').copy()
            label = 'DETECTION PAUSED / MOTION' if not self.top_enabled else 'WAITING FOR VALID RGB-D'
            if getattr(self, 'motion_stopped_reason', ''):
                label = 'MOTION STOPPED / INSPECTION ONLY - RESTART TO PICK'
            cv2.putText(debug, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 255), 1, cv2.LINE_AA)
            output = self.bridge.cv2_to_imgmsg(debug, encoding='bgr8')
            output.header = image.header
            self.top_debug_pub.publish(output)
        except (CvBridgeError, cv2.error) as error:
            self.warn(f'Camera preview: {error}')


    def on_aligned_info(self, message):
        self.aligned_info = message

    def on_rgbd(self, rgb, depth):
        if self.top_enabled:
            stamps = [Time.from_msg(message.header.stamp).nanoseconds for message in [rgb, depth]]
            if min(stamps) > self.top_enabled_since:
                self.latest_pair = (rgb, depth)

    def publish_empty(self, stamp, optical_frame):
        camera = PoseArray()
        camera.header.stamp, camera.header.frame_id = stamp, optical_frame
        self.camera_tops_pub.publish(camera)
        # Empty base observations invalidate earlier detections even when TF is absent.
        base = PoseArray()
        base.header.stamp, base.header.frame_id = stamp, self.p['reference_frame']
        self.base_tops_pub.publish(base)
        self.top_markers_pub.publish(MarkerArray(markers=[Marker(action=Marker.DELETEALL)]))
        self.results_pub.publish(String(data=json.dumps({
            'stamp': {'sec': stamp.sec, 'nanosec': stamp.nanosec},
            'camera_frame': optical_frame, 'reference_frame': self.p['reference_frame'],
            'status': 'no_valid_fresh_rgbd', 'detections': []})))

    def process_tops(self):
        if not self.top_enabled:
            return
        if self.latest_pair is None:
            now = self.get_clock().now().nanoseconds
            last_capture = self.last_top_stamp or self.top_enabled_since
            # An empty queue between ordinary timer ticks is not a lost stream.
            if (now-last_capture)*1e-9 <= self.p['max_image_age']:
                return
            if (self.last_top_stamp and not self.top_outputs_expired and
                    (now-self.last_top_stamp)*1e-9 > self.p['max_image_age']):
                self.tracker.tracks.clear()
                self.publish_empty(self.get_clock().now().to_msg(), self.top_last_frame_id)
                self.top_outputs_expired = True
            self.warn('Tube tops: waiting for fresh synchronized RGB + colour-aligned depth images')
            return
        if self.info is None or self.aligned_info is None:
            self.warn('Tube tops: waiting for colour and aligned-depth CameraInfo')
            return
        rgb, depth = self.latest_pair
        info, dinfo = self.info, self.aligned_info
        stamp = Time.from_msg(rgb.header.stamp)
        depth_stamp = Time.from_msg(depth.header.stamp)
        now = self.get_clock().now().nanoseconds
        input_age_ms = (now-min(stamp.nanoseconds, depth_stamp.nanoseconds))*1e-6
        if stamp.nanoseconds <= self.last_top_stamp:
            self.latest_pair = None
            return
        if not 0 <= (now-min(stamp.nanoseconds, depth_stamp.nanoseconds))*1e-9 <= self.p['max_image_age']:
            self.latest_pair = None
            self.tracker.tracks.clear()
            self.publish_empty(rgb.header.stamp, rgb.header.frame_id)
            self.warn('Tube tops: stale RGB-D pair rejected')
            return
        if abs(stamp.nanoseconds-depth_stamp.nanoseconds)*1e-9 > self.top['sync_slop']:
            self.latest_pair = None
            self.warn('Tube tops: RGB/depth timestamps are too far apart')
            return
        reference_camera = None
        try:
            frames = [message.header.frame_id for message in [rgb, depth, info, dinfo]]
            sizes = [(message.width, message.height) for message in [rgb, depth, info, dinfo]]
            if not frames[0] or len(set(frames)) != 1 or len(set(sizes)) != 1:
                raise ValueError('Use colour-aligned depth: RGB/depth/infos must have matching optical frames and dimensions')
            k = np.asarray(info.k, dtype=np.float64).reshape(3, 3)
            dk = np.asarray(dinfo.k, dtype=np.float64).reshape(3, 3)
            distortion = np.asarray(info.d or [0.0]*5, dtype=np.float64)
            ddistortion = np.asarray(dinfo.d or [0.0]*5, dtype=np.float64)
            if (not np.isfinite(k).all() or not np.isfinite(dk).all() or
                    min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k, dk, atol=1e-3)):
                raise ValueError('Colour/aligned-depth intrinsics are invalid or differ; do not use raw unaligned depth')
            if (info.distortion_model not in ['', 'plumb_bob', 'rational_polynomial'] or
                    dinfo.distortion_model != info.distortion_model or
                    distortion.shape != ddistortion.shape or not np.isfinite(distortion).all() or
                    not np.isfinite(ddistortion).all() or not np.allclose(distortion, ddistortion, atol=1e-6)):
                raise ValueError('Use matching pinhole RGB/aligned-depth CameraInfo distortion models')
            try:
                reference_camera = self.matrix(self.buffer.lookup_transform(
                    self.p['reference_frame'], frames[0], stamp))
                depth_camera = self.matrix(self.buffer.lookup_transform(
                    self.p['reference_frame'], frames[0], depth_stamp))
                if not poses_close(reference_camera, depth_camera, 0.002, 0.01):
                    raise ValueError('Camera moved between RGB and depth captures; wait until settled')
            except TransformException:
                reference_camera = None  # Still publish direct camera-frame measurements.
            bgr = self.bridge.imgmsg_to_cv2(rgb, desired_encoding='bgr8')
            raw = self.bridge.imgmsg_to_cv2(depth, desired_encoding='passthrough')
            metres = np.asarray(raw, dtype=np.float64)*depth_scale(depth.encoding)
            if metres.ndim != 2 or metres.shape != bgr.shape[:2]:
                raise ValueError('RGB and aligned-depth arrays have different shapes')
            self.latest_pair = None
            self.last_top_stamp = stamp.nanoseconds
            self.top_last_frame_id = rgb.header.frame_id
            self.top_outputs_expired = False
            processing_started = time.monotonic()
            candidates, silver, rejected = detect_silver_tops(bgr, metres, k, distortion, self.top)
            processing_ms = (time.monotonic()-processing_started)*1000
            rejection_counts = Counter('size' if reason.startswith('size ') else reason.split(':', 1)[0]
                                       for _, _, _, reason in rejected)
            total_age_ms = (self.get_clock().now().nanoseconds-min(stamp.nanoseconds, depth_stamp.nanoseconds))*1e-6
            if total_age_ms > self.p['max_image_age']*1000:
                self.tracker.tracks.clear()
                self.publish_empty(rgb.header.stamp, rgb.header.frame_id)
                self.warn(
                    f'Tube tops: RGB-D exceeded max_image_age (input={input_age_ms:.0f}ms, '
                    f'detection={processing_ms:.0f}ms, total={total_age_ms:.0f}ms); '
                    f'rejected proposals={dict(rejection_counts)}; '
                    'reduce image ROI/candidates or camera resolution')
                return
            confirmed = self.tracker.update(candidates, stamp.nanoseconds*1e-9)
            self.top_capture_rgb = rgb
            self.publish_tops(confirmed, reference_camera, rgb.header)
            debug = bgr.copy()
            for cap in self.tracker.tracks.values():
                u, v = [int(round(value)) for value in cap['uv']]
                a, b, angle = cap['ellipse']
                colour = (0, 255, 0) if cap['stable'] else (0, 255, 255)
                cv2.ellipse(debug, (u, v), (max(1, int(a)), max(1, int(b))), math.degrees(angle), 0, 360, colour, 2)
                cv2.drawMarker(debug, (u, v), colour, cv2.MARKER_CROSS, 12, 1)
                text = f'#{cap["id"]} {cap["diameter"]*1000:.0f}mm Z={cap["xyz"][2]:.3f}m'
                cv2.putText(debug, text, (max(0, u-45), max(15, v-int(max(a, b))-8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1, cv2.LINE_AA)
            cv2.putText(debug, f'SILVER TOPS: stable={len(confirmed)} candidates={len(candidates)} | RGB-D measured',
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
            if getattr(self, 'motion_stopped_reason', ''):
                cv2.putText(debug, 'MOTION STOPPED / INSPECTION ONLY - RESTART TO PICK',
                            (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
                cv2.putText(debug, self.motion_stopped_reason[:100], (8, 62),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 255), 1, cv2.LINE_AA)
            output = self.bridge.cv2_to_imgmsg(debug, encoding='bgr8')
            output.header = rgb.header
            self.top_debug_pub.publish(output)
            self.last_debug_stamp = self.get_clock().now().nanoseconds
            mask = self.bridge.cv2_to_imgmsg(silver, encoding='mono8')
            mask.header = rgb.header
            self.silver_pub.publish(mask)
            self.get_logger().info(
                f'RGB-D tops: {len(candidates)} accepted, {len(confirmed)} stable; '
                f'confirmation={max((len(cap["history"]) for cap in self.tracker.tracks.values()), default=0)}'
                f'/{self.top["top_stable_samples"]}; '
                f'processing={processing_ms:.0f}ms; rejected proposals={dict(rejection_counts)}; '
                + '; '.join(f'#{cap["id"]} camera XYZ={[round(v, 4) for v in cap["xyz"]]}' for cap in confirmed),
                throttle_duration_sec=3.0)
            if reference_camera is None:
                self.warn('Tube tops: camera-frame poses available; capture-time base TF unavailable, tops_base is empty')
        except (ValueError, CvBridgeError, cv2.error, np.linalg.LinAlgError) as error:
            self.latest_pair = None
            self.tracker.tracks.clear()
            self.publish_empty(rgb.header.stamp, rgb.header.frame_id)
            self.warn(f'Tube tops: {error}')

    def publish_tops(self, confirmed, reference_camera, header):
        camera = PoseArray()
        camera.header = header
        base = PoseArray()
        base.header.frame_id, base.header.stamp = self.p['reference_frame'], header.stamp
        markers = [Marker(action=Marker.DELETEALL)]
        results = []
        for cap in confirmed:
            q = normal_quaternion(cap['normal'])
            matrix = quaternion_matrix(cap['xyz'], q)
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = [float(v) for v in cap['xyz']]
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = q
            camera.poses.append(pose)
            base_matrix = multiply(reference_camera, matrix) if reference_camera is not None else None
            if base_matrix is not None:
                base.poses.append(self.pose_stamped(base_matrix, header.stamp).pose)
            disc = Marker()
            disc.header = base.header if base_matrix is not None else header
            disc.ns, disc.id, disc.type, disc.action = 'tube_tops', cap['id'], Marker.CYLINDER, Marker.ADD
            disc.pose = base.poses[-1] if base_matrix is not None else pose
            disc.scale.x = disc.scale.y = cap['diameter']
            disc.scale.z = 0.002
            disc.color.r, disc.color.g, disc.color.b, disc.color.a = 0.1, 1.0, 0.1, 0.8
            disc.lifetime.sec, disc.lifetime.nanosec = 0, 750_000_000
            markers.append(disc)
            results.append(dict(cap, xyz_base=None if base_matrix is None else
                                [float(base_matrix[i][3]) for i in range(3)]))
        self.camera_tops_pub.publish(camera)
        self.base_tops_pub.publish(base)
        self.top_markers_pub.publish(MarkerArray(markers=markers))
        self.results_pub.publish(String(data=json.dumps({
            'stamp': {'sec': header.stamp.sec, 'nanosec': header.stamp.nanosec},
            'camera_frame': header.frame_id, 'reference_frame': self.p['reference_frame'],
            'base_tf_available': reference_camera is not None,
            'status': 'ok',
            'base_accuracy_depends_on_hand_eye': True,
            'detections': results}, allow_nan=False)))
