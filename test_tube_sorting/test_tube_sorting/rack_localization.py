#!/usr/bin/env python3
"""Two observation poses -> saved source/destination rack TFs -> home."""
import math
from pathlib import Path

import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.signals import SignalHandlerOptions

from .hardware_aruco_view import HardwareArucoView
from .hardware_joint_observation_motion import JointObservationMotion
from .hardware_rack_cache import cache_context, cache_document, write_cache
from .rack_geometry import quaternion_pose_matrix


class TwoRackLocalization:
    """Visit both observation poses and save independent rack snapshots."""
    def init_two_racks(self):
        defaults = {
            'source_marker_id': 1, 'destination_marker_id': 0,
            'source_observation_pose': list(self.p['observation_pose']),
            'destination_observation_pose': list(self.p['observation_pose']),
            'destination_marker_frame': 'hardware_destination_aruco_0_center',
            'destination_rack_frame': 'hardware_destination_rack_center',
            'source_rack_cache_file': '', 'destination_rack_cache_file': '',
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.two_racks = {name: self.get_parameter(name).value for name in defaults}
        self.localized_racks = {}
        self.validate_two_racks()
        # Preserve the source's existing TF names and cache compatibility.
        self.p['marker_id'] = self.two_racks['source_marker_id']

    def validate_two_racks(self):
        p = self.two_racks
        ids = [p['source_marker_id'], p['destination_marker_id']]
        if len(set(ids)) != 2 or any(type(value) is not int or not 0 <= value < len(self.dictionary.bytesList)
                                    for value in ids):
            raise ValueError('Source/destination marker IDs must be distinct IDs in the configured dictionary')
        frames = [self.p['marker_frame'], self.p['rack_frame'], p['destination_marker_frame'],
                  p['destination_rack_frame'], self.p['reference_frame'], self.p['tool_link']]
        if len(set(frames)) != len(frames) or any(not value or value.startswith('/') or
                                                any(c.isspace() for c in value) for value in frames):
            raise ValueError('Source/destination rack and marker TF names must be distinct relative names')
        for role in ['source', 'destination']:
            self.check_workspace(quaternion_pose_matrix(p[f'{role}_observation_pose']))

    def localize_both_racks(self, source_cache_file=None):
        p = self.two_racks
        paths = [source_cache_file or p['source_rack_cache_file'], p['destination_rack_cache_file']]
        if not all(isinstance(path, str) and path for path in paths):
            raise ValueError('Set source and destination rack cache file paths')
        if Path(paths[0]).expanduser().resolve() == Path(paths[1]).expanduser().resolve():
            raise ValueError('Source and destination rack cache files must be different')
        original = dict(self.p)
        observations = {}
        try:
            for role in ['source', 'destination']:
                self.detecting = False
                self.snapshot = None
                self.samples.clear()
                self.p.update(original)
                self.p['marker_id'] = p[f'{role}_marker_id']
                if role == 'destination':
                    self.p['marker_frame'] = p['destination_marker_frame']
                    self.p['rack_frame'] = p['destination_rack_frame']
                target = quaternion_pose_matrix(p[f'{role}_observation_pose'])
                self.get_logger().info(f'{role.upper()} observation: looking for marker ID {self.p["marker_id"]}')
                self.move_observation(role, target)
                if not self.p['execute']:
                    self.get_logger().info('Observation plan preview complete; no detection or files written')
                    return None
                # Always acquire new frames here, bypassing the grasp cache override.
                marker, stamp = HardwareArucoView.localize_rack(self)
                context = cache_context(self.p)
                observations[role] = cache_document(marker, self.rack_marker_pose, context, stamp)
            # Do not overwrite either file unless both observations succeeded.
            for role, path in zip(['source', 'destination'], paths):
                document = observations[role]
                saved = write_cache(path, document, document['context'], self.rack_marker_pose)
                self.get_logger().info(f'Saved {role} rack (ID {document["context"]["marker_id"]}) to {saved}')
            self.localized_racks = observations
            source = observations['source']
            return (quaternion_pose_matrix(source['marker_pose']),
                    quaternion_pose_matrix(source['rack_center_pose']), source)
        finally:
            self.p.clear()
            self.p.update(original)
            self.detecting = False
            self.snapshot = None
            self.samples.clear()

    def move_observation(self, role, target):
        self.move(target, f'{role.upper()} OBSERVATION')

    def publish_snapshot(self, marker, stamp):
        super().publish_snapshot(marker, stamp)
        if not self.localized_racks:
            return
        # Retain all four static TFs in one latched message for late subscribers.
        transforms = []
        for document in self.localized_racks.values():
            context = document['context']
            for pose_key, frame_key in [('marker_pose', 'marker_frame'), ('rack_center_pose', 'rack_frame')]:
                pose = self.pose_stamped(quaternion_pose_matrix(document[pose_key]), stamp)
                transform = TransformStamped()
                transform.header, transform.child_frame_id = pose.header, context[frame_key]
                transform.transform.translation.x = pose.pose.position.x
                transform.transform.translation.y = pose.pose.position.y
                transform.transform.translation.z = pose.pose.position.z
                transform.transform.rotation = pose.pose.orientation
                transforms.append(transform)
        self.broadcaster.sendTransform(transforms)


class RackLocalization(JointObservationMotion, TwoRackLocalization, HardwareArucoView):
    def __init__(self):
        super().__init__()
        self.init_two_racks()
        self.init_joint_observation_motion()
        # Configurable arm home state, stored locally in rack_localization.yaml.
        self.declare_parameter('home_joint_positions', [0.02819, -0.6271, 0.5156, -1.5385, -1.9538, -1.5784])
        self.home_joint_positions = self.get_parameter('home_joint_positions').value
        if len(self.home_joint_positions) != 6 or not all(math.isfinite(v) for v in self.home_joint_positions):
            raise ValueError('home_joint_positions must contain six finite joint angles in radians')

    def move_home(self):
        self.get_logger().info(f'HOME: arm joint target (rad)={list(self.home_joint_positions)}')
        self.load_observation_model()
        self.checked_joint_values(self.home_joint_positions)
        self.planned_joint_move(self.home_joint_positions, 'HOME')
        self.verify_observation_joints(self.home_joint_positions, 'HOME')
        self.get_logger().info('HOME: motion completed')

    def run(self):
        self.wait_until(self.startup_ready, self.p['startup_timeout'], 'MoveIt, camera and wrist-camera TF readiness')
        source = self.localize_both_racks()
        if source is not None:
            self.publish_snapshot(source[0], self.get_clock().now().to_msg())
            self.move_home()
            self.get_logger().info('Both rack poses saved; arm returned home. Source/destination TFs remain available; Ctrl+C to exit.')
            rclpy.spin(self)


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = RackLocalization()
        node.run()
    except KeyboardInterrupt:
        pass
    except Exception as error:
        if node is not None:
            node.get_logger().error(f'Two-rack localization stopped: {error}')
        else:
            print(f'Two-rack configuration error: {error}')
        raise SystemExit(1) from error
    finally:
        if node is not None:
            node.cancel()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
