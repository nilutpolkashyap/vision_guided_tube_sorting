"""Publish, inspect and consume a frozen selected-tube target using ROS TF."""
import copy
import json
import math

from geometry_msgs.msg import TransformStamped
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster, TransformException
from visualization_msgs.msg import Marker, MarkerArray

from .hardware_pregrasp_geometry import stop_target
from .rack_geometry import matrix_quaternion, poses_close
from .tube_target_geometry import target_tree, tube_targets


class HardwareTubeTarget:
    def init_tube_target(self):
        self.tube_target = None
        self.tube_frames = {'cap': self.grasp['selected_tube_frame'],
                            'hover': self.grasp['tube_pregrasp_frame'],
                            'grasp': self.grasp['tube_grasp_frame']}
        self.tube_broadcaster = TransformBroadcaster(self)
        self.tube_markers_pub = self.create_publisher(MarkerArray, '~/grasp_target_markers', 1)
        self.tube_status_pub = self.create_publisher(String, '~/target_status', 1)
        self.create_timer(1/self.grasp['target_tf_rate'], self.broadcast_tube_target)

    def set_tube_target(self, chosen, hover_height, phase='CANDIDATE', locked=False):
        if self.tube_target is not None and self.tube_target['locked'] and not locked:
            raise RuntimeError('Cannot switch the selected tube after approach motion has started')
        targets = tube_targets(chosen['top']['xyz'], chosen['yaw'], self.pre['tool_to_tip'],
                               hover_height, chosen.get('grasp_depth', self.grasp['grasp_depth']))
        self.tube_target = dict(targets, chosen=copy.deepcopy(chosen), hover_height=hover_height,
                                phase=phase, locked=locked,
                                generation=self.get_clock().now().nanoseconds)
        self.broadcast_tube_target()
        self.get_logger().info(
            f'TARGET TF: {self.p["reference_frame"]} -> {self.tube_frames["cap"]}; '
            f'cap XYZ={[round(v, 4) for v in chosen["top"]["xyz"]]}, '
            f'jaw={chosen["angle_degrees"]:g} deg from rack width; '
            f'tool yaw change={chosen.get("yaw_turn_degrees", 0.):.1f} deg; {phase}')

    def tube_target_phase(self, phase, locked=None):
        if self.tube_target is None:
            return
        self.tube_target['phase'] = phase
        if locked is not None:
            self.tube_target['locked'] = locked
        self.broadcast_tube_target()

    def broadcast_tube_target(self):
        snapshot = self.tube_target
        if snapshot is None:
            return
        stamp = self.get_clock().now().to_msg()
        transforms, markers = [], []
        tree = target_tree(snapshot)
        colours = {'cap': (0., 1., 1.), 'hover': (0., 1., 0.), 'grasp': (1., 0., 1.)}
        for index, key in enumerate(['cap', 'hover', 'grasp']):
            transform = TransformStamped()
            transform.header.stamp = stamp
            transform.header.frame_id = self.p['reference_frame'] if key == 'cap' else self.tube_frames['cap']
            transform.child_frame_id = self.tube_frames[key]
            matrix = tree[key]
            t, q = transform.transform.translation, transform.transform.rotation
            t.x, t.y, t.z = [float(matrix[i][3]) for i in range(3)]
            q.x, q.y, q.z, q.w = matrix_quaternion(matrix)
            transforms.append(transform)
            marker = Marker()
            marker.header.frame_id, marker.header.stamp = self.p['reference_frame'], stamp
            marker.ns, marker.id, marker.type = 'tube_grasp_targets', index, Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose = self.pose_stamped(snapshot[key]).pose
            marker.scale.x = marker.scale.y = marker.scale.z = .012
            marker.color.r, marker.color.g, marker.color.b = colours[key]
            marker.color.a = 1.
            marker.lifetime.nanosec = 500_000_000
            markers.append(marker)
        label = Marker()
        label.header = markers[0].header
        label.ns, label.id, label.type, label.action = 'tube_grasp_targets', 3, Marker.TEXT_VIEW_FACING, Marker.ADD
        label.pose = self.pose_stamped(snapshot['cap']).pose
        label.pose.position.z += .035
        label.scale.z, label.color.a = .014, 1.
        label.color.r = label.color.g = label.color.b = 1.
        label.text = f'Tube #{snapshot["chosen"]["top"]["id"]} | {snapshot["phase"]}\nFrozen pick target'
        label.lifetime.nanosec = 500_000_000
        markers.append(label)
        self.tube_broadcaster.sendTransform(transforms)
        self.tube_markers_pub.publish(MarkerArray(markers=markers))
        top = snapshot['chosen']['top']
        clearance = snapshot['chosen']['clearance']
        self.tube_status_pub.publish(String(data=json.dumps({
            'phase': snapshot['phase'], 'locked': snapshot['locked'],
            'reference_frame': self.p['reference_frame'], 'frames': self.tube_frames,
            'observed_id': top['id'], 'capture_stamp_ns': top['stamp_ns'],
            'publication_stamp': {'sec': stamp.sec, 'nanosec': stamp.nanosec},
            'cap_xyz': top['xyz'], 'jaw_degrees': snapshot['chosen']['angle_degrees'],
            'jaw_angle_reference': 'rack_width',
            'tool_yaw_turn_degrees': snapshot['chosen'].get('yaw_turn_degrees'),
            'clearance_mm': None if math.isinf(clearance) else clearance*1000,
            'frozen_target': True, 'tracks_lifted_object': False}, allow_nan=False)))

    def lookup_tube_target(self, key):
        if self.tube_target is None or key not in self.tube_frames:
            raise RuntimeError('No selected tube TF target is available')
        expected, generation = copy.deepcopy(self.tube_target[key]), self.tube_target['generation']
        result = None
        def received():
            nonlocal result
            try:
                transform = self.buffer.lookup_transform(self.p['reference_frame'], self.tube_frames[key], Time())
            except TransformException:
                return False
            stamp = Time.from_msg(transform.header.stamp).nanoseconds
            age = (self.get_clock().now().nanoseconds-stamp)*1e-9
            actual = self.matrix(transform)
            if stamp < generation or not 0 <= age <= .5 or not poses_close(actual, expected, 1e-5, 1e-5):
                return False
            result = actual
            return True
        self.wait_until(received, self.grasp['target_tf_timeout'], f'current selected-tube TF {self.tube_frames[key]}')
        self.check_workspace(result)
        return result

    def observe(self, anchor=None):
        tops, neighbours = super().observe(anchor)
        if anchor is not None and self.tube_target is not None and self.tube_target['locked']:
            # super.observe has already required an unambiguous same-cap match.
            chosen = dict(self.tube_target['chosen'], top=tops[0])
            self.set_tube_target(chosen, self.tube_target['hover_height'], 'CLOSE-VIEW UPDATE', locked=True)
        return tops, neighbours

    def grasp_tool_target(self, current, chosen):
        if self.tube_target is None or not self.tube_target['locked']:
            raise RuntimeError('A locked tube TF is required before grasp descent')
        cap = self.lookup_tube_target('cap')
        if not all(abs(cap[i][3]-chosen['top']['xyz'][i]) < 1e-5 for i in range(3)):
            raise RuntimeError('Selected cap and TF disagree; no descent')
        depth = chosen.get('grasp_depth', self.grasp['grasp_depth'])
        self.tube_target['grasp'] = stop_target(current, cap[2][3], self.pre['tool_to_tip'], -depth)
        self.tube_target['chosen']['grasp_depth'] = depth
        self.tube_target['generation'] = self.get_clock().now().nanoseconds
        self.broadcast_tube_target()
        # This child is the tool-origin goal. Preserve actual XY/orientation for
        # the final vertical approach instead of steering sideways to the cap TF.
        return self.lookup_tube_target('grasp')

    def announce(self, chosen, phase, target=None):
        super().announce(chosen, phase, target)
        self.tube_target_phase(phase)
