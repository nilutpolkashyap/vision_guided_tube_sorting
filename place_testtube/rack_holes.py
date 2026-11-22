#!/usr/bin/env python3
"""Number every hole of the rack relative to the 3x3-dot square and show the numbers in square_to_go's window.

Run it by hand after square_to_go.py shows DONE (square centred, camera looking down at the rack):

    python3 rack_holes.py

What it does (the arm does NOT move):
  1. takes a few camera frames (colour + depth, depth median-filtered over the frames)
  2. finds the square, its chamfered corner, and the rack's top plate; lays the CAD grid (3 x 8,
     pitch 29.3 / 32.5 mm) over it, snapped so the square's cell is exactly under the square
  3. labels each hole (row, col) relative to the square's cell (0,0); positive = away from the
     square's chamfered corner. The square's own cell is 'marker' (not usable).
  4. classifies each hole empty / occupied / unknown from depth
  5. publishes them on /rack_holes/markers (visualization_msgs/MarkerArray, base_link; also visible
     in RViz) -> square_to_go.py draws them on its live image; prints a table; saves
     ~/.ros/rack_holes.yaml for the insertion step
  6. keeps publishing until Ctrl+C (then clears the overlay)

    python3 rack_holes.py --frames 10      # more frames for the depth median
"""
import argparse
import os
import sys
import threading
import time
import warnings
from datetime import datetime

import numpy as np
import rclpy
import yaml
from builtin_interfaces.msg import Duration as DurationMsg
from cv_bridge import CvBridge
from geometry_msgs.msg import Point
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import ColorRGBA
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from helpers.geometry import transform_to_matrix
from helpers.rack_grid import find_holes

CAM = '/camera/camera'
TOPIC = '/rack_holes/markers'
SAVE = os.path.expanduser('~/.ros/rack_holes.yaml')
COLORS = {'empty': (0.0, 1.0, 0.0), 'occupied': (1.0, 0.0, 0.0), 'marker': (0.6, 0.6, 0.6), 'unknown': (1.0, 0.8, 0.0)}
LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class RackHoles(Node):
    def __init__(self):
        super().__init__('rack_holes')
        self.bridge = CvBridge()
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.lock = threading.Lock()
        self.color, self.depths, self.K, self.depth_header = None, [], None, None
        self.create_subscription(Image, f'{CAM}/color/image_raw', self.on_color, 2)
        self.create_subscription(Image, f'{CAM}/aligned_depth_to_color/image_raw', self.on_depth, 5)
        self.create_subscription(CameraInfo, f'{CAM}/color/camera_info', self.on_info, 2)
        self.pub = self.create_publisher(MarkerArray, TOPIC, LATCHED)

    def on_color(self, msg):
        with self.lock:
            self.color = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

    def on_depth(self, msg):
        with self.lock:
            self.depths = (self.depths + [self.bridge.imgmsg_to_cv2(msg).copy()])[-30:]
            self.depth_header = msg.header

    def on_info(self, msg):
        self.K = np.array(msg.k).reshape(3, 3)

    def snapshot(self, frames, timeout=10.0):
        """Colour image, depth median over `frames` fresh frames, K, camera pose in base_link."""
        with self.lock:
            self.depths = []
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self.lock:
                if len(self.depths) >= frames and self.color is not None and self.K is not None:
                    stack = np.stack(self.depths[-frames:]).astype(np.float32)
                    color, header = self.color.copy(), self.depth_header
                    break
            time.sleep(0.05)
        else:
            raise RuntimeError(f'no camera frames in {timeout:.0f} s - is the camera launch running?')
        stack[stack == 0] = np.nan                       # median of the valid readings per pixel
        with warnings.catch_warnings():                  # pixels with no depth in any frame -> 0
            warnings.simplefilter('ignore', RuntimeWarning)
            depth = np.nan_to_num(np.nanmedian(stack, axis=0), nan=0.0).astype(np.uint16)
        t = self.tf.lookup_transform('base_link', header.frame_id, Time(), timeout=Duration(seconds=3.0))
        return color, depth, self.K, transform_to_matrix(t.transform)

    def publish(self, holes):
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        stamp = self.get_clock().now().to_msg()
        for i, h in enumerate(holes):
            r, g, b = COLORS[h['status']]
            for kind in ('text', 'dot'):
                m = Marker()
                m.header.frame_id, m.header.stamp = 'base_link', stamp
                m.ns, m.id = f'{kind}/{h["status"]}', i
                m.type = Marker.TEXT_VIEW_FACING if kind == 'text' else Marker.SPHERE
                m.action = Marker.ADD
                m.pose.position = Point(x=h['xyz'][0], y=h['xyz'][1], z=h['xyz'][2] + (0.012 if kind == 'text' else 0.0))
                m.pose.orientation.w = 1.0
                m.scale.x = m.scale.y = m.scale.z = 0.008 if kind == 'text' else 0.006
                m.color = ColorRGBA(r=r, g=g, b=b, a=1.0)
                m.text = h['label'] if kind == 'text' else ''
                m.lifetime = DurationMsg(sec=0)
                arr.markers.append(m)
        self.pub.publish(arr)

    def clear(self):
        arr = MarkerArray()
        m = Marker()
        m.action = Marker.DELETEALL
        arr.markers.append(m)
        self.pub.publish(arr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frames', type=int, default=5, help='camera frames for the depth median')
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)    # print the table immediately, even when piped

    rclpy.init()
    node = RackHoles()
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(node)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()
    log = node.get_logger()
    code = 0
    try:
        color, depth, K, T = node.snapshot(args.frames)
        res = find_holes(color, depth, K, T)
        holes = sorted(res['holes'], key=lambda h: (h['row'], h['col']))
        mk, pl = res['marker'], res['plate']
        log.info(f"square at {np.round(mk['center'], 3).tolist()} (side {mk['side_m'] * 1000:.0f} mm), "
                 f"rack plate {pl['extent_m'][0] * 1000:.0f} x {pl['extent_m'][1] * 1000:.0f} mm (CAD 247 x 103), "
                 f"square {mk['snap_m'] * 1000:.1f} mm from its CAD cell")
        print(f'\n{"hole":>8}  {"status":<9} {"x":>7} {"y":>7} {"z":>7}   (base_link, m)   why')
        for h in holes:
            x, y, z = h['xyz']
            print(f'{h["label"]:>8}  {h["status"]:<9} {x:7.3f} {y:7.3f} {z:7.3f}   {h.get("note", "")}')
        counts = {s: sum(h['status'] == s for h in holes) for s in COLORS}
        print(f'\n{len(holes)} cells: ' + ', '.join(f'{n} {s}' for s, n in counts.items() if n))
        print('rows run across the rack (3), columns along it (8); (0,0) = the square\'s cell, '
              'positive = away from the square\'s cut corner\n')
        os.makedirs(os.path.dirname(SAVE), exist_ok=True)
        with open(SAVE, 'w') as f:
            yaml.safe_dump(dict(time=datetime.now().isoformat(timespec='seconds'), frame='base_link',
                                square=dict(center=mk['center'], cad_cell=list(mk['cad_cell'])),
                                axes=res['axes'], plate_normal=pl['normal'],
                                holes=[dict(label=h['label'], row=h['row'], col=h['col'], status=h['status'],
                                            note=h.get('note', ''), xyz=[round(v, 4) for v in h['xyz']]) for h in holes]),
                           f, sort_keys=False)
        log.info(f'saved {SAVE}; publishing on {TOPIC} (square_to_go draws it) - Ctrl+C to stop')
        while rclpy.ok():
            node.publish(holes)
            time.sleep(1.0)
    except (ValueError, RuntimeError, TransformException) as e:
        log.error(str(e))
        code = 1
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.clear()
            time.sleep(0.2)
        except Exception:
            pass
        ex.shutdown()
        spinner.join(timeout=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return code


if __name__ == '__main__':
    sys.exit(main())
