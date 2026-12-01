"""Live view of the visual servo: the camera image with the target (s*), the last measured reference
square, the prior's prediction and the error, published as /ibvs/image (half size, best effort).

    ros2 run rqt_image_view rqt_image_view /ibvs/image      # or RViz: Image display, topic /ibvs/image

insert_tube.py starts the viewer itself (--no-view to skip). Drawn on every new frame at ~5 Hz from
the camera thread, so the arm is seen moving between measurements; the measured square is the last
measurement (labelled with its age), the target is where it must end up.
"""
import threading
import time

import cv2
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

TOPIC = '/ibvs/image'
GREEN, CYAN, ORANGE, WHITE, RED = (0, 220, 0), (255, 220, 0), (0, 160, 255), (255, 255, 255), (0, 0, 255)


class ServoView:
    def __init__(self, frames, rate=5.0, scale=0.5):
        self.frames, self.scale = frames, scale
        self.lock = threading.Lock()
        self.state = {'status': 'starting', 'star': None, 'meas': None, 'pred': None, 'meas_time': None,
                      'stage': '', 'step': None, 'err_px': None, 'err_mm': None, 'tol_px': None, 'errors': []}
        self.pub = frames.node.create_publisher(Image, TOPIC, qos_profile_sensor_data)
        frames.node.create_timer(1.0 / rate, self.tick)
        frames.wake()
        self.last = None

    def update(self, **kw):
        with self.lock:
            if 'err_px' in kw and kw['err_px'] is not None:
                self.state['errors'] = (self.state['errors'] + [kw['err_px']])[-40:]
            if 'meas' in kw:
                kw.setdefault('meas_time', time.monotonic())
            self.state.update(kw)

    def tick(self):
        f = self.frames.latest()
        if f is None or f[0] == self.last:
            return
        self.last = f[0]
        with self.lock:
            st = dict(self.state)
        img = cv2.cvtColor(f[1], cv2.COLOR_RGB2BGR)
        k = self.scale

        def poly(c, col, w):
            if c is not None:
                cv2.polylines(img, [np.round(np.asarray(c)).astype(np.int32)], True, col, w, cv2.LINE_AA)

        poly(st['pred'], ORANGE, 1)
        poly(st['star'], GREEN, 3)
        if st['star'] is not None:
            c = np.asarray(st['star']).mean(0)
            cv2.drawMarker(img, tuple(int(v) for v in c), GREEN, cv2.MARKER_CROSS, 30, 2)
        if st['meas'] is not None:
            poly(st['meas'], CYAN, 2)
            if st['star'] is not None:
                for a, b in zip(np.asarray(st['meas']), np.asarray(st['star'])):
                    cv2.arrowedLine(img, tuple(int(v) for v in a), tuple(int(v) for v in b), RED, 2, cv2.LINE_AA,
                                    tipLength=0.3)
        inset = None
        if st['star'] is not None:                           # zoom on the reference square (full resolution)
            c = np.asarray(st['star']).mean(0)
            side = float(np.mean(np.linalg.norm(np.asarray(st['star']) - np.roll(st['star'], -1, axis=0), axis=1)))
            r = int(1.6 * side)
            x0, y0 = max(int(c[0]) - r, 0), max(int(c[1]) - r, 0)
            crop = img[y0:int(c[1]) + r, x0:int(c[0]) + r]
            if crop.size:
                inset = cv2.resize(crop, (240, 240), interpolation=cv2.INTER_LINEAR)
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        if inset is not None:
            h, w = img.shape[:2]
            img[h - 250:h - 10, 10:250] = inset
            cv2.rectangle(img, (10, h - 250), (250, h - 10), WHITE, 1)
        lines = [st['status'] + (f"  (step {st['step']})" if st['step'] is not None else '')]
        if st['stage']:
            lines.append(st['stage'])
        if st['err_px'] is not None:
            age = time.monotonic() - st['meas_time'] if st['meas_time'] else 0.0
            lines.append(f"error {st['err_px']:.1f} px = {st['err_mm']:.1f} mm (tol {st['tol_px']:.1f} px), "
                         f"{age:.1f} s ago")
        lines.append('green target / cyan measured / orange prior')
        y = 18
        for t in lines:
            cv2.putText(img, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, WHITE, 1, cv2.LINE_AA)
            y += 19
        errs = st['errors']
        if len(errs) > 1:                                    # error history, bottom right
            h, w = img.shape[:2]
            x0, y0, gw, gh = w - 210, h - 90, 200, 80
            cv2.rectangle(img, (x0, y0), (x0 + gw, y0 + gh), (40, 40, 40), -1)
            top = max(max(errs), 1.0)
            pts = [(x0 + int(i * gw / (len(errs) - 1)), y0 + gh - int(e / top * (gh - 5))) for i, e in enumerate(errs)]
            cv2.polylines(img, [np.array(pts, np.int32)], False, CYAN, 2, cv2.LINE_AA)
            if st['tol_px']:
                yt = y0 + gh - int(min(st['tol_px'] / top, 1.0) * (gh - 5))
                cv2.line(img, (x0, yt), (x0 + gw, yt), GREEN, 1)
            cv2.putText(img, 'error px', (x0 + 5, y0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
        msg = Image(height=img.shape[0], width=img.shape[1], encoding='bgr8', step=img.shape[1] * 3,
                    data=np.ascontiguousarray(img).tobytes())
        msg.header.frame_id = 'camera_color_optical_frame'
        msg.header.stamp = self.frames.node.get_clock().now().to_msg()
        self.pub.publish(msg)
