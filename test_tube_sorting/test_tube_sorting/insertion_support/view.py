"""Live view of the visual servo, styled exactly like the grasp monitor (/grasp/image).

Camera image with the target (s*, green box + cross), the last measured reference square (cyan,
green once converged), the prior's prediction (orange) and red corner arrows for the correction
still required; a status panel top-left, the error graph top-right and a zoom on the target
bottom-left. Published as /insertion/image (best effort).

    ros2 run rqt_image_view rqt_image_view /insertion/image      # or RViz: Image display, topic /insertion/image

insertion starts the viewer itself (--no-view to skip). Drawn on every new frame at ~5 Hz from
the camera thread, so the arm is seen moving between measurements; the measured square is the last
measurement (labelled with its age), the target is where it must end up.
"""
import threading
import time

import cv2
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

# Shared drawing helpers and palette: one look for grasping and insertion.
# grasp_monitor.py sits one directory up (source and install layouts alike).
from ..grasp_monitor import (  # noqa: E402
    CYAN, GREEN, MUTED, ORANGE, RED, WHITE, backplate, chart, label, outlined, zoom_inset)

TOPIC = '/insertion/image'
WIDTH = 1280  # Same output width as the grasp monitor.


class ServoView:
    def __init__(self, frames, rate=5.0, scale=None):
        self.frames = frames  # scale is kept for compatibility; output width is fixed.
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
                step = kw.get('step', self.state['step'])
                step = len(self.state['errors']) if step is None else step
                # Each servo stage restarts at step 0, like a new grasp alignment.
                history = [] if step == 0 else self.state['errors']
                self.state['errors'] = (history + [(step, kw['err_px'])])[-40:]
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
        scale = WIDTH / img.shape[1]
        canvas = cv2.resize(img, (WIDTH, max(1, round(img.shape[0] * scale))), interpolation=cv2.INTER_AREA)

        def pts(c):
            return None if c is None else np.asarray(c, dtype=float) * scale

        def poly(c, colour, width):
            if c is not None:
                cv2.polylines(canvas, [np.round(c).astype(np.int32)], True, colour, width, cv2.LINE_AA)

        star, meas, pred = pts(st['star']), pts(st['meas']), pts(st['pred'])
        converged = st['err_px'] is not None and st['tol_px'] is not None and st['err_px'] < st['tol_px']
        poly(pred, ORANGE, 1)
        poly(star, GREEN, 3)
        inset = None
        if star is not None:
            centre = star.mean(0)
            half = max(8., float(np.mean(np.linalg.norm(star - np.roll(star, -1, axis=0), axis=1))) / 2)
            c = tuple(int(round(v)) for v in centre)
            cv2.drawMarker(canvas, c, GREEN, cv2.MARKER_CROSS, int(2 * half), 2, cv2.LINE_AA)
            if meas is not None:
                poly(meas, GREEN if converged else CYAN, 2)
                if not converged:
                    for a, b in zip(meas, star):
                        a, b = tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b)
                        if a != b:
                            cv2.arrowedLine(canvas, a, b, RED, 2, cv2.LINE_AA, tipLength=.3)
                    a = tuple(int(round(v)) for v in meas.mean(0))
                    if a != c:
                        cv2.arrowedLine(canvas, a, c, RED, 1, cv2.LINE_AA, tipLength=.2)
            # Zoom is cropped before any panel or text covers the image.
            inset = zoom_inset(canvas, centre, half)
        elif meas is not None:
            poly(meas, CYAN, 2)

        # Status panel, top-left (same layout as the grasp monitor).
        status = str(st['status'])
        rows = [(status + (f"  (step {st['step']})" if st['step'] is not None else '')).upper()[:90]]
        if st['stage']:
            rows.append(st['stage'][:90])
        if st['err_px'] is not None:
            age = time.monotonic() - st['meas_time'] if st['meas_time'] else 0.0
            rows.append(f"IBVS step {st['step'] if st['step'] is not None else '--'}: error {st['err_px']:.1f} px"
                        f" = {st['err_mm']:.1f} mm (tol {st['tol_px']:.1f} px), {age:.1f}s ago")
        stopped = status.upper().startswith('STOPPED') or 'NOT FOUND' in status.upper()
        backplate(canvas, (12, 12, 824, 18 + len(rows) * 25), opacity=.65)
        for index, text in enumerate(rows):
            colour = (RED if stopped else GREEN) if index == 0 else WHITE
            label(canvas, text, (24, 38 + index * 25), colour, .50)

        # Error graph, top-right.
        graph_height = min(185, max(100, (canvas.shape[0] - 60) // 2))
        graph_x, graph_width = WIDTH - 412, 400
        chart(canvas, (graph_x, 12, graph_width, graph_height), st.get('error_label', 'IBVS corner error (pixels)'), list(st['errors']),
              [CYAN], ['error norm'], 'Alignment iteration', st['tol_px'])
        footer_y = 12 + graph_height
        backplate(canvas, (graph_x, footer_y, graph_width, 24))
        ago = '--' if st['meas_time'] is None else f"{time.monotonic() - st['meas_time']:.1f}s"
        label(canvas, f'History | last IBVS sample {ago} ago', (graph_x + 10, footer_y + 17),
              MUTED, .38)

        # Zoom on the target, bottom-left.
        if inset is not None:
            h = canvas.shape[0]
            side = inset.shape[0]
            x, y = 12, h - 12 - side
            canvas[y:y + side, x:x + side] = inset
            cv2.rectangle(canvas, (x, y), (x + side - 1, y + side - 1), WHITE, 1)
            outlined(canvas, 'zoom on target', (x + 6, y + 18), WHITE, .45)

        msg = Image(height=canvas.shape[0], width=canvas.shape[1], encoding='bgr8', step=canvas.shape[1] * 3,
                    data=np.ascontiguousarray(canvas).tobytes())
        msg.header.frame_id = self.frames.optical
        msg.header.stamp = self.frames.node.get_clock().now().to_msg()
        self.pub.publish(msg)
