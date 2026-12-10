"""Image-anchored rack geometry and reference tracking for insertion.

The boundary/pattern fit is shared with rack_numbering_test. Opening centres
with known row/column identities and physical pitch recover a metric rack pose
using planar PnP. The saved localization supplies the search region and axes.
"""
import math
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from rclpy.time import Time
from sensor_msgs.msg import Image

from . import frames as ib
from . import common as pc
from . import rack_layout as rl
from . import square_feature as sf
from .rack_grid_alignment import align_plate, refine_openings, refine_pattern, warp


def project(K, camera, points):
    points = np.asarray(points, float)
    shape = points.shape
    q = (points.reshape(-1, 3)-camera[:3, 3]) @ camera[:3, :3]
    if not np.isfinite(q).all() or np.min(q[:, 2]) <= .02:
        raise RuntimeError('Rack geometry is behind or too close to the camera')
    return (q[:, :2]/q[:, 2:3] @ K[:2, :2].T+K[:2, 2]).reshape(*shape[:-1], 2)


def on_plane(K, camera, pixels, plate):
    """Intersect rectified image rays with the full localized plate plane."""
    pixels = np.asarray(pixels, float)
    rays = np.c_[pixels.reshape(-1, 2), np.ones(pixels.size//2)] @ np.linalg.inv(K).T
    directions = rays @ camera[:3, :3].T
    normal = plate[:3, 2]
    divisor = directions @ normal
    if np.any(np.abs(divisor) < .05):
        raise RuntimeError('Viewing rays are nearly parallel to the plate')
    depth = ((plate[:3, 3]-camera[:3, 3]) @ normal)/divisor
    if not np.isfinite(depth).all() or np.any((depth < .04) | (depth > 1.5)):
        raise RuntimeError('Invalid camera-to-plate distance')
    return camera[:3, 3]+directions*depth[:, None], depth


class AlignedFrames(ib.Frames):
    """Keep the existing camera/view interface, adding image-time camera TF.

    Images are rectified before both fitting and display. Control captures use
    their acquisition timestamps, rather than the latest TF after a move.
    """
    def __init__(self, node, buffer, optical, max_age=.75, settings=None):
        self.info = None
        self.depth_messages = deque(maxlen=20)
        self.buffer, self.optical, self.max_age = buffer, optical, max_age
        self.annotate, self.stop = None, None
        super().__init__(node, depth=False, settings=settings)
        self.node.create_subscription(Image, self.settings.get("depth_topic", ib.hf.DEPTH_TOPIC), self.on_aligned_depth, ib.IMAGE_QOS)
        self.wake()

    def on_aligned_depth(self, message):
        with self.lock:
            self.depth_messages.append(message)

    def on_info(self, msg):
        self.info = msg
        super().on_info(msg)

    def rectify(self, rgb):
        info = self.info
        if info is None or (rgb.shape[1], rgb.shape[0]) != (info.width, info.height):
            raise RuntimeError('RGB image and CameraInfo resolution do not match')
        if info.header.frame_id != self.optical:
            raise RuntimeError(f'CameraInfo frame {info.header.frame_id} differs from {self.optical}')
        if info.distortion_model not in ('', 'plumb_bob', 'rational_polynomial'):
            raise RuntimeError('Insertion requires pinhole colour CameraInfo')
        K, distortion = np.asarray(info.k, float).reshape(3, 3), np.asarray(info.d, float)
        if not np.isfinite(K).all() or not np.isfinite(distortion).all() or min(K[0, 0], K[1, 1]) <= 0:
            raise RuntimeError('Invalid colour camera intrinsics')
        return cv2.undistort(rgb, K, distortion) if np.any(distortion) else rgb

    def camera_pose(self, message):
        if message.header.frame_id != self.optical:
            raise RuntimeError('RGB image has the wrong optical frame')
        stamp = Time.from_msg(message.header.stamp)
        age = (self.node.get_clock().now().nanoseconds-stamp.nanoseconds)*1e-9
        if not 0 <= age <= self.max_age:
            raise RuntimeError(f'RGB image is stale ({age:.2f}s)')
        tf = self.buffer.lookup_transform(pc.BASE, self.optical, stamp).transform
        from .image_geometry import transform_to_matrix
        return transform_to_matrix(tf)

    def capture(self, after, timeout=10.):
        deadline, used, reason = time.monotonic()+timeout, set(), 'waiting for RGB/TF'
        while time.monotonic() < deadline:
            if not rclpy.ok() or (self.stop is not None and self.stop.is_set()):
                raise KeyboardInterrupt
            with self.lock:
                candidates = [item for item in self.frames if item[0] > after]
            for arrival, message, _ in reversed(candidates):
                if arrival in used or self.info is None:
                    continue
                try:
                    camera = self.camera_pose(message)
                    age = (self.node.get_clock().now().nanoseconds-Time.from_msg(message.header.stamp).nanoseconds)*1e-9
                    if time.monotonic()-age <= after:
                        continue  # Require acquisition after settling, not just delivery.
                    rgb = self.rectify(ib.hf.image_to_numpy(message))
                    with self.lock:
                        depths = list(self.depth_messages)
                    stamp = Time.from_msg(message.header.stamp).nanoseconds
                    depth_message = min(depths, key=lambda m: abs(Time.from_msg(m.header.stamp).nanoseconds-stamp)) if depths else None
                    depth = None
                    if (depth_message is not None and
                            abs(Time.from_msg(depth_message.header.stamp).nanoseconds-stamp) <= 50_000_000 and
                            depth_message.header.frame_id == self.optical and
                            (depth_message.width, depth_message.height) == (message.width, message.height)):
                        depth = ib.hf.image_to_numpy(depth_message).astype(float)
                        # hole_finder.image_to_numpy already converts 16UC1 mm to metres.
                        distortion = np.asarray(self.info.d, float)
                        if np.any(distortion):
                            maps = cv2.initUndistortRectifyMap(self.K, distortion, None, self.K,
                                                             (message.width, message.height), cv2.CV_32FC1)
                            depth = cv2.remap(depth, *maps, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
                except Exception as error:
                    reason = str(error)
                    # A delayed TF may still arrive for this image.
                    continue
                used.add(arrival)
                return dict(arrival=arrival, rgb=rgb, camera=camera, K=self.K.copy(), depth=depth)
            time.sleep(.03)
        raise RuntimeError(f'No fresh image with acquisition-time TF: {reason}')

    def close(self):
        # Finish image/view callbacks before destroying their publishers.
        self._executor.shutdown()
        self._thread.join()
        self.node.destroy_node()

    def latest(self):
        with self.lock:
            item = self.frames[-1] if self.frames else None
        if item is None:
            return None
        arrival, message, _ = item
        try:
            rgb = self.rectify(ib.hf.image_to_numpy(message))
            if self.annotate is not None:
                rgb = self.annotate(rgb, self.K, self.camera_pose(message))
            return arrival, rgb
        except Exception:
            return None


class RackVision:
    def __init__(self, frames, plate, size, max_correction=.12, max_fit_error=.005, max_height_change=.015,
                 depth_tolerance=.008, min_depth_support=80):
        self.frames, self.prior = frames, np.asarray(plate, float)
        self.plate = self.prior.copy()
        self.layout = rl.Layout(self.prior)
        self.sign = self.layout.sign
        length, width = size[:2]
        self.outline = np.array([[-length/2, -width/2, 0.], [length/2, -width/2, 0.],
                                 [length/2, width/2, 0.], [-length/2, width/2, 0.]])
        self.max_correction, self.max_fit_error = max_correction, max_fit_error
        self.max_height_change = max_height_change
        self.depth_tolerance, self.min_depth_support = depth_tolerance, min_depth_support
        self.tracked_reference = None
        self.reference_anchor = None
        self.reference_key = None
        self.target, self.reference = None, None
        self.ready = False
        frames.annotate = self.draw

    def squares(self):
        return np.array([self.layout.square(r, c) for r in range(rl.N_ROWS) for c in range(rl.N_COLS)])

    def rim_depth_points(self, snapshot, fit, predicted):
        """Use bright plate material around openings, excluding hole interiors.

        The mesh floor visible inside the holes is several centimetres lower
        than the top rim. It must not be used as the insertion plane.
        """
        depth = snapshot.get('depth')
        if depth is None:
            raise RuntimeError('Waiting for colour-aligned depth matching the RGB timestamp')
        rgb, K, camera = (snapshot[key] for key in ('rgb', 'K', 'camera'))
        mask = np.zeros(depth.shape, np.uint8)
        cv2.fillPoly(mask, [np.round(fit['plate_corners']).astype(np.int32)], 255)
        for square in warp(predicted, fit['homography']):
            cv2.fillPoly(mask, [np.round(square).astype(np.int32)], 0)
        red, green, blue = [rgb[..., i].astype(np.int16) for i in range(3)]
        white = ((blue-red >= -10) & (green-red >= -20) &
                 (np.minimum.reduce([red, green, blue]) >= 70) &
                 (np.maximum.reduce([red, green, blue]) >= 110))
        y, x = np.where((mask != 0) & white & np.isfinite(depth) & (depth > .05) & (depth < 1.))
        z = depth[y, x]
        points = np.c_[(x-K[0, 2])*z/K[0, 0], (y-K[1, 2])*z/K[1, 1], z]
        return points @ camera[:3, :3].T+camera[:3, 3]

    def confirm_depth(self, points, pose):
        distances = (points-pose[:3, 3]) @ pose[:3, 2]
        support = np.abs(distances) <= self.depth_tolerance
        count = int(np.sum(support))
        if count < self.min_depth_support:
            raise RuntimeError(f'Rack pose lacks top-rim depth support ({count}/{self.min_depth_support} pixels)')
        local = (points[support]-pose[:3, 3]) @ pose[:3, :2]
        if np.ptp(local[:, 0]) < .08 or np.ptp(local[:, 1]) < .04:
            raise RuntimeError('Top-rim depth support does not span the rack')
        return count, float(np.median(distances[support]))

    def fit(self, snapshot):
        rgb, K, camera = (snapshot[key] for key in ('rgb', 'K', 'camera'))
        plate_points = self.outline @ self.prior[:3, :3].T+self.prior[:3, 3]
        initial = rl.Layout(self.prior)
        initial.sign = self.sign
        squares = np.array([initial.square(r, c) for r in range(rl.N_ROWS) for c in range(rl.N_COLS)])
        predicted = project(K, camera, squares)
        fit = align_plate(rgb, project(K, camera, plate_points))
        if fit is None:
            raise RuntimeError('Waiting for visible rack sides and an end to anchor row numbering')
        fit = refine_pattern(rgb, predicted, fit, sf.match_grid)
        fit = refine_openings(rgb, predicted, fit, sf.find_square)
        indices = [index for index, _ in fit['matches']]
        if len(indices) < 4 or len({i//rl.N_COLS for i in indices}) < 2 or len({i%rl.N_COLS for i in indices}) < 2:
            raise RuntimeError('Waiting for opening matches across at least two rows and columns')
        rim_points = self.rim_depth_points(snapshot, fit, predicted)
        # Use actual image opening centres after the boundary has established
        # their identities. Known spacing supplies metric scale and plane depth;
        # the drawing's homography alone is not a rigid 3D robot target.
        pixels = np.asarray([corners.mean(0) for _, corners in fit['matches']], float)
        source = (squares[indices].mean(axis=1)-self.prior[:3, 3]) @ self.prior[:3, :3]
        source[:, 2] = 0.
        ok, _, _, inliers = cv2.solvePnPRansac(source, pixels, K, None, iterationsCount=150,
                                               reprojectionError=3., flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or inliers is None or len(inliers) < 4:
            raise RuntimeError('Opening centres do not agree on a metric rack pose')
        good = inliers.ravel()
        ids = [indices[i] for i in good]
        if len({i//rl.N_COLS for i in ids}) < 2 or len({i%rl.N_COLS for i in ids}) < 2:
            raise RuntimeError('Metric rack fit needs inliers spanning rows and columns')
        solutions = cv2.solvePnPGeneric(source[good], pixels[good], K, None, flags=cv2.SOLVEPNP_IPPE)
        candidates, rejected = [], []
        for rotation, translation in zip(solutions[1], solutions[2]):
            camera_rack = np.eye(4)
            camera_rack[:3, :3] = cv2.Rodrigues(rotation)[0]
            camera_rack[:3, 3] = translation.ravel()
            pose = camera @ camera_rack
            if np.min((source @ camera_rack[:3, :3].T+camera_rack[:3, 3])[:, 2]) <= .04:
                continue
            relative = self.prior[:3, :3].T @ pose[:3, :3]
            yaw = math.atan2(relative[1, 0], relative[0, 0])
            tilt = math.acos(float(np.clip(pose[:3, 2] @ self.prior[:3, 2], -1., 1.)))
            shift = pose[:3, 3]-self.prior[:3, 3]
            projected = cv2.projectPoints(source[good], rotation, translation, K, None)[0].reshape(-1, 2)
            rms_px = float(np.sqrt(np.mean(np.sum((projected-pixels[good])**2, axis=1))))
            rms = rms_px*float(translation[2, 0])/K[0, 0]
            try:
                depth_support, depth_error = self.confirm_depth(rim_points, pose)
            except RuntimeError as error:
                rejected.append(str(error))
                continue
            if (rms > self.max_fit_error or np.linalg.norm(shift) > self.max_correction or
                    abs(yaw) > math.radians(15.) or tilt > math.radians(20.)):
                rejected.append(f'error={rms_px:.1f}px, shift={np.linalg.norm(shift)*1000:.1f}mm, '
                                f'height change={shift[2]*1000:.1f}mm, yaw={math.degrees(yaw):.1f}deg, '
                                f'normal change={math.degrees(tilt):.1f}deg')
                continue
            candidates.append((rms_px+.02*math.degrees(tilt)+abs(depth_error)/self.depth_tolerance, pose,
                               dict(matches=len(good), rms=rms, reprojection_px=rms_px, shift=shift, yaw=yaw,
                                    depth_support=depth_support, depth_error=depth_error,
                                    large_height_correction=abs(shift[2]) > self.max_height_change)))
        if not candidates:
            raise RuntimeError('Metric rack pose inconsistent: '+'; '.join(rejected))
        _, pose, details = min(candidates, key=lambda item: item[0])
        return pose, details

    def localize(self, timeout=20., samples=2):
        deadline, after, previous, count, reason = time.monotonic()+timeout, time.monotonic()+.3, None, 0, ''
        while time.monotonic() < deadline:
            snapshot = self.frames.capture(after, timeout=min(5., max(.1, deadline-time.monotonic())))
            after = snapshot['arrival']
            try:
                pose, details = self.fit(snapshot)
            except (RuntimeError, cv2.error, np.linalg.LinAlgError) as error:
                reason, previous, count = str(error), None, 0
                self.frames.node.get_logger().warning(reason, throttle_duration_sec=3.)
                continue
            stable = (previous is not None and np.linalg.norm(pose[:3, 3]-previous[:3, 3]) < .004 and
                      np.linalg.norm(pose[:3, :3]-previous[:3, :3]) < .04)
            count = count+1 if stable else 1
            previous = pose
            if count >= samples:
                self.plate, self.layout = pose, rl.Layout(pose)
                self.layout.sign = self.sign
                self.ready = True
                return details
        raise RuntimeError(f'Rack image alignment did not stabilize: {reason}')

    def measure(self, plan, timeout=12., samples=3):
        """Reacquire rejected frames without moving the locked cell or desired goal."""
        ref = tuple(plan['reference_cell'])
        if self.reference_key != ref:
            self.reference_key, self.reference_anchor, self.tracked_reference = ref, None, None
        settings = getattr(self.frames, 'settings', {})
        identity_limit = float(settings.get('reference_identity_fraction', .49)) * min(rl.ROW_PITCH, rl.COL_PITCH)
        jump_limit = float(settings.get('reference_jump_mm', 6.)) * .001
        model = self.layout.square(*ref)
        model_centre = model.mean(0)
        previous = model_centre if self.tracked_reference is None else self.tracked_reference.mean(0)
        offsets = [previous - model_centre]
        if np.linalg.norm(offsets[0]) > .001:
            offsets.append(np.zeros(3))  # Also search the fitted-grid position when a track drifts.
        neighbours = [self.layout.square(r, c) for r in (ref[0], ref[0]+1, ref[0]-1)
                      for c in range(rl.N_COLS) if 0 <= r < rl.N_ROWS and
                      r != plan['target_cell'][0] and (r, c) != ref]
        after, deadline, hits, reason = time.monotonic()+.3, time.monotonic()+timeout, [], 'no match'
        rejected = 0
        while time.monotonic() < deadline and len(hits) < max(2, samples):
            try:
                snap = self.frames.capture(after, timeout=min(4., max(.1, deadline-time.monotonic())))
            except RuntimeError as error:
                reason = str(error)
                continue
            after = snap['arrival']
            rgb, K, camera = (snap[key] for key in ('rgb', 'K', 'camera'))
            h, w = rgb.shape[:2]
            accepted = None
            for offset in offsets:
                # Template orientation/scale always comes from the fitted rack.
                # Only its centre is seeded from the last accepted observation.
                pred = project(K, camera, model + offset)
                if np.any(pred < 3) or np.any(pred[:, 0] >= w-3) or np.any(pred[:, 1] >= h-3):
                    reason = 'reference opening outside the image'
                    continue
                side = float(np.mean(np.linalg.norm(pred-np.roll(pred, 1, axis=0), axis=1)))
                others = [p for s in neighbours for p in [project(K, camera, s + offset)] if
                          (p.min(0) > 5).all() and (p[:, 0] < w-5).all() and (p[:, 1] < h-5).all()]
                found = sf.match_grid(rgb, pred, others, search=max(3, min(16, round(.30*side)))) if others else None
                if found is None or found['score'] < .30 or found['margin'] < .025:
                    found = sf.find_square(rgb, pred, margin=.35)
                if found is None or np.linalg.norm(found['corners'].mean(0)-pred.mean(0)) > .4*side:
                    reason = 'no unambiguous nearby reference opening'
                    continue
                measured = found['corners']
                edge = sf.find_square(rgb, measured, margin=.25)
                if edge is not None and np.max(np.linalg.norm(edge['corners']-measured, axis=1)) < .18*side:
                    measured = edge['corners']
                ratios = (np.linalg.norm(measured-np.roll(measured, 1, axis=0), axis=1) /
                          np.linalg.norm(pred-np.roll(pred, 1, axis=0), axis=1))
                if not np.isfinite(measured).all() or np.any((ratios < .75) | (ratios > 1.25)):
                    reason = 'reference rim shape is inconsistent'
                    continue
                points, _ = on_plane(K, camera, measured, self.plate)
                centre = points.mean(0)
                model_error = float(np.linalg.norm(centre-model_centre))
                anchor_error = 0. if self.reference_anchor is None else float(np.linalg.norm(centre-self.reference_anchor))
                jump = float(np.linalg.norm(centre-previous))
                if (model_error > identity_limit or anchor_error > identity_limit or
                        (self.tracked_reference is not None and jump > jump_limit)):
                    reason = (f'locked {rl.label(*ref)}: model offset={model_error*1000:.1f}mm, '
                              f'anchor offset={anchor_error*1000:.1f}mm, jump={jump*1000:.1f}mm; reacquiring')
                    continue
                if hits and np.linalg.norm(centre - np.median([hit[0].mean(0) for hit in hits], axis=0)) > .004:
                    hits = []
                accepted = points, snap, pred
                break
            if accepted is None:
                rejected += 1
                self.frames.node.get_logger().warning(reason, throttle_duration_sec=2.)
                continue
            hits.append(accepted)
        if len(hits) < 2:
            raise RuntimeError(f'Reference {rl.label(*ref)} not reacquired within {timeout:.0f}s: {reason}; tube held')
        median = np.median([hit[0] for hit in hits], axis=0)
        if self.reference_anchor is None:
            self.reference_anchor = median.mean(0).copy()
        self.tracked_reference = median
        if rejected:
            self.frames.node.get_logger().info(f'Reference {rl.label(*ref)} reacquired after {rejected} rejected frames')
        _, snap, pred = hits[-1]
        measured = project(snap['K'], snap['camera'], median)
        _, depths = on_plane(snap['K'], snap['camera'], measured, self.plate)
        return measured, pred, depths, snap

    def draw(self, rgb, K, camera):
        if not self.ready:
            return rgb
        image = rgb.copy()
        for index, corners in enumerate(project(K, camera, self.squares())):
            row, col = divmod(index, rl.N_COLS)
            colour = (255, 220, 0) if (row, col) == self.target else (0, 240, 255) if (row, col) == self.reference else (255, 220, 30)
            centre = corners.mean(0)
            if not (0 <= centre[0] < rgb.shape[1] and 0 <= centre[1] < rgb.shape[0]):
                continue
            cv2.polylines(image, [np.round(corners).astype(np.int32)], True, colour, 1, cv2.LINE_AA)
            name = rl.label(row, col)
            cv2.putText(image, name, tuple(np.round(centre+[-10, 3]).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, .28, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(image, name, tuple(np.round(centre+[-10, 3]).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, .28, colour, 1, cv2.LINE_AA)
        return image
