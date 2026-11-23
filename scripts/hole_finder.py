#!/usr/bin/env python3
"""Find the holes (empty cells) of a tube rack in the wrist RealSense's RGB-D feed.

Live:
    python3 hole_finder.py                     # window: holes drawn, base_link xyz printed
    python3 hole_finder.py --no-camera         # never start the RealSense driver
If no camera is publishing yet, the script starts the RealSense driver itself
(realsense2_camera rs_launch.py, aligned depth on) and stops it on exit. base_link
coordinates also need the robot (TF base_link -> camera); without it only pixels are shown.
    keys:  s = save a snapshot (rgb + depth + K + camera pose) to snapshots/   q = quit

Offline (tune find_holes() on a saved snapshot, no ROS needed):
    python3 hole_finder.py --snapshot snapshots/20261119_180000.npz

Holes: the CAD rack (RACK, from test_tube_assembly/*.stl) is fitted onto the rack's top plane
and each CAD cell is classified empty / occupied, so every hole comes with its row / col;
if the fit fails, the depth "pits" (magenta in the window) are used directly.

The image processing is all in find_holes(); everything else is plumbing:
    colour image + depth aligned to colour + camera_info  ->  find_holes()  ->
    pixel (u, v) + depth  ->  3D point in the camera optical frame  ->  TF  ->  base_link
Holes found are also published as a PoseArray (base_link) on /hole_finder/holes.
"""

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

COLOR_TOPIC = '/camera/camera/color/image_raw'
DEPTH_TOPIC = '/camera/camera/aligned_depth_to_color/image_raw'   # needs align_depth.enable:=true
INFO_TOPIC = '/camera/camera/color/camera_info'
BASE_FRAME = 'base_link'
DEPTH_SCALE = 0.001        # 16UC1 depth units -> m (realsense-ros publishes mm). 32FC1 is already m.

# RealSense driver started by this script when no camera is publishing (same as bringup.launch.py)
# Profile: the D405 is on a USB 2.0 cable (480 Mb/s). There the driver's default 848x480 runs
# at only 10 Hz, and 640x480x30 is bandwidth-limited (colour ~10 Hz). 480x270x30 measured a
# full 30 Hz for colour and aligned depth (2026-11-19). With a USB 3 cable: 848x480x30.
CAMERA_PROFILE = '480x270x30'
REALSENSE_LAUNCH = ['ros2', 'launch', 'realsense2_camera', 'rs_launch.py',
                    'camera_name:=camera', 'camera_namespace:=camera',
                    f'depth_module.depth_profile:={CAMERA_PROFILE}',
                    f'depth_module.color_profile:={CAMERA_PROFILE}',   # D405: colour comes from the depth module
                    'align_depth.enable:=true', 'pointcloud.enable:=false',
                    'decimation_filter.enable:=false',      # keep full depth detail around the hole edges
                    'spatial_filter.enable:=true', 'temporal_filter.enable:=true',
                    'hole_filling_filter.enable:=false']    # would fill in the holes we are looking for

# find_holes() tuning. Rack cell: ~29 mm free width, 41 mm pitch (tube_insertion_baseline/geometry).
HOLE = {
    'width': 0.029,            # m, expected hole width
    'size_tolerance': 0.5,     # accept equivalent diameter within (1 +- this) x expected
    'min_drop': 0.015,         # m, hole interior must be this much farther than its rim
    'rim_window': 0.045,       # m, window for the rim depth: must be wider than a hole (~1.5x)
    'min_solidity': 0.80,      # contour area / convex hull area (rejects ragged edges)
    'max_aspect': 1.6,         # bounding-box aspect ratio (holes are ~ square / round)
    'max_range': 0.60,         # m, ignore depth beyond this (D405 is good up to ~0.5 m)
    'invalid_is_deep': True,   # D405 often returns no depth inside a deep narrow hole
}


# Table segmentation: wood colour in OpenCV HSV (H 0-180, S/V 0-255). Measured on the lab
# table with the D405 (2026-11-19): open wood H 17-23, S 48-83, V 93-127; wood in the rack's
# shadow H 19-35, S 19-94, V 79-113. The white rack and the caps read H ~85-100 (bluish
# white balance), so hue separates them. Hue is meaningless on near-grey pixels: S >= min.
# V and S widened for lighter / brighter wood (glare, more light): on the test frame this
# leaves 0% of the caps and ~3% of the rack (specks, removed by the opening) as wood.
TABLE = {
    'h_range': (8, 35),
    's_range': (15, 150),
    'v_range': (40, 255),
    'close_px': 7,             # close small gaps in the table mask (wood grain, specks)
    'min_roi_frac': 0.015,     # fraction of the image; smaller blobs (cable, clutter) are ignored
    # Height above the table, from depth: the table plane is fitted to the wood-coloured
    # pixels, and only what rises above it is searched. Glare on the table, paper (the ArUco
    # card) and tubes lying on the table are not wood-coloured but sit at table height.
    # Measured 2026-11-19: rack 50-67 mm, lying tubes 3-7 mm, card and open table 0 +- 3 mm.
    'min_height': 0.020,       # m above the table plane
    'plane_tol': 0.005,        # m, RANSAC inlier distance for the table plane
}


# Rack model from the CAD (test_tube_assembly/test_tube_assembly - Part 2.stl, the top plate),
# in metres, plate frame: origin at the plate centre, x along the long side, z up.
# Plate 247 x 103 x 3 mm; 3 x 8 square cut-outs ~26 mm wide; pitch 29.3 mm (x) / 32.5 mm (y);
# the grid is centred on the plate. Tube (TEST_TUBE.stl): 25 mm diameter, 140 mm long.
RACK = {
    'plate': (0.247, 0.103),
    'rows': 3, 'cols': 8,
    'pitch': (0.0293, 0.0325),     # (x, y)
    'cutout': 0.026,
    'tube_diameter': 0.025,
    'empty_fraction': 0.5,         # a cell is empty if >= this fraction of its opening is magenta
    'max_size_error': 0.35,        # rack-top candidate: plane extent within +-35% of the plate size
    'search_mm': 24,               # +- translation searched when sliding the model onto the plane
    'search_deg': 20,              # +- rotation searched (the rough axis is poor when tubes hide the plate)
    'soft_edge': 0.002,            # m, blur of the CAD material raster (sigma) for a peaked score
    'min_score': 0.45,             # fraction of plate points on CAD material to accept the fit
                                   #   (thin walls + depth smoothing: a good fit scored ~0.6 at 480x270)
    'occupied_height': 0.015,      # m above the plate inside a cell opening = a tube stands there
    'occupied_fraction': 0.3,      # ... over at least this fraction of the opening (tube or cap glare)
    'glare_v': 245, 'glare_s': 60,  # blown-out, unsaturated = specular metal cap (it returns no depth)
}


def rack_cells(rack=RACK):
    """[(row, col, x, y)] cell centres in the plate frame (m)."""
    px, py = rack['pitch']
    return [(r, c, (c - (rack['cols'] - 1) / 2) * px, (r - (rack['rows'] - 1) / 2) * py)
            for r in range(rack['rows']) for c in range(rack['cols'])]


_MATERIAL_CACHE = {}


def _plate_material(rack=RACK, res=0.001, margin=0.03):
    """Raster of the plate in its own frame (1 = plate material, 0 = cut-out or outside)."""
    key = (id(rack), res, margin)
    if key not in _MATERIAL_CACHE:
        _MATERIAL_CACHE[key] = _plate_material_raster(rack, res, margin)
    return _MATERIAL_CACHE[key]


def _plate_material_raster(rack, res, margin):
    W, H = rack['plate']
    n = np.ceil((np.array([W, H]) + 2 * margin) / res).astype(int)
    img = np.zeros((n[1], n[0]), np.uint8)
    org = np.array([W / 2 + margin, H / 2 + margin])          # plate-frame (0,0) -> raster
    to_px = lambda x, y: (int(round((x + org[0]) / res)), int(round((y + org[1]) / res)))  # noqa: E731
    cv2.rectangle(img, to_px(-W / 2, -H / 2), to_px(W / 2, H / 2), 1, -1)
    h = rack['cutout'] / 2
    for _, _, x, y in rack_cells(rack):
        cv2.rectangle(img, to_px(x - h, y - h), to_px(x + h, y + h), 0, -1)
    # Soft edges: depth smoothing smears the 3 mm walls by a few mm, so a hard on/off raster
    # gives a flat score over several mm and the search stops anywhere on it. Blurred, the
    # score peaks where the walls line up.
    sigma = rack['soft_edge'] / res
    soft = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma)
    return soft, org, res


# ----------------------------------------------------------------------------- image processing
def fit_plane(P, tol, iterations=150, rng=None):
    """RANSAC plane through points P (N, 3): (n, d) with n.x + d = 0, |n| = 1 and n
    pointing toward the camera (n_z < 0), refined by least squares on the inliers."""
    rng = rng if rng is not None else np.random.default_rng(0)
    best, best_count = None, 0
    for _ in range(iterations):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        count = int((np.abs(P @ n - n @ a) < tol).sum())
        if count > best_count:
            best, best_count = (n, -n @ a), count
    if best is None:
        return None
    n, d = best
    inliers = P[np.abs(P @ n + d) < tol]
    centre = inliers.mean(axis=0)
    q = inliers - centre
    n = np.linalg.eigh(q.T @ q)[1][:, 0]          # normal = least-variance direction (3x3, cheap)
    n = n if n[2] < 0 else -n
    return n, -n @ centre


def height_above_table(table, depth, K, params=TABLE):
    """Height (m) of every pixel above the plane fitted to the table pixels
    (+ = toward the camera, NaN = no depth), or None if no plane could be fitted."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    H, W = depth.shape
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    X = np.stack([(uu - cx) * depth / fx, (vv - cy) * depth / fy, depth], axis=-1)
    P = X[(table > 0) & (depth > 0)]
    if len(P) < 500:
        return None
    rng = np.random.default_rng(0)
    if len(P) > 5000:
        P = P[rng.choice(len(P), 5000, replace=False)]
    plane = fit_plane(P, params['plane_tol'], rng=rng)
    if plane is None:
        return None
    n, d = plane
    h = X @ n + d
    h[depth <= 0] = np.nan
    return h


def segment_table(rgb, depth=None, K=None, params=TABLE):
    """Split the image into table and the region to search for holes.

    1. Colour: pixels of wood colour (HSV ranges in TABLE) are table.
    2. Height (if depth and K are given): the table plane is fitted to those pixels, and
       only pixels at least ``min_height`` above it can belong to the rack. This removes
       what is not wood-coloured but lies on the table: glare, paper, lying tubes.
    Returns (table, roi), uint8 masks (255 = yes). ``roi`` is the convex hull of every
    blob of at least ``min_roi_frac`` of the image: the rack is a rectangle, and its cells
    (where the camera sees down to the floor at table height or gets no depth) leave
    notches in the blob that must still count as rack.
    """
    p = params
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lo = np.array([p['h_range'][0], p['s_range'][0], p['v_range'][0]], np.uint8)
    hi = np.array([p['h_range'][1], p['s_range'][1], p['v_range'][1]], np.uint8)
    table = cv2.inRange(hsv, lo, hi)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p['close_px'], p['close_px']))
    table = cv2.morphologyEx(table, cv2.MORPH_CLOSE, k)     # fill specks inside the wood
    table = cv2.morphologyEx(table, cv2.MORPH_OPEN, k)      # drop isolated wood-coloured specks

    rest = cv2.bitwise_not(table)
    if depth is not None and K is not None:
        h = height_above_table(table, depth, K, p)
        if h is not None:
            raised = np.nan_to_num(h, nan=0.0) >= p['min_height']
            rest[~raised] = 0
            # rejoin the rack across its cells (no depth / floor at table height)
            rest = cv2.morphologyEx(rest, cv2.MORPH_CLOSE, cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * p['close_px'] + 1, 2 * p['close_px'] + 1)))
    rest = cv2.morphologyEx(rest, cv2.MORPH_OPEN, k)
    roi = np.zeros_like(rest)
    min_area = p['min_roi_frac'] * rest.size
    contours, _ = cv2.findContours(rest, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if cv2.contourArea(c) >= min_area:
            cv2.drawContours(roi, [cv2.convexHull(c)], -1, 255, thickness=cv2.FILLED)
    return table, roi


def _planes(P, tol, n_planes=3, min_frac=0.15, max_tilt_deg=35.0):
    """Up to ``n_planes`` large camera-facing planes in P, extracted one after another."""
    rng = np.random.default_rng(0)
    left, total, out = P, len(P), []
    for _ in range(n_planes):
        if len(left) < min_frac * total or len(left) < 50:
            break
        plane = fit_plane(left, tol, rng=rng)
        if plane is None:
            break
        n, d = plane
        inl = np.abs(left @ n + d) < tol
        if inl.sum() >= min_frac * total and np.degrees(np.arccos(min(1.0, abs(n[2])))) <= max_tilt_deg:
            out.append((n, d, left[inl]))
        left = left[~inl]
    return out


def _slide(q, material, org, res, centre, angle, search_m, search_deg, step_m, step_deg):
    """Search translation/rotation of the model that puts most plane points ``q`` (N, 2,
    plane coords) on plate material. Returns (score, centre, angle)."""
    best = (-1.0, centre, angle)
    shifts = np.arange(-search_m, search_m + 1e-9, step_m)
    dx, dy = np.meshgrid(shifts, shifts)
    dx, dy = dx.ravel(), dy.ravel()
    H, W = material.shape
    for da in np.radians(np.arange(-search_deg, search_deg + 1e-9, step_deg)):
        a = angle + da
        c, s_ = np.cos(a), np.sin(a)
        # model frame coords of every point for every shift: R(-a) (q - centre - shift)
        rel = q - centre
        mx = c * rel[:, 0] + s_ * rel[:, 1]
        my = -s_ * rel[:, 0] + c * rel[:, 1]
        sx = c * dx + s_ * dy
        sy = -s_ * dx + c * dy
        ix = np.round((mx[None, :] - sx[:, None] + org[0]) / res).astype(int)
        iy = np.round((my[None, :] - sy[:, None] + org[1]) / res).astype(int)
        inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        hit = np.zeros(ix.shape, np.float32)
        hit[inside] = material[iy[inside], ix[inside]]
        scores = hit.mean(axis=1)
        k = int(np.argmax(scores))
        if scores[k] > best[0]:
            shift = np.array([dx[k], dy[k]])
            best = (float(scores[k]), centre + shift, a)
    return best


def _track_rack(P, prev, material, org, res, rack, tol, rng):
    """Refit starting from the previous frame's fit: the plane through the points near the
    previous plate, then a small search around the previous pose. None if it does not hold."""
    near = P[np.abs(P @ prev['n'] + prev['d']) < 0.015]
    if len(near) < 200:
        return None
    plane = fit_plane(near, tol, iterations=60, rng=rng)
    if plane is None:
        return None
    n, d = plane
    pts = near[np.abs(near @ n + d) < tol]
    o = prev['origin'] - (prev['origin'] @ n + d) * n          # previous centre, on the new plane
    e1 = prev['e1'] - (prev['e1'] @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    q_all = np.stack([(pts - o) @ e1, (pts - o) @ e2], axis=1)
    q = q_all[rng.choice(len(q_all), min(len(q_all), 1200), replace=False)]
    score, centre, angle = _slide(q, material, org, res, np.zeros(2), 0.0, 0.006, 3.0, 0.002, 1.0)
    score, centre, angle = _slide(q, material, org, res, centre, angle, 0.002, 1.0, 0.0005, 0.25)
    if score < rack['min_score']:
        return None
    c, s_ = np.cos(angle), np.sin(angle)
    E1 = c * e1 + s_ * e2
    return {'n': n, 'd': d, 'origin': o + centre[0] * e1 + centre[1] * e2,
            'e1': E1, 'e2': np.cross(n, E1), 'score': score, 'tracked': True}


def fit_rack(depth, K, roi, rack=RACK, tol=0.004, prev=None):
    """Fit the CAD rack (top plate) onto the RGB-D frame.

    1. Candidate planes in the rack region (RANSAC, one after another): the rack top, and
       possibly the caps of tubes standing in it, or the floor seen through the cells.
    2. For each, its points are expressed in 2D plane coordinates; principal axes give the
       rough orientation, the extent the rough centre. A plane whose extent is nowhere near
       the plate size is skipped.
    3. The model is slid / rotated (coarse, then fine) so that as many plane points as
       possible fall on plate *material* (not in a cut-out, not outside the plate). The
       cut-out pattern fixes the position to about a millimetre, even when tubes hide part
       of the plate. The best-scoring candidate is the rack top.
    With ``prev`` (the previous frame's fit), it first only tracks: refits the plane near
    the previous plate and searches +-6 mm / +-3 deg around the previous pose (~5x faster);
    the full search runs only if that fails.
    Returns dict(n, d, origin, e1, e2, score) (plate frame -> camera: p = origin + x e1 + y e2),
    or None.
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    v, u = np.nonzero((roi > 0) & (depth > 0))
    if len(v) < 300:
        return None
    z = depth[v, u]
    P = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)
    rng = np.random.default_rng(0)
    if len(P) > 15000:
        P = P[rng.choice(len(P), 15000, replace=False)]
    material, org, res = _plate_material(rack)
    if prev is not None:
        tracked = _track_rack(P, prev, material, org, res, rack, tol, rng)
        if tracked is not None:
            return tracked
    W, H = rack['plate']
    best = None
    for n, d, pts in _planes(P, tol):
        o = pts.mean(axis=0)
        o = o - (o @ n + d) * n                               # onto the plane
        # in-plane principal axes
        a = np.cross(n, [1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.cross(n, [0.0, 1.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(n, a)
        q = np.stack([(pts - o) @ a, (pts - o) @ b], axis=1)
        evals, evecs = np.linalg.eigh(np.cov(q.T))
        major = evecs[:, 1]
        e1 = major[0] * a + major[1] * b                      # long side of the plate
        e2 = np.cross(n, e1)                                  # in-plane, right-handed with n
        q = np.stack([(pts - o) @ e1, (pts - o) @ e2], axis=1)
        lo, hi = np.percentile(q, 2, axis=0), np.percentile(q, 98, axis=0)
        ext = hi - lo
        if ext[0] < (1 - rack['max_size_error']) * W * 0.5 or ext[0] > (1 + rack['max_size_error']) * W \
                or ext[1] > (1 + rack['max_size_error']) * H:
            continue                                          # not plate-sized
        centre0 = (lo + hi) / 2
        q_all = q
        q = q_all[rng.choice(len(q_all), min(len(q_all), 600), replace=False)]
        sm = rack['search_mm'] / 1000
        # coarse -> fine: (points, +-shift, +-angle, shift step, angle step)
        score, centre, angle = _slide(q, material, org, res, centre0, 0.0, sm, rack['search_deg'], 0.004, 2.5)
        q = q_all[rng.choice(len(q_all), min(len(q_all), 1500), replace=False)]
        score, centre, angle = _slide(q, material, org, res, centre, angle, 0.004, 2.0, 0.001, 0.5)
        score, centre, angle = _slide(q, material, org, res, centre, angle, 0.001, 0.5, 0.00025, 0.125)
        if best is None or score > best['score']:
            c, s_ = np.cos(angle), np.sin(angle)
            E1 = c * e1 + s_ * e2
            E2 = np.cross(n, E1)
            best = {'n': n, 'd': d, 'origin': o + centre[0] * e1 + centre[1] * e2,
                    'e1': E1, 'e2': E2, 'score': score, 'tracked': False}
    return best


def project(K, P):
    """Camera-frame points (N, 3) -> pixels (N, 2)."""
    P = np.atleast_2d(P)
    return np.stack([K[0, 0] * P[:, 0] / P[:, 2] + K[0, 2], K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]], axis=1)


def rack_cell_states(fit, drop_mask, K, depth=None, rgb=None, rack=RACK):
    """Every CAD cell on the fitted rack: centre (camera frame), pixel, magenta fraction of
    its opening (sampled on a 7 x 7 grid over the inner 80 %), and empty / occupied.
    Occupied (a tube stands there or a cap hangs over it, so nothing can go in) if enough of
    the opening is ``occupied_height`` above the plate or is cap glare (no depth, blown-out
    white), whatever the magenta says; otherwise empty if enough of it is magenta."""
    glare = None
    if rgb is not None:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        glare = (hsv[..., 2] >= rack['glare_v']) & (hsv[..., 1] < rack['glare_s'])
    H, W = drop_mask.shape
    g = np.linspace(-0.4, 0.4, 7) * rack['cutout']
    gx, gy = np.meshgrid(g, g)
    cells = []
    for r, c, x, y in rack_cells(rack):
        centre = fit['origin'] + x * fit['e1'] + y * fit['e2']
        samples = fit['origin'] + (x + gx.ravel())[:, None] * fit['e1'] + (y + gy.ravel())[:, None] * fit['e2']
        uv = np.round(project(K, samples)).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        frac = float((drop_mask[uv[ok, 1], uv[ok, 0]] > 0).mean()) if ok.sum() >= 0.5 * len(ok) else float('nan')
        tube = False
        if depth is not None and ok.any():
            zs = depth[uv[ok, 1], uv[ok, 0]]
            rays = np.stack([(uv[ok, 0] - K[0, 2]) / K[0, 0], (uv[ok, 1] - K[1, 2]) / K[1, 1], np.ones(ok.sum())], 1)
            above = (rays * zs[:, None]) @ fit['n'] + fit['d']     # + = toward the camera
            blocked = (zs > 0) & (above > rack['occupied_height'])
            if glare is not None:
                blocked |= (zs <= 0) & glare[uv[ok, 1], uv[ok, 0]]
            tube = bool(blocked.mean() >= rack['occupied_fraction'])
        u, v = project(K, centre)[0]
        cells.append({'row': r, 'col': c, 'centre': centre, 'u': float(u), 'v': float(v), 'fraction': frac,
                      'tube': tube, 'empty': bool(not tube and frac >= rack['empty_fraction'])})
    return cells


FX_TUNED = 245.0      # px: focal length of the 480x270 stream the pixel kernels were tuned on


def kpx(K, n):
    """Odd kernel size: ``n`` px at the tuned resolution, scaled to this camera's focal length."""
    return max(3, int(round(n * K[0, 0] / FX_TUNED)) | 1)


def pit_mask(depth, K, roi, params=HOLE):
    """Depth "pits" (holes) inside ``roi`` (uint8 mask): (mask uint8 0/255, rim depth map),
    or None if the ROI has too little depth.

    A grey-level opening of the depth image with a square window wider than a hole fills
    every pit up to its rim; drop = depth - opening is large only inside holes (see
    find_holes()).
    """
    p = params
    in_roi = roi > 0
    valid = (depth > 0) & (depth < p['max_range'])
    if (valid & in_roi).sum() < 100:
        return None
    d = depth.astype(np.float32).copy()
    far = float(np.percentile(d[valid], 99)) + 0.05
    d[~valid] = far if p['invalid_is_deep'] else 0.0
    d = cv2.medianBlur(d, 5)
    z_near = float(np.percentile(depth[valid & in_roi], 25))   # rack top: nearer surface in the ROI
    win = max(5, int(round(K[0, 0] * p['rim_window'] / z_near)) | 1)        # odd, pixels
    # Square window: OpenCV erodes/dilates a rectangle one row and one column at a time,
    # ~40x faster than an ellipse of the same size (3 ms vs 110 ms at 79 px on a D405 frame).
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (win, win))
    rim = cv2.morphologyEx(d, cv2.MORPH_OPEN, se)          # pits filled up to their rim
    drop = d - rim
    mask = ((drop > p['min_drop']) & (rim < p['max_range'])).astype(np.uint8) * 255
    if not p['invalid_is_deep']:
        mask[~valid] = 0
    mask[~in_roi] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((kpx(K, 3),) * 2, np.uint8))
    return mask, rim


def find_hole_near(rgb, depth, K, uv_pred, radius_px, params=HOLE, rack=RACK):
    """Measure ONE hole near a predicted pixel (for visual servoing).

    Colour decides the outline: the rack's top faces and walls are white, the opening (the
    mesh bottom seen through it) is darker. Pixels below the 60th brightness percentile inside
    a disc of ``radius_px`` around ``uv_pred``, opened 3x3, split into one region per cell; the
    region containing (or nearest to) the prediction is the hole. Depth alone can't do this:
    the 3 mm walls are smoothed away and neighbouring cells merge into one pit.
    Depth gives the rim depth Z: the nearer surface (20th percentile) in a ring around the
    region, i.e. the plate top, not the table beyond the rack edge.
    Rejected if the region's size is more than 40 % off the CAD cut-out.
    No CAD rack fit is used: this is a measurement, independent of the geometric prior.

    Note: the region is the bottom seen through the opening; off-axis its centre is shifted
    by parallax from the rim centre (consistent for a given view, a few mm).

    Returns (hole or None, debug image BGR). hole: dict(u, v, z (rim depth, m), size_m,
    area_px, source).
    """
    H, W = depth.shape
    c0 = (int(round(uv_pred[0])), int(round(uv_pred[1])))
    roi = np.zeros((H, W), np.uint8)
    cv2.circle(roi, c0, int(radius_px), 255, -1)
    dbg = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.circle(dbg, c0, int(radius_px), (0, 255, 255), 1)
    cv2.drawMarker(dbg, c0, (0, 255, 255), cv2.MARKER_CROSS, 12, 1)
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    vals = grey[roi > 0]
    if len(vals) < 50:
        return None, dbg
    dark = ((grey < np.percentile(vals, 60)) & (roi > 0)).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((kpx(K, 3),) * 2, np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(dark)
    if n <= 1:
        return None, dbg
    k = lab[min(max(c0[1], 0), H - 1), min(max(c0[0], 0), W - 1)]
    if k == 0:
        k = 1 + int(np.argmin(np.hypot(cents[1:, 0] - c0[0], cents[1:, 1] - c0[1])))
    region = (lab == k).astype(np.uint8) * 255
    u, v = cents[k]
    ring = (cv2.dilate(region, np.ones((kpx(K, 15),) * 2, np.uint8))
            & ~cv2.dilate(region, np.ones((kpx(K, 5),) * 2, np.uint8)))
    zr = depth[(ring > 0) & (depth > 0)]
    if len(zr) < 10:
        return None, dbg
    z = float(np.percentile(zr, 20))
    area = float(stats[k, cv2.CC_STAT_AREA])
    size_m = np.sqrt(area) * z / K[0, 0]
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(dbg, contours, -1, (255, 0, 255), 1)
    if abs(size_m / rack['cutout'] - 1.0) > 0.40:
        cv2.putText(dbg, f'rejected: {size_m * 1000:.0f} mm', (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        return None, dbg
    cv2.drawMarker(dbg, (int(round(u)), int(round(v))), (0, 255, 0), cv2.MARKER_CROSS, 14, 1)
    return {'u': float(u), 'v': float(v), 'z': z, 'size_m': float(size_m), 'area_px': area,
            'source': 'rgb'}, dbg


def find_holes(rgb, depth, K, params=HOLE, table_params=TABLE, prev_fit=None):
    """Find rack holes in one aligned RGB-D frame.

    rgb:   (H, W, 3) uint8, RGB
    depth: (H, W) float32 metres along the optical axis, 0 = no data
    K:     3x3 intrinsics of the colour camera (depth is aligned to it)
    Returns (holes, debug). Each hole: dict(u, v, z, diameter_m, score), (u, v) the
    hole centre in pixels and z the depth (m) of the rim around it. debug: dict of
    masks, 'table' / 'roi' (segment_table) and 'drop' (hole candidates).

    Step 1, segment_table(): pixels of wood colour are table, and of the rest only what
    rises above the table plane is kept; holes are searched only there (the rack), so
    the table's grain, glare, shadows, paper and missing depth cannot produce false holes.

    Idea: a hole is a "pit" in the depth image: a region narrower than ~1.5 cells that
    is clearly *farther* than the rack top around it. A grey-level opening of the
    depth image (erode, then dilate, with a window wider than a hole) fills every
    such pit up to its rim level and leaves everything wider (the table, the rack
    top) and everything closer (tubes standing in cells) unchanged. So
        drop = depth - opening(depth)        (a "white top-hat")
    is large only inside holes, whatever the distance or tilt of the rack. Blobs of
    `drop` are then kept only if their size matches a hole at that distance and
    their shape is compact.
    """
    p = params
    table, roi = segment_table(rgb, depth, K, table_params)
    debug = {'table': table, 'roi': roi, 'drop': np.zeros(depth.shape, np.uint8)}
    pits = pit_mask(depth, K, roi, p)
    if pits is None:
        return [], debug
    mask, rim = pits
    fx = K[0, 0]
    debug['drop'] = mask

    holes = []
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv2.contourArea(c)
        if area < 20:
            continue
        m = cv2.moments(c)
        u, v = m['m10'] / m['m00'], m['m01'] / m['m00']
        # rim depth around this blob -> expected hole size in pixels at that distance
        x, y, w, h = cv2.boundingRect(c)
        z = float(np.median(rim[y:y + h, x:x + w]))
        if not 0 < z < p['max_range']:
            continue
        diameter_m = 2.0 * np.sqrt(area / np.pi) * z / fx
        size_err = abs(diameter_m / p['width'] - 1.0)
        solidity = area / max(cv2.contourArea(cv2.convexHull(c)), 1e-6)
        aspect = max(w, h) / max(min(w, h), 1)
        if size_err > p['size_tolerance'] or solidity < p['min_solidity'] or aspect > p['max_aspect']:
            continue
        holes.append({'u': u, 'v': v, 'z': z, 'diameter_m': diameter_m,
                      'score': float(solidity * (1.0 - size_err))})
    holes.sort(key=lambda h: -h['score'])

    # Overlay the CAD rack on its top plane. If it fits, the holes are the empty CAD cells
    # (exact centres on the plate, with row/col), otherwise the magenta blobs above.
    fit = fit_rack(depth, K, roi, prev=prev_fit)
    debug['rack'] = None
    if fit is not None and fit['score'] >= RACK['min_score']:
        cells = rack_cell_states(fit, mask, K, depth, rgb)
        debug['rack'] = {'fit': fit, 'cells': cells, 'K': K}
        holes = [{'u': c['u'], 'v': c['v'], 'z': float(c['centre'][2]), 'diameter_m': RACK['cutout'],
                  'score': c['fraction'], 'row': c['row'], 'col': c['col']}
                 for c in cells if c['empty']]
    return holes, debug


# ----------------------------------------------------------------------------- geometry helpers
def deproject(u, v, z, K):
    """Pixel + depth -> 3D point in the optical frame (z forward, x right, y down)."""
    return np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])


def transform_to_matrix(tf):
    r, t = tf.rotation, tf.translation
    x, y, z, w = r.x, r.y, r.z, r.w
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = (t.x, t.y, t.z)
    return T


def image_to_numpy(msg):
    if msg.encoding in ('rgb8', 'bgr8'):
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        a = a.reshape(msg.height, msg.width, 3)
        return a[:, :, ::-1].copy() if msg.encoding == 'bgr8' else a.copy()
    if msg.encoding in ('16UC1', 'mono16'):
        a = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
        return a.astype(np.float32) * DEPTH_SCALE
    if msg.encoding == '32FC1':
        a = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, :msg.width]
        return np.nan_to_num(a, nan=0.0).copy()
    raise ValueError(f'unsupported image encoding {msg.encoding}')


def draw(rgb, holes, debug, points_base=None):
    out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = out.copy()
    overlay[debug['table'] > 0] = (80, 80, 80)              # table: greyed out
    overlay[debug['drop'] > 0] = (255, 0, 255)              # hole candidates: magenta
    out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
    contours, _ = cv2.findContours(debug['roi'], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 255, 255), 2)   # search region: yellow outline
    rack = debug.get('rack')
    if rack is not None:
        f, K_ = rack['fit'], rack['K']
        W, H = RACK['plate']
        corners = [f['origin'] + sx * W / 2 * f['e1'] + sy * H / 2 * f['e2']
                   for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        cv2.polylines(out, [np.round(project(K_, np.array(corners))).astype(np.int32)], True, (255, 255, 0), 1)
        h = RACK['cutout'] / 2
        for c in rack['cells']:
            sq = [c['centre'] + sx * h * f['e1'] + sy * h * f['e2'] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            colour = (0, 255, 0) if c['empty'] else (0, 0, 255)
            cv2.polylines(out, [np.round(project(K_, np.array(sq))).astype(np.int32)], True, colour, 1)
    for i, h in enumerate(holes):
        c = (int(round(h['u'])), int(round(h['v'])))
        cv2.drawMarker(out, c, (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
        label = f"{i}" if 'row' not in h else f"r{h['row']}c{h['col']}"
        if points_base is not None and points_base[i] is not None:
            p = points_base[i]
            label += f" ({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})"
        cv2.putText(out, label, (c[0] + 8, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    return out


def masks_strip(debug, width=1200):
    """table | roi | drop masks side by side, scaled to ``width`` px."""
    strip = np.hstack([debug['table'], debug['roi'], debug['drop']])
    scale = width / strip.shape[1]
    return cv2.resize(strip, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


# ----------------------------------------------------------------------------- offline mode
def run_snapshot(path):
    data = np.load(path)
    rgb, depth, K = data['rgb'], data['depth'], data['K']
    T = data['T_base_camera'] if 'T_base_camera' in data else None
    holes, debug = find_holes(rgb, depth, K)
    points = [None if T is None else (T @ np.append(deproject(h['u'], h['v'], h['z'], K), 1))[:3]
              for h in holes]
    report(holes, points)
    cv2.imshow('holes', draw(rgb, holes, debug, points))
    cv2.imshow('masks: table | search region | hole candidates', masks_strip(debug))
    print('press any key in the image window to quit')
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return 0


def report(holes, points):
    print(f'{len(holes)} hole(s)')
    for i, (h, p) in enumerate(zip(holes, points)):
        where = '' if p is None else f'  base_link ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})'
        print(f"  {i}: pixel ({h['u']:.1f}, {h['v']:.1f})  rim depth {h['z']:.3f} m  "
              f"size {h['diameter_m'] * 1000:.0f} mm  score {h['score']:.2f}{where}")


# ----------------------------------------------------------------------------- camera driver
def camera_publishing(node, wait=3.0):
    """True if something already publishes the colour topic (e.g. bringup.launch.py)."""
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if node.count_publishers(COLOR_TOPIC) > 0:
            return True
        time.sleep(0.2)
    return False


def start_camera():
    print('No camera on ' + COLOR_TOPIC + ': starting the RealSense driver\n  ' + ' '.join(REALSENSE_LAUNCH))
    # own process group, so stop_camera() also ends the driver node the launch started
    return subprocess.Popen(REALSENSE_LAUNCH, start_new_session=True)


def stop_camera(proc):
    if proc is None or proc.poll() is not None:
        return
    print('stopping the RealSense driver ...')
    for sig, wait in ((signal.SIGINT, 10.0), (signal.SIGTERM, 5.0), (signal.SIGKILL, 2.0)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


# ----------------------------------------------------------------------------- live mode
def run_live(launch_camera=True):
    import message_filters
    import rclpy
    from geometry_msgs.msg import Pose, PoseArray
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.duration import Duration
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_ros import Buffer, TransformException, TransformListener

    class HoleFinder(Node):
        def __init__(self):
            super().__init__('hole_finder')
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.lock = threading.Lock()
            self.frame = None          # latest (rgb, depth, K, frame_id, stamp)
            self.K = None
            self.create_subscription(CameraInfo, INFO_TOPIC, self.on_info, qos_profile_sensor_data)
            color = message_filters.Subscriber(self, Image, COLOR_TOPIC, qos_profile=qos_profile_sensor_data)
            depth = message_filters.Subscriber(self, Image, DEPTH_TOPIC, qos_profile=qos_profile_sensor_data)
            self.sync = message_filters.ApproximateTimeSynchronizer([color, depth], queue_size=5, slop=0.05)
            self.sync.registerCallback(self.on_rgbd)
            self.pub = self.create_publisher(PoseArray, '~/holes', 10)

        def on_info(self, msg):
            self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)

        def on_rgbd(self, color_msg, depth_msg):
            if self.K is None:
                return
            rgb, depth = image_to_numpy(color_msg), image_to_numpy(depth_msg)
            if rgb.shape[:2] != depth.shape:
                self.get_logger().error(f'depth {depth.shape} not aligned to colour {rgb.shape[:2]}: '
                                        'launch the camera with align_depth.enable:=true',
                                        throttle_duration_sec=5.0)
                return
            with self.lock:
                self.frame = (rgb, depth, self.K.copy(), color_msg.header.frame_id, color_msg.header.stamp)

        def camera_in_base(self, frame_id, stamp):
            try:
                tf = self.tf_buffer.lookup_transform(BASE_FRAME, frame_id, Time.from_msg(stamp),
                                                     timeout=Duration(seconds=0.2))
            except TransformException:
                try:
                    tf = self.tf_buffer.lookup_transform(BASE_FRAME, frame_id, Time())
                except TransformException as e:
                    self.get_logger().warn(f'TF {BASE_FRAME} <- {frame_id}: {e}', throttle_duration_sec=5.0)
                    return None
            return transform_to_matrix(tf.transform)

    rclpy.init()
    node = HoleFinder()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    camera = None
    if launch_camera and not camera_publishing(node):
        camera = start_camera()
    print('s = save snapshot, q = quit (click the image window first)')
    last = None
    prev_fit = None
    try:
        while rclpy.ok():
            if camera is not None and camera.poll() is not None:
                print(f'RealSense driver exited (code {camera.returncode}): is the D405 plugged in, '
                      'or is another driver already using it?')
                break
            with node.lock:
                frame = node.frame
            if frame is None or frame is last:
                if frame is None:
                    print('waiting for colour + aligned depth + camera_info ...')
                    time.sleep(1.0)
                else:
                    cv2.waitKey(10)
                continue
            last = frame
            rgb, depth, K, frame_id, stamp = frame
            holes, debug = find_holes(rgb, depth, K, prev_fit=prev_fit)
            prev_fit = debug['rack']['fit'] if debug.get('rack') else None   # track the rack next frame
            T = node.camera_in_base(frame_id, stamp)
            points = [None if T is None else (T @ np.append(deproject(h['u'], h['v'], h['z'], K), 1))[:3]
                      for h in holes]

            msg = PoseArray()
            msg.header.frame_id, msg.header.stamp = BASE_FRAME, stamp
            for p in points:
                if p is not None:
                    pose = Pose()
                    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in p)
                    pose.orientation.w = 1.0
                    msg.poses.append(pose)
            node.pub.publish(msg)

            image = draw(rgb, holes, debug, points)
            valid = depth[depth > 0]
            status = f'{len(holes)} holes | median depth {np.median(valid):.3f} m' if valid.size else 'no depth'
            cv2.putText(image, status + ' | s=save q=quit', (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 2)
            cv2.imshow('holes', image)
            cv2.imshow('masks: table | search region | hole candidates', masks_strip(debug))
            key = cv2.waitKey(10) & 0xFF
            if key == ord('s'):
                os.makedirs(os.path.join(HERE, 'snapshots'), exist_ok=True)
                path = os.path.join(HERE, 'snapshots', datetime.now().strftime('%Y%m%d_%H%M%S') + '.npz')
                extra = {} if T is None else {'T_base_camera': T}
                np.savez_compressed(path, rgb=rgb, depth=depth, K=K, frame_id=frame_id, **extra)
                print(f'saved {path}')
                report(holes, points)
            elif key == ord('q'):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        stop_camera(camera)
        # stop spinning before shutdown: shutting down under a spinning executor aborts (core dump)
        executor.shutdown(timeout_sec=2.0)
        spinner.join(timeout=2.0)
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--snapshot', help='run find_holes() on a saved .npz instead of the live feed')
    parser.add_argument('--no-camera', action='store_true',
                        help='do not start the RealSense driver, even if no camera is publishing')
    args, _ = parser.parse_known_args()
    return run_snapshot(args.snapshot) if args.snapshot else run_live(not args.no_camera)


if __name__ == '__main__':
    sys.exit(main())
