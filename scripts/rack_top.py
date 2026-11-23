"""Rack-top ("major") plane, metric top view and square-opening measurement.

Steps 2-4 of the insertion plan (memory: insertion-strategy):
  fit_plate_height() FLAT TABLE (Bots 2, 3; session.table_flat): the normal is base_link z, known from
                   TF; only the plate height is measured (1-D histogram over the plate footprint).
  fit_plate_plane() the plate top from all depth points inside the plate's predicted footprint and
                   near the predicted plane (RANSAC, after place_testtube/helpers/rack_grid.py),
                   anchored at a predicted plate point. Preferred over fit_top_plane.
  fit_top_plane()  the plate top near a predicted point, from depth: the best-supported camera-facing
                   plane close to the predicted point and normal (tube caps are nearer, the cell
                   bottoms / floor farther).
                   Its normal is the insertion axis; its tilt is what a single square cannot give.
  TopView          homography plane -> image: warps the colour image into a top view of the plate at
                   a fixed scale (RES m/px), axes e1 / e2 in the plate. The square openings' TOP RIMS
                   become true 26 x 26 mm squares even when the camera looks in at an angle (inner
                   walls and the cell bottom are below the plane and are pushed aside, not onto the rim).
  measure_cell()   one opening near a predicted centre, from the lattice bars around it: the bars are
                   bright AND smooth (the cell interiors show the dotted white mesh bottom and grey
                   inner walls), so a bar score averaged along each bar gives a profile across it; the
                   two bars bracketing the cell (known pitch) and their inner edges (the rim) give the
                   centre and size, two halves per edge the yaw.

STATUS (2026-11-21): EXPERIMENTAL, not validated. Offline on the old 480x270 snapshots (top-down,
0.31 m, bars only 2-3 px wide): the local depth plane is unreliable (candidates 7-30 deg off the
rack fit: depth blends the thin bars with the cell bottoms), and with a good plane measure_cell()
found ~30 % of the cells, 2.7 mm mean from the ideal grid, spacings ~5 % too large (plane distance,
or the real pitch differs from the CAD: measure it). To be tuned on 1280x720 frames from the
pre-insertion pose. fit_plate_plane on the same frames, prior up to 10 deg / 10 mm off: stays on the
plate (within 7 mm; without footprint + anchor it jumped to the tube caps, 20-50 mm off) but
tilts 1.5-12 deg from the rack fit, from only 250-420 inlier points (the bars give little valid depth
at this resolution). fit_plate_height (normal known, as on the flat-table bots; here the rack fit's
normal stood in for base z): the height came out the same for a prior off by -10..+10 mm on 3 of 4
frames (-3.5, -2.5, -0.5 mm vs the rack fit, ~1 mm spread); on the 4th two heights 12 mm apart
compete (-13.3 / -1.6 mm). Planned refinement: the plate's tilt from the whole lattice (many squares over
100+ mm make perspective measurable) instead of from depth, which only gives the starting plane.

All coordinates: camera optical frame (m) for 3D, plate coordinates (x along e1, y along e2, m) for
the top view.
"""
import cv2
import numpy as np

import hole_finder as hf

RES = 0.0005                 # m per top-view pixel
CUTOUT = hf.RACK['cutout']   # m, square opening


def fit_top_plane(depth, K, centre_cam, n_prior=None, radius=0.045, tol=0.002, min_frac=0.08,
                  max_offset=0.008, max_angle_deg=15.0):
    """Plate-top plane near the predicted rim point ``centre_cam`` (3D, camera frame), or None:
    dict(n, d, inliers, rms, offset, angle_deg).

    Candidates are the large camera-facing planes among the depth points around the point. Tube
    caps in filled cells are NEARER than the plate and the cell bottoms / floor are farther, so
    the plate is the best-supported candidate that passes within ``max_offset`` of the predicted
    point and (with ``n_prior``, e.g. from the marker) lies within ``max_angle_deg`` of it.
    n points towards the camera (n_z < 0); points p on the plane satisfy n.p + d = 0 (d > 0 is
    the plane's distance from the camera).
    """
    c = np.asarray(centre_cam, float)
    u, v = hf.project(K, c)[0]
    r_px = radius * K[0, 0] / c[2]
    H, W = depth.shape
    vv, uu = np.mgrid[0:H, 0:W]
    m = ((uu - u) ** 2 + (vv - v) ** 2 < r_px ** 2) & (depth > 0) & (depth < hf.HOLE['max_range'])
    if m.sum() < 200:
        return None
    z = depth[m]
    P = np.stack([(uu[m] - K[0, 2]) * z / K[0, 0], (vv[m] - K[1, 2]) * z / K[1, 1], z], 1).astype(float)
    if len(P) > 20000:
        P = P[np.random.default_rng(0).choice(len(P), 20000, replace=False)]
    best = None
    for n, d, Q in hf._planes(P, tol, n_planes=5, min_frac=min_frac):
        if n[2] > 0:
            n, d = -n, -d
        offset = float(n @ c + d)
        angle = float(np.degrees(np.arccos(min(1.0, abs(n @ n_prior))))) if n_prior is not None else 0.0
        if abs(offset) > max_offset or angle > max_angle_deg:
            continue
        if best is None or len(Q) > best['inliers']:
            best = {'n': n, 'd': float(d), 'inliers': len(Q), 'rms': float(np.sqrt(np.mean((Q @ n + d) ** 2))),
                    'offset': offset, 'angle_deg': angle}
    return best


def base_up_in_camera(T_base_opt):
    """base_link z (up) in the camera optical frame: the plate normal on a flat table."""
    return np.asarray(T_base_opt, float)[:3, :3].T @ np.array([0.0, 0.0, 1.0])


def fit_plate_height(depth, K, n, d_prior, band=0.020, footprint=None, step=2, bin_m=0.001, tol=0.002):
    """Plate-top plane with a KNOWN normal (flat table: n = -base_up_in_camera, pointing to the camera):
    only its offset d is measured. dict(n, d, inliers, rms, shift) or None; shift = d - d_prior (m).

    The signed distance of every depth point in ``footprint`` (image polygon, px) to the prior plane
    is histogrammed within +-``band``; the plate top is the strongest 1 mm bin (tube caps lie
    >= 20 mm nearer, cell bottoms ~60 mm farther, both outside the band), refined by the mean of
    the points within ``tol`` of it. One number from thousands of points: far more robust than a
    tilt fit, which is what fails on the thin bars.
    """
    n = np.asarray(n, float)
    n = n / np.linalg.norm(n)
    d0 = float(d_prior)
    if n[2] > 0:
        n, d0 = -n, -d0
    H, W = depth.shape
    vv, uu = np.mgrid[0:H:step, 0:W:step]
    z = depth[vv, uu].astype(float)
    m = (z > 0) & (z < hf.HOLE['max_range'])
    if footprint is not None:
        poly = np.zeros((H, W), np.uint8)
        cv2.fillPoly(poly, [np.round(np.asarray(footprint)).astype(np.int32)], 1)
        m &= poly[vv, uu] > 0
    z, u, v = z[m], uu[m], vv[m]
    P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
    r = P @ n + d0                                           # > 0: nearer the camera than the prior
    r = r[np.abs(r) < band]
    if len(r) < 100:
        return None
    hist, edges = np.histogram(r, bins=int(round(2 * band / bin_m)), range=(-band, band))
    k = int(np.argmax(hist))
    peak = 0.5 * (edges[k] + edges[k + 1])
    sel = r[np.abs(r - peak) < tol]
    shift = float(np.mean(sel))
    return {'n': n, 'd': d0 - shift, 'inliers': int(len(sel)), 'rms': float(np.std(sel)), 'shift': -shift}


def fit_plate_plane(depth, K, n_prior, d_prior, band=0.020, tol=0.004, refine_tol=0.002,
                    max_angle_deg=15.0, iters=300, step=2, footprint=None, anchor=None, max_offset=0.008, seed=0):
    """Plate-top plane from ALL depth points near a predicted plane (method of the teammate's
    place_testtube/helpers/rack_grid.py, in the camera frame): or None. dict(n, d, inliers, rms, angle_deg).

    Prior n_prior, d_prior (n.p + d = 0, camera frame, e.g. from the marker / layout). Points within
    ``band`` of it, inside ``footprint`` (image polygon of the plate, Nx2 px; whole image if None),
    are the candidates: tube caps
    (>= 20 mm above the plate in filled cells) and the cell bottoms / table (60 mm below) fall
    outside the band, so the plate's bars dominate. RANSAC (3-point planes within max_angle_deg
    of the prior, inliers within ``tol``), then least-squares refits on the inliers within
    ``tol`` and then ``refine_tol``. With ``anchor`` (a predicted 3D point on the plate) a candidate
    must pass within ``max_offset`` of it: without the footprint and the anchor, a prior a few degrees
    off locked onto the tube caps 20-50 mm above the plate (offline test). Unlike fit_top_plane it does not need the 26 mm cells to
    leave many plate pixels near one cell: the plate spans 247 x 103 mm.
    n points towards the camera (n_z < 0).
    """
    n0 = np.asarray(n_prior, float)
    n0 = n0 / np.linalg.norm(n0)
    d0 = float(d_prior)
    if n0[2] > 0:
        n0, d0 = -n0, -d0
    H, W = depth.shape
    vv, uu = np.mgrid[0:H:step, 0:W:step]
    z = depth[vv, uu].astype(float)
    m = (z > 0) & (z < hf.HOLE['max_range'])
    if footprint is not None:
        poly = np.zeros((H, W), np.uint8)
        cv2.fillPoly(poly, [np.round(np.asarray(footprint)).astype(np.int32)], 1)
        m &= poly[vv, uu] > 0
    z, u, v = z[m], uu[m], vv[m]
    P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
    P = P[np.abs(P @ n0 + d0) < band]
    if len(P) < 300:
        return None
    rng = np.random.default_rng(seed)
    cos_max = np.cos(np.radians(max_angle_deg))
    best = None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        if abs(n @ n0) < cos_max:
            continue
        if anchor is not None and abs((np.asarray(anchor) - a) @ n) > max_offset:
            continue
        cnt = int(np.count_nonzero(np.abs((P - a) @ n) < tol))
        if best is None or cnt > best[0]:
            best = (cnt, n, a)
    if best is None:
        return None
    _, n, a = best
    d = -float(n @ a)
    for t in (tol, refine_tol):
        Q = P[np.abs(P @ n + d) < t]
        if len(Q) < 100:
            return None
        c = Q.mean(0)
        n = np.linalg.svd(Q - c, full_matrices=False)[2][2]
        n = n if n @ n0 > 0 else -n
        d = -float(n @ c)
    Q = P[np.abs(P @ n + d) < refine_tol]
    return {'n': n, 'd': d, 'inliers': len(Q), 'rms': float(np.sqrt(np.mean((Q @ n + d) ** 2))),
            'angle_deg': float(np.degrees(np.arccos(min(1.0, abs(n @ n0)))))}


class TopView:
    """Metric top view of the plane (n, d) around ``origin_guess`` with axis ``e1_guess`` (camera frame)."""

    def __init__(self, K, n, d, origin_guess, e1_guess, extent=((-0.03, 0.06), (-0.03, 0.03)), res=RES):
        self.K, self.n, self.res = K, np.asarray(n, float), res
        o = np.asarray(origin_guess, float)
        self.O = o - (self.n @ o + d) * self.n                  # onto the plane
        e1 = np.asarray(e1_guess, float)
        e1 = e1 - (e1 @ self.n) * self.n
        self.e1 = e1 / np.linalg.norm(e1)
        self.e2 = np.cross(self.n, self.e1)
        (self.x0, x1), (self.y0, y1) = extent
        self.size = (int(round((x1 - self.x0) / res)), int(round((y1 - self.y0) / res)))
        M = np.column_stack([self.e1 * res, self.e2 * res, self.O + self.e1 * self.x0 + self.e2 * self.y0])
        self.H = K @ M                                          # top-view pixel (i, j, 1) -> image (homogeneous)

    def warp(self, img):
        return cv2.warpPerspective(img, self.H, self.size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def to_px(self, x, y):
        return (x - self.x0) / self.res, (y - self.y0) / self.res

    def to_cam(self, x, y):
        return self.O + self.e1 * x + self.e2 * y

    def to_image(self, x, y):
        return hf.project(self.K, self.to_cam(x, y))[0]

    def from_cam(self, p):
        q = np.asarray(p, float) - self.O
        return float(q @ self.e1), float(q @ self.e2)


# ---------------------------------------------------------------- lattice-bar measurement
PITCH = hf.RACK['pitch']     # (along e1, along e2) m


def barness(top_rgb, res=RES):
    """Per-pixel "plate top bar" score in the top view: bright AND smooth. The cell interiors show
    the white mesh bottom (dotted, i.e. textured) and grey inner walls (darker)."""
    g = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lo, hi = np.percentile(g, 5), np.percentile(g, 99)
    g = np.clip((g - lo) / (hi - lo + 1e-6), 0, 1)
    k = max(3, int(round(0.0025 / res)) | 1)                 # 2.5 mm window
    mean = cv2.blur(g, (k, k))
    std = np.sqrt(np.maximum(cv2.blur(g * g, (k, k)) - mean ** 2, 0))
    return cv2.GaussianBlur(mean - 2.5 * std, (0, 0), 0.6 / (res * 1000))


def _bars(profile, res):
    """Bar centres (index) = local maxima of the profile that stand out."""
    p = profile
    lo, hi = np.percentile(p, 20), p.max()
    peaks = [i for i in range(1, len(p) - 1) if p[i] >= p[i - 1] and p[i] > p[i + 1] and p[i] > lo + 0.5 * (hi - lo)]
    # merge peaks closer than 2 mm
    out = []
    for i in peaks:
        if out and (i - out[-1]) * res < 0.002:
            if p[i] > p[out[-1]]:
                out[-1] = i
        else:
            out.append(i)
    return out


def _inner_edge(profile, peak, towards):
    """Sub-pixel position of the steepest fall from the bar at ``peak`` towards index ``towards``."""
    step = 1 if towards > peak else -1
    idx = np.arange(peak, towards, step)
    if len(idx) < 3:
        return None
    vals = profile[idx]
    g = np.diff(vals)                                        # negative = falling away from the bar
    i = int(np.argmin(g))
    off = 0.0
    if 0 < i < len(g) - 1:
        den = g[i - 1] - 2 * g[i] + g[i + 1]
        off = 0.5 * (g[i - 1] - g[i + 1]) / den if den > 0 else 0.0
    return peak + step * (i + 0.5 + off)


def _cell_edges(B, view, c, axis, span, search):
    """Rim edges (top-view index) of the cell around centre index ``c`` along ``axis`` (0: x / e1,
    1: y / e2), from the profile averaged over ``span`` (index range along the other axis)."""
    res = view.res
    pitch = PITCH[axis] / res
    lo, hi = int(round(c - pitch - search / res)), int(round(c + pitch + search / res))
    n = B.shape[1 - axis]
    lo, hi = max(lo, 0), min(hi, n - 1)
    s0, s1 = span
    strip = B[s0:s1, lo:hi] if axis == 0 else B[lo:hi, s0:s1].T
    prof = strip.mean(axis=0)
    bars = [lo + b for b in _bars(prof, res)]
    best = None
    for a, b in zip(bars[:-1], bars[1:]):
        if abs((b - a) - pitch) < 0.12 * pitch:
            mid = (a + b) / 2
            if abs(mid - c) * res <= search and (best is None or abs(mid - c) < abs(best[0] + best[1] - 2 * c) / 2):
                best = (a, b)
    if best is None:
        return None
    full = np.zeros(n, np.float32)
    full[lo:hi] = prof
    e0 = _inner_edge(full, best[0], best[1])
    e1 = _inner_edge(full, best[1], best[0])
    return None if e0 is None or e1 is None else (e0, e1)


def measure_cell(top_rgb, view, centre_xy, search=0.010, B=None):
    """Square opening of the cell near ``centre_xy`` (plate coordinates, m), from the lattice bars
    around it. Returns dict(x, y, w, h, yaw_deg, ok) or None. ``search`` must stay below half a
    pitch (14 mm), or a neighbouring cell can be taken."""
    res = view.res
    B = barness(top_rgb, res) if B is None else B
    cx, cy = view.to_px(*centre_xy)
    half = CUTOUT / 2 / res
    out = {}
    for axis, c, other in ((0, cx, cy), (1, cy, cx)):
        halves = []
        for a0, a1 in ((-0.4, -0.05), (0.05, 0.4)):          # two halves along the edge -> angle
            span = (int(round(other + a0 * 2 * half)), int(round(other + a1 * 2 * half)))
            if span[0] < 0 or span[1] > B.shape[axis]:
                return None
            e = _cell_edges(B, view, c, axis, span, search)
            if e is None:
                return None
            halves.append((e, (span[0] + span[1]) / 2))
        out[axis] = halves
    xl = np.mean([h[0][0] for h in out[0]]); xr = np.mean([h[0][1] for h in out[0]])
    yb = np.mean([h[0][0] for h in out[1]]); yt = np.mean([h[0][1] for h in out[1]])
    (ex0, sx0), (ex1, sx1) = out[0]
    (ey0, sy0), (ey1, sy1) = out[1]
    yaw_x = -np.degrees(np.arctan2(np.mean(ex1) - np.mean(ex0), sx1 - sx0))   # vertical edges
    yaw_y = np.degrees(np.arctan2(np.mean(ey1) - np.mean(ey0), sy1 - sy0))    # horizontal edges
    w, h = (xr - xl) * res, (yt - yb) * res
    ok = abs(w / CUTOUT - 1) < 0.15 and abs(h / CUTOUT - 1) < 0.15
    return {'x': float(view.x0 + (xl + xr) / 2 * res), 'y': float(view.y0 + (yb + yt) / 2 * res),
            'w': float(w), 'h': float(h), 'yaw_deg': float((yaw_x + yaw_y) / 2), 'ok': bool(ok)}
