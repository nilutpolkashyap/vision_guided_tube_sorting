"""Locate and label every cell (hole) of the tube rack relative to the 3x3-dot square on it.

Rack (CAD, test_tube_assembly): top plate 247 x 103 mm, 3 x 8 cells, pitch 29.3 mm along the long side
and 32.5 mm along the short side, grid centred on the plate. The square sits on top of one cell.

Method (one colour + aligned depth frame, camera pose T_base_cam from TF):
  1. find the square (helpers.square_marker); its chamfered corner fixes its orientation
  2. fit the rack's top plate: a plane through the 3D points at the square's height (RANSAC)
  3. square corners -> rays -> plate plane: square centre and edge directions in base_link
  4. plate pixels projected on the two edge directions: the long one (~247 mm) is the column axis;
     the extent midpoints give the plate centre, and the CAD grid is laid out around it
  5. the cell nearest the square is (0, 0); every other cell is labelled by its (row, col) offset,
     positive towards the side opposite the chamfered corner
  6. each cell is classified: 'marker' (under the square, not usable), 'empty' (deep inside),
     'occupied' (something at/above the plate, e.g. a tube), 'unknown' (no depth / out of view)
"""
import cv2
import numpy as np

from helpers.square_marker import WARP, find_square

PLATE = (0.247, 0.103)          # m, long x short
ROWS, COLS = 3, 8
PITCH_COL, PITCH_ROW = 0.0293, 0.0325
CELL_OPENING = 0.026            # m
PLANE_BAND = 0.020              # m, candidate plate points within this of the square's height
PLANE_INLIER = 0.004            # m
EMPTY_DROP = 0.015              # m below the plate inside a cell = empty
MIN_COVER = 0.5                 # depth on >= this fraction of the cell window needed to call it occupied
                                # (< 0.2: empty - no depth deep in a hole; 0.2..0.5: unknown - the few
                                # depth pixels are often just the white rim)
SELF_ABOVE = 0.03               # m closer to the camera than the plate = possible occluder
SELF_BRIDGE = 31                # px gaps closed inside the gripper/held-tube blob
SELF_BAND = 0.15                # bottom fraction of the image where the gripper is
SELF_DILATE = 9                 # px grown around the gripper/held-tube mask (glass has holes in depth)
SELF_BLOCK = 0.3                # cell window this much covered by the gripper/held tube = blocked view
MAX_SNAP = 0.012                # m, square centre must be this close to a CAD cell centre
MIN_CHAMFER_CONTRAST = 0.25     # the chamfered corner is ~0.6-0.8 darker than the others


def _rays(K, uv):
    uv = np.atleast_2d(np.asarray(uv, float))
    r = np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))]
    return r


def _project(K, T_cam_base, P):
    P = np.atleast_2d(P)
    q = (T_cam_base[:3, :3] @ P.T).T + T_cam_base[:3, 3]
    ok = q[:, 2] > 0.01
    uv = np.c_[K[0, 0] * q[:, 0] / q[:, 2] + K[0, 2], K[1, 1] * q[:, 1] / q[:, 2] + K[1, 2]]
    return uv, ok


def chamfer_corner(gray, det):
    """Index (0..3, in det['corners'] order) of the square's chamfered (dark-triangle) inner corner."""
    W = 200
    H = cv2.getPerspectiveTransform(det['corners'], np.float32([[0, 0], [W, 0], [W, W], [0, W]]))
    p = cv2.warpPerspective(gray, H, (W, W)).astype(float)
    # walking in along the diagonal, the border ends ~16 px (of 200) in; at the chamfered corner the
    # dark triangle continues to ~24 px. Sample the band 17-23 px in from each corner.
    means = []
    for sx, sy in [(1, 1), (-1, 1), (-1, -1), (1, -1)]:                 # TL, TR, BR, BL
        cx, cy = (0 if sx > 0 else W - 1), (0 if sy > 0 else W - 1)
        vals = [p[cy + sy * i + dy, cx + sx * i + dx] for i in range(17, 24) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                if 0 <= cy + sy * i + dy < W and 0 <= cx + sx * i + dx < W]
        means.append(float(np.mean(vals)))
    k = int(np.argmin(means))
    contrast = (np.median(means) - means[k]) / max(np.median(means), 1.0)
    return k, contrast


def cloud_base(depth, K, T_base_cam, step=2):
    """3D points in base_link for every `step`-th pixel with depth, plus their pixel coordinates."""
    v, u = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    z = depth[v, u].astype(float) / 1000.0
    m = z > 0
    u, v, z = u[m], v[m], z[m]
    pc = _rays(K, np.c_[u, v]) * z[:, None]
    pb = (T_base_cam[:3, :3] @ pc.T).T + T_base_cam[:3, 3]
    return pb, np.c_[u, v]


def fit_plane(P, iters=300, tol=PLANE_INLIER, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if abs(n[2]) < 0.9:                      # the plate is roughly horizontal
            continue
        inl = np.abs((P - a) @ n) < tol
        if best is None or inl.sum() > best[0]:
            best = (inl.sum(), n, a, inl)
    if best is None:
        return None
    _, n, a, inl = best
    Q = P[inl]                                    # least-squares refine on inliers
    c = Q.mean(0)
    n = np.linalg.svd(Q - c)[2][2]
    n = n if n[2] > 0 else -n
    return n, c, np.abs((P - c) @ n) < tol


def find_holes(color, depth, K, T_base_cam, det=None):
    """Returns dict with 'holes' (list of dicts), 'marker', axes and diagnostics; or raises ValueError."""
    det = det or find_square(color)
    if det is None:
        raise ValueError('square not found in the image')
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    T_cam_base = np.linalg.inv(T_base_cam)

    # square centre in 3D
    u0, v0 = det['center']
    patch = depth[max(0, v0 - 3):v0 + 4, max(0, u0 - 3):u0 + 4]
    patch = patch[patch > 0]
    if patch.size < 5:
        raise ValueError('no depth at the square centre')
    zc = float(np.median(patch)) / 1000.0
    centre = T_base_cam[:3, :3] @ (_rays(K, [(u0, v0)])[0] * zc) + T_base_cam[:3, 3]

    # rack top plate
    P, uv = cloud_base(depth, K, T_base_cam)
    near = np.abs(P[:, 2] - centre[2]) < PLANE_BAND
    if near.sum() < 200:
        raise ValueError('too few points at the rack-top height')
    fit = fit_plane(P[near])
    if fit is None:
        raise ValueError('could not fit the rack top plane')
    n, c, inl = fit
    plate_pts = P[near][inl]
    centre = centre - ((centre - c) @ n) * n       # square centre onto the plate plane

    # square corners on the plate plane
    o = T_base_cam[:3, 3]
    dirs = (T_base_cam[:3, :3] @ _rays(K, det['corners']).T).T
    t = ((c - o) @ n) / (dirs @ n)
    C = o + t[:, None] * dirs                      # 4 x 3, order TL, TR, BR, BL (image order)
    k, contrast = chamfer_corner(gray, det)
    if contrast < MIN_CHAMFER_CONTRAST:      # orientation unclear -> labels could flip: refuse
        raise ValueError(f'cannot tell the square\'s chamfered corner (contrast {contrast:.2f}); '
                         'move closer or improve lighting')
    # axes: from the chamfered corner along its two edges
    a1 = C[(k + 1) % 4] - C[k]
    a2 = C[(k - 1) % 4] - C[k]
    side = 0.5 * (np.linalg.norm(a1) + np.linalg.norm(a2))
    a1 -= (a1 @ n) * n
    a1 /= np.linalg.norm(a1)
    a2 = np.cross(n, a1) if np.cross(n, a1) @ a2 > 0 else -np.cross(n, a1)

    # which axis is the long one: extents of the plate points
    rel = plate_pts - centre
    s1, s2 = rel @ a1, rel @ a2
    lo1, hi1 = np.percentile(s1, [1, 99])
    lo2, hi2 = np.percentile(s2, [1, 99])
    e1, e2 = hi1 - lo1, hi2 - lo2
    if e1 >= e2:
        ax_col, ax_row, mid_col, mid_row, ext = a1, a2, 0.5 * (lo1 + hi1), 0.5 * (lo2 + hi2), (e1, e2)
    else:
        ax_col, ax_row, mid_col, mid_row, ext = a2, a1, 0.5 * (lo2 + hi2), 0.5 * (lo1 + hi1), (e2, e1)
    plate_centre = centre + mid_col * ax_col + mid_row * ax_row

    # CAD grid around the plate centre; the cell nearest the square is (0, 0)
    cells = []
    for r in range(ROWS):
        for cc in range(COLS):
            p = plate_centre + (cc - (COLS - 1) / 2) * PITCH_COL * ax_col + (r - (ROWS - 1) / 2) * PITCH_ROW * ax_row
            cells.append((r, cc, p))
    d = [np.linalg.norm(p - centre) for _, _, p in cells]
    mi = int(np.argmin(d))
    snap = d[mi]
    mr, mc = cells[mi][0], cells[mi][1]
    # snap the whole grid so the square's cell is exactly under the square (the plate extents
    # are less precise than the square), when it is close enough to be the same cell
    shift = (centre - cells[mi][2]) if snap < MAX_SNAP else np.zeros(3)

    selfm = _self_mask(depth, K, T_base_cam, n, c)
    holes = []
    for r, cc, p in cells:
        p = p + shift
        status, note = ('marker', 'square') if (r, cc) == (mr, mc) else _classify(p, n, depth, K, T_cam_base, selfm)
        uvp, ok = _project(K, T_cam_base, p)
        holes.append(dict(row=r - mr, col=cc - mc, label=f'({r - mr:+d},{cc - mc:+d})'.replace('+0', '0'),
                          cad=(r, cc), status=status, note=note, xyz=p.tolist(),
                          pixel=tuple(int(round(x)) for x in uvp[0]) if ok[0] else None))
    return dict(holes=holes, marker=dict(center=centre.tolist(), side_m=side, chamfer=k, chamfer_contrast=contrast,
                                         cad_cell=(mr, mc), snap_m=snap),
                plate=dict(centre=plate_centre.tolist(), extent_m=ext, normal=n.tolist(), n_points=int(len(plate_pts))),
                axes=dict(col=ax_col.tolist(), row=ax_row.tolist()), det=det)


def _self_mask(depth, K, T_base_cam, n, c):
    """Pixels showing the robot's own gripper / held tube: closer to the camera than the plate by
    SELF_ABOVE and connected to the bottom edge of the image (the gripper enters the wrist-camera image
    from the bottom; tubes standing in the rack are separate blobs). Glass gives holes -> dilated."""
    h, w = depth.shape
    vv, uu = np.mgrid[0:h, 0:w]
    rays = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu, float)], -1)
    d = rays @ T_base_cam[:3, :3].T
    o = T_base_cam[:3, 3]
    with np.errstate(divide='ignore', invalid='ignore'):
        t_plate = ((c - o) @ n) / (d @ n)          # camera depth (m) at which each ray meets the plate
    z = depth.astype(float) / 1000.0
    near = ((z > 0) & (z < t_plate - SELF_ABOVE)).astype(np.uint8)
    # bridge the no-depth gaps (glass tube, too-close parts) so tube + gripper form one blob
    near = cv2.morphologyEx(near, cv2.MORPH_CLOSE, np.ones((SELF_BRIDGE, SELF_BRIDGE), np.uint8))
    nlab, lab = cv2.connectedComponents(near)
    # the bottom image rows never have depth: "touching the bottom" = reaching the bottom band
    touching = set(np.unique(lab[int(h * (1 - SELF_BAND)):, :])) - {0}
    mask = np.isin(lab, list(touching)).astype(np.uint8)
    if SELF_DILATE:
        mask = cv2.dilate(mask, np.ones((SELF_DILATE, SELF_DILATE), np.uint8))
    return mask.astype(bool)


def _classify(p, n, depth, K, T_cam_base, selfm=None):
    """(status, note): status 'empty' | 'occupied' | 'unknown' from the depth inside the cell opening."""
    uv, ok = _project(K, T_cam_base, p)
    if not ok[0]:
        return 'unknown', 'behind camera'
    u, v = uv[0]
    h, w = depth.shape
    if not (0 <= u < w and 0 <= v < h):
        return 'unknown', 'outside image'
    # radius of ~1/3 of the opening, in pixels at this distance
    q = T_cam_base[:3, :3] @ p + T_cam_base[:3, 3]
    rpx = max(2, int(K[0, 0] * CELL_OPENING / 3 / q[2]))
    u, v = int(round(u)), int(round(v))
    sl = (slice(max(0, v - rpx), v + rpx + 1), slice(max(0, u - rpx), u + rpx + 1))
    win = depth[sl].astype(float) / 1000.0
    valid = win[win > 0]
    if win.size == 0:
        return 'unknown', 'outside image'
    if selfm is not None and selfm[sl].mean() > SELF_BLOCK:
        return 'unknown', 'view blocked by gripper/held tube'
    cover = valid.size / win.size
    if cover < 0.2:
        return 'empty', f'no depth inside ({cover:.0%})'   # D405 often has no depth deep inside a hole
    if cover < MIN_COVER:
        return 'unknown', f'too little depth ({cover:.0%})'
    # height above the plate of what is seen inside the cell, along the viewing ray
    zc = float(np.median(valid))
    ray = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    T_base_cam = np.linalg.inv(T_cam_base)
    pt = T_base_cam[:3, :3] @ (ray * zc) + T_base_cam[:3, 3]
    height = (pt - p) @ n
    if height < -EMPTY_DROP:
        return 'empty', f'{-height * 1000:.0f} mm below plate'
    return 'occupied', f'something {height * 1000:+.0f} mm vs plate ({cover:.0%} depth)'
