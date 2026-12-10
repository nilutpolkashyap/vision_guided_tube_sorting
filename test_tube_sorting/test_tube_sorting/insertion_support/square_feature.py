"""The 4 corners of one square cell opening in the image, near where the prior predicts them.

Used by ibvs_reference.py on the reference cell (the next row): the plate top is white, the opening
shows what is below it (table, cell bottom), which is darker. Steps:
  1. ROI around the predicted corners (+ ``margin`` x the predicted side, to absorb prior errors);
  2. "not plate" mask: below 85 % of the brightest pixels (the bars; real rack, whose openings show a
     white mesh with dark holes) or, if that finds nothing, Otsu (sim); the connected region nearest the predicted
     centre whose area is within 0.5-1.6 x the predicted one;
  3. its contour -> 4 corners (approxPolyDP), then each side refined by a line fit to the contour
     points between the corners (away from the corners), corners = intersections of adjacent lines;
  4. corners ordered like the predicted ones (best cyclic match).
Sub-pixel through the line fits. Returns dict(corners 4x2, centre, area_ratio, residual_px) or None.

Note: seen at an angle, the 3 mm thick rim shows its inner face on the far side, moving that edge
outwards by ~3 mm x tan(view angle) (< 1 mm within ~15 deg of the optical axis).
"""
import math

import cv2
import numpy as np


def _cyclic_match(found, pred):
    """``found`` (4x2) reordered to best match ``pred`` (4x2), either direction."""
    best, best_d = None, np.inf
    for seq in (found, found[::-1]):
        for k in range(4):
            cand = np.roll(seq, -k, axis=0)
            d = float(np.sum(np.linalg.norm(cand - pred, axis=1)))
            if d < best_d:
                best, best_d = cand, d
    return best


def _line(points):
    vx, vy, x0, y0 = cv2.fitLine(points.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    n = np.array([-vy, vx])                                  # normal
    return n, float(n @ [x0, y0]), points


def _intersect(l1, l2):
    A = np.array([l1[0], l2[0]])
    return np.linalg.solve(A, [l1[1], l2[1]])


def find_square(rgb, pred_corners, margin=0.6, debug=None, thresh='auto'):
    """thresh: 'bars' (below 85 % of the brightest bars), 'otsu', or 'auto' = bars, then otsu."""
    if thresh == 'auto':
        r = find_square(rgb, pred_corners, margin, None, 'bars')
        if r is None:
            r = find_square(rgb, pred_corners, margin, None, 'otsu')
        if r is not None and debug is not None:
            _draw(debug, pred_corners, r['corners'])
        return r
    pred = np.asarray(pred_corners, float)
    side = float(np.mean(np.linalg.norm(pred - np.roll(pred, -1, axis=0), axis=1)))
    h, w = rgb.shape[:2]
    pad = margin * side
    x0, y0 = np.floor(pred.min(0) - pad).astype(int)
    x1, y1 = np.ceil(pred.max(0) + pad).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < side or y1 - y0 < side:
        return None
    grey = cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY)
    grey = cv2.GaussianBlur(grey, (3, 3), 0)
    if thresh == 'bars':
        # real rack: the plate-top bars are the brightest thing in the ROI (white, lit from above); the
        # openings show a white mesh with dark holes, inner wall faces and shadow: all darker than the bars
        level = 0.85 * float(np.percentile(grey, 98))
        dark = (grey < level).astype(np.uint8) * 255
    else:
        _, dark = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    k = max(3, int(side * 0.04) | 1)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(dark, 8)
    c_pred = pred.mean(0) - [x0, y0]
    area_pred = cv2.contourArea(pred.astype(np.float32))
    best = None
    for i in range(1, n):
        ratio = stats[i, cv2.CC_STAT_AREA] / area_pred
        if not 0.5 < ratio < 1.6:
            continue
        d = np.linalg.norm(cent[i] - c_pred)
        if d < 0.6 * side and (best is None or d < best[1]):
            best = (i, d, ratio)
    if best is None:
        return None
    mask = (lab == best[0]).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
    peri = cv2.arcLength(cnt.astype(np.float32), True)
    approx = cv2.approxPolyDP(cnt.astype(np.float32), 0.04 * peri, True).reshape(-1, 2)
    if len(approx) != 4:
        return None
    # refine: line through the contour points of each side, away from the corners
    idx = [int(np.argmin(np.linalg.norm(cnt - a, axis=1))) for a in approx]
    lines = []
    for j in range(4):
        a, b = idx[j], idx[(j + 1) % 4]
        seg = cnt[a:b + 1] if a < b else np.vstack([cnt[a:], cnt[:b + 1]])
        trim = int(0.15 * len(seg))
        seg = seg[trim:len(seg) - trim]
        if len(seg) < 5:
            return None
        lines.append(_line(seg))
    corners = np.array([_intersect(lines[j - 1], lines[j]) for j in range(4)]) + [x0, y0]
    residual = float(np.mean([np.mean(np.abs(l[2] @ l[0] - l[1])) for l in lines]))
    corners = _cyclic_match(corners, pred)
    if debug is not None:
        _draw(debug, pred, corners)
    return {'corners': corners, 'centre': corners.mean(0), 'area_ratio': float(best[2]), 'residual_px': residual,
            'thresh': thresh}


def _draw(img, pred, corners):
    cv2.polylines(img, [np.asarray(pred).astype(np.int32)], True, (0, 200, 255), 1)
    cv2.polylines(img, [np.round(corners).astype(np.int32)], True, (0, 255, 0), 1)
    for p in corners:
        cv2.circle(img, tuple(int(round(v)) for v in p), 3, (0, 255, 0), -1)


def _render(shape, origin, squares, hull_margin):
    """Template: 255 on the plate bars around ``squares`` (px polygons), 0 in the openings, plus the
    mask (1 inside the plate region considered)."""
    h, w = shape
    tpl = np.zeros((h, w), np.uint8)
    mask = np.zeros((h, w), np.uint8)
    pts = np.vstack(squares) - origin
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
    c = hull.mean(0)
    hull = c + (hull - c) * hull_margin
    cv2.fillPoly(mask, [np.round(hull * 8).astype(np.int32)], 1, cv2.LINE_8, 3)
    tpl[mask > 0] = 255
    for s in squares:
        cv2.fillPoly(tpl, [np.round((s - origin) * 8).astype(np.int32)], 0, cv2.LINE_8, 3)
    return tpl, mask


def match_grid(rgb, ref_pred, other_preds, search=25, max_angle_deg=3.0, angle_step_deg=0.5, debug=None):
    """The reference square by matching the expected bar / opening pattern of several cells at once.

    ``ref_pred`` (4x2) and ``other_preds`` (list of 4x2): the prior's predicted openings (px) of the
    reference cell and its neighbours. The whole pattern is moved rigidly in the image (shift up to
    ``search`` px, rotation about the reference centre up to ``max_angle_deg``; scale fixed: the
    height is the plan's) to best match the grey image (normalised correlation, plate bars bright,
    openings dark). Robust to broken bars, leaking openings and the mesh bottom; the pattern repeats
    every row / column, so the prior must be within half a pitch. Returns dict(corners, centre,
    shift_px, angle_deg, score, margin) or None; margin = best score - best score at least one
    half pitch away (ambiguity).
    """
    ref_pred = np.asarray(ref_pred, float)
    squares = [ref_pred] + [np.asarray(p, float) for p in other_preds]
    c_ref = ref_pred.mean(0)
    side = float(np.mean(np.linalg.norm(ref_pred - np.roll(ref_pred, -1, axis=0), axis=1)))
    allp = np.vstack(squares)
    pad = search + 0.5 * side
    H, W = rgb.shape[:2]
    x0, y0 = np.floor(allp.min(0) - pad).astype(int)
    x1, y1 = np.ceil(allp.max(0) + pad).astype(int)
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    grey = cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY), (3, 3), 0)
    img = grey[y0:y1, x0:x1]
    # template window: the pattern's bounding box (+ a bar's width), at zero shift it sits at (tx, ty)
    m = 0.25 * side
    tx0, ty0 = np.floor(allp.min(0) - m).astype(int)
    tx1, ty1 = np.ceil(allp.max(0) + m).astype(int)
    if img.shape[0] < ty1 - ty0 or img.shape[1] < tx1 - tx0:
        return None
    best = None
    scores = {}
    for ang in np.arange(-max_angle_deg, max_angle_deg + 1e-9, angle_step_deg):
        a = math.radians(ang)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        rot = [(s - c_ref) @ R.T + c_ref for s in squares]
        tpl, mask = _render((ty1 - ty0, tx1 - tx0), np.array([tx0, ty0], float), rot, 1.0 + 0.5 * m / side)
        res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED, mask=mask)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        # restrict to |shift| <= search
        ox, oy = tx0 - x0, ty0 - y0                            # zero-shift location in res
        yy, xx = np.mgrid[0:res.shape[0], 0:res.shape[1]]
        res[(np.abs(xx - ox) > search) | (np.abs(yy - oy) > search)] = -1.0
        j = np.unravel_index(int(np.argmax(res)), res.shape)
        scores[ang] = res
        if best is None or res[j] > best[0]:
            best = (float(res[j]), ang, j, ox, oy, res)
    score, ang, (jy, jx), ox, oy, res = best
    if score < 0.2:
        return None

    def sub(f, i):
        if 0 < i < len(f) - 1:
            d = f[i - 1] - 2 * f[i] + f[i + 1]
            return 0.5 * (f[i - 1] - f[i + 1]) / d if d < 0 else 0.0
        return 0.0
    dx = jx + sub(res[jy, :], jx) - ox
    dy = jy + sub(res[:, jx], jy) - oy
    # ambiguity: the best score at least half a pitch (~0.55 side) from the peak
    yy, xx = np.mgrid[0:res.shape[0], 0:res.shape[1]]
    far = np.hypot(xx - jx, yy - jy) > 0.55 * side
    margin = float(score - (res[far].max() if far.any() else -1.0))
    a = math.radians(ang)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    corners = (ref_pred - c_ref) @ R.T + c_ref + [dx, dy]
    if debug is not None:
        for s in squares:
            cv2.polylines(debug, [np.round((s - c_ref) @ R.T + c_ref + [dx, dy]).astype(np.int32)], True,
                          (255, 200, 0), 1)
        _draw(debug, ref_pred, corners)
    return {'corners': corners, 'centre': corners.mean(0), 'shift_px': (float(dx), float(dy)),
            'angle_deg': float(ang), 'score': score, 'margin': margin}
