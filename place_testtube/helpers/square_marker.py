"""Find the black-bordered square with a 3x3 grid of dots (the target feature on the rack).

Shape-based, so it works at any position, size and rotation in the image:
  1. dark regions (Otsu threshold) -> contours that are convex quadrilaterals, roughly square
  2. unwarp each candidate to a 90x90 patch
  3. accept it if it has a dark border ring, a light inside, and 9 dark dots on a 3x3 grid
"""
import cv2
import numpy as np

WARP = 90                      # unwarped patch size (px)
BORDER = 0.16                  # border ring width as a fraction of the side


def _order(pts):
    """Corners in order top-left, top-right, bottom-right, bottom-left."""
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def _check(gray, quad):
    """Score 0..1 for 'this quad is the dot-grid marker', plus dot count."""
    H = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [WARP, 0], [WARP, WARP], [0, WARP]]))
    patch = cv2.warpPerspective(gray, H, (WARP, WARP))
    _, bw = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)   # white = light
    b = int(WARP * BORDER)
    ring = np.ones_like(bw, bool)
    ring[b:-b, b:-b] = False
    border_dark = 1.0 - bw[ring].mean() / 255.0
    inner = bw[b + 3:-b - 3, b + 3:-b - 3]
    inside_light = inner.mean() / 255.0
    # dots: dark blobs inside
    n, _, stats, cent = cv2.connectedComponentsWithStats(255 - inner, 8)
    side = inner.shape[0]
    dots = [c for c, s in zip(cent[1:], stats[1:]) if 0.002 * side * side < s[cv2.CC_STAT_AREA] < 0.06 * side * side]
    grid = 0.0
    if 4 <= len(dots) <= 12:
        dots = np.array(dots) / side             # 0..1 inside the inner area
        # each dot near one of the 3x3 grid positions?
        cells = np.round(dots * 3 - 0.5).clip(0, 2)
        occupied = len({tuple(c) for c in cells.astype(int)})
        grid = occupied / 9.0
    score = border_dark * inside_light * (0.3 + 0.7 * grid)
    return score, len(dots), border_dark, inside_light


def find_square(bgr, min_side=12, max_side=400, min_score=0.35):
    """Return dict(center=(u, v), corners=4x2, side=px, score) of the best marker, or None."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    best = None
    for bw in (cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1],
               cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 10)):
        contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            peri = cv2.arcLength(c, True)
            if peri < 4 * min_side or peri > 4 * max_side:
                continue
            approx = cv2.approxPolyDP(c, 0.04 * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            quad = _order(approx.reshape(4, 2).astype(np.float32))
            sides = np.linalg.norm(quad - np.roll(quad, -1, 0), axis=1)
            if sides.min() < min_side or sides.max() / sides.min() > 1.6:
                continue
            if cv2.contourArea(approx) < 0.6 * sides.mean() ** 2:
                continue
            score, ndots, _, _ = _check(gray, quad)
            if score >= min_score and (best is None or score > best['score']):
                # centre = intersection of the diagonals (exact for a perspective view)
                p1, p3, p2, p4 = quad[0], quad[2], quad[1], quad[3]
                A = np.array([p3 - p1, p2 - p4]).T
                t = np.linalg.lstsq(A, p2 - p1, rcond=None)[0][0]
                ctr = p1 + t * (p3 - p1)
                best = dict(center=(int(round(ctr[0])), int(round(ctr[1]))), corners=quad,
                            side=float(sides.mean()), score=float(score), dots=ndots)
    return best


def draw(bgr, det, color=(0, 255, 0)):
    if det is None:
        return bgr
    cv2.polylines(bgr, [det['corners'].astype(np.int32)], True, color, 2)
    cv2.drawMarker(bgr, det['center'], color, cv2.MARKER_CROSS, 16, 2)
    cv2.putText(bgr, f"square {det['side']:.0f}px score {det['score']:.2f}",
                (det['center'][0] - 60, det['center'][1] - int(det['side']) // 2 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return bgr
