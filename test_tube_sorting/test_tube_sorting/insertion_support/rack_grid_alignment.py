"""Image-only alignment of a projected rack grid to the visible white top plate.

The localized pose supplies the search region and axis directions. Visible
plate sides/end anchor the grid, including when one end is outside the image.
Opening centres refine that boundary fit. This never changes robot poses, TFs,
cache files or the row/column identities supplied by the caller.
"""
import math

import cv2
import numpy as np


def warp(points, homography):
    shape = np.asarray(points).shape
    values = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(values, homography).reshape(shape)


def _robust_line(x, y, tolerance, rng):
    """Fit y=a*x+b to a dominant straight boundary, excluding caps/supports."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 12 or np.ptp(x) < 8:
        return None
    best = None
    for _ in range(80):
        i, j = rng.choice(len(x), 2, replace=False)
        if abs(x[j]-x[i]) < .2*np.ptp(x):
            continue
        a = (y[j]-y[i])/(x[j]-x[i])
        b = y[i]-a*x[i]
        good = np.abs(y-(a*x+b)) <= tolerance
        score = int(good.sum())
        if best is None or score > best[0]:
            best = score, good
    if best is None or best[0] < max(12, .35*len(x)):
        return None
    a, b = np.polyfit(x[best[1]], y[best[1]], 1)
    return float(a), float(b), best[0]/len(x)


def _intersection(side, end):
    # Side: a = side[0]*b + side[1]; end: b = end[0]*a + end[1].
    return np.linalg.solve([[1., -side[0]], [-end[0], 1.]], [side[1], end[1]])


def _component_quad(contour, origin, basis, prior, image_shape, rng):
    """Fit sides and visible ends in prior-aligned pixel coordinates."""
    xy = contour.reshape(-1, 2).astype(float)
    local = (xy-origin) @ basis
    prior_local = (prior-origin) @ basis
    expected_width = .5*(np.linalg.norm(prior[3]-prior[0])+np.linalg.norm(prior[2]-prior[1]))
    expected_length = .5*(np.linalg.norm(prior[1]-prior[0])+np.linalg.norm(prior[2]-prior[3]))
    bmin, bmax = np.min(local[:, 1]), np.max(local[:, 1])
    # Cropping can leave less than a full length, but require enough material
    # to distinguish the rack from a marker card, cap or gripper finger.
    if bmax-bmin < max(.45*expected_length, 1.4*expected_width):
        return None
    # For each long-axis pixel bin, take the outer material boundary.
    bins = np.round(local[:, 1]).astype(int)
    left, right, along = [], [], []
    trim = max(3., .06*(bmax-bmin))
    for value in range(math.ceil(bmin+trim), math.floor(bmax-trim)):
        section = local[np.abs(bins-value) <= 1, 0]
        if len(section) >= 2 and np.ptp(section) > .4*expected_width:
            along.append(value)
            left.append(float(np.min(section)))
            right.append(float(np.max(section)))
    tolerance = max(1.5, .018*expected_width)
    left_line = _robust_line(along, left, tolerance, rng)
    right_line = _robust_line(along, right, tolerance, rng)
    if left_line is None or right_line is None:
        return None
    mid_b = (bmin+bmax)/2
    measured_width = (right_line[0]-left_line[0])*mid_b+right_line[1]-left_line[1]
    if not .55*expected_width <= measured_width <= 1.5*expected_width:
        return None
    height, width = image_shape[:2]
    border = ((xy[:, 0] <= 1) | (xy[:, 0] >= width-2) |
              (xy[:, 1] <= 1) | (xy[:, 1] >= height-2))
    clipped_low = bool(np.sum(border & (local[:, 1] < bmin+.2*measured_width)) >= .35*measured_width)
    clipped_high = bool(np.sum(border & (local[:, 1] > bmax-.2*measured_width)) >= .35*measured_width)
    if clipped_low and clipped_high:
        return None  # No visible end to establish which row is row zero.

    def end_line(high):
        # Restrict to the middle of the fitted width, away from rounded corners
        # and tubes sticking out of the side of the plate.
        centre_a = .5*((left_line[0]+right_line[0])*mid_b+left_line[1]+right_line[1])
        sample = local[np.abs(local[:, 0]-centre_a) < .4*measured_width]
        across, ends = [], []
        for value in range(math.ceil(centre_a-.4*measured_width), math.floor(centre_a+.4*measured_width)):
            section = sample[np.abs(sample[:, 0]-value) <= 1, 1]
            if len(section):
                across.append(value)
                ends.append(float(np.max(section) if high else np.min(section)))
        return _robust_line(across, ends, max(1.5, .025*measured_width), rng)

    low = None if clipped_low else end_line(False)
    high = None if clipped_high else end_line(True)
    if (low is None and not clipped_low) or (high is None and not clipped_high):
        return None
    # If the far end is outside the image, recover its location from the
    # observed width and the prior's known full plate aspect/perspective.
    if clipped_high:
        scale = measured_width/expected_width
        high = (low[0], low[1]+np.ptp(prior_local[:, 1])*scale, low[2])
    elif clipped_low:
        scale = measured_width/expected_width
        low = (high[0], high[1]-np.ptp(prior_local[:, 1])*scale, high[2])
    corners = np.array([_intersection(left_line, low), _intersection(left_line, high),
                        _intersection(right_line, high), _intersection(right_line, low)])
    fitted = corners @ basis.T+origin
    sides = np.linalg.norm(fitted-np.roll(fitted, 1, axis=0), axis=1)
    ratios = sides/np.linalg.norm(prior-np.roll(prior, 1, axis=0), axis=1)
    if not np.isfinite(fitted).all() or ratios.min() < .55 or ratios.max() > 1.5:
        return None
    if abs(np.mean(ratios[[0, 2]])-np.mean(ratios[[1, 3]])) > .25:
        return None
    return fitted, min(left_line[2], right_line[2]), clipped_low or clipped_high


def align_plate(rgb, prior):
    """Find the plate boundary near a 4x2 projected physical plate outline.

    Corner order is rack (-X,-Y), (+X,-Y), (+X,+Y), (-X,+Y). A partly
    clipped far end is permitted; neither end visible is ambiguous and rejected.
    """
    prior = np.asarray(prior, dtype=float).reshape(4, 2)
    if not np.isfinite(prior).all():
        return None
    origin = prior.mean(0)
    long_axis = (prior[1]+prior[2]-prior[0]-prior[3])/2
    length = np.linalg.norm(long_axis)
    if length < 40:
        return None
    long_axis /= length
    width_axis = np.array([long_axis[1], -long_axis[0]])
    if width_axis @ (prior[2]+prior[3]-prior[0]-prior[1]) < 0:
        width_axis *= -1
    basis = np.column_stack([width_axis, long_axis])
    plate_width = .5*(np.linalg.norm(prior[3]-prior[0])+np.linalg.norm(prior[2]-prior[1]))
    if plate_width < 15:
        return None
    h, w = rgb.shape[:2]
    padding = .85*plate_width
    x0, y0 = np.maximum(np.floor(prior.min(0)-padding).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(prior.max(0)+padding).astype(int), [w, h])
    if x1 <= x0 or y1 <= y0:
        return None
    red, green, blue = [rgb[...,i].astype(np.int16) for i in range(3)]
    # White plastic appears cool/blue under the D405 white balance. Warm table
    # wood is excluded; neutral or cool bright plate material remains.
    mask = np.uint8((blue-red >= -10) & (green-red >= -20) &
                    (np.minimum.reduce([red, green, blue]) >= 65) &
                    (np.maximum.reduce([red, green, blue]) >= 95))*255
    roi = np.zeros((h, w), np.uint8)
    roi[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
    kernel = max(3, int(round(plate_width*.05)) | 1)
    mask = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    rng, candidates = np.random.default_rng(4), []
    expected_area = abs(cv2.contourArea(prior.astype(np.float32)))
    for contour in contours:
        area = cv2.contourArea(contour)
        if not .20*expected_area < area < 2.0*expected_area:
            continue
        try:
            result = _component_quad(contour, origin, basis, prior, rgb.shape, rng)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if result is None:
            continue
        quad, support, clipped = result
        shift = np.linalg.norm(quad.mean(0)-origin)
        if shift > 1.5*plate_width:
            continue
        score = support-.15*shift/plate_width
        candidates.append((score, quad, support, clipped))
    if not candidates:
        return None
    _, quad, support, clipped = max(candidates, key=lambda item: item[0])
    homography = cv2.getPerspectiveTransform(prior.astype(np.float32), quad.astype(np.float32))
    if not np.isfinite(homography).all():
        return None
    return {'homography': homography, 'plate_corners': quad, 'boundary_support': support,
            'clipped_end': clipped, 'shift_pixels': float(np.linalg.norm(quad.mean(0)-origin))}


def refine_pattern(rgb, projected, alignment, match_grid):
    """Bounded scale/rotation/translation fit inside the boundary-anchored cell.

    The repeating pattern is searched only near that boundary fit. A correction
    approaching half a cell is rejected so a better photometric score cannot
    silently rename the next row or column as the target.
    """
    coarse = [warp(square, alignment['homography']) for square in projected]
    side = float(np.median([np.mean(np.linalg.norm(p-np.roll(p, 1, axis=0), axis=1)) for p in coarse]))
    margin = max(5., .3*side)
    visible = [i for i, p in enumerate(coarse) if
               p[:, 0].min() > margin and p[:, 1].min() > margin and
               p[:, 0].max() < rgb.shape[1]-margin and p[:, 1].max() < rgb.shape[0]-margin]
    if len(visible) < 6:
        return dict(alignment, pattern_score=None)
    reference = visible[len(visible)//2]
    centre = coarse[reference].mean(0)
    candidates = []
    for scale in np.linspace(.90, 1.08, 10):
        scaled = [(p-centre)*scale+centre for p in coarse]
        try:
            match = match_grid(rgb, scaled[reference], [scaled[i] for i in visible if i != reference],
                               search=max(3, min(16, int(round(.3*side)))),
                               max_angle_deg=3., angle_step_deg=1.)
        except cv2.error:
            continue
        if match is None or match['score'] < .30:
            continue
        angle = math.radians(match['angle_deg'])
        rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        correction = np.eye(3)
        correction[:2, :2] = scale*rotation
        correction[:2, 2] = centre+np.asarray(match['shift_px'])-scale*rotation@centre
        quad = warp(alignment['plate_corners'], correction)
        if np.max(np.linalg.norm(quad-alignment['plate_corners'], axis=1)) > .45*side:
            continue
        candidates.append((match['score'], correction, quad))
    if not candidates:
        return dict(alignment, pattern_score=None)
    score, correction, quad = max(candidates, key=lambda item: item[0])
    return dict(alignment, homography=correction@alignment['homography'],
                plate_corners=quad, pattern_score=float(score))


def refine_openings(rgb, projected, alignment, find_square):
    """Refine a boundary-anchored grid with unique observed opening centres."""
    homography = alignment['homography']
    coarse = [warp(square, homography) for square in projected]
    observed, matches = [], []
    for index, square in enumerate(coarse):
        centre = square.mean(0)
        if not (0 <= centre[0] < rgb.shape[1] and 0 <= centre[1] < rgb.shape[0]):
            continue
        side = float(np.mean(np.linalg.norm(square-np.roll(square, 1, axis=0), axis=1)))
        try:
            candidate = find_square(rgb, square)
        except (cv2.error, np.linalg.LinAlgError):
            candidate = None
        if candidate is None:
            continue
        corners = candidate['corners']
        measured = corners.mean(0)
        if (not np.isfinite(corners).all() or np.linalg.norm(measured-centre) > .4*side or
                any(np.linalg.norm(measured-old) < .5*side for old in observed)):
            continue
        observed.append(measured)
        matches.append((index, corners))
    refined = dict(alignment, matches=matches, inliers=0)
    if len(matches) < 6:
        return refined
    source = np.array([coarse[index].mean(0) for index, _ in matches])
    dest = np.array(observed)
    typical_side = np.median([np.linalg.norm(square[1]-square[0]) for square in coarse])
    correction, inlier_mask = cv2.findHomography(source, dest, cv2.RANSAC, max(1.5, .06*typical_side))
    if correction is None or inlier_mask is None or np.sum(inlier_mask) < 6:
        return refined
    good = np.where(inlier_mask.ravel() != 0)[0]
    if np.ptp(source[good, 0]) < typical_side or np.ptp(source[good, 1]) < 2*typical_side:
        return refined
    quad = warp(alignment['plate_corners'], correction)
    if (not np.isfinite(quad).all() or
            np.max(np.linalg.norm(quad-alignment['plate_corners'], axis=1)) > .35*typical_side):
        return refined
    refined.update(homography=correction@homography, plate_corners=quad,
                   inliers=int(np.sum(inlier_mask)))
    return refined
