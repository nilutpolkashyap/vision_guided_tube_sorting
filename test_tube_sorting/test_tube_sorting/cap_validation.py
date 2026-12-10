"""Reject rack mesh/plate proposals using the current camera-frame RGB-D data."""
import math

import cv2
import numpy as np


DEFAULTS = {
    'minimum_surface_fraction': 0.35,
    'minimum_rack_height_mm': 8.0,
    'minimum_rim_support': 0.40,
    'mesh_hole_limit': 4,
    'rack_plane_error_mm': 3.0,
}


def points_from_pixels(x, y, depth, K, distortion):
    if not len(depth):
        return np.empty((0, 3))
    pixels = np.column_stack((x, y)).astype(float)
    rays = cv2.undistortPoints(pixels.reshape(-1, 1, 2), K, distortion).reshape(-1, 2)
    return np.column_stack((rays * depth[:, None], depth))


def foreground_plane(points, centre_ray, max_error):
    """Nearest supported broad surface, rather than the deeper mesh seen through holes."""
    if len(points) < 35:
        return None
    points = points[::max(1, math.ceil(len(points) / 500))]
    origin = np.median(points, axis=0)
    spread = points[:, :2].std(axis=0)
    if np.min(spread) < .002:
        return None
    design = np.c_[(points[:, :2] - origin[:2]) / spread, np.ones(len(points))]
    triplets = np.random.default_rng(7).integers(0, len(points), (96, 3))
    matrices = design[triplets]
    good = np.abs(np.linalg.det(matrices)) > .15
    if not good.any():
        return None
    models = np.linalg.solve(matrices[good], (points[triplets[good], 2] - origin[2])[..., None])[..., 0]
    errors = np.abs(design @ models.T - (points[:, 2] - origin[2])[:, None])
    supports = errors <= max_error
    required = max(25, math.ceil(.15 * len(points)))
    candidates = []
    for index in np.flatnonzero(supports.sum(axis=0) >= required):
        selected = supports[:, index]
        if np.min(points[selected, :2].std(axis=0)) < .002:
            continue
        coefficients = np.linalg.lstsq(design[selected], points[selected, 2] - origin[2], rcond=None)[0]
        slopes = coefficients[:2] / spread
        normal = np.r_[slopes, -1.]
        normal /= np.linalg.norm(normal)
        if -normal[2] < .5:
            continue
        intercept = origin[2] + coefficients[2] - slopes @ origin[:2]
        denominator = 1. - slopes @ centre_ray[:2]
        if denominator <= .2:
            continue
        z = intercept / denominator
        if not .04 < z < 1.:
            continue
        candidates.append((z, -int(selected.sum()), centre_ray * z, normal))
    if not candidates:
        return None
    nearest = min(item[0] for item in candidates)
    _, _, point, normal = min((item for item in candidates if item[0] <= nearest + max_error),
                              key=lambda item: item[1])
    return point, normal


def validate_cap(cap, all_caps, bgr, depth, K, distortion, settings):
    """Return diagnostics and a rejection reason; never invent missing depth."""
    u, v = cap['uv']
    a, b, angle = cap['ellipse']
    radius = max(a, b)
    height, width = depth.shape
    x0, x1 = max(0, int(u - 3 * radius)), min(width, int(u + 3 * radius) + 1)
    y0, y1 = max(0, int(v - 3 * radius)), min(height, int(v + 3 * radius) + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx, dy = xx - u, yy - v
    c, s = math.cos(angle), math.sin(angle)
    radial = ((c * dx + s * dy) / a) ** 2 + ((-s * dx + c * dy) / b) ** 2
    inside = radial <= .72 ** 2
    patch = bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    # A perforated mesh has many small dark islands; a metal disc may have a
    # broad reflection, which a small black-hat kernel does not classify as holes.
    kernel_side = max(3, min(15, int(radius * .38) | 1))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_side, kernel_side)))
    holes = ((blackhat > 22) & (radial <= .68 ** 2)).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(holes, 8)
    area = max(1, int(inside.sum()))
    small = [stats[i, cv2.CC_STAT_AREA] for i in range(1, count)
             if 2 <= stats[i, cv2.CC_STAT_AREA] <= .055 * area]
    details = {'mesh_holes': len(small)}
    if len(small) >= settings['mesh_hole_limit'] and sum(small) / area > .025:
        return details, 'perforated rack mesh'

    z = depth[y0:y1, x0:x1]
    valid = np.isfinite(z) & (z > .04) & (z < 1.)
    selected = inside & valid
    py, px = yy[selected], xx[selected]
    points = points_from_pixels(px, py, z[selected], K, distortion)
    inliers = np.abs((points - np.asarray(cap['xyz'])) @ np.asarray(cap['normal'])) <= .004
    fraction = float(inliers.sum() / area)
    details['surface_fraction'] = fraction
    sectors = np.floor((np.arctan2(py[inliers] - v, px[inliers] - u) + math.pi) * 4 / math.pi).astype(int) % 8
    sector_counts = np.bincount(sectors, minlength=8)
    if fraction < settings['minimum_surface_fraction'] or np.count_nonzero(sector_counts >= 2) < 6:
        return details, 'cap surface is sparse or incomplete'

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    theta = np.arange(48) * 2 * math.pi / 48
    ex, ey = a * np.cos(theta), b * np.sin(theta)
    normals = np.c_[c * np.cos(theta) / a - s * np.sin(theta) / b,
                    s * np.cos(theta) / a + c * np.sin(theta) / b]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    support = np.zeros(48, bool)
    for scale in (.88, .94, 1., 1.06, 1.12):
        mapx = (u - x0 + scale * (c * ex - s * ey)).astype(np.float32)[None, :]
        mapy = (v - y0 + scale * (s * ex + c * ey)).astype(np.float32)[None, :]
        gradients = np.c_[cv2.remap(gx, mapx, mapy, cv2.INTER_LINEAR)[0],
                          cv2.remap(gy, mapx, mapy, cv2.INTER_LINEAR)[0]]
        magnitude = np.linalg.norm(gradients, axis=1)
        support |= (magnitude > 35) & (np.abs(np.sum(gradients * normals, axis=1)) > .70 * magnitude)
    details['rim_support'] = float(support.mean())
    if support.mean() < settings['minimum_rim_support'] or min(part.mean() for part in np.array_split(support, 4)) < .17:
        return details, 'no continuous cap rim'

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    annulus = (radial >= 1.25 ** 2) & (radial <= 3. ** 2) & valid
    for other in all_caps:
        if other is cap:
            continue
        ou, ov = other['uv']
        oa, ob, other_angle = other['ellipse']
        oc, os = math.cos(other_angle), math.sin(other_angle)
        ox, oy = xx - ou, yy - ov
        annulus &= ((oc * ox + os * oy) / oa) ** 2 + ((-os * ox + oc * oy) / ob) ** 2 > 1.1 ** 2
    white = annulus & (hsv[:, :, 1] < 90) & (hsv[:, :, 2] > 90)
    if white.any():
        white &= hsv[:, :, 2] >= np.percentile(hsv[:, :, 2][white], 55)
    points = points_from_pixels(xx[white], yy[white], z[white], K, distortion)
    ray = cv2.undistortPoints(np.array([[[u, v]]], float), K, distortion).reshape(2)
    plane = foreground_plane(points, np.r_[ray, 1.], settings['rack_plane_error_mm'] * .001)
    if plane is None:
        return details, 'no measured rack surface around cap'
    plane_point, normal = plane
    elevation = float((np.asarray(cap['xyz']) - plane_point) @ normal)
    details['height_above_measured_rack_mm'] = elevation * 1000
    if elevation < settings['minimum_rack_height_mm'] * .001:
        return details, 'candidate lies on or below measured rack'
    return details, None


def guarded_detector(original, settings, bgr, metres, K, distortion, parameters):
    candidates, silver, rejected = original(bgr, metres, K, distortion, parameters)
    accepted = []
    for cap in candidates:
        details, reason = validate_cap(cap, candidates, bgr, metres, K, distortion, settings)
        if reason is None:
            accepted.append(dict(cap, validation=details))
        else:
            rejected.append((*cap['uv'], max(cap['ellipse'][:2]), reason))
    return accepted, silver, rejected
