"""RGB-D cap detection helpers; ROS-independent and no model-file dependencies."""

import math

from .rack_geometry import matrix_quaternion


def depth_scale(encoding):
    if encoding == '16UC1':
        return 0.001
    if encoding == '32FC1':
        return 1.0
    raise ValueError('Depth must be 16UC1 (millimetres) or 32FC1 (metres)')


def normal_quaternion(normal):
    """Disc local +Z follows its measured normal; yaw is not a grasp yaw."""
    length = math.sqrt(sum(v*v for v in normal))
    if not math.isfinite(length) or length < 1e-12:
        raise ValueError('Invalid cap normal')
    z = [v/length for v in normal]
    seed = [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0]
    dot = sum(seed[i]*z[i] for i in range(3))
    x = [seed[i]-dot*z[i] for i in range(3)]
    length = math.sqrt(sum(v*v for v in x))
    x = [v/length for v in x]
    y = [z[1]*x[2]-z[2]*x[1], z[2]*x[0]-z[0]*x[2], z[0]*x[1]-z[1]*x[0]]
    return matrix_quaternion([[x[i], y[i], z[i], 0.0] for i in range(3)]+[[0, 0, 0, 1]])


class TopTracker:
    """Confirm fresh close 3D observations, tolerating short detection dropouts."""
    def __init__(self, samples=3, tolerance=0.005, max_gap=1.5):
        self.samples, self.tolerance, self.max_gap = samples, tolerance, max_gap
        self.tracks = {}
        self._memory = {}
        self.next_id = 1
        self.last_stamp = None

    def reset(self):
        self.tracks.clear()
        self._memory.clear()
        self.last_stamp = None

    def update(self, detections, stamp):
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return []
        self.last_stamp = stamp
        # Retain identity/history only. Missing caps never enter the current
        # tracks or returned poses; there are no predicted grasp targets.
        self._memory = {key: value for key, value in self._memory.items()
                        if stamp-value['last_seen'] <= self.max_gap}
        available = set(self._memory)
        pairs = sorted((math.dist(d['xyz'], self._memory[key]['xyz']), index, key)
                       for index, d in enumerate(detections) for key in available)
        assigned = {}
        for distance, index, key in pairs:
            if distance <= self.tolerance and index not in assigned and key in available:
                assigned[index] = key
                available.remove(key)
        tracks, confirmed = {}, []
        for index, detection in enumerate(detections):
            key = assigned.get(index)
            if key is None:
                key, self.next_id = self.next_id, self.next_id+1
            previous = [(when, old) for when, old in self._memory.get(key, {}).get('history', [])
                        if stamp-when <= self.max_gap]
            if not all(math.dist(detection['xyz'], old) <= self.tolerance for _, old in previous):
                previous = []
            history = (previous+[(stamp, detection['xyz'])])[-self.samples:]
            # Match pixel samples to this exact stationary 3D confirmation
            # window. A fresh view/reset starts an entirely new window.
            valid_stamps = {when for when, _ in previous}
            pixels = [(when, uv) for when, uv in self._memory.get(key, {}).get('pixel_history', [])
                      if when in valid_stamps]
            if 'uv' in detection:
                pixels = (pixels+[(stamp, list(detection['uv']))])[-self.samples:]
            detection = dict(detection, id=key, stable=len(history) >= self.samples)
            if detection['stable']:
                # Average only the current stationary-view confirmation window.
                # A missing cap is still never returned as a current target.
                detection['xyz_raw'] = list(detection['xyz'])
                detection['xyz'] = [sum(old[i] for _, old in history)/len(history) for i in range(3)]
                if len(pixels) == len(history):
                    detection['uv_raw'] = list(detection['uv'])
                    detection['uv'] = [sum(uv[i] for _, uv in pixels)/len(pixels) for i in range(2)]
            tracks[key] = dict(detection, history=history, pixel_history=pixels, last_seen=stamp)
            self._memory[key] = tracks[key]
            if detection['stable']:
                confirmed.append(detection)
        self.tracks = tracks  # Missing detections are not republished as current.
        return confirmed


def prioritize_cap_proposals(proposals, metres, silver, focal, settings, preferred_count=0):
    """Rank all proposals before the expensive-fit budget is applied.

    A centre depth is used only as a cheap size estimate. Accepted 3D targets
    still require the full registered-depth plane/diameter/protrusion tests.
    """
    import numpy as np
    height, width = metres.shape
    scored = []
    for index, proposal in enumerate(proposals):
        u, v, a, b, _ = proposal
        if not (0 <= u < width and 0 <= v < height):
            continue
        radius = max(2, min(8, int(min(a, b)*.3)))
        x, y = int(round(u)), int(round(v))
        patch = metres[max(0, y-radius):min(height, y+radius+1),
                       max(0, x-radius):min(width, x+radius+1)]
        valid = np.isfinite(patch) & (patch >= settings['min_depth']) & (patch <= settings['max_depth'])
        colour = silver[max(0, y-radius):min(height, y+radius+1),
                        max(0, x-radius):min(width, x+radius+1)]
        if valid.any():
            diameter = (a+b)*float(np.median(patch[valid]))/focal
            score = abs(diameter-settings['tube_diameter'])/settings['diameter_tolerance']
            score += 1.-float(np.mean(colour != 0))
            if index < preferred_count:
                score -= 1.  # Prefer native component/rim fits over broad Hough hypotheses.
        else:
            score = float('inf')
        scored.append((score, proposal))
    return [proposal for _, proposal in sorted(scored, key=lambda item: item[0])]


def ellipse_proposals(contours, minimum, maximum):
    import cv2
    result = []
    for contour in contours:
        if len(contour) < 5 or cv2.contourArea(contour) < 30:
            continue
        (u, v), (a, b), angle = cv2.fitEllipse(contour)
        if min(a, b) < 2*minimum or max(a, b) > 2*maximum or min(a, b)/max(a, b) < .65:
            continue
        area_ratio = cv2.contourArea(contour)/(math.pi*a*b/4)
        if .65 <= area_ratio <= 1.20:
            result.append((float(u), float(v), a/2, b/2, math.radians(angle)))
    return result


def depth_component_proposals(metres, silver, minimum, maximum, settings):
    """Find native-resolution cap-shaped components in overlapping depth bands.

    Separates a grey/silver cap from similarly coloured rack plastic behind it.
    These are only proposals, still subject to every 3D acceptance check below.
    """
    import cv2
    import numpy as np
    valid = np.isfinite(metres) & (metres >= settings['min_depth']) & (metres <= settings['max_depth'])
    valid &= silver != 0
    samples = metres[::2, ::2][valid[::2, ::2]]
    if not len(samples):
        return []
    count = max(2, int(math.ceil((settings['max_depth']-settings['min_depth'])/settings['depth_band'])))
    hist, edges = np.histogram(samples, bins=count, range=(settings['min_depth'], settings['max_depth']))
    result = []
    kernel = np.ones((3, 3), np.uint8)
    for index in np.argsort(hist)[::-1][:settings.get('depth_proposal_layers', 12)]:
        if hist[index] < settings['min_depth_points']:
            continue
        centre = (edges[index]+edges[index+1])/2
        mask = (valid & (np.abs(metres-centre) <= settings['depth_band'])).astype(np.uint8)*255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        result.extend(ellipse_proposals(contours, minimum, maximum))
    return result


def hough_depth_modes(metres, silver, settings):
    """A few separated measured-depth modes constrain the circle radius search."""
    import numpy as np
    sampled = metres[::2, ::2]
    valid = np.isfinite(sampled) & (sampled >= settings['min_depth']) & (sampled <= settings['max_depth'])
    valid &= silver[::2, ::2] != 0
    values = sampled[valid]
    if not len(values):
        return []
    count = max(2, int(math.ceil((settings['max_depth']-settings['min_depth'])/settings['depth_band'])))
    hist, edges = np.histogram(values, bins=count, range=(settings['min_depth'], settings['max_depth']))
    modes = []
    for index in np.argsort(hist)[::-1]:
        if hist[index] < settings['min_depth_points']:
            break
        depth = (edges[index]+edges[index+1])/2
        if all(abs(depth-other) >= 3*settings['depth_band'] for other in modes):
            modes.append(depth)
        if len(modes) >= 4:
            break
    return modes


def fit_cap_depth_surface(points, max_error, minimum_points, minimum_fraction=.60):
    """Fit dominant cap depth with deterministic RANSAC and robust regression.

    Fit axial depth z(x,y), because stereo uncertainty is predominantly along
    depth. Orthogonal PCA can instead select a nearly vertical plane through
    a narrow stripe when noisy depth is comparable to a small cap's footprint.
    No normal or depth is substituted when the measured support is inadequate.
    """
    import numpy as np
    points = np.asarray(points, dtype=np.float64)
    if len(points) < minimum_points or not np.isfinite(points).all():
        return None
    origin = np.median(points, axis=0)
    spread = points[:, :2].std(axis=0)
    if np.min(spread) < .0005:
        return None
    design = np.column_stack(((points[:, :2]-origin[:2])/spread, np.ones(len(points))))
    depth = points[:, 2]-origin[2]
    # Include the complete-data estimate and median-depth surface, then sample
    # spatially spread triplets. Fixed seed makes the same data reproducible.
    models = [np.linalg.lstsq(design, depth, rcond=None)[0], np.zeros(3)]
    triplets = np.random.default_rng(0).integers(0, len(points), size=(48, 3))
    matrices = design[triplets]
    usable = np.abs(np.linalg.det(matrices)) > .2
    if usable.any():
        models.extend(np.linalg.solve(matrices[usable], depth[triplets[usable]][..., None])[..., 0])
    models = np.asarray(models)
    errors = np.abs(design @ models.T-depth[:, None])
    supports = errors <= max_error
    counts = supports.sum(axis=0)
    medians = np.median(errors, axis=0)
    best = np.lexsort((medians, -counts))[0]
    coefficients = models[best]
    required = max(minimum_points, int(math.ceil(minimum_fraction*len(points))))
    for _ in range(4):
        residual = depth-design @ coefficients
        inliers = np.abs(residual) <= max_error
        if int(inliers.sum()) < required:
            return None
        weights = np.minimum(1., (max_error*.5)/np.maximum(np.abs(residual[inliers]), 1e-12))
        root_weights = np.sqrt(weights)
        coefficients = np.linalg.lstsq(design[inliers]*root_weights[:, None],
                                        depth[inliers]*root_weights, rcond=None)[0]
    inliers = np.abs(depth-design @ coefficients) <= max_error
    if int(inliers.sum()) < required or np.min(points[inliers, :2].std(axis=0)) < .0005:
        return None
    centre = np.median(points[inliers], axis=0)
    centre[2] = origin[2]+float(np.r_[(centre[:2]-origin[:2])/spread, 1.] @ coefficients)
    normal = np.r_[coefficients[:2]/spread, -1.]
    normal /= np.linalg.norm(normal)
    return centre, normal, inliers


def detect_silver_tops(bgr, metres, k, distortion, p):
    """Return depth-confirmed cap candidates, silver mask and rejection annotations.

    OpenCV and NumPy are loaded lazily so clock/association tests need neither.
    RGB and depth MUST already share the colour optical frame and pixel grid.
    """
    import cv2
    import numpy as np

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    silver = ((hsv[:, :, 1] <= p['silver_saturation_max']) &
              (hsv[:, :, 2] >= p['silver_value_min'])).astype(np.uint8)*255
    height, width = metres.shape
    roi = p['image_roi']
    if roi != [0, 0, 0, 0]:
        x, y, w, h = roi
        keep = np.zeros_like(silver)
        keep[max(0, y):min(height, y+h), max(0, x):min(width, x+w)] = 255
        silver = cv2.bitwise_and(silver, keep)
    focal = math.sqrt(k[0, 0]*k[1, 1])
    minimum = max(4, int(focal*(p['tube_diameter']-p['diameter_tolerance'])/(2*p['max_depth'])))
    maximum = min(max(width, height)//2, int(math.ceil(
        focal*(p['tube_diameter']+p['diameter_tolerance'])/(2*p['min_depth']))))
    if minimum >= maximum:
        raise ValueError('No circle-radius search range; check depth and diameter limits')
    x0, y0, x1, y1 = (0, 0, width, height) if roi == [0, 0, 0, 0] else (
        min(width, roi[0]), min(height, roi[1]), min(width, roi[0]+roi[2]), min(height, roi[1]+roi[3]))
    if x1 <= x0 or y1 <= y0:
        return [], silver, []
    search = bgr[y0:y1, x0:x1]
    scale = min(1., p.get('proposal_image_max_side', 640)/max(search.shape[:2]))
    if scale < 1.:
        search = cv2.resize(search, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(search, cv2.COLOR_BGR2GRAY), (5, 5), 1.2)
    modes = hough_depth_modes(metres, silver, p)
    radii = [(max(3, int(minimum*scale)), max(4, int(math.ceil(maximum*scale))))]
    if modes:
        radii = [(max(3, int(focal*(p['tube_diameter']-p['diameter_tolerance'])*scale/(2*(depth+p['depth_band'])))),
                  max(4, int(math.ceil(focal*(p['tube_diameter']+p['diameter_tolerance'])*scale/
                                       (2*max(p['min_depth'], depth-p['depth_band'])))))) for depth in modes]
    hough = []
    for low, high in radii:
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2,
                                  minDist=max(8, low*1.5), param1=p['hough_edge_threshold'],
                                  param2=p['hough_vote_threshold'], minRadius=low, maxRadius=max(low+1, high))
        if circles is not None:
            hough.extend((float(u)/scale+x0, float(v)/scale+y0, float(r)/scale, float(r)/scale, 0.)
                         for u, v, r in circles[0])
    depth_proposals = depth_component_proposals(metres, silver, minimum, maximum, p)
    native_gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 1.2)
    rim = cv2.Canny(native_gray, p['hough_edge_threshold']/2, p['hough_edge_threshold'])
    if roi != [0, 0, 0, 0]:
        roi_mask = np.zeros_like(rim)
        roi_mask[y0:y1, x0:x1] = 255
        rim = cv2.bitwise_and(rim, roi_mask)
    rim = cv2.morphologyEx(rim, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    rim_contours, _ = cv2.findContours(rim, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    native_proposals = ellipse_proposals(rim_contours, minimum, maximum)+depth_proposals
    proposals = native_proposals+hough
    # Silver contours supply elliptical candidates when a cap is slightly tilted.
    cleaned = cv2.morphologyEx(silver, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    contours, _ = cv2.findContours(cleaned, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    proposals.extend(ellipse_proposals(contours, minimum, maximum))
    proposals = prioritize_cap_proposals(proposals, metres, silver, focal, p, len(native_proposals))
    # Spatially duplicate proposals are filtered after depth tests, so a rejected
    # Hough circle does not suppress a valid ellipse at the same location.
    accepted, rejected = [], []
    for u, v, a, b, angle in proposals[:p['max_candidates']]:
        if any(math.hypot(u-old['uv'][0], v-old['uv'][1]) < min(a, b)*0.6 for old in accepted):
            continue
        if roi != [0, 0, 0, 0] and not (roi[0] <= u < roi[0]+roi[2] and roi[1] <= v < roi[1]+roi[3]):
            continue
        if not (0 <= u < width and 0 <= v < height):
            continue
        x0, x1 = max(0, int(u-max(a, b)*1.6)), min(width, int(u+max(a, b)*1.6)+1)
        y0, y1 = max(0, int(v-max(a, b)*1.6)), min(height, int(v+max(a, b)*1.6)+1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx, dy = xx-u, yy-v
        c, s = math.cos(angle), math.sin(angle)
        radial = ((c*dx+s*dy)/a)**2 + ((-s*dx+c*dy)/b)**2
        inside = radial <= 0.65**2
        colour_area = radial <= 0.85**2
        if inside.sum() < p['min_depth_points']:
            rejected.append((u, v, a, 'too small in image'))
            continue
        silver_fraction = float(np.mean(silver[y0:y1, x0:x1][colour_area] != 0))
        if silver_fraction < p['silver_fraction_min']:
            rejected.append((u, v, a, 'colour mask'))
            continue
        zmap = metres[y0:y1, x0:x1]
        valid = np.isfinite(zmap) & (zmap >= p['min_depth']) & (zmap <= p['max_depth'])
        selected = inside & valid
        reason = None
        if selected.sum() < p['min_depth_points'] or selected.sum()/inside.sum() < p['min_valid_depth_fraction']:
            reason = 'insufficient depth'
        if reason is None:
            median = float(np.median(zmap[selected]))
            selected &= np.abs(zmap-median) <= p['depth_band']
            if selected.sum() < p['min_depth_points'] or selected.sum()/inside.sum() < p['min_valid_depth_fraction']:
                reason = 'inconsistent depth'
        if reason is not None:
            rejected.append((u, v, a, reason))
            continue
        pixels = np.column_stack((xx[selected], yy[selected])).astype(np.float64)
        rays = cv2.undistortPoints(pixels.reshape(-1, 1, 2), k, distortion).reshape(-1, 2)
        points = np.column_stack((rays*zmap[selected][:, None], zmap[selected]))
        # Deterministic sample bound keeps a close-up, high-resolution cap cheap.
        limit = p.get('plane_sample_limit', 400)
        if len(points) > limit:
            points = points[::int(math.ceil(len(points)/limit))]
        surface = fit_cap_depth_surface(points, p['plane_max_error'], p['min_depth_points'],
                                         p.get('plane_min_inlier_fraction', .60))
        if surface is None:
            rejected.append((u, v, a, 'insufficient consistent cap depth'))
            continue
        centre, normal, inliers = surface
        inlier_fraction = float(np.mean(inliers))
        points = points[inliers]
        if abs(normal[2]) < math.cos(math.radians(p['max_cap_tilt'])):
            tilt = math.degrees(math.acos(min(1., abs(float(normal[2])))))
            rejected.append((u, v, a, f'surface too tilted: {tilt:.1f}deg > {p["max_cap_tilt"]:.1f}deg'))
            continue
        # Intersect the fitted plane with the ellipse centre and both diameter
        # rays. Undistortion permits raw colour + aligned-depth camera pairs.
        endpoints = np.array([[u, v], [u+c*a, v+s*a], [u-c*a, v-s*a],
                              [u-s*b, v+c*b], [u+s*b, v-c*b]], dtype=np.float64)
        rays2 = cv2.undistortPoints(endpoints.reshape(-1, 1, 2), k, distortion).reshape(-1, 2)
        rays3 = np.column_stack((rays2, np.ones(5)))
        denominator = rays3 @ normal
        if np.any(np.abs(denominator) < 1e-6):
            continue
        depths = float(centre @ normal)/denominator
        xyzs = rays3*depths[:, None]
        diameter_a, diameter_b = np.linalg.norm(xyzs[1]-xyzs[2]), np.linalg.norm(xyzs[3]-xyzs[4])
        diameter = float((diameter_a+diameter_b)/2)
        if (not p['min_depth'] <= depths[0] <= p['max_depth'] or
                abs(diameter-p['tube_diameter']) > p['diameter_tolerance'] or
                max(diameter_a, diameter_b)/min(diameter_a, diameter_b) > 1.35):
            rejected.append((u, v, a, f'size {diameter*1000:.0f}mm'))
            continue
        background = valid & (radial >= 1.2**2) & (radial <= 1.55**2)
        protrusion = None
        if background.sum() >= p['min_depth_points']:
            protrusion = float(np.median(zmap[background])-depths[0])
        if p['require_protrusion'] and (protrusion is None or protrusion < p['min_protrusion']):
            rejected.append((u, v, a, 'not raised above surroundings'))
            continue
        accepted.append({'uv': [u, v], 'ellipse': [a, b, angle], 'xyz': xyzs[0].tolist(),
                         'normal': normal.tolist(), 'diameter': diameter,
                         'depth_points': len(points), 'silver_fraction': silver_fraction,
                         'plane_inlier_fraction': inlier_fraction,
                         'tilt_degrees_camera': math.degrees(math.acos(min(1., abs(float(normal[2]))))),
                         'plane_rms': float(np.sqrt(np.mean(((points-centre) @ normal)**2))),
                         'protrusion': protrusion})
    return accepted, silver, rejected
