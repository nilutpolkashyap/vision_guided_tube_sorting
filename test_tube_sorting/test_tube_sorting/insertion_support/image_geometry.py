"""Colour/depth conversion and projection for the insertion camera."""
import numpy as np

COLOR_TOPIC = '/camera/camera/color/image_raw'


DEPTH_TOPIC = '/camera/camera/aligned_depth_to_color/image_raw'


INFO_TOPIC = '/camera/camera/color/camera_info'


DEPTH_SCALE = 0.001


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


def project(K, P):
    """Camera-frame points (N, 3) -> pixels (N, 2)."""
    P = np.atleast_2d(P)
    return np.stack([K[0, 0] * P[:, 0] / P[:, 2] + K[0, 2], K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]], axis=1)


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
