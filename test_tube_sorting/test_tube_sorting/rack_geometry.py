"""Rigid-transform helpers independent of ROS and OpenCV."""

import math


def multiply(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4))
             for j in range(4)] for i in range(4)]


def inverse(transform):
    rotation = [[transform[j][i] for j in range(3)] for i in range(3)]
    return [rotation[i] + [-sum(rotation[i][k] * transform[k][3] for k in range(3))]
            for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]]


def pose_matrix(pose):
    """XYZ in metres and fixed-axis RPY in radians to a parent<-child matrix."""
    if len(pose) != 6 or not all(math.isfinite(float(value)) for value in pose):
        raise ValueError('A pose must contain six finite XYZ/RPY values')
    x, y, z, roll, pitch, yaw = [float(value) for value in pose]
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr, x],
        [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr, y],
        [-sp, cp*sr, cp*cr, z],
        [0.0, 0.0, 0.0, 1.0],
    ]


def quaternion_pose_matrix(pose):
    """XYZ + XYZW quaternion to a transform, normalizing the quaternion."""
    if len(pose) != 7 or not all(math.isfinite(float(value)) for value in pose):
        raise ValueError('Quaternion pose must contain seven finite values: [x, y, z, qx, qy, qz, qw]')
    values = [float(value) for value in pose]
    return quaternion_matrix(values[:3], values[3:])


def quaternion_matrix(translation, quaternion):
    x, y, z, w = quaternion
    norm = math.sqrt(x*x + y*y + z*z + w*w)
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError('Invalid TF quaternion')
    x, y, z, w = x/norm, y/norm, z/norm, w/norm
    return [
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), translation[0]],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), translation[1]],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y), translation[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def matrix_quaternion(transform):
    """Return a normalized XYZW quaternion, including near-180-degree cases."""
    r = transform
    trace = r[0][0] + r[1][1] + r[2][2]
    if trace > 0:
        scale = 2 * math.sqrt(1 + trace)
        q = [(r[2][1]-r[1][2])/scale, (r[0][2]-r[2][0])/scale,
             (r[1][0]-r[0][1])/scale, scale/4]
    else:
        i = max(range(3), key=lambda index: r[index][index])
        j, k = (i+1) % 3, (i+2) % 3
        scale = 2 * math.sqrt(max(0.0, 1 + r[i][i] - r[j][j] - r[k][k]))
        q = [0.0] * 4
        q[i] = scale/4
        q[j] = (r[j][i]+r[i][j])/scale
        q[k] = (r[k][i]+r[i][k])/scale
        q[3] = (r[k][j]-r[j][k])/scale
    norm = math.sqrt(sum(value*value for value in q))
    return [value/norm for value in q]


def estimate_rack(reference_camera, camera_marker, rack_marker, center_offset):
    """Estimate rack bottom and centre without using a world rack pose."""
    bottom = multiply(multiply(reference_camera, camera_marker), inverse(rack_marker))
    center = multiply(bottom, pose_matrix(list(center_offset) + [0.0, 0.0, 0.0]))
    return bottom, center


def top_down_target(rack, clearance, yaw_offset=math.pi/2, max_tilt=math.radians(20)):
    """Tool +Z down; default jaw-opening +X along rack width (projected +Y).

    yaw_offset is measured from rack length (+X), so pi/2 selects its width.
    """
    if (not all(math.isfinite(v) for row in rack for v in row)
            or not math.isfinite(clearance) or clearance <= 0
            or not math.isfinite(yaw_offset)):
        raise ValueError('Rack pose and hover settings must be finite, with positive clearance')
    if rack[2][2] < math.cos(max_tilt):
        raise ValueError('Rack estimate is tilted or inverted; check marker mounting/TF first')
    yaw = math.atan2(rack[1][0], rack[0][0]) + yaw_offset
    return pose_matrix([rack[0][3], rack[1][3], rack[2][3]+clearance, math.pi, 0.0, yaw])


def poses_close(a, b, position_tolerance, angle_tolerance):
    distance = math.sqrt(sum((a[i][3]-b[i][3])**2 for i in range(3)))
    trace = sum(a[i][j]*b[i][j] for i in range(3) for j in range(3))
    angle = math.acos(max(-1.0, min(1.0, (trace-1)/2)))
    return distance <= position_tolerance and angle <= angle_tolerance
