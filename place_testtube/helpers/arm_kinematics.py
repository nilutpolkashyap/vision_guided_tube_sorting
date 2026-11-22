"""Forward kinematics + Jacobian of the arm from its URDF (no MoveIt call, fast enough for ~1 kHz).

Used by the contact guard to turn joint torques into a force at the tube tip:
    tau_i = (axis_i x (p_tip - p_i)) . F      ->   tau = J F   (J: one row per joint)
"""
import xml.etree.ElementTree as ET

import numpy as np


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(a, q):
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


class ArmKinematics:
    def __init__(self, urdf_xml, base='base_link', tip='end_effector_link'):
        root = ET.fromstring(urdf_xml)
        by_child = {j.find('child').get('link'): j for j in root.findall('joint')}
        chain, link = [], tip
        while link != base:
            if link not in by_child:
                raise ValueError(f'no joint chain from {base} to {tip} in the URDF')
            j = by_child[link]
            chain.append(j)
            link = j.find('parent').get('link')
        self.steps = []          # (T_origin 4x4, axis or None, joint name)
        for j in reversed(chain):
            o = j.find('origin')
            xyz = np.array((o.get('xyz', '0 0 0') if o is not None else '0 0 0').split(), float)
            rpy = np.array((o.get('rpy', '0 0 0') if o is not None else '0 0 0').split(), float)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = _rpy(*rpy), xyz
            moving = j.get('type') in ('revolute', 'continuous')
            a = j.find('axis')
            axis = np.array((a.get('xyz') if a is not None else '1 0 0').split(), float) if moving else None
            self.steps.append((T, axis, j.get('name')))
        self.joints = [n for _, a, n in self.steps if a is not None]

    def fk(self, q):
        """q: dict or sequence (in self.joints order). Returns (T_tip 4x4, [(p_i, axis_i world)] per joint)."""
        if isinstance(q, dict):
            q = [q[n] for n in self.joints]
        T, frames, k = np.eye(4), [], 0
        for To, axis, _ in self.steps:
            T = T @ To
            if axis is not None:
                frames.append((T[:3, 3].copy(), T[:3, :3] @ (axis / np.linalg.norm(axis))))
                R = np.eye(4)
                R[:3, :3] = _axis_angle(axis, q[k])
                T = T @ R
                k += 1
        return T, frames

    def force_jacobian(self, q, tip_offset=(0.0, 0.0, 0.0)):
        """J (n_joints x 3) with tau = J @ F for a force F (base frame) applied at tip_offset (tip frame)."""
        T, frames = self.fk(q)
        p_tip = T[:3, :3] @ np.asarray(tip_offset, float) + T[:3, 3]
        return np.array([np.cross(a, p_tip - p) for p, a in frames]), p_tip
