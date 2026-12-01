"""The setup of the running robot stack: which bot, its calibration file, whether its table is flat.

stack.launch.py writes kinova_gen3_lite_bringup/config/session.yaml at start-up; the scripts read it
here. Without the file (e.g. a stack started another way) the defaults are used: table_flat True,
which holds for Bots 2 and 3 (Bot 1 is not in use).
"""
import os
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SESSION_FILE = os.path.normpath(os.path.join(HERE, '..', 'kinova_gen3_lite_bringup', 'config', 'session.yaml'))
RACK_POSE_DIR = os.path.normpath(os.path.join(HERE, '..', 'kinova_gen3_lite_bringup', 'config', 'rack_poses'))
DEFAULTS = {'bot': 'unknown (no session.yaml: stack not started with stack.launch.py?)', 'hand_eye_file': None,
            'table_flat': True, 'camera_profile': None, 'started': None}


def load():
    if not os.path.exists(SESSION_FILE):
        return dict(DEFAULTS)
    with open(SESSION_FILE) as f:
        return {**DEFAULTS, **(yaml.safe_load(f) or {})}


def describe(s=None):
    s = s or load()
    return (f"bot {s['bot']} (stack started {s['started']}), table "
            f"{'flat: plate normal = base_link z' if s['table_flat'] else 'NOT assumed flat: normal from the marker'}")


def rack_pose_file(bot=None):
    """config/rack_poses/<bot>.yaml: the rack's saved pose in that bot's base_link (rack taped down)."""
    bot = bot or load()['bot']
    return os.path.join(RACK_POSE_DIR, f"{str(bot).replace('sim:', '')}.yaml")


def load_rack_pose(bot=None):
    """dict x, y, z, yaw_deg (+ provenance) or None if this bot has no saved rack pose."""
    path = rack_pose_file(bot)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return yaml.safe_load(f)


def save_rack_pose(pose, bot=None, header=''):
    path = rack_pose_file(bot)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):                       # keep the previous one
        with open(path) as f, open(path.replace('.yaml', time.strftime('.prev_%Y%m%d_%H%M%S.yaml')), 'w') as g:
            g.write(f.read())
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        f.write(header)
        yaml.safe_dump(pose, f, sort_keys=False)
    os.replace(tmp, path)                          # atomic: a reader never sees a half-written file
    return path
