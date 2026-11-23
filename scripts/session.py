"""The setup of the running robot stack: which bot, its calibration file, whether its table is flat.

stack.launch.py writes kinova_gen3_lite_bringup/config/session.yaml at start-up; the scripts read it
here. Without the file (e.g. a stack started another way) the defaults are used: table_flat True,
which holds for Bots 2 and 3 (Bot 1 is not in use).
"""
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SESSION_FILE = os.path.normpath(os.path.join(HERE, '..', 'kinova_gen3_lite_bringup', 'config', 'session.yaml'))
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
