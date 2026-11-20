"""Reward terms for moving one tube from the source rack to its slot in the target rack.

Each term returns a value in [0, 1] (penalties are positive and subtracted). The total is a
weighted sum, so tuning usually means editing WEIGHTS and the thresholds below.
"""

import numpy as np

WEIGHTS = {
    'reach': 1.0,
    'grasp': 0.5,
    'lift': 1.0,
    'transport': 2.0,
    'place': 10.0,
    'action': 0.01,
    'tilt': 0.5,
}

# The tube stands with ~7 cm inside the rack, so it has to rise this much to clear the walls.
LIFT_HEIGHT = 0.09
SUCCESS_DIST = 0.015
REACH_DIST = 0.02
UPRIGHT_COS = np.cos(0.25)


def reach(tool_pos, grasp_point):
    return 1.0 - np.tanh(10.0 * np.linalg.norm(grasp_point - tool_pos))


def lift(tube_z, start_z, grasped):
    if not grasped:
        return 0.0
    return float(np.clip((tube_z - start_z) / LIFT_HEIGHT, 0.0, 1.0))


def transport(tube_pos, goal_pos, lifted):
    if not lifted:
        return 0.0
    return 1.0 - np.tanh(5.0 * np.linalg.norm(goal_pos[:2] - tube_pos[:2]))


def is_upright(tube_axis):
    return tube_axis[2] > UPRIGHT_COS


def is_placed(tube_pos, goal_pos, tube_axis):
    return np.linalg.norm(goal_pos - tube_pos) < SUCCESS_DIST and is_upright(tube_axis)


def compute(s, action):
    """s is the dict built by TubeSortEnv._task_state()."""
    grasped = s['grasped']
    lifted = grasped and s['tube_pos'][2] - s['start_pos'][2] > 0.5 * LIFT_HEIGHT
    placed = is_placed(s['tube_pos'], s['goal_pos'], s['tube_axis'])

    terms = {
        'reach': reach(s['tool_pos'], s['grasp_point']),
        'grasp': float(grasped),
        'lift': lift(s['tube_pos'][2], s['start_pos'][2], grasped),
        'transport': transport(s['tube_pos'], s['goal_pos'], lifted or placed),
        'place': float(placed),
        'action': float(np.square(action).mean()),
        'tilt': float(1.0 - s['tube_axis'][2]) if grasped else 0.0,
    }
    penalties = {'action', 'tilt'}
    total = sum(-WEIGHTS[k] * v if k in penalties else WEIGHTS[k] * v for k, v in terms.items())
    return total, terms, placed


def compute_reach(s, action):
    """Reach-only task: get the tool to the grasp point without knocking anything over."""
    dist = np.linalg.norm(s['grasp_point'] - s['tool_pos'])
    terms = {
        'reach': reach(s['tool_pos'], s['grasp_point']),
        'action': float(np.square(action).mean()),
    }
    total = WEIGHTS['reach'] * terms['reach'] - WEIGHTS['action'] * terms['action']
    return total, terms, dist < REACH_DIST
