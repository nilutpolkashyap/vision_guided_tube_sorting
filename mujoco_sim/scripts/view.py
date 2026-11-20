"""Open the scene in the MuJoCo viewer.

By default this is the interactive viewer: drag the actuator sliders in the right panel to move
the arm. With --random the environment is stepped with random actions instead.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import mujoco.viewer

from tube_sorting.env import HOME, TubeSortEnv
from tube_sorting.scene import load_model


def interactive(layout):
    model = load_model(layout)
    data = mujoco.MjData(model)
    data.qpos[:6] = HOME
    data.ctrl[:6] = HOME
    data.ctrl[6] = -0.1
    mujoco.viewer.launch(model, data)


def random_actions(layout, target, episodes):
    env = TubeSortEnv(render_mode='human', target_tube=target, layout_path=layout)
    for _ in range(episodes):
        env.reset()
        done = False
        while not done:
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            done = terminated or truncated
            time.sleep(env.dt)
    env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--random', action='store_true', help='step the env with random actions')
    parser.add_argument('--target', default=None, help='tube name, e.g. test_tube_2')
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--layout', default=None, help='alternative tabletop_objects.yaml')
    args = parser.parse_args()

    if args.random:
        random_actions(args.layout, args.target, args.episodes)
    else:
        interactive(args.layout)


if __name__ == '__main__':
    main()
