"""Run a trained policy and report the success rate."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image
from stable_baselines3 import SAC

from tube_sorting.env import TubeSortEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', help='path to a .zip saved by train.py')
    parser.add_argument('--task', default='pick_place', choices=['pick_place', 'reach'])
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--target', default='test_tube_3')
    parser.add_argument('--camera', action='store_true', help='policy was trained with --camera')
    parser.add_argument('--no-render', action='store_true')
    parser.add_argument('--gif', default=None, help='save the first episodes to this GIF instead of opening the viewer')
    args = parser.parse_args()

    target = None if args.target == 'random' else args.target
    if args.gif:
        mode = 'rgb_array'
    else:
        mode = None if args.no_render else 'human'
    env = TubeSortEnv(render_mode=mode, use_camera=args.camera, target_tube=target, task=args.task)
    frames = []
    model = SAC.load(args.checkpoint, env=env)

    successes = 0
    for episode in range(args.episodes):
        obs, info = env.reset()
        total, done = 0.0, False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, step_info = env.step(action)
            total += reward
            done = terminated or truncated
            if mode == 'human':
                time.sleep(env.dt)
            elif mode == 'rgb_array' and episode < 3 and env.steps % 2 == 0:
                frames.append(Image.fromarray(env.render()).resize((480, 360)))
        successes += step_info['success']
        print(f"episode {episode}: {info['target_tube']} return={total:.1f} "
              f"success={step_info['success']} steps={env.steps}")
    print(f'success rate {successes}/{args.episodes}')
    env.close()
    if frames:
        frames[0].save(args.gif, save_all=True, append_images=frames[1:],
                       duration=int(2000 * env.dt), loop=0)
        print(f'saved {args.gif}')


if __name__ == '__main__':
    main()
