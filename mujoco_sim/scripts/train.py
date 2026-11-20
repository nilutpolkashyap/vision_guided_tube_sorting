"""Train a SAC policy on TubeSort-v0 with Stable-Baselines3."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from tube_sorting.env import TubeSortEnv


class RewardTermLogger(BaseCallback):
    """Log the mean of each reward term and the success rate every log interval."""

    def __init__(self):
        super().__init__()
        self.terms = {}
        self.successes = []

    def _on_step(self):
        for info, done in zip(self.locals['infos'], self.locals['dones']):
            for key, value in info['reward_terms'].items():
                self.terms.setdefault(key, []).append(value)
            if done:
                self.successes.append(float(info['success']))
        return True

    def _on_rollout_end(self):
        for key, values in self.terms.items():
            self.logger.record(f'reward/{key}', np.mean(values))
        if self.successes:
            self.logger.record('rollout/success_rate', np.mean(self.successes[-50:]))
        self.terms = {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', default='pick_place', choices=['pick_place', 'reach'])
    parser.add_argument('--steps', type=int, default=1_000_000)
    parser.add_argument('--target', default='test_tube_3',
                        help="tube to move; 'random' picks a new one every episode")
    parser.add_argument('--camera', action='store_true', help='add wrist RGB/depth to observations')
    parser.add_argument('--out', default=None, help='default: runs/<task>')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--buffer', type=int, default=None, help='replay buffer size')
    args = parser.parse_args()

    target = None if args.target == 'random' else args.target
    out = Path(args.out or f'runs/{args.task}')
    out.mkdir(parents=True, exist_ok=True)
    env = Monitor(TubeSortEnv(use_camera=args.camera, target_tube=target, task=args.task),
                  filename=str(out), info_keywords=('success',))

    # Images make every transition ~80 kB, so keep the buffer small when the camera is on.
    buffer = args.buffer or (50_000 if args.camera else 1_000_000)
    model = SAC('MultiInputPolicy', env, buffer_size=buffer, learning_starts=5_000,
                batch_size=256, gamma=0.98, seed=args.seed, verbose=1)
    callbacks = [
        RewardTermLogger(),
        CheckpointCallback(save_freq=50_000, save_path=str(out / 'checkpoints'), name_prefix='sac'),
    ]
    try:
        model.learn(total_timesteps=args.steps, callback=callbacks, log_interval=10)
    finally:
        model.save(out / 'final')
        env.close()
    print(f'saved {out / "final.zip"}')


if __name__ == '__main__':
    main()
