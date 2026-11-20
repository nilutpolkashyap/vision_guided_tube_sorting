"""Plot episode return and success rate from a run's monitor.csv."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def moving_average(x, window):
    out = np.empty(len(x))
    for i in range(len(x)):
        out[i] = x[max(0, i - window + 1):i + 1].mean()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', help='run folder, e.g. runs/reach')
    parser.add_argument('--window', type=int, default=20, help='moving average window in episodes')
    args = parser.parse_args()

    run = Path(args.run)
    with open(run / 'monitor.csv') as f:
        next(f)
        rows = list(csv.DictReader(f))
    returns = np.array([float(r['r']) for r in rows])
    success = np.array([r['success'] == 'True' for r in rows], dtype=float)
    steps = np.cumsum([int(r['l']) for r in rows])

    fig, (ax_r, ax_s) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    ax_r.plot(steps, returns, alpha=0.25, color='tab:blue')
    ax_r.plot(steps, moving_average(returns, args.window), color='tab:blue')
    ax_r.set_ylabel('episode return')
    ax_s.plot(steps, moving_average(success, args.window), color='tab:green')
    ax_s.set_ylabel(f'success rate ({args.window} ep avg)')
    ax_s.set_ylim(-0.05, 1.05)
    ax_s.set_xlabel('env steps')
    fig.suptitle(f'SAC on TubeSort-v0 ({run.name})')
    fig.tight_layout()
    fig.savefig(run / 'learning_curve.png', dpi=120)
    print(f"saved {run / 'learning_curve.png'}")


if __name__ == '__main__':
    main()
