"""Command-line entry points.

    ros2 run tube_insertion_baseline insert_demo --tube test_tube_3 --row 1 --col 2 [--grasp-dx-mm 1 ...]
    ros2 run tube_insertion_baseline insert_trials --trials 20 --sigma-xy 0.002 --sigma-tilt-deg 1

Both expect `ros2 launch kinova_gen3_lite_bringup sim_moveit.launch.py` to be running.
"""

import argparse
import csv
import math
import os
import sys
import threading
import time
from collections import Counter
from datetime import datetime

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor

from .insertion import GraspOffset, InsertionError, InsertionNoise, InsertionResult, TubeInsertion
from .moveit_client import MotionError

DEST_RACK = 'test_tube_rack_empty'


def _start(argv):
    rclpy.init(args=argv)
    node = TubeInsertion()
    node.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    return node, executor


def _stop(node, executor):
    executor.shutdown()
    node.destroy_node()
    rclpy.try_shutdown()


def _recover(node):
    """Best effort after a failure: open the gripper, drop the weld, move up."""
    try:
        node.release(confirm=False)
    except Exception as error:  # noqa: BLE001
        node.get_logger().warn(f'Recovery release failed: {error}')
    try:
        node.retreat(0.10)
    except Exception as error:  # noqa: BLE001
        node.get_logger().warn(f'Recovery retreat failed: {error}')


def demo(argv=None):
    parser = argparse.ArgumentParser(
        description='Start at home holding a tube, then insert it into a rack cell.')
    parser.add_argument('--tube', default='test_tube_3')
    parser.add_argument('--rack', default=DEST_RACK)
    parser.add_argument('--row', type=int, default=1)
    parser.add_argument('--col', type=int, default=2)
    # Grasp error the insertion does not know about (tool frame, see GraspOffset).
    for axis in ('dx', 'dy', 'dz'):
        parser.add_argument(f'--grasp-{axis}-mm', type=float, default=0.0)
    for axis in ('x', 'y'):
        parser.add_argument(f'--grasp-tilt-{axis}-deg', type=float, default=0.0)
    args, ros_args = parser.parse_known_args(argv if argv is not None else sys.argv[1:])
    node, executor = _start(ros_args)
    log = node.get_logger()
    try:
        node.setup()
        goal = node.scene.cell_floor_world(args.rack, args.row, args.col)
        offset = GraspOffset(args.grasp_dx_mm / 1000, args.grasp_dy_mm / 1000, args.grasp_dz_mm / 1000,
                             math.radians(args.grasp_tilt_x_deg), math.radians(args.grasp_tilt_y_deg))
        log.info(f'Starting at home holding {args.tube} (grasp offset {offset})')
        node.start_holding(args.tube, offset)
        log.info(f'Inserting into {args.rack} cell ({args.row}, {args.col}) at {np.round(goal, 4)}')
        times = node.insert(goal)
        result = node.evaluate(args.tube, args.rack, goal)
        log.info(f'Result: {result.outcome}  xy_err={result.xy_error*1000:.1f} mm  '
                 f'height={result.height_above_floor*1000:.1f} mm  tilt={result.tilt_deg:.1f} deg  '
                 f'phases={ {k: round(v, 1) for k, v in times.items()} }')
        return 0 if result.success else 1
    except (InsertionError, MotionError, TimeoutError) as error:
        log.error(str(error))
        _recover(node)
        return 2
    finally:
        _stop(node, executor)


def trials(argv=None):
    parser = argparse.ArgumentParser(description='Repeated noisy insertions for baseline metrics.')
    parser.add_argument('--tube', default='test_tube_3')
    parser.add_argument('--trials', type=int, default=15)
    parser.add_argument('--sigma-xy', type=float, default=0.0, help='std dev of xy error per axis [m]')
    parser.add_argument('--sigma-tilt-deg', type=float, default=0.0, help='std dev of tilt per axis [deg]')
    parser.add_argument('--max-xy', type=float, default=0.01, help='clip xy error per axis [m]')
    parser.add_argument('--cells', default='all', help='"all" or e.g. "0,0;1,2"')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', default='', help='CSV path (default: ./insertion_trials_<time>.csv)')
    args, ros_args = parser.parse_known_args(argv if argv is not None else sys.argv[1:])

    node, executor = _start(ros_args)
    log = node.get_logger()
    rng = np.random.default_rng(args.seed)
    output = args.output or os.path.abspath(f'insertion_trials_{datetime.now():%Y%m%d_%H%M%S}.csv')
    rows = []
    try:
        node.setup()
        home = node.tube_pose(args.tube)   # tube's source slot; reset target for every trial
        if args.cells == 'all':
            cells = node.reachable_cells(DEST_RACK)
            skipped = sorted(set(node.scene.layout.cells()) - set(cells))
            log.info(f'Reachable cells in {DEST_RACK}: {cells}' +
                     (f'; skipping unreachable {skipped}' if skipped else ''))
        else:
            cells = [tuple(int(v) for v in c.split(',')) for c in args.cells.split(';')]
        for i in range(args.trials):
            row, col = cells[i % len(cells)]
            goal = node.scene.cell_floor_world(DEST_RACK, row, col)
            sx, st = args.sigma_xy, math.radians(args.sigma_tilt_deg)
            noise = InsertionNoise(
                dx=float(np.clip(rng.normal(0, sx), -args.max_xy, args.max_xy)) if sx else 0.0,
                dy=float(np.clip(rng.normal(0, sx), -args.max_xy, args.max_xy)) if sx else 0.0,
                tilt_x=float(rng.normal(0, st)) if st else 0.0,
                tilt_y=float(rng.normal(0, st)) if st else 0.0)
            log.info(f'--- trial {i + 1}/{args.trials}: cell ({row},{col}) noise '
                     f'dx={noise.dx*1000:+.1f} dy={noise.dy*1000:+.1f} mm '
                     f'tilt=({math.degrees(noise.tilt_x):+.2f},{math.degrees(noise.tilt_y):+.2f}) deg')
            t0 = time.monotonic()
            times = {}
            try:
                node.teleport_tube(args.tube, home[0], [0, 0, 0, 1])
                node.pick(args.tube)
                times = node.insert(goal, noise)
                result = node.evaluate(args.tube, DEST_RACK, goal)
            except (InsertionError, MotionError, TimeoutError) as error:
                phase = getattr(error, 'phase', 'motion')
                log.warn(f'Trial failed in {phase}: {error}')
                _recover(node)
                result = InsertionResult(False, f'error:{phase}', goal, detail=str(error))
                try:
                    result = _with_error(node.evaluate(args.tube, DEST_RACK, goal), phase, str(error))
                except Exception:  # noqa: BLE001
                    pass
            result.duration = time.monotonic() - t0
            log.info(f'trial {i + 1}: {result.outcome}  xy_err={result.xy_error*1000:.1f} mm  '
                     f'height={result.height_above_floor*1000:.1f} mm  tilt={result.tilt_deg:.1f} deg')
            rows.append({
                'trial': i + 1, 'row': row, 'col': col, 'outcome': result.outcome,
                'success': int(result.success),
                'noise_dx_mm': noise.dx * 1000, 'noise_dy_mm': noise.dy * 1000,
                'noise_tilt_x_deg': math.degrees(noise.tilt_x),
                'noise_tilt_y_deg': math.degrees(noise.tilt_y),
                'xy_error_mm': result.xy_error * 1000,
                'height_above_floor_mm': result.height_above_floor * 1000,
                'tilt_deg': result.tilt_deg, 'trial_time_s': result.duration,
                'insert_time_s': times.get('total', float('nan')), 'detail': result.detail,
            })
    except KeyboardInterrupt:
        log.warn('Interrupted; writing partial results')
    finally:
        if rows:
            with open(output, 'w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            counts = Counter(r['outcome'] for r in rows)
            ok = sum(r['success'] for r in rows)
            ins = [r['insert_time_s'] for r in rows if r['success']]
            print(f'\n=== Baseline: {ok}/{len(rows)} successful ({100 * ok / len(rows):.0f}%) '
                  f'| sigma_xy={args.sigma_xy * 1000:.1f} mm sigma_tilt={args.sigma_tilt_deg:.1f} deg')
            print(f'    outcomes: {dict(counts)}')
            if ins:
                print(f'    mean insertion time (successes): {np.mean(ins):.1f} s')
            print(f'    CSV: {output}\n')
        _stop(node, executor)
    return 0


def _with_error(result, phase, detail):
    if not result.success:
        result.outcome = f'{result.outcome}@{phase}'
    result.detail = detail
    return result
