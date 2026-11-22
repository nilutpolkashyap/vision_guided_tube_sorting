#!/usr/bin/env python3
# Send the gripper to a point in the workspace with MoveIt.
# Needs the robot + MoveIt running (ros2 launch launch/bringup_robot.launch.py).
#
# Defaults: keeps the gripper's CURRENT orientation, speed 0.1.
#
#   python3 go_to.py 0.35 0.0 0.30                 # x y z in base_link (m), current orientation kept, speed 0.1
#   python3 go_to.py 0.35 0.0 0.30 --down          # gripper pointing straight down instead
#   python3 go_to.py 0.35 0.0 0.30 --quat qx qy qz qw
#   python3 go_to.py 0.35 0.0 0.30 --speed 0.05    # slower
#   python3 go_to.py 0.35 0.0 0.30 --straight      # straight-line move instead of the planner
#   python3 go_to.py                               # interactive: type "x y z" repeatedly, "q" to quit

import argparse
import os
import sys
import threading

import rclpy
import yaml
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener

from helpers.robot_motion import ArmMover

HERE = os.path.dirname(os.path.abspath(__file__))
DOWN = [1.0, 0.0, 0.0, 0.0]   # gripper pointing straight down (same as the home pose in views.yaml)


def current_orientation(node, buffer, base, ee):
    try:
        t = buffer.lookup_transform(base, ee, Time(), timeout=Duration(seconds=3.0))
    except TransformException as e:
        node.get_logger().error(f'No TF {base} -> {ee}: {e}')
        return None
    q = t.transform.rotation
    return [q.x, q.y, q.z, q.w]


def in_workspace(cfg, xyz):
    ws = cfg.get('reach')            # reach box from tools/reach_map.py ('workspace' is the cloud crop box)
    if not ws:
        return True
    return all(lo <= v <= hi for v, (lo, hi) in zip(xyz, (ws['x'], ws['y'], ws['z'])))


def main():
    ap = argparse.ArgumentParser(description='Move the gripper to x y z (base_link, metres) with MoveIt.')
    ap.add_argument('xyz', nargs='*', type=float, help='x y z; omit for interactive mode')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--quat', nargs=4, type=float, metavar=('QX', 'QY', 'QZ', 'QW'))
    g.add_argument('--down', action='store_true', help='point the gripper straight down (default: keep current)')
    g.add_argument('--keep', action='store_true', help="keep the gripper's current orientation (the default)")
    ap.add_argument('--straight', action='store_true', help='straight-line (Cartesian) move instead of RRTConnect')
    ap.add_argument('--speed', type=float, default=0.1, help='velocity/acceleration scaling 0-1 (default 0.1)')
    ap.add_argument('--ignore-workspace', action='store_true', help='skip the workspace box check')
    ap.add_argument('--config', default=os.path.join(HERE, 'config', 'views.yaml'))
    args = ap.parse_args()
    if args.xyz and len(args.xyz) != 3:
        ap.error('give exactly three numbers: x y z')

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    base, ee = cfg.get('base_frame', 'base_link'), cfg.get('ee_link', 'end_effector_link')

    rclpy.init()
    node = Node('go_to')
    buffer = Buffer()
    TransformListener(buffer, node)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()

    mover = ArmMover(node, ee_link=ee, base_frame=base, speed=args.speed,
                     motion='cartesian' if args.straight else 'rrtconnect')
    log = node.get_logger()

    def go(xyz):
        if not args.ignore_workspace and not in_workspace(cfg, xyz):
            log.error(f'{xyz} is outside the reach box {cfg["reach"]} in {args.config}; not moving '
                      '(use --ignore-workspace to override, or run tools/reach_map.py)')
            return False
        if args.quat:
            q = args.quat
        elif args.down:
            q = DOWN
        else:                                     # default (or --keep): current orientation
            q = current_orientation(node, buffer, base, ee)
            if q is None:
                return False
        log.info(f'Moving {ee} to xyz={xyz} quat={[round(v, 3) for v in q]} ...')
        ok = mover.move_to(list(xyz) + list(q))
        log.info('Reached.' if ok else 'Failed (see error above).')
        return ok

    ok = True
    try:
        if not mover.wait_until_ready(timeout=30.0):
            return 1
        if args.xyz:
            ok = go(args.xyz)
        else:
            print('Enter target as "x y z" in metres (base_link), or q to quit.')
            while True:
                line = input('go_to> ').strip()
                if line.lower() in ('q', 'quit', 'exit'):
                    break
                try:
                    xyz = [float(v) for v in line.replace(',', ' ').split()]
                    assert len(xyz) == 3
                except (ValueError, AssertionError):
                    print('need three numbers, e.g. 0.35 0.0 0.30')
                    continue
                go(xyz)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        executor.shutdown()
        spinner.join(timeout=2.0)   # stop spinning before tearing down, else C++ aborts on exit
        node.destroy_node()
        if rclpy.ok():              # Ctrl+C already shut ROS down
            rclpy.shutdown()
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
