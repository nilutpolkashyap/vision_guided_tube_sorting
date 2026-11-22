#!/usr/bin/env python3
"""Stand-alone contact monitor: watches EVERY arm motion, whoever commands it (MoveIt, go_to.py,
square_to_go.py, your insertion script, RViz ...).

Same detection as contact_test.py / square_to_go.py (helpers/contact_guard.py): joint torques -> force at
the finger tips; UPWARD force above --contact-force (default 3 N):
    1. stop the arm at once (cancel every goal of the trajectory controller)
    2. back off 5 mm straight up
    3. red [CONTACT] log

It watches EVERY motion (any direction, any speed) and counts only an UPWARD force on the tube: a hit from
below (table, rack, box) always pushes the tube up, whatever way the arm moves, while the false readings seen
from accelerating moves were all DOWNWARD. (An 'only watch insertion-like moves' rule let two crashes through:
a fast move to z 0.1, and a curved diagonal move that was 79.6 % down at 10 mm.)
Optional filters (off by default): --down-frac 0.8 only watches moves at least that fraction downward (judged
from the tip displacement after 3 mm), --slow-speed 0.04 only watches moves up to that speed. Only an UPWARD force on the tube counts (the rim / hole bottom can only push the tube up;
fast moves' acceleration torques showed up as fake DOWNWARD pushes of 3.2-3.5 N).
If contact_test.py is running (it has its own guard and backs off itself), the monitor
still stops the arm but does NOT back off a second time.

Covers motion through /joint_trajectory_controller (everything MoveIt-based here). It does not see motion
from the Kinova web app or a joystick.

Needs: robot launch. Run in its own terminal and leave it running:
    python3 contact_monitor.py
    python3 contact_monitor.py --contact-force 2.5
    python3 contact_monitor.py --no-backoff          # stop + log only
    python3 contact_monitor.py --log-only --slow-speed 0   # TEST: never stops; watches downward moves at any
                                                     # speed, logs 'WOULD STOP', saves each move to ~/.ros/monitor_*.npy
"""
import argparse
import fcntl
import os
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener

from helpers.contact_guard import ContactGuard, describe
from helpers.robot_motion import ArmMover

BACKOFF_M = 0.005
DECIDE_DIST = 0.003      # m the finger tips must move before 'is it downward?' is judged (watched until then)
STILL_S = 1.0           # commanded still this long -> motion over (covers the stop-friction window)
GUARDED_LOCK = os.path.join(os.environ.get('XDG_RUNTIME_DIR', '/tmp'), 'own_contact_guard.lock')  # contact_test.py
MON_LOCK = os.path.join(os.environ.get('XDG_RUNTIME_DIR', '/tmp'), 'contact_monitor.lock')


def guarded_script_running():
    """True if a script with its own guard + back-off (contact_test.py) is running."""
    with open(GUARDED_LOCK, 'a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f, fcntl.LOCK_UN)
            return False
        except OSError:
            return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--contact-force', type=float, default=3.0, help='stop above this force at the finger tips (N)')
    ap.add_argument('--no-backoff', action='store_true', help='only stop + log, do not move up afterwards')
    ap.add_argument('--speed', type=float, default=0.05, help='velocity scaling of the back-off move')
    ap.add_argument('--slow-speed', type=float, default=0.0,
                    help='only moves with commanded finger-tip speed up to this (m/s) are watched; 0 = any speed')
    ap.add_argument('--log-only', action='store_true',
                    help='TEST MODE: never stop the arm; log "WOULD STOP" and save every watched move to ~/.ros')
    ap.add_argument('--down-frac', type=float, default=0.0,
                    help='only moves at least this fraction straight down are watched (0-1); 0 = every move')
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    mon_lock = open(MON_LOCK, 'w')
    try:
        fcntl.flock(mon_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print('contact_monitor.py is already running.')
        return 1

    rclpy.init()
    node = rclpy.create_node('contact_monitor')
    log = node.get_logger()
    buf = Buffer()
    TransformListener(buf, node)
    mover = ArmMover(node, speed=args.speed, motion='cartesian', cartesian_fallback=False)
    guard = ContactGuard(node, force=args.contact_force, direction='up', on_trip=lambda i: log.error(
        f"[CONTACT] during {i['label']}: {describe(i)} - STOPPING the arm. Joint torque changes: {i['devs']} Nm"))
    mover.abort_check = lambda: guard.tripped and not args.log_only
    if args.log_only:
        guard.stop_on_trip = False
        args.no_backoff = True
        guard.on_trip = lambda i: log.warn(f"[WOULD STOP] during {i['label']}: {describe(i)} (log-only: arm NOT stopped)")
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()

    def back_off():
        time.sleep(0.3)                                       # let the arm come to rest
        if args.no_backoff:
            return 'Not backing off (--no-backoff).'
        if guarded_script_running():
            return 'contact_test.py is running: it backs off itself.'
        try:
            t = buf.lookup_transform('base_link', mover.ee_link, Time(), timeout=Duration(seconds=1.0)).transform
        except TransformException as e:
            return f'Back-off skipped (no TF: {e}) - check the robot!'
        p, q = t.translation, t.rotation
        guard.arm('back-off')                                 # the back-off move is watched too
        ok = mover.move_cartesian([p.x, p.y, p.z + BACKOFF_M, q.x, q.y, q.z, q.w])
        guard.disarm()
        return f'Backed off {BACKOFF_M * 1000:.0f} mm up.' if ok else 'Back-off move FAILED - check the robot!'

    def save_record():
        """Save the watched move (guard.record) to ~/.ros (on a contact, or every move with --log-only)."""
        rec, guard.record = guard.record, None
        if not rec:
            return ''
        out = os.path.expanduser(time.strftime('~/.ros/monitor_%Y%m%d_%H%M%S.npy'))
        np.save(out, np.array(rec))
        return f'; saved {out}'

    code = 0
    try:
        log.info('waiting for the contact guard (steady joint data, controller, robot_description) ...')
        t0 = time.time()
        while not guard.ready() and time.time() - t0 < 30.0:
            time.sleep(0.1)
        if not guard.ready():
            log.error('contact guard not ready (joint data not steady, cancel service or robot_description '
                      'missing) - is the robot launch running?')
            return 1
        if not mover.wait_until_ready(timeout=20.0):
            log.warn('MoveIt not available: contacts will be stopped and logged, but no back-off move')
            args.no_backoff = True
        speed_txt = 'any speed' if args.slow_speed <= 0 else f'<= {args.slow_speed * 100:.0f} cm/s'
        dir_txt = 'every direction' if args.down_frac <= 0 else f'>= {args.down_frac:.0%} down only'
        log.info(f'contact monitor ACTIVE: watching EVERY motion ({dir_txt}, {speed_txt}), '
                 f'stop above {args.contact_force:.1f} N UPWARD on the tube'
                 f'{"" if args.no_backoff else ", then back off 5 mm up"}. Ctrl+C to quit.')
        if args.log_only:
            log.warn('LOG-ONLY TEST MODE: the arm is NEVER stopped - keep moves in free air, hand on the e-stop')

        motion_n, in_motion, still_since, fast, top_speed, p0 = 0, False, None, False, 0.0, None
        while rclpy.ok():
            time.sleep(0.005)
            if guard.tripped and not args.log_only:
                info = guard.info or {}
                time.sleep(0.5)                               # record the arm braking, then save
                saved = save_record()
                msg = back_off() + (f' S{saved[3:]}' if saved else '')
                log.error(f"[CONTACT] {info.get('label', '')} stopped on contact ({describe(info) if info else '?'}). "
                          + msg)
                guard.tripped = False
                while guard.ref_mode.any():                   # wait until the stopped motion is fully over
                    time.sleep(0.01)
                in_motion, still_since = False, None
                continue
            moving = bool(guard.ref_mode.any())
            if moving:
                still_since = None
                if not in_motion:                             # a new motion begins
                    motion_n += 1
                    in_motion, fast, top_speed, p0 = True, False, 0.0, guard.tip_position()
                v = guard.commanded_tip_velocity()
                v = np.zeros(3) if v is None else v
                speed = float(np.linalg.norm(v))
                top_speed = max(top_speed, speed)
                why_not = None
                p = guard.tip_position()
                d = np.zeros(3) if (p is None or p0 is None) else p - p0         # tip displacement since start
                dist = float(np.linalg.norm(d))
                if args.slow_speed > 0 and speed > args.slow_speed:
                    why_not = f'fast ({speed * 100:.1f} cm/s > {args.slow_speed * 100:.1f} cm/s)'
                elif args.down_frac > 0 and dist >= DECIDE_DIST and -d[2] < args.down_frac * dist:
                    why_not = (f'not downward (moved {dist * 1000:.0f} mm, only {max(0.0, -d[2]) / dist:.0%} '
                               'of it down)')
                if not fast and why_not:                      # not an insertion: ignore the rest of this motion
                    fast = True
                    if guard.armed:
                        guard.disarm()
                        guard.record = None
                    log.info(f'motion {motion_n}: {why_not} - not watched')
                if not fast and not guard.armed:
                    guard.record = []                         # saved on a contact (or always with --log-only)
                    guard.arm(f'motion {motion_n}')
            elif in_motion:
                still_since = still_since or time.time()
                if time.time() - still_since > STILL_S:       # motion over
                    if guard.armed:
                        label = guard.label
                        peak_f, _ = guard.disarm()
                        verdict = 'WOULD HAVE STOPPED' if guard.tripped else 'no contact'
                        if not args.log_only:
                            guard.record = None               # no contact: nothing to keep
                        log.info(f'{label} done (top {top_speed * 100:.1f} cm/s): peak upward force {peak_f:.1f} N '
                                 f'(limit {args.contact_force:.1f} N) - {verdict}{save_record()}')
                    in_motion = False
    except KeyboardInterrupt:
        pass
    finally:
        guard.shutdown()
        ex.shutdown()
        spinner.join(timeout=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return code


if __name__ == '__main__':
    sys.exit(main())
