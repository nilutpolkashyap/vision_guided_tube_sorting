"""Contact guard: stop the arm when the held tube / gripper pushes on something.

The Gen3 Lite has no force sensor; /joint_states 'effort' gives joint torques (Nm, ~900 Hz, estimated from
motor current: noisy, with gear friction). The guard turns the 6 torques into ONE number, the estimated
FORCE AT THE FINGER TIPS (newtons), and stops when it exceeds `force`.

How (per /joint_states sample, only between arm() and disarm()):
  1. ef   = low-pass(effort, 30 ms)
  2. dev  = ef - base                    base = torques at the start of the move; follows slow gravity drift
                                         (time constant 3 s) but FREEZES while a force is building, so a slow,
                                         steady push cannot hide in it
  3. F    = least-squares force at the finger tips, computed 6 times leaving one joint out, smallest kept
            (a friction glitch on a single joint can never trip it):  dev ~ J(q) F,  J from the URDF (helpers/arm_kinematics.py),
            each joint weighted by its measured noise. A push on the tube loads shoulder + elbow in a fixed
            ratio; wrist stick-slip (seen on the real arm, +-0.4 Nm on joint_5) does not fit and mostly drops out
            (1 N up at the tips = only 0.005 Nm on joint_5).
  4. trip if |F| > force for HOLD_S, or if it is > 3x force for 2 samples (hard hit).
  Backup: per-joint jump check with loose limits (catches hard hits anywhere on the arm).

Friction: when a joint starts, stops or reverses, its gear friction flips and its torque steps (joint_2:
+2.6 / +2.8 Nm at the start of a descent). The COMMANDED velocity (/joint_trajectory_controller/
controller_state) tells when: that joint alone is ignored for BLANK_S (its deviation is held at the value it
had), the force is still estimated from the other joints. At the start of a move all joints start together,
so all are ignored for the first BLANK_S: moves must start in free space.

On a trip: every goal of the trajectory controller is cancelled at once (the arm holds still) and
on_trip(info) is called in a new thread. Backing off is up to the caller.
"""
import threading
import time

import numpy as np
from action_msgs.msg import GoalInfo
from action_msgs.srv import CancelGoal
from control_msgs.msg import JointTrajectoryControllerState
import rclpy
from rcl_interfaces.srv import GetParameters
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState

try:                                     # much lower per-message overhead than the standard executors
    from rclpy.experimental import EventsExecutor as _Executor
except ImportError:                      # pragma: no cover
    from rclpy.executors import SingleThreadedExecutor as _Executor

from helpers.arm_kinematics import ArmKinematics

JOINTS = [f'joint_{i}' for i in range(1, 7)]
DEFAULT_FORCE = 3.0             # N at the finger tips
# joint torque noise while moving (std of the 30 ms-filtered deviation, Nm) - measured on the real arm
NOISE = np.array([0.05, 0.61, 0.33, 0.15, 0.15, 0.10])   # wrist joints raised: they stick-slip (+-0.4..0.5 Nm)
BACKUP_LIMITS = np.array([2.0, 4.0, 3.0, 1.0, 1.0, 0.8])      # Nm per joint, sudden jump (hard hit anywhere)
TAU_FAST = 0.03                 # s
TAU_BASE = 3.0                  # s, baseline follows slow gravity change
TAU_HP = 0.5                    # s, baseline of the per-joint backup check
FREEZE = 0.5                    # baseline frozen while |F| > FREEZE x force
HOLD_S = 0.06                   # s above `force` before tripping
HARD = 3.0                      # |F| > HARD x force trips at once (2 samples)
WARMUP_S = 0.2                  # s after arm() before anything can trip
BLANK_S = 0.5                   # s a joint is ignored after its commanded motion starts/stops/reverses
V_EPS = 1e-4                    # rad/s, commanded speed below this = commanded still (at rest it is ~1e-18)
DAMPING = 0.02                  # (1/N)^2, damped least squares for poorly sensed directions
TIP_OFFSET = (0.0, 0.0, 0.13)   # finger tips in end_effector_link
STEADY_S = 5.0                  # s of gap-free joint data before ready() (a new process stalls ~0.3 s once
                                # in its first 1-4 s - measured, DDS/rclpy start-up, not the robot)
STALE_S = 0.10                  # s without joint data while watching a move -> stop the arm (fail safe)
CANCEL_SRV = '/joint_trajectory_controller/follow_joint_trajectory/_action/cancel_goal'
STATE_TOPIC = '/joint_trajectory_controller/controller_state'


class ForceDetector:
    """The detection maths, no ROS (also used to replay recordings)."""

    def __init__(self, kin, force=DEFAULT_FORCE, direction='any'):
        """direction 'any': |F| counts. 'up': only the UPWARD (base +z) force on the tube counts - for
        downward insertion, where the rim / hole bottom can only push the tube up."""
        self.kin, self.force, self.direction = kin, float(force), direction
        self.W = 1.0 / NOISE
        self.reset()

    def reset(self, t0=0.0):
        self.t0, self.last_t = t0, None
        self.ef = self.base = self.hp = None
        self.held = np.zeros(6)
        self.above_since, self.hard_n, self.backup_since = None, 0, None
        self.J, self.J_t = None, -1.0
        self._pinv, self._pinv_key = None, None
        self.F = np.zeros(3)
        self.peak_force, self.peak_backup = 0.0, 0.0

    def step(self, t, e, q, blank):
        """One sample. blank: bool[6] joints to ignore. Returns None or a trip-info dict."""
        if self.ef is None:
            self.ef, self.base, self.hp, self.last_t = e.copy(), e.copy(), e.copy(), t
            return None
        dt = min(max(t - self.last_t, 1e-4), 0.05)
        self.last_t = t
        self.ef += (e - self.ef) * (dt / (TAU_FAST + dt))
        self.hp += (e - self.hp) * (dt / (TAU_HP + dt))
        if q is not None and (self.J is None or t - self.J_t > 0.05):
            self.J, _ = self.kin.force_jacobian(q, TIP_OFFSET)
            self.J_t = t
        # ignored joints: keep their deviation where it was (friction step absorbed into the baseline)
        self.base[blank] = self.ef[blank] - self.held[blank]
        self.hp[blank] = self.ef[blank]
        dev = self.ef - self.base
        use = ~blank
        if self.J is None or use.sum() < 3:
            F = np.zeros(3)
        else:
            key = (self.J_t, use.tobytes())
            if key != self._pinv_key:                  # least-squares matrices only when J or blanking changes
                self._pinv = []
                for drop in [None] + list(np.nonzero(use)[0]):      # all joints, then each one left out
                    u = use.copy()
                    if drop is not None:
                        u[drop] = False
                    if u.sum() < 3:
                        continue
                    # DAMPED least squares: a direction the used joints can barely sense (e.g. sideways when
                    # joint_1 + joint_4 are ignored: singular value 0.001) is taken as 0 instead of blowing up
                    # (real arm: 0.03 Nm became 93 N -> false trip). Well-sensed directions shrink only ~3 %.
                    A = self.J[u] * self.W[u, None]
                    P = np.zeros((3, 6))
                    P[:, u] = np.linalg.solve(A.T @ A + DAMPING * np.eye(3), A.T) * self.W[u]
                    self._pinv.append(P)
                self._pinv_key = key
            # A real push shows on several joints, so every leave-one-out estimate agrees. A friction glitch on
            # ONE joint (joint_4 stick-slip: +0.5 Nm while commanded still, real arm) vanishes from the estimate
            # that leaves that joint out -> report the SMALLEST estimate: one joint alone can never trip.
            ests = [P @ dev for P in self._pinv]
            F = min(ests, key=lambda f: f @ f) if len(ests) > 1 else ests[0]
        self.F = F
        fmag = float(np.linalg.norm(F)) if self.direction == 'any' else max(0.0, float(F[2]))
        if fmag < FREEZE * self.force:                 # nothing building: follow slow gravity drift
            k = dt / (TAU_BASE + dt)
            self.base[use] += (self.ef[use] - self.base[use]) * k
        self.held[use] = (self.ef - self.base)[use]
        if t - self.t0 < WARMUP_S:
            return None
        backup = np.abs(self.ef - self.hp) / BACKUP_LIMITS
        backup[blank] = 0.0
        self.peak_force = max(self.peak_force, fmag)
        self.peak_backup = max(self.peak_backup, float(backup.max()))
        why = None
        self.hard_n = self.hard_n + 1 if fmag > HARD * self.force else 0
        if fmag > self.force:
            self.above_since = self.above_since if self.above_since is not None else t
            if t - self.above_since >= HOLD_S or self.hard_n >= 2:
                why = 'force'
        else:
            self.above_since = None
        if why is None and backup.max() > 1.0:
            self.backup_since = self.backup_since if self.backup_since is not None else t
            if t - self.backup_since >= 0.03:
                why = 'joint'
        else:
            self.backup_since = None
        if why is None:
            return None
        j = int(np.argmax(backup))
        return dict(why=why, force=fmag, F=F.round(2).tolist(), limit=self.force, direction=self.direction,
                    joint=JOINTS[j], joint_dev=float((self.ef - self.hp)[j]),
                    devs=dev.round(2).tolist(), t=t)


class ContactGuard:
    def __init__(self, node, force=DEFAULT_FORCE, on_trip=None, urdf=None, direction='any'):
        # The guard runs on its OWN node + executor thread: the caller's executor (camera images, MoveIt
        # actions) would otherwise delay the 1 kHz torque messages (measured: 100-250 ms behind).
        self.on_trip, self.log = on_trip, node.get_logger()
        self.force = float(force)
        self.direction = direction
        self.lock = threading.Lock()
        self.det = None
        # ALL state first: the executor thread may deliver a message the moment it starts
        self.ref_mode = np.zeros(6, int)
        self.ref_vel = np.zeros(6)            # commanded joint velocities (rad/s)
        self.q_now = None                     # latest measured joint positions
        self.blank_until = np.zeros(6)
        self.ref_time = None
        self.record = None       # set to [] to record rows: t, effort x6, q x6, F x3, blank x6, ref_mode x6, ref_vel x6
        self.stop_on_trip = True  # False = LOG ONLY: report a trip but do not stop the arm, keep watching
        self.armed, self.tripped, self.info, self.label = False, False, None, ''
        self._stopping = False
        self._last_js, self._steady_since = None, None
        if urdf is not None:
            self.det = ForceDetector(ArmKinematics(urdf), self.force, self.direction)
        self.node = rclpy.create_node(f'{node.get_name()}_contact_guard', context=node.context)
        qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)   # always the newest sample
        self._param_cli = self.node.create_client(GetParameters, '/robot_state_publisher/get_parameters')
        self.node.create_subscription(JointState, '/joint_states', self._on_js, qos)
        self.node.create_subscription(JointTrajectoryControllerState, STATE_TOPIC, self._on_ref, qos)
        self.cancel_cli = self.node.create_client(CancelGoal, CANCEL_SRV)
        self.executor = _Executor(context=node.context)
        self.executor.add_node(self.node)
        self._spin = threading.Thread(target=self._spin_forever, daemon=True)
        self._spin.start()
        threading.Thread(target=self._watchdog, daemon=True).start()

    def _spin_forever(self):
        """Keep the guard alive: an error in a callback is logged and, if a move is being watched, the arm
        is stopped (fail safe) - it never silently stops watching."""
        while not self._stopping and self.node.context.ok():
            try:
                self.executor.spin()
                return
            except Exception as e:  # noqa: BLE001
                if self._stopping or not self.node.context.ok():
                    return
                self.log.error(f'contact guard internal error: {e!r}')
                if self.armed:
                    self._trip(dict(why='error', error=repr(e), force=0.0, F=[0.0, 0.0, 0.0], limit=self.force,
                                    joint='-', joint_dev=0.0, devs=[], t=time.time()))
                time.sleep(0.01)

    def _watchdog(self):
        """Separate thread: if joint data stops arriving while a move is watched, stop the arm."""
        while not self._stopping:
            time.sleep(0.02)
            last = self._last_js
            if self.armed and last is not None and time.time() - last > STALE_S:
                self._trip(dict(why='stale', gap=time.time() - last, force=0.0, F=[0.0, 0.0, 0.0],
                                limit=self.force, joint='-', joint_dev=0.0, devs=[], t=time.time()))

    def shutdown(self):
        self._stopping = True
        try:
            self.executor.shutdown(timeout_sec=1.0)
            self.node.destroy_node()
        except Exception:
            pass

    # ---- setup -----------------------------------------------------------------------
    def _load_urdf(self, timeout=5.0):
        if self.det is not None:
            return True
        if not self._param_cli.wait_for_service(timeout_sec=timeout):
            return False
        fut = self._param_cli.call_async(GetParameters.Request(names=['robot_description']))
        t0 = time.time()
        while not fut.done() and time.time() - t0 < timeout:
            time.sleep(0.02)
        if not fut.done() or not fut.result().values:
            return False
        self.det = ForceDetector(ArmKinematics(fut.result().values[0].string_value), self.force, self.direction)
        return True

    def steady(self):
        """Joint data has been arriving without gaps for STEADY_S."""
        now = time.time()
        return (self._last_js is not None and now - self._last_js < STALE_S
                and self._steady_since is not None and now - self._steady_since >= STEADY_S)

    def ready(self):
        """Guard thread alive, joint data steady, cancel service up, kinematics loaded (call from a non-guard
        thread; can take ~STEADY_S after start)."""
        return (self._spin.is_alive() and self.steady() and self.cancel_cli.service_is_ready()
                and self._load_urdf())

    def commanded_tip_velocity(self):
        """Velocity (m/s, base frame) the controller is commanding at the finger tips, from the commanded joint
        velocities. None if not known yet."""
        if self.det is None or self.q_now is None:
            return None
        J, _ = self.det.kin.force_jacobian(self.q_now, TIP_OFFSET)     # rows: axis_i x r_i
        return J.T @ self.ref_vel

    def tip_position(self):
        """Measured finger-tip position (m, base_link) from the joint angles. None if not known yet."""
        if self.det is None or self.q_now is None:
            return None
        return self.det.kin.force_jacobian(self.q_now, TIP_OFFSET)[1]

    def commanded_tip_speed(self):
        v = self.commanded_tip_velocity()
        return None if v is None else float(np.linalg.norm(v))

    def has_reference(self):
        return self.ref_time is not None and time.time() - self.ref_time < 1.0

    # ---- control -------------------------------------------------------------------
    def arm(self, label=''):
        with self.lock:
            if self.det is None:
                raise RuntimeError('contact guard not ready (call ready() first)')
            self.det.reset(time.time())
            self.label, self.tripped, self.info = label, False, None
            self.armed = True

    def disarm(self):
        """Stop watching. Returns (peak force N, peak backup ratio)."""
        with self.lock:
            self.armed = False
        if self.det is None:
            return 0.0, 0.0
        return self.det.peak_force, self.det.peak_backup

    # ---- callbacks -------------------------------------------------------------------
    def _on_ref(self, msg):
        try:
            idx = [msg.joint_names.index(j) for j in JOINTS]
        except ValueError:
            return
        if len(msg.reference.velocities) != len(msg.joint_names):
            return
        v = np.array([msg.reference.velocities[i] for i in idx], float)
        mode = np.where(np.abs(v) < V_EPS, 0, np.sign(v)).astype(int)
        now = time.time()
        self.ref_vel = v
        with self.lock:
            changed = mode != self.ref_mode
            self.blank_until[changed] = now + BLANK_S
            if changed.any() and not self.ref_mode.any():      # motion starts: everything jolts
                self.blank_until[:] = np.maximum(self.blank_until, now + BLANK_S)
            self.ref_mode, self.ref_time = mode, now

    def _on_js(self, msg):
        if 'joint_1' not in msg.name or not msg.effort:
            return
        now = time.time()
        if self._last_js is None or now - self._last_js > 0.05:
            self._steady_since = now                  # gap: start counting again
        self._last_js = now
        try:
            idx = [msg.name.index(j) for j in JOINTS]
            e = np.array([msg.effort[i] for i in idx], float)
            q = np.array([msg.position[i] for i in idx], float)
        except (ValueError, IndexError):
            return
        if not (np.all(np.isfinite(e)) and np.all(np.isfinite(q))):
            return
        self.q_now = q                                # kept up to date even when not watching
        if not self.armed:
            if self.tripped and self.record is not None and len(self.record) < 300000:   # keep recording after a
                self.record.append(np.concatenate([[time.time()], e, q, self.det.F,      # stop: shows the braking
                                                   time.time() < self.blank_until, self.ref_mode, self.ref_vel]))
            return
        now = time.time()
        with self.lock:
            if not self.armed:
                return
            blank = now < self.blank_until
            info = self.det.step(now, e, q, blank)
            if self.record is not None and len(self.record) < 300000:
                self.record.append(np.concatenate([[now], e, q, self.det.F, blank, self.ref_mode, self.ref_vel]))
            if info is None:
                return
        self._trip(info)

    def _trip(self, info):
        if self.tripped:
            return
        if not self.stop_on_trip:         # log only: report once, keep watching, never touch the arm
            self.tripped = True
            with self.lock:
                info['label'] = self.label
                self.info = info
            if self.on_trip:
                threading.Thread(target=self.on_trip, args=(info,), daemon=True).start()
            return
        self.stop_arm()                   # FIRST, without the lock (the lock may be held by a stuck callback)
        self.tripped, self.armed = True, False
        with self.lock:
            info['label'] = self.label
            self.info = info
        if self.on_trip:
            threading.Thread(target=self.on_trip, args=(info,), daemon=True).start()

    def stop_arm(self):
        """Cancel every goal of the trajectory controller (zero goal id + zero stamp = all goals)."""
        if not self.cancel_cli.service_is_ready():
            self.log.error(f'contact guard: {CANCEL_SRV} not available - cannot stop the arm!')
            return None
        return self.cancel_cli.call_async(CancelGoal.Request(goal_info=GoalInfo()))


def describe(info):
    """One-line text for a trip (used in the red logs)."""
    if info['why'] == 'stale':
        return f"no joint data for {info['gap'] * 1000:.0f} ms - stopped to be safe"
    if info['why'] == 'error':
        return f"contact guard internal error ({info['error']}) - stopped to be safe"
    if info['why'] == 'force':
        fx, fy, fz = info['F']
        what = 'UPWARD force on the tube' if info.get('direction') == 'up' else 'force at the finger tips'
        return (f"{what} {info['force']:.1f} N (limit {info['limit']:.1f} N; "
                f"x {fx:+.1f}, y {fy:+.1f}, z {fz:+.1f} N)")
    return f"sudden jump on {info['joint']} ({info['joint_dev']:+.2f} Nm)"
