"""Baseline (open-loop) tube pick and rack insertion with MoveIt in Gazebo.

Pick (tube upright in a rack, pose from Gazebo):
    open fingers -> free move to 6 cm above the grasp -> straight down -> close fingers +
    weld -> straight up until the tube bottom clears the rim

Insertion sequence (tube already grasped and lifted):
    ABOVE    free      tube bottom `approach_height` above the rack rim, over the goal
    PRE      linear    tube bottom `pre_insert_height` above the rim
    INSERT   linear    slow straight descent (no collision checking: open loop) until
                       the tube bottom is `release_height` above the cell floor
    RELEASE  open fingers + drop the weld
    RETREAT  linear    straight up

"free" moves (the OMPL planner constant) go to the IK solution nearest the current
joints, planned with Pilz PTP (straight line in joint space) and with OMPL
RRTConnect only if that line collides; "linear" moves use MoveIt's Cartesian path
service (see moveit_client.py).

The grasp is simulated with a DetachableJoint (see
kinova_gen3_lite_description/urdf/tube_grasp.xacro).

What the controller may use vs. simulator truth
-----------------------------------------------
``self.layout`` (rack model from its SDF), the table height, perceived racks
(``set_perceived_scene``), the slots it has filled itself and the *nominal*
grasp are the controller's knowledge. ``self.truth`` (the scene file Gazebo was
spawned from) and Gazebo poses (/model/<tube>/pose) are simulator ground truth:
used only by the sim stand-ins (``start_holding``, ``teleport_tube``), by
``evaluate`` for scoring, and by the legacy ground-truth pick/trials path
(``setup``, ``sync_tubes``, ``pick``, ``reachable_cells``).
"""

from dataclasses import dataclass, field
import math
import os
import subprocess
import threading
import time

from ament_index_python.packages import get_package_share_directory
import numpy as np
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Empty, String
from tf2_ros import Buffer, TransformListener

from . import geometry as geo
from .moveit_client import CARTESIAN, MotionError, MoveItClient, OMPL, joint_travel, limit_margin

TUBE_LENGTH = 0.14
TUBE_RADIUS = 0.0125
IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])
GRIPPER_LINKS = ['end_effector_link', 'dummy_link', 'tool_frame', 'gripper_base_link',
                 'right_finger_prox_link', 'right_finger_dist_link',
                 'left_finger_prox_link', 'left_finger_dist_link']


class InsertionError(RuntimeError):
    def __init__(self, phase, reason):
        self.phase = phase
        super().__init__(f'{phase}: {reason}')


@dataclass
class InsertionNoise:
    """Errors injected into the *commanded* insertion pose (perception/grasp error)."""
    dx: float = 0.0          # m, world x
    dy: float = 0.0          # m, world y
    tilt_x: float = 0.0      # rad, about world x
    tilt_y: float = 0.0      # rad, about world y


@dataclass
class GraspOffset:
    """How the held tube actually differs from the nominal grasp, in tool_frame
    (tool z points down). The insertion does not know this; it is the error a
    real grasp would have."""
    dx: float = 0.0          # m, along the finger-closing direction (keep small: the
                             # fingers stop just short of the tube at gripper_closed)
    dy: float = 0.0          # m, along the finger faces
    dz: float = 0.0          # m, along the tube axis (+ = tube sits lower)
    tilt_x: float = 0.0      # rad, about tool x, pivoting at the finger pads
    tilt_y: float = 0.0      # rad, about tool y


@dataclass
class Grasp:
    tube: str
    tube_in_tool: tuple      # (position, quaternion) of tube in tool_frame that the
                             # insertion *believes* (used to aim)
    source_pose: tuple = None       # tube world pose before picking (pick only)
    actual_in_tool: tuple = None    # true tube-in-tool pose (sim bookkeeping only)


@dataclass
class InsertionResult:
    success: bool
    outcome: str             # success | jammed | missed | dropped | plan_failed | ...
    goal: np.ndarray
    final_tube_pose: tuple = None
    cell: tuple = None
    xy_error: float = float('nan')
    height_above_floor: float = float('nan')
    tilt_deg: float = float('nan')
    duration: float = float('nan')
    detail: str = ''
    phase_times: dict = field(default_factory=dict)


class TubeInsertion(Node):
    def __init__(self, name='tube_insertion_baseline'):
        super().__init__(name)
        share = get_package_share_directory('kinova_gen3_lite_description')
        p = self.declare_parameter
        p('objects_config', os.path.join(share, 'config', 'tabletop_objects.yaml'))
        p('rack_sdf', os.path.join(share, 'models', 'test_tube_rack', 'model.sdf'))
        p('table_x', 0.5)
        p('table_y', 0.0)
        p('table_z', 0.0)
        p('tabletop_height', 0.7654)
        p('world_name', 'camera_world')
        # Grasp geometry. The finger pads' centre is `pad_offset` beyond tool_frame
        # along its +z; we grasp the tube with the pad centre `grasp_height` above
        # the tube bottom, which keeps the fingertips ~2 cm above the rack rim at
        # full insertion depth.
        p('pad_offset', 0.010)
        p('grasp_height', 0.112)
        p('gripper_open', 0.0)
        # The DetachableJoint does the holding; the fingers are cosmetic and must stay
        # clear of the tube. Measured in Gazebo (Bullet): fingers touch a 25 mm tube at
        # ~0.60 and never complete the action; within Bullet's ~4 mm contact margin the
        # sim slows to RTF 0.1 (0.57) / 0.3 (0.53) / 0.5 (0.50); 0.45 keeps RTF 1.0.
        p('gripper_closed', 0.45)
        p('gripper_effort', 10.0)
        # Finger position for releasing the tube at full depth. Placed tubes stand
        # 68 mm above the rim, i.e. level with the fingers. From the gripper's collision
        # meshes: at 0.45 the fingers span 73 x 24 mm and clear the 8 neighbouring tubes
        # by 5 mm (with the 45 deg yaw below); at 0.25 they span 120 mm and hit a
        # neighbour at any yaw. In sim the fingers at 0.45 already stand clear of the
        # tube (the weld holds it), so releasing = dropping the weld, fingers unchanged.
        # On the real gripper: open only the few mm needed to free the tube.
        p('gripper_release', 0.45)
        # Gripper yaw relative to the rack for insertion. The clearance above is
        # best at 45 deg (+5 mm); at 0 / 90 deg the fingers overlap a neighbour by 5 mm.
        p('insert_yaw_offset_deg', 45.0)
        # Home: where an insertion episode starts, holding a tube. Tube bottom
        # `home_clearance` above the highest rack rim, between the two racks.
        p('home_x', 0.30)
        p('home_y', 0.0)
        p('home_clearance', 0.10)
        # Motion.
        p('pre_grasp_height', 0.06)
        p('lift_clearance', 0.03)       # tube bottom above the rim after lifting
        # Tube bottom above the rim when moving over the rack: tubes already placed
        # stand 68 mm above the rim, so 9 cm clears them.
        p('approach_height', 0.09)
        p('pre_insert_height', 0.01)
        p('release_height', 0.004)
        # Release height (tube bottom above the cell floor) when a neighbouring cell
        # is already filled. Placed tubes stand 146 mm above the floor; the fingertips
        # reach 34 mm below tool_frame, i.e. 112 + 10 - 34 = 88 mm above the held tube's
        # bottom. Releasing at 65 mm keeps them 65 + 88 - 146 = 7 mm above the
        # neighbours' tops, with the tube bottom already 7 mm inside the cell mouth
        # (rim at 72 mm); the tube then drops the rest guided by the cell walls.
        p('neighbour_release_height', 0.065)
        p('retreat_height', 0.08)
        p('free_velocity', 0.3)
        p('linear_velocity', 0.1)
        p('linear_acceleration', 0.1)   # joint-limit scaling for straight-line moves
        p('insert_velocity', 0.03)
        p('settle_time', 1.0)
        # Success criteria.
        p('success_xy_tolerance', 0.006)    # tube axis vs cell centre (cell free width 29 mm)
        p('success_height_tolerance', 0.015)
        p('success_tilt_deg', 10.0)

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.param = g
        # SIMULATOR GROUND TRUTH (spawn file): sim stand-ins and scoring only.
        self.truth, self.placements = geo.build_scene(
            g('objects_config'), g('rack_sdf'), g('table_x'), g('table_y'),
            g('table_z'), g('tabletop_height'))
        self.tubes = [t['name'] for t in self.placements['test_tubes']]
        # Controller knowledge: the rack *model* and the table height.
        self.layout = self.truth.layout
        self.table_top_z = g('table_z') + g('tabletop_height')
        self.placed = []            # (name, floor position world) of tubes this node inserted

        self.moveit = MoveItClient(self)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self._poses = {}
        self._pose_lock = threading.Lock()
        for t in self.tubes:
            self.create_subscription(PoseStamped, f'/model/{t}/pose',
                                     lambda m, t=t: self._on_pose(t, m), 10)
        self._attach_pub = {t: self.create_publisher(Empty, f'/tube_grasp/{t}/attach', 10) for t in self.tubes}
        self._detach_pub = {t: self.create_publisher(Empty, f'/tube_grasp/{t}/detach', 10) for t in self.tubes}
        self._weld_state = {t: (0, None) for t in self.tubes}   # tube -> (message count, state)
        for t in self.tubes:
            self.create_subscription(String, f'/tube_grasp/{t}/state',
                                     lambda m, t=t: self._on_weld_state(t, m), 10)
        self.grasp = None

    # ------------------------------------------------------------------ helpers
    def _on_pose(self, tube, msg):
        p, r = msg.pose.position, msg.pose.orientation
        with self._pose_lock:
            self._poses[tube] = (np.array([p.x, p.y, p.z]), np.array([r.x, r.y, r.z, r.w]))

    def tube_pose(self, tube, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._pose_lock:
                if tube in self._poses:
                    return self._poses[tube]
            time.sleep(0.05)
        raise TimeoutError(f'No Gazebo pose for {tube} on /model/{tube}/pose')

    def tool_pose(self, timeout=2.0):
        tf = self.tf_buffer.lookup_transform('world', 'tool_frame', Time(),
                                             timeout=rclpy_duration(timeout))
        t, r = tf.transform.translation, tf.transform.rotation
        return np.array([t.x, t.y, t.z]), np.array([r.x, r.y, r.z, r.w])

    def sleep(self, seconds):
        """Sleep in simulation time (Gazebo may run slower than real time)."""
        clock = self.get_clock()
        end = clock.now().nanoseconds + int(seconds * 1e9)
        while clock.now().nanoseconds < end:
            time.sleep(0.01)

    def _gripper(self, position):
        """Move the fingers. They are cosmetic in sim (the weld holds the tube), so a
        gripper that never reports completion is a warning, not a failure."""
        try:
            self.moveit.gripper(position, self.param('gripper_effort'))
        except TimeoutError:
            self.get_logger().warn(f'Gripper did not report reaching {position:.2f}; continuing')

    def _on_weld_state(self, tube, msg):
        count, _ = self._weld_state[tube]
        self._weld_state[tube] = (count + 1, msg.data)

    def set_weld(self, tube, attached, required=True, timeout=3.0):
        """Attach/detach the simulated grasp (DetachableJoint) and wait for Gazebo to
        confirm. The plugin only reports changes, so a tube that is already in the
        requested state produces no confirmation: pass required=False for that case."""
        pub = (self._attach_pub if attached else self._detach_pub)[tube]
        expected = 'attached' if attached else 'detached'
        deadline = time.monotonic() + 5.0
        while pub.get_subscription_count() == 0:      # bridge not connected yet
            if time.monotonic() > deadline:
                raise InsertionError('grasp', f'no Gazebo bridge for /tube_grasp/{tube}')
            time.sleep(0.05)
        count0, _ = self._weld_state[tube]
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            pub.publish(Empty())
            for _ in range(10):
                count, state = self._weld_state[tube]
                if count > count0 and state == expected:
                    return True
                time.sleep(0.05)
        if required:
            raise InsertionError('grasp', f'Gazebo did not confirm {expected} for {tube}')
        return False

    def _tool_for_pad(self, pad_position, quaternion):
        """tool_frame position that puts the finger-pad centre at ``pad_position``."""
        return np.asarray(pad_position) - geo.rotate(quaternion, [0, 0, self.param('pad_offset')])

    def _tool_for_tube(self, tube_bottom, quaternion):
        """tool_frame position that puts the grasped tube's bottom at ``tube_bottom``."""
        offset = self.grasp.tube_in_tool[0]
        return np.asarray(tube_bottom) - geo.rotate(quaternion, offset)

    # ------------------------------------------------------------------ setup
    def setup(self):
        """Wait for MoveIt, release every tube weld, and build the planning scene."""
        self.moveit.wait_for_servers()
        released = [t for t in self.tubes if self.set_weld(t, False, required=False, timeout=1.0)]
        if released:
            self.get_logger().info(f'Released startup welds: {released}')
            self.sleep(1.0)     # let the tubes settle back into the rack
        self._add_static_scene()
        self.sync_tubes()
        self.get_logger().info(
            f'Ready: {len(self.tubes)} tubes, racks {list(self.truth.racks)}, '
            f'{self.truth.layout.shape[0]}x{self.truth.layout.shape[1]} cells each')

    def _add_static_scene(self):
        m, objects = self.moveit, []
        # Table top slab, 2 mm below the surface so the robot base does not touch it.
        top = self.truth.table_top_z - 0.002
        tx, ty = self.truth.table_xy
        objects.append(m.box('table', [tx, ty, top - 0.025], IDENTITY, [2.0, 1.0, 0.05]))
        for rack, pose in self.truth.racks.items():
            for name, centre, size in self.truth.layout.boxes:
                pos, q = geo.compose(pose, (centre, IDENTITY))
                objects.append(m.box(f'{rack}/{name}', pos, q, size))
        m.apply(objects)

    def sync_tubes(self):
        """Mirror Gazebo tube poses into the MoveIt scene (except a grasped tube)."""
        objects = []
        for tube in self.tubes:
            if self.grasp and self.grasp.tube == tube:
                continue
            pos, q = self.tube_pose(tube)
            centre = pos + geo.rotate(q, [0, 0, TUBE_LENGTH / 2])
            objects.append(self.moveit.cylinder(tube, centre, q, TUBE_LENGTH, TUBE_RADIUS))
        self.moveit.apply(objects)

    # ------------------------------------------------------------------ home start (sim only)
    def nominal_grasp(self):
        return geo.nominal_tube_in_tool(self.param('pad_offset'), self.param('grasp_height'))

    def home_tool_position(self, quaternion):
        """tool_frame position at home, for the nominal grasp."""
        rim = self.table_top_z + self.layout.rim_z      # any rack standing on the table
        bottom = [self.param('home_x'), self.param('home_y'), rim + self.param('home_clearance')]
        return np.asarray(bottom) - geo.rotate(quaternion, self.nominal_grasp()[0])

    def start_holding(self, tube, offset=None):
        """SIM ONLY. Start an insertion episode: arm at home, holding ``tube``.

        Replaces the pick (grasping is outside this module). The tube is placed in
        the gripper at the nominal grasp plus ``offset`` (GraspOffset) and welded.
        The insertion is only told the *nominal* grasp, so ``offset`` is an error
        it cannot see, as with a real grasp.
        """
        if self.grasp:
            raise InsertionError('home', f'already holding {self.grasp.tube}')
        offset = offset or GraspOffset()
        free = self.param('free_velocity')
        q = geo.tool_orientation()
        self.set_weld(tube, False, required=False, timeout=1.0)
        self._gripper(self.param('gripper_open'))
        try:
            self.moveit.move_to_joints(self.home_joints(), free, free)
        except MotionError as error:
            raise InsertionError('home', str(error)) from error
        m = self.moveit.last_free_move
        self.get_logger().info(f"home move [{m['planner']}]: joint travel {m['travel']:.2f} rad "
                               f"(largest {m['largest']:.2f} rad)")
        self._gripper(self.param('gripper_closed'))

        nominal = self.nominal_grasp()
        actual = geo.offset_grasp(nominal, self.param('pad_offset'), offset.dx, offset.dy,
                                  offset.dz, offset.tilt_x, offset.tilt_y)
        pos, q_tube = geo.compose(self.tool_pose(), actual)
        # Teleport + weld. Both take effect on Gazebo's next step, in no guaranteed
        # order: if the weld goes first it fixes the tube where it *was* (seen once:
        # 191 mm off, then the arm swung it into the scene). So check the result and
        # re-place up to 3 times.
        for attempt in range(1, 4):
            # Pause physics so the tube cannot fall between being placed and welded.
            self._gz_pause(True)
            try:
                self._gz_set_pose(tube, pos, q_tube)
                self.sleep_wall(0.2)                 # let the set_pose request land first
                self.set_weld(tube, True)
            finally:
                self._gz_pause(False)
            # Poses only publish while physics runs, hence the short sim-time wait.
            self.sleep(0.3)
            measured = geo.compose(geo.inverse(self.tool_pose()), self.tube_pose(tube))
            error_mm = 1000 * float(np.linalg.norm(measured[0] - actual[0]))
            self.get_logger().info(
                f'Holding {tube}: tube bottom in tool frame {np.round(measured[0] * 1000, 1)} mm '
                f'(nominal {np.round(nominal[0] * 1000, 1)}, commanded {np.round(actual[0] * 1000, 1)})')
            if error_mm <= 2.0:
                break
            self.get_logger().warn(f'SIM grasp attempt {attempt}: held tube is {error_mm:.1f} mm '
                                   'from where it was placed; re-placing it')
            self.set_weld(tube, False, required=False, timeout=1.0)
        else:
            raise InsertionError('home', f'SIM: could not place {tube} in the gripper')
        self.grasp = Grasp(tube, nominal, actual_in_tool=actual)
        # MoveIt gets the tube where the controller *believes* it is (nominal grasp).
        b_pos, b_q = geo.compose(self.tool_pose(), nominal)
        centre = b_pos + geo.rotate(b_q, [0, 0, TUBE_LENGTH / 2])
        self.moveit.apply([self.moveit.cylinder(tube, centre, b_q, TUBE_LENGTH, TUBE_RADIUS)])
        self.moveit.apply(attached=[self.moveit.attach(tube, 'tool_frame', GRIPPER_LINKS)])

    # ------------------------------------------------------------------ perceived scene
    def home_joints(self):
        """The home configuration, fixed for the run (see choose_home). Without
        choose_home: the nearest IK solution to the arm's state at the first call."""
        if getattr(self, '_home_joints', None) is None:
            q = geo.tool_orientation()
            self._home_joints = self.moveit.best_ik(self.home_tool_position(q), q)
        return self._home_joints

    def choose_home(self, cell_tool_poses, min_margin=0.3):
        """Fix the home configuration as the IK solution of the home pose that is
        closest to the arm configurations used above the given cells.

        Solving home "nearest to wherever the arm is" gives a different
        configuration depending on where it comes from (e.g. a camera view), and
        each insertion then has to swing between two configuration branches."""
        q = geo.tool_orientation()
        homes = [h for h in self.moveit.ik_solutions(self.home_tool_position(q), q, attempts=24)
                 if limit_margin(h) >= min_margin]
        cells = [[c for c in self.moveit.ik_solutions(pos, qc, attempts=16) if limit_margin(c) >= min_margin]
                 for pos, qc in cell_tool_poses]
        cells = [c for c in cells if c]
        if not homes or not cells:
            self.get_logger().warn('choose_home: no IK solutions; keeping the default home')
            return self.home_joints()

        def cost(h):            # total joint travel to the nearest solution above each cell
            return sum(min(joint_travel(h, c)[0] for c in sols) for sols in cells)
        self._home_joints = min(homes, key=cost)
        self.get_logger().info(f'home configuration: {len(homes)} candidates, chosen with '
                               f'{cost(self._home_joints) / len(cells):.2f} rad mean travel to '
                               f'{len(cells)} cells')
        return self._home_joints

    def above_cell_tool_pose(self, floor_world, rack_yaw):
        """Tool pose (world) at the approach height above a cell, nominal grasp."""
        q = self.insert_orientation(rack_yaw)
        rim = floor_world[2] + self.layout.rim_z - self.layout.floor_z
        bottom = np.array([floor_world[0], floor_world[1], rim + self.param('approach_height')])
        return bottom - geo.rotate(q, self.nominal_grasp()[0]), q

    def setup_perceived(self):
        """Wait for MoveIt and release startup welds; the planning scene holds only the
        table until racks are perceived (no simulator poses)."""
        self.moveit.wait_for_servers()
        released = [t for t in self.tubes if self.set_weld(t, False, required=False, timeout=1.0)]
        if released:
            self.sleep(1.0)
        self.moveit.apply([self._table_box()])

    def _table_box(self):
        top = self.table_top_z - 0.002
        return self.moveit.box('table', [self.param('table_x'), self.param('table_y'), top - 0.025],
                               IDENTITY, [2.0, 1.0, 0.05])

    def set_perceived_scene(self, racks, occupied=()):
        """Planning scene from perception: ``racks`` maps a name to a rack pose in
        *world*; racks named in ``occupied`` are full of tubes of unknown position,
        so their whole cell area is blocked up to the tube tops."""
        m, objects = self.moveit, [self._table_box()]
        for name, pose in racks.items():
            for box, centre, size in self.layout.boxes:
                pos, q = geo.compose(pose, (centre, IDENTITY))
                objects.append(m.box(f'rack_{name}/{box}', pos, q, size))
            if name in occupied:
                lo = np.min([c - sz / 2 for _, c, sz in self.layout.boxes], axis=0)
                hi = np.max([c + sz / 2 for _, c, sz in self.layout.boxes], axis=0)
                top = self.layout.floor_z + TUBE_LENGTH + 0.01
                centre = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (hi[2] + top) / 2])
                size = [hi[0] - lo[0], hi[1] - lo[1], top - hi[2]]
                pos, q = geo.compose(pose, (centre, IDENTITY))
                objects.append(m.box(f'rack_{name}/tubes', pos, q, size))
        for tube, floor in self.placed:
            objects.append(m.cylinder(f'placed_{tube}', np.asarray(floor) + [0, 0, TUBE_LENGTH / 2],
                                      IDENTITY, TUBE_LENGTH, TUBE_RADIUS))
        m.apply(objects)

    def add_placed(self, tube, floor_world):
        """Remember a tube this node inserted (at its commanded cell) as an obstacle."""
        self.placed.append((tube, np.asarray(floor_world, float)))
        self.moveit.apply([self.moveit.cylinder(f'placed_{tube}',
                                                np.asarray(floor_world) + [0, 0, TUBE_LENGTH / 2],
                                                IDENTITY, TUBE_LENGTH, TUBE_RADIUS)])

    def insert_orientation(self, rack_yaw):
        return geo.tool_orientation(yaw=rack_yaw + math.radians(self.param('insert_yaw_offset_deg')))

    def cell_reachable(self, floor_world, rack_yaw):
        """IK exists both above the cell (approach height) and at full depth."""
        q = self.insert_orientation(rack_yaw)
        tube = self.nominal_grasp()[0]
        rim = floor_world[2] + self.layout.rim_z - self.layout.floor_z
        for bottom_z in (rim + self.param('approach_height'), floor_world[2] + self.param('release_height')):
            tool = np.array([floor_world[0], floor_world[1], bottom_z]) - geo.rotate(q, tube)
            try:
                self.moveit.best_ik(tool, q, attempts=6)
            except MotionError:
                return False
        return True

    # ------------------------------------------------------------------ pick
    def pick(self, tube):
        """Top-down pick of an upright tube from its current Gazebo pose, then lift."""
        if self.grasp:
            raise InsertionError('pick', f'already holding {self.grasp.tube}')
        self.sync_tubes()
        source = self.tube_pose(tube)
        bottom, q_tube = source
        if math.degrees(geo.tilt_angle(q_tube)) > 5.0:
            raise InsertionError('pick', f'{tube} is not upright')
        q = geo.tool_orientation()
        pad = bottom + np.array([0, 0, self.param('grasp_height')])
        lin, free = self.param('linear_velocity'), self.param('free_velocity')
        acc = self.param('linear_acceleration')
        try:
            self._gripper(self.param('gripper_open'))
            self.moveit.move_to_pose(self._tool_for_pad(pad + [0, 0, self.param('pre_grasp_height')], q),
                                     q, OMPL, velocity=free, acceleration=free)
            self.moveit.move_to_pose(self._tool_for_pad(pad, q), q, CARTESIAN, lin, acc)
        except MotionError as error:
            raise InsertionError('pick/approach', str(error)) from error
        self._gripper(self.param('gripper_closed'))
        self.set_weld(tube, True)
        self.sleep(0.3)
        # Record where the tube actually is relative to the tool (the "grasp offset").
        tube_in_tool = geo.compose(geo.inverse(self.tool_pose()), self.tube_pose(tube))
        self.grasp = Grasp(tube, tube_in_tool, source)
        self.moveit.apply(attached=[self.moveit.attach(tube, 'tool_frame', GRIPPER_LINKS)])
        rack = self._nearest_rack(bottom)
        lift_to = self.truth.rim_z_world(rack) + self.param('lift_clearance')
        try:
            self.moveit.move_to_pose(self._tool_for_tube([bottom[0], bottom[1], lift_to], q), q,
                                     CARTESIAN, lin, acc)
        except MotionError as error:
            raise InsertionError('pick/lift', str(error)) from error

    def _nearest_rack(self, point):
        return min(self.truth.racks, key=lambda r: np.linalg.norm(self.truth.racks[r][0][:2] - point[:2]))

    # ------------------------------------------------------------------ insert
    def insert(self, goal_floor, noise=InsertionNoise(), rack_yaw=None, release_height=None):
        """Insert the grasped tube so its bottom lands at ``goal_floor`` (world xyz of
        the cell centre on the floor). ``noise`` perturbs the commanded pose.
        ``rack_yaw`` (world) turns the gripper to face the rack's diagonals; None
        keeps the default top-down orientation. ``release_height`` (tube bottom above
        the floor at release) defaults to the ``release_height`` parameter."""
        if not self.grasp:
            raise InsertionError('insert', 'no tube grasped')
        goal_floor = np.asarray(goal_floor, dtype=float)
        rim = goal_floor[2] + self.layout.rim_z - self.layout.floor_z     # rack model
        yaw = 0.0 if rack_yaw is None else rack_yaw + math.radians(self.param('insert_yaw_offset_deg'))
        q = geo.tool_orientation(yaw=yaw, tilt_x=noise.tilt_x, tilt_y=noise.tilt_y)
        xy = goal_floor[:2] + [noise.dx, noise.dy]
        lin, free, slow = (self.param('linear_velocity'), self.param('free_velocity'),
                           self.param('insert_velocity'))
        times, start = {}, time.monotonic()

        acc = self.param('linear_acceleration')

        def step(phase, bottom_z, planner, velocity, avoid_collisions=True):
            t0 = time.monotonic()
            target = self._tool_for_tube([*xy, bottom_z], q)
            try:
                if planner is CARTESIAN:
                    self.moveit.move_linear(target, q, velocity, acc, avoid_collisions=avoid_collisions)
                else:
                    self.moveit.move_to_pose(target, q, planner, velocity, velocity)
            except MotionError as error:
                raise InsertionError(phase, str(error)) from error
            times[phase] = time.monotonic() - t0

        step('above', rim + self.param('approach_height'), OMPL, free)
        step('pre_insert', rim + self.param('pre_insert_height'), CARTESIAN, lin)
        # Open loop: the tube may legitimately touch the rack walls on the way down,
        # so the descent is executed without collision checking.
        self._forget_tube(self.grasp.tube)
        if release_height is None:
            release_height = self.param('release_height')
        step('insert', goal_floor[2] + release_height, CARTESIAN, slow, avoid_collisions=False)
        self.release()
        try:
            self.retreat()
        except MotionError as error:
            self.get_logger().warn(f'Retreat failed: {error}')
        times['total'] = time.monotonic() - start
        return times

    def release(self, confirm=True):
        """Open the fingers and drop the weld. ``confirm=False`` for best-effort recovery
        (the weld may already be gone, in which case Gazebo sends no confirmation)."""
        tube = self.grasp.tube if self.grasp else None
        self._gripper(self.param('gripper_release'))
        if tube:
            self.set_weld(tube, False, required=confirm)
            self._forget_tube(tube)
        self.grasp = None

    def retreat(self, height=None):
        """Straight up from the current tool pose."""
        pos, q = self.tool_pose()
        pos = pos + [0, 0, self.param('retreat_height') if height is None else height]
        self.moveit.move_to_pose(pos, q, CARTESIAN, self.param('linear_velocity'),
                                 self.param('linear_acceleration'), orientation_tolerance=0.05)

    def _forget_tube(self, tube):
        """Remove a tube from MoveIt (attached or not). Two calls: a detach re-adds the
        object to the world, so it must be processed before the world removal."""
        self.moveit.apply(attached=[self.moveit.detach(tube, 'tool_frame')], check=False)
        self.moveit.apply(world_objects=[self.moveit.remove(tube)], check=False)

    def reachable_cells(self, rack):
        """Cells whose approach (lifted tube above the rim) and full-depth poses both
        have IK solutions for a top-down grasp. The Gen3 Lite's top-down reach shrinks
        with height, so far rack columns can be unreachable."""
        q = geo.tool_orientation()
        rim = self.truth.rim_z_world(rack)
        offset = np.array([0, 0, self.param('grasp_height')])   # tube bottom -> pad
        cells = []
        for row, col in self.truth.layout.cells():
            floor = self.truth.cell_floor_world(rack, row, col)
            ok = True
            for bottom_z in (rim + self.param('approach_height'), floor[2] + self.param('release_height')):
                pad = np.array([floor[0], floor[1], bottom_z]) + offset
                try:
                    self.moveit.best_ik(self._tool_for_pad(pad, q), q, attempts=6)
                except MotionError:
                    ok = False
                    break
            if ok:
                cells.append((row, col))
        return cells

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, tube, rack, goal_floor):
        """Classify where the released tube ended up."""
        self.sleep(self.param('settle_time'))
        pos, q = self.tube_pose(tube)
        tilt = math.degrees(geo.tilt_angle(q))
        row, col, offset = self.truth.locate_cell(rack, pos)
        floor = self.truth.cell_floor_world(rack, row, col)
        height = pos[2] - floor[2]
        xy_err = float(np.linalg.norm(pos[:2] - np.asarray(goal_floor)[:2]))
        goal_cell = self.truth.locate_cell(rack, goal_floor)[:2]
        in_cell = (row, col) == goal_cell and float(np.linalg.norm(offset)) < self.param('success_xy_tolerance')
        if pos[2] < self.truth.table_top_z - 0.05 or tilt > 60:
            outcome = 'dropped'
        elif in_cell and height < self.param('success_height_tolerance') and tilt < self.param('success_tilt_deg'):
            outcome = 'success'
        elif in_cell or (row, col) == goal_cell:
            outcome = 'jammed'          # in the right cell but not seated / tilted
        else:
            outcome = 'missed'
        return InsertionResult(outcome == 'success', outcome, np.asarray(goal_floor), (pos, q),
                               (row, col), xy_err, height, tilt)

    # ------------------------------------------------------------------ reset (sim only)
    def teleport_tube(self, tube, position, quaternion=IDENTITY):
        """Put a (released) tube back at a pose using Gazebo's set_pose service."""
        if self.grasp and self.grasp.tube == tube:
            raise InsertionError('reset', f'{tube} is still grasped')
        self.set_weld(tube, False, required=False, timeout=1.0)
        self._gz_set_pose(tube, position, quaternion)
        self.sleep(0.5)

    def _gz_service(self, service, reqtype, request):
        world = self.param('world_name')
        out = subprocess.run(['gz', 'service', '-s', f'/world/{world}/{service}',
                              '--reqtype', reqtype, '--reptype', 'gz.msgs.Boolean',
                              '--timeout', '3000', '--req', request],
                             capture_output=True, text=True, timeout=10)
        if 'true' not in out.stdout:
            raise InsertionError('sim', f'gz {service} failed: {out.stdout.strip()} {out.stderr.strip()}')

    def _gz_set_pose(self, model, position, quaternion):
        x, y, z = (float(v) for v in position)
        qx, qy, qz, qw = (float(v) for v in quaternion)
        self._gz_service('set_pose', 'gz.msgs.Pose',
                         f'name: "{model}", position: {{x: {x}, y: {y}, z: {z}}}, '
                         f'orientation: {{x: {qx}, y: {qy}, z: {qz}, w: {qw}}}')

    @staticmethod
    def sleep_wall(seconds):
        """Wall-clock sleep (sim time does not advance while Gazebo is paused)."""
        time.sleep(seconds)

    def _gz_pause(self, pause):
        self._gz_service('control', 'gz.msgs.WorldControl', f'pause: {str(pause).lower()}')


def rclpy_duration(seconds):
    from rclpy.duration import Duration
    return Duration(seconds=seconds)
