# tube_insertion_baseline

Open-loop MoveIt baseline for inserting a grasped test tube into a rack cell in
Gazebo. It is the reference that the residual RL policy (Track B) has to beat.

## What it does

```
HOME    (sim only) arm at an elevated home, tube placed in the gripper at the
        nominal grasp + an optional, unknown-to-the-insertion GraspOffset, welded
INSERT  OMPL above goal cell → straight down to 1 cm above rim
        → slow straight descent (no collision checking) → release → straight up
```

Grasping is outside this module, so an episode starts from `start_holding()`
rather than a pick. The insertion aims with the **nominal** grasp
(`geometry.nominal_tube_in_tool`: pads 112 mm above the tube bottom, tube straight
down); the `GraspOffset` is the real grasp error it cannot see. (`pick()` still
exists and is used by the trials harness until that is reworked.)

* **Grasp**: Gazebo `DetachableJoint` (see
  `kinova_gen3_lite_description/urdf/tube_grasp.xacro`). Closing welds the tube to
  the gripper at its current relative pose; opening removes the weld. The fingers
  are cosmetic and stop at 0.45, clear of the tube (see "Sim notes").
* **Tube poses**: Gazebo ground truth on `/model/<tube>/pose`, standing in for the
  ArUco/barcode perception of the full pipeline.
* **Goal**: the world position of a cell's floor centre, the same thing the state
  machine hands over. `TubeInsertion.insert(goal_floor, noise)` is the entry point.

## Run

```bash
# terminal 1: sim + MoveIt (add rviz:=false to save resources)
ros2 launch kinova_gen3_lite_bringup sim_moveit.launch.py

# terminal 2: start at home holding a tube, then insert it
ros2 run tube_insertion_baseline insert_demo --tube test_tube_3 --row 1 --col 2
# ... with a grasp error the insertion does not know about (tool frame)
ros2 run tube_insertion_baseline insert_demo --row 0 --col 1 --grasp-dy-mm 3 --grasp-tilt-x-deg 1

# repeated trials with commanded-pose noise; writes a CSV and prints a summary
ros2 run tube_insertion_baseline insert_trials --tube test_tube_3 --trials 9 \
    --sigma-xy 0.002 --sigma-tilt-deg 1 --seed 1 --output trials.csv
```

`insert_trials` resets the tube to its source slot before every trial (Gazebo
`set_pose`), cycles through the destination rack cells the arm can reach, and
classifies each outcome:

| outcome   | meaning                                                            |
|-----------|--------------------------------------------------------------------|
| `success` | tube in the goal cell, < 6 mm off-centre, seated (< 15 mm), < 10° tilt |
| `jammed`  | in the goal cell but not seated or tilted                          |
| `missed`  | ended up in another cell or on the rack                            |
| `dropped` | fell off the rack / toppled                                        |
| `…@phase` | a motion failed in that phase; the tube was then released          |

Noise (`--sigma-xy`, `--sigma-tilt-deg`) is added to the **commanded** insertion pose:
it models perception and grasp error that an open-loop controller cannot see.

## Perception-driven sorting (random rack, ArUco)

```bash
# Network: another host on the LAN runs ROS 2 on domain 0 and leaks /clock and /tf.
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST GZ_IP=127.0.0.1   # put in ~/.bashrc
ros2 daemon stop

# terminal 1: destination rack at the default fixed spot (0.31, -0.13, 0 deg in base_link)
ros2 launch tube_insertion_baseline rack_sim.launch.py
#   another spot:   rack_sim.launch.py rack_pose:=0.30,-0.12,10      (x, y, yaw_deg)
#   random spot:    random_rack_sim.launch.py seed:=7
# terminal 2: scan the markers, build slot memory, insert every tube, score
ros2 run tube_insertion_baseline sort_tubes --output sort.csv
```

The launch checks the pose against the reach / overlap rules and writes the scene to
`~/.ros/tube_insertion/latest_scene.yaml`. The rack is still found by its marker:
the pose is used only to spawn it and to score.
`sort_tubes` locates both racks with the wrist camera (`perception.py`, `aruco.py`),
lists the reachable cells of the destination rack far-first (`slots.py`, routing in
`config/slot_routing.yaml`) and inserts the tubes one by one. The scene file is
read only for simulator stand-ins (which tube is in the gripper, its barcode) and
for scoring. When a neighbouring cell is already filled the tube is released 65 mm
above the floor (inside the cell mouth) so the fingers stay above the neighbours.
Pseudocode of the whole pipeline: `docs/pseudocode.md` (LaTeX: `docs/pseudocode.tex`).

## Workspace limits (important)

With the gripper pointing straight down, the Gen3 Lite's reach shrinks with height
(IK scan at y = 0.08 m): about x ≤ 0.50 m at insertion depth and x ≤ 0.46 m with the
tube lifted clear of the rim. The racks therefore sit at x = 0.34 m
(`tabletop_objects.yaml`): an IK scan found every cell of both racks reachable at
approach height and full depth for rack centres x = 0.30–0.36 m (fails from 0.38).

## Sim notes (things that cost time to find)

* The DetachableJoint welds every tube as soon as it spawns; `gazebo.launch.py`
  publishes a detach for each tube 2 s after spawning, and the node waits for
  Gazebo's `attached`/`detached` confirmation on `/tube_grasp/<tube>/state`.
* Models spawned while `gz_ros2_control` is still starting up inside the server
  exist in physics but are often never sent to the Gazebo GUI (missing from its
  entity tree and 3D view). `gazebo.launch.py` therefore spawns the racks and tubes
  only after the last controller (gripper) is active.
* Fingers within Bullet's ~4 mm contact margin of a welded tube slow the sim down
  massively (RTF 0.1 at 0.57, 0.5 at 0.50, 1.0 at 0.45). Fingers physically touch a
  25 mm tube at ~0.60 and then the gripper action never completes.
* Straight-line moves use `/compute_cartesian_path` + `/execute_trajectory`. Pilz LIN
  rejected them as joint-acceleration violations (KDL IK jitter), even at 2 % scaling.
* OMPL moves go to a joint goal chosen from 12 IK seeds (largest margin to joint
  limits). Plain pose goals produced configurations near joint limits that left no
  room for the following straight-line move.
* The KDL IK timeout was raised from 5 ms to 50 ms (`moveit.launch.py`), and the
  trajectory controller now has per-joint goal tolerances (`ros2_controllers.yaml`)
  so a blocked arm is reported as a failure instead of "Goal reached".
