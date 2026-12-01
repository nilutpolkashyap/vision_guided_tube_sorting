# vision_guided_tube_sorting

## Setup and build

Install the workspace tools:

```bash
sudo apt update
sudo apt install python3-rosdep python3-vcstool python3-colcon-common-extensions
```



Run the following commands from the workspace root 

```bash
source /opt/ros/jazzy/setup.bash

# Import this project's source dependencies.
vcs import src --skip-existing --input src/vision_guided_tube_sorting/dependencies.repos

# Import Kortex's own source dependencies.
vcs import src --skip-existing --input src/ros2_kortex/ros2_kortex.jazzy.repos
vcs import src --skip-existing --input src/ros2_kortex/ros2_kortex-not-released.jazzy.repos

# Import Kinova Gazebo simulation dependencies.
vcs import src --skip-existing --input src/ros2_kortex/simulation.jazzy.repos

rosdep update
rosdep install --from-paths src --ignore-src --rosdistro jazzy -r -y

colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

To launch Gazebo simulation with Moveit2 

```bash
ros2 launch kinova_gen3_lite_bringup sim_moveit.launch.py
```

## Real robot: tube insertion with visual servoing

One tube, already gripped, into one rack cell: plan from the saved rack pose, move over the cell,
visual servo (IBVS) on the next row's cell opening at 90 / 40 / 10 mm above the rim, release, go home.
Scripts are in `scripts/` (details in `scripts/README.md`); all commands below run from the project root
(`vision_guided_tube_sorting/`); paths are relative to it. Tested on Bot 3 (Kinova Gen3 Lite, wrist
RealSense D405 on USB 3, 1280x720).

### 1. Once per machine

Build the workspace as above (rosdep also installs `realsense2_camera` and `rqt_image_view`), then:

```bash
cd ~/<your_ws>/src/vision_guided_tube_sorting     # the project root: every command below runs from here
source /opt/ros/jazzy/setup.bash && source ~/<your_ws>/install/setup.bash
```

Network: your PC on the arm's subnet (arm default `192.168.1.10`, else `robot_ip:=...` on the launch).

### 2. Once per bot: the camera calibration

Each arm has its own hand-eye file in `kinova_gen3_lite_bringup/config/hand_eye_setups/`
(`bot2.yaml`, `bot3.yaml`). The launch uses Bot 3's by default; name another with `bot:=bot2`. For a bot without one, calibrate it (moves the arm, asks first):

```bash
python3 scripts/auto_hand_eye.py --bot bot4
```

Check it with the stack running: `ros2 run tf2_ros tf2_echo tool_frame camera_color_optical_frame`
(Bot 3: translation about (-0.008, -0.050, -0.091) m).

### 3. Every session

> **Rack position:** the repo includes Bot 3's rack pose as measured on 2026-11-30
> (`kinova_gen3_lite_bringup/config/rack_poses/bot3.yaml`), so the launch shows the rack in RViz and MoveIt
> and `insert_tube.py` works straight away **if the rack is still where it was**. If the rack (or the
> arm's mount) has been moved, re-run `python3 scripts/locate_rack.py` (below) before inserting. A wrong
> rack pose shows up as the rack model in RViz not matching the camera view, or as the servo stopping
> with "total correction would exceed 30 mm".

```bash
# terminal 1: arm driver, MoveIt + RViz, camera, the bot's calibration, the saved rack pose
ros2 launch kinova_gen3_lite_bringup stack.launch.py          # Bot 3 by default (bot:=bot2 for another arm)

# terminal 2, ONLY when the rack was placed somewhere new: jog the arm until the camera sees the
# rack's ArUco marker (DICT_4X4_50, id 1 by default), then (no motion):
python3 scripts/locate_rack.py                               # marker id 1
python3 scripts/locate_rack.py --marker-id 0 --plate-z 0.0284  # marker id 0: plate height pinned (0.0284 = Bot 3 on its mount)
#   -> saves kinova_gen3_lite_bringup/config/rack_poses/<bot>.yaml; RViz updates within ~1 s;
#      then checks the first two rows can be reached (~35 s)

# arm home, gripper unchanged; put the tube in the gripper and close it (see below)
python3 scripts/pregrasp_check.py home --keep-gripper

# one insertion (~1.5 min): opens a live view of the servo, closes it at the end, ends at home
python3 scripts/insert_tube.py --cell r0c0
```

Cells: `r0` is the row nearest the robot, `c0..c2` across it; fill r0c0, r0c1, r0c2, r1c0, ...
Useful options: `--no-release` (stop over the hole, fingers closed), `--release-to 0.5` (open only part
way when the neighbouring cells hold tubes), `--no-home`, `--approach-raise-mm 35`, `--tol-mm 2`.
Speeds are 10 %; the script stops without releasing if the servo loses the square or does not converge.

Gripper by hand (0.01 = open, 0.85 = closed):

```bash
ros2 action send_goal /gen3_lite_2f_gripper_controller/gripper_cmd control_msgs/action/GripperCommand \
  "{command: {position: 0.80, max_effort: 10.0}}"
```

### How it works

#### Data flow

```
stack.launch.py ──► arm driver + MoveIt + RViz, D405 camera, hand-eye TF (kinova_gen3_lite_bringup/config/hand_eye_setups/bot3.yaml)
      │            writes kinova_gen3_lite_bringup/config/session.yaml
      └──(10 s)──► scripts/rack_aruco_viz.py --fixed saved
                        reads  kinova_gen3_lite_bringup/config/rack_poses/bot3.yaml ──► TF base_link->rack, RViz rack, MoveIt collision box
                        ▲      (re-read automatically when the file changes)
scripts/locate_rack.py ─┘ writes it: ArUco marker -> rack pose        (only when the rack is moved)

scripts/insert_tube.py --cell rXcY      (reads TF base_link->rack, the camera, MoveIt)
      ├─ pregrasp_check.plan / go          where to go over the cell, and the free move there
      ├─ ibvs_reference.lower_to / run      straight-down stages + visual servo on the reference square
      │     ├─ square_feature.match_grid       finds the square in the image
      │     └─ ibvs_preinsert.Frames           camera frames (+ watchdog that restarts a stalled stream)
      ├─ servo_view.ServoView              live picture on /ibvs/image (rqt_image_view opens / closes with it)
      └─ gripper open, lift, home
```

All geometry lives in TF: `base_link -> ... -> tool_frame` (the arm), `end_effector_link -> camera_link`
(the hand-eye calibration, from the launch), `base_link -> rack` (the saved rack pose). The CAD of the
rack (`test_tube_assembly/`) gives every cell's position in the `rack` frame (`scripts/rack_layout.py`).

#### The launch: `kinova_gen3_lite_bringup/launch/stack.launch.py`

| Starts | What for |
|---|---|
| `kinova_gen3_lite_moveit_config/robot.launch.py` | Kortex driver (`robot_ip`, default 192.168.1.10), controllers (arm trajectory + `gen3_lite_2f_gripper_controller`), MoveIt `move_group`, RViz (`launch_rviz:=false` to skip) |
| `realsense2_camera/rs_launch.py` | D405 colour + depth at the bot's `camera_profile` (1280x720, 30 Hz, USB 3), depth aligned to colour |
| `static_transform_publisher` (hand-eye) | `end_effector_link -> camera_link` from `kinova_gen3_lite_bringup/config/hand_eye_setups/<bot>.yaml` (`bot:=bot3` default) |
| `scripts/rack_aruco_viz.py --fixed saved` (after 10 s, once MoveIt is up) | publishes the saved rack pose as TF `rack`, the rack model in RViz (`/rack_geometry`) and a collision object in MoveIt. `rack:=aruco` instead tracks the marker live, `rack:=none` starts nothing |
| writes `kinova_gen3_lite_bringup/config/session.yaml` | the scripts read which bot / calibration / camera profile is running (`scripts/session.py`) |

#### Step 1 (only when the rack moved): `scripts/locate_rack.py`

1. Reads 15 camera frames and detects the rack's ArUco marker (`DICT_4X4_50`) in each.
2. Turns each detection into the rack's pose in `base_link` (camera pose from TF + the marker's known
   offset to the rack's top plate). The table is flat (`table_flat: true` in the bot file), so only x,
   y and yaw come from the marker; the plate height comes from the marker's offset or `--plate-z`.
3. Refuses to save if the 15 poses disagree (> 2 mm, > 1 deg) or the marker reprojects badly.
4. Saves the average to `kinova_gen3_lite_bringup/config/rack_poses/<bot>.yaml` (previous one kept as `.prev_<date>.yaml`).
   `rack_aruco_viz.py` notices the new file within a second: RViz and MoveIt move the rack.
5. Checks that MoveIt finds an arm solution over each cell of the first two rows (no motion).

#### Step 2 (per tube): `scripts/insert_tube.py --cell rXcY`

Start: arm at home, tube held in the gripper (finger pads ~112 mm above the tube bottom).

1. **Plan** (`pregrasp_check.plan`): from the rack TF and the CAD, the pose of `tool_frame` with the tube
   bottom 90 mm above the cell's rim, gripper pointing straight down. The fingers close along the rack's
   short side; of the two possible gripper yaws, it picks the one that keeps the **reference cell** (next
   row, same column, still empty) in the camera's view. Checked reachable with IK. Saved to
   `scripts/pregrasp_plan.json`.
2. **Go** (`pregrasp_check.go`): free MoveIt move (10 % speed, collision-checked against the table and the
   rack) to 35 mm above that pose (`--approach-raise-mm`).
3. **Servo in stages** (`ibvs_reference`), at tube bottom 90, 40 and 10 mm above the rim (`--heights`):
   - `lower_to`: straight down to the stage height, gripper kept level.
   - `run`: image-based visual servoing (IBVS) on the reference cell's square opening:
     - **target image s\***: where the 4 corners of the reference square must appear when the tool is
       exactly over the target cell, computed from the plan + the hand-eye calibration + the camera
       intrinsics.
     - **measurement s**: `square_feature.match_grid` slides a template of the expected bar/opening
       pattern (the reference cell and its neighbours) over the image near the predicted position,
       ±25 px and ±3 deg, and returns the 4 corners (median of 3 frames).
     - **control**: the corner error goes through the point-feature interaction matrix
       (`u = -gain * pinv(J) e`, gain 0.7) to a camera motion in x, y and yaw only; height stays the
       stage's, the gripper stays vertical. Each step is capped (10 mm, 2 deg) and executed as a short
       straight MoveIt move.
     - **stop**: RMS corner error under 2 mm at the plate (`--stage-tol-mm`, `--tol-mm`) -> next stage.
       **Abort** (tube not released): square lost twice, error growing twice, more than 30 mm from the
       plan (wrong cell?), or no convergence within 6 steps.
4. **Release**: open the gripper at 10 mm above the rim; the tube drops into the cell
   (`--release-to 0.5` opens only part way when the neighbouring cells hold tubes).
5. **Lift** straight up (the open fingers clear the tube), then **home** with the fingers open.

The live view (`/ibvs/image`, opened in `rqt_image_view`): green = target square s\*, cyan = measured,
orange = predicted from the rack pose alone, red arrows = remaining error, error plot bottom right.
The difference between green and orange at the end (~6 mm on Bot 3) is what vision corrected.

#### Other files used

| File | Role |
|---|---|
| `scripts/pregrasp_check.py` | plan / go / home steps, shared constants (grasp height, speeds, gripper values); also usable step by step: `python3 scripts/pregrasp_check.py plan --cell r0c0`, `go`, `home --keep-gripper` |
| `scripts/ibvs_reference.py` | the servo; also standalone: `python3 scripts/ibvs_reference.py detect` (measure only, no motion) |
| `scripts/ibvs_preinsert.py` | `Frames`: camera subscription (reliable), latest frames after a time, watchdog that restarts the colour stream after 4 s without images |
| `scripts/rack_layout.py` | cell naming (`r0c0`...), positions from the CAD, fill order, gripper-yaw choice |
| `scripts/session.py` | reads `session.yaml`, reads / writes the saved rack pose |
| `kinova_gen3_lite_bringup/config/hand_eye_setups/<bot>.yaml` | per arm: camera calibration, camera profile, `table_flat` |
| `kinova_gen3_lite_bringup/config/rack_poses/<bot>.yaml` | per arm: the saved rack pose (Bot 3's is committed: the rack's position on 2026-11-30) |

### Troubleshooting

- **Only one launch at a time.** Do not run `grasp_hw7.launch.py` alongside: it publishes another
  camera calibration and a second camera driver. After stopping a launch, check nothing is left
  (`ps -ef | grep -E "realsense2_camera_node|static_transform_publisher|robot_state_publisher"`).
- **`START_STATE_INVALID` / every plan fails:** a joint is outside MoveIt's limits (e.g. joint 3 beyond
  +-2.61 rad after jogging with the joystick or web app). Jog it back inside, then plan again.
  Gripper plans fail the same way when the finger reads just below 0: send it to 0.01 (above).
- **`no TF base_link -> rack`:** the stack is not running, or was started with `rack:=none`.
- **Camera stops publishing:** the scripts restart the colour stream by themselves after 4 s.
- **Servo does not find the square:** look at the live view (`rqt_image_view /ibvs/image`): green =
  where the square should be, orange = the prediction, cyan = what was measured. Debug images are in
  `scripts/ibvs_debug/`.
