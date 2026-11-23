# Place testtube - Kinova Gen3 Lite

Find the 3x3-dot square on the rack, locate the rack holes, and place a held tube with contact detection.
Split out of `rbe_vbm_test` (shared helpers / config / launch files copied from there).

## Run (all from this folder)
    cd ~/Jazzy_ws/src/vision_guided_tube_sorting/place_testtube
    ros2 launch launch/bringup_robot.launch.py go_home:=false   # Terminal 1: robot + MoveIt + hand-eye TF
                                                                # (without go_home:=false the arm moves home by itself ~8 s after launch)
    ros2 launch launch/bringup_camera.launch.py     # Terminal 2: RealSense

## Core files
Run in this order, each from this folder, with the robot and camera launched:

    # 1. Close the gripper on the tube (0.0 = open, 0.85 = closed)
    ros2 action send_goal /gen3_lite_2f_gripper_controller/gripper_cmd control_msgs/action/GripperCommand "{command: {position: 0.85, max_effort: 100.0}}"

    # 2. Move to a start point above the rack (x y z of end_effector_link in base_link, metres)
    #    Keep z high with a tube held: z 0.1 drives the tube ~12 cm into the table.
    python3 go_to.py 0.329 -0.017 0.391

    # 3. Find the 3x3-dot square and centre the camera over it
    python3 square_to_go.py

    # 4. After square_to_go shows DONE: number every rack hole
    python3 rack_holes.py

    # 5. Watch every arm motion for contact (separate terminal)
    python3 contact_monitor.py

## Demo: contact stop
Shows that the arm stops by itself when the held tube touches something. Uses `contact_test.py`: one command,
always slow (5 %) and straight down, it measures the surface with the camera first, and returns to its start
pose afterwards. (`contact_monitor.py` uses the same detection but watches whatever motion you command.)

**Before the demo**
- Robot and camera launched (see Run above), tube closed in the gripper (core step 1).
- A **soft** target under the gripper, e.g. a cardboard box. Not the rack or the bare table with a glass tube.
- `square_to_go.py` closed (only one arm script at a time; contact_test refuses to start otherwise).
- Hand on the e-stop.

**Run** (from this folder)

    # 1. Gripper ~10 cm above the box (here: home height; change x y to be over your box)
    python3 go_to.py 0.329 -0.017 0.391 --straight

    # 2. Check first, the arm does NOT move: prints the measured surface and the planned descent
    python3 contact_test.py --dry-run

    # 3. Do it: slow descent until the tube touches, stop, back off 5 mm, return to the start pose
    python3 contact_test.py

**What the audience sees**
- The arm goes down slowly, the tube touches the box, the arm stops at once and lifts 5 mm.
- Terminal: a red `[CONTACT] ... UPWARD force on the tube ~4 N (limit 3.0 N ...)` line, then it returns up.
- A trace is saved to `~/.ros/contact_test_*.npy`.

**If nothing touches**: the finger tips stop 1 cm above the measured surface and it says no contact
(the tube was shorter than expected or the box was not under it).

**Optional second demo: the monitor guards any move** (Terminal A: `python3 contact_monitor.py`)

    python3 go_to.py 0.329 -0.017 0.30 --straight                   # ~4 cm above the box
    python3 go_to.py 0.329 -0.017 0.255 --straight --speed 0.05     # onto the box: monitor stops it

`go_to` then prints "Motion failed, error -7": that is the monitor cancelling the move. Do not go lower than
needed: the target decides how hard the tube hits if anything fails.

**How it works (for questions)**
- No force sensor: each joint motor's current gives its torque (`/joint_states` effort, 1 kHz).
- Torque changes since the move started -> force at the tube via the arm's Jacobian (URDF geometry).
- Only the UPWARD force counts (a surface below can only push the tube up); stop above 3 N held 60 ms.
- Measured: stop 0.1-0.35 s after first touch, tube ~4 mm past first touch at 5 % speed.
- Not covered: the first ~0.5 s of a move (motor friction jolts), purely sideways pushes.

## Scripts
| Script | What it does |
|---|---|
| `go_to.py` | Send the gripper to an x y z point (MoveIt) |
| `click_to_go.py` | Click in the camera image -> gripper moves above that point |
| `square_to_go.py` | Find the dotted square and centre the camera over it (closed loop) |
| `rack_holes.py` | After square_to_go shows DONE: number every rack hole |
| `contact_test.py` | Go down slowly until the held tube touches; stop, back off 5 mm |
| `contact_monitor.py` | Stand-alone contact watcher for every arm motion |
| `tools/reach_map.py` | Map where the arm can reach (MoveIt IK, arm does not move) |

## helpers/
- `contact_guard.py`, `arm_kinematics.py` - joint torques -> tip force -> stop
- `square_marker.py`, `rack_grid.py` - square detection and rack hole grid
- `robot_motion.py` (with `abort_check`), `geometry.py`, `go_home.py` - copied from rbe_vbm_test

## config/views.yaml
Robot IP, hand-eye calibration (grasp_hw7 values), home pose, reach box.
