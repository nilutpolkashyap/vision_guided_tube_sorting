# Place testtube - Kinova Gen3 Lite

Find the 3x3-dot square on the rack, locate the rack holes, and place a held tube with contact detection.
Split out of `rbe_vbm_test` (shared helpers / config / launch files copied from there).

## Run (all from this folder)
    cd ~/Jazzy_ws/src/place_testtube
    ros2 launch launch/bringup_robot.launch.py      # Terminal 1: robot + MoveIt + hand-eye TF (config/views.yaml)
    ros2 launch launch/bringup_camera.launch.py     # Terminal 2: RealSense

## Core files
Run in this order, each from this folder, with the robot and camera launched:

    # 1. Close the gripper on the tube (0.0 = open, 0.85 = closed)
    ros2 action send_goal /gen3_lite_2f_gripper_controller/gripper_cmd control_msgs/action/GripperCommand "{command: {position: 0.85, max_effort: 100.0}}"

    # 2. Move to a start point above the rack (x y z of end_effector_link in base_link, metres)
    python3 go_to.py 0.329 -0.017 0.1

    # 3. Find the 3x3-dot square and centre the camera over it
    python3 square_to_go.py

    # 4. After square_to_go shows DONE: number every rack hole
    python3 rack_holes.py

    # 5. Watch every arm motion for contact (separate terminal)
    python3 contact_monitor.py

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
