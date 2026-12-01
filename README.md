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
Scripts are in `scripts/` (details in `scripts/README.md`). Tested on Bot 3 (Kinova Gen3 Lite, wrist
RealSense D405 on USB 3, 1280x720).

### 1. Once per machine

Build the workspace as above (rosdep also installs `realsense2_camera` and `rqt_image_view`), then:

```bash
cd ~/<your_ws>/src/vision_guided_tube_sorting/scripts      # every script runs from here
source /opt/ros/jazzy/setup.bash && source ~/<your_ws>/install/setup.bash
```

Network: your PC on the arm's subnet (arm default `192.168.1.10`, else `robot_ip:=...` on the launch).

### 2. Once per bot: the camera calibration

Each arm has its own hand-eye file in `kinova_gen3_lite_bringup/config/hand_eye_setups/`
(`bot2.yaml`, `bot3.yaml`). For a bot without one, calibrate it (moves the arm, asks first):

```bash
python3 auto_hand_eye.py --bot bot4
```

Check it with the stack running: `ros2 run tf2_ros tf2_echo tool_frame camera_color_optical_frame`
(Bot 3: translation about (-0.008, -0.050, -0.091) m).

### 3. Every session

```bash
# terminal 1: arm driver, MoveIt + RViz, camera, the bot's calibration, the saved rack pose
ros2 launch kinova_gen3_lite_bringup stack.launch.py bot:=bot3

# terminal 2, ONLY when the rack was placed somewhere new: jog the arm until the camera sees the
# rack's ArUco marker (DICT_4X4_50, id 1 by default), then (no motion):
python3 locate_rack.py                               # marker id 1
python3 locate_rack.py --marker-id 0 --plate-z 0.0284  # marker id 0: plate height pinned (0.0284 = Bot 3 on its mount)
#   -> saves kinova_gen3_lite_bringup/config/rack_poses/<bot>.yaml; RViz updates within ~1 s;
#      then checks the first two rows can be reached (~35 s)

# arm home, gripper unchanged; put the tube in the gripper and close it (see below)
python3 pregrasp_check.py home --keep-gripper

# one insertion (~1.5 min): opens a live view of the servo, closes it at the end, ends at home
python3 insert_tube.py --cell r0c0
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
