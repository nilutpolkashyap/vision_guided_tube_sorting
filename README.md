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

## MuJoCo simulation (RL)

A ROS-free MuJoCo version of the same scene, with a Gymnasium environment for RL, is in
[`mujoco_sim/`](mujoco_sim/README.md).
