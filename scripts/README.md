# Real-robot scripts (Kinova Gen3 Lite + wrist RealSense D405)

Standalone Python scripts, run inside the ROS 2 Jazzy environment with the workspace sourced
(`source /opt/ros/jazzy/setup.bash && source install/setup.bash`).

| Script | What it does |
|---|---|
| `hole_finder.py` | Finds the empty rack cells in the RGB-D feed: table segmented out by wood colour, CAD rack fitted onto the rack's top plane, each cell classified empty / occupied. Starts the RealSense driver itself if no camera is publishing. `--snapshot file.npz` runs offline. |
| `rack_aruco_viz.py` | Locates the rack from the ArUco marker on its end face (`DICT_4X4_50`, id 1) and shows the CAD rack in RViz: TF `base_link -> rack`, MarkerArray `/rack_geometry`, MoveIt collision object `rack`. |
| `pregrasp_check.py` | Moves the arm above a rack cell, one step per call: `view`, `plan [--cell r0c1]` (no motion), `home`, `go`. The plan picks the gripper yaw (fingers along the short side) that keeps the reference cell in view. Needs `rack_aruco_viz.py` running. |
| `ibvs_preinsert.py` | Closed-loop correction of the pre-insertion pose: measures the hole top-down (depth pit + RGB) and runs look-and-move IBVS toward where the hole must appear when the tool is exactly above it. `detect` (no motion), `servo`. |
| `auto_hand_eye.py` | Standalone hand-eye calibration: `python3 auto_hand_eye.py` launches the arm, MoveIt, RViz and the camera (`kinova_gen3_lite_bringup/launch/stack.launch.py`), moves through ~10-18 views of a flat table marker (asks first), solves, asks to adopt, and shuts everything down. With `--bot bot3`, adopting writes `kinova_gen3_lite_bringup/config/hand_eye_setups/bot3.yaml` (read by `stack.launch.py bot:=bot3`); without it, the default `config/hand_eye.yaml`. Logs: `scripts/hand_eye_samples/logs/`. Single steps `poses` / `collect [--resume]` / `solve` work on a running stack. |
| `rack_layout.py` | Cell numbering and fill order: 8 rows along the long side (r0 nearest the robot), 3 columns; fill r0c0, r0c1, r0c2, r1c0, ... r6c2; the reference of rNcX is r(N+1)cX; r7 stays empty. Gripper yaw choice (visibility of the reference square down to the tube's entry). |
| `rack_top.py` | EXPERIMENTAL: rack-top plane (`fit_plate_plane`: RANSAC over the whole plate footprint, after the teammate's `place_testtube/helpers/rack_grid.py`), metric top view (homography) and square measurement from the lattice bars. Not validated yet (see its docstring). |
| `session.py` | Reads `kinova_gen3_lite_bringup/config/session.yaml`, written by `stack.launch.py` at start-up: which bot and calibration file the running stack uses, and whether its table is flat (Bots 2 and 3: the plate normal is `base_link` z, `rack_aruco_viz.py` keeps the rack level and `rack_top.fit_plate_height` measures only the plate height). |
| `capture_frames.py` | RGB-D frames + poses at the current pose, or (`--heights ...`) at several heights straight down over the planned cell, for tuning `rack_top.py`. |

Robot stack (instead of the HW7 launch): `ros2 launch kinova_gen3_lite_bringup stack.launch.py bot:=bot2` (arm, MoveIt, RViz,
D405 at 1280x720 on USB 3 (`camera_profile:=848,480,30` on USB 2), and the hand-eye calibration of the bot in use).
The bots get swapped between sessions; each has its calibration in `kinova_gen3_lite_bringup/config/hand_eye_setups/`:
`bot1.yaml` (calibrated here on 2026-11-20), `bot2.yaml` (the HW7 arm). Without `bot:=` the default `config/hand_eye.yaml` (= Bot 2) is used. Each bot file also holds `camera_profile` (1280x720 for Bots 2 and 3, USB 3) and `table_flat`. Bot 1 is not in use (its base frame showed a ~3.6° table tilt); its file is kept for the record.

Pre-insertion round, one command per step:
`pregrasp_check.py view` → `plan --cell r0c0` → `go` → `ibvs_preinsert.py detect` (check, no motion) → `ibvs_preinsert.py servo`.

Rack geometry comes from the CAD in `../test_tube_assembly/` (top plate 247 x 103 mm, 3 rows x 8
columns, pitch 29.3 / 32.5 mm). Rows run along the long side, numbered r0-r2 from the right when
standing at the marker end; columns c0-c7 are counted from the marker end.

Notes for the real setup:
- **Hand-eye calibration:** use the 2026-11-19 result (now in `kinova_gen3_lite_bringup/launch/bringup.launch.py`).
  The HW7 launch publishes an older `end_effector_link -> camera_link`; if it runs, only one of the
  two may be published, or nodes mix them.
- **Marker values are estimates:** the marker size (52.9 mm) and its offset to the plate (`MARKER` in
  `rack_aruco_viz.py`) were estimated from depth. Replace them with measured values.
- **Reach:** with the gripper straight down at the pre-grasp height, the arm reaches about 0.45-0.50 m
  from the base. Keep the rack's near end within that distance.
- **USB:** `hole_finder.py` starts the camera at 480x270 x 30 Hz, the most a USB 2 link carries. Raise `CAMERA_PROFILE` (e.g. 848x480x30) once the D405 is on a USB 3 cable.
