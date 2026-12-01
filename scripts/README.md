# Real-robot scripts (Kinova Gen3 Lite + wrist RealSense D405)

## Tube insertion: a session

```
ros2 launch kinova_gen3_lite_bringup stack.launch.py              # Bot 3 by default: driver, MoveIt + RViz, camera, saved rack pose
python3 scripts/locate_rack.py            # ONLY when the rack was moved: marker in view -> measure, save, reach check (rows 0-1)
                                  # (a rack with marker id 0: --marker-id 0 --plate-z 0.0284)
python3 scripts/pregrasp_check.py home --keep-gripper   # load the tube, close the gripper
python3 scripts/insert_tube.py --cell r0c0   # plan, go (35 mm higher), IBVS 90/40/10 mm (2 mm), release, lift, home
```

Setup on a new machine and troubleshooting: the top-level `README.md`. The rack pose lives in `kinova_gen3_lite_bringup/config/rack_poses/<bot>.yaml`; the stack's
`rack_aruco_viz.py --fixed saved` publishes it (TF `rack`, RViz, MoveIt collision object) and picks up a
re-measured file by itself. `insert_tube.py` opens a live view of the servo (`/ibvs/image`).

Standalone Python scripts, run from the project root (`python3 scripts/<name>.py`; each finds its files
relative to itself, so any directory works), inside the ROS 2 Jazzy environment with the workspace sourced
(`source /opt/ros/jazzy/setup.bash && source install/setup.bash`).

| Script | What it does |
|---|---|
| `hole_finder.py` | Finds the empty rack cells in the RGB-D feed: table segmented out by wood colour, CAD rack fitted onto the rack's top plane, each cell classified empty / occupied. Starts the RealSense driver itself if no camera is publishing. `--snapshot file.npz` runs offline. |
| `rack_aruco_viz.py` | Locates the rack from the ArUco marker on its end face (`DICT_4X4_50`, id 1) and shows the CAD rack in RViz: TF `base_link -> rack`, MarkerArray `/rack_geometry`, MoveIt collision object `rack`. Rack taped down: `--save` measures it once with the marker and saves `config/rack_poses/<bot>.yaml`; `--fixed saved` publishes that pose with no marker (`stack.launch.py bot:=<bot>` starts it by default, `rack:=aruco` for the live marker, `rack:=none` for neither). |
| `locate_rack.py` | Step 1 when the rack is moved: with the marker (id 1) in view, measures the rack over 15 frames, rejects an inconsistent measurement, saves `config/rack_poses/<bot>.yaml` (backup kept) and this arm pose as the bot's viewing pose (`--go-view` next time), then checks which cells are reachable (no motion; `--check` default the first two rows, `all` for the 21). `rack_aruco_viz.py --fixed saved` (started by the stack) picks up the new file by itself. |
| `insert_tube.py` | One tube into one cell, start to finish: `plan` → `go` (gripper untouched) → staged IBVS on the reference square (`--heights 90,40,10`, tube bottom mm above the rim) → open the gripper over the hole → lift → home. Start with the tube gripped; `go` stops `--approach-raise-mm` (35) higher and descends to the first stage; every stage converges to 2 mm (`--stage-tol-mm`, `--tol-mm`). `--cell r1c2`, `--no-release`, `--release-to 0.5`. Opens a live view of the servo (`servo_view.py`: camera image with the target square, the measured one, the prior and the error, topic `/ibvs/image`; `--no-view` to skip). |
| `pregrasp_check.py` | Moves the arm above a rack cell, one step per call: `view`, `plan [--cell r0c1]` (no motion), `home`, `go`. The plan picks the gripper yaw (fingers along the short side) that keeps the reference cell in view. Needs `rack_aruco_viz.py` running. |
| `ibvs_preinsert.py` | Closed-loop correction of the pre-insertion pose: measures the hole top-down (depth pit + RGB) and runs look-and-move IBVS toward where the hole must appear when the tool is exactly above it. `detect` (no motion), `servo`. |
| `auto_hand_eye.py` | Standalone hand-eye calibration: `python3 scripts/auto_hand_eye.py` launches the arm, MoveIt, RViz and the camera (`kinova_gen3_lite_bringup/launch/stack.launch.py`), moves through ~10-18 views of a flat table marker (asks first), solves, asks to adopt, and shuts everything down. With `--bot bot3`, adopting writes `kinova_gen3_lite_bringup/config/hand_eye_setups/bot3.yaml` (read by `stack.launch.py bot:=bot3`); without it, the default `config/hand_eye.yaml`. Logs: `scripts/hand_eye_samples/logs/`. Single steps `poses` / `collect [--resume]` / `solve` work on a running stack. |
| `rack_layout.py` | Cell numbering and fill order: 8 rows along the long side (r0 nearest the robot), 3 columns; fill r0c0, r0c1, r0c2, r1c0, ... r6c2; the reference of rNcX is r(N+1)cX; r7 stays empty. Gripper yaw choice (visibility of the reference square down to the tube's entry). |
| `rack_top.py` | EXPERIMENTAL: rack-top plane (`fit_plate_plane`: RANSAC over the whole plate footprint, after the teammate's `place_testtube/helpers/rack_grid.py`), metric top view (homography) and square measurement from the lattice bars. Not validated yet (see its docstring). |
| `session.py` | Reads `kinova_gen3_lite_bringup/config/session.yaml`, written by `stack.launch.py` at start-up: which bot and calibration file the running stack uses, and whether its table is flat (Bots 2 and 3: the plate normal is `base_link` z, `rack_aruco_viz.py` keeps the rack level and `rack_top.fit_plate_height` measures only the plate height). |
| `ibvs_reference.py` | IBVS of the pre-insertion pose on the REFERENCE square (next row, same column): `detect` (no motion) / `servo [--tol-mm 0.4]`. The desired corners come from the plan's geometry + hand-eye only, so a wrong rack prior is corrected (x, y, yaw; height stays the plan's). In the sim it also scores the result against the true rack. |
| `square_feature.py` | The 4 corners of a square cell opening near a predicted position (Otsu + contour + line fits). |
| `capture_frames.py` | RGB-D frames + poses at the current pose, or (`--heights ...`) at several heights straight down over the planned cell, for tuning `rack_top.py`. |

Robot stack (instead of the HW7 launch): `ros2 launch kinova_gen3_lite_bringup stack.launch.py` (Bot 3; `bot:=bot2` for Bot 2) (arm, MoveIt, RViz,
D405 at 1280x720 on USB 3 (`camera_profile:=848,480,30` on USB 2), and the hand-eye calibration of the bot in use).
The bots get swapped between sessions; each has its calibration in `kinova_gen3_lite_bringup/config/hand_eye_setups/`:
`bot1.yaml` (calibrated here on 2026-11-20), `bot2.yaml` (the HW7 arm). Without `bot:=` Bot 3 is used; `bot:= hand_eye_file:=...` for any other calibration file. Each bot file also holds `camera_profile` (1280x720 for Bots 2 and 3, USB 3) and `table_flat`. Bot 1 is not in use (its base frame showed a ~3.6° table tilt); its file is kept for the record.

Simulation (no arm needed): `ros2 launch kinova_gen3_lite_bringup sim_stack.launch.py [bot:=bot3] [rack_pose:=0.30,-0.12,0]`
starts Gazebo + MoveIt with the real 8 x 3 rack (CAD, plate top 68 mm) at a fixed, known pose and the wrist camera
mounted as on that bot (1280x720). It also starts `rack_aruco_viz.py --fixed sim` (the true rack pose as TF, no marker);
restart that with `--prior-error=dx_mm,dy_mm,dyaw_deg` to give the planner a wrong prior. Then the same scripts as on the
robot: `python3 scripts/pregrasp_check.py plan --cell r0c0` → `go` → `python3 scripts/ibvs_reference.py servo`. `gui:=false rviz:=false` runs headless.
On a real bot with the rack at a measured spot: `rack_aruco_viz.py --fixed x,y,yaw_deg` or `--fixed saved` (Bot 3: saved 2026-11-30) instead of the marker.

Pre-insertion round, one command per step:
`python3 scripts/pregrasp_check.py view` → `plan --cell r0c0` → `go` → `python3 scripts/ibvs_preinsert.py detect` (check, no motion) → `servo`.

Rack geometry comes from the CAD in `test_tube_assembly/` (top plate 247 x 103 mm, 3 rows x 8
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
