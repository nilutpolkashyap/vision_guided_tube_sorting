# Real-robot scripts (Kinova Gen3 Lite + wrist RealSense D405)

Standalone Python scripts, run inside the ROS 2 Jazzy environment with the workspace sourced
(`source /opt/ros/jazzy/setup.bash && source install/setup.bash`).

| Script | What it does |
|---|---|
| `hole_finder.py` | Finds the empty rack cells in the RGB-D feed: table segmented out by wood colour, CAD rack fitted onto the rack's top plane, each cell classified empty / occupied. Starts the RealSense driver itself if no camera is publishing. `--snapshot file.npz` runs offline. |
| `rack_aruco_viz.py` | Locates the rack from the ArUco marker on its end face (`DICT_4X4_50`, id 1) and shows the CAD rack in RViz: TF `base_link -> rack`, MarkerArray `/rack_geometry`, MoveIt collision object `rack`. |
| `pregrasp_check.py` | Moves the arm above a rack hole, one step per call: `view`, `plan` (no motion), `home`, `go`. Needs `rack_aruco_viz.py` running. |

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
