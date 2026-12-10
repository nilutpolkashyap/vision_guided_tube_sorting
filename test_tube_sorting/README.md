# Test tube sorting

## Source and destination rack localization

```bash
colcon build --packages-select test_tube_sorting --symlink-install
source install/setup.bash
ros2 launch test_tube_sorting rack_localization.launch.py
```

This independent copy visits the source observation pose, detects ArUco ID 1,
visits the destination observation pose, detects ID 0, saves both rack locations,
publishes their marker/rack-centre TFs and returns the arm to the configured home
joints. It stays running afterward to retain the TFs for new subscribers.
It includes the current observation-cache/FK verification fixes and uses the
configured direct joint transfers. Home uses joint-goal MoveIt planning.

Set `source_observation_pose`, `destination_observation_pose`, `home_joint_positions`
and localization speeds in `config/rack_localization.yaml`. Observation poses are
`[x, y, z, qx, qy, qz, qw]` for `tool_frame` in `base_link`; XYZ is in metres.
The copied speed overrides are velocity 0.25 and acceleration 0.20.

The same `config/rack_localization.yaml` contains the wrist RGB/CameraInfo topics,
marker dictionary/size, rack dimensions, frame names, detection settings and motion limits.
All editable localization settings are in this single file. To load another copy,
pass `config_file:=/absolute/path/to/rack_localization.yaml`.
Defaults are DICT_4X4_50 with a 40 mm outer black square. The overlay is published
on `/rack_localization/rack_overlay`; marker debug images are on
`/rack_localization/debug_image`.

Generated cache data is stored separately from the settings, in this package's own
installed `cache` directory. Editable settings stay in `config`:

- `hardware_rack_pose.yaml`: source marker and rack-centre localization.
- `hardware_destination_rack_pose.yaml`: destination localization.
- `hardware_observation_joints.yaml`: verified observation joint commands/feedback.

Initial snapshots are copied with the code; each successful localization obtains
new observations and writes only these local caches. Observation joints are reused
only when compatible with the configured pose and robot model. Under symlink
installation, cache writes follow installed symlinks back to this package's source
files. Paths can be overridden through the cache fields in `rack_localization.yaml`.
The localization reads no files from the original application package.

The physical robot/MoveIt, wrist camera and calibrated tool-to-camera TF must already
be running. Run one localization node at a time because the TF frame names are
preserved. `execute:=false` previews only the first observation transfer without
arm motion, marker detection or cache writes.

## Grasp a tube using the saved source rack

Run `rack_localization.launch.py` when the racks are placed or moved. Then run:

```bash
ros2 launch test_tube_sorting tube_grasp.launch.py
```

This standalone copy preserves the working grasp sequence: saved source-marker
hover, rack-centre camera hover, silver-cap RGB-D detection, clearance-based tube
and jaw selection, target TF publication, IBVS alignment, vertical descent,
bounded gripper closure, 140 mm vertical lift, then the configured scan pose.
It finishes with the fingers held closed. Barcode rotation/reading remains a
separate launch.

There is no observation-pose move, ArUco detector or `rescan_rack` option in this
grasp node. It reads `cache/hardware_rack_pose.yaml` once at startup, using the
source marker/rack poses and geometry saved by localization. It never rewrites
the cache or broadcasts marker/rack TFs, so localization can retain ownership of
those frames. The rack must remain stationary after localization. Missing or
invalid saved data stops startup before motion.

All grasp settings are in `config/tube_grasp.yaml`, including
`scan_joint_positions` (joint 1–6 in radians), `gripper_entry_position` (0.49),
`gripper_close_limit` (0.68), `grasp_depth` (10 mm), `lift_distance` (140 mm),
detector thresholds and IBVS settings. These retain the working launch's values.
Set `camera_presentation_enabled: false` to finish after the lift instead of
moving to the scan pose. Rack dimensions and marker metadata come from the saved
localization, rather than being duplicated in this config.

The dashboard shows `/grasp/image`; perception and target topics are under
`/tube_grasp`, including `/tube_grasp/tube_tops_image`, `/tube_grasp/detections`
and `/tube_grasp/ibvs_status`. `show_grasp_view:=false` skips the dashboard.
`config_file:=/absolute/path/to/tube_grasp.yaml` selects another settings file;
`rack_cache_file:=/absolute/path/to/source_rack.yaml` overrides the source cache.
`execute:=false` plans only the initial marker-hover transfer and sends no arm
or gripper commands. The robot/MoveIt, camera and calibrated wrist-camera TF must
already be running. Run one arm-motion sequence at a time.

The fast pipeline first tries a straight Cartesian transfer to the source marker.
If that path is incomplete, it plans a collision-checked joint transfer to the
same camera hover, preferring an IK solution seeded by the current joints. Set
`source_hover_joint_fallback: false` in `config/transfer_speeds.yaml` to require the
straight transfer. Rack-centre movement, grasp descent and lift remain Cartesian.
An execution failure never triggers a second movement automatically.

Cartesian planning rejects zero or non-increasing timestamps even when MoveIt
reports a complete path. A timing failure gets bounded planning-only retries,
including timing at model limits followed by uniform slowing to the configured
joint and tool speed limits. Every accepted path still passes the existing
geometry, endpoint and vertical-motion checks before execution.

## Insert a held tube into the destination rack

```bash
ros2 launch test_tube_sorting insertion.launch.py target_cell:=r2c2
```

This independent copy keeps the working insertion sequence: gripper hover directly
above the saved destination ArUco marker, image-aligned rack grid, a metric rack pose
confirmed by synchronized rim depth, approach over the named slot, reference-opening
IBVS at staged vertical heights, partial release, retraction and return home.
Start with the tube already held and the robot/MoveIt, wrist RGB-D camera and
camera mounting TF running. The next row in the same column is the visual reference;
row 7 stays empty for that reference. The final release is 10 mm above the modeled
rim by default. Seating and retention are not independently verified.

All editable insertion settings are in **`config/insertion.yaml`**: target cell,
marker hover height, speed, 90/40/10 mm stages, held-tube offset, release opening,
IBVS/depth tolerances, grid pitch, camera topics, workspace bounds and home pose.
The home pose uses `end_effector_link` in `base_link`, while insertion targets use
`tool_frame`. `tube_bottom_in_tool_mm` is the distance along downward tool +Z
from `tool_frame` to the held tube's bottom; update it if the grasp position or
tube length changes. The copied working value is 122 mm.

Insertion reads this package's `cache/hardware_destination_rack_pose.yaml` fresh
at every launch. The latest destination snapshot was copied during migration.
For subsequent updates, use this package's **`rack_localization.launch.py`**;
it rewrites that same local cache. Rack dimensions and marker metadata come from
the generated snapshot, so insertion does not load another settings YAML.
There is no ongoing cache copying, synchronization, search or fallback to another package.
The marker/rack pose remains fixed for the active sequence. No files or Python
modules are read from the former application package.

The live numbered grid, reference/desired corners and error graph appear on
`/insertion/image`. A fitted pose is published as `insertion_destination_rack_top`
during execution without rewriting the localizer's cache or TFs.

Useful options:

- `target_cell:=r0c0`: override the configured slot.
- `config_file:=/absolute/path/to/insertion.yaml`: load another settings file.
- `destination_rack_cache_file:=/absolute/path/to/destination.yaml`: override the cache.
- `no_release:=true`: align above the slot and finish with the fingers unchanged.
- `no_home:=true`: retract after release without returning home.
- `show_view:=false`: publish the image without opening its window.
- `execute:=false`: fit/display the current view with no marker-hover, arm or gripper commands.

The numerical vision, servo and motion helpers are bundled locally in
`test_tube_sorting/insertion_support`. The original insertion application is unchanged.

## Headless scan that exits on the first read

```bash
ros2 launch test_tube_sorting barcode_scan_once.launch.py
```

This separate executable uses the working settings: absolute joint-6 angles from
-140 to +140 degrees in 20-degree steps, 30 degrees/second, one second scanning per
angle and CSV output at `/tmp/barcode_angles.csv`. It uses the same existing scanner
image topic and motion checks. It creates no GUI and does no annotated-image
rendering. Joints 1-5 keep their starting targets; the fingers are not commanded.

The first valid Code 128 decode in a single fresh post-settle frame prints
`BARCODE DETECTED: 0001` (using the actual payload, preserving leading zeros),
records/publishes the result and exits without visiting another angle. Unlike the
interactive scanner's default, this variant does not wait for a second matching
frame. Decoding takes place while stationary at each step, not during rotations.
The wrist holds at the angle of the read. If no code is found across the range,
it prints `NO BARCODE DETECTED` and exits at the final angle. Exit codes are 0 for
a read, 2 for no read, 1 for an error and 130 for interruption. CSV output is
overwritten at startup and contains only the visited angles.

The range, step, speed, per-angle scan time, image topic and CSV path remain launch
arguments, for example `csv_file:=/tmp/barcode_trial_2.csv`. Start with the robot
already holding the tube at the scan pose and the scanner camera publishing.

## Interactive scan

Start the existing robot/MoveIt bringup and scanner image publisher. Hold the tube
in front of the scanner camera before starting this node. It does not grasp a tube,
move to the scan pose, or command the gripper fingers. Stop other arm-motion nodes
before running it.

```bash
colcon build --packages-select test_tube_sorting --symlink-install
source install/setup.bash
ros2 launch test_tube_sorting barcode_step_scan.launch.py
```

The default sequence is **-45, -40, ..., +40, +45 degrees**: 19 absolute joint-6
positions, not offsets from the current wrist angle. It first moves from the current
angle to -45 degrees. Joints 1-5 retain their starting targets. Each rotation uses a
smooth trajectory checked against MoveIt's joint limits and planning scene, then
fresh joint feedback verifies arrival. Speed is capped at 10 degrees/second by
default, with model velocity/acceleration limits also applied. After settling for
0.3 seconds, the node scans fresh post-settle images for 1.5 seconds.

It reads only Code 128 using pyzbar/ZBar. Decoding tries grayscale, contrast
enhancement, thresholding and +/-25-degree image rotations. Two consecutive
processed camera frames must agree before confirmation; leading zeros are
preserved. All angles are scanned by default, even if an earlier angle reads a code.
The same code can therefore appear in results at multiple angles.

The window shows the live camera image, actual/target wrist angle, progress and
the read/not-read result at each visited angle. Q, Esc, closing the window or Ctrl+C
requests cancellation. The final angle is held; the window stays open for inspection
until closed. No return rotation or gripper release is commanded.

Change the range, scan duration or save per-angle results:

```bash
ros2 launch test_tube_sorting barcode_step_scan.launch.py \
  start_degrees:=-45.0 end_degrees:=45.0 step_degrees:=5.0 \
  scan_seconds:=2.0 csv_file:=/tmp/barcode_angles.csv
```

`stop_on_read:=true` ends the sequence at the first confirmed barcode.
`keep_window_open:=false` exits immediately after the sequence.
`show_window:=false` publishes the annotated view without opening a desktop window.
Use both false for an unattended finite run. Ranges can descend too, for example
`start_degrees:=45.0 end_degrees:=-45.0 step_degrees:=5.0`.

The node subscribes to `/scanner_camera/image_raw`; override `image_topic` to use
another publisher. The camera can be published by any ROS image driver. This node does not open a second webcam connection.

Outputs:

- `/barcode_step_scan/image`: annotated camera view for RViz/rqt.
- `/barcode_step_scan/status`: phase and current angle/status as JSON.
- `/barcode_step_scan/results`: one JSON result per completed angle, including
  actual/target angle, confirmed payloads, processed-frame count and wall time.
- `/barcode_scanner/confirmed`: each newly confirmed code at each scan angle.
- Optional CSV: one row per angle; an existing file is overwritten when scanning starts.

MoveIt checks the modeled scene; this node does not add a tube or obstacles to it.
Failures in planning, execution or joint verification stop further motion without
retrying or opening the gripper. Missing fresh post-settle images also stop the scan.
A not-read result means no code met confirmation within the scan window; it does not
prove the tube has no label. Hardware motion has not been exercised for this addition.

The scanners, rack localizer and their Python helpers are included in this package. They use
package-relative imports and standard ROS/system dependencies; they do not import
or launch nodes from another application package. A robot controller, MoveIt and
an existing camera image stream must be running.
