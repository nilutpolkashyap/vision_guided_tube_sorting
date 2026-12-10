"""Insertion numbering, fill order, reference cells and gripper yaw for the real rack.

Numbering (agreed 2026-11-21): 8 ROWS along the rack's long side (rack frame x, pitch 29.3 mm),
r0 = the row nearest the robot base (decided from the rack pose each session); 3 COLUMNS across
the short side (rack frame y, pitch 32.5 mm), c0 at -y (arbitrary). Fill order r0c0, r0c1, r0c2,
r1c0, ... r6c2 (21 tubes). The reference for rNcX is r(N+1)cX, the next row in the same column:
always still empty because rows fill from near to far. r7 is never filled (no row after it).

Gripper: the fingers close along the rack's short side (parallel to the columns): tool x along
rack y, i.e. yaw = rack yaw or rack yaw + 180 deg. Of the two, choose_yaw() takes the one where
the reference cell stays in the image and is not hidden by the fingers / held tube, from the
approach height down to 5 mm of entry (after that the hole guides the tube). Which one that is
depends on the camera's side of the wrist, i.e. on the hand-eye calibration in use.

(hole_finder.rack_cells() keeps the plate-frame CAD layout used by the rack fit; this module only
names the cells.)
"""
import math

import numpy as np

from . import image_geometry as hf
from . import geometry as geo

ROW_PITCH = hf.RACK['pitch'][0]        # m, along the long side (rack x)
COL_PITCH = hf.RACK['pitch'][1]        # m, across the short side (rack y)
N_ROWS = hf.RACK['cols']               # 8: the CAD "cols" run along the long side
N_COLS = hf.RACK['rows']               # 3
CUTOUT = hf.RACK['cutout']             # m, square opening
PLATE_TOP = 0.068                      # m, plate top above the table (user, 2026-11-22: ~68 mm; the CAD walls give 62)
INSERT_DEPTH = 0.060                   # m, tube bottom below the rim when seated

# Bodies that can hide the reference cell, as cylinders about the tool z axis (tool z points down):
# (z_from, z_to, radius) in tool_frame, m. Closed fingers from the gripper base (z -0.06) to just past
# the pads; the held tube (25 mm) from its top to its bottom, 0.122 m below tool_frame (pregrasp_check:
# PAD_OFFSET + GRASP_HEIGHT; tube length 0.14 m). Radii carry a few mm of margin.
TUBE_BOTTOM_IN_TOOL = 0.122
OCCLUDERS = [(-0.060, 0.020, 0.030),
             (TUBE_BOTTOM_IN_TOOL - 0.140, TUBE_BOTTOM_IN_TOOL, 0.0145)]
IMAGE_MARGIN = 20                      # px the reference square must keep from the image edge


def label(row, col):
    return f'r{row}c{col}'


def parse(name):
    """'r0c1' -> (0, 1)."""
    name = name.strip().lower()
    r, c = name[1:].split('c')
    row, col = int(r), int(c)
    if not (0 <= row < N_ROWS and 0 <= col < N_COLS):
        raise ValueError(f'{name}: rows 0-{N_ROWS - 1}, columns 0-{N_COLS - 1}')
    return row, col


def fill_order():
    """[(row, col)] in insertion order; the last row is left empty (reference only)."""
    return [(r, c) for r in range(N_ROWS - 1) for c in range(N_COLS)]


def reference(row, col):
    """The reference cell of (row, col): the next row, same column (None for the last row)."""
    return (row + 1, col) if row + 1 < N_ROWS else None


class Layout:
    """Cells of the rack at pose ``T_base_rack`` (rack frame: x long side, y short side, z up,
    origin at the plate-top centre), numbered with r0 nearest the robot base."""

    def __init__(self, T_base_rack):
        self.T = np.asarray(T_base_rack, float)
        ends = [self.T @ [s * 3.5 * ROW_PITCH, 0.0, 0.0, 1.0] for s in (1.0, -1.0)]
        # +1: row 0 sits at rack -x (the +x end is the far one); -1: the other way round
        self.sign = 1.0 if np.hypot(*ends[0][:2]) > np.hypot(*ends[1][:2]) else -1.0
        self.yaw = math.atan2(self.T[1, 0], self.T[0, 0])

    def xy(self, row, col):
        """Cell centre in the rack frame (m)."""
        return (self.sign * (row - (N_ROWS - 1) / 2) * ROW_PITCH, (col - (N_COLS - 1) / 2) * COL_PITCH)

    def rim(self, row, col):
        """Cell centre on the plate top, base_link (m)."""
        x, y = self.xy(row, col)
        return (self.T @ [x, y, 0.0, 1.0])[:3]

    def square(self, row, col):
        """The 4 corners of the cell's square opening on the plate top, base_link (m)."""
        x, y = self.xy(row, col)
        h = CUTOUT / 2
        return np.array([(self.T @ [x + sx * h, y + sy * h, 0.0, 1.0])[:3]
                         for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])

    def row_direction(self):
        """Unit vector (base_link) from a row to the next one (away from the robot)."""
        return self.sign * self.T[:3, 0]

    def normal(self):
        """Plate-top normal (base_link) from the marker pose; vision replaces it with the fitted plane."""
        return self.T[:3, 2]


def _occluded(cam, point, T_tool_base, samples=200):
    """Smallest clearance (m) of the ray camera -> point from the occluder cylinders (< 0: hidden)."""
    p = T_tool_base[:3, :3] @ np.linspace(cam, point, samples).T + T_tool_base[:3, 3:4]     # tool frame
    clearance = np.inf
    for z0, z1, radius in OCCLUDERS:
        inside = (p[2] >= z0) & (p[2] <= z1)
        if inside.any():
            clearance = min(clearance, float(np.min(np.hypot(p[0, inside], p[1, inside]))) - radius)
    return clearance


def view_of_reference(layout, cell, yaw, T_tool_opt, K, size):
    """How well the reference square is seen with the tool at ``yaw`` over ``cell``.

    Required from the approach height (tube bottom 90 mm above the rim) down to 5 mm of entry:
    after that the hole itself guides the tube and there is nothing left to correct sideways.
    The seated pose is only reported (there the square's near corners, 21 mm from the target,
    skim the tube). Returns (worst pixel margin to the image edge, worst ray clearance in m,
    note on the seated pose); the view is usable if both are > 0.
    """
    ref = reference(*cell)
    if ref is None:
        return -np.inf, -np.inf, 'no reference row'
    q = geo.tool_orientation(yaw=yaw)
    R = geo.quat_to_matrix(q)
    corners = list(layout.square(*ref)) + [layout.rim(*ref)]
    w, h = size
    worst_px, worst_clear = np.inf, np.inf
    seated = ''
    for name, tube_bottom in (('approach', 0.09), ('rim', 0.0), ('entry', -0.005), ('seated', -INSERT_DEPTH)):
        T_base_tool = np.eye(4)
        T_base_tool[:3, :3] = R
        T_base_tool[:3, 3] = layout.rim(*cell) + [0.0, 0.0, tube_bottom + TUBE_BOTTOM_IN_TOOL]
        T_base_opt = T_base_tool @ T_tool_opt
        T_opt_base = np.linalg.inv(T_base_opt)
        T_tool_base = np.linalg.inv(T_base_tool)
        phase_px, phase_clear = np.inf, np.inf
        for X in corners:
            pc = (T_opt_base @ [*X, 1.0])[:3]
            if pc[2] <= 0.05:
                phase_px = -np.inf
                continue
            u, v = hf.project(K, pc)[0]
            phase_px = min(phase_px, u - IMAGE_MARGIN, w - IMAGE_MARGIN - u, v - IMAGE_MARGIN, h - IMAGE_MARGIN - v)
            phase_clear = min(phase_clear, _occluded(T_base_opt[:3, 3], X, T_tool_base))
        if name == 'seated':
            seated = f'seated: edge margin {phase_px:.0f} px, clearance {phase_clear * 1000:.1f} mm (not required)'
        else:
            worst_px, worst_clear = min(worst_px, phase_px), min(worst_clear, phase_clear)
    return worst_px, worst_clear, seated


def choose_yaw(layout, cell, T_tool_opt, K, size):
    """(yaw, report): of rack yaw and rack yaw + 180 deg (fingers along the short side), the one
    that keeps the reference cell visible; raises if neither does."""
    options = []
    for yaw in (layout.yaw, layout.yaw + math.pi):
        px, clear, seated = view_of_reference(layout, cell, yaw, T_tool_opt, K, size)
        options.append((min(px / 100.0, clear / 0.01), yaw, px, clear, seated))
    best = max(options)
    report = '; '.join(f"yaw {math.degrees(y) % 360:.1f} deg: edge margin {px:.0f} px, clearance "
                       f"{clear * 1000:.1f} mm [{seated}]" for _, y, px, clear, seated in options)
    if best[2] <= 0 or best[3] <= 0:
        raise RuntimeError(f'reference {label(*reference(*cell))} not visible from either yaw ({report})')
    return best[1], report


def configure(settings):
    """Read the insertion grid and held-tube dimensions from its one config."""
    global ROW_PITCH, COL_PITCH, N_ROWS, N_COLS, CUTOUT, TUBE_BOTTOM_IN_TOOL, OCCLUDERS
    ROW_PITCH = float(settings['row_pitch_mm'])*.001
    COL_PITCH = float(settings['column_pitch_mm'])*.001
    N_ROWS, N_COLS = settings['rack_rows'], settings['rack_columns']
    CUTOUT = float(settings['opening_width_mm'])*.001
    TUBE_BOTTOM_IN_TOOL = float(settings['tube_bottom_in_tool_mm'])*.001
    OCCLUDERS = [(-.060, .020, .030),
                 (TUBE_BOTTOM_IN_TOOL-float(settings['tube_length_mm'])*.001,
                  TUBE_BOTTOM_IN_TOOL, .0145)]
