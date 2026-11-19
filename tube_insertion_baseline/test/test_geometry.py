import math
import os

import numpy as np

from tube_insertion_baseline import geometry as geo

HERE = os.path.dirname(__file__)
DESC = os.path.join(HERE, '..', '..', 'kinova_gen3_lite_description')


def test_tool_down_closes_along_world_y():
    r = geo.quat_to_matrix(geo.TOOL_DOWN)
    assert np.allclose(np.abs(r[:, 0]), [0, 1, 0])
    assert np.allclose(r[:, 2], [0, 0, -1])


def test_rack_layout_matches_tube_spacing():
    layout = geo.parse_rack_sdf(os.path.join(DESC, 'models', 'test_tube_rack', 'model.sdf'))
    assert layout.shape == (3, 5)
    assert np.allclose(layout.col_centres, [-0.082, -0.041, 0.0, 0.041, 0.082])
    assert all(abs(w - 0.029) < 1e-6 for w in layout.col_widths + layout.row_widths)
    assert math.isclose(layout.floor_z, 0.006) and math.isclose(layout.rim_z, 0.078)


def test_compose_inverse_roundtrip():
    a = (np.array([0.1, -0.2, 0.3]), geo.quat_from_rpy(0.1, 0.2, 0.3))
    pos, q = geo.compose(a, geo.inverse(a))
    assert np.allclose(pos, 0, atol=1e-12)
    assert np.isclose(abs(q[3]), 1.0)


def test_locate_cell():
    scene, _ = geo.build_scene(os.path.join(DESC, 'config', 'tabletop_objects.yaml'),
                               os.path.join(DESC, 'models', 'test_tube_rack', 'model.sdf'))
    goal = scene.cell_floor_world('test_tube_rack_empty', 2, 4)
    row, col, off = scene.locate_cell('test_tube_rack_empty', goal + [0.003, -0.002, 0])
    assert (row, col) == (2, 4) and np.allclose(off, [0.003, -0.002])


def test_nominal_grasp_hangs_tube_straight_down():
    tool_down = (np.array([0.3, 0.0, 1.0]), geo.TOOL_DOWN)
    pos, q = geo.compose(tool_down, geo.nominal_tube_in_tool(0.01, 0.112))
    # Tube bottom is pad_offset + grasp_height straight below the tool, tube +z is up.
    assert np.allclose(pos, [0.3, 0.0, 1.0 - 0.122])
    assert np.allclose(geo.quat_to_matrix(q)[:, 2], [0, 0, 1])


def test_offset_grasp_tilt_pivots_at_pads():
    nominal = geo.nominal_tube_in_tool(0.01, 0.112)
    pos, q = geo.offset_grasp(nominal, 0.01, tilt_x=math.radians(2))
    # The pad point stays put; the bottom (0.112 below the pads) swings ~3.9 mm.
    assert np.isclose(np.linalg.norm(pos - nominal[0]), 0.112 * 2 * math.sin(math.radians(1)), atol=1e-6)
    assert np.isclose(math.degrees(geo.tilt_angle(geo.quat_multiply(q, geo.quat_inverse(nominal[1])))), 2.0)
    shifted, _ = geo.offset_grasp(nominal, 0.01, dx=0.002, dz=-0.001)
    assert np.allclose(shifted - nominal[0], [0.002, 0, -0.001])
