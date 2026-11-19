import math
import os

import numpy as np

from tube_insertion_baseline import geometry as geo
from tube_insertion_baseline import workspace as ws

DESC = os.path.join(os.path.dirname(__file__), '..', '..', 'kinova_gen3_lite_description')
LAYOUT = geo.parse_rack_sdf(os.path.join(DESC, 'models', 'test_tube_rack', 'model.sdf'))
SOURCE = (0.34, 0.08, 0.0)


def test_current_layout_is_valid():
    assert ws.placement_problems(LAYOUT, (0.34, -0.08, 0.0), [SOURCE]) == []


def test_rules_reject_bad_poses():
    assert any('max_reach' in p for p in ws.placement_problems(LAYOUT, (0.45, -0.2, 0.0)))
    assert any('overlaps' in p for p in ws.placement_problems(LAYOUT, (0.34, 0.0, 0.0), [SOURCE]))
    assert any('marker' in p for p in ws.placement_problems(LAYOUT, (0.34, -0.1, math.pi)))
    assert any('behind' in p for p in ws.placement_problems(LAYOUT, (-0.3, 0.1, math.pi)))


def test_samples_obey_rules():
    rng = np.random.default_rng(1)
    for _ in range(200):
        pose = ws.sample_rack_pose(LAYOUT, rng, [SOURCE])
        assert ws.placement_problems(LAYOUT, pose, [SOURCE]) == []


def test_overlap_rotated():
    half = ws.footprint_half_size(LAYOUT)
    # Side by side, 13 cm apart in y: no overlap; rotated 90 deg the long side reaches.
    assert not ws.rectangles_overlap((0, 0, 0), (0, 0.13, 0), half, half)
    assert ws.rectangles_overlap((0, 0, 0), (0, 0.13, math.pi / 2), half, half)


def test_random_scene_file_round_trips_through_sim_placement(tmp_path):
    out = tmp_path / 'scene.yaml'
    x, y, yaw = ws.write_random_scene(os.path.join(DESC, 'config', 'tabletop_objects.yaml'),
                                      out, LAYOUT, seed=3)
    scene, _ = geo.build_scene(str(out), os.path.join(DESC, 'models', 'test_tube_rack', 'model.sdf'))
    pos, q = scene.racks['test_tube_rack_empty']
    # build_scene mirrors gazebo.launch.py: world = base_link + tabletop height in z.
    assert np.allclose(pos, [x, y, 0.7654], atol=1e-4)
    assert math.isclose(ws.yaw_of(q), yaw, abs_tol=1e-5)


def test_fixed_scene_file_and_rejects_bad_pose(tmp_path):
    template = os.path.join(DESC, 'config', 'tabletop_objects.yaml')
    out = tmp_path / 'fixed.yaml'
    pose = ws.write_fixed_scene(template, out, LAYOUT, (0.31, -0.13, 0.0))
    scene, _ = geo.build_scene(str(out), os.path.join(DESC, 'models', 'test_tube_rack', 'model.sdf'))
    pos, q = scene.racks['test_tube_rack_empty']
    assert np.allclose(pos, [0.31, -0.13, 0.7654], atol=1e-4) and pose == (0.31, -0.13, 0.0)
    for bad in [(0.34, 0.08, 0.0),          # on top of the source rack
                (0.55, -0.10, 0.0),         # out of reach
                (0.31, -0.13, math.pi)]:    # marker facing away from the robot
        try:
            ws.write_fixed_scene(template, tmp_path / 'bad.yaml', LAYOUT, bad)
        except ValueError:
            continue
        raise AssertionError(f'{bad} accepted')
