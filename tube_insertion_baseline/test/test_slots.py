import math
import os

import numpy as np
import pytest

from tube_insertion_baseline import geometry as geo
from tube_insertion_baseline import slots as sl

HERE = os.path.dirname(__file__)
LAYOUT = geo.parse_rack_sdf(os.path.join(HERE, '..', '..', 'kinova_gen3_lite_description',
                                         'models', 'test_tube_rack', 'model.sdf'))


def test_slot_targets_follow_the_rack_pose():
    yaw = math.radians(30)
    slots = sl.build_slots(LAYOUT, 1, 0.30, -0.10, yaw, order='row_major')
    assert len(slots) == 15
    s = next(s for s in slots if (s.row, s.col) == (2, 4))
    local = LAYOUT.cell_centre(2, 4)
    expected = np.array([0.30, -0.10]) + geo.quat_to_matrix(
        geo.quat_from_axis_angle([0, 0, 1], yaw))[:2, :2] @ local[:2]
    assert np.allclose(s.target[:2], expected) and math.isclose(s.target[2], LAYOUT.floor_z)


def test_far_first_order():
    slots = sl.build_slots(LAYOUT, 1, 0.34, -0.08, 0.0)
    dist = [math.hypot(*s.floor[:2]) for s in slots]
    assert dist == sorted(dist, reverse=True)
    assert slots[0].col == 4      # far column of a rack facing the robot


def test_memory_lifecycle():
    mem = sl.SlotMemory()
    mem.add_rack(1, sl.build_slots(LAYOUT, 1, 0.34, -0.08, 0.0))
    a = mem.reserve(1)
    b = mem.reserve(1)
    mem.commit(a)
    mem.release(b)                       # never reached the cell: handed out next again
    assert mem.reserve(1) == b
    mem.block(b)                         # failed mid-insertion: never reused
    assert mem.summary()[1] == {'free': 13, 'reserved': 0, 'filled': 1, 'blocked': 1}
    for _ in range(13):
        mem.commit(mem.reserve(1))
    with pytest.raises(sl.NoFreeSlot):
        mem.reserve(1)
    with pytest.raises(sl.NoFreeSlot):
        mem.reserve(2)                   # rack not seen by the scan
    with pytest.raises(ValueError):
        mem.commit(a)                    # already committed


def test_routing_config():
    routing = sl.load_routing(os.path.join(HERE, '..', 'config', 'slot_routing.yaml'))
    assert routing.rack_for('0003') == 1
    with pytest.raises(KeyError):
        routing.rack_for('9999')


def test_filled_neighbours():
    mem = sl.SlotMemory()
    mem.add_rack(1, sl.build_slots(LAYOUT, 1, 0.34, -0.08, 0.0, order='row_major'))
    first = mem.reserve(1)                        # (0, 0)
    mem.commit(first)
    nxt = mem.reserve(1)                          # (0, 1): touches (0, 0)
    assert mem.filled_neighbours(nxt) == [first]
    mem.release(nxt)
    for _ in range(4):                            # (0,1)..(0,4)
        mem.commit(mem.reserve(1))
    far = mem.reserve(1)                          # (1, 0): diagonal/adjacent to (0,0),(0,1)
    assert {(s.row, s.col) for s in mem.filled_neighbours(far)} == {(0, 0), (0, 1)}
