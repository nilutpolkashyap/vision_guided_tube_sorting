"""Slot memory: which destination cells are free, in which order to fill them.

Built once, right after the racks are located (no re-checking later: every
extra camera move with a sample in the gripper is a chance to lose it).

    rack (ArUco marker id)  ->  ordered free cells, each with its insertion target
                                (cell floor centre in base_link)

Life cycle of a cell:  free --reserve--> reserved --commit--> filled
                                          reserved --release--> free  (insertion never
                                                                       reached the cell)
                                          reserved --block-->   blocked (state unknown
                                                                       after a failure)
"""

from dataclasses import dataclass
import math

import numpy as np

from . import workspace as ws


class NoFreeSlot(RuntimeError):
    pass


@dataclass(frozen=True)
class Slot:
    rack: int                 # destination rack = its marker id
    row: int
    col: int
    floor: tuple              # (x, y, z) cell floor centre in base_link
    rack_yaw: float           # rad, rack heading in base_link (to align the gripper)

    @property
    def target(self):
        return np.array(self.floor)


def build_slots(layout, rack_id, x, y, yaw, order='far_first', cells=None):
    """Cell targets of a rack at planar pose (x, y, yaw) in base_link, in fill order.

    ``far_first`` fills the cells farthest from the robot first, so the arm never
    reaches over tubes it has already placed; ``row_major`` follows the rack's
    own (row, col) numbering. ``cells`` optionally restricts to a subset.
    """
    chosen = list(cells) if cells is not None else layout.cells()
    xy = ws.rack_points(layout, x, y, yaw, [layout.cell_centre(r, c)[:2] for r, c in chosen])
    slots = [Slot(rack_id, r, c, (float(p[0]), float(p[1]), float(layout.floor_z)), float(yaw))
             for (r, c), p in zip(chosen, xy)]
    if order == 'far_first':
        slots.sort(key=lambda s: (-round(math.hypot(s.floor[0], s.floor[1]), 4), s.row, s.col))
    elif order != 'row_major':
        raise ValueError(f'unknown fill order {order!r}')
    return slots


class SlotMemory:
    def __init__(self):
        self._free, self._reserved, self._filled, self._blocked = {}, {}, {}, {}

    def add_rack(self, rack_id, slots):
        if rack_id in self._free:
            raise ValueError(f'rack {rack_id} already in memory')
        self._free[rack_id] = list(slots)
        self._reserved[rack_id], self._filled[rack_id], self._blocked[rack_id] = [], [], []

    @property
    def racks(self):
        return list(self._free)

    def free(self, rack_id):
        return list(self._free[rack_id])

    def filled(self, rack_id):
        return list(self._filled[rack_id])

    def reserve(self, rack_id):
        """Take the next free cell of a rack (raises NoFreeSlot when the rack is full)."""
        if rack_id not in self._free:
            raise NoFreeSlot(f'rack {rack_id} was not found by the scan')
        if not self._free[rack_id]:
            raise NoFreeSlot(f'rack {rack_id} has no free cell left')
        slot = self._free[rack_id].pop(0)
        self._reserved[rack_id].append(slot)
        return slot

    def _take_reserved(self, slot):
        try:
            self._reserved[slot.rack].remove(slot)
        except (KeyError, ValueError):
            raise ValueError(f'{slot} is not reserved') from None

    def commit(self, slot):
        self._take_reserved(slot)
        self._filled[slot.rack].append(slot)

    def release(self, slot):
        """Give a reserved cell back (it will be the next one handed out)."""
        self._take_reserved(slot)
        self._free[slot.rack].insert(0, slot)

    def block(self, slot):
        self._take_reserved(slot)
        self._blocked[slot.rack].append(slot)

    def filled_neighbours(self, slot):
        """Filled cells of the same rack adjacent to ``slot`` (8-neighbourhood)."""
        return [s for s in self._filled.get(slot.rack, [])
                if max(abs(s.row - slot.row), abs(s.col - slot.col)) == 1]

    def summary(self):
        return {r: {'free': len(self._free[r]), 'reserved': len(self._reserved[r]),
                    'filled': len(self._filled[r]), 'blocked': len(self._blocked[r])}
                for r in self._free}


@dataclass
class Routing:
    """Fixed barcode -> destination-rack table (racks are named by marker id)."""
    source_rack: int
    destination_racks: list
    barcode_to_rack: dict
    default_rack: int = None
    fill_order: str = 'far_first'

    def rack_for(self, barcode):
        rack = self.barcode_to_rack.get(str(barcode), self.default_rack)
        if rack is None:
            raise KeyError(f'barcode {barcode!r} has no destination rack')
        if rack not in self.destination_racks:
            raise KeyError(f'barcode {barcode!r} routes to {rack}, not a destination rack')
        return rack


def load_routing(path):
    import yaml
    with open(path, encoding='utf-8') as stream:
        c = yaml.safe_load(stream)
    table = {str(k): int(v) for k, v in (c.get('barcode_to_rack') or {}).items()}
    return Routing(int(c['source_rack']), [int(r) for r in c['destination_racks']], table,
                   c.get('default_rack'), c.get('fill_order', 'far_first'))
