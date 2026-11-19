"""Perception-driven sorting run: locate racks by ArUco, then insert every tube.

    ros2 launch tube_insertion_baseline random_rack_sim.launch.py seed:=7
    ros2 run tube_insertion_baseline sort_tubes            # scores against latest_scene.yaml

The controller uses only the wrist camera, TF, the rack/marker model and the
routing table. The scene file is read for three simulator-only purposes, each
marked SIM below: tube names, the barcode a scanner would read, and scoring.
"""

import argparse
import csv
import math
import os
import sys
import time

import numpy as np
import rclpy

from . import geometry as geo
from . import workspace as ws
from .cli import _recover, _start, _stop
from .insertion import GraspOffset, InsertionError
from .moveit_client import MotionError
from .perception import MarkerModel, RackLocator
from .slots import NoFreeSlot, SlotMemory, build_slots, load_routing

# Phases after which the tube may have touched the destination cell.
_TOUCHED = {'insert', 'release', 'retreat'}


def marker_models(scene_config):
    """Marker mounting on the racks (rack model knowledge, same for any placement)."""
    cfg = scene_config['aruco_markers']
    models = {}
    for role in ('source', 'destination'):
        p = cfg[role]['pose']
        models[cfg[role]['id']] = MarkerModel(cfg[role]['id'], float(cfg['marker_length']),
                                              (np.array(p[:3], float), geo.quat_from_rpy(*p[3:])))
    return models


def sort_tubes(argv=None):
    from ament_index_python.packages import get_package_share_directory
    share = get_package_share_directory('tube_insertion_baseline')
    parser = argparse.ArgumentParser(description='Locate racks by ArUco and insert all tubes.')
    parser.add_argument('--scene', default=os.path.expanduser('~/.ros/tube_insertion/latest_scene.yaml'),
                        help='SIM ground-truth scene file the sim was launched with (scoring only)')
    parser.add_argument('--routing', default=os.path.join(share, 'config', 'slot_routing.yaml'))
    parser.add_argument('--tubes', nargs='*', default=None, help='default: all tubes in the scene')
    parser.add_argument('--grasp-sigma-mm', type=float, default=0.0,
                        help='SIM: std dev of the unseen grasp offset along the finger faces / tube axis')
    parser.add_argument('--grasp-tilt-sigma-deg', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', default=None, help='CSV of per-tube results')
    args, ros_args = parser.parse_known_args(argv if argv is not None else sys.argv[1:])
    if not os.path.exists(args.scene):
        parser.error(f'{args.scene} not found (launch random_rack_sim.launch.py first, or pass --scene)')
    node, executor = _start(ros_args + ['--ros-args', '-p', f'objects_config:={args.scene}'])
    log = node.get_logger()
    rng = np.random.default_rng(args.seed)
    try:
        return _run(node, log, args, rng)
    finally:
        _stop(node, executor)


def _run(node, log, args, rng):
    routing = load_routing(args.routing)
    models = marker_models(node.placements)
    wanted = [routing.source_rack, *routing.destination_racks]
    t0 = time.monotonic()

    # 1. Scan once: locate every rack by its marker (base_link).
    node.setup_perceived()
    locator = RackLocator(node, [models[i] for i in wanted if i in models])
    base_world = locator.base_in_world()

    def to_world(estimates):
        return {mid: geo.compose(base_world, e.pose) for mid, e in estimates.items()}

    def on_coarse(coarse):
        node.set_perceived_scene(to_world(coarse), occupied={routing.source_rack})

    racks = locator.locate(wanted, on_coarse=on_coarse)
    node.set_perceived_scene(to_world(racks), occupied={routing.source_rack})
    scan_time = time.monotonic() - t0

    # 2. Slot memory: every reachable cell of every destination rack, in fill order.
    memory = SlotMemory()
    for rack in routing.destination_racks:
        if rack not in racks:
            log.error(f'destination rack {rack} not found by the scan')
            continue
        e = racks[rack]
        cells = []
        for slot in build_slots(node.layout, rack, e.x, e.y, e.yaw, routing.fill_order):
            world = geo.compose(base_world, (slot.target, geo.IDENTITY_Q))[0]
            if node.cell_reachable(world, e.yaw + ws.yaw_of(base_world[1])):
                cells.append(slot)
            else:
                log.warn(f'rack {rack} cell ({slot.row},{slot.col}) unreachable; skipped')
        memory.add_rack(rack, cells)
        log.info(f'slot memory: rack {rack} -> {len(cells)} free cells; first '
                 f'{[(s.row, s.col) for s in cells[:4]]}')

    # Home: the configuration nearest those used above the destination cells.
    refs = []
    for rack in routing.destination_racks:
        if rack in racks:
            for slot in memory.free(rack):
                world = geo.compose(base_world, (slot.target, geo.IDENTITY_Q))[0]
                refs.append(node.above_cell_tool_pose(world, slot.rack_yaw + ws.yaw_of(base_world[1])))
    if refs:
        node.choose_home([refs[0], refs[len(refs) // 2], refs[-1]])

    # 3. One tube at a time: hold -> barcode -> rack -> slot -> insert.
    tubes = args.tubes or node.tubes
    barcodes = {t['name']: t['barcode']['id'] for t in node.placements['test_tubes']}   # SIM
    results = []
    for tube in tubes:
        offset = GraspOffset(
            dy=rng.normal(0, args.grasp_sigma_mm / 1000), dz=rng.normal(0, args.grasp_sigma_mm / 1000),
            tilt_x=rng.normal(0, math.radians(args.grasp_tilt_sigma_deg)),
            tilt_y=rng.normal(0, math.radians(args.grasp_tilt_sigma_deg)))
        row = {'tube': tube, 'barcode': barcodes[tube], 'grasp_offset': offset}
        try:
            node.start_holding(tube, offset)                       # SIM stand-in for the pick
        except (InsertionError, MotionError, TimeoutError) as error:
            log.error(f'{tube}: could not start holding: {error}')
            _recover(node)
            results.append({**row, 'outcome': 'hold_failed', 'detail': str(error)})
            continue
        rack = routing.rack_for(barcodes[tube])
        try:
            slot = memory.reserve(rack)
        except NoFreeSlot as error:
            log.error(f'{tube}: {error}')
            _recover(node)
            results.append({**row, 'rack': rack, 'outcome': 'no_slot', 'detail': str(error)})
            continue
        goal_world = geo.compose(base_world, (slot.target, geo.IDENTITY_Q))[0]
        rack_yaw_world = slot.rack_yaw + ws.yaw_of(base_world[1])
        log.info(f'{tube} (barcode {barcodes[tube]}) -> rack {rack} cell ({slot.row},{slot.col}) '
                 f'at base_link {np.round(slot.target, 4)}')
        row.update(rack=rack, cell=(slot.row, slot.col), target_base=np.round(slot.target, 4).tolist())
        try:
            # Fingers must stay above tubes already standing in adjacent cells.
            near = memory.filled_neighbours(slot)
            release = node.param('neighbour_release_height') if near else None
            row['release'] = 'drop-in' if near else 'full depth'
            times = node.insert(goal_world, rack_yaw=rack_yaw_world, release_height=release)
            memory.commit(slot)
            node.add_placed(tube, goal_world)
            row['times'] = {k: round(v, 1) for k, v in times.items()}
            _sim_check_placed(node, log, results + [row])
        except (InsertionError, MotionError, TimeoutError) as error:
            phase = getattr(error, 'phase', '')
            (memory.block if phase in _TOUCHED else memory.release)(slot)
            log.error(f'{tube}: insertion failed in {phase or "?"}: {error}')
            _recover(node)
            results.append({**row, 'outcome': f'failed@{phase or "?"}', 'detail': str(error)})
            continue
        results.append(row)

    # 4. SIM scoring, after all tubes are in (a later insertion may disturb an earlier one).
    truth_name = {node.placements['aruco_markers']['source']['id']: 'test_tube_rack',
                  node.placements['aruco_markers']['destination']['id']: 'test_tube_rack_empty'}
    for row in results:
        if 'outcome' in row:
            continue
        goal_world = geo.compose(base_world, (np.array(row['target_base']), geo.IDENTITY_Q))[0]
        r = node.evaluate(row['tube'], truth_name[row['rack']], goal_world)
        off = node.truth.locate_cell(truth_name[row['rack']], r.final_tube_pose[0])[2]     # SIM
        row['cell_offset_mm'] = round(float(np.linalg.norm(off)) * 1000, 2)
        row.update(outcome=r.outcome, xy_error_mm=round(r.xy_error * 1000, 2),
                   height_mm=round(r.height_above_floor * 1000, 1), tilt_deg=round(r.tilt_deg, 2),
                   final_cell=r.cell)
    _report(node, log, racks, truth_name, base_world, results, memory, scan_time, args)
    return 0 if results and all(r['outcome'] == 'success' for r in results) else 1


def _sim_check_placed(node, log, rows):
    """SIM diagnostic: tilt of every tube placed so far (catches knocked neighbours)."""
    tilts = []
    for r in rows:
        if 'times' not in r:
            continue
        _, q = node.tube_pose(r['tube'])
        tilt = math.degrees(geo.tilt_angle(q))
        r.setdefault('tilt_history', []).append(round(tilt, 1))
        tilts.append(f"{r['tube']} {tilt:.1f}")
    log.info('SIM check, tilt of placed tubes (deg): ' + ', '.join(tilts))


def _report(node, log, racks, truth_name, base_world, results, memory, scan_time, args):
    log.info('=' * 72)
    log.info(f'scan + localisation: {scan_time:.0f} s')
    base_inv = geo.inverse(base_world)
    for mid, e in racks.items():
        tp, tq = geo.compose(base_inv, node.truth.racks[truth_name[mid]])            # SIM
        dyaw = math.degrees(ws.wrap_angle(e.yaw - ws.yaw_of(tq)))
        log.info(f'rack {mid}: estimate ({e.x:.4f}, {e.y:.4f}, {math.degrees(e.yaw):.2f} deg) '
                 f'truth ({tp[0]:.4f}, {tp[1]:.4f}, {math.degrees(ws.yaw_of(tq)):.2f} deg) '
                 f'error {1000 * math.hypot(e.x - tp[0], e.y - tp[1]):.2f} mm, {dyaw:.2f} deg')
    for r in results:
        log.info(f"{r['tube']}: {r['outcome']:12s} cell {r.get('cell')} {r.get('release', ''):10s} "
                 f"xy {r.get('xy_error_mm', '-')} mm (from true centre {r.get('cell_offset_mm', '-')})  height {r.get('height_mm', '-')} mm  "
                 f"tilt {r.get('tilt_deg', '-')} deg  {r.get('detail', '')}")
    ok = sum(r['outcome'] == 'success' for r in results)
    log.info(f'{ok}/{len(results)} tubes inserted successfully; slot memory {memory.summary()}')
    if args.output:
        keys = ['tube', 'barcode', 'rack', 'cell', 'target_base', 'outcome', 'xy_error_mm', 'cell_offset_mm',
                'height_mm', 'tilt_deg', 'final_cell', 'release', 'tilt_history', 'grasp_offset', 'times', 'detail']
        with open(args.output, 'w', newline='', encoding='utf-8') as stream:
            w = csv.DictWriter(stream, keys, extrasaction='ignore')
            w.writeheader()
            w.writerows(results)
