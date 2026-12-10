"""Faster free transfers with the existing grasp, scan and insertion behavior."""
import csv
import json
from pathlib import Path
import re
import signal
import sys
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, LogInfo, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown, matches_action
from launch.events.process import SignalProcess
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
import yaml


def load_yaml(filename):
    with open(filename, encoding='utf-8') as stream:
        settings = yaml.safe_load(stream)
    if not isinstance(settings, dict):
        raise ValueError(f'Expected a YAML mapping: {filename}')
    return settings


def scan_destination(filename, mapping):
    """Read only this run's completed scan; preserve the barcode's leading zeros."""
    payloads = set()
    with open(filename, newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if row.get('read') != 'True':
                continue
            codes = json.loads(row['payloads'])
            if not isinstance(codes, list) or any(not isinstance(code, str) for code in codes):
                raise ValueError('Invalid barcode payloads in scanner result')
            payloads.update(codes)
    if len(payloads) != 1:
        raise ValueError(f'Expected one barcode, got {sorted(payloads)}; insertion not started')
    payload = next(iter(payloads))
    if payload not in mapping:
        raise ValueError(f'Unknown barcode {payload!r}; insertion not started')
    return payload, mapping[payload]


def launch_pipeline(context):
    share = Path(get_package_share_directory('test_tube_sorting'))
    settings = load_yaml(LaunchConfiguration('config_file').perform(context))
    transfer_file = Path(LaunchConfiguration('transfer_config_file').perform(context)).expanduser().resolve()
    if not transfer_file.is_file():
        raise ValueError(f'Transfer speed config does not exist: {transfer_file}')
    from test_tube_sorting.transfer_motion import load_profile
    load_profile(transfer_file)  # Validate before starting any motion/view.
    return_home = LaunchConfiguration('return_home').perform(context).strip().lower()
    if return_home not in ('true', 'false'):
        raise ValueError('return_home must be true or false')

    def config_path(key):
        path = Path(settings[key]).expanduser()
        return path if path.is_absolute() else share / 'config' / path

    grasp_file, insertion_file = config_path('grasp_config'), config_path('insertion_config')
    grasp_parameters = dict(load_yaml(grasp_file)['tube_grasp']['ros__parameters'])
    insertion_settings = load_yaml(insertion_file)
    # A preview-only grasp must never advance to scanning or insertion.
    if grasp_parameters.get('execute') is not True:
        raise ValueError('Pipeline requires execute: true in the grasp config')
    if grasp_parameters.get('camera_presentation_enabled') is not True:
        raise ValueError('Pipeline requires camera_presentation_enabled: true in the grasp config')
    settings.setdefault('show_scanner_view', True)
    for key in ('show_grasp_view', 'show_scanner_view', 'show_insertion_view'):
        if type(settings[key]) is not bool:
            raise ValueError(f'{key} must be true or false')

    mapping = settings['barcode_to_cell']
    if not isinstance(mapping, dict) or set(mapping) != {'0001', '0002', '0003', '0004'}:
        raise ValueError('barcode_to_cell must contain quoted IDs "0001", "0002", "0003", "0004"')
    for cell in mapping.values():
        match = re.fullmatch(r'r(\d+)c(\d+)', str(cell))
        if (match is None or int(match[1]) + 1 >= insertion_settings['rack_rows'] or
                int(match[2]) >= insertion_settings['rack_columns']):
            raise ValueError(f'Invalid insertion cell or missing next-row reference: {cell!r}')

    source_cache = Path(grasp_parameters.get('rack_cache_file') or
                        share / 'cache' / 'hardware_rack_pose.yaml').expanduser()
    destination_cache = Path(insertion_settings.get('destination_rack_cache_file') or
                             share / 'cache' / 'hardware_destination_rack_pose.yaml').expanduser()
    for cache in (source_cache, destination_cache):
        if not cache.is_file():
            raise ValueError(f'Missing rack cache {cache}; run rack_localization.launch.py first')
    grasp_parameters.update(rack_cache_file=str(source_cache), use_sim_time=False)

    # A private file for each run prevents an earlier barcode from routing this tube.
    scan_csv = Path(tempfile.mkdtemp(prefix='test_tube_sorting_pipeline_')) / 'barcode_angles.csv'
    scanner_parameters = dict(settings['scanner'])
    scanner_parameters.update(csv_file=str(scan_csv), show_window=settings['show_scanner_view'],
                              keep_window_open=False,
                              stop_on_read=True, confirm_frames=1, use_sim_time=False)
    grasp = Node(executable=sys.executable, name='tube_grasp',
                 arguments=['-m', 'test_tube_sorting.transfer_motion', 'grasp',
                            '--transfer-config', str(transfer_file)],
                 output='screen', additional_env={'PYTHONFAULTHANDLER': '1'},
                 parameters=[grasp_parameters])
    # The headless subclass suppresses rendering, so use its existing interactive
    # parent when a window is requested. Both write the same per-angle CSV.
    scanner_executable = 'barcode_step_scan' if settings['show_scanner_view'] else 'barcode_scan_once'
    scanner = Node(package='test_tube_sorting', executable=scanner_executable,
                   name=scanner_executable, output='screen', parameters=[scanner_parameters])
    monitor = None
    if settings['show_grasp_view']:
        monitor = Node(package='test_tube_sorting', executable='grasp_monitor',
                       name='grasp_monitor', output='screen', parameters=[{
                           'grasp_node': '/tube_grasp', 'show_view': True,
                           'image_topic': grasp_parameters['image_topic'],
                           'camera_info_topic': grasp_parameters['camera_info_topic'],
                           'reference_frame': grasp_parameters['reference_frame'],
                           'cap_diameter': grasp_parameters['tube_diameter'],
                       }])

    def succeeded(event, event_context, stage):
        if event_context.is_shutdown:
            return False
        if event.returncode != 0:
            raise RuntimeError(f'{stage} exited with code {event.returncode}; pipeline stopped; '
                               'no next stage or automatic release')
        return True

    grasp_complete, monitor_exited = False, False

    def start_scanner():
        return [LogInfo(msg='Grasp view closed; starting barcode scan'), scanner]

    def after_monitor(event, event_context):
        nonlocal monitor_exited
        monitor_exited = True
        # GraspMonitor.close() stops and waits for its rqt child before exiting.
        # If the monitor exited earlier, after_grasp will start the scanner.
        if not event_context.is_shutdown and grasp_complete:
            return start_scanner()
        return []

    def after_grasp(event, event_context):
        nonlocal grasp_complete
        if not succeeded(event, event_context, 'Grasp / scan-pose transfer'):
            return []
        grasp_complete = True
        if monitor is None or monitor_exited:
            return start_scanner()
        return [LogInfo(msg='Grasp completed at scan pose; closing grasp view'),
                EmitEvent(event=SignalProcess(
                    signal_number=signal.SIGINT, process_matcher=matches_action(monitor)))]

    def after_scan(event, event_context):
        if not succeeded(event, event_context, 'Barcode scan'):
            return []
        payload, cell = scan_destination(scan_csv, mapping)
        arguments = ['--config', str(insertion_file), '--destination-cache', str(destination_cache),
                     '--cell', cell]
        # Retraction after release still runs; only the subsequent home move is
        # skipped so the next grasp can transfer directly to the source marker.
        if return_home == 'false':
            arguments.append('--no-home')
        if not settings['show_insertion_view']:
            arguments.append('--no-view')
        insertion = Node(executable=sys.executable,
                         arguments=['-m', 'test_tube_sorting.transfer_motion', 'insertion',
                                    '--transfer-config', str(transfer_file), *arguments],
                         output='screen')

        def after_insertion(done, done_context):
            if not succeeded(done, done_context, 'Insertion'):
                return []
            return [LogInfo(msg=f'Pipeline complete: barcode {payload} -> {cell}'),
                    EmitEvent(event=Shutdown(reason='One tube sorting sequence completed'))]

        return [LogInfo(msg=f'BARCODE {payload} -> {cell}; starting insertion'),
                RegisterEventHandler(OnProcessExit(target_action=insertion, on_exit=after_insertion)),
                insertion]

    return [
        LogInfo(msg=f'One-tube pipeline: grasp -> barcode -> insertion; scan CSV: {scan_csv}'),
        RegisterEventHandler(OnProcessExit(target_action=grasp, on_exit=after_grasp)),
        RegisterEventHandler(OnProcessExit(target_action=scanner, on_exit=after_scan)),
        *([RegisterEventHandler(OnProcessExit(target_action=monitor, on_exit=after_monitor)), monitor]
          if monitor is not None else []),
        grasp,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value=PathJoinSubstitution([
            FindPackageShare('test_tube_sorting'), 'config', 'sorting_pipeline.yaml']),
            description='Pipeline settings and barcode-to-slot mapping'),
        DeclareLaunchArgument('transfer_config_file', default_value=PathJoinSubstitution([
            FindPackageShare('test_tube_sorting'), 'config', 'transfer_speeds.yaml']),
            description='Speed profile for free transfers only'),
        DeclareLaunchArgument('return_home', default_value='true',
            description='Return home after insertion; false stops after release and retraction'),
        OpaqueFunction(function=launch_pipeline),
    ])
