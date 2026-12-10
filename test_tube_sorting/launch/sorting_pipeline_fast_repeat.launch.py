"""Four sorting cycles with faster free transfers and home only at the end."""
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, LogInfo, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def launch_cycles(context):
    count = int(LaunchConfiguration('cycles').perform(context))
    if count < 1:
        raise ValueError('cycles must be a positive integer')
    config = Path(LaunchConfiguration('config_file').perform(context)).expanduser().resolve()
    if not config.is_file():
        raise ValueError(f'Pipeline config does not exist: {config}')

    transfer = Path(LaunchConfiguration('transfer_config_file').perform(context)).expanduser().resolve()
    if not transfer.is_file():
        raise ValueError(f'Transfer speed config does not exist: {transfer}')

    def start_cycle(number):
        # Each child launch owns its Shutdown event. Including the launch in this
        # context would stop the entire batch after the first completed tube.
        # Separate launches also give every cycle fresh perception/scan state.
        final_cycle = number == count
        process = ExecuteProcess(
            cmd=[FindExecutable(name='ros2'), 'launch', 'test_tube_sorting',
                 'sorting_pipeline_fast.launch.py', f'config_file:={config}',
                 f'transfer_config_file:={transfer}',
                 f'return_home:={str(final_cycle).lower()}'],
            name=f'sorting_cycle_{number}', output='screen',
        )

        def after_cycle(event, event_context):
            if event_context.is_shutdown:
                return []
            if event.returncode != 0:
                raise RuntimeError(
                    f'Sorting cycle {number}/{count} failed (exit {event.returncode}); '
                    'remaining cycles cancelled')
            if number == count:
                return [LogInfo(msg=f'All {count} grasp/scan/insertion cycles completed'),
                        EmitEvent(event=Shutdown(reason='Requested sorting cycles completed'))]
            return [LogInfo(msg=f'Cycle {number}/{count} completed; returning to source ArUco for the next tube'),
                    *start_cycle(number + 1)]

        ending = 'home and stop' if final_cycle else 'retract -> next source ArUco hover'
        return [LogInfo(msg=f'SORTING CYCLE {number}/{count}: grasp -> scan -> insert -> {ending}'),
                RegisterEventHandler(OnProcessExit(target_action=process, on_exit=after_cycle)),
                process]

    return start_cycle(1)


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('cycles', default_value='4',
            description='Number of complete grasp/scan/insertion cycles'),
        DeclareLaunchArgument('config_file', default_value=PathJoinSubstitution([
            FindPackageShare('test_tube_sorting'), 'config', 'sorting_pipeline.yaml']),
            description='Reuse the existing pipeline settings, views and barcode mapping'),
        DeclareLaunchArgument('transfer_config_file', default_value=PathJoinSubstitution([
            FindPackageShare('test_tube_sorting'), 'config', 'transfer_speeds.yaml']),
            description='Speed profile for free transfers only'),
        OpaqueFunction(function=launch_cycles),
    ])
