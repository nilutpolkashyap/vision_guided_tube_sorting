"""TF and planning-scene support for the standalone insertion node."""
import time
from rclpy.time import Time
from . import image_geometry as hf
from .moveit_client import OMPL

BASE = 'base_link'

def tf_matrix(buffer, target, source, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            return hf.transform_to_matrix(buffer.lookup_transform(target, source, Time()).transform)
        except Exception:
            time.sleep(0.1)
    raise RuntimeError(f'no TF {target} <- {source}')

def add_table(moveit, settings):
    if settings['add_table_collision']:
        moveit.apply(world_objects=[moveit.box('table', settings['table_collision_position'],
                     [0, 0, 0, 1], settings['table_collision_size'])], check=False)
