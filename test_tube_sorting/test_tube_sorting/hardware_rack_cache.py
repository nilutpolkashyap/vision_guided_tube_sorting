"""Persistent stationary rack snapshots, independent of ROS and model files."""
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import tempfile

import yaml

from .hardware_rack_geometry import rack_center_from_marker
from .rack_geometry import matrix_quaternion, poses_close, quaternion_pose_matrix


CONTEXT_KEYS = ('reference_frame', 'marker_frame', 'rack_frame', 'dictionary',
                'marker_id', 'marker_length', 'rack_plate_size',
                'rack_plate_bottom_heights', 'marker_center_height', 'marker_standoff')


def cache_context(parameters):
    return {key: parameters[key] for key in CONTEXT_KEYS}


def pose_values(matrix):
    return [float(matrix[i][3]) for i in range(3)]+matrix_quaternion(matrix)


def cache_document(marker, rack_marker_pose, context, stamp):
    return {'schema_version': 1, 'localized': True,
            'saved_at_utc': datetime.now(timezone.utc).isoformat(),
            'capture_stamp': {'sec': int(stamp.sec), 'nanosec': int(stamp.nanosec)},
            'context': context, 'marker_pose': pose_values(marker),
            'rack_center_pose': pose_values(rack_center_from_marker(marker, rack_marker_pose))}


def validate_cache(document, context, rack_marker_pose):
    if (not isinstance(document, dict) or document.get('schema_version') != 1 or
            document.get('localized') is not True):
        raise ValueError('No saved rack localization; run once with rescan_rack:=true')
    if document.get('context') != context:
        raise ValueError('Saved rack frames/marker/geometry differ from this config; use rescan_rack:=true')
    matrices = []
    for key in ['marker_pose', 'rack_center_pose']:
        values = document.get(key)
        if (not isinstance(values, list) or len(values) != 7 or
                any(type(v) not in [int, float] or not math.isfinite(v) for v in values)):
            raise ValueError(f'Invalid saved {key}; expected finite XYZ and XYZW quaternion')
        matrices.append(quaternion_pose_matrix(values))
    marker, rack = matrices
    if not poses_close(rack, rack_center_from_marker(marker, rack_marker_pose), 1e-6, 1e-6):
        raise ValueError('Saved marker and rack centre are inconsistent; use rescan_rack:=true')
    return marker, rack


def read_cache(filename, context, rack_marker_pose):
    path = Path(filename).expanduser()
    try:
        with path.open(encoding='utf-8') as stream:
            document = yaml.safe_load(stream)
        marker, rack = validate_cache(document, context, rack_marker_pose)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise ValueError(f'Cannot use rack cache {path}: {error}') from error
    return marker, rack, document


def write_cache(filename, document, context, rack_marker_pose):
    validate_cache(document, context, rack_marker_pose)
    # Resolve installed symlinks so --symlink-install updates the source YAML,
    # instead of replacing the installed link with a separate stale cache.
    path = Path(filename).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix=f'.{path.name}.', suffix='.tmp', delete=False) as stream:
            temporary = stream.name
            yaml.safe_dump(document, stream, sort_keys=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    return str(path)
