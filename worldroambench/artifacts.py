"""Versioned geometry artifacts with explicit input/configuration identity."""
import hashlib
import json
from pathlib import Path
import re
import uuid

import numpy as np


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def config_sha256(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _validate(arrays):
    poses, frames = arrays['cam_c2w'], arrays['frame_indices']
    if (poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) == 0
            or not np.isfinite(poses).all()
            or not np.allclose(poses[:, 3], [0, 0, 0, 1])):
        raise ValueError('Expected nonempty finite homogeneous c2w matrices')
    if (frames.shape != (len(poses),) or not np.issubdtype(frames.dtype, np.integer)
            or frames[0] < 0 or np.any(np.diff(frames) <= 0)):
        raise ValueError('Explicit, strictly increasing integer frame indices are required')
    for key in ('intrinsics', 'depths'):
        if key in arrays and not np.isfinite(arrays[key]).all():
            raise ValueError(f'Nonfinite {key}')
    if 'depths' in arrays and (arrays['depths'].ndim != 3 or len(arrays['depths']) != len(poses)):
        raise ValueError('Depths must have shape [N, H, W] aligned with pose frames')


def import_geometry(source, destination, *, format, pose_source, video_sha256,
                    frame_indices, config, intrinsics_path=None):
    """Import a supported layout into an immutable artifact directory."""
    if format not in ('megasam_npz_v1', 'vipe_pose_npz_v1'):
        raise ValueError(f'Unsupported legacy format: {format}')
    if not pose_source or not re.fullmatch('[0-9a-f]{64}', video_sha256):
        raise ValueError('pose_source and video SHA-256 are required')
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    source_hash = file_sha256(source)
    with np.load(source, allow_pickle=False) as old:
        pose_key = 'cam_c2w' if format == 'megasam_npz_v1' else 'data'
        if pose_key not in old:
            raise ValueError(f'{format} requires {pose_key}')
        arrays = {'cam_c2w': old[pose_key], 'frame_indices': np.asarray(frame_indices)}
        if format == 'megasam_npz_v1':
            for src, dst in [('intrinsic', 'intrinsics'), ('depths', 'depths')]:
                if src in old:
                    arrays[dst] = old[src]
    if source_hash != file_sha256(source):
        raise ValueError('Source changed during import')
    provenance = {'source_sha256': source_hash, 'source_format': format}
    if intrinsics_path is not None:
        if format != 'vipe_pose_npz_v1':
            raise ValueError('Separate intrinsics apply only to the ViPE layout')
        with np.load(intrinsics_path, allow_pickle=False) as intr:
            arrays['intrinsics'] = intr['data']
        provenance['intrinsics_sha256'] = file_sha256(intrinsics_path)
    _validate(arrays)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(destination.name + '.partial-' + uuid.uuid4().hex)
    staging.mkdir()
    np.savez_compressed(staging/'geometry.npz', **arrays)
    metadata = {
        'schema_version': 1, 'kind': 'geometry', 'coordinate_convention': 'camera_to_world',
        'video_sha256': video_sha256, 'pose_source': pose_source, 'config': config,
        'config_sha256': config_sha256(config), 'provenance': provenance,
        'files': {'geometry.npz': file_sha256(staging/'geometry.npz')},
    }
    (staging/'artifact.json').write_text(json.dumps(metadata, indent=2, allow_nan=False))
    staging.rename(destination)
    return metadata


def load_geometry(directory, *, video_sha256, pose_source=None, config=None):
    """Validate compatibility and content before returning geometry arrays."""
    directory = Path(directory)
    meta = json.loads((directory/'artifact.json').read_text())
    if (meta.get('schema_version') != 1 or meta.get('kind') != 'geometry'
            or meta.get('coordinate_convention') != 'camera_to_world'):
        raise ValueError('Unsupported geometry contract')
    if meta.get('video_sha256') != video_sha256:
        raise ValueError('Artifact belongs to a different video')
    if pose_source is not None and meta.get('pose_source') != pose_source:
        raise ValueError('Pose source does not match the requested protocol')
    if meta.get('config_sha256') != config_sha256(meta['config']):
        raise ValueError('Corrupt configuration identity')
    if config is not None and meta['config_sha256'] != config_sha256(config):
        raise ValueError('Artifact configuration does not match')
    path = directory/'geometry.npz'
    if meta.get('files', {}).get('geometry.npz') != file_sha256(path):
        raise ValueError('Geometry checksum mismatch')
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    _validate(arrays)
    return arrays, meta
