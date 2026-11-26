"""Validate the fixed ViPE source and its native build."""
import hashlib
import json
from pathlib import Path

REVISION = '16b53a205cdc8ffbe02175fd1b79f06174bd5621'
ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'third_party/vipe'

# Preserve the build ID for this unchanged source snapshot.
_BUILD_IDS = {
    '9828374814f8558d0da51ebe02288be6e0664e948a1ed4b8600cd6bcd9e8d0bd':
        'a932b9a1db40e01bc25f0b368b50af2672f306a0c9f4a4f3d0d76746660d7733',
}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_source(source=None):
    source = Path(source or SOURCE).resolve()
    if source != SOURCE.resolve():
        raise ValueError('ViPE source is fixed by WorldRoamBench; custom source trees are unsupported.')
    entry = json.loads((ROOT / 'third_party/manifest.json').read_text())['vipe']
    if entry['revision'] != REVISION:
        raise RuntimeError('Unexpected ViPE revision in the source manifest.')
    for name, digest in entry['files'].items():
        path = source / name
        if not path.is_file() or _sha(path) != digest:
            raise RuntimeError(f'Pinned ViPE source differs: {name}')
    identity = {key: entry[key] for key in ('revision', 'files')}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return _BUILD_IDS.get(fingerprint, fingerprint)


def record_build():
    fingerprint = verify_source()
    binaries = sorted(SOURCE.glob('vipe_ext*.so'))
    if len(binaries) != 1:
        raise RuntimeError('Expected one freshly built ViPE native extension.')
    (SOURCE / 'wrb-build.json').write_text(json.dumps({
        'revision': REVISION, 'source_sha256': fingerprint,
        'extension': binaries[0].name, 'extension_sha256': _sha(binaries[0])}, indent=2))


def verify_build(source=None):
    fingerprint = verify_source(source)
    marker = SOURCE / 'wrb-build.json'
    if not marker.is_file():
        raise RuntimeError('Rebuild pinned ViPE with scripts/setup_pose_env.sh --backend vipe.')
    build = json.loads(marker.read_text())
    binary = SOURCE / build['extension']
    if (build['revision'] != REVISION or build['source_sha256'] != fingerprint
            or binary.parent.resolve() != SOURCE.resolve() or not binary.is_file()
            or _sha(binary) != build['extension_sha256']):
        raise RuntimeError('ViPE native extension does not match the pinned source; rebuild it.')
    return binary.resolve()
