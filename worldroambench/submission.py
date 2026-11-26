"""Bind numbered video submissions to an existing evaluation plan."""
from copy import deepcopy
import json
from pathlib import Path, PurePosixPath
import re

_VIDEO_SUFFIXES = frozenset(('.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v'))


def submission_id(case_id):
    parts = PurePosixPath(case_id).parts
    if len(parts) == 4:
        if parts[0] not in ('action_vision', 'physics', 'memory') or parts[1] not in ('1st_data', '3rd_data'):
            raise ValueError(f'Unsupported canonical case ID: {case_id}')
    elif len(parts) != 1:
        raise ValueError(f'Unsupported case ID: {case_id}')
    value = parts[-1]
    if not re.fullmatch(r'[0-9]{4}', value) or not 0 <= int(value) <= 1005:
        raise ValueError(f'Expected submission ID 0000–1005: {case_id}')
    return value


def scan_submission(directory):
    root = Path(directory).resolve()
    if not root.is_dir():
        raise ValueError(f'Submission directory does not exist: {root}')
    videos = {}
    for child in sorted(root.iterdir()):
        if child.name.startswith('.'):
            continue
        if not child.is_dir():
            raise ValueError(f'Expected a numbered case directory: {child}')
        key = submission_id(child.name)
        candidates = sorted(p for p in child.iterdir()
                            if p.is_file() and p.suffix.lower() in _VIDEO_SUFFIXES)
        if len(candidates) > 1:
            raise ValueError(f'Multiple submission videos for {key}: '
                             + ', '.join(p.name for p in candidates))
        if candidates:
            videos[key] = str(candidates[0].resolve())
    return videos


def require_video(videos, case_id):
    key = submission_id(case_id)
    if key not in videos:
        raise ValueError(f'Missing submission video for {key}')
    return videos[key]


def bind_submission(config, directory, config_dir):
    """Resolve job videos and route the same submission into owned recipes."""
    config = deepcopy(config)
    root = str(Path(directory).resolve())
    videos = scan_submission(root)
    identities = {}
    old_paths = {}
    missing = set()
    def resolve(raw):
        p = Path(raw)
        return str((p if p.is_absolute() else Path(config_dir)/p).resolve())
    for job in config['jobs']:
        key = submission_id(job['case_id'])
        if key in identities and identities[key] != job['case_id']:
            raise ValueError(f'Ambiguous canonical mapping for submission {key}')
        identities[key] = job['case_id']
        if key not in videos:
            missing.add(key)
            continue
        previous = job['inputs'].get('video')
        if previous:
            old_paths.setdefault(resolve(previous), set()).add(job['case_id'])
        job['inputs']['video'] = videos[key]
    if missing:
        raise ValueError('Missing submission videos: ' + ', '.join(sorted(missing)))
    if config['mode'] == 'end-to-end':
        for prep in config.get('preparations', []):
            argv = prep['argv']
            if len(argv) != 6 or argv[1:5] != ['-m', 'worldroambench', 'prepare', '--config']:
                raise ValueError('Submission preparation requires: PYTHON -m worldroambench '
                                 'prepare --config RECIPE; arbitrary commands are unsupported')
            recipe_path = resolve(argv[5])
            recipe = json.loads(Path(recipe_path).read_text())
            case_id = prep.get('case_id') or recipe.get('config', {}).get('case_id')
            if case_id is None and prep.get('inputs', {}).get('video'):
                matches = old_paths.get(resolve(prep['inputs']['video']), set())
                if len(matches) == 1:
                    case_id = next(iter(matches))
            if case_id is None:
                raise ValueError(f'Preparation {prep["name"]} requires case_id to bind a submission')
            key = submission_id(case_id)
            if identities.get(key) != case_id:
                raise ValueError(f'Preparation case is not in requested jobs: {case_id}')
            recipe_case = recipe.get('config', {}).get('case_id')
            if recipe_case is not None and recipe_case != case_id:
                raise ValueError(f'Preparation recipe case mismatch: {case_id}')
            prep['argv'] = argv[:5] + [recipe_path, '--submission-dir', root, '--case-id', case_id]
            prep.setdefault('inputs', {})['recipe'] = recipe_path
            prep['inputs']['video'] = require_video(videos, case_id)
    return config
