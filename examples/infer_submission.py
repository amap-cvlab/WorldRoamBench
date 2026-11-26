"""Inference template: implement generate_video() with your own video model.

This is a submission-format example, not a bundled inference model. It does
not run evaluation or download weights. Run from the repository root:

    python examples/infer_submission.py --base-bank /your/path/data/base-bank \
        --metainfo /your/path/data/metainfo --submission-dir /your/path/data/my-model-videos
"""
import argparse
import json
from pathlib import Path, PurePosixPath
import re


def generate_video(*, first_frame, actions, total_time, output_path):
    """Replace this function with your model's inference and MP4 export.

    Pseudocode (the model interface depends on your implementation):
        image = load_image(first_frame)
        frames = model.generate(
            initial_image=image,
            action_schedule=actions,
            duration_seconds=total_time,
        )
        save_mp4(frames, output_path, fps=YOUR_MODEL_OUTPUT_FPS)

    actions is the ordered list from the bank's action.json, including keys
    and durations in seconds. Preserve the requested temporal order/duration.
    Export a decodable video with accurate FPS metadata. Do not copy ground
    truth videos, masks, poses, or scoring artifacts into the submission.
    """
    raise NotImplementedError('Implement generate_video() with your own model before running this template.')


def inference_cases(base_bank, metainfo):
    """Use the official catalog mapping, never enumeration order as the ID."""
    base_bank = Path(base_bank).resolve()
    rows = json.loads((Path(metainfo)/'cases.json').read_text())
    cases = {}
    for row in rows:
        case_id = row['case_id']
        parts = PurePosixPath(case_id).parts
        if (len(parts) != 4 or parts[0] not in ('action_vision', 'physics', 'memory')
                or parts[1] not in ('1st_data', '3rd_data') or '..' in parts):
            raise ValueError(f'Invalid canonical case ID: {case_id}')
        key = parts[-1]
        if not re.fullmatch(r'[0-9]{4}', key) or not 0 <= int(key) <= 1005:
            raise ValueError(f'Invalid submission ID: {key}')
        if key in cases:
            raise ValueError(f'Duplicate submission ID: {key}')
        case_dir = (base_bank/case_id).resolve()
        if not case_dir.is_relative_to(base_bank):
            raise ValueError(f'Case path escapes the base bank: {case_id}')
        first_frame = case_dir/'first_frame.png'
        action_path = case_dir/'action.json'
        if not first_frame.is_file() or not action_path.is_file():
            raise FileNotFoundError(f'Missing first_frame.png or action.json: {case_dir}')
        schedule = json.loads(action_path.read_text())
        cases[key] = {'first_frame': first_frame, 'actions': schedule['actions'],
                      'total_time': schedule['total_time']}
    expected = {f'{i:04d}' for i in range(1006)}
    if set(cases) != expected:
        raise ValueError('Use the complete official catalog covering IDs 0000–1005.')
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-bank', required=True, type=Path)
    parser.add_argument('--metainfo', required=True, type=Path)
    parser.add_argument('--submission-dir', required=True, type=Path)
    args = parser.parse_args()
    cases = inference_cases(args.base_bank, args.metainfo)
    root = args.submission_dir.resolve()
    # A new destination prevents mixing model runs or overwriting old videos.
    if root.exists() and any(root.iterdir()):
        raise ValueError('Use a new or empty submission directory for this inference run.')
    for case_id, inputs in sorted(cases.items()):
        output = root/case_id/'video.mp4'
        output.parent.mkdir(parents=True, exist_ok=True)
        generate_video(**inputs, output_path=output)
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError(f'Model did not export a video: {output}')
        print(f'Generated {case_id}: {output}')


if __name__ == '__main__':
    main()
