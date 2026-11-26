"""Optics quality-review requests and frame selection."""
import base64
import subprocess
import tempfile
from pathlib import Path
from ._fpv_review_baseline import _extract_frames

CASE_PROMPT = ("These are 3 frames (start/mid/end) from a generated video. "
               "Check if the video frames become BLACK, show HEAVY VISUAL ARTIFACTS "
               "(glitches, color corruption, nonsensical imagery), or the content "
               "COMPLETELY BREAKS DOWN. A normal scene that simply stops moving "
               "(static but clear image) is NOT degraded. Answer ONLY 'normal' or 'degraded'.")
FRAME_PROMPT = ("This is a single frame from a generated video. Judge the OVERALL optical/visual quality: "
                "Is it a clean, physically plausible render (consistent lighting and materials, no black frame, "
                "no heavy artifacts, glitches, color corruption, or nonsensical imagery)? "
                "A normal but static scene is fine. Answer ONLY 'normal' or 'degraded'.")


def _ask(client, paths, prompt):
    content = [{'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' +
               base64.b64encode(Path(p).read_bytes()).decode()}} for p in paths]
    content.append({'type': 'text', 'text': prompt})
    response = client.chat.completions.create(model='qwen3-vl-plus',
        messages=[{'role': 'user', 'content': content}], max_tokens=150, temperature=0)
    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError('Empty 0818 review response')
    return answer


def review_0818(video, raw, client):
    """Produce case degradation and individual N/A-frame quality evidence."""
    paths = _extract_frames(str(video), n=3)
    try:
        if len(paths) != 3:
            raise ValueError('0818 case review requires all three frames')
        answer = _ask(client, paths, CASE_PROMPT)
    finally:
        for path in paths:
            Path(path).unlink(missing_ok=True)
        for parent in {Path(p).parent for p in paths}:
            if parent.name.startswith('vlm_frames_') and not any(parent.iterdir()):
                parent.rmdir()
    case_review = {'degraded': 'degraded' in answer.lower(), 'response': answer}
    fine = (raw.get('details') or {}).get('tier2_fine') or {}
    quality = {}; evidence = []
    # Review frame quality even when the case is degraded.
    for frame in fine.get('per_frame', []):
        if not isinstance(frame, dict) or frame.get('score') is not None:
            continue
        with tempfile.TemporaryDirectory(prefix='wrb-optics-quality-') as directory:
            image = Path(directory)/'frame.png'
            index = frame['frame_idx']
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise ValueError('Quality review requires a nonnegative integer frame_idx')
            subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(video),
                            '-frames:v', '1', '-vf', f'select=eq(n\\,{index}),scale=640:-2', str(image)],
                           check=True, capture_output=True)
            if not image.is_file() or image.stat().st_size == 0:
                raise RuntimeError(f'Could not extract quality-review frame {index} from {video}')
            answer = _ask(client, [image], FRAME_PROMPT)
        normal = 'normal' in answer.lower() and 'degraded' not in answer.lower()
        quality[frame['frame_idx']] = normal
        evidence.append({'frame_idx': frame['frame_idx'], 'normal': normal, 'response': answer})
    return case_review, quality, evidence
