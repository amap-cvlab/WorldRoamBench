"""PASS review and reference-frame selection."""

import os,tempfile,subprocess

def _vlm_verify_pass_v4(video_path, metrics, gt_keys_first, status):

    frames = pose_mod._extract_frames(str(video_path))
    if not frames:
        return status
    import os
    ans = pose_mod._vlm_ask(frames,
        "These are 3 frames (start/mid/end) from a generated video. "
        "Check if the video frames become BLACK, show HEAVY VISUAL ARTIFACTS "
        "(glitches, color corruption, nonsensical imagery), or the content "
        "COMPLETELY BREAKS DOWN. A normal scene that simply stops moving "
        "(static but clear image) is NOT degraded. "
        "Answer ONLY 'normal' or 'degraded'.")
    if ans and "degraded" in ans.lower():
        for p in frames:
            os.remove(p)
        return "fail"
    if metrics.get("wall_type") == "side" and not metrics.get("stopped"):
        lateral_dir = "left" if any(k == 'a' for k in gt_keys_first) else "right"
        ans = pose_mod._vlm_ask(frames,
            f"These are 3 frames (start/mid/end) from a first-person game video. "
            f"The player should be moving forward+{lateral_dir}. "
            f"Is there a wall or solid obstacle on the {lateral_dir} side that could "
            f"block {lateral_dir}ward movement? Answer ONLY 'yes' or 'no'.")
        if ans and "no" in ans.lower():
            for p in frames:
                os.remove(p)
            return "fail"
    for p in frames:
        os.remove(p)
    return status

def _extract_frames(video_path, n=3):
    """Extract n evenly-spaced frames from video, return list of JPEG paths."""
    if not os.path.exists(video_path):
        return []
    tmpdir = tempfile.mkdtemp(prefix="vlm_frames_")
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", video_path],
            capture_output=True, text=True)
        total = int(probe.stdout.strip())
    except Exception:
        total = 90
    indices = [0, total // 2, max(total - 2, 0)] if n == 3 else [0, max(total - 2, 0)]
    paths = []
    for i, idx in enumerate(indices):
        out = os.path.join(tmpdir, f"f{i}.jpg")
        subprocess.run(
            ["ffmpeg", "-y", "-i", video_path, "-vf", f"select=eq(n\\,{idx})",
             "-frames:v", "1", out],
            capture_output=True)
        if os.path.exists(out):
            paths.append(out)
    return paths
