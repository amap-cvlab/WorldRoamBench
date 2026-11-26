"""Symmetric turning-point selection."""

import os,json,logging

import numpy as np

from pathlib import Path

from typing import Dict,List,Optional,Tuple

logger=logging.getLogger(__name__)

from ._memory_action_turning_baseline import evaluate_single_sample_pipeline, _format_action_label, find_pose_npz_in_sample, load_est_poses, load_gt_actions as _orig_load_gt_actions, TRANS_NAMES, ROTATE_NAMES


def _expand_gt_arrays_to_length(
    trans_labels: np.ndarray,
    rotate_labels: np.ndarray,
    combined_labels: np.ndarray,
    target_len: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_orig = len(trans_labels)
    if target_len <= n_orig or n_orig == 0:
        return trans_labels, rotate_labels, combined_labels
    idx = (np.arange(target_len, dtype=np.int64) * n_orig // target_len)
    np.clip(idx, 0, n_orig - 1, out=idx)
    return trans_labels[idx], rotate_labels[idx], combined_labels[idx]

def load_gt_actions_expanded(json_path, vipe_tag=""):
    gt_trans, gt_rotate, gt_combined, detected_format = _orig_load_gt_actions(json_path)

    json_path = Path(json_path)
    sample_dir = json_path.parent
    pose_npz = find_pose_npz_in_sample(sample_dir, vipe_tag)
    if pose_npz is None:
        return gt_trans, gt_rotate, gt_combined, detected_format

    try:
        npz = np.load(pose_npz)
        target_len = int(npz["data"].shape[0])
    except Exception:
        return gt_trans, gt_rotate, gt_combined, detected_format

    if target_len <= len(gt_trans):
        return gt_trans, gt_rotate, gt_combined, detected_format

    gt_trans, gt_rotate, gt_combined = _expand_gt_arrays_to_length(
        gt_trans, gt_rotate, gt_combined, target_len
    )
    return gt_trans, gt_rotate, gt_combined, detected_format

_OPPOSITE_LABEL = {0: 0, 1: 2, 2: 1, 3: 4, 4: 3, 5: 8, 6: 7, 7: 6, 8: 5}

def _opposite_label(label: int) -> int:
    return _OPPOSITE_LABEL.get(int(label), int(label))

def _is_opposite_action(t1: int, r1: int, t2: int, r2: int) -> bool:
    return _opposite_label(t1) == int(t2) and _opposite_label(r1) == int(r2)

def _segment_action_runs(gt_trans: np.ndarray, gt_rotate: np.ndarray) -> List[dict]:
    runs = []
    n = len(gt_trans)
    i = 0
    while i < n:
        t, r = int(gt_trans[i]), int(gt_rotate[i])
        if t == 0 and r == 0:
            i += 1
            continue
        j = i + 1
        while j < n and int(gt_trans[j]) == t and int(gt_rotate[j]) == r:
            j += 1
        runs.append({"trans": t, "rotate": r, "start": i, "end": j - 1, "length": j - i})
        i = j
    return runs

def _find_symmetric_split(runs: List[dict], mid_frame=None, search_radius=None):
    n = len(runs)
    if n < 2:
        return None, 0
    use_window = (mid_frame is not None) and (search_radius is not None)
    best_K = None
    best_matches = -1
    best_balance = -1.0
    best_center_dist = float("inf")
    mid = n / 2.0

    for K in range(1, n):
        if use_window:
            gap_mid = (runs[K - 1]["end"] + runs[K]["start"]) / 2.0
            if abs(gap_mid - mid_frame) > search_radius:
                continue
        max_pairs = min(K, n - K)
        matches = 0
        for i in range(max_pairs):
            a = runs[K - 1 - i]
            b = runs[K + i]
            if _is_opposite_action(a["trans"], a["rotate"], b["trans"], b["rotate"]):
                matches += 1
            else:
                break
        if matches <= 0:
            continue
        balance = min(K, n - K) / max(K, n - K)
        center_dist = abs(K - mid)
        better = False
        if matches > best_matches:
            better = True
        elif matches == best_matches:
            if balance > best_balance + 1e-9:
                better = True
            elif abs(balance - best_balance) < 1e-9 and center_dist < best_center_dist:
                better = True
        if better:
            best_K = K
            best_matches = matches
            best_balance = balance
            best_center_dist = center_dist

    if best_K is None:
        return None, 0
    return best_K, best_matches


_TRANS_PARTS = {"forward", "backward", "left", "right"}

_ROTATE_PARTS = {"yaw_left", "yaw_right", "pitch_up", "pitch_down"}

_TRANS_NAME_TO_LABEL = {v: k for k, v in TRANS_NAMES.items() if v != "static"}

_ROTATE_NAME_TO_LABEL = {v: k for k, v in ROTATE_NAMES.items() if v != "static"}

def _parse_action_string(s: Optional[str]) -> Tuple[int, int]:
    if s is None or s == "no_op" or s == "static":
        return 0, 0
    trans_buf = []
    rotate_buf = []
    for p in s.split("+"):
        if p in _TRANS_PARTS:
            trans_buf.append(p)
        elif p in _ROTATE_PARTS:
            rotate_buf.append(p)
    trans_name = "+".join(trans_buf)
    rotate_name = "+".join(rotate_buf)
    return (
        _TRANS_NAME_TO_LABEL.get(trans_name, 0),
        _ROTATE_NAME_TO_LABEL.get(rotate_name, 0),
    )

def _detect_symmetric_split_from_pipeline_frames(frames: List[dict], search_radius=None) -> dict:
    base = {
        "forward_end_frame": None,
        "backward_start_frame": None,
        "gap_frames": 0,
        "matched_pairs": 0,
        "split_index": None,
    }
    if not frames:
        return base
    n = len(frames)
    trans_arr = np.zeros(n, dtype=np.int64)
    rotate_arr = np.zeros(n, dtype=np.int64)
    for i, f in enumerate(frames):
        t, r = _parse_action_string(f.get("smooth_partial_action"))
        trans_arr[i] = t
        rotate_arr[i] = r

    runs_by_index = _segment_action_runs(trans_arr, rotate_arr)
    if not runs_by_index:
        return base

    runs = []
    for r in runs_by_index:
        runs.append({
            "trans": r["trans"], "rotate": r["rotate"],
            "start": int(frames[r["start"]]["frame_idx"]),
            "end": int(frames[r["end"]]["frame_idx"]),
            "length": r["length"],
        })

    mid_frame = float(frames[n // 2].get("frame_idx", n // 2))
    K, matched = _find_symmetric_split(
        runs,
        mid_frame=mid_frame if search_radius is not None else None,
        search_radius=search_radius,
    )
    if K is None:
        return base

    forward_end_run = runs[K - 1]
    backward_start_run = runs[K]
    base.update({
        "forward_end_frame": forward_end_run["end"],
        "backward_start_frame": backward_start_run["start"],
        "gap_frames": max(0, backward_start_run["start"] - forward_end_run["end"] - 1),
        "matched_pairs": matched,
        "split_index": K,
    })
    return base

def detect_turning_point(
    sample_dir: Path,
    vipe_tag: str,
    window_size: int = 51,
    search_radius: int = 95,
) -> Optional[dict]:

    from . import _memory_action_turning_baseline as _pftap

    orig_fn = _pftap.load_gt_actions
    _pftap.load_gt_actions = lambda path: load_gt_actions_expanded(path, vipe_tag)

    try:
        action_json = sample_dir / "action.json"
        if not action_json.exists():
            return None

        pipeline_result = evaluate_single_sample_pipeline(
            sample_dir,
            pipeline_tag=vipe_tag,
            window_size=window_size,
            turning_point_search_radius=search_radius,
        )

        if pipeline_result is None:
            return None

        pipeline_frames = pipeline_result.get("frames", [])

        pipeline_split = _detect_symmetric_split_from_pipeline_frames(
            pipeline_frames, search_radius=search_radius,
        )
        pipe_fwd_end = pipeline_split["forward_end_frame"]
        pipe_bwd_start = pipeline_split["backward_start_frame"]

        if pipe_fwd_end is not None and pipe_bwd_start is not None:
            forward_end = pipe_fwd_end
            backward_start = pipe_bwd_start
            source = "pipeline"
        else:
            total_frames = pipeline_result.get("num_frames_evaluated", 0)
            forward_end = total_frames // 2
            backward_start = forward_end + 1
            source = "mid_fallback"

        return {
            "forward_end": forward_end,
            "backward_start": backward_start,
            "source": source,
            "action_acc": pipeline_result.get("action_acc", 0),
            "precision_acc": pipeline_result.get("precision_acc", 0),
            "accuracy_after_smooth": pipeline_result.get("accuracy_after_smooth", 0),
            "matched_pairs": pipeline_split.get("matched_pairs", 0),
            "gap_frames": pipeline_split.get("gap_frames", 0),
            "num_frames_evaluated": pipeline_result.get("num_frames_evaluated", 0),
        }
    finally:
        _pftap.load_gt_actions = orig_fn

def get_action_split(case_dir):
    action_path = os.path.join(case_dir, "action.json")
    with open(action_path) as f:
        actions = json.load(f)['actions']
    keys = [a['keys'][0] for a in actions]
    forward_end = len(keys) - 1
    for i in range(1, len(keys)):
        if keys[i] != keys[0]:
            forward_end = i - 1
            break
    backward_start = forward_end + 1
    return forward_end, backward_start, len(keys)
