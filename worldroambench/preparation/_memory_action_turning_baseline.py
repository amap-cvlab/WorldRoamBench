import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import torch
logger = logging.getLogger(__name__)
MOVE_NORM_THRESHOLDS = [0.002, 0.005, 0.01]
ROT_THRESHOLD = 0.2
TRANS_NAMES = {0: 'static', 1: 'forward', 2: 'backward', 3: 'right', 4: 'left', 5: 'forward+right', 6: 'forward+left', 7: 'backward+right', 8: 'backward+left'}
ROTATE_NAMES = {0: 'static', 1: 'yaw_right', 2: 'yaw_left', 3: 'pitch_up', 4: 'pitch_down', 5: 'yaw_right+pitch_up', 6: 'yaw_right+pitch_down', 7: 'yaw_left+pitch_up', 8: 'yaw_left+pitch_down'}

def load_est_poses(est_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load estimated c2w poses from ViPE .npz output."""
    est_path = Path(est_path)
    if est_path.is_dir():
        npz_files = list(est_path.glob('pose/*.npz'))
        if not npz_files:
            npz_files = list(est_path.glob('*.npz'))
        if not npz_files:
            raise FileNotFoundError(f'No .npz pose files found in {est_path}')
        est_path = npz_files[0]
        logger.info(f'Auto-detected pose file: {est_path}')
    data = np.load(est_path)
    poses = data['data']
    inds = data['inds'] if 'inds' in data else np.arange(poses.shape[0])
    return (inds, poses)

def find_pose_npz_in_sample(sample_dir: Path, pipeline_tag: str='') -> Optional[Path]:
    """Find ViPE pose .npz file under sample_dir/*/pose/*.npz."""
    candidates = sorted(sample_dir.glob('*/pose/*.npz'))
    if pipeline_tag:
        expected_dir = f'video_pred_vipe_results_{pipeline_tag}'
    else:
        expected_dir = 'video_pred_vipe_results'
    filtered = [p for p in candidates if p.parent.parent.name == expected_dir]
    if filtered:
        return filtered[0]
    return candidates[0] if candidates else None

def _decompose_action(trans_label: int, rotate_label: int):
    """Decompose composite action labels into individual component sets."""
    trans_components = set()
    rotate_components = set()
    if trans_label in (1, 5, 6):
        trans_components.add('forward')
    if trans_label in (2, 7, 8):
        trans_components.add('backward')
    if trans_label in (3, 5, 7):
        trans_components.add('right')
    if trans_label in (4, 6, 8):
        trans_components.add('left')
    if rotate_label in (1, 5, 6):
        rotate_components.add('yaw_right')
    if rotate_label in (2, 7, 8):
        rotate_components.add('yaw_left')
    if rotate_label in (3, 5, 7):
        rotate_components.add('pitch_up')
    if rotate_label in (4, 6, 8):
        rotate_components.add('pitch_down')
    return (trans_components, rotate_components)


def _format_action_label(trans_label: int, rotate_label: int) -> str:
    """Convert numeric trans/rotate labels to a human-readable combined action string."""
    parts = []
    trans_name = TRANS_NAMES.get(trans_label, '')
    rotate_name = ROTATE_NAMES.get(rotate_label, '')
    if trans_name and trans_name != 'static':
        parts.append(trans_name)
    if rotate_name and rotate_name != 'static':
        parts.append(rotate_name)
    return '+'.join(parts) if parts else 'no_op'

def _keys_to_labels(keys: list) -> Tuple[int, int]:
    """Convert pressed keys to (trans_label, rotate_label). Matrix-Game convention."""
    key_set = set(keys)
    forward = 'w' in key_set
    backward = 's' in key_set
    left = 'a' in key_set
    right = 'd' in key_set
    if forward and right:
        trans_label = 5
    elif forward and left:
        trans_label = 6
    elif backward and right:
        trans_label = 7
    elif backward and left:
        trans_label = 8
    elif forward:
        trans_label = 1
    elif backward:
        trans_label = 2
    elif right:
        trans_label = 3
    elif left:
        trans_label = 4
    else:
        trans_label = 0
    yaw_right = 'l' in key_set
    yaw_left = 'j' in key_set
    pitch_up = 'i' in key_set
    pitch_down = 'k' in key_set
    if yaw_right and pitch_up:
        rotate_label = 5
    elif yaw_right and pitch_down:
        rotate_label = 6
    elif yaw_left and pitch_up:
        rotate_label = 7
    elif yaw_left and pitch_down:
        rotate_label = 8
    elif yaw_right:
        rotate_label = 1
    elif yaw_left:
        rotate_label = 2
    elif pitch_up:
        rotate_label = 3
    elif pitch_down:
        rotate_label = 4
    else:
        rotate_label = 0
    return (trans_label, rotate_label)

def _worldplay_entry_to_labels(entry: dict) -> Tuple[int, int]:
    """Convert HY-WorldPlay data entry to (trans_label, rotate_label)."""
    forward = entry.get('ws', 0) == 1
    left = entry.get('ad', 0) == 1
    right = entry.get('ad', 0) == 2
    if forward and right:
        trans_label = 5
    elif forward and left:
        trans_label = 6
    elif forward:
        trans_label = 1
    elif right:
        trans_label = 3
    elif left:
        trans_label = 4
    else:
        trans_label = 0
    yaw_left = entry.get('lr', 0) == 1
    yaw_right = entry.get('lr', 0) == 2
    pitch_up = entry.get('ud', 0) == 1
    pitch_down = entry.get('ud', 0) == 2
    if yaw_right and pitch_up:
        rotate_label = 5
    elif yaw_right and pitch_down:
        rotate_label = 6
    elif yaw_left and pitch_up:
        rotate_label = 7
    elif yaw_left and pitch_down:
        rotate_label = 8
    elif yaw_right:
        rotate_label = 1
    elif yaw_left:
        rotate_label = 2
    elif pitch_up:
        rotate_label = 3
    elif pitch_down:
        rotate_label = 4
    else:
        rotate_label = 0
    return (trans_label, rotate_label)

def load_gt_actions(json_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Load GT actions from action.json with automatic format detection."""
    with open(json_path, 'r') as f:
        data = json.load(f)
    trans_labels = []
    rotate_labels = []
    if 'actions' in data:
        detected_format = 'matrix_game'
        actions = sorted(data['actions'], key=lambda x: x['action_id'])
        for action in actions:
            (trans_label, rotate_label) = _keys_to_labels(action.get('keys', []))
            trans_labels.append(trans_label)
            rotate_labels.append(rotate_label)
    elif 'data' in data:
        detected_format = 'hy_worldplay'
        entries = sorted(data['data'], key=lambda x: x.get('time', 0))
        for entry in entries:
            (trans_label, rotate_label) = _worldplay_entry_to_labels(entry)
            trans_labels.append(trans_label)
            rotate_labels.append(rotate_label)
    else:
        raise ValueError(f"Unrecognized action.json format in {json_path}. Expected 'actions' or 'data' key. Found: {list(data.keys())}")
    trans_labels = np.array(trans_labels, dtype=np.int64)
    rotate_labels = np.array(rotate_labels, dtype=np.int64)
    combined_labels = trans_labels * 9 + rotate_labels
    return (trans_labels, rotate_labels, combined_labels, detected_format)

def camera_pose_to_discrete_action(camera_poses_w2c: torch.Tensor, move_norm_valid: float, rot_threshold: float) -> torch.Tensor:
    """Convert w2c camera poses to discrete action labels."""
    num_frames = camera_poses_w2c.shape[0]
    device = camera_poses_w2c.device
    c2ws = torch.inverse(camera_poses_w2c)
    c2w_inv_prev = torch.inverse(c2ws[:-1])
    relative_c2w = torch.zeros_like(c2ws)
    relative_c2w[0] = c2ws[0]
    relative_c2w[1:] = torch.bmm(c2w_inv_prev, c2ws[1:])
    trans_one_hot = torch.zeros((num_frames, 4), dtype=torch.int32, device=device)
    rotate_one_hot = torch.zeros((num_frames, 4), dtype=torch.int32, device=device)
    for i in range(1, num_frames):
        move_dirs = relative_c2w[i, :3, 3]
        move_norms = torch.norm(move_dirs)
        if move_norms > move_norm_valid:
            move_norm_dirs = torch.clamp(move_dirs / move_norms, -1.0, 1.0)
            trans_angles_deg = torch.acos(move_norm_dirs) * (180.0 / torch.pi)
            if trans_angles_deg[2] < 60:
                trans_one_hot[i, 0] = 1
            elif trans_angles_deg[2] > 120:
                trans_one_hot[i, 1] = 1
            if trans_angles_deg[0] < 60:
                trans_one_hot[i, 2] = 1
            elif trans_angles_deg[0] > 120:
                trans_one_hot[i, 3] = 1
        rotation_matrix = relative_c2w[i, :3, :3]
        sy = torch.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
        if sy > 1e-06:
            pitch = torch.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
            yaw = torch.atan2(-rotation_matrix[2, 0], sy)
        else:
            pitch = torch.atan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
            yaw = torch.atan2(-rotation_matrix[2, 0], sy)
        rot_angles_deg = torch.stack([pitch, yaw]) * (180.0 / torch.pi)
        if rot_angles_deg[1] > rot_threshold:
            rotate_one_hot[i, 0] = 1
        elif rot_angles_deg[1] < -rot_threshold:
            rotate_one_hot[i, 1] = 1
        if rot_angles_deg[0] > rot_threshold:
            rotate_one_hot[i, 2] = 1
        elif rot_angles_deg[0] < -rot_threshold:
            rotate_one_hot[i, 3] = 1
    onehot_to_label = {(0, 0, 0, 0): 0, (1, 0, 0, 0): 1, (0, 1, 0, 0): 2, (0, 0, 1, 0): 3, (0, 0, 0, 1): 4, (1, 0, 1, 0): 5, (1, 0, 0, 1): 6, (0, 1, 1, 0): 7, (0, 1, 0, 1): 8}
    trans_labels = torch.zeros(num_frames, dtype=torch.long, device=device)
    rotate_labels = torch.zeros(num_frames, dtype=torch.long, device=device)
    for i in range(num_frames):
        trans_tuple = tuple(trans_one_hot[i].tolist())
        if trans_tuple in onehot_to_label:
            trans_labels[i] = onehot_to_label[trans_tuple]
        rotate_tuple = tuple(rotate_one_hot[i].tolist())
        if rotate_tuple in onehot_to_label:
            rotate_labels[i] = onehot_to_label[rotate_tuple]
    return trans_labels * 9 + rotate_labels

def compute_action_accuracy(est_poses_c2w: np.ndarray, est_inds: np.ndarray, gt_trans_labels: np.ndarray, gt_rotate_labels: np.ndarray, gt_combined_labels: np.ndarray) -> dict:
    """Compute action accuracy between ViPE-estimated actions and GT."""
    est_w2c = torch.from_numpy(np.linalg.inv(est_poses_c2w)).float()
    per_threshold_results = {}
    all_accuracies = []
    all_pred_combined = []
    for threshold in MOVE_NORM_THRESHOLDS:
        pred_combined = camera_pose_to_discrete_action(est_w2c, move_norm_valid=threshold, rot_threshold=ROT_THRESHOLD)
        pred_combined_valid = pred_combined[1:]
        valid_est_inds = est_inds[1:]
        mask = valid_est_inds < len(gt_combined_labels)
        matched_pred = pred_combined_valid[mask]
        matched_gt = torch.from_numpy(gt_combined_labels[valid_est_inds[mask]]).long()
        if len(matched_pred) == 0:
            continue
        action_acc = torch.mean((matched_pred == matched_gt).float()).item()
        all_accuracies.append(action_acc)
        all_pred_combined.append((pred_combined_valid, valid_est_inds, mask))
        per_threshold_results[f'action_acc_thresh_{threshold}'] = action_acc
    if not all_accuracies:
        return {'error': 'No valid frames to evaluate'}
    best_idx = int(np.argmax(all_accuracies))
    best_threshold = MOVE_NORM_THRESHOLDS[best_idx]
    best_action_acc = all_accuracies[best_idx]
    (pred_combined_valid, valid_est_inds, mask) = all_pred_combined[best_idx]
    matched_pred = pred_combined_valid[mask]
    matched_est_inds = valid_est_inds[mask]
    matched_gt_combined = torch.from_numpy(gt_combined_labels[matched_est_inds]).long()
    matched_gt_trans = torch.from_numpy(gt_trans_labels[matched_est_inds]).long()
    matched_gt_rotate = torch.from_numpy(gt_rotate_labels[matched_est_inds]).long()
    pred_trans = matched_pred // 9
    pred_rotate = matched_pred % 9
    trans_acc = torch.mean((pred_trans == matched_gt_trans).float()).item()
    rotate_acc = torch.mean((pred_rotate == matched_gt_rotate).float()).item()
    fine_action_acc = (trans_acc + rotate_acc) / 2.0
    num_evaluated = int(mask.sum())
    precision_match_count = 0
    precision_trans_match_count = 0
    precision_rotate_match_count = 0
    for i in range(num_evaluated):
        frame_idx = int(matched_est_inds[i])
        gt_t = int(gt_trans_labels[frame_idx])
        gt_r = int(gt_rotate_labels[frame_idx])
        pd_t = int(pred_trans[i].item())
        pd_r = int(pred_rotate[i].item())
        (gt_trans_comp, gt_rotate_comp) = _decompose_action(gt_t, gt_r)
        (pd_trans_comp, pd_rotate_comp) = _decompose_action(pd_t, pd_r)
        if gt_trans_comp.issubset(pd_trans_comp) and gt_rotate_comp.issubset(pd_rotate_comp):
            precision_match_count += 1
        if gt_trans_comp.issubset(pd_trans_comp):
            precision_trans_match_count += 1
        if gt_rotate_comp.issubset(pd_rotate_comp):
            precision_rotate_match_count += 1
    precision_acc = precision_match_count / num_evaluated if num_evaluated > 0 else 0.0
    precision_trans_acc = precision_trans_match_count / num_evaluated if num_evaluated > 0 else 0.0
    precision_rotate_acc = precision_rotate_match_count / num_evaluated if num_evaluated > 0 else 0.0
    per_frame_details = []
    for i in range(num_evaluated):
        frame_idx = int(matched_est_inds[i])
        gt_action_str = _format_action_label(int(matched_gt_trans[i].item()), int(matched_gt_rotate[i].item()))
        pred_action_str = _format_action_label(int(pred_trans[i].item()), int(pred_rotate[i].item()))
        per_frame_details.append({'frame_idx': frame_idx, 'gt_action': gt_action_str, 'pred_action': pred_action_str, 'match': bool(matched_pred[i] == matched_gt_combined[i]), 'gt_trans': TRANS_NAMES.get(int(matched_gt_trans[i].item()), 'unknown'), 'pred_trans': TRANS_NAMES.get(int(pred_trans[i].item()), 'unknown'), 'trans_match': bool(pred_trans[i] == matched_gt_trans[i]), 'gt_rotate': ROTATE_NAMES.get(int(matched_gt_rotate[i].item()), 'unknown'), 'pred_rotate': ROTATE_NAMES.get(int(pred_rotate[i].item()), 'unknown'), 'rotate_match': bool(pred_rotate[i] == matched_gt_rotate[i])})
    gt_trans_distribution = {}
    gt_rotate_distribution = {}
    for detail in per_frame_details:
        gt_trans_distribution[detail['gt_trans']] = gt_trans_distribution.get(detail['gt_trans'], 0) + 1
        gt_rotate_distribution[detail['gt_rotate']] = gt_rotate_distribution.get(detail['gt_rotate'], 0) + 1
    return {'action_acc': best_action_acc, 'fine_action_acc': fine_action_acc, 'precision_acc': precision_acc, 'precision_trans_acc': precision_trans_acc, 'precision_rotate_acc': precision_rotate_acc, 'trans_acc': trans_acc, 'rotate_acc': rotate_acc, 'best_threshold': best_threshold, 'per_threshold': per_threshold_results, 'num_frames_evaluated': num_evaluated, 'gt_trans_distribution': gt_trans_distribution, 'gt_rotate_distribution': gt_rotate_distribution, 'per_frame_details': per_frame_details}

def action_to_components(action_str: str) -> Set[str]:
    """Parse an action string like 'forward+right+yaw_left' into component set."""
    if not action_str or action_str == 'no_op':
        return set()
    return set(action_str.split('+'))

def pred_covers_gt(gt_action: str, pred_action: str) -> bool:
    """Check if pred_action contains all components of gt_action."""
    return action_to_components(gt_action).issubset(action_to_components(pred_action))

def assign_pseudo_label(pred_action: str, gt_action_set: Set[str]) -> Optional[str]:
    """Find the gt_action that pred_action covers. Returns None if none covered."""
    for gt_act in sorted(gt_action_set):
        if pred_covers_gt(gt_act, pred_action):
            return gt_act
    return None

def smooth_labels(labels: List[Optional[str]], window_size: int=51) -> List[Optional[str]]:
    """Apply sliding-window majority-vote smoothing."""
    n = len(labels)
    half = window_size // 2
    smoothed = [None] * n
    for i in range(n):
        start = max(0, i - half)
        end = min(n, i + half + 1)
        votes = [labels[j] for j in range(start, end) if labels[j] is not None]
        if not votes:
            smoothed[i] = None
            continue
        counter = Counter(votes)
        most_common = counter.most_common()
        max_count = most_common[0][1]
        candidates = sorted((lbl for (lbl, cnt) in most_common if cnt == max_count))
        smoothed[i] = candidates[0]
    return smoothed

def compute_smoothed_actions(per_frame_details: List[dict], window_size: int=11) -> dict:
    """Apply pseudo-label assignment + smoothing on per-frame action predictions."""
    if not per_frame_details:
        return {'error': 'No frames to smooth'}
    gt_action_set = set((f['gt_action'] for f in per_frame_details))
    n_frames = len(per_frame_details)
    pseudo_labels: List[Optional[str]] = [None] * n_frames
    covered_count = 0
    for (i, frame) in enumerate(per_frame_details):
        label = assign_pseudo_label(frame['pred_action'], gt_action_set)
        pseudo_labels[i] = label
        if label is not None:
            covered_count += 1
    coverage = covered_count / n_frames if n_frames > 0 else 0.0
    smoothed_labels = smooth_labels(pseudo_labels, window_size=window_size)
    match_before = 0
    match_after = 0
    output_frames = []
    for (i, frame) in enumerate(per_frame_details):
        gt = frame['gt_action']
        pred = frame['pred_action']
        pseudo = pseudo_labels[i]
        smooth = smoothed_labels[i]
        before_ok = pseudo == gt
        after_ok = smooth == gt
        if before_ok:
            match_before += 1
        if after_ok:
            match_after += 1
        output_frames.append({'frame_idx': frame['frame_idx'], 'gt_action': gt, 'pred_action': pred, 'pseudo_label': pseudo, 'match_before_smooth': before_ok, 'smooth_partial_action': smooth, 'match_after_smooth': after_ok})
    acc_before = match_before / n_frames if n_frames > 0 else 0.0
    acc_after = match_after / n_frames if n_frames > 0 else 0.0
    return {'gt_action_set': sorted(gt_action_set), 'window_size': window_size, 'total_frames': n_frames, 'covered_before_smooth': covered_count, 'coverage_before_smooth': round(coverage, 4), 'accuracy_before_smooth': round(acc_before, 4), 'accuracy_after_smooth': round(acc_after, 4), 'frames': output_frames}

def find_smooth_turning_points(frames: List[dict], search_radius: int=25) -> List[dict]:
    """Find turning points in smooth_partial_action within mid ± search_radius."""
    if not frames:
        return []
    total = len(frames)
    mid_idx = total // 2
    search_start = max(0, mid_idx - search_radius)
    search_end = min(total - 1, mid_idx + search_radius)
    turning_points = []
    for i in range(search_start + 1, search_end + 1):
        prev_action = frames[i - 1]['smooth_partial_action']
        cur_action = frames[i]['smooth_partial_action']
        if cur_action != prev_action:
            turning_points.append({'turning_frame': frames[i]['frame_idx'], 'from_action': prev_action, 'to_action': cur_action, 'search_window_start_frame': frames[search_start]['frame_idx'], 'search_window_end_frame': frames[search_end]['frame_idx']})
    for tp in turning_points:
        turn_idx = next((j for j in range(total) if frames[j]['frame_idx'] == tp['turning_frame']))
        from_start = turn_idx - 1
        while from_start > 0 and frames[from_start - 1]['smooth_partial_action'] == tp['from_action']:
            from_start -= 1
        tp['from_start_frame'] = frames[from_start]['frame_idx']
        tp['from_end_frame'] = frames[turn_idx - 1]['frame_idx']
        tp['from_span'] = turn_idx - from_start
        to_end = turn_idx
        while to_end < total - 1 and frames[to_end + 1]['smooth_partial_action'] == tp['to_action']:
            to_end += 1
        tp['to_start_frame'] = frames[turn_idx]['frame_idx']
        tp['to_end_frame'] = frames[to_end]['frame_idx']
        tp['to_span'] = to_end - turn_idx + 1
    return turning_points

def evaluate_single_sample_pipeline(sample_dir: Path, pipeline_tag: str='', window_size: int=11, turning_point_search_radius: int=25) -> Optional[dict]:
    """Run the full pipeline on a single sample directory."""
    sample_name = sample_dir.name
    action_json = sample_dir / 'action.json'
    if not action_json.exists():
        logger.warning(f'[{sample_name}] No action.json found, skipping.')
        return None
    pose_npz = find_pose_npz_in_sample(sample_dir, pipeline_tag)
    if pose_npz is None:
        logger.warning(f'[{sample_name}] No ViPE pose .npz found, skipping.')
        return None
    (est_inds, est_poses_c2w) = load_est_poses(pose_npz)
    (gt_trans, gt_rotate, gt_combined, detected_format) = load_gt_actions(action_json)
    accuracy_results = compute_action_accuracy(est_poses_c2w, est_inds, gt_trans, gt_rotate, gt_combined)
    if 'error' in accuracy_results:
        logger.error(f"[{sample_name}] {accuracy_results['error']}")
        return None
    smoothing_results = compute_smoothed_actions(accuracy_results['per_frame_details'], window_size=window_size)
    turning_points = find_smooth_turning_points(smoothing_results['frames'], search_radius=turning_point_search_radius)
    return {'sample_name': sample_name, 'gt_format': detected_format, 'pose_file': str(pose_npz), 'action_acc': accuracy_results['action_acc'], 'fine_action_acc': accuracy_results['fine_action_acc'], 'precision_acc': accuracy_results['precision_acc'], 'precision_trans_acc': accuracy_results['precision_trans_acc'], 'precision_rotate_acc': accuracy_results['precision_rotate_acc'], 'trans_acc': accuracy_results['trans_acc'], 'rotate_acc': accuracy_results['rotate_acc'], 'best_threshold': accuracy_results['best_threshold'], 'per_threshold': accuracy_results['per_threshold'], 'num_frames_evaluated': accuracy_results['num_frames_evaluated'], 'gt_trans_distribution': accuracy_results['gt_trans_distribution'], 'gt_rotate_distribution': accuracy_results['gt_rotate_distribution'], 'gt_action_set': smoothing_results['gt_action_set'], 'window_size': smoothing_results['window_size'], 'coverage_before_smooth': smoothing_results['coverage_before_smooth'], 'accuracy_before_smooth': smoothing_results['accuracy_before_smooth'], 'accuracy_after_smooth': smoothing_results['accuracy_after_smooth'], 'turning_point_search_radius': turning_point_search_radius, 'num_turning_points': len(turning_points), 'turning_points': turning_points, 'frames': smoothing_results['frames']}
