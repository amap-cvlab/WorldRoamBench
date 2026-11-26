"""CompassReward scoring functions."""
import numpy as np

POSE_THRESHOLDS = {
    'default':      [2.5e-05, 0.01, 0.025, 0.075],
    'dav3':         [2.5e-05, 0.0075, 0.025, 0.075],
    'pi3x_moge2':   [2.5e-05, 0.01, 0.03, 0.075],
    'da3_direct':   [2.5e-05, 0.0015, 0.00375, 0.075],
    'megasam':      [2.5e-05, 0.002, 0.0075, 0.075],
    'megasam_dav3': [2.5e-05, 0.00375, 0.0125, 0.075],
}

DEFAULT_THRESHOLDS = POSE_THRESHOLDS['default']

COMPASS_ROT_THRESHOLD = 0.25

_COMPASS_TRANS_TO_PARTS = {
    0: [],
    1: ['forward'], 2: ['backward'], 3: ['right'], 4: ['left'],
    5: ['forward', 'right'], 6: ['forward', 'left'],
    7: ['backward', 'right'], 8: ['backward', 'left'],
}

_COMPASS_ROTATE_TO_PARTS = {
    0: [],
    1: ['look_right'], 2: ['look_left'], 3: ['look_up'], 4: ['look_down'],
    5: ['look_right', 'look_up'], 6: ['look_right', 'look_down'],
    7: ['look_left', 'look_up'], 8: ['look_left', 'look_down'],
}

_COMPASS_ONEHOT_TO_LABEL = {
    (0, 0, 0, 0): 0,
    (1, 0, 0, 0): 1, (0, 1, 0, 0): 2,
    (0, 0, 1, 0): 3, (0, 0, 0, 1): 4,
    (1, 0, 1, 0): 5, (1, 0, 0, 1): 6,
    (0, 1, 1, 0): 7, (0, 1, 0, 1): 8,
}

_COMPASS_ACTION_ORDER = {
    a: i for i, a in enumerate(
        ['forward', 'backward', 'left', 'right', 'look_up', 'look_down', 'look_left', 'look_right']
    )
}

def _compass_combine_parts(parts: list[str]) -> str:
    if not parts:
        return 'no_op'
    return '+'.join(sorted(parts, key=lambda a: _COMPASS_ACTION_ORDER.get(a, 99)))

def _infer_action_compass_reward_single(rel_pose: np.ndarray, move_norm_valid: float,
                                        rot_threshold: float) -> tuple[str, dict]:
    """Decode per-frame discrete actions from camera poses."""
    rel = np.asarray(rel_pose, dtype=np.float64)


    move_dirs = rel[:3, 3]
    move_norm = float(np.linalg.norm(move_dirs))
    trans_oh = [0, 0, 0, 0]
    if move_norm > move_norm_valid:
        norm_dirs = np.clip(move_dirs / move_norm, -1.0, 1.0)
        trans_angles_deg = np.degrees(np.arccos(norm_dirs))
        if trans_angles_deg[2] < 60:
            trans_oh[0] = 1
        elif trans_angles_deg[2] > 120:
            trans_oh[1] = 1
        if trans_angles_deg[0] < 60:
            trans_oh[2] = 1
        elif trans_angles_deg[0] > 120:
            trans_oh[3] = 1


    R = rel[:3, :3]
    sy = float(np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2))
    if sy > 1e-6:
        pitch = float(np.arctan2(R[2, 1], R[2, 2]))
        yaw = float(np.arctan2(-R[2, 0], sy))
    else:
        pitch = float(np.arctan2(-R[1, 2], R[1, 1]))
        yaw = float(np.arctan2(-R[2, 0], sy))
    pitch_deg = float(np.degrees(pitch))
    yaw_deg = float(np.degrees(yaw))

    rot_oh = [0, 0, 0, 0]
    if yaw_deg > rot_threshold:
        rot_oh[0] = 1
    elif yaw_deg < -rot_threshold:
        rot_oh[1] = 1
    if pitch_deg > rot_threshold:
        rot_oh[2] = 1
    elif pitch_deg < -rot_threshold:
        rot_oh[3] = 1

    trans_label = _COMPASS_ONEHOT_TO_LABEL.get(tuple(trans_oh), 0)
    rotate_label = _COMPASS_ONEHOT_TO_LABEL.get(tuple(rot_oh), 0)
    parts = list(_COMPASS_TRANS_TO_PARTS[trans_label]) + list(_COMPASS_ROTATE_TO_PARTS[rotate_label])
    action = _compass_combine_parts(parts)

    debug = {
        'reason': 'compass_reward',
        'translation': [float(v) for v in move_dirs.tolist()],
        'move_norm': move_norm,
        'move_norm_valid': float(move_norm_valid),
        'pitch_deg': pitch_deg,
        'yaw_deg': yaw_deg,
        'rot_threshold': float(rot_threshold),
        'trans_label': int(trans_label),
        'rotate_label': int(rotate_label),
        'action_parts': parts,
    }
    return action, debug

def _predict_actions_compass_reward_v2(gen_T: list[np.ndarray],
                                       gt_actions: list[str],
                                       latent_size: int = 4,
                                       threshold_scale: float = 1.0,
                                       backend_label: str = 'compass_reward_v2',
                                       move_norm_thresholds: list[float] | None = None,
                                       ) -> tuple[list[str], list[dict], dict]:

    if move_norm_thresholds is None:
        move_norm_thresholds = DEFAULT_THRESHOLDS
    n_steps = len(gt_actions)
    rot_thr = COMPASS_ROT_THRESHOLD * threshold_scale
    if n_steps <= 0 or len(gen_T) < latent_size + 1:
        empty_summary = {
            'mode': 'full',
            'backend': backend_label,
            'latent_size': int(latent_size),
            'threshold_scale': float(threshold_scale),
            'best_threshold': float(move_norm_thresholds[0] * threshold_scale),
            'rot_threshold': rot_thr,
            'per_threshold_accuracy': {},
            'n_latents': 0,
            'repaired_step_count': 0,
        }
        return ['no_op'] * n_steps, [{'reason': f'{backend_label}_empty'}] * n_steps, empty_summary


    max_latents_by_traj = (len(gen_T) - 1) // latent_size
    max_latents_by_steps = (n_steps + latent_size - 1) // latent_size
    n_latents = min(max_latents_by_traj, max_latents_by_steps)

    latent_relative_poses: list[np.ndarray] = []
    for c in range(n_latents):
        start = c * latent_size
        end = min(start + latent_size, len(gen_T) - 1)
        if end <= start:
            break
        latent_relative_poses.append(np.linalg.inv(gen_T[start]) @ gen_T[end])
    n_latents = len(latent_relative_poses)

    best = None
    per_threshold: dict[str, float] = {}
    for threshold in move_norm_thresholds:
        scaled_threshold = threshold * threshold_scale
        latent_actions: list[str] = []
        latent_debugs: list[dict] = []
        for rel in latent_relative_poses:
            action, debug = _infer_action_compass_reward_single(
                rel, scaled_threshold, rot_thr,
            )
            latent_actions.append(action)
            latent_debugs.append(debug)


        actions: list[str] = []
        debug_rows: list[dict] = []
        for c, (ca, cd) in enumerate(zip(latent_actions, latent_debugs)):
            for offset in range(latent_size):
                actions.append(ca)
                debug_rows.append({**cd, 'latent_index': c, 'frame_in_latent': offset})
                if len(actions) >= n_steps:
                    break
            if len(actions) >= n_steps:
                break

        while len(actions) < n_steps:
            tail_idx = len(actions)
            actions.append(latent_actions[-1])
            debug_rows.append({
                **latent_debugs[-1],
                'latent_index': n_latents - 1,
                'frame_in_latent': tail_idx - (n_latents - 1) * latent_size,
                'tail_pad': True,
            })

        match = sum(1 for i in range(n_steps) if actions[i] == gt_actions[i])
        acc = (match / n_steps) if n_steps > 0 else 0.0
        per_threshold[f"thresh_{threshold}"] = acc
        if best is None or acc > best['acc']:
            best = {'acc': acc, 'threshold': threshold,
                    'actions': actions, 'debug_rows': debug_rows}

    summary = {
        'mode': 'full',
        'backend': backend_label,
        'latent_size': int(latent_size),
        'threshold_scale': float(threshold_scale),
        'best_threshold': float(best['threshold'] * threshold_scale),
        'rot_threshold': rot_thr,
        'per_threshold_accuracy': per_threshold,
        'n_latents': int(n_latents),
        'repaired_step_count': 0,
    }
    return best['actions'], best['debug_rows'], summary

def _action_parts_set(action_label: str) -> set[str]:

    if action_label == 'no_op':
        return set()
    return set(action_label.split('+'))

def build_action_prediction_json(gt_actions, pred_actions, frame_indices, meta=None, debug_rows=None):

    if meta is None:
        meta = {}

    move_actions = {'forward', 'backward', 'left', 'right'}
    look_actions = {'look_up', 'look_down', 'look_left', 'look_right'}
    atomic_actions = ['forward', 'backward', 'left', 'right', 'look_up', 'look_down', 'look_left', 'look_right']

    total_frames = min(len(gt_actions), len(pred_actions), len(frame_indices))
    frames = []
    exact_match_count = 0
    partial_match_count = 0
    move_match_count = 0
    look_match_count = 0
    per_action_counts = {
        action: {'tp': 0, 'fp': 0, 'fn': 0}
        for action in atomic_actions
    }

    if debug_rows is None:
        debug_rows = [None] * total_frames

    for frame_idx, gt_action, pred_action, debug_row in zip(
        frame_indices[:total_frames],
        gt_actions[:total_frames],
        pred_actions[:total_frames],
        debug_rows[:total_frames],
    ):
        gt_parts = _action_parts_set(gt_action)
        pred_parts = _action_parts_set(pred_action)

        exact_match = (gt_action == pred_action)
        partial_match = bool(gt_parts & pred_parts) or (not gt_parts and not pred_parts)
        gt_move = gt_parts & move_actions
        pred_move = pred_parts & move_actions
        gt_look = gt_parts & look_actions
        pred_look = pred_parts & look_actions
        move_match = (gt_move == pred_move)
        look_match = (gt_look == pred_look)

        if exact_match:
            exact_match_count += 1
        if partial_match:
            partial_match_count += 1
        if move_match:
            move_match_count += 1
        if look_match:
            look_match_count += 1

        for action in atomic_actions:
            gt_has_action = action in gt_parts
            pred_has_action = action in pred_parts
            if gt_has_action and pred_has_action:
                per_action_counts[action]['tp'] += 1
            elif not gt_has_action and pred_has_action:
                per_action_counts[action]['fp'] += 1
            elif gt_has_action and not pred_has_action:
                per_action_counts[action]['fn'] += 1

        frame_record = {
            'frame_idx': int(frame_idx),
            'gt_action': gt_action,
            'pred_action': pred_action,
            'match': exact_match,
            'partial_match': partial_match,
            'move_match': move_match,
            'look_match': look_match,
        }
        if debug_row is not None:
            frame_record['debug'] = debug_row
        frames.append(frame_record)

    per_action_f1 = {}
    for action, counts in per_action_counts.items():
        true_positive = counts['tp']
        false_positive = counts['fp']
        false_negative = counts['fn']
        denominator = 2 * true_positive + false_positive + false_negative
        per_action_f1[action] = float(2 * true_positive / denominator) if denominator > 0 else 0.0
    macro_f1 = float(sum(per_action_f1.values()) / len(per_action_f1)) if per_action_f1 else 0.0

    result = {
        'data_path': meta.get('data_path', ''),
        'perspective': meta.get('perspective', ''),
        'test_type': meta.get('test_type', ''),
        'mark_time': int(meta.get('mark_time', -1)),
        'total_time': int(meta.get('total_time', -1)),
        'total_frames': total_frames,
        'match_count': exact_match_count,
        'accuracy': float(exact_match_count / total_frames) if total_frames > 0 else 0.0,
        'partial_match_count': partial_match_count,
        'partial_accuracy': float(partial_match_count / total_frames) if total_frames > 0 else 0.0,
        'move_match_count': move_match_count,
        'move_accuracy': float(move_match_count / total_frames) if total_frames > 0 else 0.0,
        'look_match_count': look_match_count,
        'look_accuracy': float(look_match_count / total_frames) if total_frames > 0 else 0.0,
        'macro_f1': macro_f1,
        'per_action_f1': per_action_f1,
        'per_action_counts': per_action_counts,
        'frames': frames,
    }
    return result
