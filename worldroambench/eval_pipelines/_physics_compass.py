"""WorldCompass compass_reward_v3 action protocol."""
import numpy as np

MOVE_NORM_THRESHOLDS = [0.002, 0.005, 0.01]
ROT_THRESHOLD = 0.2  # degrees
LATENT_SIZE = 4

_ONEHOT_TO_LABEL = {
    (0, 0, 0, 0): 0,
    (1, 0, 0, 0): 1, (0, 1, 0, 0): 2,
    (0, 0, 1, 0): 3, (0, 0, 0, 1): 4,
    (1, 0, 1, 0): 5, (1, 0, 0, 1): 6,
    (0, 1, 1, 0): 7, (0, 1, 0, 1): 8,
}

_TRANS_TO_PARTS = {
    0: [],
    1: ['forward'], 2: ['backward'], 3: ['right'], 4: ['left'],
    5: ['forward', 'right'], 6: ['forward', 'left'],
    7: ['backward', 'right'], 8: ['backward', 'left'],
}

_ROTATE_TO_PARTS = {
    0: [],
    1: ['look_right'], 2: ['look_left'], 3: ['look_up'], 4: ['look_down'],
    5: ['look_right', 'look_up'], 6: ['look_right', 'look_down'],
    7: ['look_left', 'look_up'], 8: ['look_left', 'look_down'],
}

_ACTION_ORDER = {
    a: i for i, a in enumerate(
        ['forward', 'backward', 'left', 'right', 'look_up', 'look_down', 'look_left', 'look_right']
    )
}

_KEY_TO_COMPASS = {
    'w': 'forward', 's': 'backward', 'a': 'left', 'd': 'right',
    'i': 'look_up', 'k': 'look_down', 'j': 'look_left', 'l': 'look_right',
}

_COMPASS_TO_KEY = {v: k.upper() for k, v in _KEY_TO_COMPASS.items()}


def _combine_parts(parts):
    if not parts:
        return 'no_op'
    return '+'.join(sorted(parts, key=lambda a: _ACTION_ORDER.get(a, 99)))


def _infer_single(rel_pose, move_norm_valid, rot_threshold, axis_noise_threshold=0.0):
    rel = np.asarray(rel_pose, dtype=np.float64)

    move_dirs = rel[:3, 3]
    move_norm = float(np.linalg.norm(move_dirs))
    trans_oh = [0, 0, 0, 0]
    if move_norm > move_norm_valid:
        norm_dirs = np.clip(move_dirs / move_norm, -1.0, 1.0)
        trans_angles_deg = np.degrees(np.arccos(norm_dirs))
        abs_dx = abs(float(move_dirs[0]))
        abs_dz = abs(float(move_dirs[2]))
        if trans_angles_deg[2] < 60 and abs_dz > axis_noise_threshold:
            trans_oh[0] = 1
        elif trans_angles_deg[2] > 120 and abs_dz > axis_noise_threshold:
            trans_oh[1] = 1
        if trans_angles_deg[0] < 60 and abs_dx > axis_noise_threshold:
            trans_oh[2] = 1
        elif trans_angles_deg[0] > 120 and abs_dx > axis_noise_threshold:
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

    trans_label = _ONEHOT_TO_LABEL.get(tuple(trans_oh), 0)
    rotate_label = _ONEHOT_TO_LABEL.get(tuple(rot_oh), 0)
    parts = list(_TRANS_TO_PARTS[trans_label]) + list(_ROTATE_TO_PARTS[rotate_label])
    action = _combine_parts(parts)
    return action


def predict_actions_compass_v3(gen_T, gt_actions, latent_size=LATENT_SIZE):
    """Compute CompassReward with grouped motion thresholds."""
    n_steps = len(gt_actions)
    threshold_scale = float(latent_size)
    rot_thr = ROT_THRESHOLD * threshold_scale
    axis_noise = (min(MOVE_NORM_THRESHOLDS) / 2.0) * latent_size

    if n_steps <= 0 or len(gen_T) < latent_size + 1:
        return ['no_op'] * n_steps, 0.0, {'backend': 'compass_v3', 'n_latents': 0}

    max_latents_by_traj = (len(gen_T) - 1) // latent_size
    max_latents_by_steps = (n_steps + latent_size - 1) // latent_size
    n_latents = min(max_latents_by_traj, max_latents_by_steps)

    latent_relative_poses = []
    for c in range(n_latents):
        start = c * latent_size
        end = min(start + latent_size, len(gen_T) - 1)
        if end <= start:
            break
        latent_relative_poses.append(np.linalg.inv(gen_T[start]) @ gen_T[end])
    n_latents = len(latent_relative_poses)

    best = None
    per_threshold = {}
    for threshold in MOVE_NORM_THRESHOLDS:
        scaled_threshold = threshold * threshold_scale

        latent_actions = []
        for rel in latent_relative_poses:
            action = _infer_single(rel, scaled_threshold, rot_thr, axis_noise_threshold=axis_noise)
            latent_actions.append(action)

        actions = []
        for c, ca in enumerate(latent_actions):
            for _ in range(latent_size):
                actions.append(ca)
                if len(actions) >= n_steps:
                    break
            if len(actions) >= n_steps:
                break
        while len(actions) < n_steps:
            actions.append(latent_actions[-1])

        match = sum(1 for i in range(n_steps) if actions[i] == gt_actions[i])
        acc = match / n_steps if n_steps > 0 else 0.0
        per_threshold[f"thresh_{threshold}"] = acc
        if best is None or acc > best['acc']:
            best = {'acc': acc, 'threshold': threshold, 'actions': actions}

    summary = {
        'backend': 'compass_v3',
        'latent_size': latent_size,
        'threshold_scale': threshold_scale,
        'best_threshold': float(best['threshold'] * threshold_scale),
        'rot_threshold': rot_thr,
        'per_threshold_accuracy': per_threshold,
        'n_latents': n_latents,
    }
    return best['actions'], best['acc'], summary


def keys_to_compass_action(keys):
    """Convert keyboard keys (e.g. ['w','d']) to compass action string (e.g. 'forward+right')."""
    parts = [_KEY_TO_COMPASS[k.lower()] for k in keys if k.lower() in _KEY_TO_COMPASS]
    return _combine_parts(parts)
