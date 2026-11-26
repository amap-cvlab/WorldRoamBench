"""Action scoring from already aligned camera-to-world poses."""
import numpy as np

from ._action_baseline import (
    POSE_THRESHOLDS, _predict_actions_compass_reward_v2, build_action_prediction_json,
)


def decode_actions(poses, actions, *, pose_source):
    """Score discrete actions with the fixed pose-source thresholds."""
    if pose_source not in POSE_THRESHOLDS:
        raise ValueError(f'Unsupported pose source: {pose_source}')
    poses = np.asarray(poses, dtype=np.float64)
    actions = list(actions)
    if (not actions or poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < len(actions) + 1
            or not np.isfinite(poses).all()):
        raise ValueError('At least N+1 finite c2w poses are required for N actions')
    if not np.allclose(poses[:, 3], [0, 0, 0, 1]):
        raise ValueError('Poses must be homogeneous camera-to-world transforms')
    predicted, debug, decoder = _predict_actions_compass_reward_v2(
        list(poses), actions, latent_size=4, threshold_scale=4.,
        backend_label='compass_reward_v3', move_norm_thresholds=POSE_THRESHOLDS[pose_source])
    result = build_action_prediction_json(
        actions, predicted, list(range(len(actions))), debug_rows=debug)
    result.update(decoder=decoder, pose_source=pose_source, protocol='compass_reward_v3')
    return result
