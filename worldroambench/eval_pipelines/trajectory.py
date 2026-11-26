"""Trajectory scoring from prepared dense poses."""
import numpy as np
from . import _trajectory_baseline as b


def score_trajectory(poses, actions, *, perspective='first_person'):
    poses = np.asarray(poses, dtype=np.float64)
    actions = list(actions)
    if (poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < 8
            or len(actions) < 7 or not np.isfinite(poses).all()):
        raise ValueError('At least eight aligned finite c2w poses are required')
    if perspective not in ('first_person', 'third_person'):
        raise ValueError('Explicit first_person or third_person perspective is required')
    # Labels describe frames; transition decoding has its own N-1 horizon.
    actions = actions[:len(poses)]
    poses = poses[:min(len(poses), len(actions)+1)]
    segments = b.detect_switches(actions)
    nav = [(s,e,a) for s,e,a in segments if a in b.NAVI_ACTIONS]
    if not nav:
        raise ValueError('No navigation segments to score')
    orientation = poses[nav[0][0], :3, :3].copy()
    position = poses[nav[0][0], :3, 3].copy()
    references = []
    for start, end, action in nav:
        # Action segments use half-open frame intervals.
        predicted = poses[start:end]
        reference = (b._build_gt_translation(predicted, action, orientation)
                     if b._is_pure_translation(action)
                     else b._build_gt_rotation(predicted, action, perspective))
        reference[:, :3, 3] += position - reference[0, :3, 3]
        position = reference[-1, :3, 3].copy()
        if not b._is_pure_translation(action):
            orientation = reference[-1, :3, :3].copy()
        references.append(reference)
    points = b._compute_per_segment_samples(len(nav))
    refs, preds = [], []
    for (start, end, _), reference in zip(nav, references):
        predicted = poses[start:end]
        count = min(len(reference), len(predicted))
        refs.append(b._resample_by_arc(reference[:count], points))
        preds.append(b._resample_by_arc(predicted[:count], points))
    ate_t, ate_r = b._compute_ate(np.concatenate(refs), np.concatenate(preds))
    scored_poses = poses[nav[0][0]:nav[-1][1]]
    path = b._path_length(scored_poses)
    rotation = b._total_rotation_deg(scored_poses)
    nate_t = min(ate_t / max(path, b.MIN_DISP_NORM), 1.)
    nate_r = min(ate_r / max(rotation, b.MIN_ROT_NORM), 1.)
    return {'TrajScore': float(1-(nate_t+nate_r)/2), 'nATE_t': float(nate_t),
            'nATE_r': float(nate_r), 'ATE_t': float(ate_t), 'ATE_r': float(ate_r),
            'path_length': float(path), 'rotation_deg': float(rotation),
            'nav_segments': len(nav), 'points_per_segment': points, 'protocol': 'trajscore-v1'}
