"""FPV geometric judgments. A geometric PASS is not a final VLM-verified PASS."""
import numpy as np
from . import _physics_baseline as baseline


def evaluate_fpv_geometry(poses, actions, *, first_keys, case_class,
                          expected_lateral_sign=None, w_fraction=1., c_native=True, source_generation="v4"):
    poses = np.asarray(poses, dtype=np.float64)
    actions = list(actions)
    if (poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < 16
            or not np.isfinite(poses).all() or len(actions) < 8):
        raise ValueError('At least 16 finite poses and 8 action intervals are required')
    if case_class not in ('A', 'B', 'C') or not 0 < w_fraction <= 1:
        raise ValueError('Explicit A/B/C case class and valid W-phase fraction are required')
    if source_generation not in ('v3','v4'):
        raise ValueError('Unknown Physics source generation')
    if source_generation == 'v4' and case_class == 'A' and expected_lateral_sign not in (-1, 1):
        raise ValueError('Class A requires its annotated expected lateral direction')
    metrics = baseline.score_clipping(poses, actions, first_keys)
    metrics['wall_type'] = baseline._detect_wall_type(first_keys, '')
    metrics['w_phase_fraction'] = round(w_fraction, 4)
    bev = baseline.bev_w_features(poses, metrics['w_phase_fraction'])
    metrics['bev_w'] = bev
    if source_generation == 'v3':
        status = baseline.classify_clipping(metrics)
    elif case_class == 'A':
        metrics['expected_lat_sign'] = expected_lateral_sign
        status = baseline.classify_oblique_wall(bev, expected_lateral_sign)
    elif case_class == 'C' and c_native:
        status = baseline.classify_interference(bev)
    else:
        status = baseline.classify_clipping(metrics)
    return {'status': status, 'metrics': metrics, 'requires_vlm_review': status == 'pass',
            'protocol': 'physics-v4-geometry', 'final_score': None}
