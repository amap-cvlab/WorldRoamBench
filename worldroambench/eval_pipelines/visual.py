"""Visual quality aggregation for prepared, normalized frame scores."""
import math

from ._visual_baseline import compute_drift_stats
from .._protocol import VISUAL_PROTOCOL


def score_visual(imaging, aesthetic, *, fps):
    """Score aligned MUSIQ/100 and LAION/10 values using the fixed driftw protocol."""
    imaging, aesthetic = list(imaging), list(aesthetic)
    if not imaging or len(imaging) != len(aesthetic):
        raise ValueError('Nonempty, equally sized per-frame score arrays are required')
    if any(not math.isfinite(x) or x < 0 for x in imaging + aesthetic):
        raise ValueError('Frame scores must be finite and nonnegative')
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('fps must be positive')
    result = compute_drift_stats(
        {'imaging': imaging, 'aesthetic': aesthetic}, fps=fps)
    result['avg_imaging'] = sum(imaging) / len(imaging)
    result['avg_aesthetic'] = sum(aesthetic) / len(aesthetic)
    result['score'] = (result['avg_imaging'] + result['avg_aesthetic']
                       + 1 - result['drift_window_imaging']
                       + 1 - result['drift_window_aesthetic']) / 4
    result['protocol'] = VISUAL_PROTOCOL
    return result
