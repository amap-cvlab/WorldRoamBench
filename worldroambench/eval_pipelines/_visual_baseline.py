"""Visual quality and temporal drift scoring."""

def _compute_best_worst_drift(scores, segments):
    seg_means = []
    for start, end in segments:
        if start >= len(scores):
            continue
        seg = scores[start:min(end, len(scores))]
        if seg:
            seg_means.append(sum(seg) / len(seg))
    if not seg_means:
        return 0.0, 0.0, 0.0
    best = max(seg_means)
    worst = min(seg_means)
    drift = (best - worst) / abs(best) if abs(best) > 1e-9 else 0.0
    return drift, best, worst


def _sliding_window_segments(n, window_frames, stride_frames):
    if n <= 0:
        return []
    window_frames = max(1, int(window_frames))
    stride_frames = max(1, int(stride_frames))
    if n <= window_frames:
        return [(0, n)]
    segments = []
    start = 0
    while start + window_frames <= n:
        segments.append((start, start + window_frames))
        start += stride_frames
    if segments[-1][1] < n:
        segments.append((n - window_frames, n))
    return segments

def compute_drift_stats(result_dict, *, fps):
    """Compute fixed-duration sliding-window drift."""
    from .._protocol import VISUAL_WINDOW_SECONDS, VISUAL_STRIDE_SECONDS
    window_frames = max(1, int(round(fps * VISUAL_WINDOW_SECONDS)))
    stride_frames = max(1, int(round(fps * VISUAL_STRIDE_SECONDS)))
    result_dict.update(drift_window_seconds=VISUAL_WINDOW_SECONDS,
                       drift_window_frames=window_frames,
                       drift_window_stride_seconds=VISUAL_STRIDE_SECONDS,
                       drift_window_stride_frames=stride_frames,
                       visual_quality_fps=float(fps))
    for key in ('imaging', 'aesthetic'):
        scores = result_dict[key]
        segments = _sliding_window_segments(len(scores), window_frames, stride_frames)
        drift, best, worst = _compute_best_worst_drift(scores, segments)
        result_dict['drift_window_count'] = len(segments)
        result_dict[f'drift_window_{key}'] = drift
        result_dict[f'best_window_{key}_score'] = best
        result_dict[f'worst_window_{key}_score'] = worst
    return result_dict
