"""First-person optics scoring and grouped aggregation."""
import math

PROTOCOL = 'fpv-optics-0818-v2'


def score_0818(raw, *, degraded, frame_quality):
    """Rescore saved tier-2 evidence; missing reviews are never invented."""
    fine = (raw.get('details') or {}).get('tier2_fine')
    frames = fine.get('per_frame') if isinstance(fine, dict) else None
    frames = [x for x in (frames or []) if isinstance(x, dict)]
    if not frames or raw.get('score') is None:
        return {'valid': False, 'score': None, 'protocol': PROTOCOL,
                'reason': 'no_scoreable_tier2_evidence'}
    if type(degraded) is not bool:
        raise ValueError('A recorded boolean case degradation decision is required')
    if degraded:
        return {'valid': True, 'score': 0., 'protocol': PROTOCOL,
                'case_degraded': True, 'frame_count': len(frames)}
    values = []
    for frame in frames:
        value = frame.get('score')
        if value is None:
            index = frame['frame_idx']
            if index not in frame_quality:
                raise ValueError(f'Missing 0818 quality review for frame {index}')
            normal = frame_quality[index]
            if normal is not None and type(normal) is not bool:
                raise ValueError('Frame quality must be a recorded bool or null')
            value = 2. if normal else 0.
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not -1 <= value <= 2:
            raise ValueError('Unsupported historical optical frame score')
        values.append(float(value))
    return {'valid': True, 'score': sum(values) / (2. * len(values)),
            'protocol': PROTOCOL, 'case_degraded': False,
            'frame_count': len(values), 'frame_values': values}


def aggregate_0818(rows):
    """Aggregate segment percentages with one-decimal rounding at each stage."""
    groups = {}
    for segment, score in rows:
        if segment not in ('v4_new', 'v3_reuse'):
            raise ValueError('0818 optics requires explicit v4_new / v3_reuse segments')
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Unsupported 0818 case score')
        groups.setdefault(segment, []).append(score)
    values = {key: round(sum(scores) / len(scores) * 100, 1)
              for key, scores in groups.items()}
    total = round(sum(values.values()) / len(values), 1) / 100 if values else None
    return {'score': total, 'segments_percent': values,
            'segment_counts': {key: len(scores) for key, scores in groups.items()},
            'protocol': PROTOCOL}
