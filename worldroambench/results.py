"""Per-case outcomes and coverage-aware, conditional score aggregation."""
from dataclasses import asdict, dataclass, field
import math
from typing import Any, Iterable, Optional

STATUSES = ('scored', 'invalid', 'failed', 'missing')


@dataclass(frozen=True)
class Result:
    case_id: str
    metric: str
    status: str
    score: Optional[float] = None
    reason: str = ''
    diagnostics: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.case_id or not self.metric or self.status not in STATUSES:
            raise ValueError('case_id, metric and a supported status are required')
        if self.status == 'scored':
            if (self.score is None or isinstance(self.score, bool)
                    or not math.isfinite(self.score) or not 0 <= self.score <= 1):
                raise ValueError('A scored result requires a finite score in [0, 1]')
        elif self.score is not None:
            raise ValueError('Only scored results may contain a numeric score')

    def to_dict(self):
        return asdict(self)


def summarize(results: Iterable[Result], *, expected: Iterable[tuple[str, str]]) -> dict:
    """Aggregate only valid scores while exposing every expected outcome."""
    expected = list(expected)
    keys = set(expected)
    if len(keys) != len(expected):
        raise ValueError('Expected case/metric pairs must be unique')
    observed = {}
    for result in results:
        key = (result.case_id, result.metric)
        if key not in keys or key in observed:
            raise ValueError(f'Unexpected or duplicate result: {key}')
        observed[key] = result
    metrics = {}
    rows = []
    for case_id, metric in expected:
        result = observed.get((case_id, metric)) or Result(
            case_id, metric, 'missing', reason='No result was produced')
        rows.append(result.to_dict())
        item = metrics.setdefault(metric, {
            'expected': 0, 'counts': dict.fromkeys(STATUSES, 0), '_scores': []})
        item['expected'] += 1
        item['counts'][result.status] += 1
        if result.status == 'scored':
            item['_scores'].append(result.score)
    for item in metrics.values():
        scores = item.pop('_scores')
        item['valid_denominator'] = len(scores)
        item['score'] = math.fsum(scores) / len(scores) if scores else None
        item['complete'] = item['counts']['missing'] == item['counts']['failed'] == 0
    optics = [r for r in observed.values() if r.metric == 'physics.optics' and r.status == 'scored']
    if optics and all(r.provenance.get('protocol') == 'fpv-optics-0818-v2' for r in optics):
        from .eval_pipelines.optics_0818 import aggregate_0818
        specific = aggregate_0818([(r.provenance['segment'], r.score) for r in optics])
        metrics['physics.optics']['score'] = specific['score']
        metrics['physics.optics']['aggregation'] = specific
    return {
        'schema_version': 1,
        'scope': 'requested_jobs_only',
        'leaderboard_eligible': False,
        'complete': bool(expected) and all(m['complete'] for m in metrics.values()),
        'aggregation': ('protocol_specific_valid_cases' if any('aggregation' in m for m in metrics.values())
                        else 'mean_over_protocol_valid_cases'),
        'metrics': metrics,
        'results': rows,
    }
