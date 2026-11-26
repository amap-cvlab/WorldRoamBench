"""Join the external base bank and the collected Metainfo bundle by case ID."""
from dataclasses import dataclass, field
import json
import math
from pathlib import Path, PurePosixPath

from .artifacts import file_sha256


def _inside(root, relative):
    relative = PurePosixPath(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Asset paths must remain inside their declared root')
    path = (root/str(relative)).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Asset resolves outside its declared root')
    return path


@dataclass(frozen=True)
class Case:
    case_id: str
    group: str
    perspective: str
    scene: str
    first_frame: Path
    schedule: list[dict]
    total_time: float
    metadata: dict
    source: dict
    assets: Path
    evaluation: dict = field(default_factory=dict)


class CaseBank:
    """Read-only bank access; never copies annotations into model output folders."""
    def __init__(self, base_root, metainfo_root):
        self.base_root = Path(base_root).resolve()
        self.metainfo_root = Path(metainfo_root).resolve()
        rows = json.loads((self.metainfo_root/'cases.json').read_text())
        annotation_file=self.metainfo_root/'evaluation_annotations.json'
        self.evaluation={}
        if annotation_file.exists():
            annotations=json.loads(annotation_file.read_text())
            if annotations.get('schema_version')!=1 or annotations.get('catalog_sha256')!=file_sha256(self.metainfo_root/'cases.json'):
                raise ValueError('Evaluation annotations do not match the bank catalog')
            self.evaluation=annotations['cases']
        self.index = {}
        for row in rows:
            key = row['case_id']
            if key in self.index:
                raise ValueError(f'Duplicate case ID: {key}')
            self.index[key] = row

    def case_ids(self, group=None):
        return sorted(k for k in self.index if group is None or k.split('/')[0] == group)

    def get(self, case_id):
        parts = PurePosixPath(case_id).parts
        if (len(parts) != 4 or parts[0] not in ('action_vision', 'physics', 'memory')
                or parts[1] not in ('1st_data', '3rd_data') or '..' in parts):
            raise ValueError('Expected group/view/scene/case_id')
        if case_id not in self.index:
            raise ValueError(f'Case is not in the selected Metainfo: {case_id}')
        row = self.index[case_id]
        if row.get('mapping_status') != 'verified':
            raise ValueError(f'Unverified metadata mapping: {case_id}')
        base = _inside(self.base_root, case_id)
        for name in ('action.json', 'first_frame.png'):
            if file_sha256(base/name) != row.get('base_hashes', {}).get(name):
                raise ValueError(f'Base bank does not match Metainfo: {case_id}/{name}')
        actions = json.loads((base/'action.json').read_text())
        schedule = actions['actions']
        total = float(actions['total_time'])
        if not schedule or not math.isfinite(total) or total <= 0:
            raise ValueError('A positive action schedule is required')
        for segment in schedule:
            duration = segment['duration']
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError('Action durations must be positive and finite')
            if not isinstance(segment['keys'], list) or any(k not in 'wasdijkl' or len(k) != 1
                                                           for k in segment['keys']):
                raise ValueError('Unsupported action keys')
        if not math.isclose(sum(x['duration'] for x in schedule), total, abs_tol=1e-3):
            raise ValueError('Segment durations do not sum to total_time')
        assets = _inside(self.metainfo_root, 'source_cases/'+row['source_id'])
        return Case(case_id, parts[0], parts[1], parts[2], base/'first_frame.png',
                    schedule, total, json.loads((assets/'metadata.json').read_text()),
                    json.loads((assets/'source.json').read_text()), assets, self.evaluation.get(case_id,{}))
