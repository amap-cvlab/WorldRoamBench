"""Import bound optical judgments and quality-review evidence."""
import json
import uuid
from pathlib import Path
from ..artifacts import file_sha256, config_sha256
from ..eval_pipelines.optics_0818 import score_0818


def prepare_optics_0818(raw_result, case_review, frame_quality_directory, video,
                        context, case_assets, destination):
    destination = Path(destination)
    raw_path, review_path = Path(raw_result), Path(case_review)
    raw = json.loads(raw_path.read_text())
    review = json.loads(review_path.read_text())
    ctx = json.loads(Path(context).read_text())
    if ctx.get('perspective') != 'first_person':
        raise ValueError('0818 cache import is restricted to FPV optics')
    source_case = raw.get('case') or raw.get('v3_id')
    if not isinstance(source_case, str) or Path(source_case).name != source_case or source_case in ('.', '..'):
        raise ValueError('Unsupported historical optics case name')
    if review.get('case') != source_case:
        raise ValueError('Optics raw/review case mismatch')
    segment = review.get('seg')
    if segment not in ('v4_new', 'v3_reuse'):
        raise ValueError('0818 review requires its original segment')
    video_hash = file_sha256(video)
    if not raw.get('video_path'):
        raise ValueError('Historical optics video identity is required')
    if Path(raw['video_path']).resolve() != Path(video).resolve() and file_sha256(raw['video_path']) != video_hash:
        raise ValueError('Historical optics evidence belongs to another video')
    if type(review.get('degraded')) is not bool:
        raise ValueError('Missing recorded degradation decision')
    fine = (raw.get('details') or {}).get('tier2_fine')
    # A skipped fine stage has no frame evidence; scoring records it as invalid.
    fine = fine if isinstance(fine, dict) else {}
    quality = {}; sources = {str(raw_path): file_sha256(raw_path),
                             str(review_path): file_sha256(review_path)}
    for frame in fine.get('per_frame', []):
        if not isinstance(frame, dict) or frame.get('score') is not None or review['degraded']:
            continue
        index = frame['frame_idx']
        path = Path(frame_quality_directory)/f'{source_case}_{index}.json'
        d = json.loads(path.read_text())
        if d.get('case') != source_case or d.get('frame_idx') != index or d.get('model') != review.get('model'):
            raise ValueError('0818 frame-quality identity mismatch')
        if 'normal' not in d:
            raise ValueError('Missing recorded frame quality decision')
        quality[str(index)] = d['normal']; sources[str(path)] = file_sha256(path)
    score_0818(raw, degraded=review['degraded'],
               frame_quality={int(k): v for k, v in quality.items()})
    artifact = {'schema_version': 1, 'kind': 'physics_optics_0818_evidence',
                'case_id': ctx['case_id'], 'video_sha256': video_hash,
                'context_sha256': config_sha256(ctx),
                'reference_sha256': file_sha256(Path(case_assets)/'first_frame.png'),
                'segment': segment, 'raw_result': raw, 'case_review': review,
                'frame_quality': quality, 'sources': sources}
    if destination.exists():
        if json.loads(destination.read_text()) != artifact:
            raise FileExistsError('Existing 0818 artifact has different input identity')
        return {'prepared': str(destination), 'kind': artifact['kind'], 'reused': True}
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name+'.partial-'+uuid.uuid4().hex)
    partial.write_text(json.dumps(artifact, indent=2))
    partial.rename(destination)
    return {'prepared': str(destination), 'kind': artifact['kind'],
            'segment': segment, 'source_files': len(sources)}
