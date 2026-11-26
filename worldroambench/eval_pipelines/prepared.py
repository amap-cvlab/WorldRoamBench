"""Score versioned, video-bound intermediate measurements without model inference."""
import json
from pathlib import Path
from ..artifacts import file_sha256
from ..results import Result
from .._protocol import PHYSICS_3D_PROTOCOL


def prepared_job(job):
    d=json.loads(Path(job.inputs['evidence']).read_text())
    if d.get('schema_version')!=1 or d.get('kind')!='prepared_measurements':
        raise ValueError('Unsupported prepared measurement artifact')
    if d.get('case_id')!=job.case_id or d.get('metric')!=job.metric:
        raise ValueError('Prepared measurement case/metric mismatch')
    if d.get('video_sha256')!=file_sha256(job.inputs['video']):
        raise ValueError('Prepared measurements belong to another video')
    source=d.get('sources')
    if not isinstance(source,dict) or not source:raise ValueError('Measurement provenance is required')
    data=d['data'];provenance={'execution_mode':'prepared_measurements','sources':source}
    if job.metric=='memory':
        from .memory import score_distance_statistics
        if d.get('profile')!='memory-default-fs3-within5000-fpv' or job.config.get('perspective','first_person')!='first_person':
            raise ValueError('Prepared NN statistics require the fixed FPV profile')
        result=score_distance_statistics(within_observation=data['wA'],within_revisit=data['wB'],observation_to_revisit=data['a2b_mean'],revisit_to_observation=data['b2a_mean'])
        return Result(job.case_id,job.metric,'scored',result['combined_score'],diagnostics=result,provenance=provenance)
    if job.metric=='physics.3d':
        from .physics_3d import score_alignment
        from .physics_3d_initial_frame import initial_frame_decision
        if d.get('profile')!=PHYSICS_3D_PROTOCOL:raise ValueError('Prepared 3D protocol mismatch')
        if d.get('first_frame_sha256')!=file_sha256(job.inputs['first_frame']):raise ValueError('Reference first-frame mismatch')
        initial=initial_frame_decision(data['musiq'],data['center_mae'])
        provenance['protocol']=PHYSICS_3D_PROTOCOL
        if not initial['valid']:return Result(job.case_id,job.metric,'invalid',reason=initial['reason'],diagnostics={'initial_frame':initial},provenance=provenance)
        result=score_alignment(data['alignment']);result.update(protocol=PHYSICS_3D_PROTOCOL,initial_frame=initial)
        if result['score'] is None:return Result(job.case_id,job.metric,'invalid',reason='no_scoreable_roi',diagnostics=result,provenance=provenance)
        return Result(job.case_id,job.metric,'scored',result['score'],diagnostics=result,provenance=provenance)
    if job.metric=='physics.fpv':
        from . import _physics_baseline as baseline
        if d.get('profile')!='physics-v4-pass-review':raise ValueError('Prepared mechanics protocol mismatch')
        m=data['metrics'];kind=data['case_class']
        if data['source_generation'] not in ('v3','v4') or kind not in ('A','B','C'):raise ValueError('Unsupported mechanics source/class')
        if data['source_generation']=='v3' or kind=='B' or (kind=='C' and not data.get('c_native',True)):status=baseline.classify_clipping(m)
        elif kind=='A':status=baseline.classify_oblique_wall(m['bev_w'],m['expected_lat_sign'])
        elif kind=='C':status=baseline.classify_interference(m['bev_w'])
        else:raise ValueError('Unsupported mechanics class')
        initial_status=status
        if status=='pass':
            status=data.get('recorded_review_status')
            if status not in ('pass','fail'):return Result(job.case_id,job.metric,'missing',reason='Recorded PASS review decision required',diagnostics={'geometric_status':initial_status})
            provenance['review']='recorded_legacy_decision'
        diagnostics={'geometric_status':initial_status,'status':status,'metrics':m}
        if status not in ('pass','fail'):return Result(job.case_id,job.metric,'invalid',reason=str(status),diagnostics=diagnostics,provenance=provenance)
        return Result(job.case_id,job.metric,'scored',float(status=='pass'),diagnostics=diagnostics,provenance=provenance)
    raise ValueError('Unsupported prepared measurement metric')
