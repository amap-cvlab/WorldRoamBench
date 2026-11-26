"""Optics evaluation for first- and third-person videos."""
import os,sys,json,math
from pathlib import Path
from ..artifacts import file_sha256,config_sha256
from ..results import Result
from ..vlm import live_client
from ..replay_questions import QuestionReplayClient

from .._protocol import optics_version as selected_version
from ..configuration import METRIC_FIELDS, validate_fields


def _prepared_0818(job, context):
    from .optics_0818 import score_0818, PROTOCOL
    p = Path(job.inputs['optics_evidence'])
    d = json.loads(p.read_text())
    if d.get('schema_version') != 1 or d.get('kind') != 'physics_optics_0818_evidence':
        raise ValueError('Unsupported 0818 evidence artifact')
    if d.get('case_id') != job.case_id or d.get('video_sha256') != file_sha256(job.inputs['video']):
        raise ValueError('0818 evidence case/video mismatch')
    if d.get('context_sha256') != config_sha256(context):
        raise ValueError('0818 evidence context mismatch')
    if d.get('reference_sha256') != file_sha256(Path(job.inputs['case_assets'])/'first_frame.png'):
        raise ValueError('0818 reference mismatch')
    segment = d['segment']
    if segment not in ('v4_new', 'v3_reuse'):
        raise ValueError('Unsupported 0818 segment')
    result = score_0818(d['raw_result'], degraded=d['case_review']['degraded'],
                       frame_quality={int(k): v for k, v in d['frame_quality'].items()})
    provenance = {'execution_mode': 'prepared_evidence', 'protocol': PROTOCOL,
                  'perspective': 'first_person', 'segment': segment,
                  'evidence_sha256': file_sha256(p)}
    if not result['valid']:
        return Result(job.case_id, job.metric, 'invalid', reason=result['reason'],
                      diagnostics=result, provenance=provenance)
    return Result(job.case_id, job.metric, 'scored', result['score'],
                  diagnostics=result, provenance=provenance)


def optics_job(job):
    validate_fields(job.config, METRIC_FIELDS["physics.optics"], context="physics.optics config")
    context=json.loads(Path(job.inputs['context']).read_text())
    if context['case_id']!=job.case_id:raise ValueError('Context case mismatch')
    view=context['perspective'];category=context['category'];metadata=context['metadata']
    if view not in ['first_person','third_person']:raise ValueError('Unknown perspective')
    version=selected_version(view)
    if view=='third_person':
        if 'control' not in job.inputs or not Path(job.inputs['control']).exists():return Result(job.case_id,job.metric,'missing',reason='control artifact required')
        control=json.loads(Path(job.inputs['control']).read_text());rate=control['control_rate']
        if not math.isfinite(rate) or not 0<=rate<=1:raise ValueError('Invalid control rate')
        if control.get('video_sha256')!=file_sha256(job.inputs['video']):raise ValueError('Control video mismatch')
        if rate<.5:return Result(job.case_id,job.metric,'invalid',reason='optics_control_rate_below_0.5')
    mode=job.config.get('execution_mode','live')
    if mode=='prepared':
        if version!='0818':raise ValueError('Prepared 0818 evidence requires FPV protocol 0818')
        if 'optics_evidence' not in job.inputs or not Path(job.inputs['optics_evidence']).exists():
            return Result(job.case_id,job.metric,'missing',reason='0818 evidence required')
        return _prepared_0818(job,context)
    segment=job.config.get('optics_segment',context.get('optics_segment'))
    if version=='0818' and segment not in ('v4_new','v3_reuse'):
        return Result(job.case_id,job.metric,'missing',reason='0818 requires optics_segment: v4_new or v3_reuse')
    if mode not in ['live','replay']:raise ValueError('Explicit live/replay mode required')
    if mode=='replay':
        if 'cassette' not in job.inputs or not Path(job.inputs['cassette']).exists():
            return Result(job.case_id,job.metric,'missing',reason='Missing optics replay cassette')
        d=json.loads(Path(job.inputs['cassette']).read_text())
        if d['video_sha256']!=file_sha256(job.inputs['video']) or d['context_sha256']!=config_sha256(context):raise ValueError('Cassette input mismatch')
        if d['reference_sha256']!=file_sha256(Path(job.inputs['case_assets'])/'first_frame.png'):raise ValueError('Reference mismatch')
        client=QuestionReplayClient(d['records'])
    else:client=live_client(base_url=job.config['base_url'])
    if category=='reflection':
        from .optics_protocols.reflection import ReflectionProtocol
        protocol=ReflectionProtocol()
    elif category in ['occlusion','shadow']:
        from .optics_protocols.occlusion import OcclusionProtocol
        protocol=OcclusionProtocol()
    else:raise ValueError('Unsupported optics category')
    result=protocol.evaluate(video_path=job.inputs['video'],metadata=metadata,
        case_dir=job.inputs['case_assets'],client=client,model='qwen3-vl-plus',
        skip_validity=True,max_seconds=65)
    if version=='0818':
        from .optics_0818 import score_0818, PROTOCOL
        from .optics_review import review_0818
        details=result.get('details') if isinstance(result.get('details'),dict) else {}
        fine=details.get('tier2_fine') if isinstance(details.get('tier2_fine'),dict) else {}
        if fine.get('per_frame') and result.get('score') is not None:
            review,quality,evidence=review_0818(job.inputs['video'],result,client)
            result=score_0818(result,degraded=review['degraded'],frame_quality=quality)
            result['case_review']=review;result['quality_reviews']=evidence
        else:
            result=score_0818(result,degraded=False,frame_quality={})
        if mode=='replay':client.assert_consumed()
        provenance={'execution_mode':mode,'protocol':PROTOCOL,'perspective':view,'segment':segment}
        if not result['valid']:
            return Result(job.case_id,job.metric,'invalid',reason=result['reason'],diagnostics=result,provenance=provenance)
        return Result(job.case_id,job.metric,'scored',result['score'],diagnostics=result,provenance=provenance)
    if mode=='replay':client.assert_consumed()
    if not result['valid']:return Result(job.case_id,job.metric,'invalid',reason='protocol_invalid',diagnostics=result)
    raw=result['score'];score=float(raw>=.5) if view=='third_person' else float(raw)
    return Result(job.case_id,job.metric,'scored',score,diagnostics=result,
                  provenance={'execution_mode':mode,'protocol':'optics-0925-raw','perspective':view})
