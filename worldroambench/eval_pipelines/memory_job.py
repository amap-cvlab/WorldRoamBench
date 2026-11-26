"""Final Memory evaluation over separately prepared scene, subject and control."""
import json
from pathlib import Path
from ..artifacts import file_sha256
from ..results import Result
from .memory_scene import score_scene
from .memory import combine_memory_scores

def _aux(path,kind,video_hash):
    value=json.loads(Path(path).read_text())
    if value.get('schema_version')!=1 or value.get('kind')!=kind:
        raise ValueError('Unsupported Memory auxiliary artifact')
    if value.get('video_sha256')!=video_hash:
        raise ValueError('Memory auxiliary artifact belongs to a different video')
    return value

def memory_job(job):
    if job.config.get('execution_mode')=='prepared':
        from .prepared import prepared_job
        return prepared_job(job)
    video_hash=file_sha256(job.inputs['video'])
    perspective=job.config.get('perspective','first_person')
    if perspective not in ('first_person','third_person'):
        raise ValueError('Unsupported Memory perspective')
    subject=None;control=None
    if perspective=='third_person':
        if 'control' not in job.inputs or not Path(job.inputs['control']).exists():
            return Result(job.case_id,job.metric,'missing',reason='Missing Memory control artifact')
        control=_aux(job.inputs['control'],'memory_control',video_hash)
        if control.get('reference')!='sliding_prev_frame':
            raise ValueError('Memory requires sliding previous-frame control')
        if control.get('full_control') not in (0,1):
            raise ValueError('Missing control decision')
        if control['full_control']==0:
            return Result(job.case_id,job.metric,'invalid',reason='sliding control gate rejected',
                          diagnostics={'control':control})
        required='subject_crops' if 'subject_crops' in job.inputs else 'subject'
        if required not in job.inputs or not Path(job.inputs[required]).exists():
            return Result(job.case_id,job.metric,'missing',reason='Missing Memory subject artifact')
        if 'subject_crops' in job.inputs:
            from .memory_subject import score_subject
            from ..vlm import ReplayClient,live_client
            crop_info=json.loads((Path(job.inputs['subject_crops'])/'crops.json').read_text())
            if crop_info['selection']['valid_count']==0:
                subject=score_subject(job.inputs['subject_crops'],video_sha256=video_hash,client=None)
            else:
                mode=job.config.get('execution_mode','live')
                if mode=='replay':
                    if 'cassette' not in job.inputs or not Path(job.inputs['cassette']).exists():
                        return Result(job.case_id,job.metric,'missing',reason='Missing Memory replay cassette')
                    cassette=json.loads(Path(job.inputs['cassette']).read_text())
                    fingerprint=file_sha256(Path(job.inputs['subject_crops'])/'artifact.json')
                    if cassette.get('video_sha256')!=video_hash or cassette.get('artifact_sha256')!=fingerprint:
                        raise ValueError('Memory subject cassette identity mismatch')
                    client=ReplayClient(cassette['responses'],model='qwen3-vl-plus',
                                        request_hashes=cassette.get('request_hashes'))
                elif mode=='live':client=live_client(base_url=job.config['base_url'])
                else:raise ValueError('Unsupported Memory execution mode')
                subject=score_subject(job.inputs['subject_crops'],video_sha256=video_hash,client=client)
                if mode=='replay' and client.position!=len(client.responses):
                    raise ValueError('Unused Memory replay responses')
        else:
            subject=_aux(job.inputs['subject'],'memory_subject',video_hash)
        if subject.get('score') is None:raise ValueError('Subject scoring failed or is missing')
    scene=score_scene(job.inputs['scene'],video_sha256=video_hash,
                      device=job.config.get('device','cuda:0'))
    prepared_view=scene['provenance']['config']['perspective']
    if prepared_view!=perspective:raise ValueError('Memory perspective does not match preparation')
    score=scene['score'] if subject is None else combine_memory_scores(
        scene['score'],subject['score'],full_control=control['full_control'])
    return Result(job.case_id,job.metric,'scored',score,
        diagnostics={'scene':scene['metrics'],'subject':subject,'control':control,
                     'preparation':scene['preparation']},
        provenance={'execution_mode':'prepared_artifacts','scene':scene['provenance'],
                    'cohort':'requested_cases_only'})
