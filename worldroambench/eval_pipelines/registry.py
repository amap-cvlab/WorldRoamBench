"""Runnable evaluators over prepared artifacts."""
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from ..configuration import METRIC_FIELDS
from .._protocol import PHYSICS_3D_PROTOCOL
from ..artifacts import load_geometry, file_sha256
from ..results import Result
from ..launch.runner import Evaluator

_KEYS=dict(zip('wsadijkl',['forward','backward','left','right','look_up','look_left','look_down','look_right']))
_ORDER=['forward','backward','left','right','look_up','look_down','look_left','look_right']

def action_labels(path):
    data=json.loads(Path(path).read_text())
    if 'labels' in data:
        return data['labels']
    entries=data['actions']
    if any('duration' in x for x in entries):
        raise ValueError('Provide aligned per-frame actions; second-based schedules require explicit preparation')
    labels=[]
    for entry in entries:
        keys=entry.get('keys',[])
        if any(k not in _KEYS for k in keys):
            raise ValueError('Unknown action key')
        parts=sorted((_KEYS[k] for k in keys),key=_ORDER.index)
        labels.append('+'.join(parts) if parts else 'no_op')
    return labels

def action_job(job):
    from .action import decode_actions
    from .trajectory import score_trajectory
    source=job.config.get('pose_source','megasam_dav3')
    arrays,meta=load_geometry(job.inputs['geometry'],video_sha256=file_sha256(job.inputs['video']),pose_source=source)
    poses=arrays['cam_c2w']
    if not np.array_equal(arrays['frame_indices'],np.arange(len(poses))):
        raise ValueError('Action requires prepared dense poses; scorer will not interpolate')
    labels=action_labels(job.inputs['actions'])
    n=min(len(labels),len(poses)-1)
    if n<7:raise ValueError('Too few aligned frames')
    label_document=json.loads(Path(job.inputs['actions']).read_text())
    canonical=label_document.get('kind')=='action_labels'
    if canonical and (label_document.get('schema_version')!=1 or label_document.get('case_id')!=job.case_id):
        raise ValueError('Action label artifact case/schema mismatch')
    view=job.config.get('perspective',label_document.get('perspective','first_person') if canonical else 'first_person')
    if canonical and label_document.get('perspective')!=view:raise ValueError('Action perspective mismatch')
    discrete=decode_actions(poses,labels[:n],pose_source=source)
    trajectory=score_trajectory(poses,labels,perspective=view)
    terms=[discrete['partial_accuracy'],trajectory['TrajScore']]
    if view=='first_person':terms.append(discrete['accuracy'])
    return Result(job.case_id,job.metric,'scored',sum(terms)/len(terms),
        diagnostics={'strict_accuracy':discrete['accuracy'],'partial_accuracy':discrete['partial_accuracy'],
                     'trajectory':trajectory,'decoder':discrete['decoder'],'n_steps':n},
        provenance={'execution_mode':'prepared_artifacts','pose_source':source,'artifact':meta})

def visual_job(job):
    from .visual import score_visual
    d=json.loads(Path(job.inputs['scores']).read_text())
    if 'video' in job.inputs and d.get('video_sha256')!=file_sha256(job.inputs['video']):
        raise ValueError('Visual scores must be bound to the submitted video')
    result=score_visual(d['imaging'],d['aesthetic'],fps=d['fps'])
    return Result(job.case_id,job.metric,'scored',result['score'],diagnostics=result,
                  provenance={'execution_mode':'prepared_frame_scores'})

_visual_models={}

def visual_video_job(job):
    from .visual_video import VisualModels
    key=(str(Path(job.inputs['weights']).resolve()),job.config.get('device','cuda:0'))
    if key not in _visual_models:_visual_models[key]=VisualModels(*key)
    d=_visual_models[key].score_video(job.inputs['video'],batch_size=job.config.get('batch_size',8))
    return Result(job.case_id,job.metric,'scored',d['score'],diagnostics=d,
                  provenance={'execution_mode':'model_inference'})

def physics_3d_job(job):
    if job.config.get('execution_mode')=='prepared':
        from .prepared import prepared_job
        return prepared_job(job)
    from .physics_3d import evaluate_video
    d=evaluate_video(job.inputs['video'],job.inputs['gt_bank'],job.config['evidence_dir'],
                     torch_home=job.inputs['weights'],first_frame=job.inputs['first_frame'],
                     musiq_weights=job.inputs['musiq_weights'])
    provenance={'execution_mode':'model_inference','protocol':PHYSICS_3D_PROTOCOL}
    if d['score'] is None:return Result(job.case_id,job.metric,'invalid',reason=d['reason'],diagnostics=d,provenance=provenance)
    return Result(job.case_id,job.metric,'scored',d['score'],diagnostics=d,provenance=provenance)

def registry():
    from .physics_fpv import physics_fpv_job
    from .memory_job import memory_job
    from .optics import optics_job
    from .tpv_job import tpv_job
    evaluators = {'physics.fpv':Evaluator(('video',),physics_fpv_job,'physics-v4-pass-review',input_sets=(('geometry','context'),('evidence',))),
            'memory':Evaluator(('video',),memory_job,'memory-default-fs3-within5000-sliding',input_sets=(('scene',),('evidence',))),
            'physics.optics':Evaluator(('video','context','case_assets'),optics_job,'optics-fpv0818-tpv0925-v2'),
            'physics.tpv':Evaluator(('video','context','control'),tpv_job,'tpv-0924-single-run'),
            'physics.3d':Evaluator(('video','first_frame'),physics_3d_job,PHYSICS_3D_PROTOCOL,input_sets=(('gt_bank','weights','musiq_weights'),('evidence',))),
            'visual.video':Evaluator(('video','weights'),visual_video_job,'visual-models-driftw-v1'),
            'action':Evaluator(('geometry','actions','video'),action_job,'action-compass-v3-traj-v1'),
            'visual':Evaluator(('scores',),visual_job,'visual-driftw-v1')}

    return {name: replace(evaluator, allowed_config=METRIC_FIELDS[name])
            for name, evaluator in evaluators.items()}
