"""Explicit preparation recipes. Each invocation runs one owned artifact task."""
import json
from pathlib import Path
from ..configuration import preparation_config, validate_fields
def prepare_from_config(path, *, submission_dir=None, case_id=None):
    path=Path(path).resolve();spec=json.loads(path.read_text())
    validate_fields(spec, ('schema_version','kind','inputs','output','config'), context='preparation')
    kind=spec['kind']
    config=preparation_config(kind,spec.get('config',{}))
    if spec.get('schema_version')!=1:raise ValueError('Unsupported preparation schema')
    def resolve(raw):
        p=Path(raw);return str(p if p.is_absolute() else path.parent/p)
    inputs={k:resolve(v) for k,v in spec['inputs'].items()}
    if (submission_dir is None) != (case_id is None):
        raise ValueError('submission_dir and case_id must be supplied together')
    if submission_dir is not None:
        from ..submission import scan_submission, require_video
        if config.get('case_id') is not None and config['case_id'] != case_id:
            raise ValueError('Preparation recipe case mismatch')
        video=require_video(scan_submission(submission_dir),case_id)
        inputs['video']=video
    output=resolve(spec['output'])
    if kind=='physics.optics_0818':
        from .optics import prepare_optics_0818
        return prepare_optics_0818(inputs['raw_result'],inputs['case_review'],inputs['frame_quality_directory'],
            inputs['video'],inputs['context'],inputs['case_assets'],output)
    if kind=='visual.scores':
        from .visual import prepare_visual_scores
        return prepare_visual_scores(inputs['video'],inputs['weights'],output,device=config.get('device','cuda:0'),batch_size=config.get('batch_size',8))
    if kind=='case.context':
        from .case_context import prepare_case_context
        steps=config.get('n_steps')
        if steps is None and inputs.get('geometry'):
            from ..artifacts import load_geometry,file_sha256
            arrays,_=load_geometry(inputs['geometry'],video_sha256=file_sha256(inputs['video']))
            steps=len(arrays['cam_c2w'])
        return prepare_case_context(inputs['base_bank'],inputs['metainfo'],config['case_id'],output,metric=config['metric'],n_steps=steps,alignment=config.get('alignment'),actions_file=inputs.get('actions'))
    if kind=='pose.megasam_dav3':
        from .megasam import prepare_megasam
        return prepare_megasam(inputs['video'],output,source_tree=inputs['source_tree'],megasam_checkpoint=inputs['megasam_checkpoint'],dav3_weights=inputs['dav3_weights'],dav3_source=inputs.get('dav3_source'),device=config.get('device','0'))
    if kind=='pose.vipe':
        from .vipe import prepare_vipe
        return prepare_vipe(inputs['video'],output,source_tree=inputs['source_tree'],hf_cache=inputs['hf_cache'],torch_cache=inputs['torch_cache'],runtime_cache=inputs['runtime_cache'],save_visualization=config.get('save_visualization',False))
    if kind=='geometry.align_megasam':
        from .geometry import prepare
        return prepare(inputs['source'],inputs['video'],output,pose_source=config.get('pose_source','megasam_dav3'))
    if kind=='memory.turning_point':
        from .memory_turning import prepare_turning_point
        return prepare_turning_point(inputs['pose'],inputs['actions'],output,video=inputs.get('video'))
    if kind=='memory.scene':
        from .memory_scene import prepare_scene
        return prepare_scene(inputs['vipe_directory'],inputs['video'],inputs['turning_point'],output,
            segformer_weights=inputs['segformer_weights'],subject_mask=inputs.get('subject_mask'),
            subject_masks_directory=inputs.get('subject_masks_directory'),
            scene_type=config['scene_type'],perspective=config['perspective'],device=config.get('device','cuda:0'),
            ptv3_checkpoint=inputs['ptv3_checkpoint'])
    if kind=='memory.scene_masks':
        from .memory_masks import prepare_scene_masks
        return prepare_scene_masks(inputs['pose'],inputs['turning_point'],inputs['video'],inputs['subject_mask'],output,checkpoint=inputs['checkpoint'],device=config.get('device','cuda:0'))
    if kind=='memory.subject_crops':
        from .memory_subject import prepare_subject
        return prepare_subject(inputs['video'],inputs['subject_mask'],output,
                               checkpoint=inputs['checkpoint'],device=config.get('device','cuda:0'))
    if kind=='memory.control':
        from .memory_subject import prepare_control
        return prepare_control(inputs['video'],inputs['subject_mask'],output,
                               checkpoint=inputs['checkpoint'],device=config.get('device','cuda:0'))
    if kind=='physics.control':
        from .physics_control import prepare_physics_control
        return prepare_physics_control(inputs['video'],inputs['subject_mask'],output,checkpoint=inputs['checkpoint'],case_id=config['case_id'],device=config.get('device','cuda:0'))
    if kind=='physics.fpv_review':
        from .physics_fpv import prepare_review_frames
        return prepare_review_frames(inputs['video'],output)
    raise ValueError('Unsupported preparation kind: '+kind)
