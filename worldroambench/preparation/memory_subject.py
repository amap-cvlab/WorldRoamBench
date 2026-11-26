"""SAM2 subject-crop preparation, independent of VLM scoring."""
import json, os, queue, sys, tempfile, types, uuid
from pathlib import Path
from ..artifacts import file_sha256
from .memory_scene import _link

def sam2_predictor(checkpoint, *, device='cuda:0', config='configs/sam2.1/sam2.1_hiera_l.yaml'):
    import torch, torchvision
    from sam2.build_sam import build_sam2_video_predictor
    return build_sam2_video_predictor(config_file=config,ckpt_path=str(checkpoint),device=device)

def _context(module):
    context=module.__dict__.copy()
    for name,fn in list(context.items()):
        if isinstance(fn,types.FunctionType) and fn.__module__==module.__name__:
            context[name]=types.FunctionType(fn.__code__,context,fn.__name__,fn.__defaults__,fn.__closure__)
    return context

def prepare_subject(video, subject_mask, destination, *, checkpoint, device='cuda:0'):
    destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    hashes={name:file_sha256(path) for name,path in
            [('video',video),('subject_mask',subject_mask),('checkpoint',checkpoint)]}
    predictor=sam2_predictor(checkpoint,device=device)
    from ..eval_pipelines import _memory_subject_baseline as source
    context=_context(source)
    context['gpu_pool']=queue.Queue();context['gpu_pool'].put(0)
    context['get_video_predictor_on']=lambda _:predictor
    captured=[]
    def capture(images):
        captured.extend(images)
        return {'subject_consistency_score':1}
    context['call_vlm']=capture
    with tempfile.TemporaryDirectory(prefix='wrb-scs-') as td:
        case=Path(td)
        _link(video,case/'video_pred.mp4')
        _link(subject_mask,case/'subject_mask.png')
        result=context['evaluate_single_case'](str(case),20,50)
    if result is None or (result.get('error') and result.get('scs') is None):
        raise RuntimeError('Subject preparation failed: '+str(result))
    selection={k:result[k] for k in ['N','valid_count','missing_count','total_frames','delta',
                                    'valid_frames','missing_frames'] if k in result}
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging=destination.with_name(destination.name+'.partial-'+uuid.uuid4().hex);staging.mkdir()
    (staging/'crops.json').write_text(json.dumps({'images':captured,'selection':selection}))
    metadata={'schema_version':1,'kind':'memory_subject_crops','video_sha256':hashes['video'],
              'profile':'scs-v6-delta20-minarea50','source_hashes':hashes,
              'files':{'crops.json':file_sha256(staging/'crops.json')}}
    (staging/'artifact.json').write_text(json.dumps(metadata,indent=2))
    staging.rename(destination)
    return metadata

def prepare_control(video, subject_mask, destination, *, checkpoint, device='cuda:0'):
    destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    predictor=sam2_predictor(checkpoint,device=device)
    from ..eval_pipelines import _memory_control_baseline as source
    context=_context(source)
    context['get_sam2_video_predictor']=lambda:predictor
    destination.mkdir(parents=True)
    path=context['generate_mask_video'](str(video),str(subject_mask),str(destination),20)
    if not path:raise RuntimeError('SAM2 control preparation produced no masks')
    return write_control(path,video,destination/'control.json')

def write_control(mask_video, video, output):
    from ..eval_pipelines._memory_control_baseline import analyze_mask_video
    result=analyze_mask_video(str(mask_video),.4)
    if result.get('error'):raise RuntimeError(result['error'])
    metadata={'schema_version':1,'kind':'memory_control','reference':'sliding_prev_frame',
              'video_sha256':file_sha256(video),'mask_sha256':file_sha256(mask_video),
              'full_control':int(result['control_rate']>=.9),'result':result}
    Path(output).write_text(json.dumps(metadata,indent=2))
    return metadata
