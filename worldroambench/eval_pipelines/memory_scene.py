"""Memory scene scoring consumes immutable, already aligned point clouds."""
import json, types
from pathlib import Path
import numpy as np
from ..artifacts import file_sha256, config_sha256

def load_runtime():
    import torch
    import open3d
    import torchvision
    from . import _memory_geometry_baseline as base
    return base

def pipeline_context(view, turning_point):
    """Isolate mutable scene state for each run."""
    base=load_runtime()
    if view=='first_person':
        from . import _memory_fpv_baseline as module
    elif view=='third_person':
        from . import _memory_tpv_baseline as module
    else:
        raise ValueError('Unsupported Memory perspective')
    context=module.__dict__.copy()
    for name,value in list(context.items()):
        if isinstance(value,types.FunctionType) and value.__module__==module.__name__:
            context[name]=types.FunctionType(value.__code__,context,value.__name__,
                                            value.__defaults__,value.__closure__)
    context['resolve_turning_point']=lambda *_:(
        int(turning_point['forward_end']),int(turning_point['backward_start']),
        int(turning_point['num_frames_evaluated']))
    return context

def score_scene(directory, *, video_sha256, device='cuda:0'):
    """NN scoring only; never loads SegFormer, SAM2 or a pose inference model."""
    directory=Path(directory)
    meta=json.loads((directory/'artifact.json').read_text())
    if meta.get('schema_version')!=1 or meta.get('kind')!='memory_scene':
        raise ValueError('Unsupported Memory scene contract')
    if meta.get('video_sha256')!=video_sha256:
        raise ValueError('Artifact belongs to a different video')
    if meta.get('config_sha256')!=config_sha256(meta['config']):
        raise ValueError('Memory configuration fingerprint mismatch')
    points=directory/'points.npz'
    if meta.get('files',{}).get('points.npz')!=file_sha256(points):
        raise ValueError('Memory points fingerprint mismatch')
    with np.load(points,allow_pickle=False) as data:
        pa,pb=data['forward'],data['backward_aligned']
    for arr in [pa,pb]:
        if arr.ndim!=2 or arr.shape[1]!=3 or len(arr)<100 or not np.isfinite(arr).all():
            raise ValueError('Invalid prepared point cloud')
    from . import _memory_nn_baseline as nn
    from .memory import score_distance_statistics
    wa=nn.compute_within_nn(pa,5000,device)
    wb=nn.compute_within_nn(pb,5000,device)
    ab,ba=nn.compute_cross_nn(pa,pb,30000,device)
    metrics=score_distance_statistics(within_observation=float(wa.mean()) if len(wa) else 0.,
        within_revisit=float(wb.mean()) if len(wb) else 0.,
        observation_to_revisit=float(ab.mean()),revisit_to_observation=float(ba.mean()))
    metrics.pop('protocol')
    return {'score':metrics['combined_score'],'metrics':metrics,
            'preparation':meta['diagnostics'],'provenance':meta}
