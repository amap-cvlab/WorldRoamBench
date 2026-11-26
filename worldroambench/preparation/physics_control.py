"""Prepare Physics control rates from raw SAM2 masks (before lossy video encoding)."""
import json,types,uuid
from pathlib import Path
import numpy as np
from ..artifacts import file_sha256
from .memory_subject import sam2_predictor

def prepare_physics_control(video,subject_mask,destination,*,case_id,checkpoint,device='cuda:0'):
    destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    from . import _physics_control_baseline as source
    predictor=sam2_predictor(checkpoint,device=device)
    import cv2
    mask=cv2.imread(str(subject_mask),cv2.IMREAD_GRAYSCALE)
    if mask is None:raise ValueError('Cannot decode initial subject mask')
    context=dict(source.__dict__,get_predictor=lambda:predictor)
    fn=types.FunctionType(source.propagate_mask.__code__,context)
    masks=fn(str(video),mask,20)
    if not masks:raise RuntimeError('SAM2 produced no masks')
    stats=source.analyze_masks(masks,.4)
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging=destination.with_name(destination.name+'.partial-'+uuid.uuid4().hex);staging.mkdir()
    indices=sorted(masks)
    np.savez_compressed(staging/'masks.npz',frame_indices=np.asarray(indices),
                        masks=np.stack([masks[i] for i in indices]))
    result={'schema_version':1,'kind':'physics_control','case_id':case_id,
            'video_sha256':file_sha256(video),'reference':'sliding_prev_frame',
            'frame_interval':20,'iou_threshold':.4,**stats}
    (staging/'control.json').write_text(json.dumps(result,indent=2))
    artifact={'schema_version':1,'kind':'physics_control_preparation',
              'video_sha256':result['video_sha256'],
              'source_hashes':{'subject_mask':file_sha256(subject_mask),'checkpoint':file_sha256(checkpoint)},
              'files':{p.name:file_sha256(p) for p in staging.iterdir() if p.is_file()}}
    (staging/'artifact.json').write_text(json.dumps(artifact,indent=2))
    staging.rename(destination)
    return artifact
