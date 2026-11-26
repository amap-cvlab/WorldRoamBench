"""Prepare Memory scene SAM2 masks at the exact fs=3 scoring indices."""
import json,types,uuid
from pathlib import Path
import numpy as np
from ..artifacts import file_sha256
from .memory_subject import sam2_predictor

def prepare_scene_masks(pose,turning_point,video,subject_mask,destination,*,checkpoint,device='cuda:0'):
    destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    predictor=sam2_predictor(checkpoint,device=device)
    import torch,cv2
    from . import _memory_masks_baseline as source
    with np.load(pose,allow_pickle=False) as data:
        count=len(data['data']);indices=data['inds'] if 'inds' in data else np.arange(count)
    tp=json.loads(Path(turning_point).read_text())
    fwd,bwd=int(tp['forward_end']),int(tp['backward_start'])
    stride=max(1,int(tp['num_frames_evaluated'])//count)
    if fwd>=count or bwd>=count:fwd,bwd=min(fwd//stride,count-1),min(bwd//stride,count-1)
    target=np.unique(np.concatenate([np.arange(0,fwd+1,3),np.arange(bwd,count,3)])).astype(int)
    cap=cv2.VideoCapture(str(video));video_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release()
    context=dict(source.__dict__,torch=torch,_get_sam2_video_predictor=lambda:predictor)
    fn=types.FunctionType(source.propagate_subject_mask.__code__,context,
                          argdefs=source.propagate_subject_mask.__defaults__)
    masks=fn(str(video),str(subject_mask),target,frame_skip=3,
             frame_map=indices if video_count>count else None)
    if not set(target)<=set(masks):raise RuntimeError('SAM2 masks missing required frames')
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging=destination.with_name(destination.name+'.partial-'+uuid.uuid4().hex);staging.mkdir()
    selected=sorted(masks);height,width=masks[selected[0]].shape
    path=staging/'sam2_subject_masks.mp4'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10,(width,height),isColor=False)
    if not writer.isOpened():raise RuntimeError('Cannot encode SAM2 mask video')
    for index in selected:writer.write(masks[index].astype(np.uint8)*255)
    writer.release()
    meta={'frame_indices':[int(i) for i in selected],'num_frames':len(selected),'height':height,'width':width,
          'frame_skip':3,'video_source':str(video),'subject_mask_source':str(subject_mask)}
    (staging/'sam2_subject_masks_meta.json').write_text(json.dumps(meta,indent=2))
    artifact={'schema_version':1,'kind':'memory_scene_masks','video_sha256':file_sha256(video),
              'source_hashes':{k:file_sha256(p) for k,p in [('pose',pose),('turning_point',turning_point),
                                 ('subject_mask',subject_mask),('checkpoint',checkpoint)]},
              'files':{p.name:file_sha256(p) for p in staging.iterdir() if p.is_file()}}
    (staging/'artifact.json').write_text(json.dumps(artifact,indent=2))
    staging.rename(destination)
    return artifact
