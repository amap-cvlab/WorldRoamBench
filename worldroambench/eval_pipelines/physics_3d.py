"""Initial-frame validation, ROI retrieval and perceptual-distance scoring."""
import json, os
from pathlib import Path
from .._protocol import PHYSICS_3D_PROTOCOL
from .physics_3d_initial_frame import validate_initial_frame

def score_alignment(alignment):
    scores=[];total=collapsed=outside=0
    for frame in alignment['frames']:
        values=[]
        for lm in frame['landmarks']:
            total+=1
            distance=lm['lpips'] if lm['status']=='matched' else 1.
            if distance<=.35:values.append(max(0.,(.5-distance)/.5))
            elif distance<.55:collapsed+=1;values.append(0.)
            else:outside+=1
        if values:scores.append(sum(values)/len(values))
    return {'score':sum(scores)/len(scores) if scores else None,
            'total_rois':total,'collapsed_rois':collapsed,'out_of_view_rois':outside,
            'protocol':'physics-v7-roi2th'}

def evaluate_video(video,gt_bank,output,*,torch_home,first_frame,musiq_weights):
    initial = validate_initial_frame(video,first_frame,musiq_weights=musiq_weights)
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    (out/'initial_frame.json').write_text(json.dumps(initial,indent=2))
    if not initial['valid']:
        result={'score':None,'reason':initial['reason'],'initial_frame':initial,
                'protocol':PHYSICS_3D_PROTOCOL}
        (out/'metrics.json').write_text(json.dumps(result,indent=2))
        return result
    import torch,torchvision
    os.environ['TORCH_HOME']=str(torch_home)
    checkpoint=Path(torch.hub.get_dir())/'checkpoints/alexnet-owt-7be5be79.pth'
    if not checkpoint.is_file():raise FileNotFoundError('Prepare AlexNet weights before scoring')
    from . import _physics_3d_baseline as b
    predicted,indices,total=b.sample_pred_frames(str(video),16)
    refs,names=b.load_gt_frames(str(gt_bank));landmarks=b.load_propagated_landmarks(str(gt_bank))
    frames=b.per_roi_retrieval(predicted,refs,names,landmarks,target_size=(960,540))
    alignment={'frames':frames,'sampled_pred_indices':indices,'num_pred_samples':16,
               'total_video_frames':total}
    result=score_alignment(alignment)
    result.update(protocol=PHYSICS_3D_PROTOCOL,initial_frame=initial)
    if result['score'] is None:result['reason']='no_scoreable_roi'
    (out/'alignment.json').write_text(json.dumps(alignment,indent=2))
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    return result
