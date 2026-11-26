"""Optional frame-quality preparation for repeated aggregation-only Visual runs."""
import json,uuid
from pathlib import Path
from ..artifacts import file_sha256
_MODELS={}
def prepare_visual_scores(video,weights,destination,*,device='cuda:0',batch_size=8):
    destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    from ..eval_pipelines.visual_video import VisualModels
    from ..eval_pipelines._visual_frames_baseline import VideoStreamReader
    from ..eval_pipelines._visual_inference_baseline import merge_visual_results
    import av
    key=(str(Path(weights).resolve()),device)
    if key not in _MODELS:_MODELS[key]=VisualModels(*key)
    model=_MODELS[key]
    with av.open(str(video)) as container:
        stream=container.streams.video[0];fps=float(stream.average_rate);count=stream.frames
    if count<=0 or fps<=0:raise ValueError('Unknown video frame count/rate')
    reader=VideoStreamReader(str(video),total_frames=count);result=None
    try:
        ended=False
        while not ended:
            ended,frames=reader.read_batch(batch_size)
            if frames is None:break
            result=merge_visual_results(result,model.score_frames(frames,batch_size))
    finally:reader.container.close()
    if result is None or len(result['imaging'])!=count:raise ValueError('Incomplete Visual frame scores')
    data={'schema_version':1,'kind':'visual_frame_scores','video_sha256':file_sha256(video),
          'fps':fps,'video_frames':count,'imaging':[float(x) for x in result['imaging']],
          'aesthetic':[float(x) for x in result['aesthetic']]}
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging=destination.with_name(destination.name+'.partial-'+uuid.uuid4().hex);staging.mkdir()
    (staging/'scores.json').write_text(json.dumps(data))
    names=['musiq_spaq_ckpt-358bb6af.pth','ViT-L-14.pt','sa_0_4_vit_l_14_linear.pth']
    meta={'schema_version':1,'kind':'visual_scores_preparation','video_sha256':data['video_sha256'],
          'weights':{name:file_sha256(Path(weights)/name) for name in names},
          'files':{'scores.json':file_sha256(staging/'scores.json')}}
    (staging/'artifact.json').write_text(json.dumps(meta,indent=2))
    staging.rename(destination)
    return meta
