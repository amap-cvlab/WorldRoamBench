"""Prepare the Memory turning point from actions and ViPE poses."""
import json,tempfile,threading
from pathlib import Path
import numpy as np
from ..artifacts import file_sha256
from .memory_scene import _link
_LOCK=threading.Lock()


def _expand_duration_actions(actions_path,total_frames):
    """Expand duration segments into pose-aligned actions with explicit frame IDs."""
    doc=json.loads(Path(actions_path).read_text())
    schedule=doc.get('actions',doc) if isinstance(doc,dict) else doc
    if not isinstance(schedule,list) or not schedule:
        return None
    if not all(isinstance(a,dict) and 'duration' in a for a in schedule):
        return None
    total_time=float(doc.get('total_time',0) or 0) if isinstance(doc,dict) else 0.
    if total_time<=0:total_time=sum(float(a['duration']) for a in schedule)
    if total_time<=0:return None
    fps=max(1,round(total_frames/total_time))
    expanded=[];idx=0
    for segment in schedule:
        count=max(1,int(round(float(segment['duration'])*fps)))
        for _ in range(count):
            expanded.append({'action_id':idx,'keys':list(segment['keys'])});idx+=1
    return {'actions':expanded,'alignment':'duration_expanded_v1','fps':fps}


def prepare_turning_point(pose,actions,destination,*,video=None):
    destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    from ._memory_turning_baseline import detect_turning_point,get_action_split
    with np.load(pose,allow_pickle=False) as data:total=len(data['data'])
    if total<2:raise ValueError('Turning-point preparation requires at least two poses')
    with tempfile.TemporaryDirectory(prefix='wrb-turning-') as td:
        case=Path(td)
        _link(pose,case/'video_pred_vipe_results_default/pose/video_pred.npz')
        expanded=_expand_duration_actions(actions,total)
        if expanded is not None:
            (case/'action.json').write_text(json.dumps({'actions':expanded['actions']},ensure_ascii=False))
        else:
            _link(actions,case/'action.json')
        error=None
        try:
            with _LOCK:
                result=detect_turning_point(case,'default',window_size=11,search_radius=25)
        except Exception as exc:
            result=None;error=type(exc).__name__+': '+str(exc)
        if result is None:
            try:
                fwd,bwd,n=get_action_split(str(case));source='action_json_fallback'
            except Exception:
                mid=max(1,total//2);fwd,bwd,n=mid-1,mid,total;source='mid_fallback'
            result={'forward_end':fwd,'backward_start':bwd,'num_frames_evaluated':n,'source':source}
            if error:result['pipeline_error']=error
    result.update({'schema_version':1,'kind':'memory_turning_point',
                   'pose_sha256':file_sha256(pose),'actions_sha256':file_sha256(actions),
                   'profile':'default-window11-radius25'})
    if video is not None:result['video_sha256']=file_sha256(video)
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(result,indent=2))
    return result
