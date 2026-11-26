"""Geometry preprocessing before format adaptation and scoring."""
import tempfile
from pathlib import Path
import numpy as np
from ..artifacts import file_sha256,import_geometry
from ._dense_baseline import _interpolate_poses

def prepare(source,video,output,*,pose_source='megasam_dav3'):
    import cv2
    cap=cv2.VideoCapture(str(video))
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release()
    if count<2:raise ValueError('Cannot determine video frame count')
    with np.load(source,allow_pickle=False) as z:
        if 'cam_c2w' not in z:raise ValueError('Expected MegaSAM cam_c2w cache')
        poses=z['cam_c2w']
    if len(poses)<2:raise ValueError('Too few source poses')
    dense=_interpolate_poses(poses,count)
    config={'alignment_profile':'worldodyssey_slerp_dense_v1','target_frames':count,
            'original_pose_frames':len(poses),'source_cache_sha256':file_sha256(source)}
    with tempfile.TemporaryDirectory(prefix='wrb-dense-') as temp:
        p=Path(temp)/'dense.npz';np.savez_compressed(p,cam_c2w=dense)
        return import_geometry(p,output,format='megasam_npz_v1',pose_source=pose_source,
                               video_sha256=file_sha256(video),frame_indices=list(range(count)),config=config)
