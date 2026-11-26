"""Visual model scoring with explicit preinstalled weights and batch reuse."""
import os,sys
from pathlib import Path
from .visual import score_visual

class VisualModels:
    def __init__(self,weights_root,device='cuda:0'):
        import torch,torchvision
        import clip
        from pyiqa.archs.musiq_arch import MUSIQ
        root=Path(weights_root)
        files={'musiq':root/'musiq_spaq_ckpt-358bb6af.pth',
               'clip':root/'ViT-L-14.pt','aesthetic':root/'sa_0_4_vit_l_14_linear.pth'}
        for p in files.values():
            if not p.is_file():raise FileNotFoundError('Prepare weights before scoring: '+str(p))
        self.device=device
        self.imaging=MUSIQ(pretrained_model_path=str(files['musiq']))
        self.aesthetic=torch.nn.Linear(768,1)
        self.clip,_=clip.load(str(files['clip']),device=device)
        self.aesthetic.load_state_dict(torch.load(files['aesthetic'],weights_only=False))
        self.aesthetic.to(device);self.aesthetic.eval()
        self.imaging.to(device);self.imaging.training=False

    def score_frames(self,frames,batch_size=8):
        import torch
        from ._visual_inference_baseline import visual_quality_metric
        with torch.no_grad():
            return visual_quality_metric(frames,self.imaging,self.aesthetic,self.clip,
                                         batch_size=batch_size,device=self.device)

    def score_video(self,video,batch_size=8):
        import av
        from ._visual_frames_baseline import VideoStreamReader
        from ._visual_inference_baseline import merge_visual_results
        with av.open(str(video)) as c:
            stream=c.streams.video[0];fps=float(stream.average_rate)
            total=stream.frames
        if total<=0 or fps<=0:raise ValueError('Unknown frame count or frame rate')
        count=total
        reader=VideoStreamReader(str(video),total_frames=count)
        result=None
        try:
            ended=False
            while not ended:
                ended,frames=reader.read_batch(batch_size)
                if frames is None:break
                result=merge_visual_results(result,self.score_frames(frames,batch_size))
        finally:reader.container.close()
        if result is None or len(result['imaging'])!=count:
            raise ValueError('Video decoding ended before the requested frames')
        scores=score_visual(result['imaging'],result['aesthetic'],fps=fps)
        scores.update(decoded_frames=count,video_frames=total,
                      validation_subset=False,
                      execution_mode='model_inference')
        return scores
