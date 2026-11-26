"""Fixed initial-frame validity check for 3D consistency evaluation."""
import math
import os
from pathlib import Path
import sys

from .._protocol import (
    PHYSICS_3D_PROTOCOL, INITIAL_FRAME_MUSIQ_MIN, INITIAL_FRAME_MAE_MAX,
    INITIAL_FRAME_ROI_DIVISOR,
)

_MODELS = {}
_CHECKPOINT = 'musiq_spaq_ckpt-358bb6af.pth'


def initial_frame_decision(quality, mae):
    if not math.isfinite(quality) or quality < 0:
        raise ValueError('Initial-frame MUSIQ must be finite and nonnegative')
    if not math.isfinite(mae) or not 0 <= mae <= 255:
        raise ValueError('Initial-frame MAE must be finite and in [0, 255]')
    excluded = quality >= INITIAL_FRAME_MUSIQ_MIN and mae > INITIAL_FRAME_MAE_MAX
    return {
        'valid': not excluded,
        'reason': 'initial_frame_mismatch' if excluded else '',
        'musiq': float(quality), 'center_mae': float(mae),
        'musiq_threshold': INITIAL_FRAME_MUSIQ_MIN,
        'mae_threshold': INITIAL_FRAME_MAE_MAX,
        'protocol': PHYSICS_3D_PROTOCOL,
    }


def center_quarter_mae(reference_rgb, video_rgb):
    import cv2
    import numpy as np
    for array in (reference_rgb, video_rgb):
        if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
            raise ValueError('Initial frames must be uint8 RGB images')
        if min(array.shape[:2]) < INITIAL_FRAME_ROI_DIVISOR:
            raise ValueError('Initial frames are too small')
    h, w = video_rgb.shape[:2]
    if reference_rgb.shape != video_rgb.shape:
        interpolation = cv2.INTER_AREA if w < reference_rgb.shape[1] else cv2.INTER_LINEAR
        reference_rgb = cv2.resize(reference_rgb, (w, h), interpolation=interpolation)
    d = INITIAL_FRAME_ROI_DIVISOR
    top, bottom, left, right = h//d, (d-1)*h//d, w//d, (d-1)*w//d
    reference = reference_rgb[top:bottom, left:right].astype(np.float32)
    predicted = video_rgb[top:bottom, left:right].astype(np.float32)
    return float(np.mean(np.abs(predicted-reference)))


def _quality(frame_rgb, weights):
    import torch
    import torchvision  # Load the active platform installation before extra dependencies.
    from pyiqa.archs.musiq_arch import MUSIQ
    from ._visual_frames_baseline import transform_image
    checkpoint = Path(weights).resolve()/_CHECKPOINT
    if not checkpoint.is_file():
        raise FileNotFoundError('Prepare MUSIQ weights before 3D scoring: '+str(checkpoint))
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    stat = checkpoint.stat()
    key = (str(checkpoint), stat.st_size, stat.st_mtime_ns, device)
    if key not in _MODELS:
        model = MUSIQ(pretrained_model_path=str(checkpoint))
        model.to(device)
        model.training = False
        _MODELS[key] = model
    tensor = torch.from_numpy(frame_rgb.copy()).float().permute(2, 0, 1).unsqueeze(0)
    tensor = torch.clamp(transform_image(tensor), 0., 1.).to(device)
    with torch.no_grad():
        return float(_MODELS[key](tensor).reshape(-1)[0].cpu())


def validate_initial_frame(video, first_frame, *, musiq_weights):
    import cv2
    from ..artifacts import file_sha256
    reference = cv2.imread(str(first_frame), cv2.IMREAD_COLOR)
    if reference is None:
        raise ValueError('Cannot decode reference first frame: '+str(first_frame))
    reference = cv2.cvtColor(reference, cv2.COLOR_BGR2RGB)
    import av
    with av.open(str(video)) as container:
        first = next(container.decode(video=0), None)
        if first is None:
            raise ValueError('Video contains no decodable first frame')
        predicted = first.to_rgb().to_ndarray()
    mae = center_quarter_mae(reference, predicted)
    quality = _quality(predicted, musiq_weights)
    result = initial_frame_decision(quality, mae)
    result.update(
        frame_index=0, reference_size=list(reference.shape[:2]),
        video_size=list(predicted.shape[:2]), roi='central_quarter_area',
        reference_resize='area_if_width_downsampled_else_linear',
        video_sha256=file_sha256(video), first_frame_sha256=file_sha256(first_frame),
    )
    return result
