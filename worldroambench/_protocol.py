"""Internal selections for the released evaluation protocol, not user options."""

VISUAL_WINDOW_SECONDS = 3.0
VISUAL_STRIDE_SECONDS = 1.0
VISUAL_PROTOCOL = 'visual-driftw-3s-1s-v1'


def optics_version(perspective):
    if perspective == 'first_person':
        return '0818'
    if perspective == 'third_person':
        return '0925'
    raise ValueError('Unknown optics perspective')


PHYSICS_3D_PROTOCOL = 'physics-v7-roi2th-initial-frame-v1'
INITIAL_FRAME_MUSIQ_MIN = 49.5
INITIAL_FRAME_MAE_MAX = 14.25
INITIAL_FRAME_ROI_DIVISOR = 4
