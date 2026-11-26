"""Scene-mask propagation aligned with ViPE frames."""

import os,tempfile,shutil

import cv2

import numpy as np

from typing import Dict,List,Optional,Tuple

def propagate_subject_mask(
    video_path: str,
    subject_mask_path: str,
    target_indices: np.ndarray,
    frame_skip: int = 1,
    frame_map: Optional[np.ndarray] = None,
) -> Dict[int, np.ndarray]:

    subject_mask_raw = cv2.imread(subject_mask_path, cv2.IMREAD_GRAYSCALE)
    if subject_mask_raw is None:
        print(f"[3rd] Cannot read subject_mask: {subject_mask_path}")
        return {}

    cap = cv2.VideoCapture(video_path)
    vH = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vW = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    if subject_mask_raw.shape[0] != vH or subject_mask_raw.shape[1] != vW:
        subject_mask_raw = cv2.resize(subject_mask_raw, (vW, vH), interpolation=cv2.INTER_NEAREST)
    first_mask_bool = subject_mask_raw > 127

    prop_set = sorted(set(int(i) for i in target_indices))
    if 0 not in prop_set:
        prop_set = [0] + prop_set

    tmp_dir = tempfile.mkdtemp(prefix="sam2_3rd_")
    seq_to_orig = {}
    try:
        seq_idx = 0
        for orig_idx in prop_set:
            video_frame = int(frame_map[orig_idx]) if frame_map is not None else orig_idx
            cap.set(cv2.CAP_PROP_POS_FRAMES, video_frame)
            ret, frame = cap.read()
            if not ret:
                continue
            cv2.imwrite(os.path.join(tmp_dir, f"{seq_idx:05d}.jpg"), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            seq_to_orig[seq_idx] = orig_idx
            seq_idx += 1
        cap.release()

        pred = _get_sam2_video_predictor()
        inference_state = pred.init_state(video_path=tmp_dir)

        pred.add_new_mask(
            inference_state=inference_state,
            frame_idx=0,
            obj_id=1,
            mask=torch.from_numpy(first_mask_bool),
        )

        all_masks = {}
        for frame_idx, obj_ids, mask_logits in pred.propagate_in_video(inference_state):
            orig_idx = seq_to_orig.get(frame_idx)
            if orig_idx is not None:
                all_masks[orig_idx] = (mask_logits[0, 0] > 0.0).cpu().numpy()

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    target_set = set(int(i) for i in target_indices)
    return {k: v for k, v in all_masks.items() if k in target_set}
