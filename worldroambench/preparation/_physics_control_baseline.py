"""Third-person control checks using raw subject masks."""

import os,cv2,json,tempfile,shutil

import numpy as np

from typing import Dict,Optional,Tuple

def propagate_mask(video_path: str, subject_mask: np.ndarray, frame_interval: int) -> Dict[int, np.ndarray]:

    import torch

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {}
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vH = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vW = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    if subject_mask.shape[0] != vH or subject_mask.shape[1] != vW:
        subject_mask = cv2.resize(subject_mask, (vW, vH), interpolation=cv2.INTER_NEAREST)
    first_mask_bool = subject_mask > 127

    target_indices = list(range(0, total_frames, frame_interval))
    prop_set = sorted(set([0] + target_indices))

    tmp_dir = tempfile.mkdtemp(prefix="sam2_ctrl_")
    seq_to_orig = {}
    try:
        seq_idx = 0
        for orig_idx in prop_set:
            if orig_idx >= total_frames:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, orig_idx)
            ret, frame = cap.read()
            if not ret:
                continue
            cv2.imwrite(os.path.join(tmp_dir, f"{seq_idx:05d}.jpg"), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            seq_to_orig[seq_idx] = orig_idx
            seq_idx += 1
        cap.release()

        if seq_idx == 0:
            return {}

        pred = get_predictor()
        inference_state = pred.init_state(video_path=tmp_dir)
        pred.add_new_mask(
            inference_state=inference_state,
            frame_idx=0, obj_id=1,
            mask=torch.from_numpy(first_mask_bool),
        )

        all_masks = {}
        for frame_idx, obj_ids, mask_logits in pred.propagate_in_video(inference_state):
            orig_idx = seq_to_orig.get(frame_idx)
            if orig_idx is not None:
                all_masks[orig_idx] = (mask_logits[0, 0] > 0.0).cpu().numpy()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {k: v for k, v in all_masks.items() if k in set(target_indices) | {0}}

def bbox_from_mask(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

def compute_iou(a, b) -> float:
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

def analyze_masks(masks: Dict[int, np.ndarray], iou_threshold: float) -> Dict:

    sorted_indices = sorted(masks.keys())
    if len(sorted_indices) < 2:
        return {"control_rate": 0.0, "num_frames": len(sorted_indices), "error": "too_few_frames"}

    bboxes = [bbox_from_mask(masks[idx]) for idx in sorted_indices]
    if bboxes[0] is None:
        return {"control_rate": 0.0, "num_frames": len(sorted_indices), "error": "no_subject_frame0"}

    controlled = 0
    total_check = len(bboxes) - 1
    for i in range(1, len(bboxes)):
        if bboxes[i] is None or bboxes[i-1] is None:
            continue
        iou = compute_iou(bboxes[i-1], bboxes[i])
        if iou >= iou_threshold:
            controlled += 1

    rate = controlled / total_check if total_check > 0 else 0.0
    return {"control_rate": round(rate, 4), "controlled_frames": controlled,
            "total_check_frames": total_check, "num_frames": len(sorted_indices)}
