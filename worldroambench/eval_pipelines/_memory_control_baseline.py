"""Memory evaluation with supplied models and clients."""

import os, json, re, time, base64, tempfile, shutil

import numpy as np

import cv2

from typing import Dict, List, Optional, Tuple

MASK_FILENAME = "sam2_subject_masks.mp4"

META_FILENAME = "sam2_subject_masks_meta.json"

MASK_THRESHOLD = 127

def propagate_subject_mask(
    video_path: str,
    subject_mask_path: str,
    target_indices: List[int],
) -> Dict[int, np.ndarray]:

    import torch

    subject_mask_raw = cv2.imread(subject_mask_path, cv2.IMREAD_GRAYSCALE)
    if subject_mask_raw is None:
        print(f"[SAM2] Cannot read subject_mask: {subject_mask_path}")
        return {}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[SAM2] Cannot open video: {video_path}")
        return {}

    vH = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vW = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if subject_mask_raw.shape[0] != vH or subject_mask_raw.shape[1] != vW:
        subject_mask_raw = cv2.resize(subject_mask_raw, (vW, vH), interpolation=cv2.INTER_NEAREST)
    first_mask_bool = subject_mask_raw > 127

    prop_set = sorted(set(target_indices))
    if 0 not in prop_set:
        prop_set = [0] + prop_set

    tmp_dir = tempfile.mkdtemp(prefix="sam2_3rd_")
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
            print(f"[SAM2] No frames could be extracted: {video_path}")
            return {}

        pred = get_sam2_video_predictor()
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

    target_set = set(target_indices)
    target_set.add(0)
    return {k: v for k, v in all_masks.items() if k in target_set}

def generate_mask_video(
    video_path: str,
    subject_mask_path: str,
    output_dir: str,
    frame_interval: int = 20,
) -> Optional[str]:

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if total_frames <= 0:
        print(f"[ERROR] Video has zero frames: {video_path}")
        return None

    target_indices = list(range(0, total_frames, frame_interval))
    print(f"[SAM2] Video: {total_frames} frames, sampling {len(target_indices)} frames (interval {frame_interval})")

    masks = propagate_subject_mask(video_path, subject_mask_path, target_indices)
    if not masks:
        print("[SAM2] Propagation failed; no masks generated")
        return None

    sorted_indices = sorted(masks.keys())
    first_mask = masks[sorted_indices[0]]
    mH, mW = first_mask.shape

    os.makedirs(output_dir, exist_ok=True)
    mask_video_path = os.path.join(output_dir, MASK_FILENAME)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(mask_video_path, fourcc, 10, (mW, mH), isColor=False)
    for idx in sorted_indices:
        writer.write(masks[idx].astype(np.uint8) * 255)
    writer.release()

    mask_meta = {
        "frame_indices": sorted_indices,
        "num_frames": len(sorted_indices),
        "height": mH,
        "width": mW,
        "subject_mask_source": subject_mask_path,
        "video_source": video_path,
        "frame_interval": frame_interval,
        "total_video_frames": total_frames,
    }
    mask_meta_path = os.path.join(output_dir, META_FILENAME)
    with open(mask_meta_path, "w", encoding="utf-8") as f:
        json.dump(mask_meta, f, indent=2, ensure_ascii=False)

    print(f"[SAM2] Mask video saved: {mask_video_path} ({len(sorted_indices)} frames)")
    return mask_video_path

def bbox_from_mask(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:

    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:

    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    if union == 0:
        return 0.0
    return inter / union

def analyze_mask_video(mask_video_path: str, iou_threshold: float) -> Dict:

    cap = cv2.VideoCapture(mask_video_path)
    if not cap.isOpened():
        return {"error": f"Cannot open mask video: {mask_video_path}"}

    bboxes = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = (gray > MASK_THRESHOLD).astype(np.uint8)
        bbox = bbox_from_mask(mask)
        bboxes.append(bbox)
        frame_idx += 1
    cap.release()

    if frame_idx == 0:
        return {"error": "Mask video is empty"}

    ref_bbox = bboxes[0]
    if ref_bbox is None:
        return {
            "num_frames": frame_idx,
            "ref_bbox": None,
            "control_rate": 0.0,
            "controlled_frames": 0,
            "total_check_frames": frame_idx - 1,
            "per_frame_iou": [],
            "error": "No subject mask detected in the first frame",
        }

    per_frame_iou = []
    controlled_count = 0
    controlled_count_first = 0
    for i in range(1, frame_idx):
        if bboxes[i] is None:
            iou_slide = 0.0
            iou_first = 0.0
        else:
            prev = bboxes[i - 1]
            iou_slide = compute_iou(prev, bboxes[i]) if prev is not None else 0.0
            iou_first = compute_iou(ref_bbox, bboxes[i])
        per_frame_iou.append({"frame": i, "iou": round(iou_slide, 4),
                              "iou_first": round(iou_first, 4),
                              "controlled": int(iou_slide >= iou_threshold)})
        if iou_slide >= iou_threshold:
            controlled_count += 1
        if iou_first >= iou_threshold:
            controlled_count_first += 1

    total_check = frame_idx - 1
    control_rate = controlled_count / total_check if total_check > 0 else 0.0
    control_rate_first = controlled_count_first / total_check if total_check > 0 else 0.0


    centers = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in bboxes if b is not None]
    move_px = 0.0
    for i in range(1, len(centers)):
        move_px += ((centers[i][0] - centers[i-1][0]) ** 2 +
                    (centers[i][1] - centers[i-1][1]) ** 2) ** 0.5

    return {
        "num_frames": frame_idx,
        "ref_bbox": list(ref_bbox),
        "control_rate": round(control_rate, 4),
        "control_rate_first": round(control_rate_first, 4),
        "controlled_frames": controlled_count,
        "total_check_frames": total_check,
        "move_px": round(move_px, 1),
        "per_frame_iou": per_frame_iou,
    }
