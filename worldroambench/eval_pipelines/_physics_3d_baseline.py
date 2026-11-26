#!/usr/bin/env python3
"""Per-ROI LPIPS retrieval for 3D consistency evaluation."""

import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import lpips


def sample_pred_frames(video_path: str, num_samples: int) -> tuple[list[np.ndarray], list[int], int]:
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total - 1, num_samples, dtype=int).tolist()
    frames = []
    seek_ok = True
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            seek_ok = False
            break
        frames.append(frame)
    cap.release()
    if seek_ok:
        return frames, indices, total


    want = set(indices)
    got = {}
    cap = cv2.VideoCapture(video_path)
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if i in want:
            got[i] = frame
        i += 1
    cap.release()
    missing = [idx for idx in indices if idx not in got]
    if missing:
        raise RuntimeError(f"Failed to read frames {missing} from {video_path}")
    return [got[idx] for idx in indices], indices, total


def load_gt_frames(gt_bank_dir: str) -> tuple[list[np.ndarray], list[str]]:
    gt_dir = Path(gt_bank_dir)
    paths = sorted(
        [p for p in gt_dir.glob("*.png")] + [p for p in gt_dir.glob("*.jpg")],
        key=lambda p: _extract_index(p.stem),
    )
    frames, names = [], []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"Failed to read GT frame {p}")
        frames.append(img)
        names.append(p.name)
    return frames, names


def _extract_index(stem: str) -> int:
    nums = re.findall(r"\d+", stem)
    return int(nums[-1]) if nums else 0


def load_propagated_landmarks(gt_bank_dir: str) -> dict:
    path = Path(gt_bank_dir) / "propagated_landmarks.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No propagated_landmarks.json in {gt_bank_dir}. "
            f"Run propagate_landmarks.py first."
        )
    with open(path) as f:
        return json.load(f)


_lpips_model = None
_lpips_device = None


def _get_lpips_model():
    global _lpips_model, _lpips_device
    if _lpips_model is None:
        _lpips_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        import torch.hub as _hub
        _orig_load = _hub.load_state_dict_from_url
        def _patched_load(url, *args, **kwargs):
            kwargs['check_hash'] = False
            return _orig_load(url, *args, **kwargs)
        _hub.load_state_dict_from_url = _patched_load
        _lpips_model = lpips.LPIPS(net="alex", verbose=False).to(_lpips_device)
        _hub.load_state_dict_from_url = _orig_load
        _lpips_model.eval()
    return _lpips_model, _lpips_device


def _crop_gray_tensor(img: np.ndarray, bbox, patch_size: int = 64):
    """Crop bbox region, convert to grayscale, return LPIPS-ready tensor."""
    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = cv2.resize(img[y1:y2, x1:x2], (patch_size, patch_size))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray3 = np.stack([gray] * 3, axis=-1)
    return torch.from_numpy(gray3).permute(2, 0, 1).float() / 255.0 * 2.0 - 1.0


def per_roi_retrieval(
    pred_frames: list[np.ndarray],
    gt_frames: list[np.ndarray],
    gt_names: list[str],
    landmarks_data: dict,
    target_size: tuple[int, int] = (960, 540),
    patch_size: int = 64,
) -> list[dict]:
    """For each pred frame × each landmark, find best GT match via LPIPS."""
    model, device = _get_lpips_model()

    landmarks = landmarks_data["landmarks"]
    ann_w = landmarks_data["image_width"]
    ann_h = landmarks_data["image_height"]
    sx = target_size[0] / ann_w
    sy = target_size[1] / ann_h

    pred_resized = [cv2.resize(f, target_size) for f in pred_frames]
    gt_resized = [cv2.resize(f, target_size) for f in gt_frames]


    lm_info = []
    for lm in landmarks:
        frames_dict = lm["frames"]
        visible_gts = []
        for gi, gname in enumerate(gt_names):
            fd = frames_dict.get(gname, {})
            if fd.get("bbox_xyxy") is not None and fd.get("status") not in ("out_of_view", "lost"):
                bbox = fd["bbox_xyxy"]
                scaled = [bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy]
                visible_gts.append((gi, scaled))
        lm_info.append({
            "id": lm["id"],
            "label": lm.get("label", lm["id"]),
            "weight": lm.get("weight", 1.0),
            "visible_gts": visible_gts,
        })


    batch_pred_tensors = []
    batch_gt_tensors = []
    batch_index = []

    for pi in range(len(pred_resized)):
        for li, lm in enumerate(lm_info):
            for vgi, (gi, bbox) in enumerate(lm["visible_gts"]):
                pred_t = _crop_gray_tensor(pred_resized[pi], bbox, patch_size)
                gt_t = _crop_gray_tensor(gt_resized[gi], bbox, patch_size)
                if pred_t is not None and gt_t is not None:
                    batch_pred_tensors.append(pred_t)
                    batch_gt_tensors.append(gt_t)
                    batch_index.append((pi, li, vgi))

    print(f"  Total LPIPS pairs: {len(batch_pred_tensors)}")


    lpips_values = np.ones(len(batch_pred_tensors), dtype=np.float32)
    if batch_pred_tensors:
        BATCH_SIZE = 512
        for start in range(0, len(batch_pred_tensors), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(batch_pred_tensors))
            pred_t = torch.stack(batch_pred_tensors[start:end]).to(device)
            gt_t = torch.stack(batch_gt_tensors[start:end]).to(device)
            with torch.no_grad():
                vals = model(pred_t, gt_t).squeeze().cpu().numpy()
            if vals.ndim == 0:
                vals = np.array([float(vals)])
            lpips_values[start:end] = vals


    lpips_map = [[[] for _ in lm_info] for _ in pred_resized]
    for idx, (pi, li, vgi) in enumerate(batch_index):
        gi = lm_info[li]["visible_gts"][vgi][0]
        lpips_map[pi][li].append((gi, float(lpips_values[idx])))


    frame_results = []
    for pi in range(len(pred_resized)):
        lm_results = []
        for li, lm in enumerate(lm_info):
            pairs = lpips_map[pi][li]
            if not pairs:
                lm_results.append({
                    "id": lm["id"],
                    "best_gt_idx": -1,
                    "lpips": 1.0,
                    "status": "no_visible_gt",
                })
                continue

            best_gi, best_lpips = min(pairs, key=lambda x: x[1])
            lm_results.append({
                "id": lm["id"],
                "best_gt_idx": best_gi,
                "lpips": round(best_lpips, 4),
                "status": "matched",
            })

        frame_results.append({
            "pred_sample_idx": pi,
            "landmarks": lm_results,
        })

    return frame_results
