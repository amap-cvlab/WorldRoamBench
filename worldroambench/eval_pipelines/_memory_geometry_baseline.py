"""Memory point-cloud geometry operations."""

import threading

import numpy as np

import torch

import cv2

import open3d as o3d


import OpenEXR

from typing import Dict, Tuple, Optional


TURN_MARGIN = 0

SCENE_PRESETS = {
    "Indoor":    {"max_depth": 15.0,  "min_depth": 0.1, "downsample_factor": 4, "frame_skip": 3},
    "Urban":     {"max_depth": 200.0, "min_depth": 0.5, "downsample_factor": 8, "frame_skip": 3},
    "Landscape": {"max_depth": 500.0, "min_depth": 1.0, "downsample_factor": 8, "frame_skip": 3},
}

ALIGNMENT_VOXEL_SIZE_FACTOR = 1.0

ALIGNMENT_ICP_THRESHOLD_FACTOR = 2.0

ALIGNMENT_FITNESS_MIN = 0.30

ALIGNMENT_COARSE_TRIGGER_FACTOR = 3.0

ALIGNMENT_NORMAL_RADIUS_FACTOR = 2.0

ALIGNMENT_FPFH_RADIUS_FACTOR = 5.0


ALIGNMENT_RANSAC_N = 4

ALIGNMENT_RANSAC_MAX_ITER = 4000

ALIGNMENT_RANSAC_CONFIDENCE = 0.999

ALIGNMENT_RANSAC_MAX_POINTS = 30000

_PTV3_MODEL = None


_SEG_MODEL = None

_SEG_PROCESSOR = None

_SEG_EXCLUDE_IDS = None

_SEG_LABEL_NAMES = None

_SEG_DEVICE = None

SEMANTIC_EXCLUDE_PATTERNS = [
    "sky", "water", "sea", "river", "lake",
    "pool", "waterfall", "fountain",
    "mirror", "glass", "windowpane",
]

class AdaptiveConfig:
    SCENE_PRESETS = {
        "Indoor": {"max_depth": 15.0, "min_depth": 0.1, "downsample_factor": 4, "frame_skip": 3},
        "Urban": {"max_depth": 200.0, "min_depth": 0.5, "downsample_factor": 8, "frame_skip": 3},
        "Landscape": {"max_depth": 500.0, "min_depth": 1.0, "downsample_factor": 8, "frame_skip": 3},
    }
    num_meta_views = 5
    render_width = 640
    render_height = 480
    point_size = 3
    cd_max_samples = 30000

    THRESHOLD_RATIO = 0.03
    THRESHOLD_MIN = 0.1
    THRESHOLD_MAX = 10.0
    ELEVATION_RATIO = 0.3
    ELEVATION_MIN = 2.0
    ELEVATION_MAX = 100.0
    DISTANCE_SCALE = 1.5

    DEDUP_VOXEL_RATIO = 0.1
    DEDUP_VOXEL_MIN = 0.005
    DEDUP_VOXEL_MAX = 0.5

    SEG_BATCH_SIZE = 4

    @classmethod
    def compute_adaptive_params(cls, scene_diagonal: float) -> Dict:
        threshold = float(np.clip(scene_diagonal * cls.THRESHOLD_RATIO, cls.THRESHOLD_MIN, cls.THRESHOLD_MAX))
        elevation = float(np.clip(scene_diagonal * cls.ELEVATION_RATIO, cls.ELEVATION_MIN, cls.ELEVATION_MAX))
        distance_scale = cls.DISTANCE_SCALE if scene_diagonal < 20 else 1.2
        dedup_voxel = float(np.clip(threshold * cls.DEDUP_VOXEL_RATIO,
                                    cls.DEDUP_VOXEL_MIN, cls.DEDUP_VOXEL_MAX))
        return {
            "consistency_threshold": threshold,
            "meta_view_elevation": elevation,
            "distance_scale": float(distance_scale),
            "scene_diagonal": float(scene_diagonal),
            "dedup_voxel_size": dedup_voxel,
        }

_print_lock = threading.Lock()

def log(msg):
    with _print_lock:
        print(msg, flush=True)

def init_seg_model(model_name: str, device: str = "cuda"):
    global _SEG_MODEL, _SEG_PROCESSOR, _SEG_EXCLUDE_IDS, _SEG_LABEL_NAMES, _SEG_DEVICE
    if _SEG_MODEL is not None:
        return _SEG_MODEL, _SEG_PROCESSOR, _SEG_EXCLUDE_IDS

    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    print(f"  [SegFormer] Loading {model_name} ...")
    processor = SegformerImageProcessor.from_pretrained(model_name)
    model = SegformerForSemanticSegmentation.from_pretrained(model_name)
    model = model.to(device).eval()

    id2label = model.config.id2label
    exclude_ids = set()
    matched = []
    for cid, name in id2label.items():
        name_lower = str(name).lower()
        for pat in SEMANTIC_EXCLUDE_PATTERNS:
            if pat in name_lower:
                exclude_ids.add(int(cid))
                matched.append((int(cid), str(name)))
                break

    print(f"  [SegFormer] Loaded. Excluding {len(exclude_ids)} classes:")
    for cid, name in sorted(matched):
        print(f"      {cid:3d} : {name}")

    _SEG_MODEL = model
    _SEG_PROCESSOR = processor
    _SEG_EXCLUDE_IDS = exclude_ids
    _SEG_LABEL_NAMES = id2label
    _SEG_DEVICE = device
    return model, processor, exclude_ids

def compute_semantic_keep_masks_batch(
    frames: np.ndarray,
    target_size: Tuple[int, int],
    batch_size: int = 4,
) -> Tuple[np.ndarray, Dict[str, float]]:
    model, processor, exclude_ids = _SEG_MODEL, _SEG_PROCESSOR, _SEG_EXCLUDE_IDS
    H_out, W_out = target_size
    N = len(frames)
    masks = np.ones((N, H_out, W_out), dtype=bool)

    class_count = {cid: 0 for cid in exclude_ids}
    total_pixels = 0

    for i in range(0, N, batch_size):
        batch = frames[i:i+batch_size]
        batch_list = [np.asarray(b) for b in batch]
        inputs = processor(images=batch_list, return_tensors="pt").to(_SEG_DEVICE)
        with torch.no_grad():
            outputs = model(**inputs)
        logits = outputs.logits
        logits_up = torch.nn.functional.interpolate(
            logits, size=(H_out, W_out), mode="bilinear", align_corners=False
        )
        pred = logits_up.argmax(dim=1).cpu().numpy()

        for j in range(pred.shape[0]):
            keep = np.ones((H_out, W_out), dtype=bool)
            for ex_id in exclude_ids:
                m = (pred[j] == ex_id)
                if m.any():
                    keep[m] = False
                    class_count[ex_id] += int(m.sum())
            masks[i + j] = keep
            total_pixels += H_out * W_out

    per_class_ratio = {}
    if total_pixels > 0:
        for cid, cnt in class_count.items():
            if cnt > 0:
                name = _SEG_LABEL_NAMES.get(cid, str(cid))
                per_class_ratio[f"{cid}:{name}"] = cnt / total_pixels

    return masks, per_class_ratio


def _np_to_o3d(pts, colors=None):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    return pcd

def _cap_pointcloud(pcd, max_points, seed=0):
    n = len(pcd.points)
    if max_points <= 0 or n <= max_points:
        return pcd
    rng = np.random.default_rng(seed)
    keep_idx = rng.choice(n, max_points, replace=False)
    return pcd.select_by_index(keep_idx.tolist())

def _chamfer_quick(pa, pb, sample=5000):
    if len(pa) == 0 or len(pb) == 0:
        return float("inf")
    rng = np.random.default_rng(0)
    pa_s = pa[rng.choice(len(pa), min(len(pa), sample), replace=False)]
    pb_s = pb[rng.choice(len(pb), min(len(pb), sample), replace=False)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a = torch.from_numpy(pa_s).float().to(device)
    b = torch.from_numpy(pb_s).float().to(device)
    d_ab = torch.cdist(a.unsqueeze(0), b.unsqueeze(0)).squeeze(0).min(dim=1).values.mean()
    d_ba = torch.cdist(b.unsqueeze(0), a.unsqueeze(0)).squeeze(0).min(dim=1).values.mean()
    return float((d_ab + d_ba).item() / 2.0)

def _ptv3_features(points, voxel, colors=None, normals=None):
    model = _PTV3_MODEL
    if model is None:
        raise RuntimeError('Load the PTv3 descriptor before scene preparation')
    try:
        feats = model(
            points.astype(np.float32),
            None if colors is None else colors.astype(np.float32),
            None if normals is None else normals.astype(np.float32),
        )
        if feats is None or len(feats) != len(points):
            return None
        return feats.astype(np.float32)
    except Exception:
        return None

def _coarse_align_global(src, tgt, voxel):
    src_d = src.voxel_down_sample(voxel)
    tgt_d = tgt.voxel_down_sample(voxel)
    src_d = _cap_pointcloud(src_d, ALIGNMENT_RANSAC_MAX_POINTS, seed=0)
    tgt_d = _cap_pointcloud(tgt_d, ALIGNMENT_RANSAC_MAX_POINTS, seed=1)
    src_d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=voxel * ALIGNMENT_NORMAL_RADIUS_FACTOR, max_nn=30))
    tgt_d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=voxel * ALIGNMENT_NORMAL_RADIUS_FACTOR, max_nn=30))

    src_pts = np.asarray(src_d.points, dtype=np.float32)
    tgt_pts = np.asarray(tgt_d.points, dtype=np.float32)
    src_cols = np.asarray(src_d.colors, dtype=np.float32) if src_d.has_colors() else None
    tgt_cols = np.asarray(tgt_d.colors, dtype=np.float32) if tgt_d.has_colors() else None
    src_nrm = np.asarray(src_d.normals, dtype=np.float32) if src_d.has_normals() else None
    tgt_nrm = np.asarray(tgt_d.normals, dtype=np.float32) if tgt_d.has_normals() else None

    src_feat_np = _ptv3_features(src_pts, voxel, src_cols, src_nrm)
    tgt_feat_np = _ptv3_features(tgt_pts, voxel, tgt_cols, tgt_nrm)
    if src_feat_np is not None and tgt_feat_np is not None:
        method = "ptv3+ransac"
        src_feat = o3d.pipelines.registration.Feature()
        src_feat.data = src_feat_np.T
        tgt_feat = o3d.pipelines.registration.Feature()
        tgt_feat.data = tgt_feat_np.T
    else:
        method = "fpfh+ransac"
        src_feat = o3d.pipelines.registration.compute_fpfh_feature(
            src_d, o3d.geometry.KDTreeSearchParamHybrid(
                radius=voxel * ALIGNMENT_FPFH_RADIUS_FACTOR, max_nn=100))
        tgt_feat = o3d.pipelines.registration.compute_fpfh_feature(
            tgt_d, o3d.geometry.KDTreeSearchParamHybrid(
                radius=voxel * ALIGNMENT_FPFH_RADIUS_FACTOR, max_nn=100))

    dist_thr = voxel * 1.5
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src_d, tgt_d, src_feat, tgt_feat, True,
        max_correspondence_distance=dist_thr,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=ALIGNMENT_RANSAC_N,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist_thr),
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(
            ALIGNMENT_RANSAC_MAX_ITER, ALIGNMENT_RANSAC_CONFIDENCE),
    )
    return np.asarray(result.transformation, dtype=np.float64), float(result.fitness), method

def _fine_align_icp(src, tgt, init_T, icp_dist):
    if not tgt.has_normals():
        tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
            radius=icp_dist, max_nn=30))
    result = o3d.pipelines.registration.registration_icp(
        src, tgt, icp_dist, init_T,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
    )
    return (np.asarray(result.transformation, dtype=np.float64),
            float(result.fitness), float(result.inlier_rmse))

def align_backward_to_forward(pa, ca, pb, cb, voxel_size, consistency_threshold):

    eye = np.eye(4, dtype=np.float64)
    info = {
        "method": "identity", "status": "skipped",
        "transform": eye.tolist(), "fitness": None, "inlier_rmse": None,
        "chamfer_before": None, "chamfer_after": None, "init_drift": None,
    }
    if len(pa) < 100 or len(pb) < 100:
        info["status"] = "too_few_points"
        return info

    cd_before = _chamfer_quick(pa, pb)
    centroid_drift = float(np.linalg.norm(pa.mean(0) - pb.mean(0)))
    init_drift = max(cd_before, centroid_drift)
    info["chamfer_before"] = cd_before
    info["init_drift"] = init_drift

    align_voxel = max(voxel_size * ALIGNMENT_VOXEL_SIZE_FACTOR, 1e-3)
    icp_dist = consistency_threshold * ALIGNMENT_ICP_THRESHOLD_FACTOR

    src = _np_to_o3d(pb, cb)
    tgt = _np_to_o3d(pa, ca)

    T = eye.copy()
    method = "icp_only"
    coarse_fitness = None
    use_coarse = (init_drift > consistency_threshold * ALIGNMENT_COARSE_TRIGGER_FACTOR)
    if use_coarse:
        if _PTV3_MODEL is None:
            raise RuntimeError('Load the PTv3 descriptor before scene preparation')
        try:
            T, coarse_fitness, coarse_method = _coarse_align_global(src, tgt, align_voxel)
            method = coarse_method + "+icp"
        except Exception:
            T = eye.copy()
            method = "icp_only"

    try:
        T_icp, icp_fit, icp_rmse = _fine_align_icp(src, tgt, T, icp_dist)
    except Exception:
        info["status"] = "icp_failed"
        return info

    pb_aligned = (np.concatenate([pb, np.ones((len(pb), 1), pb.dtype)], -1)
                  @ T_icp.T)[:, :3].astype(pb.dtype)
    cd_after = _chamfer_quick(pa, pb_aligned)

    info.update({
        "method": method, "transform": T_icp.tolist(),
        "fitness": icp_fit, "inlier_rmse": icp_rmse,
        "chamfer_after": cd_after, "coarse_fitness": coarse_fitness,
    })

    if icp_fit < ALIGNMENT_FITNESS_MIN or cd_after > cd_before * 1.05:
        info["status"] = "rejected"
        info["transform"] = eye.tolist()
        return info

    info["status"] = "applied"
    return info

def load_depth_exr(exr_path):
    exr_file = OpenEXR.File(exr_path)
    depth = exr_file.channels()['Z'].pixels.astype(np.float32)
    return depth

def voxel_dedup(points, colors, voxel_size):
    if len(points) == 0:
        return points, colors
    voxel_coords = np.floor(points / voxel_size).astype(np.int64)
    voxel_keys = voxel_coords[:, 0] * 1000000007 + voxel_coords[:, 1] * 1000003 + voxel_coords[:, 2]
    unique_keys, inverse_indices = np.unique(voxel_keys, return_inverse=True)
    num_voxels = len(unique_keys)
    deduped_points = np.zeros((num_voxels, 3), dtype=np.float64)
    deduped_colors = np.zeros((num_voxels, 3), dtype=np.float64)
    counts = np.zeros(num_voxels, dtype=np.int32)
    np.add.at(deduped_points, inverse_indices, points.astype(np.float64))
    np.add.at(deduped_colors, inverse_indices, colors.astype(np.float64))
    np.add.at(counts, inverse_indices, 1)
    mask = counts > 0
    deduped_points[mask] /= counts[mask, None]
    deduped_colors[mask] /= counts[mask, None]
    return deduped_points[mask].astype(np.float32), np.clip(deduped_colors[mask], 0, 255).astype(np.uint8)

def apply_transform(points, T):
    T = np.asarray(T, dtype=np.float64)
    if np.allclose(T, np.eye(4)):
        return points
    h = np.concatenate([points.astype(np.float64), np.ones((len(points), 1), dtype=np.float64)], -1)
    return (h @ T.T)[:, :3].astype(points.dtype)

def load_video_frames(video_path, total_frames):
    cap = cv2.VideoCapture(video_path)
    frames = []
    for _ in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.array(frames)
