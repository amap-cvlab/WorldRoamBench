"""Scene processing configured by the preparation adapter."""

import os, json, zipfile, glob

import numpy as np

import cv2

from typing import Dict, Optional

from . import _memory_geometry_baseline as base


TURN_MARGIN = base.TURN_MARGIN

SCENE_PRESETS = base.SCENE_PRESETS


log = print

def load_sam2_masks_from_video(mask_video_path: str, mask_meta_path: str) -> Dict[int, np.ndarray]:

    with open(mask_meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    frame_indices = meta["frame_indices"]

    cap = cv2.VideoCapture(mask_video_path)
    masks = {}
    for orig_idx in frame_indices:
        ret, frame = cap.read()
        if not ret:
            break
        gray = frame[:, :, 0] if len(frame.shape) == 3 else frame
        masks[orig_idx] = gray > 127
    cap.release()
    return masks


def prepare_scene_points(case_dir, capture_points):
    vipe_suffix = "default"

    parts = case_dir.split(os.sep)
    scene_type = parts[-2]
    preset = SCENE_PRESETS.get(scene_type, SCENE_PRESETS["Indoor"])
    ds = preset['downsample_factor']
    min_depth = preset['min_depth']
    max_depth = preset['max_depth']
    frame_skip = preset['frame_skip']


    vipe_dir = os.path.join(case_dir, 'video_pred_vipe_results-default')
    if not os.path.isdir(vipe_dir):
        raise FileNotFoundError('Prepared ViPE directory is required')

    _pose_npzs = sorted(glob.glob(os.path.join(vipe_dir, "pose", "*.npz")))
    if not _pose_npzs:
        return None
    _stem = os.path.splitext(os.path.basename(_pose_npzs[0]))[0]
    pose_path = os.path.join(vipe_dir, "pose", f"{_stem}.npz")
    intr_path = os.path.join(vipe_dir, "intrinsics", f"{_stem}.npz")
    video_path = os.path.join(vipe_dir, "rgb", "video_pred.mp4")
    if not os.path.exists(video_path):
        video_path = os.path.join(case_dir, "video_pred.mp4")
    if not os.path.exists(pose_path) or not os.path.exists(intr_path):
        return None


    pose_data = np.load(pose_path)
    poses = pose_data['data'].astype(np.float32)
    pose_inds = pose_data['inds'] if 'inds' in pose_data else np.arange(len(poses))
    intr_data = np.load(intr_path)
    intrinsics = intr_data['data']
    total_frames = poses.shape[0]


    fwd_end, bwd_start, n_actions = resolve_turning_point(case_dir, vipe_suffix, total_frames)

    stride = max(1, n_actions // total_frames) if total_frames > 0 else 1
    if fwd_end >= total_frames or bwd_start >= total_frames:
        fwd_end = min(int(fwd_end // stride), total_frames - 1)
        bwd_start = min(int(bwd_start // stride), total_frames - 1)

    fwd_end_excl = max(0, fwd_end + 1 - TURN_MARGIN)
    bwd_start_excl = min(total_frames, bwd_start + TURN_MARGIN)
    forward_indices = np.arange(0, fwd_end_excl, frame_skip)
    backward_indices = np.arange(bwd_start_excl, total_frames, frame_skip)


    depth_cache = os.path.join(vipe_dir, "depth", "_depth_cache")
    if not os.path.isdir(depth_cache) or not os.listdir(depth_cache):
        depth_zip = os.path.join(vipe_dir, "depth", f"{_stem}.zip")
        if os.path.exists(depth_zip):
            os.makedirs(depth_cache, exist_ok=True)
            with zipfile.ZipFile(depth_zip, 'r') as zf:
                zf.extractall(depth_cache)
    if not os.path.isdir(depth_cache) or not os.listdir(depth_cache):
        raise FileNotFoundError("Prepared depth frames are required")
    if not os.path.exists(depth_cache):
        return None


    cap = cv2.VideoCapture(video_path)
    video_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if video_frame_count > total_frames and len(pose_inds) == total_frames:
        frames = base.load_video_frames(video_path, int(pose_inds[-1]) + 1)
        if len(frames) > 0:
            frames = frames[pose_inds[:len(frames)]]
    else:
        frames = base.load_video_frames(video_path, total_frames)

    if len(frames) < total_frames:
        total_frames = len(frames)
        poses = poses[:total_frames]
        intrinsics = intrinsics[:total_frames]
        pose_inds = pose_inds[:total_frames]
        forward_indices = forward_indices[forward_indices < total_frames]
        backward_indices = backward_indices[backward_indices < total_frames]

    if len(frames) == 0:
        return None

    H, W = frames.shape[1], frames.shape[2]


    all_indices = np.unique(np.concatenate([forward_indices, backward_indices])).astype(int)
    sem_masks_full = None
    if base._SEG_MODEL is not None:
        sem_frames = frames[all_indices]
        sem_masks_arr, _ = base.compute_semantic_keep_masks_batch(
            sem_frames, target_size=(H, W), batch_size=base.AdaptiveConfig.SEG_BATCH_SIZE,
        )
        sem_masks_full = {int(idx): sem_masks_arr[i] for i, idx in enumerate(all_indices)}


    mask_output_dir = os.path.join(case_dir, 'subject_masks')
    mask_video = os.path.join(mask_output_dir, 'sam2_subject_masks.mp4')
    mask_meta = os.path.join(mask_output_dir, 'sam2_subject_masks_meta.json')
    if not os.path.isfile(mask_video) or not os.path.isfile(mask_meta):
        raise FileNotFoundError('Prepared subject masks are required')
    subj_masks_full = load_sam2_masks_from_video(mask_video, mask_meta)
    if not set(map(int, all_indices)) <= set(subj_masks_full):
        raise ValueError("Prepared subject masks do not cover the selected frames")

    ds_val = ds
    u_coords = np.arange(0, W, ds_val, dtype=np.float32)
    v_coords = np.arange(0, H, ds_val, dtype=np.float32)
    u_grid, v_grid = np.meshgrid(u_coords, v_coords)

    frame_data = {}
    depth_pool = []

    for idx in all_indices:
        idx_i = int(idx)
        exr_path = os.path.join(depth_cache, f"{idx_i:05d}.exr")
        if not os.path.exists(exr_path):
            continue
        depth = base.load_depth_exr(exr_path)
        if depth.shape[0] != H or depth.shape[1] != W:
            depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
        depth_s = depth[::ds_val, ::ds_val]
        rgb_s = frames[idx_i][::ds_val, ::ds_val]
        base_valid = (depth_s > min_depth) & (depth_s < max_depth)
        if sem_masks_full is not None:
            sm = sem_masks_full[idx_i][::ds_val, ::ds_val]
            base_valid = base_valid & sm

        if idx_i in subj_masks_full:
            subj_m = subj_masks_full[idx_i]
            if subj_m.shape[0] != H or subj_m.shape[1] != W:
                subj_m = cv2.resize(subj_m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            base_valid = base_valid & (~subj_m[::ds_val, ::ds_val])
        frame_data[idx_i] = {"depth_s": depth_s, "rgb_s": rgb_s, "base_valid": base_valid}
        if base_valid.any():
            depth_pool.append(depth_s[base_valid])

    if not depth_pool:
        return None


    depth_pool_arr = np.concatenate(depth_pool)
    if len(depth_pool_arr) > 2_000_000:
        rng = np.random.default_rng(0)
        depth_pool_arr = rng.choice(depth_pool_arr, 2_000_000, replace=False)
    depth_max_in_pool = float(depth_pool_arr.max())


    fx, fy, cx, cy = intrinsics[0]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    K_inv = np.linalg.inv(K)

    def unproject_with_thresh(idx_i, depth_thresh):
        d = frame_data.get(idx_i)
        if d is None:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        depth_s = d["depth_s"]
        rgb_s = d["rgb_s"]
        valid = d["base_valid"] & (depth_s <= depth_thresh)
        if valid.sum() == 0:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        u_v, v_v, dep_v = u_grid[valid], v_grid[valid], depth_s[valid]
        c_v = rgb_s[valid]
        pix = np.stack([u_v, v_v, np.ones_like(u_v)], -1)
        pts_cam = (pix @ K_inv.T) * dep_v[:, None]
        pts_h = np.concatenate([pts_cam, np.ones((len(pts_cam), 1), np.float32)], -1)
        return (pts_h @ poses[idx_i].T)[:, :3], c_v

    def reconstruct_segment(indices, depth_thresh):
        all_pts, all_cols = [], []
        for idx in indices:
            pts, cols = unproject_with_thresh(int(idx), depth_thresh)
            if len(pts) > 0:
                all_pts.append(pts)
                all_cols.append(cols)
        if not all_pts:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        return np.concatenate(all_pts), np.concatenate(all_cols)


    pts_a_full, cols_a_full = reconstruct_segment(forward_indices, depth_max_in_pool + 1.0)
    pts_b_full, cols_b_full = reconstruct_segment(backward_indices, depth_max_in_pool + 1.0)
    if len(pts_a_full) < 100 or len(pts_b_full) < 100:
        return None


    all_pts = np.concatenate([pts_a_full, pts_b_full])
    scene_min = np.percentile(all_pts, 5, axis=0)
    scene_max = np.percentile(all_pts, 95, axis=0)
    scene_diagonal = float(np.linalg.norm(scene_max - scene_min))
    adaptive = base.AdaptiveConfig.compute_adaptive_params(scene_diagonal)
    consistency_threshold = adaptive["consistency_threshold"]
    dedup_voxel_size = adaptive["dedup_voxel_size"]


    pa_align, ca_align = base.voxel_dedup(pts_a_full, cols_a_full, dedup_voxel_size)
    pb_align, cb_align = base.voxel_dedup(pts_b_full, cols_b_full, dedup_voxel_size)
    align_info = base.align_backward_to_forward(
        pa_align, ca_align, pb_align, cb_align,
        voxel_size=dedup_voxel_size, consistency_threshold=consistency_threshold,
    )
    T_b2a = np.asarray(align_info["transform"], dtype=np.float64)
    del pa_align, ca_align, pb_align, cb_align


    pts_a_filtered, cols_a_filtered = reconstruct_segment(forward_indices, max_depth)
    pts_b_filtered, cols_b_filtered = reconstruct_segment(backward_indices, max_depth)
    if len(pts_a_filtered) < 100 or len(pts_b_filtered) < 100:
        return None
    pa_s, _ = base.voxel_dedup(pts_a_filtered, cols_a_filtered, dedup_voxel_size)
    pb_s, _ = base.voxel_dedup(pts_b_filtered, cols_b_filtered, dedup_voxel_size)
    if len(pa_s) < 100 or len(pb_s) < 100:
        return None
    pb_s_aligned = base.apply_transform(pb_s, T_b2a)


    capture_points(pa_s, pb_s_aligned)
    return {
        'scene_type': scene_type,
        'scene_diagonal': scene_diagonal,
        'consistency_threshold': consistency_threshold,
        'dedup_voxel_size': dedup_voxel_size,
        'depth_max_in_pool': depth_max_in_pool,
        'max_depth': max_depth,
        'frame_skip_used': frame_skip,
        'align_status': align_info['status'],
        'align_method': align_info['method'],
        'n_pts_a': len(pa_s),
        'n_pts_b': len(pb_s_aligned),
        'subject_mask_applied': True,
        'subject_mask_frames': len(subj_masks_full),
    }
