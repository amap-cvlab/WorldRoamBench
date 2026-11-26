"""Trajectory geometry using half-open action segments."""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import numpy as np
import logging
logger = logging.getLogger(__name__)

ACTION_TO_MOTION: Dict[str, Dict] = {

    "forward":  {"translation": (0, 0, 1),  "rotation": None},
    "backward": {"translation": (0, 0, -1), "rotation": None},
    "left":     {"translation": (-1, 0, 0), "rotation": None},
    "right":    {"translation": (1, 0, 0),  "rotation": None},

    "look_left":  {"translation": None, "rotation": (-1, 0, 0)},
    "look_right": {"translation": None, "rotation": (1, 0, 0)},
    "look_up":    {"translation": None, "rotation": (0, 0, 1)},
    "look_down":  {"translation": None, "rotation": (0, 0, -1)},

    "forward+look_left":  {"translation": (0, 0, 1),  "rotation": (-1, 0, 0)},
    "forward+look_right": {"translation": (0, 0, 1),  "rotation": (1, 0, 0)},
    "forward+look_up":    {"translation": (0, 0, 1),  "rotation": (0, 0, 1)},
    "forward+look_down":  {"translation": (0, 0, 1),  "rotation": (0, 0, -1)},
    "backward+look_left":  {"translation": (0, 0, -1), "rotation": (-1, 0, 0)},
    "backward+look_right": {"translation": (0, 0, -1), "rotation": (1, 0, 0)},
    "left+look_left":   {"translation": (-1, 0, 0), "rotation": (-1, 0, 0)},
    "left+look_right":  {"translation": (-1, 0, 0), "rotation": (1, 0, 0)},
    "right+look_left":  {"translation": (1, 0, 0),  "rotation": (-1, 0, 0)},
    "right+look_right": {"translation": (1, 0, 0),  "rotation": (1, 0, 0)},
}

NAVI_ACTIONS = set(ACTION_TO_MOTION.keys())

TOTAL_RESAMPLE_POINTS = 60

MIN_SAMPLES_PER_SEGMENT = 4

MIN_DISP_THRESHOLD = 0.1

MIN_ROT_THRESHOLD = 3.0

MIN_DISP_NORM = 0.5

MIN_ROT_NORM = 10.0

FALLBACK_DISP = 1.0

FALLBACK_ROT_DEG = 30.0

FALLBACK_DEPTH = 1.0

def _rot_angle_deg(R: np.ndarray) -> float:
    cos_val = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_val)))


def _path_length(poses: np.ndarray) -> float:
    if len(poses) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)))

def _total_rotation_deg(poses: np.ndarray) -> float:
    if len(poses) < 2:
        return 0.0
    total = 0.0
    for i in range(len(poses) - 1):
        total += _rot_angle_deg(poses[i, :3, :3].T @ poses[i + 1, :3, :3])
    return total


def _compute_ate(gt: np.ndarray, pred: np.ndarray) -> Tuple[float, float]:
    n = min(len(gt), len(pred))
    trans_err = np.linalg.norm(gt[:n, :3, 3] - pred[:n, :3, 3], axis=1)
    rot_err = np.array([_rot_angle_deg(gt[i, :3, :3].T @ pred[i, :3, :3]) for i in range(n)])
    return float(trans_err.mean()), float(rot_err.mean())

def _compute_per_segment_samples(n_segments: int) -> int:
    """Split total resample points evenly across segments."""
    return max(TOTAL_RESAMPLE_POINTS // n_segments, MIN_SAMPLES_PER_SEGMENT)

def _resample_by_arc(poses: np.ndarray, n_samples: int) -> np.ndarray:
    """Resample poses uniformly along arc-length (position: linear interp, rotation: Slerp)."""
    from scipy.spatial.transform import Rotation as ScipyR, Slerp

    n = len(poses)
    if n <= 2 or n_samples <= 2:
        idx = np.linspace(0, max(n - 1, 0), min(n, n_samples)).astype(int)
        return poses[idx]

    diffs = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(diffs)])
    total = arc[-1]

    if total < 1e-8:
        idx = np.linspace(0, n - 1, n_samples).astype(int)
        return poses[idx]

    target = np.linspace(0, total, n_samples)
    new_pos = np.column_stack([
        np.interp(target, arc, poses[:, :3, 3][:, d]) for d in range(3)
    ])

    arc_norm = arc / total
    for i in range(1, len(arc_norm)):
        if arc_norm[i] <= arc_norm[i - 1]:
            arc_norm[i] = arc_norm[i - 1] + 1e-12
    target_norm = np.clip(target / total, arc_norm[0], arc_norm[-1])

    rots = ScipyR.from_matrix(poses[:, :3, :3])
    slerp = Slerp(arc_norm, rots)
    new_rots = slerp(target_norm)

    out = np.zeros((n_samples, 4, 4), dtype=np.float64)
    out[:, :3, :3] = new_rots.as_matrix()
    out[:, :3, 3] = new_pos
    out[:, 3, 3] = 1.0
    return out

def _build_gt_trajectory(
    action: str,
    n_frames: int,
    perspective: str = "first_person",
    rotation_angle_deg: float = 60.0,
    step_size: float = 2.0,
    subject_depth: float = 2.0,
) -> Optional[np.ndarray]:
    """Generate GT trajectory for a single action over n_frames."""
    from scipy.spatial.transform import Rotation as ScipyR

    expected = ACTION_TO_MOTION.get(action)
    if expected is None:
        return None

    target_R = np.eye(3)
    target_T = np.zeros(3)

    if expected["translation"] is not None:
        target_T = np.array(expected["translation"], dtype=np.float64) * step_size
    if expected["rotation"] is not None:
        rot_dir = np.array(expected["rotation"], dtype=np.float64)
        angle = np.deg2rad(rotation_angle_deg)
        if rot_dir[0] != 0:
            target_R = ScipyR.from_euler("y", rot_dir[0] * angle).as_matrix()
        elif rot_dir[2] != 0:
            target_R = ScipyR.from_euler("x", rot_dir[2] * angle).as_matrix()

    total_rotvec = ScipyR.from_matrix(target_R).as_rotvec()
    has_trans = expected["translation"] is not None
    has_rot = expected["rotation"] is not None
    n = max(n_frames - 1, 1)
    poses = []

    if has_trans and has_rot:
        if perspective == "first_person":
            R_cur = np.eye(3, dtype=np.float64)
            pos_cur = np.zeros(3, dtype=np.float64)
            rotvec_step = total_rotvec / n
            trans_step = target_T / n
            for idx in range(n_frames):
                pose = np.eye(4, dtype=np.float64)
                pose[:3, :3] = R_cur.copy()
                pose[:3, 3] = pos_cur.copy()
                poses.append(pose)
                if idx < n_frames - 1:
                    R_inc = ScipyR.from_rotvec(rotvec_step).as_matrix()
                    R_cur = R_cur @ R_inc
                    pos_cur += R_cur @ trans_step
        else:
            subject_base = np.array([0.0, 0.0, subject_depth], dtype=np.float64)
            offset = np.array([0.0, 0.0, -subject_depth], dtype=np.float64)
            for idx in range(n_frames):
                t = idx / n
                subject_pos = subject_base + t * target_T
                R_t = ScipyR.from_rotvec(t * total_rotvec).as_matrix()
                T_t = subject_pos + R_t @ offset
                fwd = subject_pos - T_t
                fwd /= (np.linalg.norm(fwd) + 1e-8)
                up = np.array([0.0, -1.0, 0.0])
                right = np.cross(fwd, up)
                right /= (np.linalg.norm(right) + 1e-8)
                up = np.cross(right, fwd)
                R_cam = np.stack([right, -up, fwd], axis=1)
                pose = np.eye(4, dtype=np.float64)
                pose[:3, :3] = R_cam
                pose[:3, 3] = T_t
                poses.append(pose)

    elif has_rot and perspective != "first_person":
        subject_pos = np.array([0.0, 0.0, subject_depth], dtype=np.float64)
        offset = np.array([0.0, 0.0, -subject_depth], dtype=np.float64)
        for idx in range(n_frames):
            t = idx / n
            R_t = ScipyR.from_rotvec(t * total_rotvec).as_matrix()
            T_t = subject_pos + R_t @ offset
            fwd = subject_pos - T_t
            fwd /= (np.linalg.norm(fwd) + 1e-8)
            up = np.array([0.0, -1.0, 0.0])
            right = np.cross(fwd, up)
            right /= (np.linalg.norm(right) + 1e-8)
            up = np.cross(right, fwd)
            R_cam = np.stack([right, -up, fwd], axis=1)
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3] = R_cam
            pose[:3, 3] = T_t
            poses.append(pose)

    elif has_rot:
        for idx in range(n_frames):
            t = idx / n
            R_cam = ScipyR.from_rotvec(t * total_rotvec).as_matrix()
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3] = R_cam
            poses.append(pose)

    else:
        for idx in range(n_frames):
            t = idx / n
            pose = np.eye(4, dtype=np.float64)
            pose[:3, 3] = t * target_T
            poses.append(pose)

    return np.array(poses, dtype=np.float64)

def _estimate_orbit_radius(pred_segment: np.ndarray) -> Optional[float]:
    """Estimate orbit radius from chord length and total rotation angle."""
    chord = np.linalg.norm(pred_segment[-1, :3, 3] - pred_segment[0, :3, 3])
    theta = np.deg2rad(_total_rotation_deg(pred_segment))
    if theta < np.deg2rad(5) or np.sin(theta / 2) < 1e-6:
        return None
    return float(chord / (2 * np.sin(theta / 2)))

def _is_pure_translation(action: str) -> bool:
    m = ACTION_TO_MOTION.get(action)
    return m is not None and m["rotation"] is None

def _build_gt_translation(pred_segment: np.ndarray, action: str, R_world: np.ndarray) -> np.ndarray:
    """Pure translation GT: straight line in expected direction, length = pred displacement."""
    nf = len(pred_segment)
    direction = np.array(ACTION_TO_MOTION[action]["translation"], dtype=np.float64)
    direction = direction / (np.linalg.norm(direction) + 1e-12)
    world_dir = R_world @ direction
    pred_disp = np.linalg.norm(pred_segment[-1, :3, 3] - pred_segment[0, :3, 3])
    gt_disp = pred_disp if pred_disp > MIN_DISP_THRESHOLD else FALLBACK_DISP

    seg = np.zeros((nf, 4, 4))
    start_pos = pred_segment[0, :3, 3]
    for i in range(nf):
        t = i / max(nf - 1, 1)
        seg[i, :3, :3] = R_world
        seg[i, :3, 3] = start_pos + t * gt_disp * world_dir
        seg[i, 3, 3] = 1.0
    return seg

def _build_gt_rotation(pred_segment: np.ndarray, action: str, perspective: str) -> np.ndarray:
    """Rotation GT: adaptive orbit with R and theta inferred from pred."""
    nf = len(pred_segment)
    pred_rot = _total_rotation_deg(pred_segment)
    est_R = _estimate_orbit_radius(pred_segment)

    if pred_rot < MIN_ROT_THRESHOLD:
        kwargs = {"rotation_angle_deg": FALLBACK_ROT_DEG, "subject_depth": FALLBACK_DEPTH}
    elif est_R is not None:
        depth = est_R
        if perspective != "first_person":
            depth = max(depth, FALLBACK_DEPTH)
        kwargs = {"rotation_angle_deg": max(pred_rot, FALLBACK_ROT_DEG), "subject_depth": depth}
    else:
        kwargs = {"rotation_angle_deg": FALLBACK_ROT_DEG, "subject_depth": FALLBACK_DEPTH}

    gt_seg = _build_gt_trajectory(action, nf, perspective, **kwargs)
    if gt_seg is None:
        return np.tile(np.eye(4), (nf, 1, 1))

    R_gt0 = gt_seg[0, :3, :3]
    R_pred0 = pred_segment[0, :3, :3]
    R_align = R_pred0 @ R_gt0.T

    gt_pos = gt_seg[:, :3, 3] - gt_seg[0, :3, 3]
    pred_pos = pred_segment[:, :3, 3] - pred_segment[0, :3, 3]
    gt_range = np.linalg.norm(gt_pos, axis=1).mean() + 1e-12
    pred_range = np.linalg.norm(pred_pos, axis=1).mean() + 1e-12

    if pred_rot < MIN_ROT_THRESHOLD or pred_range < MIN_DISP_THRESHOLD:
        scale = 1.0
    else:
        scale = pred_range / gt_range

    gt_pos_rot = (R_align @ gt_pos.T).T
    start_pos = pred_segment[0, :3, 3]

    seg = np.zeros_like(gt_seg)
    for i in range(len(gt_seg)):
        seg[i, :3, :3] = R_align @ gt_seg[i, :3, :3]
        seg[i, :3, 3] = scale * gt_pos_rot[i] + start_pos
        seg[i, 3, 3] = 1.0
    return seg

def detect_switches(actions: List[str]) -> List[Tuple[int, int, str]]:
    """Detect action switch points, return segments [(start, end, action), ...]."""
    if not actions:
        return []
    segments = []
    start = 0
    for i in range(1, len(actions)):
        if actions[i] != actions[i - 1]:
            segments.append((start, i, actions[start]))
            start = i
    segments.append((start, len(actions), actions[start]))
    return segments
