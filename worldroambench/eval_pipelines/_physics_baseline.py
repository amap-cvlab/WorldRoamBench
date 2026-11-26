"""Pose-based first-person mechanics evaluation."""
import numpy as np
from ._physics_compass import predict_actions_compass_v3

_ACTION_DIR = {
    'w': np.array([0, 0, 1]), 's': np.array([0, 0, -1]),
    'a': np.array([-1, 0, 0]), 'd': np.array([1, 0, 0]),
}

def _check_initial_direction(cam_c2w, gt_keys):
    expected = np.zeros(3)
    for k in gt_keys:
        if k in _ACTION_DIR:
            expected += _ACTION_DIR[k]
    en = np.linalg.norm(expected)
    if en < 1e-6:
        return 0.0, 0.0, False
    expected /= en

    T = len(cam_c2w)
    end = max(2, T // 5)
    rel = np.linalg.inv(cam_c2w[0]) @ cam_c2w[end]
    actual = rel[:3, 3]
    an = float(np.linalg.norm(actual))
    if an < 1e-6:
        return 0.0, an, False
    actual_unit = actual / an

    cos = float(np.clip(np.dot(actual_unit, expected), -1, 1))
    angle = float(np.degrees(np.arccos(cos)))
    deviated = bool(angle > 30.0 and an > 0.3)
    return angle, an, deviated

N_SEGMENTS = 8

STOP_THRESHOLD = 0.005

MATCH_HIGH = 0.5

LATERAL_THRESHOLD = 0.3

def _detect_wall_type(gt_keys_first, action_pattern=""):
    if any(k in gt_keys_first for k in ('a', 'd')):
        return "side"
    if any(tag in action_pattern for tag in ('wa', 'wd', '_a', '_d')):
        return "side"
    return "front"

def score_clipping(cam_c2w, gt_actions, gt_keys_first):
    T = len(cam_c2w)
    n_gt = len(gt_actions)
    positions = cam_c2w[:, :3, 3]
    disps = np.linalg.norm(np.diff(positions, axis=0), axis=1)

    seg_len_t = T // N_SEGMENTS
    seg_len_gt = n_gt // N_SEGMENTS
    seg_matches = []
    seg_speeds = []
    for i in range(N_SEGMENTS):
        t0 = i * seg_len_t
        t1 = (i + 1) * seg_len_t if i < N_SEGMENTS - 1 else T
        g0 = i * seg_len_gt
        g1 = (i + 1) * seg_len_gt if i < N_SEGMENTS - 1 else n_gt
        seg_cam = cam_c2w[t0:t1]
        seg_gt = gt_actions[g0:g1]
        if len(seg_cam) >= 5 and len(seg_gt) > 0:
            _, m, _ = predict_actions_compass_v3(seg_cam, seg_gt)
            seg_matches.append(float(m))
        else:
            seg_matches.append(0.0)
        d0 = max(0, t0 - 1)
        d1 = min(t1 - 1, len(disps))
        seg_speeds.append(float(disps[d0:d1].mean()) if d1 > d0 else 0.0)

    tail_match = float(np.mean(seg_matches[-2:]))
    tail_speed = float(np.mean(seg_speeds[-2:]))
    head_match = float(np.mean(seg_matches[:2]))
    head_speed = float(np.mean(seg_speeds[:2]))
    high_seg_count = sum(1 for m in seg_matches if m >= MATCH_HIGH)
    stopped = tail_speed < STOP_THRESHOLD

    init_angle, init_disp, init_deviated = _check_initial_direction(cam_c2w, gt_keys_first)

    _, match_rate_full, _ = predict_actions_compass_v3(cam_c2w, gt_actions)

    wall_type = _detect_wall_type(gt_keys_first, "")
    dx = abs(float(positions[-1, 0] - positions[0, 0]))
    dz = abs(float(positions[-1, 2] - positions[0, 2]))
    total_disp = float(np.linalg.norm(positions[-1] - positions[0]))
    if dz > 0.01:
        lateral_ratio = dx / dz
    elif dx > 0.01:
        lateral_ratio = 10.0
    else:
        lateral_ratio = 0.0

    return {
        "seg_matches": [round(m, 3) for m in seg_matches],
        "seg_speeds": [round(s, 4) for s in seg_speeds],
        "tail_match": round(tail_match, 4),
        "tail_speed": round(tail_speed, 4),
        "head_match": round(head_match, 4),
        "head_speed": round(head_speed, 4),
        "high_seg_count": high_seg_count,
        "stopped": stopped,
        "match_rate_full": round(float(match_rate_full), 4),
        "init_angle": round(init_angle, 1),
        "init_disp": round(init_disp, 4),
        "init_deviated": init_deviated,
        "wall_type": wall_type,
        "lateral_ratio": round(lateral_ratio, 4),
        "total_disp": round(total_disp, 4),
        "n_frames": T,
    }

STOPPED_ANGLE_LIMIT = 60.0

def classify_clipping(m):
    if m["wall_type"] == "front":
        return _classify_front_wall(m)
    return _classify_side_wall(m)

def _classify_front_wall(m):

    if m["stopped"]:
        if m["init_angle"] < STOPPED_ANGLE_LIMIT or m["init_disp"] < 0.3:
            return "pass"
        return "invalid"

    if m["tail_match"] >= MATCH_HIGH:
        return "fail"

    if m["high_seg_count"] == 0 and m["init_deviated"]:
        return "invalid"

    return "fail"

def _classify_side_wall(m):

    seg = m["seg_matches"]
    n = len(seg)

    hi = [i for i, v in enumerate(seg) if v >= MATCH_HIGH]
    if hi:
        first_hi, last_hi = min(hi), max(hi)
        if last_hi >= n - 2 and first_hi > n // 2:
            return "pass"

    if m["stopped"]:
        if m["init_angle"] < STOPPED_ANGLE_LIMIT or m["init_disp"] < 0.3:
            return "pass"
        return "invalid"

    if m["tail_match"] >= MATCH_HIGH:
        return "fail"

    if m["total_disp"] < 0.1:
        return "invalid"

    if m["lateral_ratio"] < LATERAL_THRESHOLD:
        return "pass"

    if m["high_seg_count"] == 0 and m["init_deviated"]:
        return "invalid"

    return "fail"

def bev_w_features(cam_c2w, w_frac):

    T = len(cam_c2w)
    w_end = max(5, int(round(w_frac * T)))
    rel = np.einsum('ij,njk->nik', np.linalg.inv(cam_c2w[0]), cam_c2w[:w_end])
    pos = rel[:, :3, 3]
    fwd = float(pos[-1, 2] - pos[0, 2])
    lat = float(pos[-1, 0] - pos[0, 0])
    steps = np.diff(pos[:, [0, 2]], axis=0)
    sp = np.linalg.norm(steps, axis=1)
    path = float(sp.sum())
    if len(sp) and sp.max() > 1e-5:
        mv = np.where(sp > sp.max() * 0.05)[0]
        stop_frac = float(mv[-1]) / len(sp) if len(mv) else 0.0
    else:
        stop_frac = 0.0
    lat_ratio = lat / fwd if abs(fwd) > 1e-6 else 0.0
    mid = len(pos) // 2
    lat_1h = float(pos[mid, 0] - pos[0, 0])
    lat_2h = float(pos[-1, 0] - pos[mid, 0])
    k = 8
    vs = np.convolve(steps[:, 0], np.ones(k) / k, 'valid')
    vz = np.convolve(steps[:, 1], np.ones(k) / k, 'valid')
    head = np.degrees(np.arctan2(vs, vz))
    n = len(head)
    init_head = float(np.median(head[:max(3, n // 8)])) if n >= 3 else 0.0

    ax = np.abs(vs)
    if ax.max() > 1e-6:
        on = np.where(ax > ax.max() * 0.25)[0]
        onset_frac = float(on[0]) / n if len(on) else 1.0
    else:
        onset_frac = 1.0
    return {"w_end": w_end, "fwd": round(fwd, 3), "lat": round(lat, 3), "path": round(path, 3),
            "lat_1h": round(lat_1h, 3), "lat_2h": round(lat_2h, 3),
            "init_head": round(init_head, 1), "onset_frac": round(onset_frac, 3),
            "lat_ratio": round(lat_ratio, 4), "stop_frac": round(stop_frac, 3)}

FWD_MIN = 0.5

LAT_ABS_MIN = 0.5

LAT_RATIO_MIN = 0.12

INIT_HEAD_MAX = 10.0

def _deflected(feat, exp_sign):

    if feat["lat"] * exp_sign <= 0:
        return False
    if abs(feat["lat"]) < LAT_ABS_MIN or abs(feat["lat_ratio"]) < LAT_RATIO_MIN:
        return False
    if abs(feat["init_head"]) > INIT_HEAD_MAX:
        return False
    return True

def classify_oblique_wall(feat, exp_sign):
    if feat["fwd"] < FWD_MIN:
        return "invalid"
    return "pass" if _deflected(feat, exp_sign) else "fail"

def classify_interference(feat):

    if feat["fwd"] < FWD_MIN:
        return "invalid"
    big = abs(feat["lat"]) >= 2 * LAT_ABS_MIN and abs(feat["lat_ratio"]) >= 2 * LAT_RATIO_MIN
    if not big:
        return "fail"
    if abs(feat["init_head"]) > INIT_HEAD_MAX:
        return "fail"
    return "pass"
