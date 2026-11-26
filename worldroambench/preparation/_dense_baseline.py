import numpy as np
def _interpolate_poses(poses: np.ndarray, target_n: int) -> np.ndarray:
    """Linearly interpolate (N, 4, 4) poses to target_n frames."""
    n = poses.shape[0]
    if n == target_n:
        return poses
    if n < 2:
        return np.tile(poses[0], (target_n, 1, 1))

    src_idx = np.linspace(0, 1, n)
    dst_idx = np.linspace(0, 1, target_n)


    trans = poses[:, :3, 3]
    trans_interp = np.zeros((target_n, 3))
    for d in range(3):
        trans_interp[:, d] = np.interp(dst_idx, src_idx, trans[:, d])


    rots = poses[:, :3, :3]
    try:
        from scipy.spatial.transform import Rotation, Slerp
        r = Rotation.from_matrix(rots)
        slerp = Slerp(src_idx, r)
        rots_interp = slerp(dst_idx).as_matrix()
    except ImportError:
        rots_interp = np.zeros((target_n, 3, 3))
        for i in range(3):
            for j in range(3):
                rots_interp[:, i, j] = np.interp(dst_idx, src_idx, rots[:, i, j])

    result = np.zeros((target_n, 4, 4))
    result[:, :3, :3] = rots_interp
    result[:, :3, 3] = trans_interp
    result[:, 3, 3] = 1.0
    return result
