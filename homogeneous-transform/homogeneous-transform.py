import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    # Write code here
    T_arr = np.asarray(T, dtype=float)
    pts = np.asarray(points, dtype=float)

    is_single = pts.ndim == 1
    pts_batch = pts[np.newaxis, :] if is_single else pts

    ones = np.ones((pts_batch.shape[0], 1), dtype=pts_batch.dtype)
    pts_h = np.hstack([pts_batch, ones])  # shape (N, 4)

    transformed = (pts_h @ T_arr.T)[:, :3]  # shape (N, 3)
    return transformed[0] if is_single else transformed
    pass