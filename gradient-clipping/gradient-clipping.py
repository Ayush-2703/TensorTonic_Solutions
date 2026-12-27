import numpy as np

def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as g.
    """
    # Write code here
    arr = np.asarray(g, dtype=np.float64)
    global_norm = np.linalg.norm(arr)
    if global_norm > max_norm:
        scale = max_norm / (global_norm + 1e-12)
        return arr * scale
    return arr.copy()
    pass