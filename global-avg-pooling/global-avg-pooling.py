import numpy as np

def global_avg_pool(x: list) -> np.ndarray:
    """
    Returns a spatially averaged NumPy array with shape (C,) or (N, C).
    """
    # Write code here
    arr = np.asarray(x, dtype=np.float64)
    return arr.mean(axis=(-2, -1))
    pass