import math
import numpy as np

def gelu(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    # Write code here
    arr = np.asarray(x, dtype=np.float64)
    erf_vec = np.vectorize(math.erf, otypes=[np.float64])
    return 0.5 * arr * (1.0 + erf_vec(arr / math.sqrt(2.0)))
    pass