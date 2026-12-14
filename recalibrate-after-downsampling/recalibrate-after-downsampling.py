import numpy as np

def recalibrate_after_downsampling(p: list, negative_keep_rate: float) -> np.ndarray:
    """
    Returns the corrected probabilities for a model trained after keeping only a fraction of the negatives.
    """
    arr = np.asarray(p, dtype=np.float64).ravel()

    if arr.size == 0:
        return np.array([], dtype=np.float64)

    if negative_keep_rate == 1.0:
        return arr.copy()

    w = float(negative_keep_rate)
    corrected = arr / (arr + (1.0 - arr) / w)

    # Preserve exact boundary values of 0.0 and 1.0
    corrected = np.where(arr == 0.0, 0.0, np.where(arr == 1.0, 1.0, corrected))
    return corrected.astype(np.float64)
    pass
