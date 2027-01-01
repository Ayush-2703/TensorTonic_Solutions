import numpy as np

def _entropy(labels: np.ndarray) -> float:
    if labels.size == 0:
        return 0.0
    counts = np.bincount(labels)
    probs = counts[counts > 0] / labels.size
    return float(-np.sum(probs * np.log2(probs)))

def information_gain(y: list, split_mask: list) -> float:
    """
    Returns the information gain as a float.
    """
    # Write code here
    y_arr = np.asarray(y, dtype=np.int64)
    mask_arr = np.asarray(split_mask, dtype=bool)

    n = y_arr.size
    if n == 0:
        return 0.0

    y_left = y_arr[mask_arr]
    y_right = y_arr[~mask_arr]

    n_left = y_left.size
    n_right = y_right.size
    if n_left == 0 or n_right == 0:
        return 0.0

    h_parent = _entropy(y_arr)
    h_left = _entropy(y_left)
    h_right = _entropy(y_right)

    ig = h_parent - (n_left / n) * h_left - (n_right / n) * h_right
    return float(ig)
    pass