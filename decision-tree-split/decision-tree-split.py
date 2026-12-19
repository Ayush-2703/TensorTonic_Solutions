import numpy as np
def _gini(y: np.ndarray) -> float:
    n = y.shape[0]
    if n == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / n
    return float(1.0 - np.sum(probs ** 2))

def decision_tree_split(X: list, y: list) -> list:
    """
    Returns the best feature index and threshold.
    """
    # Write code here
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y)

    n_samples, n_features = X_arr.shape
    parent_gini = _gini(y_arr)

    best_gain = -1.0
    best_feature = 0
    best_threshold = 0.0
    eps = 1e-12

    for feature_idx in range(n_features):
        col = X_arr[:, feature_idx]
        unique_vals = np.unique(col)
        if unique_vals.size < 2:
            continue

        thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0

        for threshold in thresholds:
            left_mask = col <= threshold
            right_mask = ~left_mask

            n_left = int(np.sum(left_mask))
            n_right = n_samples - n_left
            if n_left == 0 or n_right == 0:
                continue

            gini_left = _gini(y_arr[left_mask])
            gini_right = _gini(y_arr[right_mask])
            weighted_gini = (n_left / n_samples) * gini_left + (n_right / n_samples) * gini_right
            gain = parent_gini - weighted_gini

            if gain > best_gain + eps:
                best_gain = gain
                best_feature = int(feature_idx)
                best_threshold = float(threshold)

    return [best_feature, best_threshold]

    pass