import numpy as np

def gini_impurity(y_left: list, y_right: list) -> float:
    """
    Returns the impurity as a float.
    """
    # Write code here
    def _node_gini(y) -> tuple[int, float]:
        arr = np.asarray(y)
        n = arr.size
        if n == 0:
            return 0, 0.0
        _, counts = np.unique(arr, return_counts=True)
        probs = counts / n
        impurity = 1.0 - float(np.sum(probs ** 2))
        return n, impurity

    n_left, g_left = _node_gini(y_left)
    n_right, g_right = _node_gini(y_right)
    n_total = n_left + n_right

    if n_total == 0:
        return 0.0

    weighted_impurity = (n_left / n_total) * g_left + (n_right / n_total) * g_right
    return float(weighted_impurity)
    pass