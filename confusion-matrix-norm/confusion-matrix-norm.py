import numpy as np

def confusion_matrix_norm(y_true: list, y_pred: list, num_classes: int | None = None, normalize: str = "none") -> np.ndarray:
    """
    Returns the confusion matrix as a NumPy array.
    """
    # Write code here
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)

    if num_classes is None:
        if y_true_arr.size == 0 and y_pred_arr.size == 0:
            k = 0
        else:
            k = int(max(y_true_arr.max(initial=-1), y_pred_arr.max(initial=-1)) + 1)
    else:
        k = int(num_classes)

    cm = np.zeros((k, k), dtype=np.int64)
    if y_true_arr.size > 0 and k > 0:
        np.add.at(cm, (y_true_arr, y_pred_arr), 1)

    if normalize == "none":
        return cm

    cm_float = cm.astype(np.float64)

    if normalize == "true":
        row_sums = cm_float.sum(axis=1, keepdims=True)
        return np.divide(cm_float, row_sums, out=np.zeros_like(cm_float), where=row_sums != 0)
    if normalize == "pred":
        col_sums = cm_float.sum(axis=0, keepdims=True)
        return np.divide(cm_float, col_sums, out=np.zeros_like(cm_float), where=col_sums != 0)
    if normalize == "all":
        total = cm_float.sum()
        return cm_float / total if total != 0 else cm_float

    raise ValueError(f"Unsupported normalize mode: {normalize!r}")
    pass