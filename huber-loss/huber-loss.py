import numpy as np

def huber_loss(y_true: list, y_pred: list, delta: float = 1.0) -> float:
    """
    Returns the loss as a float.
    """
    # Write code here
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)

    err = y_true_arr - y_pred_arr
    abs_err = np.abs(err)

    quadratic = 0.5 * (err ** 2)
    linear = delta * (abs_err - 0.5 * delta)

    loss = np.where(abs_err <= delta, quadratic, linear)
    return float(np.mean(loss))
    pass