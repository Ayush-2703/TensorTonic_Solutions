import numpy as np

def matrix_factorization_sgd_step(U: list, V: list, r: float, lr: float, reg: float) -> list:
    """
    Returns the updated user and item vectors in a two-item list.
    """
    # Write code here
    u_arr = np.array(U, dtype=float)
    v_arr = np.array(V, dtype=float)

    # 1. Compute the prediction error: e = r - (U . V)
    error = r - np.dot(u_arr, v_arr)

    # 2. Update both vectors simultaneously using original pre-update values
    u_new = u_arr + lr * (error * v_arr - reg * u_arr)
    v_new = v_arr + lr * (error * u_arr - reg * v_arr)

    # 3. Convert back to standard Python lists of floats
    return [u_new.tolist(), v_new.tolist()]
    pass