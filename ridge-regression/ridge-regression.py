import numpy as np

def ridge_regression(X: list, y: list, lam: float) -> list:
    """
    Returns the ridge-regression weight vector.
    """
    # Write code here
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    n_features = X_arr.shape[1]
    A = X_arr.T @ X_arr + lam * np.eye(n_features, dtype=np.float64)
    b = X_arr.T @ y_arr

    w = np.linalg.solve(A, b)
    return w.tolist()

    pass