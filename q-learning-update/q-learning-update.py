import numpy as np

def q_learning_update(Q: list, s: int, a: int, r: float, s_next: int, alpha: float, gamma: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as Q.
    """
    # Write code here
    Q_new = np.array(Q, dtype=float, copy=True)
    target = r + gamma * np.max(Q_new[s_next])
    Q_new[s, a] = Q_new[s, a] + alpha * (target - Q_new[s, a])
    return Q_new
    pass