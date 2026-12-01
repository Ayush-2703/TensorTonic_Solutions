import numpy as np

def contrastive_loss(a: list, b: list, y: list, margin: float = 1.0, reduction: str = "mean") -> float:
    """
    Returns the loss as a float.
    """
    # Write code here
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)

    # Treat 1D embeddings (D,) as a single pair (1, D)
    if a_arr.ndim == 1:
        a_arr = a_arr[np.newaxis, :]
        b_arr = b_arr[np.newaxis, :]

    # Euclidean distance per pair: ||a_i - b_i||_2
    distances = np.linalg.norm(a_arr - b_arr, axis=1)

    # Pairwise contrastive loss: y_i * d_i^2 + (1 - y_i) * max(0, m - d_i)^2
    similar_loss = y_arr * (distances ** 2)
    dissimilar_loss = (1.0 - y_arr) * (np.maximum(0.0, margin - distances) ** 2)
    losses = similar_loss + dissimilar_loss

    if reduction == "mean":
        return float(np.mean(losses))
    elif reduction == "sum":
        return float(np.sum(losses))
    else:
        raise ValueError(f"Unsupported reduction: {reduction}")
    pass