import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    # Initialize the positional encoding matrix
    pe = np.zeros((seq_len, d_model), dtype=float)

    # Create column vector of positions: shape (seq_len, 1)
    positions = np.arange(seq_len, dtype=float)[:, np.newaxis]

    # Compute the division term for even indices: base^(-2i / d_model)
    # Using exp and log is numerically stable and fast
    div_term = np.exp(
           np.arange(0, d_model, 2, dtype=float) * -(np.log(base) / d_model)
       )

     # Compute the angle rates matrix: shape (seq_len, ceil(d_model / 2))
    angles = positions * div_term

     # Assign sine to even indices (handles odd d_model automatically)
    pe[:, 0::2] = np.sin(angles)

     # Assign cosine to odd indices (slice angles to match floor(d_model / 2) for odd d_model)
    pe[:, 1::2] = np.cos(angles[:, : d_model // 2])

    return pe
    pass