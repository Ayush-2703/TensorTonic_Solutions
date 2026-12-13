def maxpool_forward(X: list, pool_size: int, stride: int) -> list:
    """
    Returns the maximum value from every pooling window.
    """
    # Write code here
    if not X or not X[0]:
        return []

    H = len(X)
    W = len(X[0])

    H_out = (H - pool_size) // stride + 1
    W_out = (W - pool_size) // stride + 1

    out = []
    for i in range(H_out):
        row = []
        r_start = i * stride
        for j in range(W_out):
            c_start = j * stride
            max_val = X[r_start][c_start]
            for a in range(pool_size):
                for b in range(pool_size):
                    val = X[r_start + a][c_start + b]
                    if val > max_val:
                        max_val = val
            row.append(max_val)
        out.append(row)

    return out
    pass