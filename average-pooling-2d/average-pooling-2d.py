def average_pooling_2d(X: list, pool_size: int) -> list:
    """
    Returns non-overlapping average-pooled windows.
    """
    # Write code here
    H = len(X)
    W = len(X[0])
    
    H_out = H // pool_size
    W_out = W // pool_size
    
    area = pool_size * pool_size
    output = []
    
    for i in range(H_out):
        row = []
        row_start = i * pool_size
        for j in range(W_out):
            col_start = j * pool_size
            
            # Sum all elements inside the current pool_size x pool_size window
            window_sum = 0.0
            for a in range(pool_size):
                window_sum += sum(X[row_start + a][col_start : col_start + pool_size])
                
            row.append(window_sum / area)
        output.append(row)
        
    return output
    pass