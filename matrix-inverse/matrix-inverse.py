import numpy as np

def matrix_inverse(A: list) -> np.ndarray | None:
    """
    Returns the inverse as a NumPy array, or None.
    """
    A_arr = np.array(A, dtype=float)
    n = A_arr.shape[0]
    
    # Form the augmented matrix [A | I]
    aug = np.hstack((A_arr, np.eye(n, dtype=float)))
    
    for col in range(n):
        # 1. Partial pivoting: find row with largest absolute value in current column
        pivot_row = col + np.argmax(np.abs(aug[col:, col]))
        
        # 2. Check for singularity (zero pivot within tolerance)
        if np.abs(aug[pivot_row, col]) < 1e-12:
            return None
            
        # 3. Swap the best pivot row into the current diagonal position
        if pivot_row != col:
            aug[[col, pivot_row]] = aug[[pivot_row, col]]
            
        # 4. Normalize the pivot row so the pivot element becomes 1.0
        aug[col] = aug[col] / aug[col, col]
        
        # 5. Eliminate the current column from all other rows (above and below)
        for row in range(n):
            if row != col:
                factor = aug[row, col]
                aug[row] -= factor * aug[col]
                
    # Extract and return the right half (the inverse matrix)
    return aug[:, n:]
    pass