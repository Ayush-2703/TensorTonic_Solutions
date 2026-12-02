import numpy as np

def calculate_eigenvalues(matrix: list) -> np.ndarray:
    """
    Returns a sorted NumPy array of real eigenvalues.
    """
    # Write code here
    arr = np.asarray(matrix, dtype=float)
    eigenvalues = np.linalg.eigvals(arr)
    
    # Cast to float (discarding any 0j floating-point artifacts) and sort
    return np.sort(eigenvalues.real.astype(float))
    pass