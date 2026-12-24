import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    # Write code here
    arr = np.asarray(y)
    if arr.size == 0:
        return 0.0

    _, counts = np.unique(arr, return_counts=True)
    probs = counts / arr.size
    return float(-np.sum(probs * np.log2(probs)))
    
    pass