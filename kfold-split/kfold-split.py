import numpy as np

def kfold_split(N: int, k: int, shuffle: bool = True, seed: int = 0) -> list:
    """
    Returns a list of dictionaries with train_idx and val_idx.
    """
    # Write code here
    if shuffle:
        indices = np.random.default_rng(seed).permutation(N).astype(np.int64)
    else:
        indices = np.arange(N, dtype=np.int64)

    base_size, remainder = divmod(N, k)
    folds = []
    start = 0

    for i in range(k):
        fold_size = base_size + (1 if i < remainder else 0)
        end = start + fold_size

        val_idx = indices[start:end].copy()
        train_idx = np.concatenate((indices[:start], indices[end:])).astype(np.int64)

        folds.append({
            "train_idx": train_idx,
            "val_idx": val_idx,
        })
        start = end

    return folds
    pass