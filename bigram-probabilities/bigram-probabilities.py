import numpy as np

def bigram_probabilities(tokens: list) -> dict:
    """
    Returns a dictionary with vocab, counts, and probabilities.
    """
    # Write code here
    vocab = sorted(set(tokens))
    V = len(vocab)
    token_to_idx = {token: idx for idx, token in enumerate(vocab)}
    
    counts = np.zeros((V, V), dtype=int)
    
    # Populate adjacent bigram counts
    for i in range(len(tokens) - 1):
        curr_idx = token_to_idx[tokens[i]]
        next_idx = token_to_idx[tokens[i + 1]]
        counts[curr_idx, next_idx] += 1
        
    # Apply add-one smoothing and normalize across each context row
    smoothed_counts = counts + 1
    row_sums = smoothed_counts.sum(axis=1, keepdims=True)
    probabilities = smoothed_counts / row_sums
    
    return {
        "vocab": vocab,
        "counts": counts,
        "probabilities": probabilities
    }
    pass