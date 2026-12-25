import numpy as np

def outer_sum(a: list, b: list) -> np.ndarray:
    """
    Returns an (m, n) float64 array of pairwise sums.
    """
    a1 = np.array(a, dtype= np.float64)
    b1 = np.array(b, dtype= np.float64)

    return a1[:, np.newaxis] + b1
    
