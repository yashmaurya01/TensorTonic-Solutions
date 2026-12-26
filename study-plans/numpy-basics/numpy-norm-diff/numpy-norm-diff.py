import numpy as np

def norm_diff(a: list, b: list, lo: float, hi: float) -> np.ndarray:
    """
    Returns a float64 array of absolute normalized differences.
    """
    a1 = np.array(a, dtype= np.float64)
    b1 = np.array(b, dtype= np.float64)

    return abs((np.clip(a1, lo, hi) - np.clip(b1, lo, hi)))/(hi-lo)

