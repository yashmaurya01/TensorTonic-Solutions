import numpy as np

def compare_correlations(a: list, b: list) -> np.ndarray:
    """
    Returns float64 correlation matrices for a, b, and their combined rows.
    """
    a1 = np.array(a, dtype= np.float64)
    b1 = np.array(b, dtype= np.float64)
    mix = np.concat([a,b])
    a1c = np.corrcoef(a1, rowvar=False)
    b1c = np.corrcoef(b1, rowvar=False)
    m1c = np.corrcoef(mix, rowvar=False)

    return np.stack([a1c, b1c, m1c])

