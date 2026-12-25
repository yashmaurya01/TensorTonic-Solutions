import numpy as np

def row_summary(data: list, threshold: float) -> np.ndarray:
    """
    Returns a float64 array of shape (3, m, n): mask, any-row, all-row.
    """
    x = np.array(data, dtype=np.float64)

    mask = np.where(x>threshold, 1.0, 0.0)
    any = np.where((x>threshold).any(axis=1, keepdims=True), x, 0.0)
    all = np.where((x>threshold).all(axis=1, keepdims=True), x, 0.0)
    return np.stack([mask, any, all])
    
