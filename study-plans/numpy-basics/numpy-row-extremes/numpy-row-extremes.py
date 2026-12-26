import numpy as np

def row_extremes(data: list) -> np.ndarray:
    """
    Returns float64 rows of maxima, maximum indices, minima, and minimum indices.
    """
    arr = np.array(data, dtype= np.float64)
    return np.stack([np.max(arr, axis = 1), np.argmax(arr, axis = 1), np.min(arr, axis = 1), np.argmin(arr, axis = 1)])
