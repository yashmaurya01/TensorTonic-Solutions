import numpy as np

def summarize(data: list, axis: int) -> np.ndarray:
    """
    Returns float64 rows of mean, standard deviation, minimum, and maximum.
    """
    arr = np.array(data, dtype= np.float64)
    return np.stack([np.mean(arr, axis = axis), np.std(arr, axis = axis), np.min(arr, axis = axis), np.max(arr, axis = axis)])
