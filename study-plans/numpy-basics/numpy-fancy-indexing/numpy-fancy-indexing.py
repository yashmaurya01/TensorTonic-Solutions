import numpy as np

def select_by_index(arr: list, indices: list, axis: int) -> np.ndarray:
    """
    Returns a 2D float64 array of the selected rows or columns.
    """
    ar = np.array(arr, dtype=np.float64)
    return ar[indices,:] if axis == 0 else ar[:, indices]
