import numpy as np

def reshape_array(data: list, operation: str) -> np.ndarray:
    """
    Returns a float64 array with the shape selected by operation.
    """
    arr = np.array(data, dtype=np.float64)
    if operation == 'flatten':
        return arr.flatten()

    if operation == 'transpose':
        return arr.T.copy()

    return np.expand_dims(arr, axis=0)
