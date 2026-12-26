import numpy as np

def normalize(data: list) -> np.ndarray:
    """
    Returns a float64 matrix standardized independently by column.
    """
    arr = np.array(data, dtype= np.float64)

    mean = np.mean(arr, axis = 0)
    std = np.std(arr, axis = 0)
    # print(f"mean {mean} ; std {std}")

    return (arr - mean)/std
