import numpy as np

def quantize_and_frame(data: list, decimals: int, pad_width: int) -> np.ndarray:
    """
    Returns float64 slices of rounded, floored, and ceiling-rounded values with zero borders.
    """
    arr = np.array(data, dtype= np.float64)
    round = np.round(arr, decimals = decimals)
    floor = np.floor(arr)
    ceil = np.ceil(arr)

    res = np.stack([round, floor, ceil])
    res = np.pad(res, ((0, 0),(pad_width, pad_width), (pad_width, pad_width)), constant_values=0)

    return res
    
