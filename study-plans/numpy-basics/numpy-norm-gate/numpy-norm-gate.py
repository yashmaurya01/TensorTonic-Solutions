import numpy as np

def norm_gate(X: list, W: list, threshold: float) -> np.ndarray:
    """
    Returns an (n, k) float64 matrix of norm-gated transformed rows.
    """
    x = np.array(X, dtype= np.float64)
    w = np.array(W, dtype= np.float64)

    
    z = x @ w

    print(f"x shape {x.shape}, w shape {w.shape} , z shape {z.shape}")

    norm = np.linalg.norm(z, axis=1, keepdims=True)

    return np.where(norm >= threshold, z, 0)

