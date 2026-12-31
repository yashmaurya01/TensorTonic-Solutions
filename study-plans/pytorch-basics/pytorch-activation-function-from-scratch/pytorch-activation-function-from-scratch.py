import torch

def activate(x: torch.Tensor, method: str = "relu") -> torch.Tensor:
    """
    Returns a float32 tensor with the same shape as x.
    """
    if method == "relu":
        return torch.max(torch.zeros(x.shape), x)

    if method == "sigmoid":
        return 1/(1+torch.exp(-x))

    if method == "leaky_relu":
        return torch.where(x>0, x, 0.01*x)
        
    return 2 * activate(2*x, "sigmoid") - 1

    

