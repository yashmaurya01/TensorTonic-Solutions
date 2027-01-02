import torch

def softmax(logits: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 probability tensor with the same shape as logits.
    """
    exps = torch.exp(logits - logits.max(dim=1, keepdim=True).values)
    return exps / torch.sum(exps, dim=1, keepdim=True)
