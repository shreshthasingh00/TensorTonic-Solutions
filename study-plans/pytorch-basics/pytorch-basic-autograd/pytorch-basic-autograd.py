import torch

def compute_gradient(values: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 gradient tensor with the same shape as values.
    """
    values = values.detach().clone().float()
    values.requires_grad_(True)
    y = (values ** 3 + 2 * values).sum(dim = -1)  
    y.backward()
    return values.grad
