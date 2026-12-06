import torch
import torch.nn as nn

def manual_train_step(model: nn.Module, X: torch.Tensor, y: torch.Tensor, criterion: nn.Module, lr: float) -> float:
    """
    Returns the pre-update batch loss as a Python float.
    """
    model.zero_grad() # set grads to 0 initially
    y_hat = model(X)
    loss = criterion(y_hat , y)

    loss.backward()
    
    for param in model.parameters() : 
        if param.grad is not None :  # not all params will have a grad 
            with torch.no_grad(): 
                param.sub_(lr * param.grad)
                param.grad.zero_()
    return loss.item()
