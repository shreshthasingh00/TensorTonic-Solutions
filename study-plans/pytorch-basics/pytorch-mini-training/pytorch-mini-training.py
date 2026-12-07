import torch
import torch.nn as nn

def train_epoch(model: nn.Module, dataloader: torch.utils.data.DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer) -> float:
    """
    Returns the mean batch loss as a Python float.
    """
    model.train() # imp set model to train mode 
    total_loss = 0 
    for batch , y in dataloader :
        optimizer.zero_grad()
        y_hat = model(batch)
        loss = criterion(y_hat, y)
        total_loss += loss.item() # else will complecate computation graph 

        loss.backward()
        optimizer.step()

    return (total_loss / len(dataloader))
        
        
    
    
        
    
    pass
