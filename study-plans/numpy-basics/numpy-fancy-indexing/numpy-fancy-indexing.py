import numpy as np
import torch 

def select_by_index(arr: list, indices: list, axis: int) -> np.ndarray:
    """
    Returns a 2D float64 array of the selected rows or columns.
    """
    arr = torch.tensor(arr)
    indices = torch.tensor(indices)
    if axis == 0 : 
        return list(arr[indices]) 
    else : 
        return list(arr[: , indices]) 
        
        
    pass
