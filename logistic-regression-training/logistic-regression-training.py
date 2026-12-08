import numpy as np
# import torch 
# import torch.nn as nn 

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    # X.shape = N , d  
    d =  X[0].shape[0]  # 1
    N = len(X) # 4 
    
    w , b = np.zeros((d,1)) ,  np.zeros((1,1))  
    for step in range(steps) : 
        z = X @ w + b # N, 1 
        prob = _sigmoid(z)
        # loss = np.mean(y * np.log(prob)  + (1-y)  * np.log(1-prob) ,axis = -1) 

        dz = prob - y[: ,None]  # N , 1 
        dw = (X.T @ dz)  / N   # IMP to normalise by number of samples
        db = dz.mean(axis = 0)  # IMP to normalise by number of samples

        w = w - lr * dw
        b = b - lr * db

    return w.squeeze(1) , b.squeeze() 

