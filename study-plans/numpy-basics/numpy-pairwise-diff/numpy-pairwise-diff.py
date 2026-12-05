import numpy as np

def pairwise_diff(a: list) -> np.ndarray:
    """
    Returns an (n, n) float64 array of signed pairwise differences.
    """
    # i will use basics of broadcasting here 
    # final o.p size will be [ n , n ]
    # [n, 1] - [1 , n]
    a = np.array(a)
    return (a[: ,None] - a[None , :]).astype("float")
    pass
