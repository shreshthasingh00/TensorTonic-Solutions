import numpy as np

def sort_with_indices(data: list, axis: int) -> np.ndarray:
    """
    Returns a (2, m, n) float64 array of sorted values and source indices.
    """
    data = np.array(data)
    if axis == 1 : # sort for each row 
        values = np.sort(data, axis = 1)
        indices = np.argsort(data , axis = 1)


    else : 
        values = np.sort(data, axis = 0)
        indices = np.argsort(data , axis = 0)

    return np.stack([values, indices]).astype('float') 
    pass
