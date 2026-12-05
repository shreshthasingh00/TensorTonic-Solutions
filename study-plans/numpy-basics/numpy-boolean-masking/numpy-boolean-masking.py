import numpy as np

def row_summary(data: list, threshold: float) -> np.ndarray:
    """
    Returns a float64 array of shape (3, m, n): mask, any-row, all-row.
    """
    data = np.array(data)
    # Element mask 
    mask = data > threshold 
    mask1 = np.where(mask , 1 , 0)


    # Any row filter -> if any element in the row is bigger than the threshold unchanged else all 0 row 

    mask = data > threshold 
    mask_row = np.any(mask , axis = 1) # Note axis = 1 mean travelling all cols 
    # print(mask , mask_row)
    mask2 = np.where(mask_row[:, None], data , 0)
    # print(mask2)
    
    # All row filter - > if all values > threshold then only unchanged 

    mask = data > threshold 
    mask_row = np.all(mask , axis = 1) # checks if all element of a row is true 
    mask3 = np.where(mask_row[:, None] , data , 0)
        
    ans = np.array([mask1, mask2, mask3]).astype('float')
    return ans 
