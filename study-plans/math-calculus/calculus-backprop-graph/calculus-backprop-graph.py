def backprop_graph(w1: float, w2: float, x: float) -> dict:
    """
    Returns the forward intermediates and leaf gradients.
    """
    ans = {}
    # Forward 
    x_sq = x** 2 
    prod1 = w1 * x 
    prod2 = w2 * x_sq
    sum_val = prod1 + prod2 
    output = max(0 , sum_val)

    ans["forward"] = {
        "output" : output , 
        "prod1" : prod1, 
        "prod2" : prod2, 
        "sum_val": sum_val, 
        "x_sq" : x_sq 
    }

    # Backward  - dw1  , dw2 , dx 
    dsum_val = 0 if sum_val <= 0 else 1 
    dprod1 = dsum_val
    dprod2 = dsum_val
    dw2 = dprod2 * x_sq
    dw1 = dprod1 * x 
    dx_sq  = dprod2 * w2
    dx = dprod1 * w1 + dx_sq * (2*x)

    ans['gradients'] = {
        "d_w1" : dw1 , 
        "d_w2" : dw2 ,
        "d_x" :  dx, 
    }
        
    return ans 
