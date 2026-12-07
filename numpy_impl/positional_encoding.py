import numpy as np

def positional_encoding(max_len, d_model):
    """Returns (max_len, d_model) sinusoidal matrix."""
    # Position indices: 0, 1, 2, ...
    pos = np.arange(max_len)[:, None]           
    
    # Even dimensions: 0, 2, 4, ...
    i2 = np.arange(0, d_model, 2)[None, :]      
    
    # Compute angles for sin and cos
    angle = pos / 10000 ** (i2 / d_model)       
    pe = np.zeros((max_len, d_model))
    
    # Fill even columns with sin
    pe[:, 0::2] = np.sin(angle)  

    # Fill odd columns with cos              
    pe[:, 1::2] = np.cos(angle)   

    return pe