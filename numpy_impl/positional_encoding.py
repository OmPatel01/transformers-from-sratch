import numpy as np

def positional_encoding(max_len, d_model):
    """Return (max_len, d_model) sinusoidal matrix."""
    pos = np.arange(max_len)[:, None]           # (max_len, 1)
    i2 = np.arange(0, d_model, 2)[None, :]      # (1, d_model // 2)
    angle = pos / 10000 ** (i2 / d_model)       # (max_len, d_model // 2)

    pe = np.zeros((max_len, d_model))
    pe[:, 0::2] = np.sin(angle)                 # even columns
    pe[:, 1::2] = np.cos(angle)                 # odd columns
    return pe