import numpy as np

def softmax(x):
    # math: p_i = exp(x_i) / sum_j exp(x_j)
    # subtracting the row max doesn't change the result (the constant cancels
    # in top and bottom) but stops exp() from overflowing
    x = x - x.max(axis=-1, keepdims=True)       # stability
    e = np.exp(x)
    # dividing by the row sum makes every row add up to 1
    return e / e.sum(axis=-1, keepdims=True)

def softmax_backward(P, dP):
    """P = softmax output, dP = grad wrt P. Returns grad wrt the pre-softmax scores."""
    # math: the softmax derivative is  dp_i/ds_j = p_i * (delta_ij - p_j)
    #       (delta_ij is 1 when i == j, else 0)
    # chain rule: dS_j = sum_i dP_i * p_i * (delta_ij - p_j)
    #                  = p_j * dP_j  -  p_j * sum_i(dP_i * p_i)
    #                  = p_j * (dP_j - sum_i(dP_i * p_i))
    # code: (dP * P).sum(...) is the sum_i term, one number per row
    return P * (dP - (dP * P).sum(axis=-1, keepdims=True))

def attention_forward(Q, K, V):
    d_k = Q.shape[-1]
    # scores: dot product of every query with every key, scaled by sqrt(d_k)
    # so large d_k doesn't push the softmax into near one-hot rows
    # swapaxes -> takes transpose of the last two axes
    S = Q @ K.swapaxes(-1, -2) / np.sqrt(d_k)   # (T_q, T_k)
    # attention weights: softmax turns each row of scores into probabilities
    P = softmax(S)
    # output: each row is a weighted average of the value vectors, weights from P
    O = P @ V                                   # (T_q, d_v)
    # save what the backward pass needs
    cache = (Q, K, V, P)
    return O, cache

def attention_backward(dO, cache):
    # dO = gradient arriving at the output O, same shape as O
    # we walk the forward pass in reverse: O = P @ V, then softmax, then S = Q @ K.T / sqrt(d_k)
    Q, K, V, P = cache
    d_k = Q.shape[-1]

    # step 1: O = P @ V
    # matrix rule: if C = A @ B, then dA = dC @ B.T and dB = A.T @ dC
    dV = P.swapaxes(-1, -2) @ dO                # dB = A.T @ dC
    dP = dO @ V.swapaxes(-1, -2)                # dA = dC @ B.T

    # step 2: P = softmax(S), use the softmax backward formula above
    dS = softmax_backward(P, dP)

    # step 3: S = Q @ K.T / sqrt(d_k), same matrix rule, plus the 1/sqrt(d_k) factor
    dQ = dS @ K / np.sqrt(d_k)                  # dA = dC @ B, with B = K.T so B.T = K
    dK = dS.swapaxes(-1, -2) @ Q / np.sqrt(d_k) # dB = A.T @ dC, which is K's gradient transposed
    return dQ, dK, dV