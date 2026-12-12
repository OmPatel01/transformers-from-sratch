import math
import torch

def padding_mask(ids, pad_id=0):
    # real token -> True, padding -> False
    # (B, T) -> (B, 1, T): one key mask shared by every query row
    return (ids != pad_id).unsqueeze(1)

def causal_mask(T):
    # position i may look at j only if j <= i (itself and the past)
    # tril = lower triangle of True, shape (1, T, T)
    return torch.tril(torch.ones(T, T, dtype=torch.bool)).unsqueeze(0)

def scaled_dot_product_attention(Q, K, V, mask=None):
    # Q: (B, T_q, d_k)   K: (B, T_k, d_k)   V: (B, T_k, d_v)
    # mask: True = allowed, must broadcast to (B, T_q, T_k)
    d_k = Q.size(-1)

    # scores: every query dot every key, scaled by sqrt(d_k)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)     # (B, T_q, T_k)

    if mask is not None:
        # ~mask = blocked spots; -inf makes their softmax weight exactly 0
        scores = scores.masked_fill(~mask, float("-inf"))

    # weights: each row becomes probabilities that sum to 1
    P = torch.softmax(scores, dim=-1)

    # output: weighted mix of the values; also return P to inspect/plot
    return P @ V, P                                       # (B, T_q, d_v), (B, T_q, T_k)