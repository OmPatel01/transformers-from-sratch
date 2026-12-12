import math
import torch
import torch.nn as nn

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

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        # the 16 dims must split evenly across heads (16 / 4 = 4 each)
        assert d_model % n_heads == 0, "d_model must divide evenly into heads"
        self.h = n_heads
        self.d_k = d_model // n_heads            # size of each head
        self.w_q = nn.Linear(d_model, d_model)   # makes queries for all heads at once
        self.w_k = nn.Linear(d_model, d_model)   # makes keys for all heads at once
        self.w_v = nn.Linear(d_model, d_model)   # makes values for all heads at once
        self.w_o = nn.Linear(d_model, d_model)   # mixes the heads after they are joined

    def split_heads(self, x):
        # (B, T, d_model) -> (B, h, T, d_k)
        B, T, _ = x.shape
        # cut the last axis into h slices of d_k, then move heads before tokens
        return x.view(B, T, self.h, self.d_k).transpose(1, 2)

    def merge_heads(self, x):
        # (B, h, T, d_k) -> (B, T, d_model)
        B, h, T, d_k = x.shape
        # move heads back next to d_k, then join them into one axis
        # contiguous() is needed because view() requires memory in order after transpose
        return x.transpose(1, 2).contiguous().view(B, T, h * d_k)

    def forward(self, q, k, v, mask=None):
        # q: (B, T_q, d_model)   k, v: (B, T_k, d_model)
        # q, k, v are separate inputs so cross-attention works later
        Q = self.split_heads(self.w_q(q))        # (B, h, T_q, d_k)
        K = self.split_heads(self.w_k(k))        # (B, h, T_k, d_k)
        V = self.split_heads(self.w_v(v))        # (B, h, T_k, d_k)

        if mask is not None:
            mask = mask.unsqueeze(1)             # add a head axis so one mask fits all heads

        # attention runs on every head at once (same function as Day 3)
        out, P = scaled_dot_product_attention(Q, K, V, mask)

        # join the heads, then mix them with w_o
        return self.w_o(self.merge_heads(out)), P    # (B, T_q, d_model), (B, h, T_q, T_k)