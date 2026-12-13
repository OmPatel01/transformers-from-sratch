import torch
import torch.nn as nn

class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps                                    # avoids dividing by zero
        self.gamma = nn.Parameter(torch.ones(d_model))    # learned scale, starts at 1
        self.beta = nn.Parameter(torch.zeros(d_model))    # learned shift, starts at 0

    def forward(self, x):                                 # x: (B, T, d_model)
        # each token is normalized using only its own 16 numbers
        mean = x.mean(dim=-1, keepdim=True)               # (B, T, 1)
        var = x.var(dim=-1, keepdim=True, unbiased=False) # (B, T, 1), divides by N
        x_hat = (x - mean) / torch.sqrt(var + self.eps)   # mean 0, variance 1
        return self.gamma * x_hat + self.beta             # scale and shift

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)                # expand: 16 -> 64
        self.w2 = nn.Linear(d_ff, d_model)                # compress: 64 -> 16

    def forward(self, x):                                 # (B, T, d_model)
        # same layers for every token, no mixing between tokens
        # relu keeps it nonlinear, otherwise w1 and w2 would collapse into one matrix
        return self.w2(torch.relu(self.w1(x)))            # (B, T, d_model)

class SublayerConnection(nn.Module):
    # wraps attention or FFN: residual + dropout + LayerNorm
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.norm = LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        # sublayer is a function: x -> same shape as x
        # run it, drop some outputs, add x back (residual), then normalize
        return self.norm(x + self.drop(sublayer(x)))