import torch.nn as nn
from model.attention import MultiHeadAttention
from model.layers import FeedForward, SublayerConnection

class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)   # tokens look at each other
        self.ffn = FeedForward(d_model, d_ff)              # each token is processed alone
        self.sub1 = SublayerConnection(d_model, dropout)   # residual + norm around attention
        self.sub2 = SublayerConnection(d_model, dropout)   # residual + norm around FFN

    def forward(self, x, mask=None):                       # x: (B, T, d_model)
        # self-attention: q, k, v all come from x
        # [0] keeps the output and drops the attention weights
        x = self.sub1(x, lambda t: self.attn(t, t, t, mask)[0])
        # feed-forward on each token
        return self.sub2(x, self.ffn)                      # (B, T, d_model)

class Encoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        # a new layer for each depth, so each layer has its own weights
        # ModuleList lets PyTorch find the layers' parameters
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])

    def forward(self, x, mask=None):                       # (B, T, d_model)
        # pass x through each layer in turn
        for layer in self.layers:
            x = layer(x, mask)
        return x                                           # (B, T, d_model), same shape in and out