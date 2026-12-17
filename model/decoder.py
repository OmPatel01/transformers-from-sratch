import torch.nn as nn
from model.attention import MultiHeadAttention
from model.layers import FeedForward, SublayerConnection

class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)    # target looks at its own past
        self.cross_attn = MultiHeadAttention(d_model, n_heads)   # target looks at the source
        self.ffn = FeedForward(d_model, d_ff)                    # each token is processed alone
        self.sub1 = SublayerConnection(d_model, dropout)         # residual + norm around self-attention
        self.sub2 = SublayerConnection(d_model, dropout)         # residual + norm around cross-attention
        self.sub3 = SublayerConnection(d_model, dropout)         # residual + norm around FFN

    def forward(self, x, memory, tgt_mask=None, src_mask=None):
        # x: (B, T_t, d_model)
        # memory: (B, T_s, d_model)

        # 1. Masked self-attention: q, k, v all from x, tgt_mask hides the future
        def self_attention(t):
            output, weights = self.self_attn(t, t, t, tgt_mask)
            return output                                        # keep the output, drop the weights

        x = self.sub1(x, self_attention)

        # 2. Cross-attention: q from the decoder, k and v from the encoder memory
        # src_mask hides source padding
        def cross_attention(t):
            output, weights = self.cross_attn(t, memory, memory, src_mask)
            return output

        x = self.sub2(x, cross_attention)

        # 3. Feed-forward on each token
        x = self.sub3(x, self.ffn)

        return x                                                 # (B, T_t, d_model)

class Decoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        # a new layer per depth, so each layer has its own weights
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])

    def forward(self, x, memory, tgt_mask=None, src_mask=None):
        # every layer reads the same memory
        for layer in self.layers:
            x = layer(x, memory, tgt_mask, src_mask)
        return x                                                 # (B, T_t, d_model)