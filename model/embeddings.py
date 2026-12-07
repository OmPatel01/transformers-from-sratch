import math
import torch
import torch.nn as nn
from numpy_impl.positional_encoding import positional_encoding

class Embeddings(nn.Module):
    def __init__(self, vocab_size, d_model, max_len=128, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.tok = nn.Embedding(vocab_size, d_model)
        pe = torch.tensor(positional_encoding(max_len, d_model), dtype=torch.float32)
        self.register_buffer("pe", pe)
        self.drop = nn.Dropout(dropout)

    def forward(self, ids):                      # ids: (B, T)
        T = ids.size(1)
        x = self.tok(ids) * math.sqrt(self.d_model)   # (B, T, d_model)
        x = x + self.pe[:T]                           # (T, d_model) broadcasts over B
        return self.drop(x)