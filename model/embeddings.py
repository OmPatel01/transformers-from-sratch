import math
import torch
import torch.nn as nn
from numpy_impl.positional_encoding import positional_encoding

class Embeddings(nn.Module):
    def __init__(self, vocab_size, d_model, max_len=128, dropout=0.1):
        super().__init__()
        self.d_model = d_model

        # Converts token ids to vectors
        self.tok = nn.Embedding(vocab_size, d_model)

         # Positional encoding matrix
        pe = torch.tensor(positional_encoding(max_len, d_model), dtype=torch.float32)
        self.register_buffer("pe", pe)

        # Dropout for regularization
        self.drop = nn.Dropout(dropout)

    def forward(self, ids):                     
        T = ids.size(1)

        # Get token embeddings
        x = self.tok(ids) * math.sqrt(self.d_model)   

        # Add position information
        x = x + self.pe[:T]                           
        return self.drop(x)