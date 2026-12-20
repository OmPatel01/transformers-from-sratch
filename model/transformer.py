import torch.nn as nn
from model.embeddings import Embeddings
from model.encoder import Encoder
from model.decoder import Decoder
from model.attention import padding_mask, causal_mask


def make_masks(src, tgt, pad_id=0):
    # Ignore padding in source
    src_mask = padding_mask(src, pad_id)

    # Ignore padding and future words in target
    tgt_mask = padding_mask(tgt, pad_id) & causal_mask(tgt.size(1)).to(tgt.device)

    return src_mask, tgt_mask


class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model=16, n_heads=4, d_ff=64,
                 n_layers=3, dropout=0.1, max_len=128):
        super().__init__()

        # Convert source and target token IDs into vectors
        self.src_emb = Embeddings(vocab_size, d_model, max_len, dropout)
        self.tgt_emb = Embeddings(vocab_size, d_model, max_len, dropout)

        # Create encoder and decoder
        self.encoder = Encoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.decoder = Decoder(n_layers, d_model, n_heads, d_ff, dropout)

        # Convert decoder vectors into vocabulary scores
        self.out = nn.Linear(d_model, vocab_size)

        # Initialize weight matrices with Xavier
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src, src_mask):
        # Convert source tokens into vectors and pass through encoder
        return self.encoder(self.src_emb(src), src_mask)

    def decode(self, tgt, memory, tgt_mask, src_mask):
        # Pass target vectors and encoder output through decoder
        return self.decoder(self.tgt_emb(tgt), memory, tgt_mask, src_mask)

    def forward(self, src, tgt, src_mask, tgt_mask):
        # Step 1: Encode source sentence
        memory = self.encode(src, src_mask)

        # Step 2: Decode target using encoder output
        x = self.decode(tgt, memory, tgt_mask, src_mask)

        # Step 3: Predict vocabulary scores
        return self.out(x)  # (B, T_t, vocab_size)