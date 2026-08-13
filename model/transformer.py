"""Full encoder-decoder transformer."""

import torch
import torch.nn as nn

from model.embedding import TokenEmbedding, PositionalEncoding
from model.layers import EncoderLayer, DecoderLayer


class Transformer(nn.Module):
    """Encoder-decoder transformer with pre-norm layers."""

    def __init__(
        self,
        src_vocab: int,
        tgt_vocab: int,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 2048,
        n_layers: int = 1,
        dropout: float = 0.1,
        max_len: int = 5000,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.pad_idx = pad_idx

        self.src_embed = TokenEmbedding(src_vocab, d_model, pad_idx)
        self.tgt_embed = TokenEmbedding(tgt_vocab, d_model, pad_idx)
        self.pos_enc = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)

        self.encoder_layers = nn.ModuleList(
            EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        )
        self.decoder_layers = nn.ModuleList(
            DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        )

        self.enc_norm = nn.LayerNorm(d_model)    # §1.3
        self.dec_norm = nn.LayerNorm(d_model)    # §2.3
        self.output = nn.Linear(d_model, tgt_vocab)   # §3

    def make_pad_mask(self, ids: torch.Tensor) -> torch.Tensor:
        """(batch, seq) -> (batch, 1, 1, seq)"""
        return (ids != self.pad_idx).unsqueeze(1).unsqueeze(2)

    def make_causal_mask(self, ids: torch.Tensor) -> torch.Tensor:
        """(batch, seq) -> (batch, 1, seq, seq), padding AND causality"""
        seq = ids.size(1)
        causal = torch.tril(torch.ones(seq, seq, device=ids.device)).bool()
        pad = (ids != self.pad_idx).unsqueeze(1)
        return (pad & causal.unsqueeze(0)).unsqueeze(1)

    def encode(self, src_ids, src_mask):
        x = self.dropout(self.pos_enc(self.src_embed(src_ids)))
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return self.enc_norm(x)

    def decode(self, tgt_ids, hidden_state, tgt_mask, src_mask):
        y = self.dropout(self.pos_enc(self.tgt_embed(tgt_ids)))
        for layer in self.decoder_layers:
            y = layer(y, hidden_state, tgt_mask, src_mask)
        return self.dec_norm(y)

    def forward(self, src_ids, tgt_ids):
        src_mask = self.make_pad_mask(src_ids)
        tgt_mask = self.make_causal_mask(tgt_ids)

        hidden_state = self.encode(src_ids, src_mask)
        decoded = self.decode(tgt_ids, hidden_state, tgt_mask, src_mask)

        return torch.log_softmax(self.output(decoded), dim=-1)