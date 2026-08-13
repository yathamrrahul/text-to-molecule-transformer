"""Feed-forward block and encoder/decoder layers (§1.2, §2.2)."""

import torch
import torch.nn as nn

from model.attention import MultiHeadAttention


class FeedForward(nn.Module):
    """Expand to d_ff, ReLU, contract back (§1.2.2.3, §2.2.3)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    """Pre-norm: self-attention then feed-forward, each with a residual (§1.2)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        normed = self.norm1(x)                              # §1.2.1.2
        attn_out, _ = self.attn(normed, normed, src_mask)   # §1.2.1.3-4
        x = x + self.dropout(attn_out)                      # §1.2.1.5

        normed = self.norm2(x)                              # §1.2.2.2
        x = x + self.dropout(self.ff(normed))               # §1.2.2.3-4
        return x


class DecoderLayer(nn.Module):
    """Self-attention, source-attention, feed-forward (§2.2)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.src_attn = MultiHeadAttention(d_model, n_heads)
        self.norm3 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, y, hidden_state, tgt_mask=None, src_mask=None):
        normed = self.norm1(y)                                     # §2.2.1
        self_out, _ = self.self_attn(normed, normed, tgt_mask)
        y = y + self.dropout(self_out)

        normed = self.norm2(y)                                     # §2.2.2
        src_out, self.last_src_attn = self.src_attn(
            normed, hidden_state, src_mask
        )
        y = y + self.dropout(src_out)

        normed = self.norm3(y)                                     # §2.2.3
        y = y + self.dropout(self.ff(normed))
        return y