"""Multi-head attention (§1.2.1.3, §2.2.1, §2.2.2)."""

import math

import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    """Scaled dot-product attention over multiple heads.

    Serves all three attention modules in the transformer. The difference
    between them is only what gets passed in:

        encoder self-attention   forward(x, x, src_mask)
        decoder self-attention   forward(y, y, tgt_mask)
        source-attention         forward(y, hidden_state, src_mask)
    """

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model {d_model} not divisible by n_heads {n_heads}")

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def _fold(self, t: torch.Tensor) -> torch.Tensor:
        """(batch, seq, d_model) -> (batch, heads, seq, head_dim)"""
        batch, seq, _ = t.shape
        return t.view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)

    def _unfold(self, t: torch.Tensor) -> torch.Tensor:
        """(batch, heads, seq, head_dim) -> (batch, seq, d_model)"""
        batch, heads, seq, head_dim = t.shape
        t = t.transpose(1, 2).contiguous()
        return t.view(batch, seq, heads * head_dim)

    def forward(self, query_src, kv_src, mask=None):
        """query_src supplies q. kv_src supplies k and v.

        Self-attention passes the same tensor for both.
        """
        q = self._fold(self.W_q(query_src))
        k = self._fold(self.W_k(kv_src))
        v = self._fold(self.W_v(kv_src))

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        return self.W_o(self._unfold(attn @ v)), attn