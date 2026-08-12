"""Hyperparameters for the transformer."""

from dataclasses import dataclass

import torch


@dataclass
class Config:
    # Model dimensions
    d_model: int = 512      # width of the residual stream
    n_heads: int = 8        # attention heads
    d_ff: int = 2048        # inner width of the feed-forward block
    n_layers: int = 1       # encoder/decoder layers stacked
    dropout: float = 0.1

    # Data dimensions
    vocab_size: int = 17   # measured in §0.2; recomputed from the dataset later
    max_len: int = 5000      # longest sequence positional encoding supports

    # Training
    batch_size: int = 1

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must divide evenly by "
                f"n_heads ({self.n_heads})"
            )


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")