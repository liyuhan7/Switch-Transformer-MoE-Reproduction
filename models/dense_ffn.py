from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseFeedForward(nn.Module):
    """Two-layer bias-free ReLU feed-forward network matching a single Switch expert."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.dropout(F.relu(self.w1(x))))
