from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchedExperts(nn.Module):
    """N bias-free two-layer ReLU experts stored as stacked 3D parameter tensors.

    Supports both vectorized batched matrix multiplication (`forward`) for the
    capacity-buffer backend and single-expert execution (`forward_expert`) for the
    loop baseline while sharing identical parameters.
    """

    def __init__(self, n_experts: int, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = nn.Parameter(torch.empty(n_experts, d_model, d_ff))
        self.w2 = nn.Parameter(torch.empty(n_experts, d_ff, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Apply all experts in parallel. Input/output shape: [N, C, D]."""
        h = torch.bmm(z, self.w1)
        h = self.dropout(F.relu(h))
        return torch.bmm(h, self.w2)

    def forward_expert(self, expert_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Apply a single expert to input of shape [n_tokens, D]."""
        h = x @ self.w1[expert_idx]
        h = self.dropout(F.relu(h))
        return h @ self.w2[expert_idx]
