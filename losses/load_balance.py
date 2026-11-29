from __future__ import annotations

import math
from typing import Any

import numpy as np


def load_balancing_loss(probs: Any, top1_idx: Any) -> Any:
    """Switch Transformer auxiliary load balancing loss (Eq. 4-6): N * sum_i (f_i * P_i).

    Args:
        probs: Router probability tensor of shape [T, N] (float32, differentiable).
        top1_idx: Top-1 selected expert indices of shape [T] (int64, pre-truncation).

    Returns:
        Scalar float32 loss tensor. Equals 1.0 under uniform routing and approaches N
        under complete collapse to a single expert.
    """
    import torch
    import torch.nn.functional as F

    n_experts = probs.shape[-1]
    one_hot = F.one_hot(top1_idx.long(), num_classes=n_experts).to(dtype=torch.float32)
    f = one_hot.mean(dim=0)
    p = probs.float().mean(dim=0)
    return n_experts * torch.sum(f * p)


def routing_diagnostics(counts: Any) -> dict[str, float]:
    """Compute load balance metrics (CV, max/mean ratio, normalized entropy) from counts."""
    if hasattr(counts, "detach"):
        arr = counts.detach().cpu().numpy().astype(np.float64, copy=False)
    else:
        arr = np.asarray(counts, dtype=np.float64)

    arr = arr.reshape(-1)
    n_experts = arr.size
    total = float(arr.sum())
    if n_experts == 0 or total <= 0.0:
        return {
            "cv": 0.0,
            "max_to_mean": 0.0,
            "norm_entropy": 0.0,
            "min_frac": 0.0,
            "max_frac": 0.0,
        }

    fracs = arr / total
    mean_frac = 1.0 / n_experts
    cv = float(np.std(fracs) / mean_frac)
    max_to_mean = float(n_experts * np.max(fracs))

    if n_experts == 1:
        norm_entropy = 1.0
    else:
        positive = fracs[fracs > 0.0]
        entropy = float(-np.sum(positive * np.log(positive)))
        norm_entropy = entropy / math.log(n_experts)

    return {
        "cv": cv,
        "max_to_mean": max_to_mean,
        "norm_entropy": norm_entropy,
        "min_frac": float(np.min(fracs)),
        "max_frac": float(np.max(fracs)),
    }
