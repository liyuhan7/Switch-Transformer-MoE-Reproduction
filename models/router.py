from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def cumsum_exclusive(mask: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """Exclusive cumulative sum along `dim` (0-based slot positions within each expert)."""
    if mask.size(dim) == 0:
        return mask
    if dim != 0:
        mask = mask.transpose(0, dim)
    zeros = torch.zeros_like(mask[:1])
    out = torch.cat([zeros, mask[:-1]], dim=0).cumsum(dim=0)
    if dim != 0:
        out = out.transpose(0, dim)
    return out


@dataclass
class Routing:
    expert_idx: torch.Tensor  # [T, k] int64
    gate: torch.Tensor        # [T, k] activation dtype, masked by keep
    slot: torch.Tensor        # [T, k] int64, buffer row index r_t; N*C if dropped
    keep: torch.Tensor        # [T, k] bool
    probs: torch.Tensor       # [T, N] float32, full softmax probabilities for P_i
    capacity: int
    pos: torch.Tensor         # [T, k] int64, 0-based within-expert slot before truncation


class Router(nn.Module):
    """Switch Transformer Router with FP32 selective precision, input jitter, and capacity."""

    def __init__(
        self,
        d_model: int,
        n_experts: int,
        top_k: int = 1,
        capacity_factor: float = 1.2,
        eval_capacity_factor: float | None = None,
        drop_tokens: bool = True,
        shuffle_batch_overflow: bool = False,
        router_jitter: float = 0.01,
        router_fp32: bool = True,
    ) -> None:
        super().__init__()
        if top_k not in (1, 2):
            raise ValueError(f"Router supports top_k in (1, 2), got {top_k}")
        if top_k > n_experts:
            raise ValueError(f"top_k ({top_k}) cannot exceed n_experts ({n_experts})")
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor
        self.eval_capacity_factor = (
            capacity_factor if eval_capacity_factor is None else eval_capacity_factor
        )
        self.drop_tokens = drop_tokens
        self.shuffle_batch_overflow = shuffle_batch_overflow
        self.router_jitter = router_jitter
        self.router_fp32 = router_fp32

        self.classifier = nn.Linear(d_model, n_experts, bias=False)

    def _compute_capacity(self, num_tokens: int) -> int:
        if not self.drop_tokens:
            return max(1, num_tokens)
        cf = self.capacity_factor if self.training else self.eval_capacity_factor
        return max(1, math.ceil(num_tokens * self.top_k * cf / self.n_experts))

    def _assign_positions(
        self,
        mask_flat: torch.Tensor,
        idx_flat: torch.Tensor,
        batch_size: int | None,
        batch_perm: torch.Tensor | None = None,
        inv_perm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute 0-based within-expert slot indices, optionally permuting batch order only.

        Permuting solely along the batch dimension preserves intra-sequence causal
        order (0..S-1) so token (b, s) never depends on future tokens (b, s' > s),
        while eliminating systematic overflow bias against trailing batch items.
        """
        if batch_perm is None or inv_perm is None or batch_size is None:
            return cumsum_exclusive(mask_flat, dim=0).gather(1, idx_flat.unsqueeze(1)).squeeze(1)

        seq_len = mask_flat.shape[0] // batch_size
        mask_perm = mask_flat.view(batch_size, seq_len, self.n_experts)[batch_perm].reshape(
            -1, self.n_experts
        )
        idx_perm = idx_flat.view(batch_size, seq_len)[batch_perm].reshape(-1)
        pos_perm = cumsum_exclusive(mask_perm, dim=0).gather(1, idx_perm.unsqueeze(1)).squeeze(1)
        return pos_perm.view(batch_size, seq_len)[inv_perm].reshape(-1)

    def forward(self, x_flat: torch.Tensor, batch_size: int | None = None) -> Routing:
        num_tokens = x_flat.shape[0]
        orig_dtype = x_flat.dtype
        capacity = self._compute_capacity(num_tokens)

        use_batch_shuffle = (
            self.training
            and self.shuffle_batch_overflow
            and batch_size is not None
            and batch_size > 1
            and num_tokens % batch_size == 0
        )
        batch_perm: torch.Tensor | None = None
        inv_perm: torch.Tensor | None = None
        if use_batch_shuffle:
            assert batch_size is not None
            batch_perm = torch.randperm(batch_size, device=x_flat.device)
            inv_perm = torch.argsort(batch_perm)

        if self.router_fp32:
            with torch.amp.autocast(device_type=x_flat.device.type, enabled=False):
                x_route = x_flat.float()
                if self.training and self.router_jitter > 0.0:
                    noise = torch.empty_like(x_route).uniform_(
                        1.0 - self.router_jitter, 1.0 + self.router_jitter
                    )
                    x_route = x_route * noise
                logits = F.linear(x_route, self.classifier.weight.float())
                probs = F.softmax(logits, dim=-1)
        else:
            # True low-precision router (Paper Table 2 ablation): disable autocast's implicit
            # FP32 promotion on CUDA softmax so both linear and softmax actually run in low_dtype.
            dev_type = x_flat.device.type
            low_dtype = (
                torch.get_autocast_dtype(dev_type)
                if torch.is_autocast_enabled(dev_type)
                else x_flat.dtype
            )
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                x_route = x_flat.to(dtype=low_dtype)
                if self.training and self.router_jitter > 0.0:
                    noise = torch.empty_like(x_route).uniform_(
                        1.0 - self.router_jitter, 1.0 + self.router_jitter
                    )
                    x_route = x_route * noise
                logits = F.linear(x_route, self.classifier.weight.to(dtype=low_dtype))
                probs = F.softmax(logits, dim=-1, dtype=low_dtype)

        with torch.amp.autocast(device_type=x_flat.device.type, enabled=False):
            prob_dtype = probs.dtype
            if self.top_k == 1:
                gate_1, idx_1 = probs.max(dim=-1)
                mask_1 = F.one_hot(idx_1, num_classes=self.n_experts).to(torch.long)
                pos_1 = self._assign_positions(
                    mask_1, idx_1, batch_size=batch_size, batch_perm=batch_perm, inv_perm=inv_perm
                )

                expert_idx = idx_1.unsqueeze(1)
                pos = pos_1.unsqueeze(1)
                keep = pos < capacity
                gate_raw = gate_1.unsqueeze(1) * keep.to(prob_dtype)
            else:
                gate_1, idx_1 = probs.max(dim=-1)
                mask_1 = F.one_hot(idx_1, num_classes=self.n_experts).to(torch.long)
                probs_without_1 = probs.masked_fill(mask_1.bool(), -1.0)
                gate_2, idx_2 = probs_without_1.max(dim=-1)
                mask_2 = F.one_hot(idx_2, num_classes=self.n_experts).to(torch.long)

                denom = (gate_1 + gate_2).clamp_min(1e-9)
                g1 = gate_1 / denom
                g2 = gate_2 / denom

                # First-choice assignments precede all second-choice assignments so
                # second choices never displace first choices (GShard / lucidrains rule).
                if batch_perm is not None and inv_perm is not None and batch_size is not None:
                    seq_len = num_tokens // batch_size
                    m1_p = mask_1.view(batch_size, seq_len, self.n_experts)[batch_perm].reshape(
                        -1, self.n_experts
                    )
                    m2_p = mask_2.view(batch_size, seq_len, self.n_experts)[batch_perm].reshape(
                        -1, self.n_experts
                    )
                    i1_p = idx_1.view(batch_size, seq_len)[batch_perm].reshape(-1)
                    i2_p = idx_2.view(batch_size, seq_len)[batch_perm].reshape(-1)
                    pos_cat = (
                        cumsum_exclusive(torch.cat([m1_p, m2_p], dim=0), dim=0)
                        .gather(1, torch.cat([i1_p, i2_p], dim=0).unsqueeze(1))
                        .squeeze(1)
                    )
                    pos_1 = pos_cat[:num_tokens].view(batch_size, seq_len)[inv_perm].reshape(-1)
                    pos_2 = pos_cat[num_tokens:].view(batch_size, seq_len)[inv_perm].reshape(-1)
                else:
                    mask_cat = torch.cat([mask_1, mask_2], dim=0)
                    idx_cat = torch.cat([idx_1, idx_2], dim=0)
                    pos_cat = (
                        cumsum_exclusive(mask_cat, dim=0)
                        .gather(1, idx_cat.unsqueeze(1))
                        .squeeze(1)
                    )
                    pos_1 = pos_cat[:num_tokens]
                    pos_2 = pos_cat[num_tokens:]

                expert_idx = torch.stack([idx_1, idx_2], dim=1)
                pos = torch.stack([pos_1, pos_2], dim=1)
                keep = pos < capacity
                gate_raw = torch.stack([g1, g2], dim=1) * keep.to(prob_dtype)

            garbage_row = self.n_experts * capacity
            slot = torch.where(
                keep,
                expert_idx * capacity + pos,
                torch.full_like(pos, garbage_row),
            )

        gate = gate_raw.to(dtype=orig_dtype)
        return Routing(
            expert_idx=expert_idx,
            gate=gate,
            slot=slot,
            keep=keep,
            probs=probs,
            capacity=capacity,
            pos=pos,
        )
