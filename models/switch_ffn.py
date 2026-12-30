from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.load_balance import load_balancing_loss

from .expert import BatchedExperts
from .router import Router, Routing


@dataclass
class SwitchStats:
    aux_loss: torch.Tensor       # scalar float32
    expert_counts: torch.Tensor  # [N] float32, pre-truncation Top-1 counts
    kept_counts: torch.Tensor    # [N] float32, post-truncation kept assignment counts
    drop_rate: float
    slot_utilization: float


class SwitchFeedForward(nn.Module):
    """Switch Transformer sparse FFN supporting `capacity`, `grouped`, and `loop` execution."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_experts: int = 4,
        top_k: int = 1,
        capacity_factor: float = 1.2,
        eval_capacity_factor: float | None = None,
        drop_tokens: bool = True,
        shuffle_batch_overflow: bool = False,
        router_jitter: float = 0.01,
        router_fp32: bool = True,
        dropout: float = 0.1,
        moe_impl: Literal["capacity", "loop", "grouped"] = "capacity",
    ) -> None:
        super().__init__()
        if moe_impl not in ("capacity", "loop", "grouped"):
            raise ValueError(f"Unsupported moe_impl: {moe_impl!r}")
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_experts = n_experts
        self.top_k = top_k
        self.moe_impl = moe_impl

        self.router = Router(
            d_model=d_model,
            n_experts=n_experts,
            top_k=top_k,
            capacity_factor=capacity_factor,
            eval_capacity_factor=eval_capacity_factor,
            drop_tokens=drop_tokens,
            shuffle_batch_overflow=shuffle_batch_overflow,
            router_jitter=router_jitter,
            router_fp32=router_fp32,
        )
        self.experts = BatchedExperts(
            n_experts=n_experts,
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
        )

    def _execute_capacity(self, x_flat: torch.Tensor, routing: Routing) -> torch.Tensor:
        num_tokens, dim = x_flat.shape
        top_k = routing.slot.shape[1]
        nc = self.n_experts * routing.capacity

        x_expanded = x_flat.unsqueeze(1).expand(num_tokens, top_k, dim).reshape(num_tokens * top_k, dim)
        slots_flat = routing.slot.reshape(-1)
        buf = x_flat.new_zeros(nc + 1, dim).index_add(0, slots_flat, x_expanded)

        expert_inputs = buf[:nc].view(self.n_experts, routing.capacity, dim)
        expert_outputs = self.experts(expert_inputs)

        out_buf = torch.cat(
            [expert_outputs.reshape(nc, dim), x_flat.new_zeros(1, dim)],
            dim=0,
        )
        gathered = out_buf[routing.slot]  # [T, k, D]
        return (gathered * routing.gate.unsqueeze(-1)).sum(dim=1)

    def _execute_grouped(
        self,
        x_flat: torch.Tensor,
        routing: Routing,
        *,
        force_fallback: bool = False,
    ) -> torch.Tensor:
        """Sort kept assignments by expert id and run variable-length grouped GEMM (no empty slots)."""
        num_tokens, _ = x_flat.shape
        top_k = routing.expert_idx.shape[1]

        tok_ids = (
            torch.arange(num_tokens, device=x_flat.device)
            .unsqueeze(1)
            .expand(num_tokens, top_k)
            .reshape(-1)
        )
        kept_tok_ids = tok_ids
        kept_experts = routing.expert_idx.reshape(-1)
        kept_gates = routing.gate.reshape(-1)
        # During Top-1 generation without dropping, Router keeps every assignment.
        if self.training or top_k != 1 or self.router.drop_tokens:
            keep_flat = routing.keep.reshape(-1)
            kept_tok_ids = tok_ids[keep_flat]
            kept_experts = kept_experts[keep_flat]
            kept_gates = kept_gates[keep_flat]
        if kept_tok_ids.numel() == 0:
            return x_flat.new_zeros(x_flat.shape)

        order = torch.argsort(kept_experts, stable=False)
        sorted_tok_ids = kept_tok_ids[order]
        sorted_experts = kept_experts[order]
        sorted_gates = kept_gates[order]

        counts = torch.bincount(sorted_experts, minlength=self.n_experts)
        offs = counts.cumsum(dim=0).to(torch.int32)

        sorted_x = x_flat.index_select(0, sorted_tok_ids)
        sorted_out = self.experts.forward_grouped(
            sorted_x, offs, force_fallback=force_fallback
        )
        weighted = sorted_out * sorted_gates.unsqueeze(-1)
        return x_flat.new_zeros(x_flat.shape).index_add(
            0, sorted_tok_ids, weighted.to(x_flat.dtype)
        )

    def _execute_loop(self, x_flat: torch.Tensor, routing: Routing) -> torch.Tensor:
        y_flat = x_flat.new_zeros(x_flat.shape)
        for expert_idx in range(self.n_experts):
            tok_idx, k_idx = torch.where(routing.keep & (routing.expert_idx == expert_idx))
            if tok_idx.numel() == 0:
                continue
            expert_out = self.experts.forward_expert(expert_idx, x_flat[tok_idx])
            weighted = expert_out * routing.gate[tok_idx, k_idx].unsqueeze(-1)
            y_flat = y_flat.index_add(0, tok_idx, weighted.to(y_flat.dtype))
        return y_flat

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, SwitchStats]:
        bsz, seq_len, dim = x.shape
        x_flat = x.reshape(-1, dim)
        routing = self.router(x_flat, batch_size=bsz)

        aux_loss = load_balancing_loss(routing.probs, routing.expert_idx[:, 0])

        if self.moe_impl == "capacity":
            y_flat = self._execute_capacity(x_flat, routing)
        elif self.moe_impl == "grouped":
            y_flat = self._execute_grouped(x_flat, routing)
        else:
            y_flat = self._execute_loop(x_flat, routing)

        with torch.no_grad():
            top1_one_hot = F.one_hot(routing.expert_idx[:, 0], num_classes=self.n_experts)
            expert_counts = top1_one_hot.sum(dim=0).to(torch.float32)

            kept_one_hot = F.one_hot(routing.expert_idx, num_classes=self.n_experts)
            kept_counts = (kept_one_hot * routing.keep.unsqueeze(-1)).sum(dim=(0, 1)).to(torch.float32)

            total_assignments = routing.keep.numel()
            kept_total = int(routing.keep.sum().item())
            dropped_total = total_assignments - kept_total
            drop_rate = dropped_total / total_assignments if total_assignments > 0 else 0.0
            if self.moe_impl == "grouped":
                # Grouped GEMM computes strictly over kept tokens with zero empty-slot padding.
                slot_utilization = 1.0 if kept_total > 0 else 0.0
            else:
                total_slots = self.n_experts * routing.capacity
                slot_utilization = kept_total / total_slots if total_slots > 0 else 0.0

        stats = SwitchStats(
            aux_loss=aux_loss,
            expert_counts=expert_counts,
            kept_counts=kept_counts,
            drop_rate=drop_rate,
            slot_utilization=slot_utilization,
        )
        return y_flat.view(bsz, seq_len, dim), stats
