from __future__ import annotations

import torch
import torch.nn.functional as F

from models.expert import BatchedExperts
from models.router import Routing


def reference_dispatch_forward(
    x_flat: torch.Tensor,
    routing: Routing,
    experts: BatchedExperts,
) -> torch.Tensor:
    """Reference Switch Transformer dense dispatch/combine einsum (Paper App. F, Fig. 15-16).

    Used solely in unit tests to prove exact numerical equivalence with the
    capacity-buffer (`capacity`) and per-expert loop (`loop`) implementations.
    """
    n_experts = experts.n_experts
    capacity = routing.capacity
    num_tokens, top_k = routing.expert_idx.shape

    dispatch = x_flat.new_zeros(num_tokens, n_experts, capacity)
    combine = x_flat.new_zeros(num_tokens, n_experts, capacity)

    for m in range(top_k):
        keep_m = routing.keep[:, m].to(dtype=x_flat.dtype)
        safe_pos = routing.pos[:, m].clamp(max=capacity - 1)
        exp_oh = F.one_hot(routing.expert_idx[:, m], num_classes=n_experts).to(dtype=x_flat.dtype)
        pos_oh = F.one_hot(safe_pos, num_classes=capacity).to(dtype=x_flat.dtype)

        disp_m = keep_m[:, None, None] * exp_oh[:, :, None] * pos_oh[:, None, :]
        comb_m = routing.gate[:, m][:, None, None] * disp_m
        dispatch = dispatch + disp_m
        combine = combine + comb_m

    expert_inputs = torch.einsum("td,tec->ecd", x_flat, dispatch)
    expert_outputs = experts(expert_inputs)
    return torch.einsum("ecd,tec->td", expert_outputs, combine)
