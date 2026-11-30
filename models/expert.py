from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ContiguousGrad(torch.autograd.Function):
    """Ensure gradients flowing back into native `grouped_mm` are contiguous.

    Some scalar reductions (e.g. `out.sum().backward()`) produce expanded stride-(0, 0)
    grad_output tensors which native `grouped_mm` kernels reject.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output.contiguous()


class _FallbackGroupedMM(torch.autograd.Function):
    """Contiguous-slice grouped GEMM fallback for GPUs without SM80+ grouped_mm (e.g. T4 sm_75).

    Performs a single `offs.tolist()` host sync on forward and reuses the offsets on backward,
    executing zero-padding contiguous `torch.mm` slices with no empty-slot compute.
    """

    @staticmethod
    def forward(
        ctx,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        offs_list = offs.tolist()
        out = mat_a.new_empty(mat_a.shape[0], mat_b.shape[2])
        start = 0
        for i, end in enumerate(offs_list):
            if end > start:
                torch.mm(mat_a[start:end], mat_b[i], out=out[start:end])
            start = end
        ctx.save_for_backward(mat_a, mat_b)
        ctx.offs_list = offs_list
        return out

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        mat_a, mat_b = ctx.saved_tensors
        offs_list: list[int] = ctx.offs_list
        grad_out = grad_output.contiguous()

        grad_a = mat_a.new_zeros(mat_a.shape) if ctx.needs_input_grad[0] else None
        grad_b = mat_b.new_zeros(mat_b.shape) if ctx.needs_input_grad[1] else None

        start = 0
        for i, end in enumerate(offs_list):
            if end > start:
                go_slice = grad_out[start:end]
                if grad_a is not None:
                    torch.mm(go_slice, mat_b[i].transpose(0, 1), out=grad_a[start:end])
                if grad_b is not None:
                    torch.mm(mat_a[start:end].transpose(0, 1), go_slice, out=grad_b[i])
            start = end
        return grad_a, grad_b, None


def can_use_native_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor) -> bool:
    """Return True when PyTorch native `F.grouped_mm` / `torch._grouped_mm` is supported."""
    if not (hasattr(F, "grouped_mm") or hasattr(torch, "_grouped_mm")):
        return False
    if mat_a.device.type == "cuda":
        # Native CUDA grouped_mm requires SM80+ (Ampere+); Tesla T4 is SM75 and uses fallback.
        if torch.cuda.get_device_capability(mat_a.device) < (8, 0):
            return False
        return mat_a.dtype in (torch.float16, torch.bfloat16)
    if mat_a.device.type == "cpu":
        if mat_a.dtype not in (torch.float32, torch.bfloat16):
            return False
        return (mat_a.data_ptr() % 16 == 0) and (mat_b.data_ptr() % 16 == 0)
    return False


def grouped_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor,
    *,
    force_fallback: bool = False,
) -> torch.Tensor:
    """Variable-length grouped GEMM: multiply contiguous expert segments `mat_a [M, K]` by `mat_b [N, K, O]`.

    Uses native `F.grouped_mm` when supported by the hardware and dtype, and seamlessly falls
    back to contiguous-slice grouped `torch.mm` on SM75 GPUs (such as Colab Tesla T4).
    """
    dev_type = mat_a.device.type
    if torch.is_autocast_enabled(dev_type):
        compute_dtype = torch.get_autocast_dtype(dev_type)
    else:
        compute_dtype = mat_a.dtype

    a = mat_a.to(dtype=compute_dtype).contiguous()
    b = mat_b.to(dtype=compute_dtype).contiguous()
    offs_i32 = offs.to(device=a.device, dtype=torch.int32)

    if not force_fallback and can_use_native_grouped_mm(a, b):
        fn = F.grouped_mm if hasattr(F, "grouped_mm") else torch._grouped_mm
        out = fn(a, b, offs=offs_i32)
        return _ContiguousGrad.apply(out)

    return _FallbackGroupedMM.apply(a, b, offs_i32)


class BatchedExperts(nn.Module):
    """N bias-free two-layer ReLU experts stored as stacked 3D parameter tensors.

    Supports three mathematically equivalent execution paths sharing identical parameters:
      - `forward`: fixed-capacity batched matrix multiplication (`[N, C, D]`)
      - `forward_grouped`: variable-length sorted grouped GEMM (`[M, D]`, zero empty-slot padding)
      - `forward_expert`: single-expert execution (`[n_tokens, D]`) for the loop baseline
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
        """Apply all experts in parallel on padded slots. Input/output shape: [N, C, D]."""
        h = torch.bmm(z, self.w1)
        h = self.dropout(F.relu(h))
        return torch.bmm(h, self.w2)

    def forward_grouped(
        self,
        sorted_x: torch.Tensor,
        offs: torch.Tensor,
        *,
        force_fallback: bool = False,
    ) -> torch.Tensor:
        """Apply experts to contiguous expert-sorted tokens `[M, D]` without empty-slot padding."""
        h = grouped_mm(sorted_x, self.w1, offs, force_fallback=force_fallback)
        h = self.dropout(F.relu(h))
        return grouped_mm(h, self.w2, offs, force_fallback=force_fallback)

    def forward_expert(self, expert_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Apply a single expert to input of shape [n_tokens, D]."""
        h = x @ self.w1[expert_idx]
        h = self.dropout(F.relu(h))
        return h @ self.w2[expert_idx]
