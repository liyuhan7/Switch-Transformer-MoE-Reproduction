from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Literal

AmpDtypeName = Literal["auto", "bf16", "fp16", "fp32"]


@dataclass(frozen=True)
class AmpRuntime:
    enabled: bool
    dtype_name: str
    torch_dtype: Any
    use_grad_scaler: bool
    tf32_enabled: bool


def resolve_amp_runtime(
    device: Any,
    amp_dtype: AmpDtypeName = "auto",
    use_amp: bool = True,
    allow_tf32: bool = True,
) -> AmpRuntime:
    """Resolve AMP dtype, GradScaler need, and TF32 settings for the active device.

    On Ada/Ampere+ GPUs (e.g., NVIDIA L4 sm_89), `auto` selects native bfloat16 without
    GradScaler (matching Switch Transformer Sec. 2.4). On Turing GPUs (e.g., T4 sm_75),
    `auto` selects float16 with GradScaler.
    """
    import torch

    tf32_active = False
    if device.type == "cuda" and allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        tf32_active = True

    if (not use_amp) or device.type != "cuda" or amp_dtype == "fp32":
        return AmpRuntime(
            enabled=False,
            dtype_name="fp32",
            torch_dtype=torch.float32,
            use_grad_scaler=False,
            tf32_enabled=tf32_active,
        )

    if amp_dtype == "auto":
        if torch.cuda.is_bf16_supported():
            chosen = "bf16"
        else:
            chosen = "fp16"
    else:
        chosen = amp_dtype

    if chosen == "bf16":
        return AmpRuntime(
            enabled=True,
            dtype_name="bf16",
            torch_dtype=torch.bfloat16,
            use_grad_scaler=False,
            tf32_enabled=tf32_active,
        )
    return AmpRuntime(
        enabled=True,
        dtype_name="fp16",
        torch_dtype=torch.float16,
        use_grad_scaler=True,
        tf32_enabled=tf32_active,
    )


def unwrap_model(model: Any) -> Any:
    """Return the underlying nn.Module if wrapped by `torch.compile`."""
    return getattr(model, "_orig_mod", model)


def build_adamw(
    param_groups: list[dict[str, Any]],
    lr: float,
    betas: tuple[float, float],
    device: Any,
    prefer_fused: bool = True,
) -> Any:
    """Create AdamW using `fused=True` on CUDA when supported by PyTorch."""
    import torch

    kwargs: dict[str, Any] = {"lr": lr, "betas": betas}
    if prefer_fused and device.type == "cuda":
        sig = inspect.signature(torch.optim.AdamW)
        if "fused" in sig.parameters:
            kwargs["fused"] = True
    return torch.optim.AdamW(param_groups, **kwargs)
