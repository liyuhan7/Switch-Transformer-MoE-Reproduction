from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from configs.config import ModelConfig  # noqa: E402
from evaluate import load_model_from_checkpoint  # noqa: E402
from models.transformer import TransformerLM  # noqa: E402
from utils.amp import resolve_amp_runtime, unwrap_model  # noqa: E402


def test_resolve_amp_runtime_cpu_and_mocked_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    cpu = torch.device("cpu")
    rt_cpu = resolve_amp_runtime(cpu, amp_dtype="auto", use_amp=True)
    assert not rt_cpu.enabled
    assert rt_cpu.dtype_name == "fp32"
    assert not rt_cpu.use_grad_scaler

    cuda_dev = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    rt_l4 = resolve_amp_runtime(cuda_dev, amp_dtype="auto", use_amp=True, allow_tf32=False)
    assert rt_l4.enabled
    assert rt_l4.dtype_name == "bf16"
    assert rt_l4.torch_dtype == torch.bfloat16
    assert not rt_l4.use_grad_scaler

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    rt_t4 = resolve_amp_runtime(cuda_dev, amp_dtype="auto", use_amp=True, allow_tf32=False)
    assert rt_t4.enabled
    assert rt_t4.dtype_name == "fp16"
    assert rt_t4.torch_dtype == torch.float16
    assert rt_t4.use_grad_scaler

    rt_fp32 = resolve_amp_runtime(cuda_dev, amp_dtype="fp32", use_amp=True, allow_tf32=False)
    assert not rt_fp32.enabled
    assert rt_fp32.dtype_name == "fp32"


def test_unwrap_model_and_compiled_checkpoint_loading(tmp_path: Path) -> None:
    cfg = ModelConfig(
        vocab_size=65,
        seq_len=16,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        ffn_type="switch",
        n_experts=2,
        moe_impl="grouped",
        shuffle_batch_overflow=True,
        router_fp32=False,
    )
    model = TransformerLM(cfg)

    class _DummyCompiled:
        def __init__(self, orig: TransformerLM) -> None:
            self._orig_mod = orig

    assert unwrap_model(_DummyCompiled(model)) is model
    assert unwrap_model(model) is model

    # Simulate a checkpoint saved with `_orig_mod.` prefix and confirm loader strips it cleanly
    prefixed_sd = {f"_orig_mod.{k}": v for k, v in model.state_dict().items()}
    ckpt_path = tmp_path / "compiled_best.pt"
    torch.save(
        {
            "run_id": "R14",
            "model_config": cfg.to_dict(),
            "model_state_dict": prefixed_sd,
        },
        ckpt_path,
    )
    loaded, _ = load_model_from_checkpoint(ckpt_path, torch.device("cpu"))
    assert loaded.cfg == cfg
    for k, v in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v)
