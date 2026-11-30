from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from configs.config import ModelConfig, get_preset  # noqa: E402
from models.transformer import TransformerLM  # noqa: E402
from utils.metrics import estimate_model_stats  # noqa: E402


@pytest.mark.parametrize(
    ("run_id", "expected_params"),
    [
        ("R0", 806_272),
        ("R1", 1_985_920),
        ("R3", 1_201_024),
        ("R2", 1_988_992),
        ("R4", 3_564_928),
        ("R11", 1_988_992),
    ],
)
def test_parameter_counts_match_spec_exact(run_id: str, expected_params: int) -> None:
    cfg = get_preset(run_id).model
    model = TransformerLM(cfg)
    assert model.count_parameters() == expected_params
    assert estimate_model_stats(cfg).total_params == expected_params


@pytest.mark.parametrize(
    ("ffn_type", "moe_impl"),
    [("dense", "capacity"), ("switch", "capacity"), ("switch", "grouped")],
)
def test_causality_preserved_including_routing_overflow(ffn_type: str, moe_impl: str) -> None:
    torch.manual_seed(11)
    cfg = ModelConfig(
        vocab_size=65,
        seq_len=32,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        ffn_type=ffn_type,
        n_experts=4,
        top_k=1,
        capacity_factor=0.5,  # Guarantee token drops in switch mode
        drop_tokens=True,
        router_jitter=0.0,
        moe_impl=moe_impl,
    )
    model = TransformerLM(cfg)
    model.eval()

    x1 = torch.randint(0, cfg.vocab_size, (1, 32))
    x2 = x1.clone()
    x2[0, -1] = (x2[0, -1] + 1) % cfg.vocab_size

    with torch.no_grad():
        out1 = model(x1)
        out2 = model(x2)

    if ffn_type == "switch":
        assert any(s.drop_rate > 0.0 for s in out1.layer_stats)

    max_diff = float((out1.logits[:, :-1, :] - out2.logits[:, :-1, :]).abs().max().item())
    assert max_diff < 1e-5


def test_batch_shuffle_overflow_preserves_intra_sequence_causality() -> None:
    cfg = ModelConfig(
        vocab_size=65,
        seq_len=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        ffn_type="switch",
        n_experts=4,
        top_k=1,
        capacity_factor=0.5,
        drop_tokens=True,
        shuffle_batch_overflow=True,
        router_jitter=0.0,
        moe_impl="capacity",
    )
    torch.manual_seed(17)
    model = TransformerLM(cfg)
    model.train()  # Batch-dimension shuffle is active during training

    x1 = torch.randint(0, cfg.vocab_size, (4, 16))
    for target_seq in range(4):
        x2 = x1.clone()
        x2[target_seq, -1] = (x2[target_seq, -1] + 1) % cfg.vocab_size

        # Same seed ensures identical batch permutation pi; mutating token S-1 of target_seq
        # must never leak into positions 0..S-2 of target_seq.
        with torch.no_grad():
            torch.manual_seed(999)
            out1 = model(x1)
            torch.manual_seed(999)
            out2 = model(x2)

        assert any(s.drop_rate > 0.0 for s in out1.layer_stats)
        diff = float(
            (out1.logits[target_seq, :-1, :] - out2.logits[target_seq, :-1, :]).abs().max().item()
        )
        assert diff < 1e-5


@pytest.mark.parametrize("moe_impl", ["capacity", "grouped"])
def test_end_to_end_forward_backward_and_generate(moe_impl: str) -> None:
    torch.manual_seed(21)
    cfg = ModelConfig(
        vocab_size=65,
        seq_len=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        ffn_type="switch",
        n_experts=4,
        shuffle_batch_overflow=True,
        moe_impl=moe_impl,
    )
    model = TransformerLM(cfg)
    x = torch.randint(0, 65, (4, 16))
    y = torch.randint(0, 65, (4, 16))

    out = model(x, targets=y, aux_loss_coef=0.01)
    assert out.logits.shape == (4, 16, 65)
    assert out.ce_loss is not None and out.loss is not None
    assert len(out.layer_stats) == 2
    out.loss.backward()

    generated = model.generate(x[:1, :4], max_new_tokens=6, temperature=1.0, top_k=10)
    assert generated.shape == (1, 10)
    # Verify drop_tokens was restored after generation
    assert all(layer.router.drop_tokens for layer in model.switch_layers())
