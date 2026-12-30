from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")

from configs.config import ModelConfig  # noqa: E402
from models.switch_ffn import SwitchFeedForward  # noqa: E402
from models.transformer import TransformerBlock  # noqa: E402
from tests.reference_dispatch import reference_dispatch_forward  # noqa: E402


@pytest.mark.parametrize("top_k", [1, 2])
def test_three_execution_modes_are_numerically_equivalent(top_k: int) -> None:
    torch.manual_seed(42)
    bsz, seq_len, d_model, d_ff, n_experts = 4, 8, 16, 32, 4
    cf = 0.6  # Force token dropping so overflow paths are exercised

    base = SwitchFeedForward(
        d_model=d_model,
        d_ff=d_ff,
        n_experts=n_experts,
        top_k=top_k,
        capacity_factor=cf,
        drop_tokens=True,
        router_jitter=0.0,
        dropout=0.0,
        moe_impl="capacity",
    )
    with torch.no_grad():
        torch.nn.init.normal_(base.experts.w1, std=0.2)
        torch.nn.init.normal_(base.experts.w2, std=0.2)
        torch.nn.init.normal_(base.router.classifier.weight, std=0.5)

    loop_mod = copy.deepcopy(base)
    loop_mod.moe_impl = "loop"
    grouped_mod = copy.deepcopy(base)
    grouped_mod.moe_impl = "grouped"
    grouped_fb_mod = copy.deepcopy(base)
    grouped_fb_mod.moe_impl = "grouped"
    ref_mod = copy.deepcopy(base)

    x_cap = torch.randn(bsz, seq_len, d_model, requires_grad=True)
    x_loop = x_cap.detach().clone().requires_grad_(True)
    x_grp = x_cap.detach().clone().requires_grad_(True)
    x_grp_fb = x_cap.detach().clone().requires_grad_(True)
    x_ref = x_cap.detach().clone().requires_grad_(True)
    grad_out = torch.randn(bsz, seq_len, d_model)

    y_cap, stats_cap = base(x_cap)
    y_loop, stats_loop = loop_mod(x_loop)
    y_grp, stats_grp = grouped_mod(x_grp)
    assert stats_cap.drop_rate > 0.0
    assert stats_cap.drop_rate == pytest.approx(stats_loop.drop_rate)
    assert stats_cap.drop_rate == pytest.approx(stats_grp.drop_rate)
    assert stats_grp.slot_utilization == pytest.approx(1.0)

    # Exercise explicit fallback path (_FallbackGroupedMM used on SM75 GPUs like T4)
    routing_fb = grouped_fb_mod.router(x_grp_fb.reshape(-1, d_model), batch_size=bsz)
    y_grp_fb = grouped_fb_mod._execute_grouped(
        x_grp_fb.reshape(-1, d_model), routing_fb, force_fallback=True
    ).view(bsz, seq_len, d_model)

    routing_ref = ref_mod.router(x_ref.reshape(-1, d_model))
    y_ref = reference_dispatch_forward(
        x_ref.reshape(-1, d_model), routing_ref, ref_mod.experts
    ).view(bsz, seq_len, d_model)

    for y_other in (y_loop, y_grp, y_grp_fb, y_ref):
        assert torch.allclose(y_cap, y_other, atol=1e-5)

    (y_cap * grad_out).sum().backward()
    (y_loop * grad_out).sum().backward()
    (y_grp * grad_out).sum().backward()
    (y_grp_fb * grad_out).sum().backward()
    (y_ref * grad_out).sum().backward()

    assert base.router.classifier.weight.grad is not None
    assert float(base.router.classifier.weight.grad.abs().max()) > 0.0

    for grads in [
        (x_cap.grad, x_loop.grad, x_grp.grad, x_grp_fb.grad, x_ref.grad),
        (
            base.experts.w1.grad,
            loop_mod.experts.w1.grad,
            grouped_mod.experts.w1.grad,
            grouped_fb_mod.experts.w1.grad,
            ref_mod.experts.w1.grad,
        ),
        (
            base.experts.w2.grad,
            loop_mod.experts.w2.grad,
            grouped_mod.experts.w2.grad,
            grouped_fb_mod.experts.w2.grad,
            ref_mod.experts.w2.grad,
        ),
        (
            base.router.classifier.weight.grad,
            loop_mod.router.classifier.weight.grad,
            grouped_mod.router.classifier.weight.grad,
            grouped_fb_mod.router.classifier.weight.grad,
            ref_mod.router.classifier.weight.grad,
        ),
    ]:
        assert all(g is not None for g in grads)
        ref_g = grads[0]
        for other_g in grads[1:]:
            assert torch.allclose(ref_g, other_g, atol=1e-5)


@pytest.mark.parametrize("drop_tokens, expected_kept", [(False, 8), (True, 2)])
def test_grouped_top1_eval_respects_token_dropping(
    drop_tokens: bool, expected_kept: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    ffn = SwitchFeedForward(
        d_model=8,
        d_ff=16,
        n_experts=2,
        top_k=1,
        capacity_factor=0.5,
        drop_tokens=drop_tokens,
        router_jitter=0.0,
        dropout=0.0,
        moe_impl="grouped",
    ).eval()
    x = torch.linspace(0.1, 1.0, 64).reshape(2, 4, 8)
    with torch.no_grad():
        # Every token selects expert 0, so enabling dropping forces overflow.
        ffn.router.classifier.weight.zero_()
        ffn.router.classifier.weight[0].fill_(1.0)
        ffn.experts.w1.fill_(0.25)
        ffn.experts.w2.fill_(0.25)

    forward_grouped = ffn.experts.forward_grouped
    expert_inputs = []

    def record_expert_inputs(sorted_x, offsets, *, force_fallback=False):
        expert_inputs.append((sorted_x.shape[0], offsets.tolist()))
        return forward_grouped(sorted_x, offsets, force_fallback=force_fallback)

    monkeypatch.setattr(ffn.experts, "forward_grouped", record_expert_inputs)

    with torch.inference_mode():
        actual, stats = ffn(x)
        x_flat = x.flatten(0, 1)
        routing = ffn.router(x_flat, batch_size=x.shape[0])
        expected = reference_dispatch_forward(x_flat, routing, ffn.experts)

    actual = actual.flatten(0, 1)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    # Inspect dispatch as well as output. A masked gate could hide extra expert work.
    assert expert_inputs == [(expected_kept, [expected_kept, expected_kept])]
    assert stats.drop_rate == pytest.approx((len(actual) - expected_kept) / len(actual))
    assert torch.all(actual[:expected_kept] > 0)
    assert torch.count_nonzero(actual[expected_kept:]).item() == 0


@pytest.mark.parametrize("moe_impl", ["capacity", "grouped"])
def test_overflow_zero_output_and_residual_passthrough(moe_impl: str) -> None:
    torch.manual_seed(7)
    cfg = ModelConfig(
        d_model=16,
        n_heads=4,
        d_ff=32,
        n_layers=1,
        dropout=0.0,
        ffn_type="switch",
        n_experts=4,
        top_k=1,
        capacity_factor=0.5,
        drop_tokens=True,
        router_jitter=0.0,
        moe_impl=moe_impl,
    )
    block = TransformerBlock(cfg)
    block.eval()
    ffn = block.ffn
    assert isinstance(ffn, SwitchFeedForward)

    with torch.no_grad():
        torch.nn.init.normal_(ffn.experts.w1, std=0.2)
        torch.nn.init.normal_(ffn.experts.w2, std=0.2)
        # Force every token to select expert 0 by aligning classifier row 0 with +1
        ffn.router.classifier.weight.zero_()
        ffn.router.classifier.weight[0] = 10.0

    bsz, seq_len = 2, 8
    total_tokens = bsz * seq_len  # 16; capacity = ceil(16 * 0.5 / 4) = 2
    x_pos = torch.ones(bsz, seq_len, cfg.d_model)
    y_ffn, stats = ffn(x_pos)

    expected_capacity = 2
    expected_dropped = total_tokens - expected_capacity
    assert stats.drop_rate == pytest.approx(expected_dropped / total_tokens)
    # First 2 tokens are kept, remaining 14 tokens are dropped and must output exact zeros
    y_flat = y_ffn.reshape(total_tokens, cfg.d_model)
    assert torch.allclose(y_flat[expected_capacity:], torch.zeros_like(y_flat[expected_capacity:]))

    # Through the full block (with dropout=0), dropped tokens pass unchanged past the FFN sublayer
    with torch.no_grad():
        # Zero attention output projection so x entering FFN sublayer equals input x_in
        block.attn.out_proj.weight.zero_()
        # Make ln2(x_in) positively aligned with expert 0
        x_in = torch.randn(bsz, seq_len, cfg.d_model)
        ffn.router.classifier.weight.zero_()
        # Give expert 0 a large constant-sign projection via first feature after LN
        x_in[..., 0] = 5.0
        ffn.router.classifier.weight[0, 0] = 20.0
        block_out, _ = block(x_in)

    out_flat = block_out.reshape(total_tokens, cfg.d_model)
    in_flat = x_in.reshape(total_tokens, cfg.d_model)
    assert torch.allclose(out_flat[expected_capacity:], in_flat[expected_capacity:], atol=1e-6)


def test_top2_first_choice_priority_and_gate_normalization() -> None:
    torch.manual_seed(99)
    ffn = SwitchFeedForward(
        d_model=16,
        d_ff=32,
        n_experts=4,
        top_k=2,
        capacity_factor=1.2,
        drop_tokens=True,
        router_jitter=0.0,
        dropout=0.0,
    )
    ffn.eval()
    x_flat = torch.randn(64, 16)
    routing = ffn.router(x_flat)

    assert routing.expert_idx.shape == (64, 2)
    assert torch.all(routing.expert_idx[:, 0] != routing.expert_idx[:, 1])

    for expert_id in range(4):
        p1 = routing.pos[:, 0][routing.expert_idx[:, 0] == expert_id]
        p2 = routing.pos[:, 1][routing.expert_idx[:, 1] == expert_id]
        if p1.numel() > 0 and p2.numel() > 0:
            assert int(p2.min().item()) > int(p1.max().item())

    both_kept = routing.keep[:, 0] & routing.keep[:, 1]
    assert both_kept.any()
    gate_sums = routing.gate[both_kept].sum(dim=-1)
    assert torch.allclose(gate_sums, torch.ones_like(gate_sums), atol=1e-5)


def test_router_jitter_does_not_corrupt_expert_input() -> None:
    torch.manual_seed(123)
    ffn = SwitchFeedForward(
        d_model=8,
        d_ff=16,
        n_experts=2,
        capacity_factor=2.0,
        drop_tokens=True,
        router_jitter=0.2,
        dropout=0.0,
    )
    with torch.no_grad():
        torch.nn.init.normal_(ffn.experts.w1, std=0.2)
        torch.nn.init.normal_(ffn.experts.w2, std=0.2)
        # Force deterministic selection of expert 0 with probability ~1.0 despite jitter
        ffn.router.classifier.weight.zero_()
        ffn.router.classifier.weight[0, 0] = 100.0

    x = torch.randn(2, 4, 8)
    x[..., 0] = 5.0
    ffn.train()
    y1, _ = ffn(x)
    y2, _ = ffn(x)
    assert torch.allclose(y1, y2, atol=1e-6)


@pytest.mark.parametrize("force_fallback", [False, True])
def test_grouped_mm_scalar_sum_backward_and_empty_experts(force_fallback: bool) -> None:
    from models.expert import grouped_mm

    torch.manual_seed(55)
    # Expert 1 and Expert 3 receive zero tokens (empty groups)
    a = torch.randn(10, 16, requires_grad=True)
    b = torch.randn(4, 16, 32, requires_grad=True)
    offs = torch.tensor([4, 4, 10, 10], dtype=torch.int32)

    out = grouped_mm(a, b, offs, force_fallback=force_fallback)
    assert out.shape == (10, 32)
    # Scalar .sum().backward() produces stride-(0, 0) grad_output; must succeed cleanly
    out.sum().backward()
    assert a.grad is not None and b.grad is not None
    assert torch.allclose(b.grad[1], torch.zeros_like(b.grad[1]))
    assert torch.allclose(b.grad[3], torch.zeros_like(b.grad[3]))
    assert float(b.grad[0].abs().max()) > 0.0
    assert float(b.grad[2].abs().max()) > 0.0

