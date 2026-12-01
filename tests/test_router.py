from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from models.router import Router  # noqa: E402


def test_router_selective_precision_under_autocast() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if device.type == "cuda"
        else torch.bfloat16
    )

    router_fp32 = Router(
        d_model=32, n_experts=4, capacity_factor=1.2, router_jitter=0.0, router_fp32=True
    ).to(device)
    router_low = Router(
        d_model=32, n_experts=4, capacity_factor=1.2, router_jitter=0.0, router_fp32=False
    ).to(device)
    x = torch.randn(64, 32, device=device, dtype=amp_dtype)

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
        r_fp32 = router_fp32(x)
        r_low = router_low(x)

    assert r_fp32.probs.dtype == torch.float32
    assert r_fp32.gate.dtype == amp_dtype
    assert torch.allclose(r_fp32.probs.sum(dim=-1), torch.ones(64, device=device), atol=1e-5)
    assert r_low.probs.dtype == amp_dtype
    assert r_low.gate.dtype == amp_dtype


def test_router_jitter_train_vs_eval() -> None:
    torch.manual_seed(1)
    router = Router(d_model=16, n_experts=4, router_jitter=0.05)
    x = torch.randn(32, 16)

    router.train()
    r1 = router(x)
    r2 = router(x)
    assert not torch.allclose(r1.probs, r2.probs)

    router.eval()
    r3 = router(x)
    r4 = router(x)
    assert torch.equal(r3.probs, r4.probs)


def test_router_first_come_positions_and_capacity() -> None:
    router = Router(d_model=4, n_experts=4, capacity_factor=0.5, drop_tokens=True, router_jitter=0.0)
    router.eval()
    # Identity classifier makes argmax(x) select the exact target expert
    with torch.no_grad():
        router.classifier.weight.copy_(torch.eye(4))

    # 8 tokens: counts per expert = [4, 2, 1, 1]; capacity = ceil(8 * 0.5 / 4) = 1
    targets = torch.tensor([0, 1, 0, 2, 0, 1, 0, 3])
    x = torch.nn.functional.one_hot(targets, num_classes=4).float() * 10.0

    routing = router(x)
    assert routing.capacity == 1
    assert routing.expert_idx.squeeze(1).tolist() == targets.tolist()
    assert routing.pos.squeeze(1).tolist() == [0, 0, 1, 0, 2, 1, 3, 0]
    assert routing.keep.squeeze(1).tolist() == [True, True, False, True, False, False, False, True]

    counts = [4, 2, 1, 1]
    expected_dropped = sum(max(0, c - routing.capacity) for c in counts)
    actual_dropped = int((~routing.keep).sum().item())
    assert actual_dropped == expected_dropped == 4

    # Disabling drop_tokens keeps every token
    router.drop_tokens = False
    routing_no_drop = router(x)
    assert bool(routing_no_drop.keep.all().item())


def test_batch_shuffle_overflow_eliminates_trailing_bias_and_preserves_order() -> None:
    torch.manual_seed(0)
    bsz, seq_len, n_experts = 8, 4, 4
    router = Router(
        d_model=4,
        n_experts=n_experts,
        capacity_factor=0.5,  # C = ceil(32 * 0.5 / 4) = 4 -> exactly 1 sequence fits
        drop_tokens=True,
        shuffle_batch_overflow=True,
        router_jitter=0.0,
    )
    with torch.no_grad():
        router.classifier.weight.zero_()
        router.classifier.weight[0, 0] = 10.0  # Every token routes to expert 0

    x = torch.zeros(bsz * seq_len, 4)
    x[:, 0] = 1.0

    # Eval mode must remain deterministic (no batch shuffle)
    router.eval()
    r_eval1 = router(x, batch_size=bsz)
    r_eval2 = router(x, batch_size=bsz)
    assert torch.equal(r_eval1.pos, r_eval2.pos)
    keep_eval = r_eval1.keep.view(bsz, seq_len)
    assert bool(keep_eval[0].all().item()) and not bool(keep_eval[1:].any().item())

    # Train mode shuffles batch order only: every sequence preserves intra-sequence 0..S-1 order
    router.train()
    kept_counts = torch.zeros(bsz, dtype=torch.long)
    for _ in range(160):
        r = router(x, batch_size=bsz)
        pos_2d = r.pos.view(bsz, seq_len)
        # Within every sequence, slot indices must strictly increase by 1 across positions 0..S-1
        diffs = pos_2d[:, 1:] - pos_2d[:, :-1]
        assert torch.all(diffs == 1)
        kept_counts += r.keep.view(bsz, seq_len).all(dim=1).long()

    # Every batch index gets kept (no starvation of trailing batch elements)
    assert int(kept_counts.min().item()) > 0
    assert int(kept_counts.sum().item()) == 160


def test_batch_shuffle_overflow_top2_preserves_first_choice_priority() -> None:
    torch.manual_seed(7)
    bsz, seq_len = 6, 8
    router = Router(
        d_model=8,
        n_experts=4,
        top_k=2,
        capacity_factor=1.0,
        drop_tokens=True,
        shuffle_batch_overflow=True,
        router_jitter=0.0,
    )
    router.train()
    x = torch.randn(bsz * seq_len, 8)
    routing = router(x, batch_size=bsz)

    for expert_id in range(4):
        p1 = routing.pos[:, 0][routing.expert_idx[:, 0] == expert_id]
        p2 = routing.pos[:, 1][routing.expert_idx[:, 1] == expert_id]
        if p1.numel() > 0 and p2.numel() > 0:
            assert int(p2.min().item()) > int(p1.max().item())

