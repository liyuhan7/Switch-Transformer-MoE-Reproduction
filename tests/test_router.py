from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from models.router import Router  # noqa: E402


def test_router_selective_precision_under_autocast() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16

    router = Router(d_model=32, n_experts=4, capacity_factor=1.2, router_jitter=0.0).to(device)
    x = torch.randn(64, 32, device=device, dtype=amp_dtype)

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
        routing = router(x)

    assert routing.probs.dtype == torch.float32
    assert routing.gate.dtype == amp_dtype
    assert torch.allclose(routing.probs.sum(dim=-1), torch.ones(64, device=device), atol=1e-5)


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
