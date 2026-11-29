from __future__ import annotations

import math

import pytest

from losses.load_balance import load_balancing_loss, routing_diagnostics


def test_routing_diagnostics_numpy_uniform_and_collapse() -> None:
    uniform = routing_diagnostics([25, 25, 25, 25])
    assert math.isclose(uniform["cv"], 0.0, abs_tol=1e-9)
    assert math.isclose(uniform["max_to_mean"], 1.0, abs_tol=1e-9)
    assert math.isclose(uniform["norm_entropy"], 1.0, abs_tol=1e-9)
    assert math.isclose(uniform["min_frac"], 0.25, abs_tol=1e-9)
    assert math.isclose(uniform["max_frac"], 0.25, abs_tol=1e-9)

    collapsed = routing_diagnostics([100, 0, 0, 0])
    assert math.isclose(collapsed["max_to_mean"], 4.0, abs_tol=1e-9)
    assert math.isclose(collapsed["norm_entropy"], 0.0, abs_tol=1e-9)
    assert math.isclose(collapsed["min_frac"], 0.0, abs_tol=1e-9)
    assert math.isclose(collapsed["max_frac"], 1.0, abs_tol=1e-9)


def test_load_balancing_loss_properties_and_gradients() -> None:
    torch = pytest.importorskip("torch")

    n_experts = 4
    # Uniform routing: f_i = P_i = 1/N => loss = 1.0
    probs_uniform = torch.full((40, n_experts), 1.0 / n_experts, requires_grad=True)
    idx_uniform = torch.arange(40) % n_experts
    loss_uniform = load_balancing_loss(probs_uniform, idx_uniform)
    assert loss_uniform.dtype == torch.float32
    assert math.isclose(float(loss_uniform.item()), 1.0, abs_tol=1e-5)

    # Complete collapse to expert 0: f_0 = 1, P_0 -> 1 => loss -> N
    probs_collapse = torch.zeros(40, n_experts)
    probs_collapse[:, 0] = 0.999
    probs_collapse[:, 1:] = 0.001 / (n_experts - 1)
    probs_collapse.requires_grad_(True)
    idx_collapse = torch.zeros(40, dtype=torch.long)
    loss_collapse = load_balancing_loss(probs_collapse, idx_collapse)
    assert float(loss_collapse.item()) == pytest.approx(n_experts * 0.999, abs=1e-4)

    # Gradients flow strictly through P (probs), proportional to f_i
    loss_collapse.backward()
    assert probs_collapse.grad is not None
    assert float(probs_collapse.grad[:, 0].abs().mean()) > 0.0
    assert float(probs_collapse.grad[:, 1:].abs().max()) == 0.0
