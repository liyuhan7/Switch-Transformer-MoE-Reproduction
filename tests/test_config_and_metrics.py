from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from configs.config import (
    EXPERIMENT_RUNS,
    ModelConfig,
    TrainConfig,
    get_experiment_runs,
    get_preset,
    list_presets,
)
from utils.metrics import JSONLLogger, compute_lr, estimate_model_stats
from utils.seed import set_seed


def test_presets_cover_all_spec_runs() -> None:
    presets = list_presets()
    assert [p.run_id for p in presets] == [f"R{i}" for i in range(15)]
    assert get_experiment_runs("E1") == ("R0", "R1", "R2")
    assert get_experiment_runs("E2") == ("R0", "R3", "R2", "R4")
    assert get_experiment_runs("E3") == ("R5", "R6", "R2", "R7")
    assert get_experiment_runs("E4") == ("R8", "R2", "R9", "R10")
    assert get_experiment_runs("E5") == ("R2", "R11")
    assert get_experiment_runs("E6") == ("R2", "R8", "R12", "R13", "R14")
    assert set(EXPERIMENT_RUNS) == {"E1", "E2", "E3", "E4", "E5", "E6"}
    assert get_preset("R12").model.moe_impl == "grouped"
    assert get_preset("R12").model.shuffle_batch_overflow is True
    assert get_preset("R14").model.router_fp32 is False


def test_config_roundtrip_and_validation() -> None:
    preset = get_preset("R2")
    assert ModelConfig.from_dict(preset.model.to_dict()) == preset.model
    assert TrainConfig.from_dict(preset.train.to_dict()) == preset.train

    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(d_model=130, n_heads=4)
    with pytest.raises(ValueError, match="top_k"):
        ModelConfig(ffn_type="switch", n_experts=2, top_k=3)


@pytest.mark.parametrize(
    ("run_id", "expected_total", "expected_active", "expected_mflops"),
    [
        ("R0", 806_272, 806_272, 1.786),
        ("R1", 1_985_920, 1_985_920, 4.145),
        ("R3", 1_201_024, 807_808, 1.789),
        ("R2", 1_988_992, 809_344, 1.792),
        ("R4", 3_564_928, 812_416, 1.798),
        ("R11", 1_988_992, 1_202_560, 2.579),
    ],
)
def test_estimate_model_stats_matches_spec_table(
    run_id: str, expected_total: int, expected_active: int, expected_mflops: float
) -> None:
    stats = estimate_model_stats(get_preset(run_id).model)
    assert stats.total_params == expected_total
    assert stats.active_params == expected_active
    assert math.isclose(stats.forward_flops_per_token / 1e6, expected_mflops, abs_tol=1e-3)


def test_compute_lr_schedule() -> None:
    cfg = TrainConfig(lr=1e-3, min_lr=1e-4, warmup_steps=100, max_steps=5000)
    assert math.isclose(compute_lr(0, cfg), 1e-5, rel_tol=1e-6)
    assert math.isclose(compute_lr(99, cfg), 1e-3, rel_tol=1e-6)
    assert math.isclose(compute_lr(100, cfg), 1e-3, rel_tol=1e-6)
    mid_lr = compute_lr(2550, cfg)
    assert cfg.min_lr < mid_lr < cfg.lr
    assert math.isclose(compute_lr(5000, cfg), 1e-4, rel_tol=1e-6)


def test_jsonl_logger_and_seed(tmp_path: Path) -> None:
    logger = JSONLLogger(tmp_path / "logs" / "r2.jsonl")
    logger.log({"step": 50, "split": "train", "ce_loss": 2.5})
    logger.log({"step": 250, "split": "val", "ce_loss": 2.1, "expert_fracs": [[0.25] * 4]})
    rows = logger.read_all()
    assert len(rows) == 2
    assert rows[0]["step"] == 50
    assert rows[1]["expert_fracs"] == [[0.25] * 4]

    set_seed(42)
    a = np.random.rand(4)
    set_seed(42)
    b = np.random.rand(4)
    assert np.array_equal(a, b)
