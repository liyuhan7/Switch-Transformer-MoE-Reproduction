from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from configs.config import ModelConfig, TrainConfig


@dataclass(frozen=True)
class ModelStats:
    total_params: int
    active_params: int
    forward_flops_per_token: int


def estimate_model_stats(cfg: ModelConfig) -> ModelStats:
    """Compute exact parameter counts and effective forward FLOPs/token per SPEC 4.4."""
    v = cfg.vocab_size
    d = cfg.d_model
    d_ff = cfg.d_ff
    n_layers = cfg.n_layers
    s = cfg.seq_len

    # Tied token embedding + lm_head, learned positional embedding, final LayerNorm
    shared_non_ffn = v * d + s * d + 2 * d + n_layers * (4 * d * d + 4 * d)
    single_ffn_params = 2 * d * d_ff

    if cfg.ffn_type == "dense":
        total_params = shared_non_ffn + n_layers * single_ffn_params
        active_params = total_params
        linear_params_active = n_layers * (4 * d * d + single_ffn_params) + d * v
    else:
        n_exp = cfg.n_experts
        k = cfg.top_k
        router_params = n_layers * (d * n_exp)
        total_params = shared_non_ffn + n_layers * (n_exp * single_ffn_params) + router_params
        active_params = shared_non_ffn + n_layers * (k * single_ffn_params) + router_params
        linear_params_active = (
            n_layers * (4 * d * d + k * single_ffn_params + d * n_exp) + d * v
        )

    # 2 FLOPs per MAC for linear ops + dense attention QK^T & AV upper bound (4 * S * D per layer)
    forward_flops_per_token = 2 * linear_params_active + n_layers * (4 * s * d)
    return ModelStats(
        total_params=total_params,
        active_params=active_params,
        forward_flops_per_token=forward_flops_per_token,
    )


def compute_lr(step: int, cfg: TrainConfig) -> float:
    """Linear warmup followed by cosine decay to min_lr."""
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.lr * float(step + 1) / float(cfg.warmup_steps)
    if step >= cfg.max_steps:
        return cfg.min_lr
    decay_steps = max(1, cfg.max_steps - cfg.warmup_steps)
    progress = float(step - cfg.warmup_steps) / float(decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * cosine


class JSONLLogger:
    """Append-only JSON Lines logger for training and evaluation records."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    records.append(json.loads(stripped))
        return records
