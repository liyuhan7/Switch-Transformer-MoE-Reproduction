from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Literal


@dataclass
class ModelConfig:
    vocab_size: int = 65
    seq_len: int = 64
    d_model: int = 128
    n_layers: int = 6
    n_heads: int = 4
    d_ff: int = 256
    dropout: float = 0.1
    init_scale: float = 0.1
    ffn_type: Literal["dense", "switch"] = "switch"
    n_experts: int = 4
    top_k: int = 1
    capacity_factor: float = 1.2
    eval_capacity_factor: float | None = None
    drop_tokens: bool = True
    shuffle_batch_overflow: bool = False
    router_jitter: float = 0.01
    router_fp32: bool = True
    moe_impl: Literal["capacity", "loop", "grouped"] = "capacity"

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.ffn_type not in ("dense", "switch"):
            raise ValueError(f"Unsupported ffn_type: {self.ffn_type!r}")
        if self.moe_impl not in ("capacity", "loop", "grouped"):
            raise ValueError(f"Unsupported moe_impl: {self.moe_impl!r}")
        if self.ffn_type == "switch":
            if self.n_experts < 1:
                raise ValueError(f"n_experts must be >= 1, got {self.n_experts}")
            if not (1 <= self.top_k <= self.n_experts):
                raise ValueError(
                    f"top_k ({self.top_k}) must satisfy 1 <= top_k <= n_experts ({self.n_experts})"
                )
            if self.capacity_factor <= 0:
                raise ValueError(f"capacity_factor must be > 0, got {self.capacity_factor}")
            if self.eval_capacity_factor is not None and self.eval_capacity_factor <= 0:
                raise ValueError(
                    f"eval_capacity_factor must be > 0, got {self.eval_capacity_factor}"
                )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        return cls(**data)


@dataclass
class TrainConfig:
    batch_size: int = 32
    max_steps: int = 5000
    eval_interval: int = 250
    log_interval: int = 50
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 100
    betas: tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    aux_loss_coef: float = 0.01
    use_amp: bool = True
    amp_dtype: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    allow_tf32: bool = True
    compile_model: bool = False
    fused_optimizer: bool = True
    seed: int = 42
    output_dir: str = "outputs"

    def __post_init__(self) -> None:
        self.betas = (float(self.betas[0]), float(self.betas[1]))
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if self.aux_loss_coef < 0:
            raise ValueError(f"aux_loss_coef must be >= 0, got {self.aux_loss_coef}")
        if self.amp_dtype not in ("auto", "bf16", "fp16", "fp32"):
            raise ValueError(f"Unsupported amp_dtype: {self.amp_dtype!r}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["betas"] = list(self.betas)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        copied = dict(data)
        if "betas" in copied:
            copied["betas"] = tuple(copied["betas"])
        return cls(**copied)


@dataclass(frozen=True)
class ExperimentPreset:
    run_id: str
    name: str
    description: str
    model: ModelConfig
    train: TrainConfig


def _build_presets() -> dict[str, ExperimentPreset]:
    base_switch = ModelConfig(ffn_type="switch", n_experts=4, top_k=1, capacity_factor=1.2)
    base_train = TrainConfig(aux_loss_coef=0.01)

    presets = [
        ExperimentPreset(
            run_id="R0",
            name="dense",
            description="Dense Transformer baseline (FLOPs-matched, d_ff=256)",
            model=replace(base_switch, ffn_type="dense", d_ff=256),
            train=replace(base_train, aux_loss_coef=0.0),
        ),
        ExperimentPreset(
            run_id="R1",
            name="dense_wide",
            description="Dense-Wide Transformer baseline (parameter-matched to MoE-4, d_ff=1024)",
            model=replace(base_switch, ffn_type="dense", d_ff=1024),
            train=replace(base_train, aux_loss_coef=0.0),
        ),
        ExperimentPreset(
            run_id="R2",
            name="moe4_base",
            description="Switch MoE-4 baseline (Top-1, alpha=0.01, F=1.2)",
            model=replace(base_switch),
            train=replace(base_train),
        ),
        ExperimentPreset(
            run_id="R3",
            name="moe2",
            description="Switch MoE-2 (N=2, alpha=0.01, F=1.2)",
            model=replace(base_switch, n_experts=2),
            train=replace(base_train),
        ),
        ExperimentPreset(
            run_id="R4",
            name="moe8",
            description="Switch MoE-8 (N=8, alpha=0.01, F=1.2)",
            model=replace(base_switch, n_experts=8),
            train=replace(base_train),
        ),
        ExperimentPreset(
            run_id="R5",
            name="moe4_alpha0",
            description="Switch MoE-4 without load balancing loss (alpha=0.0)",
            model=replace(base_switch),
            train=replace(base_train, aux_loss_coef=0.0),
        ),
        ExperimentPreset(
            run_id="R6",
            name="moe4_alpha1e-3",
            description="Switch MoE-4 with alpha=0.001",
            model=replace(base_switch),
            train=replace(base_train, aux_loss_coef=0.001),
        ),
        ExperimentPreset(
            run_id="R7",
            name="moe4_alpha1e-1",
            description="Switch MoE-4 with alpha=0.1",
            model=replace(base_switch),
            train=replace(base_train, aux_loss_coef=0.1),
        ),
        ExperimentPreset(
            run_id="R8",
            name="moe4_cf1.0",
            description="Switch MoE-4 with capacity_factor=1.0",
            model=replace(base_switch, capacity_factor=1.0),
            train=replace(base_train),
        ),
        ExperimentPreset(
            run_id="R9",
            name="moe4_cf1.5",
            description="Switch MoE-4 with capacity_factor=1.5",
            model=replace(base_switch, capacity_factor=1.5),
            train=replace(base_train),
        ),
        ExperimentPreset(
            run_id="R10",
            name="moe4_cf2.0",
            description="Switch MoE-4 with capacity_factor=2.0",
            model=replace(base_switch, capacity_factor=2.0),
            train=replace(base_train),
        ),
        ExperimentPreset(
            run_id="R11",
            name="moe4_top2",
            description="MoE-4 with Top-2 routing (alpha=0.01, F=1.2)",
            model=replace(base_switch, top_k=2),
            train=replace(base_train),
        ),
        ExperimentPreset(
            run_id="R12",
            name="moe4_l4_opt",
            description="Switch MoE-4 with L4 optimizations (grouped GEMM, batch shuffle, BF16+FP32 router)",
            model=replace(base_switch, moe_impl="grouped", shuffle_batch_overflow=True, router_fp32=True),
            train=replace(base_train, amp_dtype="auto"),
        ),
        ExperimentPreset(
            run_id="R13",
            name="moe4_cf1.0_opt",
            description="Switch MoE-4 F=1.0 with batch-dimension overflow shuffle + grouped GEMM",
            model=replace(
                base_switch,
                capacity_factor=1.0,
                moe_impl="grouped",
                shuffle_batch_overflow=True,
                router_fp32=True,
            ),
            train=replace(base_train, amp_dtype="auto"),
        ),
        ExperimentPreset(
            run_id="R14",
            name="moe4_no_selective_prec",
            description="Switch MoE-4 ablation without FP32 router selective precision (Paper Table 2)",
            model=replace(
                base_switch,
                moe_impl="grouped",
                shuffle_batch_overflow=True,
                router_fp32=False,
            ),
            train=replace(base_train, amp_dtype="auto"),
        ),
    ]
    return {p.run_id: p for p in presets}


_PRESETS = _build_presets()

EXPERIMENT_RUNS: dict[str, tuple[str, ...]] = {
    "E1": ("R0", "R1", "R2"),
    "E2": ("R0", "R3", "R2", "R4"),
    "E3": ("R5", "R6", "R2", "R7"),
    "E4": ("R8", "R2", "R9", "R10"),
    "E5": ("R2", "R11"),
    "E6": ("R2", "R8", "R12", "R13", "R14"),
}

MULTI_SEED_RUNS: tuple[str, ...] = ("R0", "R1", "R2", "R5")
MULTI_SEEDS: tuple[int, ...] = (42, 1337, 2026)


def get_preset(run_id: str) -> ExperimentPreset:
    key = run_id.upper()
    if key not in _PRESETS:
        raise KeyError(f"Unknown run_id {run_id!r}; expected one of {list(_PRESETS)}")
    p = _PRESETS[key]
    return ExperimentPreset(
        run_id=p.run_id,
        name=p.name,
        description=p.description,
        model=replace(p.model),
        train=replace(p.train),
    )


def list_presets() -> list[ExperimentPreset]:
    return [get_preset(k) for k in _PRESETS]


def get_experiment_runs(exp_id: str) -> tuple[str, ...]:
    key = exp_id.upper()
    if key not in EXPERIMENT_RUNS:
        raise KeyError(f"Unknown experiment {exp_id!r}; expected one of {list(EXPERIMENT_RUNS)}")
    return EXPERIMENT_RUNS[key]
