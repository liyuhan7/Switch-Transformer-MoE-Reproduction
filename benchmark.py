from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from configs.config import ModelConfig, get_preset
from models.transformer import TransformerLM
from utils.metrics import estimate_model_stats
from utils.seed import set_seed


def benchmark_config(
    label: str,
    model_cfg: ModelConfig,
    batch_size: int,
    warmup_steps: int,
    measure_steps: int,
    device: torch.device,
    use_amp: bool,
) -> dict[str, Any]:
    set_seed(42)
    amp_enabled = use_amp and device.type == "cuda"
    model = TransformerLM(model_cfg).to(device)
    model.train()
    stats = estimate_model_stats(model_cfg)

    optimizer = torch.optim.AdamW(
        model.configure_optimizer_groups(0.1),
        lr=1e-3,
        betas=(0.9, 0.99),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    aux_coef = 0.01 if model_cfg.ffn_type == "switch" else 0.0

    x = torch.randint(0, model_cfg.vocab_size, (batch_size, model_cfg.seq_len), device=device)
    y = torch.randint(0, model_cfg.vocab_size, (batch_size, model_cfg.seq_len), device=device)

    def _one_step() -> None:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            out = model(x, targets=y, aux_loss_coef=aux_coef)
            assert out.loss is not None
        scaler.scale(out.loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

    for _ in range(warmup_steps):
        _one_step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for _ in range(measure_steps):
        _one_step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_s = time.perf_counter() - t0

    step_time_ms = (total_s / measure_steps) * 1000.0
    tokens_per_sec = (batch_size * model_cfg.seq_len * measure_steps) / max(total_s, 1e-9)
    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2))
        if device.type == "cuda"
        else 0.0
    )

    result = {
        "label": label,
        "ffn_type": model_cfg.ffn_type,
        "d_ff": model_cfg.d_ff,
        "n_experts": model_cfg.n_experts if model_cfg.ffn_type == "switch" else 1,
        "top_k": model_cfg.top_k if model_cfg.ffn_type == "switch" else 1,
        "capacity_factor": model_cfg.capacity_factor if model_cfg.ffn_type == "switch" else 0.0,
        "moe_impl": model_cfg.moe_impl if model_cfg.ffn_type == "switch" else "dense",
        "total_params": model.count_parameters(),
        "active_params": stats.active_params,
        "effective_mflops_per_token": stats.forward_flops_per_token / 1e6,
        "step_time_ms": step_time_ms,
        "tokens_per_sec": tokens_per_sec,
        "peak_mem_mb": peak_mem_mb,
    }

    del model, optimizer, scaler, x, y
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def build_benchmark_suite() -> list[tuple[str, ModelConfig]]:
    base_dense = get_preset("R0").model
    base_wide = get_preset("R1").model
    base_moe4 = get_preset("R2").model

    suite: list[tuple[str, ModelConfig]] = [
        ("Dense (d_ff=256)", base_dense),
        ("Dense-Wide (d_ff=1024)", base_wide),
    ]
    for n_exp in (2, 4, 8):
        for impl in ("capacity", "grouped", "loop"):
            suite.append(
                (
                    f"MoE-{n_exp} ({impl}, F=1.2)",
                    replace(base_moe4, n_experts=n_exp, capacity_factor=1.2, moe_impl=impl),
                )
            )
    for cf in (1.0, 1.5, 2.0):
        suite.append(
            (
                f"MoE-4 (capacity, F={cf})",
                replace(base_moe4, n_experts=4, capacity_factor=cf, moe_impl="capacity"),
            )
        )
    suite.append(
        (
            "MoE-4 (grouped, F=2.0)",
            replace(base_moe4, n_experts=4, capacity_factor=2.0, moe_impl="grouped"),
        )
    )
    suite.append(("MoE-4 Top-2 (capacity, F=1.2)", get_preset("R11").model))
    suite.append(("MoE-4 Top-2 (grouped, F=1.2)", replace(get_preset("R11").model, moe_impl="grouped")))
    return suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-GPU benchmark per SPEC Section 6.4.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--measure-steps", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--out", type=str, default="outputs/logs/benchmark.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    results: list[dict[str, Any]] = []

    print(
        f"| {'Config':<30} | {'Params':>10} | {'MFLOPs/tok':>10} | "
        f"{'ms/step':>9} | {'tok/s':>10} | {'Mem (MB)':>9} |"
    )
    print(f"| {'-'*30} | {'-'*10} | {'-'*10} | {'-'*9} | {'-'*10} | {'-'*9} |")
    for label, cfg in build_benchmark_suite():
        res = benchmark_config(
            label=label,
            model_cfg=cfg,
            batch_size=args.batch_size,
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
            device=device,
            use_amp=not args.no_amp,
        )
        results.append(res)
        print(
            f"| {res['label']:<30} | {res['total_params']:>10,} | "
            f"{res['effective_mflops_per_token']:>10.3f} | {res['step_time_ms']:>9.2f} | "
            f"{res['tokens_per_sec']:>10,.0f} | {res['peak_mem_mb']:>9.1f} |"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "device": str(device),
                "batch_size": args.batch_size,
                "warmup_steps": args.warmup_steps,
                "measure_steps": args.measure_steps,
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
