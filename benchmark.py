from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

from configs.config import ModelConfig, get_preset
from models.expert import can_use_native_grouped_mm
from models.transformer import TransformerLM
from utils.amp import AmpDtypeName, build_adamw, resolve_amp_runtime
from utils.metrics import estimate_model_stats
from utils.seed import set_seed


@dataclass(frozen=True)
class BenchmarkItem:
    label: str
    suite: str
    tier: str
    model_cfg: ModelConfig
    batch_size: int


def benchmark_item(
    item: BenchmarkItem,
    warmup_steps: int,
    measure_steps: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: AmpDtypeName,
    allow_tf32: bool,
    compile_model: bool,
) -> dict[str, Any]:
    set_seed(42)
    amp = resolve_amp_runtime(
        device,
        amp_dtype=amp_dtype,
        use_amp=use_amp,
        allow_tf32=allow_tf32,
    )
    model_cfg = item.model_cfg
    raw_model = TransformerLM(model_cfg).to(device)
    raw_model.train()
    stats = estimate_model_stats(model_cfg)

    model: Any = raw_model
    if compile_model and hasattr(torch, "compile"):
        model = torch.compile(raw_model)

    optimizer = build_adamw(
        raw_model.configure_optimizer_groups(0.1),
        lr=1e-3,
        betas=(0.9, 0.99),
        device=device,
        prefer_fused=True,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp.use_grad_scaler)
    aux_coef = 0.01 if model_cfg.ffn_type == "switch" else 0.0

    x = torch.randint(0, model_cfg.vocab_size, (item.batch_size, model_cfg.seq_len), device=device)
    y = torch.randint(0, model_cfg.vocab_size, (item.batch_size, model_cfg.seq_len), device=device)

    def _one_step() -> None:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp.torch_dtype,
            enabled=amp.enabled,
        ):
            out = model(x, targets=y, aux_loss_coef=aux_coef)
            assert out.loss is not None
        if amp.use_grad_scaler:
            scaler.scale(out.loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            optimizer.step()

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
    tokens_per_sec = (item.batch_size * model_cfg.seq_len * measure_steps) / max(total_s, 1e-9)
    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2))
        if device.type == "cuda"
        else 0.0
    )

    result = {
        "label": item.label,
        "suite": item.suite,
        "tier": item.tier,
        "batch_size": item.batch_size,
        "seq_len": model_cfg.seq_len,
        "d_model": model_cfg.d_model,
        "ffn_type": model_cfg.ffn_type,
        "d_ff": model_cfg.d_ff,
        "n_experts": model_cfg.n_experts if model_cfg.ffn_type == "switch" else 1,
        "top_k": model_cfg.top_k if model_cfg.ffn_type == "switch" else 1,
        "capacity_factor": model_cfg.capacity_factor if model_cfg.ffn_type == "switch" else 0.0,
        "moe_impl": model_cfg.moe_impl if model_cfg.ffn_type == "switch" else "dense",
        "total_params": raw_model.count_parameters(),
        "active_params": stats.active_params,
        "effective_mflops_per_token": stats.forward_flops_per_token / 1e6,
        "step_time_ms": step_time_ms,
        "tokens_per_sec": tokens_per_sec,
        "peak_mem_mb": peak_mem_mb,
    }

    del model, raw_model, optimizer, scaler, x, y
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def build_core_suite(batch_size: int = 32) -> list[BenchmarkItem]:
    base_dense = get_preset("R0").model
    base_wide = get_preset("R1").model
    base_moe4 = get_preset("R2").model

    items: list[BenchmarkItem] = [
        BenchmarkItem("Dense (d_ff=256)", "core", "S128", base_dense, batch_size),
        BenchmarkItem("Dense-Wide (d_ff=1024)", "core", "S128", base_wide, batch_size),
    ]
    for n_exp in (2, 4, 8):
        for impl in ("capacity", "grouped", "loop"):
            items.append(
                BenchmarkItem(
                    f"MoE-{n_exp} ({impl}, F=1.2)",
                    "core",
                    "S128",
                    replace(base_moe4, n_experts=n_exp, capacity_factor=1.2, moe_impl=impl),
                    batch_size,
                )
            )
    for cf in (1.0, 1.5, 2.0):
        items.append(
            BenchmarkItem(
                f"MoE-4 (capacity, F={cf})",
                "core",
                "S128",
                replace(base_moe4, n_experts=4, capacity_factor=cf, moe_impl="capacity"),
                batch_size,
            )
        )
    items.append(
        BenchmarkItem(
            "MoE-4 (grouped, F=2.0)",
            "core",
            "S128",
            replace(base_moe4, n_experts=4, capacity_factor=2.0, moe_impl="grouped"),
            batch_size,
        )
    )
    items.append(
        BenchmarkItem("MoE-4 Top-2 (capacity, F=1.2)", "core", "S128", get_preset("R11").model, batch_size)
    )
    items.append(
        BenchmarkItem(
            "MoE-4 Top-2 (grouped, F=1.2)",
            "core",
            "S128",
            replace(get_preset("R11").model, moe_impl="grouped"),
            batch_size,
        )
    )
    return items


def build_scale_suite(batch_size: int = 32, seq_len: int = 128) -> list[BenchmarkItem]:
    """Width-scaling crossover benchmark: find where single-GPU MoE-4 beats param-matched Dense-Wide."""
    tiers = [
        ("d=128", 128, 4, 256),
        ("d=256", 256, 4, 512),
        ("d=384", 384, 6, 1024),
        ("d=512", 512, 8, 1536),
    ]
    items: list[BenchmarkItem] = []
    for tier_name, d_model, n_heads, d_ff in tiers:
        base = ModelConfig(
            vocab_size=65,
            seq_len=seq_len,
            d_model=d_model,
            n_layers=6,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=0.1,
        )
        items.append(
            BenchmarkItem(
                f"[{tier_name}] Dense",
                "scale",
                tier_name,
                replace(base, ffn_type="dense", d_ff=d_ff),
                batch_size,
            )
        )
        items.append(
            BenchmarkItem(
                f"[{tier_name}] Dense-Wide (4x)",
                "scale",
                tier_name,
                replace(base, ffn_type="dense", d_ff=d_ff * 4),
                batch_size,
            )
        )
        items.append(
            BenchmarkItem(
                f"[{tier_name}] MoE-4 (capacity)",
                "scale",
                tier_name,
                replace(base, ffn_type="switch", n_experts=4, capacity_factor=1.2, moe_impl="capacity"),
                batch_size,
            )
        )
        items.append(
            BenchmarkItem(
                f"[{tier_name}] MoE-4 (grouped)",
                "scale",
                tier_name,
                replace(base, ffn_type="switch", n_experts=4, capacity_factor=1.2, moe_impl="grouped"),
                batch_size,
            )
        )
    return items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-GPU benchmark (core + L4 width-scaling crossover).")
    parser.add_argument("--suite", choices=["core", "scale", "all"], default="all")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--scale-seq-len", type=int, default=128)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--measure-steps", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--amp-dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-tf32", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--out", type=str, default="outputs/logs/benchmark.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    amp = resolve_amp_runtime(
        device,
        amp_dtype=args.amp_dtype,
        use_amp=not args.no_amp,
        allow_tf32=not args.no_tf32,
    )
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    compute_cap = list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None
    probe_a = torch.empty(16, 128, device=device, dtype=amp.torch_dtype)
    probe_b = torch.empty(4, 128, 256, device=device, dtype=amp.torch_dtype)
    native_grouped = can_use_native_grouped_mm(probe_a, probe_b)
    del probe_a, probe_b

    print(
        f"Benchmark environment: gpu={gpu_name} cc={compute_cap} amp={amp.dtype_name} "
        f"tf32={amp.tf32_enabled} compile={args.compile} native_grouped_mm={native_grouped}"
    )

    items: list[BenchmarkItem] = []
    if args.suite in ("core", "all"):
        items.extend(build_core_suite(batch_size=args.batch_size))
    if args.suite in ("scale", "all"):
        items.extend(build_scale_suite(batch_size=args.batch_size, seq_len=args.scale_seq_len))

    results: list[dict[str, Any]] = []
    print(
        f"| {'Config':<34} | {'Params':>10} | {'MFLOPs/tok':>10} | "
        f"{'ms/step':>9} | {'tok/s':>10} | {'Mem (MB)':>9} |"
    )
    print(f"| {'-'*34} | {'-'*10} | {'-'*10} | {'-'*9} | {'-'*10} | {'-'*9} |")
    for item in items:
        res = benchmark_item(
            item=item,
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
            device=device,
            use_amp=not args.no_amp,
            amp_dtype=args.amp_dtype,
            allow_tf32=not args.no_tf32,
            compile_model=args.compile,
        )
        results.append(res)
        print(
            f"| {res['label']:<34} | {res['total_params']:>10,} | "
            f"{res['effective_mflops_per_token']:>10.3f} | {res['step_time_ms']:>9.2f} | "
            f"{res['tokens_per_sec']:>10,.0f} | {res['peak_mem_mb']:>9.1f} |"
        )

    # Summarize scale crossover speedups vs param-matched Dense-Wide
    scale_rows = [r for r in results if r["suite"] == "scale"]
    if scale_rows:
        print("\n=== Width-Scaling Crossover: MoE-4 Speedup vs Param-Matched Dense-Wide ===")
        tiers_seen = list(dict.fromkeys(r["tier"] for r in scale_rows))
        for tier in tiers_seen:
            by_label = {r["label"]: r for r in scale_rows if r["tier"] == tier}
            wide = by_label.get(f"[{tier}] Dense-Wide (4x)")
            cap = by_label.get(f"[{tier}] MoE-4 (capacity)")
            grp = by_label.get(f"[{tier}] MoE-4 (grouped)")
            if wide and cap and grp:
                sp_cap = wide["step_time_ms"] / max(cap["step_time_ms"], 1e-9)
                sp_grp = wide["step_time_ms"] / max(grp["step_time_ms"], 1e-9)
                print(
                    f"  {tier:<6} | Dense-Wide={wide['step_time_ms']:6.2f}ms | "
                    f"MoE-4(cap)={cap['step_time_ms']:6.2f}ms ({sp_cap:.2f}x) | "
                    f"MoE-4(grp)={grp['step_time_ms']:6.2f}ms ({sp_grp:.2f}x)"
                )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "device": str(device),
                "gpu_name": gpu_name,
                "compute_capability": compute_cap,
                "amp_dtype": amp.dtype_name,
                "tf32_enabled": amp.tf32_enabled,
                "compiled": args.compile,
                "native_grouped_mm": native_grouped,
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
