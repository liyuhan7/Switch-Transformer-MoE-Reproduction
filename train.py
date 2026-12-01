from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from configs.config import (
    EXPERIMENT_RUNS,
    MULTI_SEEDS,
    ModelConfig,
    TrainConfig,
    get_experiment_runs,
    get_preset,
)
from data.dataset import load_tiny_shakespeare, sample_train_batch
from evaluate import aggregate_layer_metrics, evaluate_model
from models.transformer import TransformerLM
from utils.amp import build_adamw, resolve_amp_runtime, unwrap_model
from utils.metrics import JSONLLogger, compute_lr, estimate_model_stats
from utils.seed import set_seed


def _save_checkpoint(
    path: Path,
    run_id: str,
    step: int,
    best_val_ce: float,
    model: TransformerLM,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    train_cfg: TrainConfig,
) -> None:
    raw_model = unwrap_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "run_id": run_id,
            "step": step,
            "best_val_ce": best_val_ce,
            "model_config": raw_model.cfg.to_dict(),
            "train_config": train_cfg.to_dict(),
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
        },
        path,
    )


def run_training(
    run_id: str,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    data_path: str | Path = "data/raw/input.txt",
    device_str: str = "auto",
    resume: bool = False,
) -> dict[str, Any]:
    set_seed(train_cfg.seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    )
    amp = resolve_amp_runtime(
        device,
        amp_dtype=train_cfg.amp_dtype,
        use_amp=train_cfg.use_amp,
        allow_tf32=train_cfg.allow_tf32,
    )

    data = load_tiny_shakespeare(data_path)
    model_cfg = replace(model_cfg, vocab_size=data.vocab_size)
    raw_model = TransformerLM(model_cfg).to(device)
    stats_est = estimate_model_stats(model_cfg)

    optimizer = build_adamw(
        raw_model.configure_optimizer_groups(train_cfg.weight_decay),
        lr=train_cfg.lr,
        betas=train_cfg.betas,
        device=device,
        prefer_fused=train_cfg.fused_optimizer,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp.use_grad_scaler)

    run_tag = f"{run_id}_s{train_cfg.seed}"
    out_root = Path(train_cfg.output_dir)
    ckpt_dir = out_root / "checkpoints" / run_tag
    log_path = out_root / "logs" / f"{run_tag}.jsonl"
    logger = JSONLLogger(log_path)

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    compute_cap = (
        list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None
    )

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "run_tag": run_tag,
                "gpu_name": gpu_name,
                "compute_capability": compute_cap,
                "resolved_amp_dtype": amp.dtype_name,
                "use_grad_scaler": amp.use_grad_scaler,
                "tf32_enabled": amp.tf32_enabled,
                "model": model_cfg.to_dict(),
                "train": train_cfg.to_dict(),
                "total_params": raw_model.count_parameters(),
                "active_params": stats_est.active_params,
                "forward_flops_per_token": stats_est.forward_flops_per_token,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    start_step = 0
    best_val_ce = float("inf")
    last_ckpt = ckpt_dir / "last.pt"
    if resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        state_dict = ckpt["model_state_dict"]
        if any(k.startswith("_orig_mod.") for k in state_dict):
            state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
        raw_model.load_state_dict(state_dict)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scaler_state_dict" in ckpt and amp.use_grad_scaler:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_step = int(ckpt["step"])
        best_val_ce = float(ckpt.get("best_val_ce", float("inf")))
        print(f"[{run_tag}] Resumed from step {start_step} (best_val_ce={best_val_ce:.4f})")

    model: Any = raw_model
    if train_cfg.compile_model and hasattr(torch, "compile"):
        model = torch.compile(raw_model)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rng = np.random.default_rng(train_cfg.seed + start_step)
    tokens_per_step = train_cfg.batch_size * model_cfg.seq_len

    print(
        f"[{run_tag}] gpu={gpu_name} amp={amp.dtype_name} scaler={amp.use_grad_scaler} "
        f"tf32={amp.tf32_enabled} compile={train_cfg.compile_model} "
        f"ffn={model_cfg.ffn_type}({model_cfg.moe_impl}) router_fp32={model_cfg.router_fp32} "
        f"batch_shuffle={model_cfg.shuffle_batch_overflow} "
        f"params={raw_model.count_parameters():,} active={stats_est.active_params:,} "
        f"steps={start_step}->{train_cfg.max_steps}"
    )

    raw_model.train()
    for step in range(start_step + 1, train_cfg.max_steps + 1):
        lr = compute_lr(step - 1, train_cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        t0 = time.perf_counter()
        x, y = sample_train_batch(
            data.train_ids,
            batch_size=train_cfg.batch_size,
            seq_len=model_cfg.seq_len,
            device=device,
            rng=rng,
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp.torch_dtype,
            enabled=amp.enabled,
        ):
            out = model(x, targets=y, aux_loss_coef=train_cfg.aux_loss_coef)
            assert out.loss is not None and out.ce_loss is not None

        if amp.use_grad_scaler:
            scaler.scale(out.loss).backward()
            if train_cfg.grad_clip > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), train_cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            out.loss.backward()
            if train_cfg.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), train_cfg.grad_clip)
            optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_s = time.perf_counter() - t0

        should_log = (step % train_cfg.log_interval == 0) or (step == 1) or (step == train_cfg.max_steps)
        if should_log:
            ce_val = float(out.ce_loss.item())
            ppl = math.exp(min(ce_val, 50.0))
            bpc = ce_val / math.log(2.0)
            peak_mem_mb = (
                float(torch.cuda.max_memory_allocated(device) / (1024**2))
                if device.type == "cuda"
                else 0.0
            )
            layer_counts = [s.expert_counts.detach().cpu().numpy() for s in out.layer_stats]
            drop_rates = [s.drop_rate for s in out.layer_stats]
            slot_utils = [s.slot_utilization for s in out.layer_stats]
            aux_mean = (
                float(out.aux_loss.item()) / len(out.layer_stats) if out.layer_stats else 0.0
            )
            routing_summary = aggregate_layer_metrics(
                layer_counts=layer_counts,
                drop_rates=drop_rates,
                slot_utils=slot_utils,
                aux_loss_mean=aux_mean,
            )
            record = {
                "run_id": run_id,
                "seed": train_cfg.seed,
                "step": step,
                "split": "train",
                "ce_loss": ce_val,
                "ppl": ppl,
                "bpc": bpc,
                "lr": lr,
                "step_time_ms": elapsed_s * 1000.0,
                "tokens_per_sec": tokens_per_step / max(elapsed_s, 1e-9),
                "peak_mem_mb": peak_mem_mb,
                **routing_summary,
            }
            logger.log(record)

        should_eval = (step % train_cfg.eval_interval == 0) or (step == train_cfg.max_steps)
        if should_eval:
            val_metrics = evaluate_model(
                model=raw_model,
                val_ids=data.val_ids,
                batch_size=train_cfg.batch_size,
                seq_len=model_cfg.seq_len,
                device=device,
                use_amp=train_cfg.use_amp,
                amp_dtype=train_cfg.amp_dtype,
            )
            peak_mem_mb = (
                float(torch.cuda.max_memory_allocated(device) / (1024**2))
                if device.type == "cuda"
                else 0.0
            )
            val_record = {
                "run_id": run_id,
                "seed": train_cfg.seed,
                "step": step,
                "split": "val",
                "lr": lr,
                "step_time_ms": elapsed_s * 1000.0,
                "tokens_per_sec": tokens_per_step / max(elapsed_s, 1e-9),
                "peak_mem_mb": peak_mem_mb,
                **val_metrics,
            }
            logger.log(val_record)

            is_best = val_metrics["ce_loss"] < best_val_ce
            if is_best:
                best_val_ce = val_metrics["ce_loss"]
                _save_checkpoint(
                    ckpt_dir / "best.pt",
                    run_id,
                    step,
                    best_val_ce,
                    model,
                    optimizer,
                    scaler,
                    train_cfg,
                )
            _save_checkpoint(
                last_ckpt,
                run_id,
                step,
                best_val_ce,
                model,
                optimizer,
                scaler,
                train_cfg,
            )
            print(
                f"[{run_tag}] step={step:5d} val_ce={val_metrics['ce_loss']:.4f} "
                f"val_ppl={val_metrics['ppl']:.3f} drop={val_metrics['drop_rate']*100:.2f}% "
                f"cv={val_metrics['cv']:.3f} {'*' if is_best else ''}"
            )

    return {
        "run_id": run_id,
        "run_tag": run_tag,
        "best_val_ce": best_val_ce,
        "best_val_ppl": math.exp(min(best_val_ce, 50.0)),
        "log_path": str(log_path),
        "best_checkpoint": str(ckpt_dir / "best.pt"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Dense / Switch Transformer experiments (R0-R11).")
    parser.add_argument("--run", nargs="+", default=None, help="Run IDs, e.g. R0 R1 R2")
    parser.add_argument(
        "--exp",
        nargs="+",
        default=None,
        help="Experiment groups (E1..E5 or ALL); deduplicated across groups",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--multi-seed", action="store_true", help="Run with seeds (42, 1337, 2026)")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--moe-impl", choices=["capacity", "loop", "grouped"], default=None)
    parser.add_argument(
        "--shuffle-batch-overflow",
        action="store_true",
        help="Permute batch order before overflow truncation (preserves intra-sequence causality)",
    )
    parser.add_argument(
        "--no-router-fp32",
        action="store_true",
        help="Disable FP32 selective precision inside Router (for Paper Table 2 ablation)",
    )
    parser.add_argument(
        "--amp-dtype",
        choices=["auto", "bf16", "fp16", "fp32"],
        default="auto",
        help="Mixed-precision dtype (`auto` picks native bf16 on L4/Ampere+ and fp16 on T4)",
    )
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(model)")
    parser.add_argument("--no-tf32", action="store_true", help="Disable TF32 on Ampere/Ada GPUs")
    parser.add_argument("--no-fused-adam", action="store_true", help="Disable fused AdamW on CUDA")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--data-path", type=str, default="data/raw/input.txt")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_ids: list[str] = []
    if args.exp:
        exp_list = list(EXPERIMENT_RUNS) if "ALL" in [e.upper() for e in args.exp] else args.exp
        for exp_id in exp_list:
            for rid in get_experiment_runs(exp_id):
                if rid not in run_ids:
                    run_ids.append(rid)
    if args.run:
        for rid in args.run:
            key = rid.upper()
            if key not in run_ids:
                run_ids.append(key)
    if not run_ids:
        run_ids = ["R2"]

    seeds = list(MULTI_SEEDS) if args.multi_seed else [args.seed]
    summaries: list[dict[str, Any]] = []
    for rid in run_ids:
        for seed in seeds:
            preset = get_preset(rid)
            model_cfg = preset.model
            train_cfg = replace(
                preset.train,
                seed=seed,
                output_dir=args.output_dir,
                use_amp=not args.no_amp,
                amp_dtype=args.amp_dtype,
                allow_tf32=not args.no_tf32,
                compile_model=args.compile,
                fused_optimizer=not args.no_fused_adam,
            )
            if args.max_steps is not None:
                train_cfg = replace(train_cfg, max_steps=args.max_steps)
            if args.eval_interval is not None:
                train_cfg = replace(train_cfg, eval_interval=args.eval_interval)
            if args.log_interval is not None:
                train_cfg = replace(train_cfg, log_interval=args.log_interval)
            if args.moe_impl is not None:
                model_cfg = replace(model_cfg, moe_impl=args.moe_impl)
            if args.shuffle_batch_overflow:
                model_cfg = replace(model_cfg, shuffle_batch_overflow=True)
            if args.no_router_fp32:
                model_cfg = replace(model_cfg, router_fp32=False)

            summary = run_training(
                run_id=rid,
                model_cfg=model_cfg,
                train_cfg=train_cfg,
                data_path=args.data_path,
                device_str=args.device,
                resume=args.resume,
            )
            summaries.append(summary)

    print("\n=== Training Summary ===")
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
