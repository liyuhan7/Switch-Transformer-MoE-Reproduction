"""Measure autoregressive generation using existing Switch Transformer checkpoints."""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from data.dataset import load_tiny_shakespeare
from evaluate import load_model_from_checkpoint
from models.expert import can_use_native_grouped_mm
from utils.amp import resolve_amp_runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for run in ("r0", "r1", "r2"):
        parser.add_argument(f"--{run}", type=Path, required=run == "r2")
    parser.add_argument("--data-path", type=Path, default=Path("data/raw/input.txt"))
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--prompt-lengths", nargs="+", type=int, default=[16, 32])
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp-dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("outputs/generation_benchmark.json"))
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if min(*args.batch_sizes, *args.prompt_lengths, args.new_tokens, args.repeats) < 1:
        parser.error("Batch sizes, lengths and repeat count must be positive.")
    if args.warmup < 0 or args.seed < 0:
        parser.error("Warmup and seed must be nonnegative.")
    return args


def measure(generate, device: torch.device, warmup: int, repeats: int) -> dict:
    for _ in range(warmup):
        generate()
    timings = []
    peaks = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        generate()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings.append(time.perf_counter() - start)
        if device.type == "cuda":
            peaks.append(torch.cuda.max_memory_allocated(device) / 1024**2)
    return {"seconds": timings, "peak_allocated_mib": peaks}


def set_backend(layers, backend: str) -> None:
    for layer in layers:
        layer.moe_impl = backend


def check_backends(model, layers, inputs, new_tokens: int) -> dict:
    """Compare first-step logits and free-running continuations outside timing."""
    logits = {}
    continuations = {}
    previous = model.set_drop_tokens(False)
    try:
        for backend in ("capacity", "grouped"):
            set_backend(layers, backend)
            logits[backend] = model(inputs).logits[:, -1, :].float()
            result = model.generate(inputs, max_new_tokens=new_tokens, temperature=0.0)
            continuations[backend] = result[:, inputs.shape[1]:]
    finally:
        model.restore_drop_tokens(previous)
    left, right = logits["capacity"], logits["grouped"]
    return {
        "first_step_max_abs_logit_diff": (left - right).abs().max().item(),
        "first_step_argmax_match": int((left.argmax(-1) == right.argmax(-1)).sum().item()),
        "exact_continuation_match": int(
            (continuations["capacity"] == continuations["grouped"]).all(-1).sum().item()
        ),
    }


def plot_throughput(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lengths = sorted({row["prompt_length"] for row in rows})
    fig, axes = plt.subplots(1, len(lengths), figsize=(4.5 * len(lengths), 4), squeeze=False)
    for length, ax in zip(lengths, axes[0], strict=True):
        for label in dict.fromkeys(row["configuration"] for row in rows):
            points = sorted(
                (row for row in rows if row["configuration"] == label and row["prompt_length"] == length),
                key=lambda row: row["batch_size"],
            )
            ax.plot(
                [row["batch_size"] for row in points],
                [row["generated_tokens_per_s"] for row in points],
                "o-",
                label=label,
            )
        ax.set_title(f"Prompt length: {length} tokens")
        ax.set_xlabel("Batch size")
        ax.set_xticks(sorted({row["batch_size"] for row in rows}))
        ax.set_ylabel("Generated tokens / second")
        ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    amp = resolve_amp_runtime(device, amp_dtype=args.amp_dtype)
    data = load_tiny_shakespeare(args.data_path)
    rng = np.random.default_rng(args.seed)
    max_length = max(args.prompt_lengths)
    max_batch = max(args.batch_sizes)
    starts = rng.choice(len(data.val_ids) - max_length + 1, size=max_batch, replace=False)
    ids = data.val_ids[starts[:, None] + np.arange(max_length)]
    prompts = torch.as_tensor(ids, dtype=torch.long, device=device)

    rows = []
    checks = []
    checkpoints = {}
    for run_id in ("R0", "R1", "R2"):
        path = getattr(args, run_id.lower())
        if path is None:
            continue
        model, checkpoint = load_model_from_checkpoint(path, torch.device("cpu"))
        if checkpoint.get("run_id") != run_id:
            raise ValueError(f"{path} does not identify itself as {run_id}.")
        checkpoints[run_id] = {"path": str(path), "step": checkpoint.get("step")}
        del checkpoint
        layers = model.switch_layers()
        if bool(layers) != (run_id == "R2") or (layers and model.cfg.top_k != 1):
            raise ValueError(f"{path} must use the expected Dense or Top-1 Switch architecture.")
        if data.vocab_size != model.cfg.vocab_size or max_length > model.cfg.seq_len:
            raise ValueError(f"Dataset vocabulary or prompt length does not match {path}.")
        model.to(device).eval()
        amp_settings = dict(device_type=device.type, dtype=amp.torch_dtype, enabled=amp.enabled)
        for length in sorted(set(args.prompt_lengths)):
            for batch in sorted(set(args.batch_sizes)):
                inputs = prompts[:batch, :length]
                if layers:
                    with torch.amp.autocast(**amp_settings):
                        result = check_backends(model, layers, inputs, args.new_tokens)
                    checks.append({"batch_size": batch, "prompt_length": length, **result})
                backends = ("capacity", "grouped") if layers else ("dense",)
                for backend in backends:
                    set_backend(layers, backend)
                    grouped_mode = None
                    if backend == "grouped":
                        weights = layers[0].experts.w1
                        dtype = amp.torch_dtype if amp.enabled else weights.dtype
                        probe = torch.empty((1, model.cfg.d_model), device=device, dtype=dtype)
                        grouped_mode = "native" if can_use_native_grouped_mm(probe, weights) else "fallback"
                        del probe

                    def generate(count: int) -> torch.Tensor:
                        with torch.amp.autocast(**amp_settings):
                            return model.generate(inputs, max_new_tokens=count, temperature=0.0)

                    first = measure(lambda: generate(1), device, args.warmup, args.repeats)
                    full = measure(lambda: generate(args.new_tokens), device, args.warmup, args.repeats)
                    label = f"{run_id} {backend}"
                    row = {
                        "configuration": label,
                        "batch_size": batch,
                        "prompt_length": length,
                        "grouped_mm_path": grouped_mode,
                        "ttft_ms": 1000 * statistics.median(first["seconds"]),
                        "generated_tokens_per_s": batch * args.new_tokens / statistics.median(full["seconds"]),
                        "peak_allocated_mib": max(full["peak_allocated_mib"], default=None),
                        "first_token_samples": first,
                        "generation_samples": full,
                    }
                    rows.append(row)
                    print(f"{label:12} B={batch:2} L={length:2}  "
                          f"TTFT={row['ttft_ms']:.2f} ms  {row['generated_tokens_per_s']:.1f} tokens/s", flush=True)
        del model, layers

    report = {
        "environment": {
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
            "device_type": device.type,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "amp_dtype": amp.dtype_name,
            "tf32_enabled": amp.tf32_enabled,
            "cpu_threads": torch.get_num_threads(),
        },
        "setup": {
            "data_path": str(args.data_path),
            "seed": args.seed,
            "prompt_offsets_in_validation_split": starts.tolist(),
            "new_tokens": args.new_tokens,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "temperature": 0.0,
            "kv_cache": False,
            "compile": False,
            "drop_tokens": False,
            "checkpoints": checkpoints,
        },
        "backend_checks": checks,
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.plot:
        plot_throughput(rows, args.plot)


if __name__ == "__main__":
    main()
