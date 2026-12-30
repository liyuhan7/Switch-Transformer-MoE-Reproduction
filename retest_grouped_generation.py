"""Compare capacity, original grouped, and optimized grouped generation on L4."""

import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import time
from types import MethodType

import numpy as np
import torch

from data.dataset import load_tiny_shakespeare
from evaluate import load_model_from_checkpoint
from models.expert import can_use_native_grouped_mm
from models.switch_ffn import SwitchFeedForward

BASE_SOURCE_SHA256 = "10054bec1c27dec29d149c95347d9fe761306669459efa6d324ec838b62a0d18"
CHECKPOINT_SHA256 = "1a70589b86a30184426b3d60c8233f1b4d54a5975c8456439dd1911226f050dc"
PROMPT_OFFSETS = np.array([
    48940, 9952, 10502, 82052, 77768, 72992, 58712, 84884,
    87665, 80015, 48287, 9584, 95746, 108802, 86304, 22467,
])
VARIANTS = ("capacity", "grouped_original", "grouped_optimized")
ORDERS = tuple(permutations(VARIANTS))
METRICS = ("ttft_ms", "tokens_per_second", "peak_mib")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--original-source", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, default=Path("data/raw/input.txt"))
    parser.add_argument("--output", type=Path, default=Path("outputs/r2_grouped_generation.json"))
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=20)
    args = parser.parse_args()
    if args.warmups < 1 or args.rounds < 1:
        parser.error("Warmups and rounds must be positive.")
    return args


def load_original_dispatch(path):
    source = path.read_bytes()
    if sha256(source).hexdigest() != BASE_SOURCE_SHA256:
        raise ValueError("Original source must match models/switch_ffn.py at b5b8268.")
    namespace = {"__name__": "models.switch_ffn", "__package__": "models"}
    exec(compile(source, str(path), "exec"), namespace)
    return namespace["SwitchFeedForward"]._execute_grouped


def set_variant(layers, variant, original_dispatch):
    dispatch = original_dispatch if variant == "grouped_original" else SwitchFeedForward._execute_grouped
    for layer in layers:
        layer.moe_impl = "capacity" if variant == "capacity" else "grouped"
        layer._execute_grouped = MethodType(dispatch, layer)


def check_outputs(model, layers, inputs, new_tokens, original_dispatch, amp):
    logits = {}
    continuations = {}
    previous = model.set_drop_tokens(False)
    try:
        for variant in VARIANTS:
            set_variant(layers, variant, original_dispatch)
            with torch.autocast(**amp):
                logits[variant] = model(inputs).logits[:, -1, :].float().cpu()
                seq = model.generate(inputs, max_new_tokens=new_tokens, temperature=0.0)
                continuations[variant] = seq[:, inputs.shape[1]:].cpu()
    finally:
        model.restore_drop_tokens(previous)
    baseline = "grouped_original"
    comparisons = {}
    for variant in ("capacity", "grouped_optimized"):
        comparisons[variant] = {
            "first_step_max_abs_logit_diff": (logits[variant] - logits[baseline]).abs().max().item(),
            "first_step_argmax_matches": int((logits[variant].argmax(-1) == logits[baseline].argmax(-1)).sum()),
            "exact_continuation_matches": int((continuations[variant] == continuations[baseline]).all(-1).sum()),
        }
    optimized = comparisons["grouped_optimized"]
    if optimized["first_step_max_abs_logit_diff"] != 0 or optimized["exact_continuation_matches"] != len(inputs):
        raise RuntimeError(f"Grouped equivalence failed for inputs shaped {tuple(inputs.shape)}: {optimized}")
    return comparisons


def time_generation(generate, new_tokens):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    generate(new_tokens)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return elapsed, torch.cuda.max_memory_allocated() / 1024**2


def quartiles(values):
    q1, median, q3 = map(float, np.percentile(values, [25, 50, 75]))
    return dict(q1=q1, median=median, q3=q3, iqr=q3 - q1)


def summarize(samples):
    return {
        variant: {
            metric: quartiles([sample["measurements"][variant][metric] for sample in samples])
            for metric in METRICS
        }
        for variant in VARIANTS
    }


@torch.inference_mode()
def main():
    args = parse_args()
    if not torch.cuda.is_available() or "L4" not in torch.cuda.get_device_name():
        raise RuntimeError("This benchmark requires an NVIDIA L4.")
    checkpoint_hash = sha256(args.checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA-256 does not match the previous R2 L4 experiments.")
    original_dispatch = load_original_dispatch(args.original_source)
    model, checkpoint = load_model_from_checkpoint(args.checkpoint, torch.device("cpu"))
    if checkpoint.get("run_id") != "R2" or model.cfg.top_k != 1:
        raise ValueError("Expected R2 with Top-1 routing.")
    del checkpoint
    model.cuda().eval()
    layers = model.switch_layers()
    probe = torch.empty((1, model.cfg.d_model), device="cuda", dtype=torch.bfloat16)
    if not can_use_native_grouped_mm(probe, layers[0].experts.w1):
        raise RuntimeError("Expected native grouped GEMM on L4 with BF16.")
    del probe
    val_ids = load_tiny_shakespeare(args.data_path).val_ids
    prompts = torch.as_tensor(val_ids[PROMPT_OFFSETS[:, None] + np.arange(32)], device="cuda")
    amp = dict(device_type="cuda", dtype=torch.bfloat16)
    new_tokens = 32
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "checkpoint_sha256": checkpoint_hash,
        "original_source_sha256": BASE_SOURCE_SHA256,
        "optimized_source_sha256": sha256(Path(__file__).with_name("models").joinpath("switch_ffn.py").read_bytes()).hexdigest(),
        "precision": "bf16",
        "new_tokens": new_tokens,
        "prompt_offsets": PROMPT_OFFSETS.tolist(),
        "warmups": args.warmups,
        "rounds": args.rounds,
        "configurations": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for batch in (1, 4, 16):
        for length in (16, 32):
            inputs = prompts[:batch, :length].contiguous()
            checks = check_outputs(model, layers, inputs, new_tokens, original_dispatch, amp)

            def generate(count):
                with torch.autocast(**amp):
                    model.generate(inputs, max_new_tokens=count, temperature=0.0)

            for variant in VARIANTS:
                set_variant(layers, variant, original_dispatch)
                for _ in range(args.warmups):
                    generate(1)
                    generate(new_tokens)
            samples = []
            for index in range(args.rounds):
                order = ORDERS[index % len(ORDERS)]
                measurements = {}
                for variant in order:
                    set_variant(layers, variant, original_dispatch)
                    first, _ = time_generation(generate, 1)
                    full, peak = time_generation(generate, new_tokens)
                    measurements[variant] = dict(
                        ttft_ms=first * 1000, generation_seconds=full,
                        tokens_per_second=batch * new_tokens / full, peak_mib=peak,
                    )
                samples.append(dict(round=index + 1, order=order, measurements=measurements))
            result = {
                "batch": batch,
                "prompt_length": length,
                "comparisons_against_grouped_original": checks,
                "summary": summarize(samples),
                "optimized_over_original_throughput": quartiles([
                    sample["measurements"]["grouped_optimized"]["tokens_per_second"]
                    / sample["measurements"]["grouped_original"]["tokens_per_second"]
                    for sample in samples
                ]),
                "samples": samples,
            }
            report["configurations"].append(result)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"B={batch} L={length} " + json.dumps({k: v for k, v in result.items() if k != "samples"}), flush=True)


if __name__ == "__main__":
    main()
