from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from configs.config import ModelConfig
from data.dataset import iter_val_batches, load_tiny_shakespeare
from losses.load_balance import routing_diagnostics
from models.transformer import TransformerLM
from utils.amp import AmpDtypeName, resolve_amp_runtime, unwrap_model


def aggregate_layer_metrics(
    layer_counts: list[np.ndarray],
    drop_rates: list[float],
    slot_utils: list[float],
    aux_loss_mean: float,
) -> dict[str, Any]:
    """Aggregate per-layer routing statistics into scalar diagnostics and [L, N] fractions."""
    if not layer_counts:
        return {
            "aux_loss": 0.0,
            "drop_rate": 0.0,
            "slot_utilization": 0.0,
            "cv": 0.0,
            "max_to_mean": 0.0,
            "norm_entropy": 0.0,
            "expert_fracs": [],
        }

    expert_fracs: list[list[float]] = []
    cvs: list[float] = []
    max_to_means: list[float] = []
    entropies: list[float] = []

    for counts in layer_counts:
        total = float(counts.sum())
        fracs = (counts / total).tolist() if total > 0 else [0.0] * len(counts)
        expert_fracs.append([round(float(v), 6) for v in fracs])
        diag = routing_diagnostics(counts)
        cvs.append(diag["cv"])
        max_to_means.append(diag["max_to_mean"])
        entropies.append(diag["norm_entropy"])

    return {
        "aux_loss": float(aux_loss_mean),
        "drop_rate": float(np.mean(drop_rates)) if drop_rates else 0.0,
        "slot_utilization": float(np.mean(slot_utils)) if slot_utils else 0.0,
        "cv": float(np.mean(cvs)),
        "max_to_mean": float(np.mean(max_to_means)),
        "norm_entropy": float(np.mean(entropies)),
        "expert_fracs": expert_fracs,
    }


@torch.no_grad()
def evaluate_model(
    model: TransformerLM,
    val_ids: np.ndarray,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    use_amp: bool = True,
    amp_dtype: AmpDtypeName = "auto",
) -> dict[str, Any]:
    """Evaluate model across all fixed non-overlapping full validation batches."""
    raw_model = unwrap_model(model)
    was_training = raw_model.training
    raw_model.eval()
    amp = resolve_amp_runtime(device, amp_dtype=amp_dtype, use_amp=use_amp)

    total_ce = 0.0
    num_batches = 0
    aux_sum = 0.0
    drop_rates: list[float] = []
    slot_utils: list[float] = []
    layer_count_accum: list[np.ndarray] = []

    try:
        for x, y in iter_val_batches(val_ids, batch_size=batch_size, seq_len=seq_len, device=device):
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp.torch_dtype,
                enabled=amp.enabled,
            ):
                out = raw_model(x, targets=y, aux_loss_coef=0.0)

            assert out.ce_loss is not None
            total_ce += float(out.ce_loss.item())
            num_batches += 1

            if out.layer_stats:
                n_layers = len(out.layer_stats)
                aux_sum += float(out.aux_loss.item()) / n_layers
                if not layer_count_accum:
                    layer_count_accum = [
                        np.zeros_like(s.expert_counts.detach().cpu().numpy(), dtype=np.float64)
                        for s in out.layer_stats
                    ]
                for idx, st in enumerate(out.layer_stats):
                    layer_count_accum[idx] += st.expert_counts.detach().cpu().numpy()
                    drop_rates.append(st.drop_rate)
                    slot_utils.append(st.slot_utilization)
    finally:
        if was_training:
            raw_model.train()

    mean_ce = total_ce / max(1, num_batches)
    ppl = math.exp(min(mean_ce, 50.0))
    bpc = mean_ce / math.log(2.0)
    aux_mean = aux_sum / max(1, num_batches) if layer_count_accum else 0.0

    routing_summary = aggregate_layer_metrics(
        layer_counts=layer_count_accum,
        drop_rates=drop_rates,
        slot_utils=slot_utils,
        aux_loss_mean=aux_mean,
    )
    return {
        "ce_loss": mean_ce,
        "ppl": ppl,
        "bpc": bpc,
        "num_batches": num_batches,
        **routing_summary,
    }


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[TransformerLM, dict[str, Any]]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = TransformerLM(model_cfg).to(device)
    state_dict = ckpt["model_state_dict"]
    if any(k.startswith("_orig_mod.") for k in state_dict):
        state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    return model, ckpt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained Switch/Dense Transformer checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.pt)")
    parser.add_argument("--data-path", type=str, default="data/raw/input.txt")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-capacity-factor", type=float, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--amp-dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--save-json", type=str, default=None)
    parser.add_argument("--prompt", type=str, default=None, help="Optional text prompt for sampling")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    data = load_tiny_shakespeare(args.data_path)
    model, ckpt = load_model_from_checkpoint(args.checkpoint, device)

    if args.eval_capacity_factor is not None:
        model.set_eval_capacity_factor(args.eval_capacity_factor)

    metrics = evaluate_model(
        model=model,
        val_ids=data.val_ids,
        batch_size=args.batch_size,
        seq_len=model.cfg.seq_len,
        device=device,
        use_amp=not args.no_amp,
        amp_dtype=args.amp_dtype,
    )
    metrics["checkpoint"] = str(args.checkpoint)
    metrics["run_id"] = ckpt.get("run_id", "unknown")
    metrics["eval_capacity_factor"] = (
        args.eval_capacity_factor
        if args.eval_capacity_factor is not None
        else model.cfg.eval_capacity_factor or model.cfg.capacity_factor
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.prompt is not None:
        prompt_ids = data.tokenizer.encode(args.prompt)
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        gen = model.generate(
            idx,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print("\n--- Generated Sample ---")
        print(data.tokenizer.decode(gen[0].tolist()))


if __name__ == "__main__":
    main()
