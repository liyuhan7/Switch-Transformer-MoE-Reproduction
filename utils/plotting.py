from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from configs.config import get_preset
from utils.metrics import JSONLLogger, estimate_model_stats


def _load_run_records(logs_dir: Path, run_id: str, seed: int = 42) -> list[dict[str, Any]]:
    path = logs_dir / f"{run_id}_s{seed}.jsonl"
    if not path.exists():
        return []
    return JSONLLogger(path).read_all()


def _best_val_record(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    vals = [r for r in records if r.get("split") == "val"]
    if not vals:
        return None
    return min(vals, key=lambda r: float(r["ce_loss"]))


def plot_fig1_architecture(out_path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), dpi=200)
    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
    # Extra left margin on the Switch panel so the overflow-passthrough annotation
    # has clear space instead of colliding with Expert 1.
    axes[1].set_xlim(-3.0, 10.0)

    def box(
        ax: Any,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        fc: str,
        ec: str = "#334155",
        fs: float = 9.5,
    ) -> None:
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.2", facecolor=fc, edgecolor=ec, lw=1.4
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#0f172a")

    def arrow(ax: Any, x0: float, y0: float, x1: float, y1: float, **kwargs: Any) -> None:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.4, **kwargs))

    # Left: Dense Transformer Block
    ax0 = axes[0]
    ax0.set_title("Dense Transformer Block", fontsize=12, fontweight="bold", pad=10)
    box(ax0, 3.0, 0.7, 4.0, 0.9, "Input x  [B, S, D]", "#e2e8f0")
    box(ax0, 2.5, 2.3, 5.0, 1.1, "LN + Causal Self-Attention\n+ Residual", "#dbeafe")
    box(ax0, 2.5, 4.3, 5.0, 0.9, "LayerNorm", "#f1f5f9")
    box(ax0, 2.5, 5.9, 5.0, 1.4, "Single Dense FFN\n(all tokens share weights)", "#fef3c7")
    box(ax0, 3.0, 8.2, 4.0, 0.9, "Residual Add -> Output", "#dcfce7")
    arrow(ax0, 5.0, 1.6, 5.0, 2.3, color="#334155")
    arrow(ax0, 5.0, 3.4, 5.0, 4.3, color="#334155")
    arrow(ax0, 5.0, 5.2, 5.0, 5.9, color="#334155")
    arrow(ax0, 5.0, 7.3, 5.0, 8.2, color="#334155")
    ax0.annotate("", xy=(3.0, 8.65), xytext=(2.5, 3.85), arrowprops=dict(arrowstyle="->", lw=1.2, ls="--", connectionstyle="arc3,rad=-0.35", color="#64748b"))
    ax0.text(0.6, 6.2, "Residual", fontsize=8.5, color="#475569")

    # Right: Switch Transformer Block
    ax1 = axes[1]
    ax1.set_title("Switch Transformer Block (Top-1 MoE)", fontsize=12, fontweight="bold", pad=10)
    box(ax1, 3.0, 0.5, 4.0, 0.8, "Input x  [B, S, D] -> [T, D]", "#e2e8f0")
    box(ax1, 2.5, 1.8, 5.0, 0.9, "LN + Causal Self-Attention\n+ Residual", "#dbeafe", fs=8.8)
    box(ax1, 2.5, 3.2, 5.0, 0.9, "FP32 Router (Jitter + Softmax)\nTop-1 + First-Come Capacity C", "#ede9fe")
    box(ax1, 8.0, 3.2, 1.8, 0.9, "Aux Loss\n(pre-drop)", "#fee2e2", ec="#b91c1c")
    for idx in range(4):
        box(ax1, 0.6 + idx * 2.25, 5.0, 1.9, 1.1, f"Expert {idx + 1}\n[C slots, bmm]", "#fef3c7", fs=8.5)
    box(ax1, 2.3, 6.9, 5.4, 0.85, "Gather * Gate  (dropped -> 0)", "#ffedd5")
    box(ax1, 2.8, 8.4, 4.4, 0.85, "Residual Add -> Output", "#dcfce7")

    arrow(ax1, 5.0, 1.3, 5.0, 1.8, color="#334155")
    arrow(ax1, 5.0, 2.7, 5.0, 3.2, color="#334155")
    arrow(ax1, 7.5, 3.65, 8.0, 3.65, color="#b91c1c")
    for idx in range(4):
        cx = 1.55 + idx * 2.25
        arrow(ax1, 5.0, 4.1, cx, 5.0, color="#334155")
        arrow(ax1, cx, 6.1, 5.0, 6.9, color="#334155")
    arrow(ax1, 5.0, 7.75, 5.0, 8.4, color="#334155")
    ax1.annotate(
        "",
        xy=(2.45, 8.30),
        xytext=(-1.15, 2.75),
        arrowprops=dict(arrowstyle="->", lw=1.3, ls="--", connectionstyle="arc3,rad=-0.12", color="#dc2626"),
    )
    ax1.text(
        -2.95,
        4.10,
        "Overflow tokens skip\nexpert compute (y = 0),\nthen pass via residual",
        fontsize=7.5,
        color="#b91c1c",
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_e1_curves(logs_dir: Path, out_path: Path, seed: int = 42) -> bool:
    import matplotlib.pyplot as plt

    runs = [("R0", "Dense (d_ff=256)"), ("R1", "Dense-Wide (d_ff=1024)"), ("R2", "Switch MoE-4")]
    loaded = [(rid, label, _load_run_records(logs_dir, rid, seed)) for rid, label, in runs]
    if not any(recs for _, _, recs in loaded):
        return False

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), dpi=200)
    for rid, label, recs in loaded:
        if not recs:
            continue
        tr = [r for r in recs if r["split"] == "train"]
        va = [r for r in recs if r["split"] == "val"]
        if tr:
            axes[0].plot([r["step"] for r in tr], [r["ce_loss"] for r in tr], label=label)
        if va:
            axes[1].plot([r["step"] for r in va], [r["ce_loss"] for r in va], marker="o", ms=3, label=label)
    axes[0].set_title("Train Cross-Entropy Loss (E1)")
    axes[1].set_title("Validation Cross-Entropy Loss (E1)")
    for ax in axes:
        ax.set_xlabel("Step")
        ax.set_ylabel("CE Loss (nats)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_fig3_expert_scaling(logs_dir: Path, out_path: Path, seed: int = 42) -> bool:
    import matplotlib.pyplot as plt

    order = [("R0", "Dense"), ("R3", "MoE-2"), ("R2", "MoE-4"), ("R4", "MoE-8"), ("R1", "Dense-Wide")]
    labels, ppls, params_m, mflops = [], [], [], []
    for rid, name in order:
        best = _best_val_record(_load_run_records(logs_dir, rid, seed))
        if best is None:
            continue
        st = estimate_model_stats(get_preset(rid).model)
        labels.append(name)
        ppls.append(float(best["ppl"]))
        params_m.append(st.total_params / 1e6)
        mflops.append(st.forward_flops_per_token / 1e6)
    if not labels:
        return False

    x = np.arange(len(labels))
    fig, ax1 = plt.subplots(figsize=(8.5, 4.5), dpi=200)
    bars = ax1.bar(x, ppls, width=0.5, color="#3b82f6", alpha=0.85, label="Best Val PPL (lower is better)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Validation Perplexity")
    ax1.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, ppls):
        ax1.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)

    ax2 = ax1.twinx()
    ax2.plot(x, params_m, color="#ef4444", marker="s", lw=1.8, label="Total Params (M)")
    ax2.plot(x, mflops, color="#10b981", marker="^", lw=1.8, ls="--", label="Effective MFLOPs/tok")
    ax2.set_ylabel("Params (M) / MFLOPs per token")

    ax1.set_ylim(0.0, max(ppls) * 1.12)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(
        h1 + h2,
        l1 + l2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=True,
        fontsize=8.5,
    )
    ax1.set_title("Validation PPL vs Total Parameters & Effective FLOPs (E1 / E2)", pad=28)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_fig4_load_heatmap(logs_dir: Path, out_path: Path, seed: int = 42) -> bool:
    import matplotlib.pyplot as plt

    best = _best_val_record(_load_run_records(logs_dir, "R2", seed))
    if best is None or not best.get("expert_fracs"):
        return False

    mat = np.asarray(best["expert_fracs"], dtype=np.float64) * 100.0
    n_layers, n_experts = mat.shape
    ideal = 100.0 / n_experts

    fig, ax = plt.subplots(figsize=(6.8, 4.5), dpi=200)
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(50.0, float(mat.max())))
    ax.set_xticks(range(n_experts))
    ax.set_xticklabels([f"Expert {i+1}" for i in range(n_experts)])
    ax.set_yticks(range(n_layers))
    ax.set_yticklabels([f"Layer {i+1}" for i in range(n_layers)])
    for i in range(n_layers):
        for j in range(n_experts):
            ax.text(j, i, f"{mat[i, j]:.1f}%", ha="center", va="center", fontsize=8.5, color="#0f172a")
    fig.colorbar(im, ax=ax, label="Routed Token Share (%)")
    ax.set_title(f"R2 Validation Expert Load Distribution (Ideal = {ideal:.1f}%)")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_fig5_load_balance_ablation(logs_dir: Path, out_path: Path, seed: int = 42) -> bool:
    import matplotlib.pyplot as plt

    configs = [("R5", "alpha=0"), ("R6", "alpha=0.001"), ("R2", "alpha=0.01"), ("R7", "alpha=0.1")]
    loaded = [(rid, lbl, _load_run_records(logs_dir, rid, seed)) for rid, lbl in configs]
    if not any(recs for _, _, recs in loaded):
        return False

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=200)
    # Panel 1: mean expert distribution across layers at best val
    width = 0.2
    x_exp = np.arange(4)
    for idx, (rid, lbl, recs) in enumerate(loaded):
        best = _best_val_record(recs)
        if best and best.get("expert_fracs"):
            mean_fracs = np.asarray(best["expert_fracs"]).mean(axis=0) * 100.0
            axes[0].bar(x_exp + (idx - 1.5) * width, mean_fracs, width=width, label=lbl)
    axes[0].axhline(25.0, color="#64748b", ls="--", lw=1.2)
    axes[0].set_xticks(x_exp)
    axes[0].set_xticklabels([f"E{i+1}" for i in range(4)])
    axes[0].set_ylabel("Mean Token Share (%)")
    axes[0].set_title("Expert Utilization (Best Val)")
    axes[0].legend(fontsize=8)

    # Panel 2: CV over training
    for rid, lbl, recs in loaded:
        tr = [r for r in recs if r["split"] == "train"]
        if tr:
            axes[1].plot([r["step"] for r in tr], [r["cv"] for r in tr], label=lbl)
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Load CV (lower = balanced)")
    axes[1].set_title("Routing Load CV During Training")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    # Panel 3: Best Val PPL
    lbls, ppls = [], []
    for rid, lbl, recs in loaded:
        best = _best_val_record(recs)
        if best:
            lbls.append(lbl)
            ppls.append(float(best["ppl"]))
    if lbls:
        bars = axes[2].bar(lbls, ppls, color="#6366f1", width=0.5)
        for bar, v in zip(bars, ppls):
            axes[2].text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
        axes[2].set_ylim(0.0, max(ppls) * 1.13)
    axes[2].set_ylabel("Best Val PPL")
    axes[2].set_title("Validation PPL vs alpha (E3)")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_fig6_capacity_factor(logs_dir: Path, out_path: Path, seed: int = 42) -> bool:
    import matplotlib.pyplot as plt

    cf_runs = [("R8", 1.0), ("R2", 1.2), ("R9", 1.5), ("R10", 2.0)]
    cfs, drops, utils, ppls = [], [], [], []
    for rid, cf in cf_runs:
        best = _best_val_record(_load_run_records(logs_dir, rid, seed))
        if best is None:
            continue
        cfs.append(cf)
        drops.append(float(best["drop_rate"]) * 100.0)
        utils.append(float(best["slot_utilization"]) * 100.0)
        ppls.append(float(best["ppl"]))
    if not cfs:
        return False

    fig, ax1 = plt.subplots(figsize=(8.2, 4.5), dpi=200)
    ax1.plot(cfs, drops, marker="o", color="#ef4444", lw=2.0, label="Val Drop Rate (%)")
    ax1.plot(cfs, utils, marker="s", color="#0ea5e9", lw=2.0, label="Slot Utilization (%)")
    ax1.set_xlabel("Capacity Factor F")
    ax1.set_ylabel("Percentage (%)")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(cfs, ppls, marker="^", color="#10b981", lw=2.0, ls="--", label="Val PPL (eval F=train F)")

    # Optional eval_capacity_factor=2.0 overlay from E4 decomposition
    cf2_path = logs_dir / "e4_eval_cf2.json"
    if cf2_path.exists():
        cf2_data = json.loads(cf2_path.read_text(encoding="utf-8"))
        cf2_map = {item["run_id"]: float(item["ppl"]) for item in cf2_data}
        x2, y2 = [], []
        for rid, cf in cf_runs:
            if rid in cf2_map:
                x2.append(cf)
                y2.append(cf2_map[rid])
        if x2:
            ax2.plot(x2, y2, marker="D", color="#8b5cf6", lw=1.8, ls=":", label="Val PPL (eval F=2.0)")

    ax2.set_ylabel("Validation Perplexity")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="best", fontsize=8.5)
    ax1.set_title("Capacity Factor Trade-off: Drop Rate, Slot Utilization & Val PPL (E4)")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_fig7_benchmark(logs_dir: Path, out_path: Path) -> bool:
    import matplotlib.pyplot as plt

    bench_path = logs_dir / "benchmark.json"
    if not bench_path.exists():
        return False
    payload = json.loads(bench_path.read_text(encoding="utf-8"))
    all_results = payload.get("results", [])
    results = [r for r in all_results if r.get("suite", "core") == "core"]
    if not results:
        return False

    labels = [r["label"] for r in results]
    ms = [float(r["step_time_ms"]) for r in results]
    tps = [float(r["tokens_per_sec"]) / 1e3 for r in results]
    mem = [float(r["peak_mem_mb"]) for r in results]
    y = np.arange(len(labels))

    fig, axes = plt.subplots(1, 3, figsize=(15, max(4.2, 0.42 * len(labels))), dpi=200, sharey=True)
    axes[0].barh(y, ms, color="#3b82f6")
    axes[0].set_xlabel("Step Time (ms, lower is better)")
    axes[0].set_title("Latency")

    axes[1].barh(y, tps, color="#10b981")
    axes[1].set_xlabel("Throughput (k tokens/sec)")
    axes[1].set_title("Throughput")

    axes[2].barh(y, mem, color="#f59e0b")
    axes[2].set_xlabel("Peak VRAM (MB)")
    axes[2].set_title("Peak Memory")

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].invert_yaxis()
    for ax in axes:
        ax.grid(axis="x", alpha=0.3)

    hw = payload.get("gpu_name") or payload.get("device", "unknown")
    amp_tag = payload.get("amp_dtype", "")
    title = f"Single-GPU Benchmark ({hw}" + (f", {amp_tag}" if amp_tag else "") + ")"
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_fig8_scale_crossover(logs_dir: Path, out_path: Path) -> bool:
    import matplotlib.pyplot as plt

    bench_path = logs_dir / "benchmark.json"
    if not bench_path.exists():
        return False
    payload = json.loads(bench_path.read_text(encoding="utf-8"))
    scale_rows = [r for r in payload.get("results", []) if r.get("suite") == "scale"]
    if not scale_rows:
        return False

    tiers = list(dict.fromkeys(r["tier"] for r in scale_rows))
    series_keys = [
        ("Dense", "#64748b", "o"),
        ("Dense-Wide (4x)", "#ef4444", "s"),
        ("MoE-4 (capacity)", "#3b82f6", "^"),
        ("MoE-4 (grouped)", "#10b981", "D"),
    ]
    ms_by_series: dict[str, list[float]] = {k: [] for k, _, _ in series_keys}
    for tier in tiers:
        by_lbl = {r["label"]: r for r in scale_rows if r["tier"] == tier}
        for name, _, _ in series_keys:
            row = by_lbl.get(f"[{tier}] {name}")
            ms_by_series[name].append(float(row["step_time_ms"]) if row else float("nan"))

    x = np.arange(len(tiers))
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=200)
    for name, color, marker in series_keys:
        axes[0].plot(x, ms_by_series[name], marker=marker, color=color, lw=2.0, label=name)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(tiers)
    axes[0].set_xlabel("Model Width Tier (6 layers, seq_len=128)")
    axes[0].set_ylabel("Step Time (ms, lower is better)")
    axes[0].set_title("Step Latency Across Width Scales")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    wide_ms = np.asarray(ms_by_series["Dense-Wide (4x)"], dtype=np.float64)
    cap_sp = wide_ms / np.asarray(ms_by_series["MoE-4 (capacity)"], dtype=np.float64)
    grp_sp = wide_ms / np.asarray(ms_by_series["MoE-4 (grouped)"], dtype=np.float64)
    axes[1].plot(x, cap_sp, marker="^", color="#3b82f6", lw=2.0, label="MoE-4 (capacity) vs Dense-Wide")
    axes[1].plot(x, grp_sp, marker="D", color="#10b981", lw=2.0, label="MoE-4 (grouped) vs Dense-Wide")
    axes[1].axhline(1.0, color="#ef4444", ls="--", lw=1.3, label="Parity (1.0x)")
    for xi, v in zip(x, cap_sp):
        if np.isfinite(v):
            axes[1].text(xi, v + 0.03, f"{v:.2f}x", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1d4ed8")
    for xi, v in zip(x, grp_sp):
        if np.isfinite(v):
            axes[1].text(xi, v - 0.04, f"{v:.2f}x", ha="center", va="top", fontsize=8.5, color="#065f46")
    axes[1].set_ylim(0.24, 1.38)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(tiers)
    axes[1].set_xlabel("Model Width Tier")
    axes[1].set_ylabel("Speedup over Param-Matched Dense-Wide (>1 = faster)")
    axes[1].set_title("Single-GPU Speedup Crossover")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="upper left", fontsize=8.5)

    hw = payload.get("gpu_name") or payload.get("device", "unknown")
    fig.suptitle(f"Width-Scaling Efficiency Crossover ({hw}, {payload.get('amp_dtype', '')})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_fig9_e6_ablation(logs_dir: Path, out_path: Path, seed: int = 42) -> bool:
    import matplotlib.pyplot as plt

    runs = [
        ("R2", "R2\ncapacity\nF=1.2"),
        ("R12", "R12\ngrp+shuf\nF=1.2"),
        ("R14", "R14\ngrp+shuf\nBF16 router"),
        ("R8", "R8\ncapacity\nF=1.0"),
        ("R13", "R13\ngrp+shuf\nF=1.0"),
    ]
    labels, ppls, drops = [], [], []
    has_e6 = False
    for rid, lbl in runs:
        best = _best_val_record(_load_run_records(logs_dir, rid, seed))
        if best is None:
            continue
        if rid in ("R12", "R13", "R14"):
            has_e6 = True
        labels.append(lbl)
        ppls.append(float(best["ppl"]))
        drops.append(float(best["drop_rate"]) * 100.0)
    if not has_e6:
        return False

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5), dpi=200)
    b0 = axes[0].bar(x, ppls, color="#3b82f6", width=0.52)
    for bar, v in zip(b0, ppls):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_ylim(0.0, max(ppls) * 1.13)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylabel("Best Val PPL")
    axes[0].set_title("Validation PPL Comparison (E6)")
    axes[0].grid(axis="y", alpha=0.3)

    b1 = axes[1].bar(x, drops, color="#f59e0b", width=0.52)
    for bar, v in zip(b1, drops):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_ylim(0.0, max(drops) * 1.16)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylabel("Val Token Drop Rate (%)")
    axes[1].set_title("Validation Drop Rate (E6)")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_fig10_compile_comparison(logs_dir: Path, out_path: Path) -> bool:
    import matplotlib.pyplot as plt

    eager_path = logs_dir / "benchmark.json"
    comp_path = logs_dir / "benchmark_compiled.json"
    if not (eager_path.exists() and comp_path.exists()):
        return False

    eager_payload = json.loads(eager_path.read_text(encoding="utf-8"))
    comp_payload = json.loads(comp_path.read_text(encoding="utf-8"))
    eager_rows = [r for r in eager_payload.get("results", []) if r.get("suite") == "scale"]
    comp_rows = [r for r in comp_payload.get("results", []) if r.get("suite") == "scale"]
    if not (eager_rows and comp_rows):
        return False

    tiers = list(dict.fromkeys(r["tier"] for r in eager_rows))
    series = [
        ("Dense", "#64748b", "o"),
        ("Dense-Wide (4x)", "#ef4444", "s"),
        ("MoE-4 (capacity)", "#3b82f6", "^"),
        ("MoE-4 (grouped)", "#10b981", "D"),
    ]
    eager_map = {r["label"]: float(r["step_time_ms"]) for r in eager_rows}
    comp_map = {r["label"]: float(r["step_time_ms"]) for r in comp_rows}

    x = np.arange(len(tiers))
    width = 0.20
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.8), dpi=200)

    # Panel 1: torch.compile relative speedup (Eager / Compiled)
    max_sp = 1.0
    for idx, (name, color, _) in enumerate(series):
        ratios = []
        for tier in tiers:
            lbl = f"[{tier}] {name}"
            e_ms = eager_map.get(lbl, float("nan"))
            c_ms = comp_map.get(lbl, float("nan"))
            ratios.append(e_ms / c_ms if np.isfinite(e_ms) and np.isfinite(c_ms) and c_ms > 0 else float("nan"))
        max_sp = max(max_sp, *(v for v in ratios if np.isfinite(v)))
        offset = (idx - 1.5) * width
        bars = axes[0].bar(x + offset, ratios, width=width, color=color, alpha=0.88, label=name)
        for bar, val in zip(bars, ratios):
            if np.isfinite(val):
                axes[0].text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.025,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                )
    axes[0].axhline(1.0, color="#0f172a", ls="--", lw=1.2, label="Parity (1.0x)")
    axes[0].set_ylim(0.0, max_sp * 1.18)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(tiers)
    axes[0].set_xlabel("Model Width Tier (6 layers, seq_len=128)")
    axes[0].set_ylabel("torch.compile Speedup (Eager / Compiled)")
    axes[0].set_title("Relative Speedup from torch.compile (>1 = faster)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8.0, ncol=2)

    # Panel 2: Step Latency Eager (solid) vs Compiled (dashed) for Wide & MoE-4
    all_lat: list[float] = []
    for name, color, marker in series[1:]:
        e_vals = [eager_map.get(f"[{t}] {name}", float("nan")) for t in tiers]
        c_vals = [comp_map.get(f"[{t}] {name}", float("nan")) for t in tiers]
        all_lat.extend(v for v in e_vals + c_vals if np.isfinite(v))
        axes[1].plot(x, e_vals, marker=marker, color=color, lw=2.0, ls="-", label=f"{name} (eager)")
        axes[1].plot(x, c_vals, marker=marker, color=color, lw=1.8, ls="--", alpha=0.82, label=f"{name} (compile)")
    axes[1].set_ylim(min(all_lat) * 0.75, max(all_lat) * 1.24)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(tiers)
    axes[1].set_xlabel("Model Width Tier")
    axes[1].set_ylabel("Step Time (ms, lower is better)")
    axes[1].set_title("Eager vs Compiled Step Latency")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="upper left", fontsize=7.8, ncol=2)

    hw = eager_payload.get("gpu_name") or eager_payload.get("device", "unknown")
    fig.suptitle(
        f"torch.compile Impact Across MoE Implementations ({hw}, {eager_payload.get('amp_dtype', '')})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def generate_all_figures(logs_dir: str | Path = "outputs/logs", out_dir: str | Path = "outputs/figures", seed: int = 42) -> list[Path]:
    logs_path = Path(logs_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    fig1 = out_path / "fig1_architecture.png"
    plot_fig1_architecture(fig1)
    generated.append(fig1)

    tasks = [
        ("fig2_e1_curves.png", lambda p: plot_fig2_e1_curves(logs_path, p, seed=seed)),
        ("fig3_expert_scaling.png", lambda p: plot_fig3_expert_scaling(logs_path, p, seed=seed)),
        ("fig4_load_heatmap.png", lambda p: plot_fig4_load_heatmap(logs_path, p, seed=seed)),
        ("fig5_load_balance_ablation.png", lambda p: plot_fig5_load_balance_ablation(logs_path, p, seed=seed)),
        ("fig6_capacity_factor.png", lambda p: plot_fig6_capacity_factor(logs_path, p, seed=seed)),
        ("fig7_benchmark.png", lambda p: plot_fig7_benchmark(logs_path, p)),
        ("fig8_l4_scale_crossover.png", lambda p: plot_fig8_scale_crossover(logs_path, p)),
        ("fig9_l4_e6_ablation.png", lambda p: plot_fig9_e6_ablation(logs_path, p, seed=seed)),
        ("fig10_l4_compile_comparison.png", lambda p: plot_fig10_compile_comparison(logs_path, p)),
    ]
    for filename, fn in tasks:
        target = out_path / filename
        if fn(target):
            generated.append(target)
        else:
            print(f"[plotting] Skipped {filename} (required logs not found in {logs_path})")
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all report figures from experiment logs.")
    parser.add_argument("--logs-dir", type=str, default="outputs/logs")
    parser.add_argument("--out-dir", type=str, default="outputs/figures")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paths = generate_all_figures(args.logs_dir, args.out_dir, seed=args.seed)
    print("Generated figures:")
    for p in paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
