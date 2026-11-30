"""Generate publication-quality figures for the smollm3-stieltjes research direction."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_json(path: Path) -> dict | None:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def plot_qd_sweep(probe_path: Path, out_path: Path) -> bool:
    data = _load_json(probe_path)
    if not data or "gaps_qd" not in data:
        return False
    gq = data["gaps_qd"]
    sm_loss = gq["native_softmax_arxiv4k_loss"]
    sweep = gq["qd_sweep"]

    labels = [str(r["d"]) if r["d"] is not None else "dense" for r in sweep]
    xs = np.arange(len(labels))
    losses = [r["loss_4k"] for r in sweep]
    deltas = [r["delta_vs_softmax"] for r in sweep]
    sups = [r["mean_support_tail"] for r in sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)

    # Panel A: Zero-shot ArXiv 4k loss & delta vs d
    ax1.axhline(sm_loss, color="#2b5c8f", linestyle="--", linewidth=1.6, label=f"Native softmax ({sm_loss:.4f})")
    ax1.plot(xs, losses, marker="o", linewidth=2.0, color="#c84b31", label="Zero-shot wStieltjes (q=3, 9 NoPE)")
    for x, y, dlt in zip(xs, losses, deltas):
        ax1.annotate(f"{dlt:+.3f}", (x, y), textcoords="offset points", xytext=(0, 7),
                     ha="center", fontsize=8, color="#333333")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Window width d (q=3, s0=1.0)")
    ax1.set_ylabel("ArXiv 4k NLL (nats/tok, 16 docs)")
    ax1.set_title("SmolLM3-3B-Base Zero-Shot Window Sweep (9 NoPE)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(frameon=True, fontsize=8.5)
    ax1.set_ylim(sm_loss - 0.03, max(losses) + 0.08)

    # Panel B: Effective tail support (log scale) vs d
    sm_sup_4k = gq["native_score_gaps"]["4096"]["mean_across_nope9"]["softmax_eff_support"]
    ax2.axhline(sm_sup_4k, color="#2b5c8f", linestyle="--", linewidth=1.6,
                label=f"Softmax exp(H) @4k ({sm_sup_4k:.0f})")
    ax2.bar(xs, sups, color="#52796f", alpha=0.85, label="wStieltjes tail support (nnz)")
    ax2.set_yscale("log")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Window width d (q=3, s0=1.0)")
    ax2.set_ylabel("Mean Non-Zero Keys at Tail (log scale)")
    ax2.set_title("NoPE Tail Attention Support @ L=4096")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return True


def _discover_model_dirs(results_root: Path) -> list[tuple[str, Path]]:
    """Find all evaluated model directories containing arxiv_64k.json / pg19_64k.json / niah.json."""
    found: dict[str, Path] = {}
    for p in sorted(results_root.rglob("*.json")):
        if p.name in ("arxiv_64k.json", "pg19_64k.json", "niah.json", "mk_niah.json"):
            d = p.parent
            label = d.name
            found[label] = d
    # Put native_softmax_zero_shot first
    ordered = []
    if "native_softmax_zero_shot" in found:
        ordered.append(("native_softmax_zero_shot", found.pop("native_softmax_zero_shot")))
    for k in sorted(found):
        ordered.append((k, found[k]))
    return ordered


def plot_ppl_vs_length(results_root: Path, out_path: Path) -> bool:
    models = _discover_model_dirs(results_root)
    if not models:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    plotted_any = False

    colors = ["#2b5c8f", "#52796f", "#c84b31", "#e09f3e", "#7b2cbf", "#d90429"]
    markers = ["o", "s", "^", "D", "v", "P"]

    for i, (label, mdir) in enumerate(models):
        c = colors[i % len(colors)]
        m = markers[i % len(markers)]
        ls = "--" if "zero_shot" in label else "-"

        ax_data = _load_json(mdir / "arxiv_64k.json")
        if ax_data and "lengths" in ax_data:
            lens = sorted(int(k) for k in ax_data["lengths"])
            vals = [ax_data["lengths"][str(L)]["val_loss"] for L in lens]
            ax1.plot([L / 1024 for L in lens], vals, marker=m, linestyle=ls, linewidth=2.0, color=c, label=label)
            plotted_any = True

        pg_data = _load_json(mdir / "pg19_64k.json")
        pg_128 = _load_json(mdir / "pg19_128k_yarn.json")
        if pg_data and "lengths" in pg_data:
            merged = dict(pg_data["lengths"])
            if pg_128 and "lengths" in pg_128:
                merged.update(pg_128["lengths"])
            lens = sorted(int(k) for k in merged)
            vals = [merged[str(L)]["val_loss"] for L in lens]
            ax2.plot([L / 1024 for L in lens], vals, marker=m, linestyle=ls, linewidth=2.0, color=c, label=label)
            plotted_any = True

    if not plotted_any:
        plt.close(fig)
        return False

    for ax, title in ((ax1, "ArXiv Long-Doc Loss (32 docs)"), (ax2, "PG-19 Long-Doc Loss (32 docs / 18 @128k)")):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Sequence Length (k tokens)")
        ax.set_ylabel("NLL Loss (nats/tok)")
        ax.set_title(f"SmolLM3-3B-Base: {title}")
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return True


def plot_niah_vs_length(results_root: Path, out_path: Path) -> bool:
    models = _discover_model_dirs(results_root)
    if not models:
        return False

    has_mk = any((mdir / "mk_niah.json").exists() for _, mdir in models)
    ncols = 2 if has_mk else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 4.4), dpi=160)
    if ncols == 1:
        axes = [axes]

    colors = ["#2b5c8f", "#52796f", "#c84b31", "#e09f3e", "#7b2cbf", "#d90429"]
    markers = ["o", "s", "^", "D", "v", "P"]
    plotted = False

    for i, (label, mdir) in enumerate(models):
        c = colors[i % len(colors)]
        m = markers[i % len(markers)]
        ls = "--" if "zero_shot" in label else "-"

        s_data = _load_json(mdir / "niah.json")
        s_yarn = _load_json(mdir / "niah_yarn.json")
        if s_data and "lengths" in s_data:
            merged = dict(s_data["lengths"])
            if s_yarn and "lengths" in s_yarn:
                merged.update(s_yarn["lengths"])
            lens = sorted(int(k) for k in merged)
            accs = [merged[str(L)]["acc_pct"] for L in lens]
            axes[0].plot([L / 1024 for L in lens], accs, marker=m, linestyle=ls, linewidth=2.0, color=c, label=label)
            plotted = True

        if has_mk:
            mk_data = _load_json(mdir / "mk_niah.json")
            if mk_data and "lengths" in mk_data:
                lens = sorted(int(k) for k in mk_data["lengths"])
                accs = [mk_data["lengths"][str(L)]["acc_pct"] for L in lens]
                axes[1].plot([L / 1024 for L in lens], accs, marker=m, linestyle=ls, linewidth=2.0, color=c, label=label)
                plotted = True

    if not plotted:
        plt.close(fig)
        return False

    axes[0].set_xscale("log", base=2)
    axes[0].set_ylim(-5, 105)
    axes[0].set_xlabel("Context Length (k tokens)")
    axes[0].set_ylabel("Passkey Retrieval Accuracy (%)")
    axes[0].set_title("SmolLM3-3B-Base: Single-Needle NIAH")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(frameon=True, fontsize=8.5)

    if has_mk:
        axes[1].set_xscale("log", base=2)
        axes[1].set_ylim(-5, 105)
        axes[1].set_xlabel("Context Length (k tokens)")
        axes[1].set_ylabel("Passkey Retrieval Accuracy (%)")
        axes[1].set_title("SmolLM3-3B-Base: Multi-Key Distractor NIAH")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_dir", default="research/experiments/smollm3-stieltjes")
    args = p.parse_args()
    exp_dir = Path(args.exp_dir)
    res_dir = exp_dir / "results"
    fig_dir = exp_dir / "figures"

    # Find probe_e001.json
    probes = sorted(res_dir.rglob("probe_e001.json"))
    if probes:
        if plot_qd_sweep(probes[-1], fig_dir / "smollm3_qd_sweep.png"):
            print(f"Wrote {fig_dir / 'smollm3_qd_sweep.png'}")
    if plot_ppl_vs_length(res_dir, fig_dir / "smollm3_ppl_vs_length.png"):
        print(f"Wrote {fig_dir / 'smollm3_ppl_vs_length.png'}")
    if plot_niah_vs_length(res_dir, fig_dir / "smollm3_niah_vs_length.png"):
        print(f"Wrote {fig_dir / 'smollm3_niah_vs_length.png'}")


if __name__ == "__main__":
    main()
