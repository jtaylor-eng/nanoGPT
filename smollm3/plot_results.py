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


def _discover_model_dirs(results_root: Path) -> list[tuple[str, list[Path]]]:
    """Find all evaluated model directories containing full-suite eval JSONs, merging by model label."""
    found: dict[str, list[Path]] = {}
    for p in sorted(results_root.rglob("*.json")):
        if p.name in ("arxiv_64k.json", "pg19_64k.json", "pg19_128k_yarn.json", "niah.json", "mk_niah.json", "niah_yarn.json"):
            d = p.parent
            label = d.name
            dirs = found.setdefault(label, [])
            if d not in dirs:
                dirs.append(d)
    # Put native_softmax_zero_shot first, then native_softmax_lora, then Stieltjes rows
    ordered = []
    for priority in ("native_softmax_zero_shot", "native_softmax_lora"):
        if priority in found:
            ordered.append((priority, found.pop(priority)))
    for k in sorted(found):
        ordered.append((k, found[k]))
    return ordered


def _load_merged_json(dirs: list[Path], filename: str) -> dict | None:
    for d in reversed(dirs):
        data = _load_json(d / filename)
        if data is not None:
            return data
    return None


def plot_e003_probe(results_root: Path, out_path: Path) -> bool:
    e003_dir = results_root / "e003"
    if not e003_dir.exists():
        return False
    rows = [
        ("softmax_lr1e-4", "#2b5c8f", "--", "o"),
        ("wstieltjes_d8_lr5e-5", "#74a9cf", "-", "v"),
        ("wstieltjes_d8_lr1e-4", "#2a9d8f", "-", "s"),
        ("wstieltjes_d8_lr2e-4", "#52796f", ":", "D"),
        ("wstieltjes_d4_lr1e-4", "#e09f3e", "-", "^"),
        ("wstieltjes_d2_lr1e-4", "#c84b31", "-", "P"),
    ]
    available = [(r, c, ls, m) for r, c, ls, m in rows if (e003_dir / r / "metrics.jsonl").exists()]
    if len(available) < 2:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5), dpi=160)

    # Panel A: FineWeb val@8k learning curves (steps 0..200)
    for r, c, ls, m in available:
        steps, vals = [], []
        with open(e003_dir / r / "metrics.jsonl") as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("event") == "eval":
                    steps.append(rec["step"])
                    vals.append(rec["val_loss"])
        ax1.plot(steps, vals, color=c, linestyle=ls, marker=m, linewidth=2.0, markersize=5, label=r)
    ax1.set_xlabel("LoRA Step (32,768 tok/step, T=8192)")
    ax1.set_ylabel("FineWeb Val Loss @ 8k (nats/tok)")
    ax1.set_title("e003 Probe: FineWeb Val@8k Convergence (6.55M tok)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(frameon=True, fontsize=8)

    # Panel B: Per-position bucket delta vs softmax_lr1e-4 at L=32768 (ArXiv solid, PG-19 dashed)
    sm_arx = _load_json(e003_dir / "softmax_lr1e-4" / "arxiv_4k_32k.json")
    sm_pg = _load_json(e003_dir / "softmax_lr1e-4" / "pg19_4k_32k.json")
    if sm_arx and sm_pg:
        sm_arx_b = np.array(sm_arx["lengths"]["32768"]["bucket_loss"])
        sm_pg_b = np.array(sm_pg["lengths"]["32768"]["bucket_loss"])
        pos_k = (np.arange(len(sm_arx_b)) + 0.5) * (32.0 / len(sm_arx_b))
        ax2.axhline(0.0, color="#2b5c8f", linestyle="--", linewidth=1.2, alpha=0.8)
        for r, c, _, m in [
            ("wstieltjes_d8_lr1e-4", "#2a9d8f", "-", "s"),
            ("wstieltjes_d4_lr1e-4", "#e09f3e", "-", "^"),
            ("wstieltjes_d2_lr1e-4", "#c84b31", "-", "P"),
        ]:
            arx = _load_json(e003_dir / r / "arxiv_4k_32k.json")
            pg = _load_json(e003_dir / r / "pg19_4k_32k.json")
            if arx:
                b = np.array(arx["lengths"]["32768"]["bucket_loss"])
                ax2.plot(pos_k, b - sm_arx_b, color=c, linestyle="-", marker=m, markersize=4, linewidth=1.8, label=f"{r} (ArXiv)")
            if pg:
                b = np.array(pg["lengths"]["32768"]["bucket_loss"])
                ax2.plot(pos_k, b - sm_pg_b, color=c, linestyle="--", linewidth=1.6, alpha=0.85, label=f"{r} (PG-19)")
        ax2.axvline(8.0, color="#666666", linestyle=":", linewidth=1.2, label="Train length (8k)")
        ax2.set_xlabel("Token Position in 32k Document (k tokens)")
        ax2.set_ylabel("NLL Delta vs softmax_lr1e-4 (nats/tok)")
        ax2.set_title("e003 Probe: Per-Position Loss Delta @ L=32k (16 docs)")
        ax2.grid(True, alpha=0.3)
        ax2.legend(frameon=True, fontsize=7.5, ncol=2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return True


def plot_ppl_vs_length(results_root: Path, out_path: Path) -> bool:
    models = _discover_model_dirs(results_root)
    if not models:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    plotted_any = False

    colors = ["#2b5c8f", "#52796f", "#c84b31", "#e09f3e", "#7b2cbf", "#d90429", "#0077b6", "#2a9d8f"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    for i, (label, mdirs) in enumerate(models):
        c = colors[i % len(colors)]
        m = markers[i % len(markers)]
        ls = "--" if "zero_shot" in label else "-"

        ax_data = _load_merged_json(mdirs, "arxiv_64k.json")
        if ax_data and "lengths" in ax_data:
            lens = sorted(int(k) for k in ax_data["lengths"])
            vals = [ax_data["lengths"][str(L)]["val_loss"] for L in lens]
            ax1.plot([L / 1024 for L in lens], vals, marker=m, linestyle=ls, linewidth=2.0, color=c, label=label)
            plotted_any = True

        pg_data = _load_merged_json(mdirs, "pg19_64k.json")
        pg_128 = _load_merged_json(mdirs, "pg19_128k_yarn.json")
        if pg_data and "lengths" in pg_data:
            merged = dict(pg_data["lengths"])
            if pg_128 and "lengths" in pg_128:
                # Keep native 64k (32 docs) and append 128k YaRN (18 docs)
                if "131072" in pg_128["lengths"]:
                    merged["131072"] = pg_128["lengths"]["131072"]
            lens = sorted(int(k) for k in merged)
            vals = [merged[str(L)]["val_loss"] for L in lens]
            ax2.plot([L / 1024 for L in lens], vals, marker=m, linestyle=ls, linewidth=2.0, color=c, label=label)
            plotted_any = True

    if not plotted_any:
        plt.close(fig)
        return False

    for ax, title in ((ax1, "ArXiv Long-Doc Loss (32 docs)"), (ax2, "PG-19 Long-Doc Loss (32 docs / 18 @128k YaRN)")):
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

    has_mk = any(_load_merged_json(mdirs, "mk_niah.json") is not None for _, mdirs in models)
    ncols = 2 if has_mk else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 4.4), dpi=160)
    if ncols == 1:
        axes = [axes]

    colors = ["#2b5c8f", "#52796f", "#c84b31", "#e09f3e", "#7b2cbf", "#d90429", "#0077b6", "#2a9d8f"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    plotted = False

    for i, (label, mdirs) in enumerate(models):
        c = colors[i % len(colors)]
        m = markers[i % len(markers)]
        ls = "--" if "zero_shot" in label else "-"

        s_data = _load_merged_json(mdirs, "niah.json")
        s_yarn = _load_merged_json(mdirs, "niah_yarn.json")
        if s_data and "lengths" in s_data:
            merged = dict(s_data["lengths"])
            if s_yarn and "lengths" in s_yarn:
                merged.update(s_yarn["lengths"])
            lens = sorted(int(k) for k in merged)
            accs = [merged[str(L)]["acc_pct"] for L in lens]
            axes[0].plot([L / 1024 for L in lens], accs, marker=m, linestyle=ls, linewidth=2.0, color=c, label=label)
            plotted = True

        if has_mk:
            mk_data = _load_merged_json(mdirs, "mk_niah.json")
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
    axes[0].set_title("SmolLM3-3B-Base: Single-Needle NIAH (4k-128k)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(frameon=True, fontsize=8.5)

    if has_mk:
        axes[1].set_xscale("log", base=2)
        axes[1].set_ylim(-5, 105)
        axes[1].set_xlabel("Context Length (k tokens)")
        axes[1].set_ylabel("Passkey Retrieval Accuracy (%)")
        axes[1].set_title("SmolLM3-3B-Base: MK-NIAH (8 distractors, 4k-64k)")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return True


def plot_e004_deltas(results_root: Path, out_path: Path) -> bool:
    e004_dir = results_root / "e004"
    sm_dir = e004_dir / "native_softmax_lora"
    if not sm_dir.exists():
        return False

    panels = [
        ("arxiv_64k.json", "65536", 64.0, "ArXiv 64k (32 docs)"),
        ("pg19_64k.json", "65536", 64.0, "PG-19 64k (32 docs)"),
        ("pg19_128k_yarn.json", "131072", 128.0, "PG-19 128k YaRN=2 (18 docs)"),
    ]
    rows = [
        ("wstieltjes_d8_nope9_lora", "#2a9d8f", "-", "s"),
        ("aswstieltjes_d8_nope9_lora", "#7b2cbf", "-", "D"),
        ("aswstieltjes_d4_nope9_lora", "#e09f3e", "-", "^"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=160)
    plotted = False
    for ax, (fname, Lkey, L_k, title) in zip(axes, panels):
        sm = _load_json(sm_dir / fname)
        if not sm or Lkey not in sm.get("lengths", {}):
            continue
        sm_b = np.array(sm["lengths"][Lkey]["bucket_loss"])
        pos_k = (np.arange(len(sm_b)) + 0.5) * (L_k / len(sm_b))
        ax.axhline(0.0, color="#2b5c8f", linestyle="--", linewidth=1.3, label="native_softmax_lora (0.0)")
        for r, c, ls, m in rows:
            d = _load_json(e004_dir / r / fname)
            if d and Lkey in d.get("lengths", {}):
                b = np.array(d["lengths"][Lkey]["bucket_loss"])
                ax.plot(pos_k, b - sm_b, color=c, linestyle=ls, marker=m, markersize=4, linewidth=1.8, label=r)
                plotted = True
        ax.axvline(8.0, color="#666666", linestyle=":", linewidth=1.2, label="Train length (8k)")
        ax.set_xlabel("Token Position (k tokens)")
        ax.set_ylabel("NLL Delta vs native_softmax_lora")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=True, fontsize=7.5)

    if not plotted:
        plt.close(fig)
        return False

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return True


def plot_e006_deltas(results_root: Path, out_path: Path) -> bool:
    e004_dir = results_root / "e004"
    e006_dir = results_root / "e006"
    sm_dir = e004_dir / "native_softmax_lora"
    if not sm_dir.exists() or not e006_dir.exists():
        return False

    panels = [
        ("arxiv_64k.json", "65536", 64.0, "ArXiv 64k (32 docs)"),
        ("pg19_64k.json", "65536", 64.0, "PG-19 64k (32 docs)"),
        ("pg19_128k_yarn.json", "131072", 128.0, "PG-19 128k YaRN=2 (18 docs)"),
    ]
    rows = [
        (e004_dir / "wstieltjes_d8_nope9_lora", "wstieltjes_d8_nope9", "#2a9d8f", "-", "s"),
        (e004_dir / "aswstieltjes_d8_nope9_lora", "aswstieltjes_d8_nope9", "#7b2cbf", "-", "D"),
        (e004_dir / "aswstieltjes_d4_nope9_lora", "aswstieltjes_d4_nope9", "#e09f3e", "-", "^"),
        (e006_dir / "wstieltjes_d8_all36_lora", "wstieltjes_d8_all36", "#0077b6", "--", "v"),
        (e006_dir / "asentmax_nope9_lora", "asentmax_nope9", "#d90429", "-", "P"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=160)
    plotted = False
    for ax, (fname, Lkey, L_k, title) in zip(axes, panels):
        sm = _load_json(sm_dir / fname)
        if not sm or Lkey not in sm.get("lengths", {}):
            continue
        sm_b = np.array(sm["lengths"][Lkey]["bucket_loss"])
        pos_k = (np.arange(len(sm_b)) + 0.5) * (L_k / len(sm_b))
        ax.axhline(0.0, color="#2b5c8f", linestyle="--", linewidth=1.3, label="native_softmax_lora (0.0)")
        for rdir, label, c, ls, m in rows:
            d = _load_json(rdir / fname)
            if d and Lkey in d.get("lengths", {}):
                b = np.array(d["lengths"][Lkey]["bucket_loss"])
                ax.plot(pos_k, b - sm_b, color=c, linestyle=ls, marker=m, markersize=4, linewidth=1.8, label=label)
                plotted = True
        ax.axvline(8.0, color="#666666", linestyle=":", linewidth=1.2, label="Train length (8k)")
        ax.set_xlabel("Token Position (k tokens)")
        ax.set_ylabel("NLL Delta vs native_softmax_lora")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=True, fontsize=7.2)

    if not plotted:
        plt.close(fig)
        return False

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return True


def plot_e005_probe(results_root: Path, out_path: Path) -> bool:
    p5 = _load_json(results_root / "e005" / "probe_e005.json")
    if not p5 or "zero_shot" not in p5:
        return False
    zs = p5["zero_shot"]
    sweep = zs.get("wstieltjes_all36_zero_shot_sweep", [])
    ent = zs.get("entmax15_nope9_zero_shot", {})
    gaps = zs.get("native_gaps_4k", {})
    if not sweep:
        return False

    # Optional nope9 comparison from e001/e002 probe
    p1_list = sorted(results_root.rglob("probe_e001.json"))
    nope9_sweep = {}
    if p1_list:
        p1 = _load_json(p1_list[-1])
        if p1 and "gaps_qd" in p1:
            for r in p1["gaps_qd"].get("qd_sweep", []):
                if isinstance(r.get("d"), (int, float)):
                    nope9_sweep[float(r["d"])] = r

    ds = [float(r["d"]) for r in sweep]
    d_all36 = [float(r["delta_vs_softmax"]) for r in sweep]
    sup_n = [float(r["nope9_support_tail"]) for r in sweep]
    sup_r = [float(r["rope27_support_tail"]) for r in sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4), dpi=160)

    # Panel A: Zero-shot ArXiv 4k NLL delta vs d (all36 vs nope9 vs entmax15)
    ax1.axhline(0.0, color="#2b5c8f", linestyle="--", linewidth=1.4, label="Native softmax (0.0)")
    if ent:
        ax1.axhline(
            float(ent["delta_vs_softmax"]),
            color="#9b2226",
            linestyle="-.",
            linewidth=1.8,
            label=f"entmax15 (nope9, sup={ent['support_tail_mean']:.1f}): {ent['delta_vs_softmax']:+.3f}",
        )
    ax1.plot(ds, d_all36, marker="o", linewidth=2.0, color="#e09f3e", label="wstieltjes all36 (q=3)")
    for x, y in zip(ds, d_all36):
        ax1.annotate(f"{y:+.3f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    if nope9_sweep:
        nd = sorted(k for k in nope9_sweep if 2.0 <= k <= 12.0)
        ny = [float(nope9_sweep[k]["delta_vs_softmax"]) for k in nd]
        ax1.plot(nd, ny, marker="s", linewidth=1.8, linestyle=":", color="#2a9d8f", label="wstieltjes nope9 (q=3, e002)")
    ax1.set_xlabel("Window width d (q=3)")
    ax1.set_ylabel("Zero-Shot ArXiv 4k NLL Delta vs Softmax (nats)")
    ax1.set_title("Zero-Shot Geometry: all36 Stieltjes vs nope9 entmax15")
    ax1.grid(True, alpha=0.3)
    ax1.legend(frameon=True, fontsize=8.0)

    # Panel B: Tail support comparison (log scale)
    xs = np.arange(len(ds))
    w = 0.36
    ax2.bar(xs - w / 2, sup_n, width=w, color="#2a9d8f", alpha=0.85, label="all36 NoPE9 tail sup")
    ax2.bar(xs + w / 2, sup_r, width=w, color="#52796f", alpha=0.85, label="all36 RoPE27 tail sup")
    if "nope9" in gaps:
        ax2.axhline(
            float(gaps["nope9"]["softmax_eff_support"]),
            color="#2b5c8f",
            linestyle="--",
            linewidth=1.4,
            label=f"Native NoPE9 exp(H) ({gaps['nope9']['softmax_eff_support']:.0f})",
        )
    if "rope27" in gaps:
        ax2.axhline(
            float(gaps["rope27"]["softmax_eff_support"]),
            color="#457b9d",
            linestyle=":",
            linewidth=1.4,
            label=f"Native RoPE27 exp(H) ({gaps['rope27']['softmax_eff_support']:.0f})",
        )
    if ent:
        ax2.axhline(
            float(ent["support_tail_mean"]),
            color="#9b2226",
            linestyle="-.",
            linewidth=1.8,
            label=f"entmax15 nope9 sup ({ent['support_tail_mean']:.1f})",
        )
    ax2.set_yscale("log")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"d={d:g}" for d in ds])
    ax2.set_xlabel("Window width d (all36 q=3)")
    ax2.set_ylabel("Mean Non-Zero Keys at Tail (log scale)")
    ax2.set_title("Tail Attention Support @ L=4096 (NoPE9 vs RoPE27)")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(frameon=True, fontsize=7.5)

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
    if plot_e003_probe(res_dir, fig_dir / "smollm3_e003_probe.png"):
        print(f"Wrote {fig_dir / 'smollm3_e003_probe.png'}")
    if plot_e004_deltas(res_dir, fig_dir / "smollm3_e004_deltas.png"):
        print(f"Wrote {fig_dir / 'smollm3_e004_deltas.png'}")
    if plot_e006_deltas(res_dir, fig_dir / "smollm3_e006_deltas.png"):
        print(f"Wrote {fig_dir / 'smollm3_e006_deltas.png'}")
    if plot_e005_probe(res_dir, fig_dir / "smollm3_e005_probe.png"):
        print(f"Wrote {fig_dir / 'smollm3_e005_probe.png'}")
    if plot_ppl_vs_length(res_dir, fig_dir / "smollm3_ppl_vs_length.png"):
        print(f"Wrote {fig_dir / 'smollm3_ppl_vs_length.png'}")
    if plot_niah_vs_length(res_dir, fig_dir / "smollm3_niah_vs_length.png"):
        print(f"Wrote {fig_dir / 'smollm3_niah_vs_length.png'}")


if __name__ == "__main__":
    main()
