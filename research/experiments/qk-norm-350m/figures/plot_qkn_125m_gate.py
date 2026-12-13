#!/usr/bin/env python3
"""Plot 125M high-LR (lr=2.4e-3) QK-Norm gate results vs 125m_fw25_rng baselines."""
import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = pathlib.Path(__file__).resolve().parents[4]
BASELINES_PATH = pathlib.Path("/tmp/qkn_125m_baselines.json")
QKN_ROOT = REPO / "results/lm1012/125m_qkn_rng"
OUT_PNG = pathlib.Path(__file__).resolve().parent / "qkn_125m_gate.png"

baselines = json.loads(BASELINES_PATH.read_text()) if BASELINES_PATH.exists() else {}

def load_local(row, lr):
    d = QKN_ROOT / row / lr
    if not (d / "arxiv.json").exists():
        return None
    out = {}
    for fn in ["final.json", "lengths_16k.json", "arxiv.json", "pg19.json"]:
        p = d / fn
        if p.exists():
            out[fn] = json.loads(p.read_text())
    return out

runs = [
    ("wstieltjes_q3_d2_xs_qkn (2.4e-3, QKN)", load_local("wstieltjes_q3_d2_xs_qkn", "lr2.4e-3"), "#1b9e77", "-", "o", 2.6),
    ("asentmax_zi_xs_qkn (2.4e-3, QKN)", load_local("asentmax_zi_xs_qkn", "lr2.4e-3"), "#7570b3", "-", "s", 2.4),
    ("wstieltjes_q3_d2_xs (2.4e-3, unnorm)", baselines.get("wstieltjes_q3_d2_xs/lr2.4e-3"), "#d95f02", "--", "x", 2.0),
    ("softmax_xs (2.4e-3, unnorm)", baselines.get("softmax_xs/lr2.4e-3"), "#555555", ":", "^", 1.8),
    ("wstieltjes_q3_d2_xs (1.2e-3, unnorm)", baselines.get("wstieltjes_q3_d2_xs/lr1.2e-3"), "#66a61e", "-.", "d", 1.6),
    ("asentmax_zi_xs (1.2e-3, unnorm)", baselines.get("asentmax_zi_xs/lr1.2e-3"), "#e7298a", "-.", "v", 1.5),
]
runs = [r for r in runs if r[1] is not None]

L_VALS = [512, 1024, 2048, 4096, 8192, 16384]
L_LABELS = ["512", "1k", "2k", "4k", "8k", "16k"]

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=150)

# Panel 1: ArXiv 512 -> 16k
ax = axes[0]
for label, d, color, ls, mk, lw in runs:
    ys = [d["arxiv.json"]["lengths"][str(L)]["val_loss"] for L in L_VALS]
    ax.plot(L_VALS, ys, label=label, color=color, linestyle=ls, marker=mk, linewidth=lw, markersize=5.5)
ax.axhline(3.80, color="#1b9e77", linestyle=":", alpha=0.65, linewidth=1.2, label="e002 gate (<=3.80)")
ax.axvline(2048, color="gray", linestyle="--", alpha=0.4, linewidth=1.0)
ax.set_xscale("log", base=2)
ax.set_xticks(L_VALS)
ax.set_xticklabels(L_LABELS)
ax.set_xlabel("Sequence length")
ax.set_ylabel("Validation loss (nats)")
ax.set_title("ArXiv 512 -> 16k (125M, 2.5B tok, s1337)")
ax.grid(True, alpha=0.25)
ax.legend(fontsize=7.5, loc="upper left")

# Panel 2: FineWeb 16k (solid) & PG-19 16k (faint/dashed or separate? Let's plot PG-19 512->16k with val@2048 annotation)
ax = axes[1]
for label, d, color, ls, mk, lw in runs:
    ys = [d["pg19.json"]["lengths"][str(L)]["val_loss"] for L in L_VALS]
    val2k = d["final.json"]["val_loss"]
    ax.plot(L_VALS, ys, label=f"{label.split(' (')[0]} (val@2k={val2k:.3f})", color=color, linestyle=ls, marker=mk, linewidth=lw, markersize=5.5)
ax.axvline(2048, color="gray", linestyle="--", alpha=0.4, linewidth=1.0)
ax.set_xscale("log", base=2)
ax.set_xticks(L_VALS)
ax.set_xticklabels(L_LABELS)
ax.set_xlabel("Sequence length")
ax.set_ylabel("Validation loss (nats)")
ax.set_title("PG-19 512 -> 16k (legend: FineWeb val@2048)")
ax.grid(True, alpha=0.25)
ax.legend(fontsize=7.5, loc="upper right")

# Panel 3: Per-layer ArXiv 16k NoPE collapsed heads (< 1.5 keys) & min NoPE support
ax = axes[2]
layers = np.arange(12)
wst_unnorm = baselines.get("wstieltjes_q3_d2_xs/lr2.4e-3")
wst_qkn = load_local("wstieltjes_q3_d2_xs_qkn", "lr2.4e-3")
ase_qkn = load_local("asentmax_zi_xs_qkn", "lr2.4e-3")

width = 0.36
if wst_unnorm:
    sup_u = np.array([l["support"] for l in wst_unnorm["arxiv.json"]["stats"]["16384"]])[:, 6:]
    c_u = (sup_u < 1.5).sum(axis=1)
    ax.bar(layers - width / 2, c_u, width=width, color="#d95f02", alpha=0.85,
           label=f"wstieltjes 2.4e-3 unnorm ({int(c_u.sum())}/72 collapsed)")
if wst_qkn:
    sup_q = np.array([l["support"] for l in wst_qkn["arxiv.json"]["stats"]["16384"]])[:, 6:]
    c_q = (sup_q < 1.5).sum(axis=1)
    ax.bar(layers + width / 2, c_q, width=width, color="#1b9e77", alpha=0.9,
           label=f"wstieltjes 2.4e-3 QKN ({int(c_q.sum())}/72, min={sup_q.min():.1f} keys)")
if ase_qkn:
    sup_a = np.array([l["support"] for l in ase_qkn["arxiv.json"]["stats"]["16384"]])[:, 6:]
    c_a = (sup_a < 1.5).sum(axis=1)
    ax.plot(layers, c_a, color="#7570b3", marker="s", linewidth=2.0,
            label=f"asentmax 2.4e-3 QKN ({int(c_a.sum())}/72, min={sup_a.min():.1f})")

ax.set_xticks(layers)
ax.set_xlabel("Layer index (6 NoPE heads / layer)")
ax.set_ylabel("Collapsed NoPE heads (< 1.5 keys)")
ax.set_ylim(0, 6.2)
ax.set_title("ArXiv 16k NoPE Head Collapse by Layer")
ax.grid(True, axis="y", alpha=0.25)
ax.legend(fontsize=8.0, loc="upper right")

fig.tight_layout()
fig.savefig(OUT_PNG, bbox_inches="tight")
print(f"Wrote {OUT_PNG}")
