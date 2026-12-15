#!/usr/bin/env python3
"""Plot 350M lr=1.2e-3 QK-Norm results vs 350m_fw25_rng unnormalized baselines."""
import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = pathlib.Path(__file__).resolve().parents[4]
QKN_ROOT = REPO / "results/lm1012/350m_qkn_rng"
BASE_ROOT = REPO.parent / "lm350m-qdf/results/lm1012/350m_fw25_rng"
OUT_PNG = pathlib.Path(__file__).resolve().parent / "qkn_350m_lengths.png"


def load_run(root: pathlib.Path, row: str, lr: str):
    d = root / row / lr
    req = ["final.json", "lengths_16k.json", "arxiv.json", "pg19.json"]
    if not all((d / fn).exists() for fn in req):
        return None
    return {fn: json.loads((d / fn).read_text()) for fn in req}


runs = [
    ("wstieltjes_q3_d2_xs_qkn (1.2e-3, QKN)", load_run(QKN_ROOT, "wstieltjes_q3_d2_xs_qkn", "lr1.2e-3"), "#1b9e77", "-", "o", 2.7),
    ("aswstieltjes_q3_d2_zi_xs_qkn (1.2e-3, QKN)", load_run(QKN_ROOT, "aswstieltjes_q3_d2_zi_xs_qkn", "lr1.2e-3"), "#7570b3", "-", "s", 2.5),
    ("softmax_xs_qkn (1.2e-3, QKN)", load_run(QKN_ROOT, "softmax_xs_qkn", "lr1.2e-3"), "#1f78b4", "-", "^", 2.3),
    ("wstieltjes_q3_d2_xs (1.2e-3, unnorm)", load_run(BASE_ROOT, "wstieltjes_q3_d2_xs", "lr1.2e-3"), "#d95f02", "--", "x", 2.0),
    ("softmax_xs (1.2e-3, unnorm)", load_run(BASE_ROOT, "softmax_xs", "lr1.2e-3"), "#555555", ":", "^", 1.8),
    ("wstieltjes_q3_d2_xs (6e-4, unnorm)", load_run(BASE_ROOT, "wstieltjes_q3_d2_xs", "lr6e-4"), "#66a61e", "-.", "d", 1.6),
    ("aswstieltjes_q3_d2_zi_xs (6e-4, unnorm)", load_run(BASE_ROOT, "aswstieltjes_q3_d2_zi_xs", "lr6e-4"), "#a6761d", "-.", "P", 1.6),
    ("asentmax_zi_xs (6e-4, unnorm)", load_run(BASE_ROOT, "asentmax_zi_xs", "lr6e-4"), "#e7298a", "-.", "v", 1.6),
]
runs = [r for r in runs if r[1] is not None]

L_VALS = [512, 1024, 2048, 4096, 8192, 16384]
L_LABELS = ["512", "1k", "2k", "4k", "8k", "16k"]

fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=150)

# Panel 1: ArXiv 512 -> 16k
ax = axes[0]
for label, d, color, ls, mk, lw in runs:
    ys = [d["arxiv.json"]["lengths"][str(L)]["val_loss"] for L in L_VALS]
    ax.plot(L_VALS, ys, label=label, color=color, linestyle=ls, marker=mk, linewidth=lw, markersize=5.5)
ax.axhline(3.7801, color="#e7298a", linestyle=":", alpha=0.55, linewidth=1.2, label="e012 best ArXiv 16k (3.780)")
ax.axvline(2048, color="gray", linestyle="--", alpha=0.4, linewidth=1.0)
ax.set_xscale("log", base=2)
ax.set_xticks(L_VALS)
ax.set_xticklabels(L_LABELS)
ax.set_xlabel("Sequence length")
ax.set_ylabel("Validation loss (nats)")
ax.set_title("ArXiv 512 -> 16k (350M, 2.5B tok, s1337)")
ax.grid(True, alpha=0.25)
ax.legend(fontsize=7.2, loc="lower left")

# Panel 2: PG-19 512 -> 16k (with FineWeb val@2048 in legend)
ax = axes[1]
for label, d, color, ls, mk, lw in runs:
    ys = [d["pg19.json"]["lengths"][str(L)]["val_loss"] for L in L_VALS]
    val2k = d["final.json"]["val_loss"]
    short = label.replace("wstieltjes_q3_d2_xs", "wSt").replace("aswstieltjes_q3_d2_zi_xs", "AS-wSt").replace("asentmax_zi_xs", "ASE").replace("softmax_xs", "soft")
    ax.plot(L_VALS, ys, label=f"{short} (val@2k={val2k:.3f})", color=color, linestyle=ls, marker=mk, linewidth=lw, markersize=5.5)
ax.axvline(2048, color="gray", linestyle="--", alpha=0.4, linewidth=1.0)
ax.set_xscale("log", base=2)
ax.set_xticks(L_VALS)
ax.set_xticklabels(L_LABELS)
ax.set_xlabel("Sequence length")
ax.set_ylabel("Validation loss (nats)")
ax.set_title("PG-19 512 -> 16k (legend: FineWeb val@2048)")
ax.grid(True, alpha=0.25)
ax.legend(fontsize=7.2, loc="upper right")

# Panel 3: Layer-wise ArXiv 16k NoPE head collapse (< 1.5 keys, 24 layers x 8 NoPE heads)
ax = axes[2]
layers = np.arange(24)
wst_u12 = load_run(BASE_ROOT, "wstieltjes_q3_d2_xs", "lr1.2e-3")
wst_u6 = load_run(BASE_ROOT, "wstieltjes_q3_d2_xs", "lr6e-4")
wst_q = load_run(QKN_ROOT, "wstieltjes_q3_d2_xs_qkn", "lr1.2e-3")
aswst_q = load_run(QKN_ROOT, "aswstieltjes_q3_d2_zi_xs_qkn", "lr1.2e-3")

w = 0.36
if wst_u12:
    sup = np.array([l["support"] for l in wst_u12["arxiv.json"]["stats"]["16384"]])[:, 8:]
    c = (sup < 1.5).sum(axis=1)
    ax.bar(layers - w / 2, c, width=w, color="#d95f02", alpha=0.85,
           label=f"wSt 1.2e-3 unnorm ({int(c.sum())}/192, {100*c.sum()/192:.1f}%)")
if wst_u6:
    sup = np.array([l["support"] for l in wst_u6["arxiv.json"]["stats"]["16384"]])[:, 8:]
    c = (sup < 1.5).sum(axis=1)
    ax.bar(layers + w / 2, c, width=w, color="#66a61e", alpha=0.75,
           label=f"wSt 6e-4 unnorm ({int(c.sum())}/192, {100*c.sum()/192:.1f}%)")
if wst_q:
    sup = np.array([l["support"] for l in wst_q["arxiv.json"]["stats"]["16384"]])[:, 8:]
    c = (sup < 1.5).sum(axis=1)
    ax.plot(layers, c, color="#1b9e77", marker="o", linewidth=2.2, markersize=4.5,
            label=f"wSt 1.2e-3 QKN ({int(c.sum())}/192, min={sup.min():.1f} keys)")
if aswst_q:
    sup = np.array([l["support"] for l in aswst_q["arxiv.json"]["stats"]["16384"]])[:, 8:]
    c = (sup < 1.5).sum(axis=1)
    ax.plot(layers, c, color="#7570b3", marker="s", linestyle="--", linewidth=2.0, markersize=4.5,
            label=f"AS-wSt 1.2e-3 QKN ({int(c.sum())}/192, min={sup.min():.1f} keys)")

ax.set_xticks(np.arange(0, 24, 2))
ax.set_xlabel("Layer index (8 NoPE heads / layer)")
ax.set_ylabel("Collapsed NoPE heads (< 1.5 keys)")
ax.set_ylim(-0.2, 8.5)
ax.set_title("ArXiv 16k NoPE Head Collapse by Layer (350M)")
ax.grid(True, axis="y", alpha=0.25)
ax.legend(fontsize=7.6, loc="upper right")

fig.tight_layout()
fig.savefig(OUT_PNG, bbox_inches="tight")
print(f"Wrote {OUT_PNG}")
