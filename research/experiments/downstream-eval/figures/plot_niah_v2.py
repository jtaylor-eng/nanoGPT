"""NIAH v2 figures for all 16 clean 125m_fw25_rng checkpoints.
Usage: python plot_niah_v2.py <repo root>
Writes:
  - figures/niah_v2_vs_length.png (left: 3-seed mean +/- SD at lr1.2e-3 + AS-wStieltjes;
                                   right: LR sweep 6e-4 / 1.2e-3 / 2.4e-3 + d=1.5 ablation, seed 1337)
  - figures/niah_v2_depth.png     (top: depth-bin accuracy at 8k and 16k for 4 primary rows s1337;
                                   bottom: 3-seed mean at lr1.2e-3 + lr6e-4 comparison at 8k and 16k)
"""
import json
import math
import statistics
import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
res = root / "results/lm1012/125m_fw25_rng"
out = Path(__file__).parent

LENS = ["2048", "4096", "8192", "16384"]
X = [int(l) for l in LENS]

PRIMARY = [
    ("softmax_xs", "softmax", "#2a78d6", "o"),
    ("asentmax_zi_xs", "ASEntmax", "#eb6834", "s"),
    ("wstieltjes_q3_d2_xs", "wStieltjes q3/d2", "#1baf7a", "^"),
    ("aswstieltjes_q3_d2_zi_xs", "AS-wStieltjes q3/d2", "#8b5cf6", "D"),
]


def load(row: str, tag: str):
    p = res / row / tag / "niah_v2.json"
    if not p.exists():
        return None
    return json.load(open(p))["lengths"]


def se(p: float, n: int) -> float:
    return 100.0 * math.sqrt(max(p * (1.0 - p), 1e-9) / n)


# --- Figure 1: Accuracy vs context length (2 panels: 3-seed + LR/d sweep) ---
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.2, 5.0), sharey=True)

# Panel A: lr 1.2e-3 3-seed mean +/- SD + individual seeds + AS-wStieltjes (s1337)
for row, name, c, mk in PRIMARY:
    seeds = []
    for sfx in ["", "_s1", "_s2"]:
        Ls = load(row, f"lr1.2e-3{sfx}")
        if Ls is not None:
            seeds.append((sfx, [100.0 * Ls[l]["acc"] for l in LENS]))
    if not seeds:
        continue

    if len(seeds) == 3:
        means = [statistics.mean(s[1][i] for s in seeds) for i in range(len(LENS))]
        sds = [statistics.stdev(s[1][i] for s in seeds) for i in range(len(LENS))]
        lo = [max(0.0, m - sd) for m, sd in zip(means, sds)]
        hi = [min(100.0, m + sd) for m, sd in zip(means, sds)]
        ax0.fill_between(X, lo, hi, color=c, alpha=0.14, zorder=1)
        ax0.plot(
            X, means, color=c, lw=2.4, marker=mk, ms=6.8,
            label=f"{name} (3-seed mean)", zorder=4,
        )
        for sfx, ys in seeds:
            ax0.plot(
                X, ys, color=c, ls="--" if sfx == "_s1" else (":" if sfx == "_s2" else "-"),
                lw=1.0, alpha=0.45, marker=mk, ms=3.5, zorder=2,
            )
        offset_y = -6 if row == "softmax_xs" else (5 if row == "asentmax_zi_xs" else 0)
        ax0.annotate(
            f"{means[-1]:.1f}%",
            (X[-1], means[-1]),
            xytext=(7, offset_y),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=c,
            fontweight="bold",
        )
    else:
        ys = seeds[0][1]
        Ls = load(row, "lr1.2e-3")
        yerr = [se(Ls[l]["acc"], Ls[l]["n"]) for l in LENS]
        ax0.errorbar(
            X, ys, yerr=yerr, color=c, lw=2.0, ls="-.", marker=mk, ms=5.8,
            capsize=3, label=f"{name} (s1337)", zorder=3,
        )
        ax0.annotate(
            f"{ys[-1]:.1f}%",
            (X[-1], ys[-1]),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=c,
            fontweight="bold",
        )

ax0.set_title("Primary lr 1.2e-3: 3-seed mean +/- SD (thin = individual seeds)", fontsize=9.8)
ax0.set_ylabel("S-NIAH v2 exact match (%)")
ax0.legend(fontsize=8.0, frameon=False, loc="upper right")

# Panel B: LR sweep (6e-4, 1.2e-3, 2.4e-3) + d=1.5 ablation (all seed 1337)
LR_SPECS = [
    ("wstieltjes_q3_d2_xs", "lr1.2e-3", "wStieltjes q3/d2 lr1.2e-3", "#1baf7a", "-", "^", 2.4, 0),
    ("wstieltjes_q3_d2_xs", "lr6e-4", "wStieltjes q3/d2 lr6e-4", "#0e7c55", "--", "^", 2.0, 4),
    ("wstieltjes_q3_d2_xs", "lr2.4e-3", "wStieltjes q3/d2 lr2.4e-3", "#6cd4aa", ":", "^", 1.7, -8),
    ("wstieltjes_q3_d1.5_xs", "lr1.2e-3", "wStieltjes q3/d1.5 lr1.2e-3", "#0891b2", "-.", "v", 1.9, 5),
    ("asentmax_zi_xs", "lr6e-4", "ASEntmax lr6e-4", "#c2410c", "--", "s", 2.0, -3),
    ("asentmax_zi_xs", "lr1.2e-3", "ASEntmax lr1.2e-3", "#eb6834", "-", "s", 1.8, 0),
    ("softmax_xs", "lr1.2e-3", "softmax (6e-4 / 1.2e-3 / 2.4e-3)", "#2a78d6", "-", "o", 1.8, -1),
]
for row, tag, label, c, ls, mk, lw, dy in LR_SPECS:
    L = load(row, tag)
    if L is None:
        continue
    ys = [100.0 * L[l]["acc"] for l in LENS]
    ax1.plot(X, ys, color=c, ls=ls, lw=lw, marker=mk, ms=5.5, label=label, zorder=3)
    if row != "softmax_xs":
        ax1.annotate(
            f"{ys[-1]:.1f}%",
            (X[-1], ys[-1]),
            xytext=(7, dy),
            textcoords="offset points",
            va="center",
            fontsize=8.0,
            color=c,
            fontweight="bold",
        )

# Add softmax lr6e-4 and lr2.4e-3 lightly
for tag, ls in [("lr6e-4", "--"), ("lr2.4e-3", ":")]:
    L = load("softmax_xs", tag)
    if L is not None:
        ys = [100.0 * L[l]["acc"] for l in LENS]
        ax1.plot(X, ys, color="#2a78d6", ls=ls, lw=1.2, alpha=0.55, marker="o", ms=3.5, zorder=2)
ax1.annotate("1.0–1.5%", (X[-1], 1.5), xytext=(7, -1), textcoords="offset points", va="center", fontsize=8.0, color="#2a78d6", fontweight="bold")

ax1.set_title("LR sweep (6e-4, 1.2e-3, 2.4e-3) & d=1.5 ablation (seed 1337)", fontsize=9.8)
ax1.legend(fontsize=7.8, frameon=False, loc="upper right")

for ax in (ax0, ax1):
    ax.set_xscale("log", base=2)
    ax.set_xticks(X)
    ax.set_xticklabels(["2k", "4k", "8k", "16k"])
    ax.set_xlim(1800, 25000)
    ax.set_ylim(-4, 102)
    ax.axvline(2048, color="#cccccc", lw=1.0, ls="--", zorder=0)
    ax.axhline(50, color="#dddddd", lw=0.9, ls=":", zorder=0)
    ax.set_xlabel("context length (train T = 2048)")
    ax.grid(axis="y", color="#eeeeee")
    ax.spines[["top", "right"]].set_visible(False)

fig.suptitle(
    "S-NIAH v2 on all 16 clean 125M / 2.5B tok checkpoints (n = 200/length, RULER 5-digit exact match)",
    fontsize=10.8,
)
fig.tight_layout()
fig.savefig(out / "niah_v2_vs_length.png", dpi=150)
plt.close(fig)

# --- Figure 2: Depth-bin accuracy at 8k and 16k (2x2: top = s1337 primary, bottom = 3-seed mean + lr6e-4) ---
fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), sharex=True, sharey=True)
centers = [10 * i + 5 for i in range(10)]

for col, (Lkey, ltitle) in enumerate([("8192", "L = 8192 (4x train T)"), ("16384", "L = 16384 (8x train T)")]):
    # Top row: 4 primary rows at lr1.2e-3 seed 1337
    ax = axes[0, col]
    ax.axvspan(10, 90, color="#f6f8fa", zorder=0)
    for row, name, c, mk in PRIMARY:
        L = load(row, "lr1.2e-3")
        if L is None:
            continue
        b = [100.0 * v for v in L[Lkey]["acc_by_bin"]]
        ax.plot(centers, b, color=c, lw=2.1, marker=mk, ms=5.5, label=name, zorder=3)
    ax.set_title(f"{ltitle} — primary lr 1.2e-3 (seed 1337)", fontsize=9.8)

    # Bottom row: 3-seed mean at lr1.2e-3 + lr6e-4 (s1337)
    ax = axes[1, col]
    ax.axvspan(10, 90, color="#f6f8fa", zorder=0)
    for row, name, c, mk in PRIMARY[:3]:
        bins_all = []
        for sfx in ["", "_s1", "_s2"]:
            Ls = load(row, f"lr1.2e-3{sfx}")
            if Ls is not None:
                bins_all.append([100.0 * v for v in Ls[Lkey]["acc_by_bin"]])
        if bins_all:
            bmean = [statistics.mean(b[i] for b in bins_all) for i in range(10)]
            ax.plot(centers, bmean, color=c, lw=2.2, marker=mk, ms=5.5, label=f"{name} lr1.2e-3 (3-seed)", zorder=3)
    for row, name, c, mk in [
        ("wstieltjes_q3_d2_xs", "wStieltjes q3/d2 lr6e-4", "#0e7c55", "^"),
        ("asentmax_zi_xs", "ASEntmax lr6e-4", "#c2410c", "s"),
    ]:
        L = load(row, "lr6e-4")
        if L is not None:
            b = [100.0 * v for v in L[Lkey]["acc_by_bin"]]
            ax.plot(centers, b, color=c, lw=1.8, ls="--", marker=mk, ms=4.8, label=name, zorder=3)
    ax.set_title(f"{ltitle} — 3-seed mean (lr 1.2e-3) & lr 6e-4", fontsize=9.8)
    ax.set_xlabel("needle depth (% of context, bin centre)")

for row_ax in axes:
    row_ax[0].set_ylabel("S-NIAH v2 exact match (%)")
    for ax in row_ax:
        ax.set_xlim(0, 100)
        ax.set_ylim(-3, 98)
        ax.set_xticks([5, 25, 45, 65, 85, 95])
        ax.set_xticklabels(["5%", "25%", "45%", "65%", "85%", "95%"])
        ax.grid(axis="y", color="#eeeeee")
        ax.spines[["top", "right"]].set_visible(False)

axes[0, 1].legend(fontsize=8.2, frameon=False, loc="upper left")
axes[1, 1].legend(fontsize=8.0, frameon=False, loc="upper right")
fig.suptitle(
    "S-NIAH v2 accuracy by needle depth (clean 125M, ~20 samples/bin; shaded = interior bins 1-8)",
    fontsize=10.6,
)
fig.tight_layout()
fig.savefig(out / "niah_v2_depth.png", dpi=150)
plt.close(fig)
print("wrote", out / "niah_v2_vs_length.png", "and", out / "niah_v2_depth.png")
