"""NIAH v2 figures for clean 125m_fw25_rng checkpoints.
Usage: python plot_niah_v2.py <repo root>
Writes:
  - figures/niah_v2_vs_length.png (4 primary rows at lr1.2e-3 seed 1337 + available seed replicates)
  - figures/niah_v2_depth.png     (depth-bin accuracy at 8k and 16k for the 4 primary rows)
"""
import json
import math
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


# --- Figure 1: Accuracy vs context length ---
fig, ax = plt.subplots(figsize=(7.6, 4.8))
for row, name, c, mk in PRIMARY:
    L = load(row, "lr1.2e-3")
    if L is None:
        continue
    y = [100.0 * L[l]["acc"] for l in LENS]
    yerr = [se(L[l]["acc"], L[l]["n"]) for l in LENS]
    ax.errorbar(
        X,
        y,
        yerr=yerr,
        color=c,
        lw=2.2,
        marker=mk,
        ms=6.5,
        capsize=3,
        label=f"{name} (s1337)",
        zorder=4,
    )
    offset_y = 0
    if row == "softmax_xs":
        offset_y = -4
    elif row == "asentmax_zi_xs":
        offset_y = 4
    ax.annotate(
        f"{y[-1]:.1f}%",
        (X[-1], y[-1]),
        xytext=(7, offset_y),
        textcoords="offset points",
        va="center",
        fontsize=8.5,
        color=c,
        fontweight="bold",
    )

    # Overlay any available independent seeds (_s1, _s2)
    seed_curves = []
    for sfx, ls in [("_s1", "--"), ("_s2", ":")]:
        Ls = load(row, f"lr1.2e-3{sfx}")
        if Ls is not None:
            ys = [100.0 * Ls[l]["acc"] for l in LENS]
            seed_curves.append((sfx, ys))
            ax.plot(
                X,
                ys,
                color=c,
                ls=ls,
                lw=1.3,
                alpha=0.65,
                marker=mk,
                ms=4.5,
                label=f"{name} ({sfx.lstrip('_')})",
                zorder=2,
            )

ax.set_xscale("log", base=2)
ax.set_xticks(X)
ax.set_xticklabels(["2k", "4k", "8k", "16k"])
ax.set_xlim(1800, 23000)
ax.set_ylim(-3, 100)
ax.axvline(2048, color="#cccccc", lw=1.0, ls="--", zorder=0)
ax.axhline(50, color="#dddddd", lw=0.9, ls=":", zorder=0)
ax.set_xlabel("context length (train T = 2048)")
ax.set_ylabel("S-NIAH v2 exact match (%)")
ax.set_title(
    "S-NIAH v2 on clean 125M / 2.5B tok (lr 1.2e-3, n = 200/length; bars = 1 SE)",
    fontsize=10,
)
ax.grid(axis="y", color="#eeeeee")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper right")
fig.tight_layout()
fig.savefig(out / "niah_v2_vs_length.png", dpi=150)
plt.close(fig)

# --- Figure 2: Depth-bin accuracy at 8k and 16k ---
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
centers = [10 * i + 5 for i in range(10)]
for ax, Lkey, title in zip(axes, ["8192", "16384"], ["L = 8192 (4x train T)", "L = 16384 (8x train T)"]):
    ax.axvspan(10, 90, color="#f6f8fa", zorder=0)
    for row, name, c, mk in PRIMARY:
        L = load(row, "lr1.2e-3")
        if L is None:
            continue
        b = [100.0 * v for v in L[Lkey]["acc_by_bin"]]
        ax.plot(centers, b, color=c, lw=2.0, marker=mk, ms=5.5, label=name, zorder=3)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("needle depth (% of context, bin centre)")
    ax.set_xlim(0, 100)
    ax.set_ylim(-3, 95)
    ax.set_xticks([5, 25, 45, 65, 85, 95])
    ax.set_xticklabels(["5%", "25%", "45%", "65%", "85%", "95%"])
    ax.grid(axis="y", color="#eeeeee")
    ax.spines[["top", "right"]].set_visible(False)

axes[0].set_ylabel("S-NIAH v2 exact match (%)")
axes[1].legend(fontsize=8.5, frameon=False, loc="upper left")
fig.suptitle(
    "S-NIAH v2 accuracy by needle depth (clean 125M, lr 1.2e-3, seed 1337, ~20/bin; shaded = interior bins 1-8)",
    fontsize=10,
)
fig.tight_layout()
fig.savefig(out / "niah_v2_depth.png", dpi=150)
plt.close(fig)
print("wrote", out / "niah_v2_vs_length.png", "and", out / "niah_v2_depth.png")
