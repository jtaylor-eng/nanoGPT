"""e015 + e017 NIAH v2 figures for all 6 clean 350m_fw25_rng checkpoints.
Usage: python plot_niah_v2_350m.py <repo root>
Writes:
  - figures/niah_v2_350m_vs_length.png (left: exact match % vs context length, with 125M wStieltjes 3-seed ref;
                                        middle: first-token needle accuracy % vs context length;
                                        right: target needle mean log-prob vs context length)
  - figures/niah_v2_350m_depth.png     (2x2 depth-bin accuracy at 2k, 4k, 8k, 16k for all 6 clean 350M runs)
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
res350 = root / "results/lm1012/350m_fw25_rng"
res125 = root / "results/lm1012/125m_fw25_rng"
out = Path(__file__).parent

LENS = ["2048", "4096", "8192", "16384"]
X = [int(l) for l in LENS]

RUNS_350 = [
    ("softmax_xs", "lr6e-4", "softmax lr 6e-4", "#2a78d6", "-", "o", 2.1),
    ("asentmax_zi_xs", "lr6e-4", "ASEntmax lr 6e-4", "#eb6834", "-", "s", 2.1),
    ("wstieltjes_q3_d2_xs", "lr6e-4", "wStieltjes q3/d2 lr 6e-4", "#1baf7a", "-", "^", 2.1),
    ("aswstieltjes_q3_d2_zi_xs", "lr6e-4", "AS-wStieltjes q3/d2 lr 6e-4", "#8b5cf6", "-", "D", 2.4),
    ("softmax_xs", "lr1.2e-3", "softmax lr 1.2e-3", "#1d4ed8", "--", "o", 1.8),
    ("wstieltjes_q3_d2_xs", "lr1.2e-3", "wStieltjes q3/d2 lr 1.2e-3", "#0e7c55", "--", "^", 1.8),
]


def load(base: Path, row: str, tag: str):
    p = base / row / tag / "niah_v2.json"
    if not p.exists():
        return None
    return json.load(open(p))["lengths"]


def se(p: float, n: int) -> float:
    return 100.0 * math.sqrt(max(p * (1.0 - p), 1e-9) / n)


# --- Figure 1: Exact Match, First-Token Accuracy, and Target Log-Prob vs Context Length ---
fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(16.2, 5.0))

# Reference: 125M wStieltjes q3/d2 lr1.2e-3 3-seed mean on Panel A
seeds125 = []
for sfx in ["", "_s1", "_s2"]:
    L125 = load(res125, "wstieltjes_q3_d2_xs", f"lr1.2e-3{sfx}")
    if L125 is not None:
        seeds125.append([100.0 * L125[l]["acc"] for l in LENS])
if seeds125:
    m125 = [statistics.mean(s[i] for s in seeds125) for i in range(len(LENS))]
    ax0.plot(
        X, m125, color="#1baf7a", ls=":", lw=1.8, alpha=0.65, marker="x", ms=5.0,
        label="125M wStieltjes lr 1.2e-3 (3-seed ref)", zorder=1,
    )
    ax0.annotate(
        f"{m125[-1]:.1f}%", (X[-1], m125[-1]), xytext=(7, 0),
        textcoords="offset points", va="center", fontsize=8.0, color="#1baf7a", alpha=0.85,
    )

acc_offsets = {
    ("aswstieltjes_q3_d2_zi_xs", "lr6e-4"): 36,
    ("softmax_xs", "lr6e-4"): 28,
    ("asentmax_zi_xs", "lr6e-4"): 20,
    ("wstieltjes_q3_d2_xs", "lr6e-4"): 12,
    ("softmax_xs", "lr1.2e-3"): 4,
    ("wstieltjes_q3_d2_xs", "lr1.2e-3"): -4,
}
ft_offsets = {
    ("aswstieltjes_q3_d2_zi_xs", "lr6e-4"): 0,
    ("softmax_xs", "lr6e-4"): 32,
    ("asentmax_zi_xs", "lr6e-4"): 23,
    ("softmax_xs", "lr1.2e-3"): 14,
    ("wstieltjes_q3_d2_xs", "lr6e-4"): 5,
    ("wstieltjes_q3_d2_xs", "lr1.2e-3"): -4,
}
logp_offsets = {
    ("aswstieltjes_q3_d2_zi_xs", "lr6e-4"): 0,
    ("asentmax_zi_xs", "lr6e-4"): 4,
    ("wstieltjes_q3_d2_xs", "lr6e-4"): 1,
    ("wstieltjes_q3_d2_xs", "lr1.2e-3"): 0,
    ("softmax_xs", "lr6e-4"): 5,
    ("softmax_xs", "lr1.2e-3"): -6,
}

for row, lr, label, c, ls, mk, lw in RUNS_350:
    L = load(res350, row, lr)
    if L is None:
        continue
    ys = [100.0 * L[l]["acc"] for l in LENS]
    yerr = [se(L[l]["acc"], L[l]["n"]) for l in LENS]
    fts = [100.0 * L[l]["first_tok_acc"] for l in LENS]
    fterr = [se(L[l]["first_tok_acc"], L[l]["n"]) for l in LENS]
    lps = [L[l]["mean_logp"] for l in LENS]
    zo = 4 if row == "aswstieltjes_q3_d2_zi_xs" else 3

    ax0.errorbar(
        X, ys, yerr=yerr, color=c, ls=ls, lw=lw, marker=mk, ms=5.8,
        mfc=c if ls == "-" else "white", mec=c, mew=1.4, capsize=2.5,
        label=label, zorder=zo,
    )
    ax0.annotate(
        f"{ys[-1]:.1f}%", (X[-1], ys[-1]), xytext=(7, acc_offsets[(row, lr)]),
        textcoords="offset points", va="center", fontsize=7.6, color=c, fontweight="bold",
    )

    ax1.errorbar(
        X, fts, yerr=fterr, color=c, ls=ls, lw=lw, marker=mk, ms=5.8,
        mfc=c if ls == "-" else "white", mec=c, mew=1.4, capsize=2.5,
        label=label, zorder=zo,
    )
    ax1.annotate(
        f"{fts[-1]:.1f}%", (X[-1], fts[-1]), xytext=(7, ft_offsets[(row, lr)]),
        textcoords="offset points", va="center", fontsize=7.6, color=c, fontweight="bold",
    )

    ax2.plot(
        X, lps, color=c, ls=ls, lw=lw, marker=mk, ms=5.8,
        mfc=c if ls == "-" else "white", mec=c, mew=1.4,
        label=label, zorder=zo,
    )
    ax2.annotate(
        f"{lps[-1]:.1f}", (X[-1], lps[-1]), xytext=(7, logp_offsets[(row, lr)]),
        textcoords="offset points", va="center", fontsize=7.8, color=c, fontweight="bold",
    )

ax0.set_title("Exact 5-digit match (%) — AS-wSt leads 4k-16k\n(18.5 / 12.0 / 4.0%, only non-zero interior at 8k-16k)", fontsize=9.2)
ax0.set_ylabel("S-NIAH v2 exact match (%)")
ax0.set_ylim(-6, 104)
ax0.axhline(50, color="#dddddd", lw=0.9, ls=":", zorder=0)
ax0.legend(fontsize=7.3, frameon=False, loc="upper right")

ax1.set_title("First needle-token accuracy (%) — AS-wSt locates\nneedle at 16k (37.5% vs 0-2%) before truncating", fontsize=9.2)
ax1.set_ylabel("First BPE token exact match (%)")
ax1.set_ylim(-6, 104)
ax1.axhline(50, color="#dddddd", lw=0.9, ls=":", zorder=0)

ax2.set_title("Target needle mean log-prob (nats) — AS-wSt retains\n-8.1 at 16k (+5.1 to +9.6 nats over all prior 350M)", fontsize=9.2)
ax2.set_ylabel("Mean target log-probability (nats)")
ax2.set_ylim(-19.5, -0.5)
ax2.legend(fontsize=7.3, frameon=False, loc="lower left")

for ax in (ax0, ax1, ax2):
    ax.set_xscale("log", base=2)
    ax.set_xticks(X)
    ax.set_xticklabels(["2k", "4k", "8k", "16k"])
    ax.set_xlim(1800, 29000)
    ax.axvline(2048, color="#cccccc", lw=1.0, ls="--", zorder=0)
    ax.set_xlabel("context length (train T = 2048)")
    ax.grid(axis="y", color="#eeeeee")
    ax.spines[["top", "right"]].set_visible(False)

fig.suptitle(
    "S-NIAH v2 on all 6 clean 350M / 2.5B tok checkpoints (350m_fw25_rng, n = 200/length, seed 1337)",
    fontsize=10.6,
)
fig.tight_layout()
fig.savefig(out / "niah_v2_350m_vs_length.png", dpi=150)
plt.close(fig)

# --- Figure 2: Depth-bin accuracy at 2k, 4k, 8k, 16k (2x2) ---
fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6), sharex=True, sharey=True)
centers = [10 * i + 5 for i in range(10)]
PANELS = [
    (axes[0, 0], "2048", "L = 2048 (1x train T)"),
    (axes[0, 1], "4096", "L = 4096 (2x train T)"),
    (axes[1, 0], "8192", "L = 8192 (4x train T)"),
    (axes[1, 1], "16384", "L = 16384 (8x train T)"),
]

for ax, Lkey, title in PANELS:
    ax.axvspan(10, 90, color="#f6f8fa", zorder=0)
    for row, lr, label, c, ls, mk, lw in RUNS_350:
        L = load(res350, row, lr)
        if L is None:
            continue
        b = [100.0 * v for v in L[Lkey]["acc_by_bin"]]
        zo = 4 if row == "aswstieltjes_q3_d2_zi_xs" else 3
        ax.plot(
            centers, b, color=c, ls=ls, lw=lw, marker=mk, ms=5.5,
            mfc=c if ls == "-" else "white", mec=c, mew=1.3,
            label=label, zorder=zo,
        )
    ax.set_title(title, fontsize=9.8)
    ax.set_xlim(0, 100)
    ax.set_ylim(-4, 104)
    ax.set_xticks([5, 25, 45, 65, 85, 95])
    ax.set_xticklabels(["5%", "25%", "45%", "65%", "85%", "95%"])
    ax.grid(axis="y", color="#eeeeee")
    ax.spines[["top", "right"]].set_visible(False)

axes[0, 0].set_ylabel("S-NIAH v2 exact match (%)")
axes[1, 0].set_ylabel("S-NIAH v2 exact match (%)")
axes[1, 0].set_xlabel("needle depth (% of context, bin centre)")
axes[1, 1].set_xlabel("needle depth (% of context, bin centre)")
axes[0, 1].legend(fontsize=7.8, frameon=False, loc="upper left")

fig.suptitle(
    "S-NIAH v2 accuracy by needle depth on all 6 clean 350M checkpoints (~20 samples/bin; shaded = interior bins 1-8)",
    fontsize=10.5,
)
fig.tight_layout()
fig.savefig(out / "niah_v2_350m_depth.png", dpi=150)
plt.close(fig)
print("wrote", out / "niah_v2_350m_vs_length.png", "and", out / "niah_v2_350m_depth.png")
