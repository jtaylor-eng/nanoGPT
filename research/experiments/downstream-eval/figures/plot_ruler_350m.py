"""Official RULER S-NIAH-1 & S-NIAH-2 exact-match figure for 350M (unnorm vs QK-Norm, 2.5B FineWeb).
Usage: python plot_ruler_350m.py <repo root>
Writes: figures/ruler_sniah_350m_vs_length.png
"""
import json
import math
import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
res = root / "results/lm1012"
out = Path(__file__).parent

LENS = ["2048", "4096", "8192", "16384"]
X = [int(l) for l in LENS]

RUNS = [
    ("350m_qkn_rng/wstieltjes_q3_d2_xs_qkn/lr1.2e-3",       "wStieltjes q3/d2 + QK-Norm (1.2e-3)",    "#159968", "-",  "^", 2.7, 5),
    ("350m_qkn_rng/aswstieltjes_q3_d2_zi_xs_qkn/lr1.2e-3",  "AS-wStieltjes + QK-Norm (1.2e-3)",       "#7c3aed", "-",  "D", 2.0, 4),
    ("350m_qkn_rng/softmax_xs_qkn/lr1.2e-3",                "Softmax + QK-Norm (1.2e-3)",             "#2563eb", "-",  "o", 2.0, 4),
    ("350m_fw25_rng/aswstieltjes_q3_d2_zi_xs/lr6e-4",       "AS-wStieltjes unnorm (6e-4)",            "#a78bfa", "--", "D", 1.6, 3),
    ("350m_fw25_rng/wstieltjes_q3_d2_xs/lr6e-4",            "wStieltjes q3/d2 unnorm (6e-4)",         "#0e7c55", "--", "^", 1.6, 3),
    ("350m_fw25_rng/softmax_xs/lr6e-4",                     "Softmax unnorm (6e-4)",                  "#60a5fa", "--", "o", 1.6, 3),
]

# Completed S-NIAH-1 points for unnorm 350M ASEntmax (job 9115017_1 timed out during S-NIAH-2 4k)
ASENTMAX_S1 = [44.0, 9.0, 3.0, 2.0]

# arXiv 2506.16640 Table 4 reference (420M LLaMA-3, 7B DCLM-Edu = 1x Chinchilla)
PAPER_REF = {
    "s_niah_1": ([2048, 4096, 8192, 16384], [100.0, 100.0, 99.8, 97.4]),
    "s_niah_2": ([2048, 4096, 8192],        [99.4,  83.2,  25.4]),
}


def se(p_pct: float, n: int = 100) -> float:
    p = p_pct / 100.0
    return 100.0 * math.sqrt(max(p * (1.0 - p), 1e-9) / n)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), sharey=True)

PANELS = [
    (ax1, "s_niah_1", "RULER S-NIAH-1 (noise haystack)"),
    (ax2, "s_niah_2", "RULER S-NIAH-2 (Paul Graham essays)"),
]

# Right-edge label vertical offsets (pt) to prevent collisions at L=16384
OFFSETS = {
    "s_niah_1": {
        "350m_qkn_rng/wstieltjes_q3_d2_xs_qkn/lr1.2e-3":       0,
        "350m_qkn_rng/aswstieltjes_q3_d2_zi_xs_qkn/lr1.2e-3": 24,
        "350m_fw25_rng/aswstieltjes_q3_d2_zi_xs/lr6e-4":      17,
        "asentmax_s1":                                        10,
        "350m_fw25_rng/wstieltjes_q3_d2_xs/lr6e-4":            3,
        "350m_fw25_rng/softmax_xs/lr6e-4":                    -4,
        "350m_qkn_rng/softmax_xs_qkn/lr1.2e-3":              -11,
    },
    "s_niah_2": {
        "350m_qkn_rng/wstieltjes_q3_d2_xs_qkn/lr1.2e-3":       0,
        "350m_qkn_rng/aswstieltjes_q3_d2_zi_xs_qkn/lr1.2e-3": 20,
        "350m_fw25_rng/aswstieltjes_q3_d2_zi_xs/lr6e-4":      13,
        "350m_fw25_rng/wstieltjes_q3_d2_xs/lr6e-4":            6,
        "350m_fw25_rng/softmax_xs/lr6e-4":                    -1,
        "350m_qkn_rng/softmax_xs_qkn/lr1.2e-3":               -8,
    },
}

for ax, task, title in PANELS:
    # Paper 420M ASEntmax 7B DCLM-Edu reference
    px, py = PAPER_REF[task]
    ax.plot(
        px, py, color="#eb6834", ls=":", lw=1.9, alpha=0.80, marker="s", ms=4.8, mfc="white",
        label="Paper 420M ASEntmax (7B DCLM-Edu, ref)", zorder=2,
    )
    ax.annotate(
        f"{py[-1]:.1f}%", (px[-1], py[-1]), xytext=(6, -2 if task == "s_niah_1" else -6),
        textcoords="offset points", va="center", fontsize=7.8, color="#c2410c",
    )

    if task == "s_niah_1":
        ax.errorbar(
            X, ASENTMAX_S1, yerr=[se(v) for v in ASENTMAX_S1],
            color="#eb6834", ls="--", lw=1.7, marker="s", ms=5.2, mfc="white", mec="#eb6834",
            mew=1.3, capsize=2.3, label="ASEntmax unnorm (6e-4, S-NIAH-1)", zorder=3,
        )
        ax.annotate(
            f"{ASENTMAX_S1[-1]:.0f}%", (X[-1], ASENTMAX_S1[-1]),
            xytext=(7, OFFSETS[task]["asentmax_s1"]), textcoords="offset points",
            va="center", fontsize=7.6, color="#eb6834", fontweight="bold",
        )

    for rel, label, c, ls, mk, lw, zo in RUNS:
        p = res / rel / "ruler_sniah.json"
        if not p.exists():
            continue
        td = json.load(open(p))["tasks"][task]
        ys = [100.0 * td[l]["acc"] for l in LENS]
        yerr = [se(v, td[l]["n"]) for v, l in zip(ys, LENS)]
        ax.errorbar(
            X, ys, yerr=yerr, color=c, ls=ls, lw=lw, marker=mk, ms=6.0 if zo == 5 else 5.2,
            mfc=c if ls == "-" else "white", mec=c, mew=1.4, capsize=2.5,
            label=label, zorder=zo,
        )
        ax.annotate(
            f"{ys[-1]:.0f}%", (X[-1], ys[-1]), xytext=(7, OFFSETS[task][rel]),
            textcoords="offset points", va="center",
            fontsize=8.6 if zo == 5 else 7.5, color=c, fontweight="bold",
        )
        # Highlight 8k crossing on S-NIAH-2 for wStieltjes + QK-Norm
        if task == "s_niah_2" and zo == 5:
            ax.annotate(
                f"{ys[2]:.0f}%", (X[2], ys[2]), xytext=(14, 12),
                textcoords="offset points", ha="left", fontsize=8.4, color=c, fontweight="bold",
            )

    ax.set_title(title, fontsize=10.2, fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_xticks(X)
    ax.set_xticklabels(["2k", "4k", "8k", "16k"])
    ax.set_xlim(1800, 25000)
    ax.set_ylim(-9, 107)
    ax.axvline(2048, color="#cccccc", lw=1.0, ls="--", zorder=0)
    ax.axhline(50, color="#e5e7eb", lw=0.9, ls=":", zorder=0)
    ax.set_xlabel("context length (train T = 2048)")
    ax.grid(axis="y", color="#eeeeee")
    ax.spines[["top", "right"]].set_visible(False)

ax1.set_ylabel("Exact 7-digit match (%)")
handles, labels = ax1.get_legend_handles_labels()
ax2.legend(handles, labels, fontsize=7.6, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.99))

fig.suptitle(
    "Official RULER S-NIAH on 350M / 2.5B FineWeb (0.35x Chinchilla, n = 100/length, seed 1337)",
    fontsize=11.0,
)
fig.tight_layout()
dst = out / "ruler_sniah_350m_vs_length.png"
fig.savefig(dst, dpi=160)
plt.close(fig)
print("wrote", dst)
