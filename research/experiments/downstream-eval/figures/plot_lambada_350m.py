"""e013 + e016 figure: LAMBADA acc/ppl and HellaSwag acc_norm on the clean 350M runs (tag 350m_fw25_rng) vs 125M clean means.
Usage: python plot_lambada_350m.py <repo root>
"""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
res350 = root / "results/lm1012/350m_fw25_rng"
res125 = root / "results/lm1012/125m_fw25_rng"
out = Path(__file__).parent

MAPS = [
    ("softmax_xs", "softmax", "#2a78d6"),
    ("asentmax_zi_xs", "ASEntmax", "#eb6834"),
    ("wstieltjes_q3_d2_xs", "wStieltjes\nq3/d2", "#1baf7a"),
    ("aswstieltjes_q3_d2_zi_xs", "AS-wStieltjes\nq3/d2", "#8b5cf6"),
]
RUNS_350 = [
    ("lr6e-4", "v", True, -0.14, "350M lr 6e-4 (s1337)"),
    ("lr1.2e-3", "o", False, 0.14, "350M lr 1.2e-3 (s1337)"),
]
SEEDS_125 = ["lr1.2e-3", "lr1.2e-3_s1", "lr1.2e-3_s2"]


def load_metrics(base, row, run):
    p = base / row / run / "lmeval.json"
    if not p.exists():
        return None
    d = json.load(open(p))["results"]
    L = d["lambada_openai"]
    H = d["hellaswag"]
    return (
        100.0 * L["acc,none"], 100.0 * L["acc_stderr,none"],
        L["perplexity,none"], L["perplexity_stderr,none"],
        100.0 * H["acc_norm,none"], 100.0 * H["acc_norm_stderr,none"],
    )


fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
PANELS = [
    (axes[0], 0, "LAMBADA last-word accuracy (%)", (20.5, 32.0)),
    (axes[1], 2, "LAMBADA last-word perplexity", (44.0, 114.0)),
    (axes[2], 4, "HellaSwag acc_norm (%)", (28.5, 33.5)),
]

for ax, k, ylab, ylim in PANELS:
    for i, (row, name, c) in enumerate(MAPS):
        # 125M reference bar (3-seed mean for softmax/ASEntmax/wStieltjes, s1337 for AS-wStieltjes)
        vals125 = [load_metrics(res125, row, s) for s in SEEDS_125]
        vals125 = [v[k] for v in vals125 if v is not None]
        if vals125:
            mu125 = sum(vals125) / len(vals125)
            ax.hlines(mu125, i - 0.28, i + 0.28, color=c, ls="--", lw=1.6, alpha=0.6, zorder=2)

        avail = [(run, m, filled, dx) for run, m, filled, dx, _ in RUNS_350 if load_metrics(res350, row, run) is not None]
        for run, m, filled, dx in avail:
            v = load_metrics(res350, row, run)
            x = i if len(avail) == 1 else i + dx
            ax.errorbar(
                x, v[k], yerr=v[k + 1],
                fmt=m, ms=7.5, color=c,
                mfc=c if filled else "white", mec=c, mew=1.6,
                capsize=2.5, lw=1.2, zorder=3,
            )
            lbl = f"{v[k]:.1f}"
            va = "bottom" if k != 2 else "top"
            dy = 0.25 if k != 2 else -2.2
            if k == 4:
                dy = 0.14
            ax.text(
                x, v[k] + (v[k + 1] + dy if va == "bottom" else -(v[k + 1] + abs(dy))),
                lbl, ha="center", va=va, fontsize=7.5, color="#222222",
            )

    ax.set_xticks(range(len(MAPS)))
    ax.set_xticklabels([m[1] for m in MAPS], fontsize=8.8)
    ax.set_xlim(-0.55, len(MAPS) - 0.45)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylab, fontsize=9)
    ax.grid(axis="y", color="#eeeeee")
    ax.spines[["top", "right"]].set_visible(False)

handles = [
    plt.Line2D([], [], marker="v", ls="", color="#444444", mfc="#444444", ms=7.5, label="350M lr 6e-4 (s1337)"),
    plt.Line2D([], [], marker="o", ls="", color="#444444", mfc="white", mew=1.6, ms=7.5, label="350M lr 1.2e-3 (s1337)"),
    plt.Line2D([], [], color="#555555", ls="--", lw=1.6, alpha=0.75, label="125M lr 1.2e-3 (3-seed; s1337 AS-wSt)"),
]
axes[0].legend(handles=handles, fontsize=7.5, frameon=False, loc="lower left")
fig.suptitle(
    "Zero-shot LAMBADA-openai (n=5153) & HellaSwag (n=10042): clean 350M (n=6) vs 125M (T=2048, 2.5B tok; bars = 1 SE)",
    fontsize=10,
)
fig.tight_layout()
fig.savefig(out / "lambada_350m_clean.png", dpi=150)
print(f"wrote {out / 'lambada_350m_clean.png'}")
