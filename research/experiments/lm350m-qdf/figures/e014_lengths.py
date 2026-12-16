"""e014: 350M loss vs eval length on fineweb25B without replay (350m_fw25_rng: e012 + e014)
overlaid with clean 125M references (125m_fw25_rng, dotted). Reads local results/lm1012."""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "../../../../results/lm1012")
SETS = [("lengths_16k", "FineWeb val"), ("arxiv", "ArXiv"), ("pg19", "PG-19")]
TICKS = [512, 1024, 2048, 4096, 8192, 16384]
C = {
    "softmax_xs": "#4c72b0",
    "asentmax_zi_xs": "#dd8452",
    "wstieltjes_q3_d2_xs": "#55a868",
    "aswstieltjes_q3_d2_zi_xs": "#8172b3",
}
NAME = {
    "softmax_xs": "softmax",
    "asentmax_zi_xs": "ASEntmax",
    "wstieltjes_q3_d2_xs": "wStieltjes q3/d2",
    "aswstieltjes_q3_d2_zi_xs": "ASwStieltjes q3/d2",
}


def curve(tag, row, sub, name):
    L = json.load(open(f"{ROOT}/{tag}/{row}/{sub}/{name}.json"))["lengths"]
    xs = sorted(L, key=int)
    return np.array([int(x) for x in xs]), np.array([L[x]["val_loss"] for x in xs])


fig, ax = plt.subplots(1, 3, figsize=(16.0, 4.8))
for a, (name, title) in zip(ax, SETS):
    # 125M clean references (dotted, thin)
    for row, sub, ls_ref, alpha in [
        ("softmax_xs", "lr1.2e-3", ":", 0.50),
        ("asentmax_zi_xs", "lr1.2e-3", ":", 0.50),
        ("wstieltjes_q3_d2_xs", "lr1.2e-3", ":", 0.50),
        ("aswstieltjes_q3_d2_zi_xs", "lr1.2e-3", ":", 0.55),
    ]:
        p = f"{ROOT}/125m_fw25_rng/{row}/{sub}/{name}.json"
        if os.path.exists(p):
            x, y = curve("125m_fw25_rng", row, sub, name)
            a.plot(x, y, color=C[row], ls=ls_ref, lw=1.1, alpha=alpha,
                   label=f"125M {NAME[row]} {sub[2:]}")
    # 350M clean runs (e012 + e014)
    for row, sub, ls, mk, lw in [
        ("softmax_xs", "lr1.2e-3", "-", "o", 2.0),
        ("softmax_xs", "lr6e-4", "--", "s", 1.4),
        ("wstieltjes_q3_d2_xs", "lr1.2e-3", "-", "o", 1.8),
        ("wstieltjes_q3_d2_xs", "lr6e-4", "--", "s", 1.7),
        ("wstieltjes_q3_d2_xs", "lr3e-4", "-.", "^", 2.0),
        ("asentmax_zi_xs", "lr6e-4", "-", "D", 2.1),
        ("aswstieltjes_q3_d2_zi_xs", "lr6e-4", "-", "*", 2.5),
    ]:
        p = f"{ROOT}/350m_fw25_rng/{row}/{sub}/{name}.json"
        if os.path.exists(p):
            x, y = curve("350m_fw25_rng", row, sub, name)
            ms = 7.0 if mk == "*" else 4.3
            a.plot(x, y, color=C[row], ls=ls, marker=mk, ms=ms, lw=lw,
                   label=f"350M {NAME[row]} {sub[2:]}")
    a.axvline(2048, color="0.7", lw=1, ls=":")
    a.set(xscale="log", xlabel="eval length (tokens)", ylabel="loss",
          title=f"e012+e014: 350M vs 125M {title} (seed 1337)")
    a.set_xticks(TICKS); a.set_xticklabels(["512", "1k", "2k", "4k", "8k", "16k"]); a.minorticks_off()
    a.grid(alpha=0.25)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)

ax[0].legend(fontsize=6.8, loc="upper right", handlelength=2.6)
fig.tight_layout()
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "e014_lengths.png")
fig.savefig(out, dpi=130); print("wrote", out)
