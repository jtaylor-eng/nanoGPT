"""e014 diagnostic: per-position loss at L=16384 (ArXiv and PG-19, 350M e012+e014 vs 125M)
and layer-wise NoPE tail support at ArXiv L=16384."""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "../../../../results/lm1012")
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


def buckets(tag, row, sub, name):
    b = json.load(open(f"{ROOT}/{tag}/{row}/{sub}/{name}.json"))["lengths"]["16384"]
    edges = np.array(b["bucket_edges"], dtype=float)
    mids = 0.5 * (edges[:-1] + edges[1:]) / 1024.0
    return mids, np.array(b["bucket_loss"], dtype=float)


fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.8))

for a, (name, title) in zip(ax[:2], [("arxiv", "ArXiv L=16k per-position loss"), ("pg19", "PG-19 L=16k per-position loss")]):
    for row, sub in [
        ("softmax_xs", "lr1.2e-3"),
        ("asentmax_zi_xs", "lr1.2e-3"),
        ("aswstieltjes_q3_d2_zi_xs", "lr1.2e-3"),
    ]:
        p = f"{ROOT}/125m_fw25_rng/{row}/{sub}/{name}.json"
        if os.path.exists(p):
            x, y = buckets("125m_fw25_rng", row, sub, name)
            a.plot(x, y, color=C[row], ls=":", lw=1.2, alpha=0.60, label=f"125M {NAME[row]} {sub[2:]}")
    for row, sub, ls, mk, lw in [
        ("softmax_xs", "lr1.2e-3", "-", "o", 1.9),
        ("wstieltjes_q3_d2_xs", "lr1.2e-3", "-", "o", 1.7),
        ("wstieltjes_q3_d2_xs", "lr6e-4", "--", "s", 1.6),
        ("wstieltjes_q3_d2_xs", "lr3e-4", "-.", "^", 1.9),
        ("asentmax_zi_xs", "lr6e-4", "-", "D", 2.0),
        ("aswstieltjes_q3_d2_zi_xs", "lr6e-4", "-", "*", 2.4),
    ]:
        p = f"{ROOT}/350m_fw25_rng/{row}/{sub}/{name}.json"
        if os.path.exists(p):
            x, y = buckets("350m_fw25_rng", row, sub, name)
            ms = 6.5 if mk == "*" else 3.5
            a.plot(x, y, color=C[row], ls=ls, marker=mk, ms=ms, lw=lw, label=f"350M {NAME[row]} {sub[2:]}")
    a.axvline(2.0, color="0.6", lw=1, ls=":")
    a.set(xlabel="token position (k)", ylabel="loss", title=title)
    a.set_xticks([0, 2, 4, 8, 12, 16])
    a.grid(alpha=0.25)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)

ax[0].set_ylim(3.22, 4.55)
ax[0].legend(fontsize=6.6, loc="lower right", ncol=2, handlelength=2.0)

# Panel 3: Layer-wise NoPE mean support at ArXiv L=16384 (log scale)
a = ax[2]
for row, sub, ls, mk, lw in [
    ("asentmax_zi_xs", "lr6e-4", "-", "D", 2.0),
    ("aswstieltjes_q3_d2_zi_xs", "lr6e-4", "-", "*", 2.4),
    ("wstieltjes_q3_d2_xs", "lr3e-4", "-.", "^", 1.9),
    ("wstieltjes_q3_d2_xs", "lr6e-4", "--", "s", 1.7),
    ("wstieltjes_q3_d2_xs", "lr1.2e-3", "-", "o", 1.8),
]:
    p = f"{ROOT}/350m_fw25_rng/{row}/{sub}/arxiv.json"
    if os.path.exists(p):
        recs = json.load(open(p))["stats"]["16384"]
        sups = np.array([r["support_tail"] for r in recs])[:, 8:]
        ms = 6.5 if mk == "*" else 4.0
        a.plot(np.arange(len(recs)), sups.mean(axis=1), color=C[row], ls=ls, marker=mk, ms=ms, lw=lw,
               label=f"350M {NAME[row]} {sub[2:]} ({(sups<1.5).sum()}/192 <1.5)")
a.axhline(1.5, color="crimson", ls=":", lw=1.2, label="collapse threshold (1.5)")
a.set(yscale="log", xlabel="layer (0..23)", ylabel="mean NoPE tail support (keys)",
      title="ArXiv 16k: layer-wise NoPE support")
a.set_xticks([0, 4, 8, 12, 16, 20, 23])
a.grid(alpha=0.25)
for s in ("top", "right"):
    a.spines[s].set_visible(False)
a.legend(fontsize=7.0, loc="lower right")

fig.tight_layout()
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "e014_per_pos_nope.png")
fig.savefig(out, dpi=130); print("wrote", out)
