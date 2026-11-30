#!/usr/bin/env python3
"""Generate pe-rope-lerope direction figures from results/lm1012/125m_pe_rng/."""
import json
import math
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
RES_ROOT = REPO / "results" / "lm1012" / "125m_pe_rng"
FIG_DIR = pathlib.Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean NAPE 6/6 125M reference curves (125m_fw25_rng, fineweb25B, seed 1337, lr=1.2e-3)
NAPE_REF = {
    "softmax": {
        "val": 3.4026,
        "arxiv": {512: 4.3146, 1024: 4.1275, 2048: 3.9505, 4096: 4.0191, 8192: 4.1791, 16384: 4.2687},
        "fw16k": {512: 3.5054, 1024: 3.4425, 2048: 3.4047, 4096: 3.3935, 8192: 3.4021, 16384: 3.4148},
        "pg19":  {512: 3.8333, 1024: 3.7816, 2048: 3.7346, 4096: 3.7348, 8192: 3.7984, 16384: 3.8427},
    },
    "wstieltjes_q3_d2": {
        "val": 3.3958,
        "arxiv": {512: 4.2900, 1024: 4.0983, 2048: 3.8995, 4096: 3.8280, 8192: 3.7239, 16384: 3.6520},
        "fw16k": {512: 3.5039, 1024: 3.4409, 2048: 3.4027, 4096: 3.3855, 8192: 3.4008, 16384: 3.4547},
        "pg19":  {512: 3.8677, 1024: 3.8173, 2048: 3.7685, 4096: 3.7385, 8192: 3.7426, 16384: 3.7561},
    },
    "asentmax_zi": {
        "val": 3.4053,
        "arxiv": {512: 4.3011, 1024: 4.1020, 2048: 3.9005, 4096: 3.8237, 8192: 3.6975, 16384: 3.6044},
        "fw16k": {512: 3.5025, 1024: 3.4393, 2048: 3.4009, 4096: 3.3824, 8192: 3.3844, 16384: 3.4148},
        "pg19":  {512: 3.8384, 1024: 3.7877, 2048: 3.7388, 4096: 3.7098, 8192: 3.7103, 16384: 3.7118},
    },
}

MAPS = ["softmax", "wstieltjes_q3_d2", "asentmax_zi"]
MAP_LABELS = {"softmax": "Softmax", "wstieltjes_q3_d2": "wStieltjes (q3/d2)", "asentmax_zi": "ASEntmax"}
MAP_COLORS = {"softmax": "#1f77b4", "wstieltjes_q3_d2": "#d62728", "asentmax_zi": "#2ca02c"}
PES = ["rope", "lerope"]
PE_LABELS = {"rope": "RoPE", "lerope": "LeRoPE"}
RATIOS = [(12, 0), (6, 50), (3, 75)]  # (n_pe, nope_pct)
LENGTHS = [512, 1024, 2048, 4096, 8192, 16384]


def load_run(row):
    d = RES_ROOT / row / "lr1.2e-3"
    if not (d / "final.json").exists():
        return None
    out = {"final": json.loads((d / "final.json").read_text())}
    for key, fname in [
        ("arxiv", "arxiv.json"),
        ("arxiv_abf", "arxiv_abf.json"),
        ("fw16k", "lengths_16k.json"),
        ("fw16k_abf", "lengths_16k_abf.json"),
        ("pg19", "pg19.json"),
        ("pg19_abf", "pg19_abf.json"),
    ]:
        p = d / fname
        if p.exists():
            obj = json.loads(p.read_text())
            out[key] = {int(k): v["val_loss"] for k, v in obj["lengths"].items()}
            if "lerope_alpha" in obj and "lerope_alpha" not in out:
                out["lerope_alpha"] = obj["lerope_alpha"]
    return out


def plot_arxiv_vs_length(data):
    has_abf = any("arxiv_abf" in v for v in data.values())
    ncols = 2 if has_abf else 1
    fig, axes = plt.subplots(2, ncols, figsize=(6.2 * ncols, 8.2), sharex=True, sharey=True, squeeze=False)
    styles = {12: ("-", "o"), 6: ("--", "s"), 3: (":", "^")}

    for r_idx, pe in enumerate(PES):
        for c_idx, (mode, title_suf) in enumerate([("arxiv", "Vanilla eval (theta=10k)"), ("arxiv_abf", "ABF eval (theta=500k)")][:ncols]):
            ax = axes[r_idx][c_idx]
            # NAPE 6/6 reference lines
            for m in MAPS:
                ref_y = [NAPE_REF[m]["arxiv"][L] for L in LENGTHS]
                ax.plot(LENGTHS, ref_y, color=MAP_COLORS[m], ls="-.", lw=1.1, alpha=0.45,
                        label=f"{MAP_LABELS[m]} NAPE 6/6" if (r_idx == 0 and c_idx == 0) else None)
            # PE runs
            for m in MAPS:
                for n_pe, nope_pct in RATIOS:
                    row = f"{m}_{pe}_r{n_pe}"
                    if row not in data or mode not in data[row]:
                        continue
                    ls, mk = styles[n_pe]
                    ys = [data[row][mode][L] for L in LENGTHS]
                    ax.plot(LENGTHS, ys, color=MAP_COLORS[m], ls=ls, marker=mk, ms=4.5, lw=1.8,
                            label=f"{MAP_LABELS[m]} {nope_pct}% NoPE (r{n_pe})")
            ax.axvline(2048, color="gray", ls=":", lw=1.0, alpha=0.7)
            ax.set_xscale("log", base=2)
            ax.set_xticks(LENGTHS)
            ax.set_xticklabels(["512", "1k", "2k", "4k", "8k", "16k"])
            ax.set_title(f"{PE_LABELS[pe]} — {title_suf}")
            ax.grid(True, alpha=0.25)
            if c_idx == 0:
                ax.set_ylabel("ArXiv validation loss (nats)")
            if r_idx == 1:
                ax.set_xlabel("Context length")
            ax.legend(fontsize=7.5, ncol=1, loc="upper left")

    fig.suptitle("125M ArXiv Loss vs Context Length (RoPE / LeRoPE vs Clean NAPE 6/6)", fontsize=12)
    fig.tight_layout()
    out = FIG_DIR / "pe_arxiv_vs_length.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}")


def plot_nope_ratio(data):
    has_abf = any("arxiv_abf" in v for v in data.values())
    ncols = 3 if has_abf else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.5 * ncols, 4.6))
    pe_ls = {"rope": ("-", "o"), "lerope": ("--", "s")}
    xs_all = [0, 50, 75]

    for m in MAPS:
        axes[0].axhline(NAPE_REF[m]["val"], color=MAP_COLORS[m], ls=":", lw=1.1, alpha=0.5,
                        label=f"{MAP_LABELS[m]} NAPE 6/6")
        axes[1].axhline(NAPE_REF[m]["arxiv"][16384], color=MAP_COLORS[m], ls=":", lw=1.1, alpha=0.5,
                        label=f"{MAP_LABELS[m]} NAPE 6/6")
        if has_abf:
            axes[2].axhline(NAPE_REF[m]["arxiv"][16384], color=MAP_COLORS[m], ls=":", lw=1.1, alpha=0.5,
                            label=f"{MAP_LABELS[m]} NAPE 6/6")
        for pe in PES:
            ls, mk = pe_ls[pe]
            xs, y_val, y_ax = [], [], []
            xs_abf, y_abf = [], []
            for n_pe, nope_pct in RATIOS:
                row = f"{m}_{pe}_r{n_pe}"
                if row in data and "arxiv" in data[row]:
                    xs.append(nope_pct)
                    y_val.append(data[row]["final"]["val_loss"])
                    y_ax.append(data[row]["arxiv"][16384])
                if has_abf and row in data and "arxiv_abf" in data[row]:
                    xs_abf.append(nope_pct)
                    y_abf.append(data[row]["arxiv_abf"][16384])
            if xs:
                axes[0].plot(xs, y_val, color=MAP_COLORS[m], ls=ls, marker=mk, lw=1.8, ms=6,
                             label=f"{MAP_LABELS[m]} {PE_LABELS[pe]}")
                axes[1].plot(xs, y_ax, color=MAP_COLORS[m], ls=ls, marker=mk, lw=1.8, ms=6,
                             label=f"{MAP_LABELS[m]} {PE_LABELS[pe]}")
            if has_abf and xs_abf:
                axes[2].plot(xs_abf, y_abf, color=MAP_COLORS[m], ls=ls, marker=mk, lw=1.8, ms=6,
                             label=f"{MAP_LABELS[m]} {PE_LABELS[pe]}")

    axes[0].set_title("In-distribution FineWeb val@2048")
    axes[0].set_ylabel("Validation loss (nats)")
    axes[1].set_title("Long-context ArXiv 16k (vanilla)")
    axes[1].set_ylabel("ArXiv 16k loss (nats)")
    if has_abf:
        axes[2].set_title("Long-context ArXiv 16k (ABF 500k)")
        axes[2].set_ylabel("ArXiv 16k loss (nats)")
    for ax in axes:
        ax.set_xticks(xs_all)
        ax.set_xticklabels(["0% (r12)", "50% (r6)", "75% (r3)"])
        ax.set_xlabel("NoPE head ratio")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5)

    fig.suptitle("Effect of NoPE Head Ratio under RoPE & LeRoPE (125M, 2.5B tokens)", fontsize=12)
    fig.tight_layout()
    out = FIG_DIR / "pe_nope_ratio.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}")


def plot_lerope_freqs(data):
    lerope_rows = [(k, v["lerope_alpha"]) for k, v in sorted(data.items()) if "lerope_alpha" in v]
    if not lerope_rows:
        return
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ms = np.arange(len(lerope_rows[0][1]))
    ratio_styles = {"r12": ("-", "o"), "r6": ("--", "s"), "r3": (":", "^")}
    for row, alpha in lerope_rows:
        m = next(mp for mp in MAPS if row.startswith(mp))
        r_tag = row.split("_")[-1]
        ls, mk = ratio_styles.get(r_tag, ("-", "o"))
        mult = [math.exp(a) for a in alpha]
        ax.plot(ms, mult, color=MAP_COLORS[m], ls=ls, marker=mk, ms=4, lw=1.7,
                label=f"{MAP_LABELS[m]} LeRoPE ({r_tag})")
    ax.axhline(1.0, color="gray", ls=":", lw=1.1, label="Static RoPE (exp(0)=1)")
    ax.set_xlabel("Frequency band index m (0 = fastest, 31 = slowest)")
    ax.set_ylabel("Learned frequency multiplier exp(alpha_m)")
    ax.set_title("Learned LeRoPE Frequency Multipliers (125M, 4770 steps)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = FIG_DIR / "lerope_freqs.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    data = {}
    for m in MAPS:
        for pe in PES:
            for n_pe, _ in RATIOS:
                row = f"{m}_{pe}_r{n_pe}"
                r = load_run(row)
                if r is not None:
                    data[row] = r
    print(f"Loaded {len(data)} completed runs: {sorted(data.keys())}")
    if data:
        plot_arxiv_vs_length(data)
        plot_nope_ratio(data)
        plot_lerope_freqs(data)


if __name__ == "__main__":
    main()
