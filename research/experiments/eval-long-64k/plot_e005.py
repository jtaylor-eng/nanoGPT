#!/usr/bin/env python3
"""Generate e005/e006 350M long-document (up to 64k/128k) figures + 125M vs 350M comparison."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BASE_350 = os.path.join(REPO_ROOT, "results", "lm1012", "350m_fw25_rng")
BASE_125 = os.path.join(REPO_ROOT, "results", "lm1012", "125m_fw25_rng")
FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

ROWS_350 = [
    ("softmax_xs", "lr6e-4", "softmax (NAPE) lr=6e-4", "#d62728", "o", "-"),
    ("softmax_xs", "lr1.2e-3", "softmax (NAPE) lr=1.2e-3", "#ff9896", "o", "--"),
    ("wstieltjes_q3_d2_xs", "lr6e-4", "wStieltjes q3/d2 lr=6e-4", "#1f77b4", "D", "-"),
    ("wstieltjes_q3_d2_xs", "lr1.2e-3", "wStieltjes q3/d2 lr=1.2e-3", "#aec7e8", "D", "--"),
    ("aswstieltjes_q3_d2_zi_xs", "lr6e-4", "AS-wStieltjes q3/d2 lr=6e-4", "#17becf", "P", "-"),
    ("asentmax_zi_xs", "lr6e-4", "ASEntmax lr=6e-4", "#2ca02c", "v", "-"),
]


def load_suite_350(suite: str):
    out = {}
    for row, lr, *_ in ROWS_350:
        p = os.path.join(BASE_350, row, lr, f"{suite}.json")
        with open(p) as f:
            out[(row, lr)] = json.load(f)
    return out


def load_suite_125(suite: str, rows):
    out = {}
    for row in rows:
        p = os.path.join(BASE_125, row, "lr1.2e-3", f"{suite}.json")
        with open(p) as f:
            out[row] = json.load(f)
    return out


def fmt_k(L: int) -> str:
    return f"{L // 1024}k"


def plot_length_pair(suite_64, suite_128, title_64, title_128, suptitle, out_path):
    d64 = load_suite_350(suite_64)
    d128 = load_suite_350(suite_128)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=180)

    key0 = (ROWS_350[0][0], ROWS_350[0][1])
    for ax, data, title in [
        (axes[0], d64, title_64),
        (axes[1], d128, title_128),
    ]:
        lens = sorted(int(k) for k in data[key0]["lengths"].keys())
        xs = np.array(lens, dtype=float)
        for row, lr, label, color, marker, ls in ROWS_350:
            ys = [data[(row, lr)]["lengths"][str(L)]["val_loss"] for L in lens]
            lw = 2.2 if ls == "-" else 1.7
            ax.plot(xs, ys, label=label, color=color, marker=marker, linestyle=ls,
                    linewidth=lw, markersize=6)

        ax.set_xscale("log", base=2)
        ax.set_xticks(lens)
        ax.set_xticklabels([fmt_k(L) for L in lens])
        ax.set_xlabel("Evaluation sequence length (tokens)")
        ax.set_ylabel("Validation loss (nats/token)")
        ax.set_title(title)
        ylim = ax.get_ylim()
        y_txt = ylim[1] - 0.03 * (ylim[1] - ylim[0])
        if 2048 in lens:
            ax.axvline(2048, color="#666666", linestyle=":", linewidth=1.1, alpha=0.8)
            ax.text(2048 * 1.05, y_txt, "train T=2k", fontsize=8, color="#555555", va="top")
        ax.axvline(16384, color="#888888", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.text(16384 * 1.05, y_txt, "prior 16k", fontsize=8, color="#666666", va="top")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               ncol=3, frameon=True, framealpha=0.95)
    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.84])
    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_buckets(out_path):
    suites = [
        ("arxiv_64k", "65536", "ArXiv 64k (128 docs, L=65,536; 4k/bucket)"),
        ("pg19_64k", "65536", "PG-19 64k (64 books, L=65,536; 4k/bucket)"),
        ("arxiv_128k", "131072", "ArXiv 128k (32 docs, L=131,072; 8k/bucket)"),
        ("pg19_128k", "131072", "PG-19 128k (29 books, L=131,072; 8k/bucket)"),
    ]
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.3), dpi=180)
    key0 = (ROWS_350[0][0], ROWS_350[0][1])
    for ax, (suite, L_str, title) in zip(axes.flat, suites):
        data = load_suite_350(suite)
        edges = data[key0]["lengths"][L_str]["bucket_edges"]
        mids = [(edges[i] + edges[i + 1]) / 2.0 / 1024.0 for i in range(len(edges) - 1)]
        for row, lr, label, color, marker, ls in ROWS_350:
            b = data[(row, lr)]["lengths"][L_str]["bucket_loss"]
            lw = 2.0 if ls == "-" else 1.5
            ax.plot(mids, b, label=label, color=color, marker=marker, linestyle=ls,
                    linewidth=lw, markersize=4.5)
        ax.axvline(16.0, color="#888888", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xlabel("Token position within document (k tokens)")
        ax.set_ylabel("Bucket val loss (nats/token)")
        ax.set_title(title)
        L_k = int(L_str) // 1024
        ax.set_xlim(0, L_k)
        ax.set_xticks(np.linspace(0, L_k, 5))
        ax.set_xticklabels([f"{int(x)}k" for x in np.linspace(0, L_k, 5)])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955),
               ncol=3, frameon=True, framealpha=0.95)
    fig.suptitle("350M clean checkpoints (seed 1337): Per-position bucket loss at 64k and 128k",
                 fontsize=12.5, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_scale_delta(out_path):
    """Compare Δ(model - best_softmax) across length for 125M (lr=1.2e-3) vs 350M (lr=6e-4)."""
    panels = [
        ("arxiv_64k", "ArXiv 64k (128 matched docs)"),
        ("arxiv_128k", "ArXiv 128k (125M: 64d, 350M: 32d)"),
        ("pg19_64k", "PG-19 64k (64 matched books)"),
        ("pg19_128k", "PG-19 128k (29 matched books)"),
    ]
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.8,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), dpi=180)
    rows_125 = ["softmax_xs", "wstieltjes_q3_d2_xs", "aswstieltjes_q3_d2_zi_xs", "asentmax_zi_xs"]

    for ax, (suite, title) in zip(axes.flat, panels):
        d125 = load_suite_125(suite, rows_125)
        d350 = load_suite_350(suite)
        lens = sorted(int(k) for k in d350[("softmax_xs", "lr6e-4")]["lengths"].keys())
        xs = np.array(lens, dtype=float)

        sm125 = np.array([d125["softmax_xs"]["lengths"][str(L)]["val_loss"] for L in lens])
        sm350 = np.array([d350[("softmax_xs", "lr6e-4")]["lengths"][str(L)]["val_loss"] for L in lens])

        series = [
            (np.array([d125["wstieltjes_q3_d2_xs"]["lengths"][str(L)]["val_loss"] for L in lens]) - sm125,
             "125M wStieltjes q3/d2 (lr=1.2e-3)", "#1f77b4", "D", "--", 1.7),
            (np.array([d125["aswstieltjes_q3_d2_zi_xs"]["lengths"][str(L)]["val_loss"] for L in lens]) - sm125,
             "125M AS-wStieltjes q3/d2 (lr=1.2e-3)", "#17becf", "P", "--", 1.7),
            (np.array([d125["asentmax_zi_xs"]["lengths"][str(L)]["val_loss"] for L in lens]) - sm125,
             "125M ASEntmax (lr=1.2e-3)", "#2ca02c", "v", "--", 1.7),
            (np.array([d350[("wstieltjes_q3_d2_xs", "lr6e-4")]["lengths"][str(L)]["val_loss"] for L in lens]) - sm350,
             "350M wStieltjes q3/d2 (lr=6e-4)", "#1f77b4", "D", "-", 2.3),
            (np.array([d350[("aswstieltjes_q3_d2_zi_xs", "lr6e-4")]["lengths"][str(L)]["val_loss"] for L in lens]) - sm350,
             "350M AS-wStieltjes q3/d2 (lr=6e-4)", "#17becf", "P", "-", 2.3),
            (np.array([d350[("asentmax_zi_xs", "lr6e-4")]["lengths"][str(L)]["val_loss"] for L in lens]) - sm350,
             "350M ASEntmax (lr=6e-4)", "#2ca02c", "v", "-", 2.3),
        ]
        ax.axhline(0.0, color="#d62728", linestyle=":", linewidth=1.3, label="softmax baseline (0.0)")
        for ys, label, color, marker, ls, lw in series:
            ax.plot(xs, ys, label=label, color=color, marker=marker, linestyle=ls,
                    linewidth=lw, markersize=5.5)

        ax.set_xscale("log", base=2)
        ax.set_xticks(lens)
        ax.set_xticklabels([fmt_k(L) for L in lens])
        ax.set_xlabel("Evaluation sequence length (tokens)")
        ax.set_ylabel("Δ val loss vs best softmax (nats; <0 better)")
        ax.set_title(title)
        ax.axvline(16384, color="#888888", linestyle="--", linewidth=0.9, alpha=0.6)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955),
               ncol=4, frameon=True, framealpha=0.95)
    fig.suptitle("Scale comparison (125M vs 350M): Sparse-attention gain over softmax through 64k and 128k",
                 fontsize=12.5, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    plot_length_pair(
        "arxiv_64k", "arxiv_128k",
        "ArXiv 64k cohort (128 matched docs, 2k → 64k)",
        "ArXiv 128k cohort (32 matched docs, 16k → 128k)",
        "350M clean checkpoints (seed 1337): ArXiv val loss through 64k and 128k",
        os.path.join(FIG_DIR, "arxiv_to_64k_350m.png"),
    )
    plot_length_pair(
        "pg19_64k", "pg19_128k",
        "PG-19 64k cohort (64 matched books, 2k → 64k)",
        "PG-19 128k cohort (29 matched books, 16k → 128k)",
        "350M clean checkpoints (seed 1337): PG-19 val loss through 64k and 128k",
        os.path.join(FIG_DIR, "pg19_to_128k_350m.png"),
    )
    plot_buckets(os.path.join(FIG_DIR, "bucket_loss_64k_350m.png"))
    plot_scale_delta(os.path.join(FIG_DIR, "scale_125m_vs_350m.png"))
