#!/usr/bin/env python3
"""Generate e003 long-document (up to 64k/128k) figures for eval-long-64k."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BASE = os.path.join(REPO_ROOT, "results", "lm1012", "125m_fw25_rng")
FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

ROWS = [
    ("softmax_xs", "softmax (NAPE)", "#d62728", "o", "-"),
    ("adatemp_xs", "AdaTemp softmax", "#ff7f0e", "s", "--"),
    ("ssmax_xs", "SSMax", "#9467bd", "^", "-."),
    ("wstieltjes_q3_d2_xs", "wStieltjes q3/d2 (fixed)", "#1f77b4", "D", "-"),
    ("aswstieltjes_q3_d2_zi_xs", "AS-wStieltjes q3/d2", "#17becf", "P", "-"),
    ("asentmax_zi_xs", "ASEntmax", "#2ca02c", "v", "-"),
]


def load_suite(suite: str):
    out = {}
    for row, *_ in ROWS:
        p = os.path.join(BASE, row, "lr1.2e-3", f"{suite}.json")
        with open(p) as f:
            out[row] = json.load(f)
    return out


def fmt_k(L: int) -> str:
    return f"{L // 1024}k"


def plot_length_pair(suite_64, suite_128, title_64, title_128, suptitle, out_path):
    d64 = load_suite(suite_64)
    d128 = load_suite(suite_128)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=180)

    for ax, data, title in [
        (axes[0], d64, title_64),
        (axes[1], d128, title_128),
    ]:
        lens = sorted(int(k) for k in data[ROWS[0][0]]["lengths"].keys())
        xs = np.array(lens, dtype=float)
        for row, label, color, marker, ls in ROWS:
            ys = [data[row]["lengths"][str(L)]["val_loss"] for L in lens]
            ax.plot(xs, ys, label=label, color=color, marker=marker, linestyle=ls,
                    linewidth=2.0, markersize=6)

        ax.set_xscale("log", base=2)
        ax.set_xticks(lens)
        ax.set_xticklabels([fmt_k(L) for L in lens])
        ax.set_xlabel("Evaluation sequence length (tokens)")
        ax.set_ylabel("Validation loss (nats/token)")
        ax.set_title(title)
        if 2048 in lens:
            ax.axvline(2048, color="#666666", linestyle=":", linewidth=1.1, alpha=0.8)
            ax.text(2048 * 1.05, ax.get_ylim()[1] - 0.03 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
                    "train T=2k", fontsize=8, color="#555555", va="top")
        ax.axvline(16384, color="#888888", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.text(16384 * 1.05, ax.get_ylim()[1] - 0.03 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
                "prior 16k", fontsize=8, color="#666666", va="top")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               ncol=3, frameon=True, framealpha=0.95)
    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_buckets(out_path):
    suites = [
        ("arxiv_64k", "65536", "ArXiv 64k (128 docs, L=65,536; 4k/bucket)"),
        ("pg19_64k", "65536", "PG-19 64k (64 docs, L=65,536; 4k/bucket)"),
        ("arxiv_128k", "131072", "ArXiv 128k (64 docs, L=131,072; 8k/bucket)"),
        ("pg19_128k", "131072", "PG-19 128k (29 docs, L=131,072; 8k/bucket)"),
    ]
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), dpi=180)
    for ax, (suite, L_str, title) in zip(axes.flat, suites):
        data = load_suite(suite)
        edges = data[ROWS[0][0]]["lengths"][L_str]["bucket_edges"]
        mids = [(edges[i] + edges[i + 1]) / 2.0 / 1024.0 for i in range(len(edges) - 1)]
        for row, label, color, marker, ls in ROWS:
            b = data[row]["lengths"][L_str]["bucket_loss"]
            ax.plot(mids, b, label=label, color=color, marker=marker, linestyle=ls,
                    linewidth=1.8, markersize=4.5)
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
    fig.suptitle("125M clean checkpoints (lr=1.2e-3, seed 1337): Per-position bucket loss at 64k and 128k",
                 fontsize=12.5, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    plot_length_pair(
        "arxiv_64k", "arxiv_128k",
        "ArXiv 64k cohort (128 matched docs, 2k → 64k)",
        "ArXiv 128k cohort (64 matched docs, 16k → 128k)",
        "125M clean checkpoints (lr=1.2e-3, seed 1337): ArXiv val loss through 64k and 128k",
        os.path.join(FIG_DIR, "arxiv_to_64k.png"),
    )
    plot_length_pair(
        "pg19_64k", "pg19_128k",
        "PG-19 64k cohort (64 matched books, 2k → 64k)",
        "PG-19 128k cohort (29 matched books, 16k → 128k)",
        "125M clean checkpoints (lr=1.2e-3, seed 1337): PG-19 val loss through 64k and 128k",
        os.path.join(FIG_DIR, "pg19_to_128k.png"),
    )
    plot_buckets(os.path.join(FIG_DIR, "bucket_loss_64k.png"))
