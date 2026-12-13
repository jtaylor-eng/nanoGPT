"""Fast NoPE attention-support, AS-scaler, and solver-residual diagnostic for SmolLM3 models."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smollm3.eval_long import load_model_for_eval
from smollm3.patch_attn import (
    _unwrap_smollm3_for_causal_lm,
    get_nope_layer_indices,
    measure_native_nope_score_gaps,
)


@torch.no_grad()
def _collect_as_scaler_stats(base_model, input_ids: torch.Tensor, nope_indices: list[int],
                             eval_positions: tuple[int, ...] = (4096, 32768, 65536, 131072)) -> dict:
    """Hook the 9 NoPE layers to measure learned beta, gamma, and extrapolated AS scaler(pos)."""
    captured: dict[int, dict] = {}
    handles = []

    def _make_hook(layer_idx: int, attn_mod):
        def _hook(_mod, args, kwargs):
            hidden_states = args[0] if len(args) > 0 else kwargs["hidden_states"]
            # Sample last 64 positions (tail queries)
            h_tail = hidden_states[:, -64:, :].to(attn_mod.scale_beta.weight.dtype)
            beta = F.softplus(attn_mod.scale_beta(h_tail).float())  # (B, n, H)
            gamma = 2.0 * torch.tanh(attn_mod.scale_gamma(h_tail).float())  # (B, n, H)
            rec = {
                "beta_mean": float(beta.mean().item()),
                "beta_p90": float(torch.quantile(beta.reshape(-1), 0.90).item()),
                "gamma_mean": float(gamma.mean().item()),
                "gamma_p10": float(torch.quantile(gamma.reshape(-1), 0.10).item()),
                "gamma_p90": float(torch.quantile(gamma.reshape(-1), 0.90).item()),
                "scaler_at_pos": {},
            }
            for pos in eval_positions:
                lp = math.log(float(pos) + 2.0)
                sc = 1.0 + beta * (lp ** gamma)
                rec["scaler_at_pos"][str(pos)] = {
                    "mean": float(sc.mean().item()),
                    "p10": float(torch.quantile(sc.reshape(-1), 0.10).item()),
                    "p90": float(torch.quantile(sc.reshape(-1), 0.90).item()),
                    "max": float(sc.max().item()),
                }
            captured[layer_idx] = rec
        return _hook

    try:
        for idx in nope_indices:
            attn_mod = base_model.model.layers[idx].self_attn
            if hasattr(attn_mod, "scale_beta") and hasattr(attn_mod, "scale_gamma"):
                handles.append(attn_mod.register_forward_pre_hook(_make_hook(idx, attn_mod), with_kwargs=True))
        if handles:
            base_model.model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return captured


@torch.no_grad()
def run_nope_diag(
    model,
    patch_meta: dict,
    data_file: str,
    doc_len: int,
    lengths: list[int],
    n_docs: int = 4,
    device: str = "cuda",
) -> dict:
    base = _unwrap_smollm3_for_causal_lm(model)
    nope_indices = get_nope_layer_indices(base.config)
    mode = patch_meta.get("mode", "softmax")
    arr = np.memmap(data_file, dtype=np.uint32, mode="r")
    total_docs = len(arr) // doc_len
    k_docs = min(total_docs, n_docs)

    out: dict = {"mode": mode, "nope_indices": nope_indices, "n_docs": k_docs, "lengths": {}}

    for L in lengths:
        t0 = time.time()
        if mode == "softmax":
            per_layer_acc: dict[int, list[dict]] = {idx: [] for idx in nope_indices}
            for d in range(k_docs):
                toks = np.asarray(arr[d * doc_len : d * doc_len + L], dtype=np.int64)
                ids = torch.from_numpy(toks).unsqueeze(0).to(device)
                g = measure_native_nope_score_gaps(model, ids, layers="nope9", n_sample_q=64)
                for idx, vals in g.items():
                    per_layer_acc[idx].append(vals)
            per_layer_mean = {}
            for idx, lst in per_layer_acc.items():
                if lst:
                    keys = lst[0].keys()
                    per_layer_mean[str(idx)] = {k: float(np.mean([x[k] for x in lst])) for k in keys}
            all_vals = list(per_layer_mean.values())
            mean_all = {k: float(np.mean([v[k] for v in all_vals])) for k in all_vals[0].keys()} if all_vals else {}
            out["lengths"][str(L)] = {
                "mean_across_nope9": mean_all,
                "per_layer": per_layer_mean,
                "eval_s": round(time.time() - t0, 2),
            }
            print(
                f"[diag softmax] L={L:5d}: eff_sup={mean_all.get('softmax_eff_support', 0):.1f} "
                f"ent={mean_all.get('softmax_entropy_mean', 0):.3f} "
                f"keys<=d4={mean_all.get('keys_within_d4_mean', 0):.1f} "
                f"keys<=d8={mean_all.get('keys_within_d8_mean', 0):.1f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
        else:
            is_entmax = mode in ("entmax", "asentmax")
            patched_indices = patch_meta.get("patched_indices") or nope_indices
            eval_indices = sorted(set(nope_indices) | set(patched_indices))
            for idx in eval_indices:
                attn = base.model.layers[idx].self_attn
                if hasattr(attn, "_stieltjes_cfg"):
                    attn.collect_stats = True
                    attn.collect_residual = not is_entmax
            per_layer_sup: dict[int, list[float]] = {idx: [] for idx in eval_indices}
            per_layer_ent: dict[int, list[float]] = {idx: [] for idx in eval_indices}
            per_layer_pmax: dict[int, list[float]] = {idx: [] for idx in eval_indices}
            per_layer_res: dict[int, list[float]] = {idx: [] for idx in eval_indices}
            try:
                for d in range(k_docs):
                    toks = np.asarray(arr[d * doc_len : d * doc_len + L], dtype=np.int64)
                    ids = torch.from_numpy(toks).unsqueeze(0).to(device)
                    base.model(input_ids=ids, use_cache=False)
                    for idx in eval_indices:
                        attn = base.model.layers[idx].self_attn
                        st = (getattr(attn, "last_diag", None) or {}).get("stats", {})
                        if st:
                            per_layer_sup[idx].append(float(np.mean(st["support_tail"])))
                            per_layer_ent[idx].append(float(np.mean(st["entropy_tail"])))
                            per_layer_pmax[idx].append(float(np.mean(st["pmax_tail"])))
                        if getattr(attn, "last_residual", None) is not None:
                            per_layer_res[idx].append(float(attn.last_residual.max().item()))
            finally:
                for idx in eval_indices:
                    attn = base.model.layers[idx].self_attn
                    if hasattr(attn, "_stieltjes_cfg"):
                        attn.collect_stats = False
                        attn.collect_residual = False

            per_layer = {}
            for idx in eval_indices:
                per_layer[str(idx)] = {
                    "support_tail_mean": float(np.mean(per_layer_sup[idx])) if per_layer_sup[idx] else 0.0,
                    "entropy_tail_mean": float(np.mean(per_layer_ent[idx])) if per_layer_ent[idx] else 0.0,
                    "pmax_tail_mean": float(np.mean(per_layer_pmax[idx])) if per_layer_pmax[idx] else 0.0,
                    "residual_max": float(np.max(per_layer_res[idx])) if per_layer_res[idx] else 0.0,
                }
            nope_vals = [per_layer[str(idx)] for idx in nope_indices if str(idx) in per_layer]
            mean_all = {
                "support_tail_mean": float(np.mean([v["support_tail_mean"] for v in nope_vals])),
                "entropy_tail_mean": float(np.mean([v["entropy_tail_mean"] for v in nope_vals])),
                "pmax_tail_mean": float(np.mean([v["pmax_tail_mean"] for v in nope_vals])),
                "residual_max": float(np.max([v["residual_max"] for v in nope_vals])),
            }
            rec = {
                "mean_across_nope9": mean_all,
                "per_layer": per_layer,
                "eval_s": round(time.time() - t0, 2),
            }
            if len(eval_indices) > len(nope_indices):
                rope_vals = [per_layer[str(idx)] for idx in eval_indices if idx not in set(nope_indices)]
                rec["mean_across_rope27"] = {
                    "support_tail_mean": float(np.mean([v["support_tail_mean"] for v in rope_vals])),
                    "entropy_tail_mean": float(np.mean([v["entropy_tail_mean"] for v in rope_vals])),
                    "pmax_tail_mean": float(np.mean([v["pmax_tail_mean"] for v in rope_vals])),
                    "residual_max": float(np.max([v["residual_max"] for v in rope_vals])),
                }
            if mode in ("aswstieltjes", "asentmax") and L == lengths[0]:
                # Measure learned AS scaler on first doc at shortest L (extrapolated to 4k..128k)
                toks = np.asarray(arr[0:L], dtype=np.int64)
                ids = torch.from_numpy(toks).unsqueeze(0).to(device)
                as_stats = _collect_as_scaler_stats(base, ids, eval_indices)
                rec["as_scaler"] = {str(k): v for k, v in as_stats.items()}
                if as_stats:
                    as_summary = {
                        "beta_mean": float(np.mean([v["beta_mean"] for v in as_stats.values()])),
                        "gamma_mean": float(np.mean([v["gamma_mean"] for v in as_stats.values()])),
                    }
                    for pos in ("4096", "32768", "65536", "131072"):
                        as_summary[f"scaler_{pos}_mean"] = float(
                            np.mean([v["scaler_at_pos"][pos]["mean"] for v in as_stats.values()])
                        )
                    rec["as_scaler_summary"] = as_summary
            out["lengths"][str(L)] = rec
            print(
                f"[diag {mode}] L={L:5d}: sup={mean_all['support_tail_mean']:.1f} "
                f"ent={mean_all['entropy_tail_mean']:.3f} pmax={mean_all['pmax_tail_mean']:.3f} "
                f"res_max={mean_all['residual_max']:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default="HuggingFaceTB/SmolLM3-3B-Base")
    p.add_argument("--adapter_dir", default="")
    p.add_argument("--mode", default="softmax", choices=["softmax", "wstieltjes", "aswstieltjes", "entmax", "asentmax"])
    p.add_argument("--layers", default="nope9")
    p.add_argument("--stieltjes_q", type=float, default=3.0)
    p.add_argument("--stieltjes_window", type=float, default=8.0)
    p.add_argument("--stieltjes_num_iter", type=int, default=15)
    p.add_argument("--data_file", required=True)
    p.add_argument("--doc_len", type=int, default=65537)
    p.add_argument("--lengths", default="4096,32768")
    p.add_argument("--n_docs", type=int, default=4)
    p.add_argument("--out_json", required=True)
    args = p.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    model, patch_meta = load_model_for_eval(
        model_id=args.model_id,
        adapter_dir=args.adapter_dir,
        mode=args.mode,
        layers=args.layers,
        stieltjes_q=args.stieltjes_q,
        stieltjes_window=args.stieltjes_window,
        stieltjes_num_iter=args.stieltjes_num_iter,
        device="cuda",
    )
    res = run_nope_diag(
        model=model,
        patch_meta=patch_meta,
        data_file=args.data_file,
        doc_len=args.doc_len,
        lengths=lengths,
        n_docs=args.n_docs,
        device="cuda",
    )
    payload = {
        "model_id": args.model_id,
        "adapter_dir": args.adapter_dir,
        "patch_meta": patch_meta,
        "data_file": args.data_file,
        "diag": res,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
