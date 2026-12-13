"""e001 diagnostic suite for SmolLM3-3B-Base + windowed Stieltjes on 9 global NoPE layers.

Runs three stages (each can also be selected via `--stage`):
  1. `gaps_qd`: Native untouched softmax 9-NoPE-layer score-gap distribution at T=4096 & T=32768,
     zero-shot `(q=3, d in {1.5, 2.0, 3.0, 4.0, 6.0, 8.0})` + logit_scale `s_0` sweep on ArXiv 4k,
     and Triton Stieltjes solver residual `|S - 1|` across `num_iter in {15, 20, 30}` at T=4096 & T=32768.
  2. `throughput`: 50-step LoRA (`r=32`, Q/K/V/O + MLP, bf16 + grad ckpt) throughput & peak-VRAM
     probe at `T=4096` and `T=8192` for `native_softmax_lora`, `wstieltjes_nope9_lora`, and
     `aswstieltjes_nope9_lora`, writing exact GPU-hour estimates for 50M and 100M tokens.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import sys
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smollm3.patch_attn import (
    chunked_lm_head_ce,
    get_nope_layer_indices,
    get_stieltjes_extra_params,
    measure_native_nope_score_gaps,
    patch_smollm3_attention,
    set_patch_params,
)
from smollm3.train_lora import LORA_TARGETS, get_batch, set_seed


def _load_arxiv_docs(arxiv_bin: str, doc_len: int, L: int, n_docs: int, device: str) -> list[torch.Tensor]:
    arr = np.memmap(arxiv_bin, dtype=np.uint32, mode="r")
    n_avail = len(arr) // doc_len
    n = min(n_docs, n_avail)
    docs = []
    for i in range(n):
        toks = np.asarray(arr[i * doc_len : i * doc_len + L + 1], dtype=np.int64)
        docs.append(torch.from_numpy(toks).unsqueeze(0).to(device))
    return docs


@torch.no_grad()
def _eval_docs_loss(model, docs: list[torch.Tensor], chunk_size: int = 2048) -> float:
    losses = []
    for ids in docs:
        loss = chunked_lm_head_ce(model, ids, targets=None, chunk_size=chunk_size, return_per_token=False)
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def run_gaps_and_qd_probe(
    model_id: str,
    arxiv_bin: str,
    doc_len: int,
    n_docs_sweep: int = 16,
    device: str = "cuda",
) -> dict:
    print("=== Stage 1: Native NoPE score gaps, zero-shot (q, d, s_0) sweep, solver residuals ===", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device)
    model.eval()
    nope_idx = get_nope_layer_indices(model.config)
    print(f"Loaded {model_id}; NoPE layers ({len(nope_idx)}): {nope_idx}", flush=True)

    docs_4k = _load_arxiv_docs(arxiv_bin, doc_len, 4096, n_docs_sweep, device)
    docs_32k = _load_arxiv_docs(arxiv_bin, doc_len, 32768, 2, device)

    # 1a. Native softmax baseline on these exact 16 4k docs + native score-gap distribution
    native_loss_4k = _eval_docs_loss(model, docs_4k)
    print(f"[native softmax] ArXiv 4k ({len(docs_4k)} docs): loss={native_loss_4k:.4f} ppl={math.exp(native_loss_4k):.2f}", flush=True)

    gap_results = {}
    for label, dlist in (("4096", docs_4k[:4]), ("32768", docs_32k[:2])):
        agg: dict[int, list[dict]] = {idx: [] for idx in nope_idx}
        for ids in dlist:
            g = measure_native_nope_score_gaps(model, ids[:, :-1], layers="nope9", n_sample_q=64)
            for idx, vals in g.items():
                agg[idx].append(vals)
        per_layer = {}
        for idx, rows in agg.items():
            keys = rows[0].keys()
            per_layer[str(idx)] = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}
        # Also summarize across all 9 NoPE layers
        all_keys = next(iter(per_layer.values())).keys()
        mean_across = {k: round(float(np.mean([per_layer[str(idx)][k] for idx in nope_idx])), 4) for k in all_keys}
        gap_results[label] = {"mean_across_nope9": mean_across, "per_layer": per_layer}
        print(
            f"[native gaps L={label}] top2_med={mean_across['gap_top2_median']:.2f} "
            f"top8_med={mean_across['gap_top8_median']:.2f} top32_med={mean_across['gap_top32_median']:.2f} "
            f"keys<=d2:{mean_across['keys_within_d2_mean']:.1f} d4:{mean_across['keys_within_d4_mean']:.1f} "
            f"d6:{mean_across['keys_within_d6_mean']:.1f} sm_ent={mean_across['softmax_entropy_mean']:.2f} "
            f"sm_eff_sup={mean_across['softmax_eff_support']:.1f}",
            flush=True,
        )

    # 1b. Zero-shot (q, d) sweep on the 9 NoPE layers
    patch_smollm3_attention(
        model, mode="wstieltjes", layers="nope9", stieltjes_q=3.0, stieltjes_window=2.0, stieltjes_num_iter=20
    )
    qd_sweep = []
    best_d = 4.0
    best_loss = 1e9
    for d in (1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0):
        set_patch_params(model, stieltjes_q=3.0, stieltjes_window=d, logit_scale=1.0, stieltjes_num_iter=20)
        # Collect tail Stieltjes support stats on first 2 docs
        for idx in nope_idx:
            model.model.layers[idx].self_attn.collect_stats = True
        loss = _eval_docs_loss(model, docs_4k)
        sup_vals, ent_vals = [], []
        for idx in nope_idx:
            a = model.model.layers[idx].self_attn
            if a.last_diag and "stats" in a.last_diag:
                sup_vals.extend(a.last_diag["stats"]["support_tail"])
                ent_vals.extend(a.last_diag["stats"]["entropy_tail"])
            a.collect_stats = False
        delta = loss - native_loss_4k
        entry = {
            "q": 3.0,
            "d": d if d > 0 else "dense",
            "logit_scale": 1.0,
            "loss_4k": round(loss, 5),
            "delta_vs_softmax": round(delta, 5),
            "mean_support_tail": round(float(np.mean(sup_vals)), 2) if sup_vals else None,
            "mean_entropy_tail": round(float(np.mean(ent_vals)), 3) if ent_vals else None,
        }
        qd_sweep.append(entry)
        if d > 0 and loss < best_loss:
            best_loss = loss
            best_d = d
        print(
            f"[zero-shot q=3 d={str(entry['d']):>5s} s0=1.00] loss={loss:.4f} (delta={delta:+.4f}) "
            f"sup={entry['mean_support_tail']} ent={entry['mean_entropy_tail']}",
            flush=True,
        )

    # 1c. Also check q in {2.0, 4.0} at best_d and logit_scale s_0 in {0.5, 0.75, 1.0, 1.25, 1.5} at q=3, best_d
    scale_sweep = []
    for q_val in (2.0, 3.0, 4.0):
        for s0 in (0.5, 0.75, 1.0, 1.25, 1.5):
            if q_val != 3.0 and s0 != 1.0:
                continue
            set_patch_params(model, stieltjes_q=q_val, stieltjes_window=best_d, logit_scale=s0, stieltjes_num_iter=20)
            loss = _eval_docs_loss(model, docs_4k)
            delta = loss - native_loss_4k
            rec = {
                "q": q_val,
                "d": best_d,
                "logit_scale": s0,
                "loss_4k": round(loss, 5),
                "delta_vs_softmax": round(delta, 5),
            }
            scale_sweep.append(rec)
            print(f"[zero-shot q={q_val:g} d={best_d:g} s0={s0:.2f}] loss={loss:.4f} (delta={delta:+.4f})", flush=True)

    # 1d. Solver residual |S - 1| across num_iter in {15, 20, 30} at T=4096 and T=32768 (for both d=2 and best_d)
    residual_results = {}
    for d_check in sorted({2.0, best_d}):
        d_key = f"d{d_check:g}"
        residual_results[d_key] = {}
        for L_label, sample_doc in (("4096", docs_4k[0]), ("32768", docs_32k[0])):
            residual_results[d_key][L_label] = {}
            for nit in (15, 20, 30):
                set_patch_params(model, stieltjes_q=3.0, stieltjes_window=d_check, logit_scale=1.0, stieltjes_num_iter=nit)
                for idx in nope_idx:
                    model.model.layers[idx].self_attn.collect_residual = True
                with torch.no_grad():
                    model.model(input_ids=sample_doc[:, :-1], use_cache=False)
                max_res = 0.0
                p99_res = 0.0
                for idx in nope_idx:
                    a = model.model.layers[idx].self_attn
                    r = a.last_residual
                    max_res = max(max_res, float(r.max().item()))
                    p99_res = max(p99_res, float(torch.quantile(r.float().reshape(-1), 0.99).item()))
                    a.collect_residual = False
                    a.last_residual = None
                residual_results[d_key][L_label][str(nit)] = {
                    "max_abs_S_minus_1": max_res,
                    "p99_abs_S_minus_1": p99_res,
                }
                print(
                    f"[residual q=3 {d_key} L={L_label} num_iter={nit}] max|S-1|={max_res:.2e} p99={p99_res:.2e}",
                    flush=True,
                )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "nope_indices": nope_idx,
        "native_softmax_arxiv4k_loss": round(native_loss_4k, 5),
        "n_docs_sweep": len(docs_4k),
        "native_score_gaps": gap_results,
        "qd_sweep": qd_sweep,
        "best_d_q3": best_d,
        "scale_and_q_sweep": scale_sweep,
        "solver_residuals": residual_results,
    }


def _probe_one_lora_config(
    model_id: str,
    train_data: np.memmap,
    mode: str,
    seq_len: int,
    micro_batch: int,
    grad_accum: int,
    n_steps: int,
    stieltjes_q: float,
    stieltjes_window: float,
    stieltjes_num_iter: int,
    device: str = "cuda",
) -> dict:
    set_seed(1337)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    base = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device)
    base.config.use_cache = False
    patch_smollm3_attention(
        base,
        mode=mode,
        layers="nope9",
        stieltjes_q=stieltjes_q,
        stieltjes_window=stieltjes_window,
        stieltjes_num_iter=stieltjes_num_iter,
    )
    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.0, target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"
    )
    model = get_peft_model(base, lora_cfg)
    for p_ex in get_stieltjes_extra_params(model):
        p_ex.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01)

    tokens_per_step = seq_len * micro_batch * grad_accum
    step_times = []
    losses = []
    cursor = 0
    try:
        for step in range(n_steps):
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for _ in range(grad_accum):
                x, y, cursor = get_batch(train_data, seq_len, micro_batch, device, cursor=cursor)
                loss = chunked_lm_head_ce(model, x, targets=y, chunk_size=2048, return_per_token=False)
                (loss / grad_accum).backward()
                loss_acc += float(loss.item()) / grad_accum
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            torch.cuda.synchronize(device)
            dt = time.time() - t0
            step_times.append(dt)
            losses.append(loss_acc)
        # Drop first 5 warmup steps (Triton JIT + CUDA allocator warmup)
        steady = step_times[5:] if len(step_times) > 5 else step_times
        med_s = statistics.median(steady)
        tok_s = tokens_per_step / med_s
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        res = {
            "status": "ok",
            "mode": mode,
            "seq_len": seq_len,
            "micro_batch": micro_batch,
            "grad_accum": grad_accum,
            "tokens_per_step": tokens_per_step,
            "n_steps": n_steps,
            "median_step_s": round(med_s, 3),
            "tok_per_s": round(tok_s, 1),
            "peak_vram_gb": round(peak_gb, 2),
            "gpu_hours_50M": round(50_000_000 / tok_s / 3600.0, 2),
            "gpu_hours_100M": round(100_000_000 / tok_s / 3600.0, 2),
            "loss_start": round(losses[0], 4),
            "loss_end": round(losses[-1], 4),
        }
        print(
            f"[throughput {mode:13s} T={seq_len:4d} mb={micro_batch} ga={grad_accum}] "
            f"{tok_s:6.0f} tok/s | {med_s:.2f}s/step | peak={peak_gb:.2f}GB | "
            f"50M={res['gpu_hours_50M']:.2f}h 100M={res['gpu_hours_100M']:.2f}h | "
            f"loss {losses[0]:.3f}->{losses[-1]:.3f}",
            flush=True,
        )
    except torch.cuda.OutOfMemoryError as e:
        res = {"status": "oom", "mode": mode, "seq_len": seq_len, "error": str(e)}
        print(f"[throughput {mode:13s} T={seq_len:4d}] OOM: {e}", flush=True)
    finally:
        del model, base, opt
        gc.collect()
        torch.cuda.empty_cache()
    return res


def run_throughput_probe(
    model_id: str,
    train_bin: str,
    best_d: float,
    n_steps: int = 20,
    num_iter: int = 20,
    device: str = "cuda",
) -> list[dict]:
    print(f"=== Stage 2: LoRA throughput & peak-VRAM probe ({n_steps} steps, d={best_d:g}, num_iter={num_iter}) ===", flush=True)
    train_data = np.memmap(train_bin, dtype=np.uint32, mode="r")
    results = []
    # Keep total tokens/step = 32768 (T=4096: mb=1, ga=8; T=8192: mb=1, ga=4) for clean 50-step probe
    # Also test mb=2 at T=4096 to see if higher micro-batch boosts throughput within 40 GB.
    configs = [
        ("softmax", 4096, 1, 8),
        ("wstieltjes", 4096, 1, 8),
        ("aswstieltjes", 4096, 1, 8),
        ("softmax", 4096, 2, 4),
        ("wstieltjes", 4096, 2, 4),
        ("softmax", 8192, 1, 4),
        ("wstieltjes", 8192, 1, 4),
        ("aswstieltjes", 8192, 1, 4),
    ]
    for mode, T, mb, ga in configs:
        res = _probe_one_lora_config(
            model_id=model_id,
            train_data=train_data,
            mode=mode,
            seq_len=T,
            micro_batch=mb,
            grad_accum=ga,
            n_steps=n_steps,
            stieltjes_q=3.0,
            stieltjes_window=best_d,
            stieltjes_num_iter=num_iter,
            device=device,
        )
        results.append(res)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default="HuggingFaceTB/SmolLM3-3B-Base")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_json", required=True)
    p.add_argument("--stage", default="all", choices=["all", "gaps_qd", "throughput"])
    p.add_argument("--n_docs_sweep", type=int, default=16)
    p.add_argument("--n_probe_steps", type=int, default=20)
    p.add_argument("--d_override", type=float, default=0.0)
    p.add_argument("--num_iter", type=int, default=20)
    args = p.parse_args()

    out = {"model_id": args.model_id, "gpu": torch.cuda.get_device_name(0)}
    best_d = args.d_override if args.d_override > 0 else 4.0

    if args.stage in ("all", "gaps_qd"):
        out["gaps_qd"] = run_gaps_and_qd_probe(
            model_id=args.model_id,
            arxiv_bin=os.path.join(args.data_dir, "arxiv_65536.bin"),
            doc_len=65537,
            n_docs_sweep=args.n_docs_sweep,
        )
        if args.d_override <= 0:
            best_d = out["gaps_qd"]["best_d_q3"]
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Checkpoint-wrote Stage 1 to {args.out_json}", flush=True)

    if args.stage in ("all", "throughput"):
        out["throughput"] = run_throughput_probe(
            model_id=args.model_id,
            train_bin=os.path.join(args.data_dir, "fineweb_train.bin"),
            best_d=best_d,
            n_steps=args.n_probe_steps,
            num_iter=args.num_iter,
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
