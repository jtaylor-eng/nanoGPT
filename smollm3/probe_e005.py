"""e005 diagnostic & throughput probe for backlog item 3 (`asentmax_nope9` and `wstieltjes_all36`).

Runs four fast stages on a single GPU (~15–20 min on A100-40GB `debug-nextgen`):
  1. `gen_check`: Real SmolLM3-3B-Base KV-cache decode vs full prefill parity for
     - `asentmax` (`nope9`, AdaSplash Triton prefill `niter=10` + pure-PyTorch `entmax15` decode, 20 trials)
     - `wstieltjes` (`all36`, `q=3, d=8, num_iter=15`, 4 trials)
     plus a non-power-of-two `L=98304` (96k) YaRN forward sanity check for `asentmax` (verifying `varlen` path).
  2. `zero_shot`:
     - Native RoPE-27 vs NoPE-9 tail score-gap comparison at `L=4096` (4 ArXiv docs).
     - Zero-shot ArXiv 4k NLL (16 docs, identical to `e002`) & tail support for:
       * `native_softmax`
       * `entmax15` on `nope9` (`niter=10`)
       * `wstieltjes (q=3, num_iter=15)` on `all36` across `d in {4.0, 6.0, 8.0, 10.0, 12.0}` (+ solver residual).
  3. `throughput`:
     - 12-step (+ 2 warmup) LoRA `T=8192` (`mb=1, ga=4`, `r=32, alpha=64`) training throughput & peak VRAM for:
       * `asentmax_nope9_lora`
       * `wstieltjes_d8_all36_lora`
       * `aswstieltjes_d8_all36_lora`
     - 1-doc `L=65536` eval forward timing & peak VRAM for `asentmax_nope9` and `wstieltjes_d8_all36`
       to compute exact GPU-h projections for `e006` (2,000 steps = 65.54M tokens + full PPL/NIAH eval).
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
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smollm3.eval_long import load_model_for_eval
from smollm3.eval_niah import run_gen_check
from smollm3.patch_attn import (
    chunked_lm_head_ce,
    get_nope_layer_indices,
    get_stieltjes_extra_params,
    measure_native_nope_score_gaps,
    patch_smollm3_attention,
    set_patch_params,
)
from smollm3.train_lora import LORA_TARGETS, get_batch, set_seed


def _cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_docs(bin_path: str, doc_len: int, L: int, n_docs: int, device: str) -> list[torch.Tensor]:
    arr = np.memmap(bin_path, dtype=np.uint32, mode="r")
    n = min(n_docs, len(arr) // doc_len)
    docs = []
    for i in range(n):
        toks = np.asarray(arr[i * doc_len : i * doc_len + L + 1], dtype=np.int64)
        docs.append(torch.from_numpy(toks).unsqueeze(0).to(device))
    return docs


@torch.no_grad()
def _eval_docs_loss(model, docs: list[torch.Tensor], chunk_size: int = 2048) -> float:
    return float(
        np.mean([
            float(chunked_lm_head_ce(model, ids, targets=None, chunk_size=chunk_size, return_per_token=False).item())
            for ids in docs
        ])
    )


def stage_gen_check_and_96k(model_id: str, data_dir: str, device: str = "cuda") -> dict:
    print("=== Stage 1: Real SmolLM3-3B-Base gen_check (asentmax nope9, wstieltjes all36) & 96k varlen ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    haystack = np.memmap(os.path.join(data_dir, "pg19_65536.bin"), dtype=np.uint32, mode="r")

    # 1a. asentmax nope9 gen_check (20 trials, non-trivial AS scale weights)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    patched = patch_smollm3_attention(
        model, mode="asentmax", layers="nope9", entmax_alpha=1.5, entmax_niter=10, as_zero_init=0.05
    )
    torch.manual_seed(99)
    with torch.no_grad():
        for idx in patched:
            a = model.model.layers[idx].self_attn
            a.scale_beta.weight.normal_(0, 0.01)
            a.scale_gamma.weight.normal_(0, 0.01)

    gc_entmax = run_gen_check(
        model, tok, haystack, n_checks=20, prompt_len=512, max_new_tokens=12, device=device, label="asentmax_nope9_bf16"
    )
    assert gc_entmax["passkey_matches"] == 20, f"asentmax passkey mismatch: {gc_entmax}"
    assert gc_entmax["step1_cos_sim_min"] is not None and gc_entmax["step1_cos_sim_min"] > 0.999, (
        f"asentmax logit drift: {gc_entmax}"
    )
    del model
    _cleanup()

    # 1b. Non-power-of-two L=98304 (96k) YaRN forward sanity check for asentmax (verifies AdaSplash varlen path)
    model_yarn, _ = load_model_for_eval(
        model_id=model_id, mode="asentmax", layers="nope9", yarn_factor=2.0, device=device
    )
    pg128 = np.memmap(os.path.join(data_dir, "pg19_131072.bin"), dtype=np.uint32, mode="r")
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    with torch.no_grad():
        toks_96k = np.asarray(pg128[: 98304 + 1], dtype=np.int64)
        ids_96k = torch.from_numpy(toks_96k).unsqueeze(0).to(device)
        loss_96k = float(chunked_lm_head_ce(model_yarn, ids_96k, chunk_size=2048).item())
    torch.cuda.synchronize(device)
    dt_96k = time.time() - t0
    peak_96k = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    assert math.isfinite(loss_96k), f"Non-finite 96k loss for asentmax: {loss_96k}"
    print(f"[asentmax 96k varlen check] loss={loss_96k:.4f} time={dt_96k:.1f}s peak={peak_96k:.2f}GB", flush=True)
    del model_yarn, ids_96k
    _cleanup()

    # 1c. wstieltjes all36 gen_check (4 trials, q=3, d=8, num_iter=15)
    model_all = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    patch_smollm3_attention(
        model_all, mode="wstieltjes", layers="all36", stieltjes_q=3.0, stieltjes_window=8.0, stieltjes_num_iter=15
    )
    gc_all36 = run_gen_check(
        model_all, tok, haystack, n_checks=4, prompt_len=512, max_new_tokens=12, device=device, label="wstieltjes_all36_bf16"
    )
    assert gc_all36["passkey_matches"] == 4, f"wstieltjes all36 passkey mismatch: {gc_all36}"
    assert gc_all36["step1_cos_sim_min"] is not None and gc_all36["step1_cos_sim_min"] > 0.999, (
        f"wstieltjes all36 logit drift: {gc_all36}"
    )
    del model_all
    _cleanup()

    return {
        "asentmax_nope9_gen_check": gc_entmax,
        "asentmax_nope9_96k_varlen": {
            "loss_96k": round(loss_96k, 5),
            "eval_s": round(dt_96k, 2),
            "peak_vram_gb": round(peak_96k, 2),
        },
        "wstieltjes_all36_gen_check": gc_all36,
    }


def stage_zero_shot(model_id: str, data_dir: str, n_docs: int = 16, device: str = "cuda") -> dict:
    print("=== Stage 2: Native RoPE27 vs NoPE9 score gaps + zero-shot entmax15(nope9) & wstieltjes(all36) ===", flush=True)
    arxiv_bin = os.path.join(data_dir, "arxiv_65536.bin")
    docs_4k = _load_docs(arxiv_bin, 65537, 4096, n_docs, device)

    # 2a. Native softmax baseline & RoPE27 vs NoPE9 score-gap distributions
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    nope_idx = set(get_nope_layer_indices(model.config))
    rope_idx = [i for i in range(model.config.num_hidden_layers) if i not in nope_idx]

    native_loss = _eval_docs_loss(model, docs_4k)
    print(f"[native softmax] ArXiv 4k ({len(docs_4k)} docs): loss={native_loss:.4f}", flush=True)

    agg: dict[int, list[dict]] = {i: [] for i in range(model.config.num_hidden_layers)}
    for ids in docs_4k[:4]:
        g = measure_native_nope_score_gaps(model, ids[:, :-1], layers="all36", n_sample_q=64)
        for idx, vals in g.items():
            agg[idx].append(vals)
    per_layer = {str(i): {k: float(np.mean([r[k] for r in agg[i]])) for k in agg[i][0]} for i in agg}
    keys = list(next(iter(per_layer.values())).keys())
    nope_gaps = {k: round(float(np.mean([per_layer[str(i)][k] for i in sorted(nope_idx)])), 4) for k in keys}
    rope_gaps = {k: round(float(np.mean([per_layer[str(i)][k] for i in rope_idx])), 4) for k in keys}
    print(
        f"[native gaps 4k] NoPE9: keys<=d2={nope_gaps['keys_within_d2_mean']:.1f} d4={nope_gaps['keys_within_d4_mean']:.1f} "
        f"d8={nope_gaps['keys_within_d8_mean']:.1f} eff_sup={nope_gaps['softmax_eff_support']:.1f} | "
        f"RoPE27: keys<=d2={rope_gaps['keys_within_d2_mean']:.1f} d4={rope_gaps['keys_within_d4_mean']:.1f} "
        f"d8={rope_gaps['keys_within_d8_mean']:.1f} eff_sup={rope_gaps['softmax_eff_support']:.1f}",
        flush=True,
    )

    # 2b. Zero-shot entmax15 on nope9
    patch_smollm3_attention(model, mode="entmax", layers="nope9", entmax_alpha=1.5, entmax_niter=10)
    for idx in sorted(nope_idx):
        model.model.layers[idx].self_attn.collect_stats = True
    entmax_loss = _eval_docs_loss(model, docs_4k)
    sup_e, ent_e, pmax_e = [], [], []
    for idx in sorted(nope_idx):
        a = model.model.layers[idx].self_attn
        if a.last_diag and "stats" in a.last_diag:
            sup_e.extend(a.last_diag["stats"]["support_tail"])
            ent_e.extend(a.last_diag["stats"]["entropy_tail"])
            pmax_e.extend(a.last_diag["stats"]["pmax_tail"])
        a.collect_stats = False
    entmax_zs = {
        "loss_4k": round(entmax_loss, 5),
        "delta_vs_softmax": round(entmax_loss - native_loss, 5),
        "support_tail_mean": round(float(np.mean(sup_e)), 2),
        "entropy_tail_mean": round(float(np.mean(ent_e)), 3),
        "pmax_tail_mean": round(float(np.mean(pmax_e)), 3),
    }
    print(
        f"[zero-shot entmax15 nope9] loss={entmax_loss:.4f} (delta={entmax_loss - native_loss:+.4f}) "
        f"sup={entmax_zs['support_tail_mean']} ent={entmax_zs['entropy_tail_mean']} pmax={entmax_zs['pmax_tail_mean']}",
        flush=True,
    )
    del model
    _cleanup()

    # 2c. Zero-shot wstieltjes (q=3, num_iter=15) on all36 across d in {4, 6, 8, 10, 12}
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    patch_smollm3_attention(
        model, mode="wstieltjes", layers="all36", stieltjes_q=3.0, stieltjes_window=8.0, stieltjes_num_iter=15
    )
    all36_sweep = []
    for d in (4.0, 6.0, 8.0, 10.0, 12.0):
        set_patch_params(model, stieltjes_q=3.0, stieltjes_window=d, stieltjes_num_iter=15)
        for idx in range(model.config.num_hidden_layers):
            model.model.layers[idx].self_attn.collect_stats = True
            model.model.layers[idx].self_attn.collect_residual = True
        loss = _eval_docs_loss(model, docs_4k)
        sup_n, sup_r, res_all = [], [], []
        for idx in range(model.config.num_hidden_layers):
            a = model.model.layers[idx].self_attn
            if a.last_diag and "stats" in a.last_diag:
                if idx in nope_idx:
                    sup_n.extend(a.last_diag["stats"]["support_tail"])
                else:
                    sup_r.extend(a.last_diag["stats"]["support_tail"])
            if a.last_residual is not None:
                res_all.append(float(a.last_residual.max().item()))
            a.collect_stats = False
            a.collect_residual = False
        rec = {
            "d": d,
            "loss_4k": round(loss, 5),
            "delta_vs_softmax": round(loss - native_loss, 5),
            "nope9_support_tail": round(float(np.mean(sup_n)), 2),
            "rope27_support_tail": round(float(np.mean(sup_r)), 2),
            "residual_max": round(float(max(res_all)), 8) if res_all else None,
        }
        all36_sweep.append(rec)
        print(
            f"[zero-shot wstieltjes all36 q=3 d={d:4.1f}] loss={loss:.4f} (delta={rec['delta_vs_softmax']:+.4f}) "
            f"nope9_sup={rec['nope9_support_tail']} rope27_sup={rec['rope27_support_tail']} "
            f"res_max={rec['residual_max']:.2e}",
            flush=True,
        )
    del model
    _cleanup()

    return {
        "native_softmax_arxiv4k_loss": round(native_loss, 5),
        "native_gaps_4k": {"nope9": nope_gaps, "rope27": rope_gaps},
        "entmax15_nope9_zero_shot": entmax_zs,
        "wstieltjes_all36_zero_shot_sweep": all36_sweep,
    }


def _probe_one_train_and_eval(
    model_id: str,
    train_data: np.memmap,
    arxiv_64k_doc: torch.Tensor,
    tag: str,
    mode: str,
    layers: str,
    window: float,
    n_warmup: int = 2,
    n_timed: int = 12,
    device: str = "cuda",
) -> dict:
    set_seed(1337)
    base = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device)
    base.config.use_cache = False
    patch_smollm3_attention(
        base,
        mode=mode,
        layers=layers,
        stieltjes_q=3.0,
        stieltjes_window=window,
        stieltjes_num_iter=15,
        as_zero_init=0.05,
        entmax_alpha=1.5,
        entmax_niter=10,
    )

    # First measure 1-doc L=65536 eval forward time & VRAM (merged eval regime)
    base.eval()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        # 1 short warmup at 4k for Triton JIT
        _ = chunked_lm_head_ce(base, arxiv_64k_doc[:, :4097], chunk_size=2048)
        torch.cuda.synchronize(device)
        t0 = time.time()
        loss_64k = float(chunked_lm_head_ce(base, arxiv_64k_doc, chunk_size=2048).item())
        torch.cuda.synchronize(device)
        eval_64k_s = time.time() - t0
    eval_64k_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    # Now wrap with LoRA + grad ckpt and measure T=8192 training throughput (mb=1, ga=4 -> 32,768 tok/step)
    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.0, target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"
    )
    model = get_peft_model(base, lora_cfg)
    extra = get_stieltjes_extra_params(model)
    for p in extra:
        p.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01)

    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    step_times = []
    cursor = 0
    for step in range(n_warmup + n_timed):
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        for _ in range(4):
            x, y, cursor = get_batch(train_data, 8192, 1, device, cursor=cursor)
            loss = chunked_lm_head_ce(model, x, targets=y, chunk_size=2048)
            (loss / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        torch.cuda.synchronize(device)
        dt = time.time() - t0
        if step >= n_warmup:
            step_times.append(dt)
    train_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    med_s = float(statistics.median(step_times))
    tps = 32768.0 / med_s
    train_2000_h = (med_s * 2000.0) / 3600.0

    # Estimate full eval suite GPU-h scaled from e004 measured ratios vs 64k forward latency
    # In e004: softmax 1-doc 64k fwd ~ 1.9s -> PPL 0.49h, S+MK NIAH 0.75h, YaRN NIAH 0.40h
    #          aswstieltjes_d8_nope9 1-doc 64k fwd ~ 4.8s -> PPL 1.25h, S+MK NIAH 2.00h, YaRN NIAH 1.50h
    est_ppl_h = round(eval_64k_s * 32.0 * 3.0 / 3600.0 + 0.15, 2)  # ArXiv + PG19 + YaRN128k + LAMBADA + diag
    est_niah_4k_64k_h = round(eval_64k_s * 165.0 / 3600.0 + 0.30, 2)
    est_niah_yarn_h = round(eval_64k_s * 220.0 / 3600.0 + 0.15, 2)

    rec = {
        "tag": tag,
        "mode": mode,
        "layers": layers,
        "window": window if mode in ("wstieltjes", "aswstieltjes") else None,
        "trainable_params": int(sum(p.numel() for p in trainable)),
        "extra_params": int(sum(p.numel() for p in extra)),
        "train_s_per_step_median": round(med_s, 3),
        "train_tok_per_s": round(tps, 1),
        "train_peak_vram_gb": round(train_vram, 2),
        "train_2000_steps_gpu_h": round(train_2000_h, 2),
        "eval_64k_1doc_s": round(eval_64k_s, 2),
        "eval_64k_1doc_loss": round(loss_64k, 5),
        "eval_64k_peak_vram_gb": round(eval_64k_vram, 2),
        "est_eval_ppl_h": est_ppl_h,
        "est_eval_niah_4k_64k_h": est_niah_4k_64k_h,
        "est_eval_niah_yarn_h": est_niah_yarn_h,
        "est_total_gpu_h": round(train_2000_h + est_ppl_h + est_niah_4k_64k_h + est_niah_yarn_h, 2),
    }
    print(
        f"[throughput {tag}] {med_s:.2f}s/step ({tps:.0f} tok/s, vram={train_vram:.2f}GB, 2k={train_2000_h:.2f}h) | "
        f"64k_1doc={eval_64k_s:.2f}s (vram={eval_64k_vram:.2f}GB) | est_total={rec['est_total_gpu_h']:.2f}h",
        flush=True,
    )
    del model, base, opt
    _cleanup()
    return rec


def stage_throughput(model_id: str, data_dir: str, device: str = "cuda") -> list[dict]:
    print("=== Stage 3: T=8192 LoRA throughput & L=65536 eval timing probe ===", flush=True)
    train_data = np.memmap(os.path.join(data_dir, "fineweb_train.bin"), dtype=np.uint32, mode="r")
    arxiv_64k_doc = _load_docs(os.path.join(data_dir, "arxiv_65536.bin"), 65537, 65536, 1, device)[0]

    configs = [
        ("asentmax_nope9_lora", "asentmax", "nope9", 0.0),
        ("wstieltjes_d8_all36_lora", "wstieltjes", "all36", 8.0),
        ("aswstieltjes_d8_all36_lora", "aswstieltjes", "all36", 8.0),
    ]
    return [
        _probe_one_train_and_eval(model_id, train_data, arxiv_64k_doc, tag, mode, layers, win, device=device)
        for tag, mode, layers, win in configs
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default="HuggingFaceTB/SmolLM3-3B-Base")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_json", required=True)
    p.add_argument("--n_docs_sweep", type=int, default=16)
    args = p.parse_args()

    t0 = time.time()
    out = {
        "model_id": args.model_id,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "gen_check": stage_gen_check_and_96k(args.model_id, args.data_dir),
        "zero_shot": stage_zero_shot(args.model_id, args.data_dir, n_docs=args.n_docs_sweep),
        "throughput": stage_throughput(args.model_id, args.data_dir),
        "total_wall_s": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {args.out_json} (total_wall_s={out['total_wall_s']})", flush=True)


if __name__ == "__main__":
    main()
