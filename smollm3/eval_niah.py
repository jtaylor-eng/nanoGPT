"""RULER S-NIAH-1 style single-needle passkey retrieval benchmark for SmolLM3-3B-Base.

Uses deterministic SmolLM3-tokenized PG-19 filler as haystack, inserts a 7-digit passkey needle
at uniform depth quantiles (0.05..0.95), and evaluates greedy KV-cached decoding (`max_new_tokens=16`).
Also supports `--gen_check N` to verify exact token-for-token parity between KV-cached greedy decode
and full-sequence prefill recomputation.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smollm3.eval_long import load_model_for_eval
from smollm3.patch_attn import _unwrap_smollm3_for_causal_lm


WORDS = [
    "amber", "basalt", "cedar", "delta", "ember", "flint", "grove", "harbor",
    "ivory", "jasper", "kelp", "linden", "maple", "nectar", "opal", "pebble",
    "quartz", "ridge", "slate", "thistle", "umber", "velvet", "willow", "zephyr",
]


@torch.no_grad()
def greedy_generate_kv(model, input_ids: torch.Tensor, max_new_tokens: int = 16) -> list[int]:
    """Minimal deterministic greedy decoder using DynamicCache (computes only last-token logits)."""
    base = _unwrap_smollm3_for_causal_lm(model)
    cache = DynamicCache()
    out = base.model(input_ids=input_ids, past_key_values=cache, use_cache=True)
    logits = base.lm_head(out.last_hidden_state[:, -1:, :])
    next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen = [int(next_tok.item())]
    cur_pos = input_ids.shape[1]
    for _ in range(max_new_tokens - 1):
        cache_pos = torch.tensor([cur_pos], device=input_ids.device, dtype=torch.long)
        pos_ids = cache_pos.unsqueeze(0)
        out = base.model(
            input_ids=next_tok,
            past_key_values=cache,
            cache_position=cache_pos,
            position_ids=pos_ids,
            use_cache=True,
        )
        logits = base.lm_head(out.last_hidden_state[:, -1:, :])
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(int(next_tok.item()))
        cur_pos += 1
    return gen


@torch.no_grad()
def greedy_generate_full_prefill(model, input_ids: torch.Tensor, max_new_tokens: int = 16) -> list[int]:
    """Reference greedy decoder with NO KV cache (re-runs full prefill at every token)."""
    base = _unwrap_smollm3_for_causal_lm(model)
    seq = input_ids.clone()
    gen = []
    for _ in range(max_new_tokens):
        out = base.model(input_ids=seq, use_cache=False)
        logits = base.lm_head(out.last_hidden_state[:, -1:, :])
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(int(next_tok.item()))
        seq = torch.cat([seq, next_tok], dim=1)
    return gen


def build_niah_prompt(
    haystack_tokens: np.ndarray,
    tokenizer,
    target_len: int,
    depth: float,
    trial_idx: int,
    rng: random.Random,
) -> tuple[list[int], str]:
    key = f"{WORDS[trial_idx % len(WORDS)]}-{100 + (trial_idx * 37) % 899}"
    passkey = f"{rng.randint(1000000, 9999999)}"
    header = "A special magic number is hidden within the following text. Read carefully and remember it.\n\n"
    needle = f"\n\nThe special magic number for {key} is: {passkey}.\n\n"
    query = (
        f"\n\nQuestion: What is the special magic number for {key}?\n"
        f"Answer: The special magic number for {key} is:"
    )

    h_ids = tokenizer.encode(header, add_special_tokens=False)
    n_ids = tokenizer.encode(needle, add_special_tokens=False)
    q_ids = tokenizer.encode(query, add_special_tokens=False)
    filler_budget = target_len - len(h_ids) - len(n_ids) - len(q_ids)
    assert filler_budget > 64, f"target_len={target_len} too small for NIAH prompt"

    # Deterministic slice of haystack per trial so trials don't repeat identical text
    max_start = len(haystack_tokens) - filler_budget - 1
    assert max_start > 0, f"Haystack too short ({len(haystack_tokens)}) for filler_budget={filler_budget}"
    start = rng.randint(0, max_start)
    filler = haystack_tokens[start : start + filler_budget].astype(np.int64).tolist()

    split = int(round(depth * filler_budget))
    prompt_ids = h_ids + filler[:split] + n_ids + filler[split:] + q_ids
    return prompt_ids, passkey


def run_gen_check(model, tokenizer, haystack_tokens: np.ndarray, n_checks: int = 20,
                  prompt_len: int = 512, max_new_tokens: int = 12, device: str = "cuda") -> dict:
    rng = random.Random(12345)
    matches = 0
    details = []
    for i in range(n_checks):
        depth = (i + 0.5) / n_checks
        prompt_ids, passkey = build_niah_prompt(haystack_tokens, tokenizer, prompt_len, depth, i, rng)
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        kv_toks = greedy_generate_kv(model, inp, max_new_tokens=max_new_tokens)
        full_toks = greedy_generate_full_prefill(model, inp, max_new_tokens=max_new_tokens)
        eq = kv_toks == full_toks
        matches += int(eq)
        if not eq:
            details.append({"trial": i, "kv": kv_toks, "full": full_toks})
    print(f"[gen_check] KV-cached vs full-prefill exact match: {matches}/{n_checks}", flush=True)
    return {"matches": matches, "total": n_checks, "mismatches": details[:5]}


def eval_niah(
    model,
    tokenizer,
    haystack_tokens: np.ndarray,
    lengths: list[int],
    n_trials: int = 100,
    n_depths: int = 10,
    max_new_tokens: int = 16,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    depths = [(d + 0.5) / n_depths for d in range(n_depths)]
    results = {}
    for L in lengths:
        rng = random.Random(seed + L)
        correct = 0
        by_depth = {f"{d:.2f}": [0, 0] for d in depths}
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats(device)
        for i in range(n_trials):
            d = depths[i % n_depths]
            prompt_ids, passkey = build_niah_prompt(haystack_tokens, tokenizer, L, d, i, rng)
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            gen_ids = greedy_generate_kv(model, inp, max_new_tokens=max_new_tokens)
            pred = tokenizer.decode(gen_ids, skip_special_tokens=True)
            hit = passkey in pred
            correct += int(hit)
            dk = f"{d:.2f}"
            by_depth[dk][0] += int(hit)
            by_depth[dk][1] += 1
        torch.cuda.synchronize(device)
        elapsed = time.time() - t0
        acc = 100.0 * correct / n_trials
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        results[str(L)] = {
            "acc_pct": round(acc, 2),
            "correct": int(correct),
            "n_trials": int(n_trials),
            "eval_s": round(elapsed, 2),
            "peak_vram_gb": round(peak_gb, 2),
            "by_depth_acc": {k: round(100.0 * v[0] / max(1, v[1]), 1) for k, v in by_depth.items()},
        }
        print(
            f"[NIAH] L={L:6d}: acc={acc:5.1f}% ({correct}/{n_trials}) "
            f"({elapsed:.1f}s, peak={peak_gb:.2f}GB)",
            flush=True,
        )
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default="HuggingFaceTB/SmolLM3-3B-Base")
    p.add_argument("--adapter_dir", default="")
    p.add_argument("--mode", default="softmax", choices=["softmax", "wstieltjes", "aswstieltjes"])
    p.add_argument("--layers", default="nope9")
    p.add_argument("--stieltjes_q", type=float, default=3.0)
    p.add_argument("--stieltjes_window", type=float, default=2.0)
    p.add_argument("--stieltjes_num_iter", type=int, default=20)
    p.add_argument("--logit_scale", type=float, default=1.0)
    p.add_argument("--yarn_factor", type=float, default=0.0)
    p.add_argument("--haystack_bin", required=True, help="uint32 SmolLM3 token file (e.g. pg19_65536.bin)")
    p.add_argument("--lengths", default="4096,8192,16384,32768")
    p.add_argument("--n_trials", type=int, default=100)
    p.add_argument("--gen_check", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_json", required=True)
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    haystack = np.memmap(args.haystack_bin, dtype=np.uint32, mode="r")
    model, patch_meta = load_model_for_eval(
        model_id=args.model_id,
        adapter_dir=args.adapter_dir,
        mode=args.mode,
        layers=args.layers,
        stieltjes_q=args.stieltjes_q,
        stieltjes_window=args.stieltjes_window,
        stieltjes_num_iter=args.stieltjes_num_iter,
        logit_scale=args.logit_scale,
        yarn_factor=args.yarn_factor,
    )

    out = {
        "model_id": args.model_id,
        "adapter_dir": args.adapter_dir,
        "patch_meta": patch_meta,
        "haystack_bin": args.haystack_bin,
        "n_trials": args.n_trials,
        "seed": args.seed,
    }
    if args.gen_check > 0:
        out["gen_check"] = run_gen_check(model, tokenizer, haystack, n_checks=args.gen_check)
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    if lengths:
        out["lengths"] = eval_niah(
            model, tokenizer, haystack, lengths=lengths, n_trials=args.n_trials, seed=args.seed
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
