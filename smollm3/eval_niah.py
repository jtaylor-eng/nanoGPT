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
def greedy_generate_kv(
    model, input_ids: torch.Tensor, max_new_tokens: int = 16, return_step_logits: bool = False
) -> list[int] | tuple[list[int], list[torch.Tensor]]:
    """Minimal deterministic greedy decoder using DynamicCache (computes only last-token logits)."""
    base = _unwrap_smollm3_for_causal_lm(model)
    cache = DynamicCache()
    out = base.model(input_ids=input_ids, past_key_values=cache, use_cache=True)
    logits = base.lm_head(out.last_hidden_state[:, -1:, :])
    del out
    step_logits = [logits[0, -1, :].float().cpu()] if return_step_logits else None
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
        del out
        if return_step_logits:
            step_logits.append(logits[0, -1, :].float().cpu())
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(int(next_tok.item()))
        cur_pos += 1
    del cache
    if return_step_logits:
        return gen, step_logits
    return gen


@torch.no_grad()
def greedy_generate_full_prefill(
    model, input_ids: torch.Tensor, max_new_tokens: int = 16, return_step_logits: bool = False
) -> list[int] | tuple[list[int], list[torch.Tensor]]:
    """Reference greedy decoder with NO KV cache (re-runs full prefill at every token)."""
    base = _unwrap_smollm3_for_causal_lm(model)
    seq = input_ids.clone()
    gen = []
    step_logits = [] if return_step_logits else None
    for _ in range(max_new_tokens):
        out = base.model(input_ids=seq, use_cache=False)
        logits = base.lm_head(out.last_hidden_state[:, -1:, :])
        if return_step_logits:
            step_logits.append(logits[0, -1, :].float().cpu())
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(int(next_tok.item()))
        seq = torch.cat([seq, next_tok], dim=1)
    if return_step_logits:
        return gen, step_logits
    return gen


def build_niah_prompt(
    haystack_tokens: np.ndarray,
    tokenizer,
    target_len: int,
    depth: float,
    trial_idx: int,
    rng: random.Random,
    n_distractors: int = 0,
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

    distractor_items: list[tuple[float, list[int]]] = []
    used_keys = {key}
    used_passkeys = {passkey}
    for j in range(n_distractors):
        w_idx = (trial_idx + 1 + j) % len(WORDS)
        num = 100 + ((trial_idx * 37) + (j + 1) * 97) % 899
        d_key = f"{WORDS[w_idx]}-{num}"
        while d_key in used_keys:
            num = 100 + (num + 13) % 899
            d_key = f"{WORDS[w_idx]}-{num}"
        used_keys.add(d_key)
        d_pk = f"{rng.randint(1000000, 9999999)}"
        while d_pk in used_passkeys:
            d_pk = f"{rng.randint(1000000, 9999999)}"
        used_passkeys.add(d_pk)
        d_text = f"\n\nThe special magic number for {d_key} is: {d_pk}.\n\n"
        d_ids = tokenizer.encode(d_text, add_special_tokens=False)
        d_depth = (j + 0.5) / n_distractors
        if abs(d_depth - depth) < 0.02:
            d_depth = min(0.98, max(0.02, d_depth + 0.03))
        distractor_items.append((d_depth, d_ids))

    total_distractor_toks = sum(len(ids) for _, ids in distractor_items)
    filler_budget = target_len - len(h_ids) - len(n_ids) - total_distractor_toks - len(q_ids)
    assert filler_budget > 64, f"target_len={target_len} too small for NIAH prompt (n_distractors={n_distractors})"

    # Deterministic slice of haystack per trial so trials don't repeat identical text
    max_start = len(haystack_tokens) - filler_budget - 1
    assert max_start > 0, f"Haystack too short ({len(haystack_tokens)}) for filler_budget={filler_budget}"
    start = rng.randint(0, max_start)
    filler = haystack_tokens[start : start + filler_budget].astype(np.int64).tolist()

    if n_distractors == 0:
        split = int(round(depth * filler_budget))
        prompt_ids = h_ids + filler[:split] + n_ids + filler[split:] + q_ids
        return prompt_ids, passkey

    inserts = [(int(round(depth * filler_budget)), n_ids)] + [
        (int(round(d_dep * filler_budget)), d_ids) for d_dep, d_ids in distractor_items
    ]
    inserts.sort(key=lambda x: x[0])
    prompt_ids = list(h_ids)
    prev = 0
    for pos, seg_ids in inserts:
        pos = max(prev, min(filler_budget, pos))
        prompt_ids.extend(filler[prev:pos])
        prompt_ids.extend(seg_ids)
        prev = pos
    prompt_ids.extend(filler[prev:])
    prompt_ids.extend(q_ids)
    return prompt_ids, passkey


def run_gen_check(model, tokenizer, haystack_tokens: np.ndarray, n_checks: int = 20,
                  prompt_len: int = 512, max_new_tokens: int = 12, device: str = "cuda",
                  label: str = "") -> dict:
    rng = random.Random(12345)
    matches = 0
    passkey_matches = 0
    step1_max_diffs = []
    step1_cos_sims = []
    details = []
    for i in range(n_checks):
        depth = (i + 0.5) / n_checks
        prompt_ids, passkey = build_niah_prompt(haystack_tokens, tokenizer, prompt_len, depth, i, rng)
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        kv_toks, kv_logits = greedy_generate_kv(model, inp, max_new_tokens=max_new_tokens, return_step_logits=True)
        full_toks, full_logits = greedy_generate_full_prefill(
            model, inp, max_new_tokens=max_new_tokens, return_step_logits=True
        )
        # Step 1 is the first KV-cached decode step (T_q=1 vs T_q=prompt_len+1) on identical prefix when step 0 matches.
        if max_new_tokens >= 2 and kv_toks[0] == full_toks[0]:
            d1 = float((kv_logits[1] - full_logits[1]).abs().max().item())
            c1 = float(torch.nn.functional.cosine_similarity(kv_logits[1].unsqueeze(0), full_logits[1].unsqueeze(0)).item())
            step1_max_diffs.append(d1)
            step1_cos_sims.append(c1)

        kv_hit = passkey in tokenizer.decode(kv_toks, skip_special_tokens=True)
        full_hit = passkey in tokenizer.decode(full_toks, skip_special_tokens=True)
        passkey_matches += int(kv_hit == full_hit)

        eq = kv_toks == full_toks
        matches += int(eq)
        if not eq:
            t_div = next(t for t in range(max_new_tokens) if kv_toks[t] != full_toks[t])
            fl = full_logits[t_div]
            kl = kv_logits[t_div]
            margin_full = float((fl[full_toks[t_div]] - fl[kv_toks[t_div]]).item())
            diff_div = float((kl - fl).abs().max().item())
            cos_div = float(torch.nn.functional.cosine_similarity(kl.unsqueeze(0), fl.unsqueeze(0)).item())
            details.append({
                "trial": i,
                "div_step": t_div,
                "margin_full": round(margin_full, 4),
                "max_logit_diff_at_div": round(diff_div, 4),
                "cos_at_div": round(cos_div, 6),
                "kv_hit": kv_hit,
                "full_hit": full_hit,
                "kv": kv_toks,
                "full": full_toks,
            })
    s1_mean = round(float(np.mean(step1_max_diffs)), 4) if step1_max_diffs else None
    s1_max = round(float(np.max(step1_max_diffs)), 4) if step1_max_diffs else None
    s1_cos_min = round(float(np.min(step1_cos_sims)), 6) if step1_cos_sims else None
    tag = f" ({label})" if label else ""
    print(
        f"[gen_check{tag}] exact={matches}/{n_checks} passkey_agree={passkey_matches}/{n_checks} "
        f"step1_max_logit_diff(mean/max)={s1_mean}/{s1_max} step1_cos_min={s1_cos_min}",
        flush=True,
    )
    return {
        "label": label,
        "matches": matches,
        "passkey_matches": passkey_matches,
        "total": n_checks,
        "step1_max_logit_diff_mean": s1_mean,
        "step1_max_logit_diff_max": s1_max,
        "step1_cos_sim_min": s1_cos_min,
        "mismatches": details[:10],
    }


def eval_niah(
    model,
    tokenizer,
    haystack_tokens: np.ndarray,
    lengths: list[int],
    n_trials: int = 100,
    n_depths: int = 10,
    max_new_tokens: int = 16,
    seed: int = 42,
    n_distractors: int = 0,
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
            prompt_ids, passkey = build_niah_prompt(
                haystack_tokens, tokenizer, L, d, i, rng, n_distractors=n_distractors
            )
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            gen_ids = greedy_generate_kv(model, inp, max_new_tokens=max_new_tokens)
            del inp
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
            "n_distractors": int(n_distractors),
            "eval_s": round(elapsed, 2),
            "peak_vram_gb": round(peak_gb, 2),
            "by_depth_acc": {k: round(100.0 * v[0] / max(1, v[1]), 1) for k, v in by_depth.items()},
        }
        tag = f"MK-NIAH(d={n_distractors})" if n_distractors > 0 else "NIAH"
        print(
            f"[{tag}] L={L:6d}: acc={acc:5.1f}% ({correct}/{n_trials}) "
            f"({elapsed:.1f}s, peak={peak_gb:.2f}GB)",
            flush=True,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default="HuggingFaceTB/SmolLM3-3B-Base")
    p.add_argument("--adapter_dir", default="")
    p.add_argument("--mode", default="softmax", choices=["softmax", "wstieltjes", "aswstieltjes", "entmax", "asentmax"])
    p.add_argument("--layers", default="nope9")
    p.add_argument("--stieltjes_q", type=float, default=3.0)
    p.add_argument("--stieltjes_window", type=float, default=2.0)
    p.add_argument("--stieltjes_num_iter", type=int, default=20)
    p.add_argument("--logit_scale", type=float, default=1.0)
    p.add_argument("--yarn_factor", type=float, default=0.0)
    p.add_argument("--haystack_bin", required=True, help="uint32 SmolLM3 token file (e.g. pg19_65536.bin)")
    p.add_argument("--lengths", default="4096,8192,16384,32768")
    p.add_argument("--n_trials", type=int, default=100)
    p.add_argument("--n_distractors", type=int, default=0)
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
        "yarn_factor": args.yarn_factor,
        "haystack_bin": args.haystack_bin,
        "n_trials": args.n_trials,
        "n_distractors": args.n_distractors,
        "seed": args.seed,
    }
    if args.gen_check > 0:
        out["gen_check"] = run_gen_check(model, tokenizer, haystack, n_checks=args.gen_check)
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    if lengths:
        out["lengths"] = eval_niah(
            model,
            tokenizer,
            haystack,
            lengths=lengths,
            n_trials=args.n_trials,
            seed=args.seed,
            n_distractors=args.n_distractors,
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
