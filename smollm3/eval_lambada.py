"""Short-context sanity check: EleutherAI/lambada_openai exact last-word accuracy & perplexity.

Follows lm-eval-harness `lambada_openai` protocol:
For each text, split into prefix = text[:last_space] and continuation = text[last_space:]
(including the leading space). Exact match = every token in the continuation is the argmax
prediction given all preceding tokens; perplexity = exp(mean NLL of continuation sum-logprob).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smollm3.eval_long import load_model_for_eval
from smollm3.patch_attn import _unwrap_smollm3_for_causal_lm


def _prepare_items(texts: list[str], tokenizer) -> list[tuple[list[int], int]]:
    items = []
    for text in texts:
        text = text.rstrip()
        idx = text.rfind(" ")
        if idx <= 0:
            continue
        prefix = text[:idx]
        cont = text[idx:]  # includes leading space, matching lm-eval-harness lambada_openai
        full_ids = tokenizer.encode(prefix + cont, add_special_tokens=False)
        pref_ids = tokenizer.encode(prefix, add_special_tokens=False)
        # Handle rare BPE boundary merge where pref_ids isn't a strict prefix of full_ids
        cont_start = len(pref_ids)
        if cont_start >= len(full_ids):
            cont_ids = tokenizer.encode(cont, add_special_tokens=False)
            full_ids = pref_ids + cont_ids
        items.append((full_ids, cont_start))
    return items


@torch.no_grad()
def eval_lambada_openai(
    model,
    tokenizer,
    batch_size: int = 16,
    max_examples: int = 0,
    device: str = "cuda",
) -> dict:
    ds = load_dataset("EleutherAI/lambada_openai", "default", split="test")
    texts = ds["text"][:max_examples] if max_examples > 0 else ds["text"]
    items = _prepare_items(texts, tokenizer)
    # Sort by length for minimal padding overhead (deterministic)
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    base = _unwrap_smollm3_for_causal_lm(model)
    correct = 0
    total_word_nll = 0.0
    total_cont_tokens = 0
    t0 = time.time()

    for b_start in range(0, len(order), batch_size):
        idxs = order[b_start : b_start + batch_size]
        batch_seqs = [items[i][0] for i in idxs]
        batch_cstarts = [items[i][1] for i in idxs]
        max_len = max(len(s) for s in batch_seqs)
        bs = len(batch_seqs)

        input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
        use_mask = any(len(s) != max_len for s in batch_seqs)
        attn_mask = torch.zeros((bs, max_len), dtype=torch.long, device=device) if use_mask else None
        for bi, seq in enumerate(batch_seqs):
            input_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            if attn_mask is not None:
                attn_mask[bi, : len(seq)] = 1

        out = base.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        hidden = out.last_hidden_state

        for bi, (seq, cstart) in enumerate(zip(batch_seqs, batch_cstarts)):
            # Predict positions [cstart .. len(seq)-1] from hidden positions [cstart-1 .. len(seq)-2]
            h_slice = hidden[bi, cstart - 1 : len(seq) - 1, :]
            targets = torch.tensor(seq[cstart:], dtype=torch.long, device=device)
            logits = base.lm_head(h_slice).float()
            preds = logits.argmax(dim=-1)
            if bool((preds == targets).all().item()):
                correct += 1
            nll = F.cross_entropy(logits, targets, reduction="sum").item()
            total_word_nll += nll
            total_cont_tokens += len(targets)

    elapsed = time.time() - t0
    n = len(items)
    acc = 100.0 * correct / n
    word_ppl = math.exp(min(total_word_nll / n, 50.0))
    tok_ppl = math.exp(min(total_word_nll / max(1, total_cont_tokens), 50.0))
    res = {
        "n_examples": n,
        "correct": correct,
        "acc_pct": round(acc, 3),
        "word_nll": round(total_word_nll / n, 5),
        "word_ppl": round(word_ppl, 3),
        "tok_ppl": round(tok_ppl, 3),
        "total_cont_tokens": total_cont_tokens,
        "eval_s": round(elapsed, 2),
    }
    print(
        f"[lambada_openai] acc={acc:.2f}% ({correct}/{n}) word_ppl={word_ppl:.2f} "
        f"({elapsed:.1f}s)",
        flush=True,
    )
    return res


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
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_examples", type=int, default=0)
    p.add_argument("--out_json", required=True)
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    model, patch_meta = load_model_for_eval(
        model_id=args.model_id,
        adapter_dir=args.adapter_dir,
        mode=args.mode,
        layers=args.layers,
        stieltjes_q=args.stieltjes_q,
        stieltjes_window=args.stieltjes_window,
        stieltjes_num_iter=args.stieltjes_num_iter,
        logit_scale=args.logit_scale,
    )
    res = {
        "model_id": args.model_id,
        "adapter_dir": args.adapter_dir,
        "patch_meta": patch_meta,
        "lambada_openai": eval_lambada_openai(
            model, tokenizer, batch_size=args.batch_size, max_examples=args.max_examples
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
