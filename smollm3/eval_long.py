"""Long-document perplexity evaluation for SmolLM3-3B-Base (+ optional LoRA & Stieltjes patch).

Evaluates identical documents across lengths (e.g. 4096, 8192, 16384, 32768, 65536) by taking the
first L+1 uint32 SmolLM3 tokens of each document, using chunked `lm_head` + cross-entropy to avoid
materializing full 128k-vocab fp32 logits.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smollm3.patch_attn import (
    _unwrap_smollm3_for_causal_lm,
    chunked_lm_head_ce,
    load_stieltjes_extras,
    patch_smollm3_attention,
)


def load_model_for_eval(
    model_id: str,
    adapter_dir: str = "",
    mode: str = "softmax",
    layers: str = "nope9",
    stieltjes_q: float = 3.0,
    stieltjes_window: float = 2.0,
    stieltjes_num_iter: int = 20,
    logit_scale: float = 1.0,
    yarn_factor: float = 0.0,
    device: str = "cuda",
):
    load_kwargs = dict(
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    if yarn_factor and yarn_factor > 1.0:
        orig_max = int(getattr(model.config, "max_position_embeddings", 65536))
        model.config.rope_scaling = {
            "rope_type": "yarn",
            "factor": float(yarn_factor),
            "original_max_position_embeddings": orig_max,
        }
        model.config.max_position_embeddings = int(round(orig_max * float(yarn_factor)))
        # Re-init rotary_emb with updated rope_scaling
        from transformers.models.smollm3.modeling_smollm3 import SmolLM3RotaryEmbedding
        model.model.rotary_emb = SmolLM3RotaryEmbedding(config=model.config)
    model.to(device)

    patch_meta = {"mode": mode, "patched_indices": []}
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
        model = model.merge_and_unload()
        model.to(device)
        patch_json = os.path.join(adapter_dir, "stieltjes_patch.json")
        if os.path.exists(patch_json):
            patch_meta = load_stieltjes_extras(model, adapter_dir)
        elif mode != "softmax":
            patch_smollm3_attention(
                model,
                mode=mode,
                layers=layers,
                stieltjes_q=stieltjes_q,
                stieltjes_window=stieltjes_window,
                stieltjes_num_iter=stieltjes_num_iter,
                logit_scale=logit_scale,
            )
            patch_meta = model._stieltjes_patch_meta
    elif mode != "softmax":
        patch_smollm3_attention(
            model,
            mode=mode,
            layers=layers,
            stieltjes_q=stieltjes_q,
            stieltjes_window=stieltjes_window,
            stieltjes_num_iter=stieltjes_num_iter,
            logit_scale=logit_scale,
        )
        patch_meta = model._stieltjes_patch_meta

    model.eval()
    return model, patch_meta


@torch.no_grad()
def eval_long_dataset(
    model,
    data_file: str,
    doc_len: int,
    lengths: list[int],
    max_docs: int = 0,
    chunk_size: int = 2048,
    n_buckets: int = 16,
    device: str = "cuda",
) -> dict:
    arr = np.memmap(data_file, dtype=np.uint32, mode="r")
    total_docs = len(arr) // doc_len
    n_docs = min(total_docs, max_docs) if max_docs > 0 else total_docs
    assert n_docs > 0, f"No docs found in {data_file} with doc_len={doc_len}"

    results = {}
    for L in lengths:
        assert L + 1 <= doc_len, f"Requested length L={L} exceeds doc_len={doc_len}"
        torch.cuda.reset_peak_memory_stats(device)
        bucket_sum = torch.zeros(n_buckets, dtype=torch.float64)
        bucket_cnt = torch.zeros(n_buckets, dtype=torch.float64)
        b_idx = (torch.arange(L, device=device) * n_buckets // L)
        b_cnt_one = torch.bincount(b_idx, minlength=n_buckets).double().cpu()
        t0 = time.time()
        for d in range(n_docs):
            start = d * doc_len
            toks = np.asarray(arr[start : start + L + 1], dtype=np.int64)
            ids = torch.from_numpy(toks).unsqueeze(0).to(device)
            _, nll = chunked_lm_head_ce(model, ids, targets=None, chunk_size=chunk_size, return_per_token=True)
            bucket_sum += torch.zeros(n_buckets, device=device, dtype=torch.float64).index_add_(
                0, b_idx, nll.double().sum(0)
            ).cpu()
            bucket_cnt += b_cnt_one
        torch.cuda.synchronize(device)
        elapsed = time.time() - t0
        loss = float((bucket_sum.sum() / bucket_cnt.sum()).item())
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        results[str(L)] = {
            "val_loss": loss,
            "ppl": float(math.exp(min(loss, 50.0))),
            "n_docs": int(n_docs),
            "n_tokens": int(bucket_cnt.sum().item()),
            "eval_s": round(elapsed, 2),
            "peak_vram_gb": round(peak_gb, 2),
            "bucket_edges": [L * j // n_buckets for j in range(n_buckets + 1)],
            "bucket_loss": [round(x, 5) for x in (bucket_sum / bucket_cnt).tolist()],
        }
        print(
            f"[{os.path.basename(data_file)}] L={L:6d}: loss={loss:.4f} ppl={math.exp(min(loss, 50.0)):.2f} "
            f"docs={n_docs} toks={int(bucket_cnt.sum().item()):,} "
            f"({elapsed:.1f}s, peak={peak_gb:.2f}GB) "
            f"b0/b15={results[str(L)]['bucket_loss'][0]:.3f}/{results[str(L)]['bucket_loss'][-1]:.3f}",
            flush=True,
        )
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
    p.add_argument("--data_file", required=True)
    p.add_argument("--doc_len", type=int, default=65537)
    p.add_argument("--lengths", default="4096,8192,16384,32768,65536")
    p.add_argument("--max_docs", type=int, default=32)
    p.add_argument("--chunk_size", type=int, default=2048)
    p.add_argument("--out_json", required=True)
    args = p.parse_args()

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
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    res = {
        "model_id": args.model_id,
        "adapter_dir": args.adapter_dir,
        "patch_meta": patch_meta,
        "yarn_factor": args.yarn_factor,
        "data_file": args.data_file,
        "doc_len": args.doc_len,
        "max_docs": args.max_docs,
        "lengths": eval_long_dataset(
            model,
            data_file=args.data_file,
            doc_len=args.doc_len,
            lengths=lengths,
            max_docs=args.max_docs,
            chunk_size=args.chunk_size,
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
