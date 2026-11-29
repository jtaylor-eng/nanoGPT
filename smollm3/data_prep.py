"""Prepare SmolLM3-tokenized (uint32) FineWeb train/val and ArXiv/PG-19 64k long-doc datasets.

All token IDs are produced by `HuggingFaceTB/SmolLM3-3B-Base`'s native 128k tokenizer and stored
as `uint32` (SmolLM3 vocab 128256 exceeds uint16). Never feeds GPT-2 token IDs into SmolLM3.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pyarrow.parquet as pq
import tiktoken
from transformers import AutoTokenizer


MODEL_ID = "HuggingFaceTB/SmolLM3-3B-Base"
GPT2_EOT = 50256


def _retokenize_gpt2_stream(
    src_bin: str,
    dst_bin: str,
    tokenizer,
    target_tokens: int,
    chunk_gpt2_tokens: int = 2_000_000,
    batch_docs: int = 256,
) -> dict:
    """Losslessly decode GPT-2 uint16 stream (split on EOT=50256) and encode with SmolLM3 tokenizer."""
    enc = tiktoken.get_encoding("gpt2")
    eos_id = int(tokenizer.eos_token_id)
    src = np.memmap(src_bin, dtype=np.uint16, mode="r")
    n_src = len(src)

    out_chunks = []
    total_out = 0
    docs_encoded = 0
    pos = 0
    sample_text = ""
    t0 = time.time()

    while total_out < target_tokens and pos < n_src:
        end = min(n_src, pos + chunk_gpt2_tokens)
        arr = np.asarray(src[pos:end], dtype=np.uint16)
        eot_idx = np.flatnonzero(arr == GPT2_EOT)
        if len(eot_idx) == 0:
            # Extremely long single doc or tail without EOT
            docs_tok = [arr.tolist()]
            pos = end
        else:
            # Consume up through the last EOT in this chunk so we never split mid-document
            last_eot = int(eot_idx[-1])
            pos = pos + last_eot + 1
            starts = np.concatenate(([0], eot_idx[:-1] + 1))
            docs_tok = [arr[s:e].tolist() for s, e in zip(starts, eot_idx) if e > s]

        # Decode with tiktoken (byte-level lossless) and batch-encode with SmolLM3 fast Rust tokenizer
        for i in range(0, len(docs_tok), batch_docs):
            batch_ids = docs_tok[i : i + batch_docs]
            texts = enc.decode_batch(batch_ids)
            if not sample_text and texts:
                sample_text = texts[0][:240]
            encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
            flat = []
            for ids in encoded:
                if ids:
                    flat.extend(ids)
                    flat.append(eos_id)
                    docs_encoded += 1
            if flat:
                chunk_arr = np.asarray(flat, dtype=np.uint32)
                out_chunks.append(chunk_arr)
                total_out += len(chunk_arr)
            if total_out >= target_tokens:
                break

    full = np.concatenate(out_chunks)[:target_tokens]
    assert full.dtype == np.uint32
    assert int(full.max()) < len(tokenizer) + 1024
    os.makedirs(os.path.dirname(os.path.abspath(dst_bin)), exist_ok=True)
    tmp = dst_bin + ".part"
    full.tofile(tmp)
    os.replace(tmp, dst_bin)

    # Sanity check round-trip on first 128 tokens
    rt_sample = tokenizer.decode(full[:128].tolist())
    meta = {
        "path": dst_bin,
        "source": src_bin,
        "dtype": "uint32",
        "num_tokens": int(len(full)),
        "docs_encoded": int(docs_encoded),
        "gpt2_tokens_consumed": int(pos),
        "eos_token_id": eos_id,
        "min_id": int(full.min()),
        "max_id": int(full.max()),
        "elapsed_s": round(time.time() - t0, 2),
        "sample_source": sample_text,
        "sample_roundtrip": rt_sample[:240],
    }
    print(f"[fineweb] wrote {dst_bin}: {len(full):,} uint32 tokens ({docs_encoded:,} docs) in {meta['elapsed_s']}s", flush=True)
    return meta


def _build_arxiv_long(
    src_128k_bin: str,
    out_dir: str,
    tokenizer,
    doc_len: int = 65537,
    n_docs: int = 64,
    gpt2_doc_len: int = 131073,
) -> dict:
    """Decode GPT-2 arxiv_128k.bin (128 Pile ArXiv test papers) and re-tokenize with SmolLM3."""
    enc = tiktoken.get_encoding("gpt2")
    src = np.memmap(src_128k_bin, dtype=np.uint16, mode="r")
    n_src_docs = len(src) // gpt2_doc_len
    kept = []
    scanned = 0
    for i in range(n_src_docs):
        scanned += 1
        gpt2_ids = src[i * gpt2_doc_len : (i + 1) * gpt2_doc_len].tolist()
        text = enc.decode(gpt2_ids)
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) >= doc_len:
            kept.append(np.asarray(ids[:doc_len], dtype=np.uint32))
            if len(kept) >= n_docs:
                break
    assert len(kept) >= min(n_docs, 32), f"Only {len(kept)} ArXiv docs >= {doc_len} SmolLM3 tokens (scanned {scanned})"
    arr = np.concatenate(kept)
    dst = os.path.join(out_dir, f"arxiv_{doc_len - 1}.bin")
    tmp = dst + ".part"
    arr.tofile(tmp)
    os.replace(tmp, dst)
    meta = {
        "path": dst,
        "source": src_128k_bin,
        "dtype": "uint32",
        "n_docs": len(kept),
        "doc_len": doc_len,
        "scanned": scanned,
        "min_id": int(arr.min()),
        "max_id": int(arr.max()),
        "sample_roundtrip": tokenizer.decode(kept[0][:120].tolist()),
    }
    print(f"[arxiv] wrote {dst}: {len(kept)} docs x {doc_len} uint32 tokens (scanned {scanned})", flush=True)
    return meta


def _build_pg19_long(
    parquet_path: str,
    out_dir: str,
    tokenizer,
    doc_len: int = 65537,
    n_docs: int = 64,
    skip_tokens: int = 2048,
) -> dict:
    """Tokenize PG-19 test books from prefetched parquet into `n_docs x doc_len` uint32 SmolLM3 tokens."""
    t = pq.read_table(parquet_path)
    texts = t.column("text").to_pylist()
    toks = []
    for doc in texts:
        if len(doc) < 2 * (doc_len + skip_tokens):
            continue
        ids = tokenizer.encode(doc, add_special_tokens=False)
        if len(ids) >= skip_tokens + doc_len:
            toks.append(ids)

    kept = []
    nseg = [0, 0]
    for pass_ in range(2):
        start = skip_tokens + pass_ * (doc_len + skip_tokens)
        for ids in toks:
            if len(kept) >= n_docs:
                break
            if len(ids) >= start + doc_len:
                kept.append(np.asarray(ids[start : start + doc_len], dtype=np.uint32))
                nseg[pass_] += 1
    assert len(kept) >= min(n_docs, 32), f"Only {len(kept)} PG-19 segments >= {doc_len} SmolLM3 tokens"
    arr = np.concatenate(kept)
    dst = os.path.join(out_dir, f"pg19_{doc_len - 1}.bin")
    tmp = dst + ".part"
    arr.tofile(tmp)
    os.replace(tmp, dst)

    # Also build a clean 128k-doc subset if enough books qualify (>= 131073 tokens)
    doc_len_128k = 131073
    kept_128k = [np.asarray(ids[skip_tokens : skip_tokens + doc_len_128k], dtype=np.uint32)
                 for ids in toks if len(ids) >= skip_tokens + doc_len_128k][:32]
    meta_128k = None
    if len(kept_128k) >= 8:
        dst_128k = os.path.join(out_dir, "pg19_131072.bin")
        np.concatenate(kept_128k).tofile(dst_128k + ".part")
        os.replace(dst_128k + ".part", dst_128k)
        meta_128k = {"path": dst_128k, "n_docs": len(kept_128k), "doc_len": doc_len_128k}
        print(f"[pg19_128k] wrote {dst_128k}: {len(kept_128k)} docs x {doc_len_128k}", flush=True)

    meta = {
        "path": dst,
        "source": parquet_path,
        "dtype": "uint32",
        "n_docs": len(kept),
        "doc_len": doc_len,
        "skip_tokens": skip_tokens,
        "segments_per_pass": nseg,
        "min_id": int(arr.min()),
        "max_id": int(arr.max()),
        "sample_roundtrip": tokenizer.decode(kept[0][:120].tolist()),
        "pg19_128k": meta_128k,
    }
    print(f"[pg19] wrote {dst}: {len(kept)} docs x {doc_len} uint32 tokens (passes={nseg})", flush=True)
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default=MODEL_ID)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--fineweb_dir", default="/fs/scratch/PAS2836/jacktaylor/nanogpt_data/fineweb10B")
    p.add_argument("--long_eval_dir", default="/fs/scratch/PAS2836/jacktaylor/nanogpt_data/long_eval")
    p.add_argument("--pg19_parquet", default="")
    p.add_argument("--train_tokens", type=int, default=120_000_000)
    p.add_argument("--val_tokens", type=int, default=2_500_000)
    p.add_argument("--n_long_docs", type=int, default=64)
    p.add_argument("--skip_fineweb", action="store_true")
    p.add_argument("--skip_long", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    meta_path = os.path.join(args.out_dir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    meta["model_id"] = args.model_id
    meta["vocab_size"] = len(tok)
    meta["eos_token_id"] = int(tok.eos_token_id)

    if not args.skip_fineweb:
        meta["fineweb_val"] = _retokenize_gpt2_stream(
            os.path.join(args.fineweb_dir, "val.bin"),
            os.path.join(args.out_dir, "fineweb_val.bin"),
            tok,
            target_tokens=args.val_tokens,
        )
        meta["fineweb_train"] = _retokenize_gpt2_stream(
            os.path.join(args.fineweb_dir, "train.bin"),
            os.path.join(args.out_dir, "fineweb_train.bin"),
            tok,
            target_tokens=args.train_tokens,
        )

    if not args.skip_long:
        meta["arxiv_65536"] = _build_arxiv_long(
            os.path.join(args.long_eval_dir, "arxiv_128k.bin"),
            args.out_dir,
            tok,
            doc_len=65537,
            n_docs=args.n_long_docs,
        )
        pg19_pq = args.pg19_parquet or os.path.join(args.out_dir, "raw", "pg19_test.parquet")
        assert os.path.exists(pg19_pq), f"Missing {pg19_pq}; prefetch it on login node first."
        meta["pg19_65536"] = _build_pg19_long(
            pg19_pq,
            args.out_dir,
            tok,
            doc_len=65537,
            n_docs=args.n_long_docs,
        )

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {meta_path}", flush=True)


if __name__ == "__main__":
    main()
