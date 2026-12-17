#!/usr/bin/env python3
"""Tokenize downloaded HuggingFaceTB/dclm-edu parquet shards into nanoGPT uint16 train.bin / val.bin.

- Uses GPT-2 tiktoken (`encode_ordinary_batch`) with EOT (50256) appended after every document.
- Disjoint shards: val from tail shard (099_00009.parquet), train from head shards (000_00000..000_00007.parquet).
- Additionally tracks val document IDs and skips any duplicate ID if ever encountered in train.
- Validates exact token counts, file sizes (== 2 * n_tokens), max token ID <= 50256, and sample decodes.
- Writes manifest.json and optionally deletes raw/*.parquet only after all verification passes.
"""

import argparse
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tiktoken


def sha256_head(path: Path, n_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(n_bytes))
    return h.hexdigest()


def tokenize_val(
    shard_path: Path,
    out_part: Path,
    enc: tiktoken.Encoding,
    target_tokens: int,
    num_threads: int,
    batch_size: int,
) -> dict:
    eot = enc.eot_token
    pf = pq.ParquetFile(shard_path)
    has_id = "id" in pf.schema_arrow.names
    cols = ["text", "id"] if has_id else ["text"]

    total_tokens = 0
    total_docs = 0
    max_id_seen = 0
    val_doc_ids = set()

    t0 = time.time()
    with open(out_part, "wb", buffering=16 * 1024 * 1024) as fout:
        for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
            texts_raw = batch.column("text").to_pylist()
            ids_raw = batch.column("id").to_pylist() if has_id else [None] * len(texts_raw)
            texts = []
            doc_ids = []
            for txt, did in zip(texts_raw, ids_raw):
                if isinstance(txt, str) and txt:
                    texts.append(txt)
                    doc_ids.append(did)
            if not texts:
                continue
            encoded = enc.encode_ordinary_batch(texts, num_threads=num_threads)
            # Stop cleanly at document boundary once target_tokens is reached
            keep = []
            for toks, did in zip(encoded, doc_ids):
                toks.append(eot)
                keep.append(toks)
                if did is not None:
                    val_doc_ids.add(did)
                total_tokens += len(toks)
                total_docs += 1
                if total_tokens >= target_tokens:
                    break
            n_toks = sum(len(x) for x in keep)
            arr = np.fromiter(itertools.chain.from_iterable(keep), dtype=np.uint16, count=n_toks)
            if n_toks > 0:
                m = int(arr.max())
                if m > max_id_seen:
                    max_id_seen = m
                if m > 50256:
                    raise ValueError(f"val token id {m} > 50256")
                fout.write(arr.tobytes())
            if total_tokens >= target_tokens:
                break

    dt = time.time() - t0
    return {
        "shard": shard_path.name,
        "tokens": total_tokens,
        "docs": total_docs,
        "max_token_id": max_id_seen,
        "val_doc_ids": val_doc_ids,
        "elapsed_s": round(dt, 2),
        "mtok_per_s": round(total_tokens / max(dt, 1e-6) / 1e6, 2),
    }


def tokenize_train(
    shard_paths: list[Path],
    out_part: Path,
    enc: tiktoken.Encoding,
    val_doc_ids: set,
    num_threads: int,
    batch_size: int,
) -> dict:
    eot = enc.eot_token
    total_tokens = 0
    total_docs = 0
    skipped_dup_ids = 0
    max_id_seen = 0
    per_shard = []

    t0 = time.time()
    with open(out_part, "wb", buffering=32 * 1024 * 1024) as fout:
        for sp in shard_paths:
            st0 = time.time()
            pf = pq.ParquetFile(sp)
            has_id = "id" in pf.schema_arrow.names
            cols = ["text", "id"] if has_id else ["text"]
            s_toks = 0
            s_docs = 0
            s_dups = 0
            for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
                texts_raw = batch.column("text").to_pylist()
                ids_raw = batch.column("id").to_pylist() if has_id else [None] * len(texts_raw)
                texts = []
                for txt, did in zip(texts_raw, ids_raw):
                    if not (isinstance(txt, str) and txt):
                        continue
                    if did is not None and did in val_doc_ids:
                        s_dups += 1
                        continue
                    texts.append(txt)
                if not texts:
                    continue
                encoded = enc.encode_ordinary_batch(texts, num_threads=num_threads)
                for toks in encoded:
                    toks.append(eot)
                n_toks = sum(len(x) for x in encoded)
                arr = np.fromiter(itertools.chain.from_iterable(encoded), dtype=np.uint16, count=n_toks)
                if n_toks > 0:
                    m = int(arr.max())
                    if m > max_id_seen:
                        max_id_seen = m
                    if m > 50256:
                        raise ValueError(f"train token id {m} > 50256 in {sp.name}")
                    fout.write(arr.tobytes())
                s_toks += n_toks
                s_docs += len(encoded)

            sdt = time.time() - st0
            total_tokens += s_toks
            total_docs += s_docs
            skipped_dup_ids += s_dups
            rec = {
                "shard": sp.name,
                "tokens": s_toks,
                "docs": s_docs,
                "skipped_dup_ids": s_dups,
                "elapsed_s": round(sdt, 2),
                "mtok_per_s": round(s_toks / max(sdt, 1e-6) / 1e6, 2),
            }
            per_shard.append(rec)
            print(
                f"[train] {sp.name}: {s_toks:,} tok ({s_docs:,} docs, {s_dups} val-dups) "
                f"in {sdt:.1f}s ({rec['mtok_per_s']:.2f} M tok/s) | cum={total_tokens:,}",
                flush=True,
            )

    dt = time.time() - t0
    return {
        "shards": [p.name for p in shard_paths],
        "tokens": total_tokens,
        "docs": total_docs,
        "skipped_dup_ids": skipped_dup_ids,
        "max_token_id": max_id_seen,
        "elapsed_s": round(dt, 2),
        "mtok_per_s": round(total_tokens / max(dt, 1e-6) / 1e6, 2),
        "per_shard": per_shard,
    }


def verify_bin(path: Path, expected_tokens: int, enc: tiktoken.Encoding, label: str) -> dict:
    fsize = path.stat().st_size
    if fsize != expected_tokens * 2:
        raise RuntimeError(f"{label}: file size {fsize} != 2 * {expected_tokens}")
    mm = np.memmap(path, dtype=np.uint16, mode="r")
    if len(mm) != expected_tokens:
        raise RuntimeError(f"{label}: memmap len {len(mm)} != {expected_tokens}")
    # Sample check start, middle, end + verify EOT at final token
    if int(mm[-1]) != enc.eot_token:
        raise RuntimeError(f"{label}: last token {int(mm[-1])} != EOT {enc.eot_token}")
    sample_slices = [mm[:100000], mm[len(mm) // 2 : len(mm) // 2 + 100000], mm[-100000:]]
    sample_max = max(int(s.max()) for s in sample_slices if len(s) > 0)
    if sample_max > 50256:
        raise RuntimeError(f"{label}: sample max token {sample_max} > 50256")
    preview = enc.decode(mm[:64].tolist())
    return {
        "path": str(path),
        "bytes": fsize,
        "tokens": len(mm),
        "last_token": int(mm[-1]),
        "sha256_1mb": sha256_head(path),
        "preview_64tok": preview[:240],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--train-shards", nargs="+", required=True)
    ap.add_argument("--val-shard", required=True)
    ap.add_argument("--val-target-tokens", type=int, default=30_000_000)
    ap.add_argument("--min-train-tokens", type=int, default=7_500_000_000)
    ap.add_argument("--min-val-tokens", type=int, default=20_000_000)
    ap.add_argument("--num-threads", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--cleanup-raw", action="store_true")
    args = ap.parse_args()

    train_set = set(args.train_shards)
    if args.val_shard in train_set:
        raise ValueError(f"val shard {args.val_shard} overlaps train shards!")

    val_path = args.raw_dir / args.val_shard
    train_paths = [args.raw_dir / s for s in args.train_shards]
    for p in [val_path, *train_paths]:
        if not p.is_file():
            raise FileNotFoundError(f"missing parquet shard: {p}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    assert enc.eot_token == 50256 and enc.max_token_value == 50256

    val_part = args.out_dir / "val.bin.part"
    train_part = args.out_dir / "train.bin.part"
    val_bin = args.out_dir / "val.bin"
    train_bin = args.out_dir / "train.bin"

    print(f"=== Tokenizing val from {val_path.name} (target >= {args.val_target_tokens:,} tok) ===", flush=True)
    val_res = tokenize_val(val_path, val_part, enc, args.val_target_tokens, args.num_threads, args.batch_size)
    val_doc_ids = val_res.pop("val_doc_ids")
    print(
        f"[val] {val_res['tokens']:,} tok ({val_res['docs']:,} docs, {len(val_doc_ids):,} unique IDs) "
        f"in {val_res['elapsed_s']}s ({val_res['mtok_per_s']} M tok/s)",
        flush=True,
    )
    if val_res["tokens"] < args.min_val_tokens:
        raise RuntimeError(f"val_tokens {val_res['tokens']} < min_val_tokens {args.min_val_tokens}")

    print(f"=== Tokenizing train from {len(train_paths)} shards ===", flush=True)
    train_res = tokenize_train(train_paths, train_part, enc, val_doc_ids, args.num_threads, args.batch_size)
    print(
        f"[train DONE] {train_res['tokens']:,} tok ({train_res['docs']:,} docs, "
        f"skipped_val_dups={train_res['skipped_dup_ids']}) in {train_res['elapsed_s']}s "
        f"({train_res['mtok_per_s']} M tok/s)",
        flush=True,
    )
    if train_res["tokens"] < args.min_train_tokens:
        raise RuntimeError(f"train_tokens {train_res['tokens']} < min_train_tokens {args.min_train_tokens}")

    os.replace(val_part, val_bin)
    os.replace(train_part, train_bin)

    val_ver = verify_bin(val_bin, val_res["tokens"], enc, "val")
    train_ver = verify_bin(train_bin, train_res["tokens"], enc, "train")

    manifest = {
        "source": "HuggingFaceTB/dclm-edu",
        "tokenizer": "tiktoken:gpt2",
        "dtype": "uint16",
        "eot_token": enc.eot_token,
        "max_valid_token_id": 50256,
        "disjoint_shards_verified": True,
        "val": {**val_res, **val_ver},
        "train": {**train_res, **train_ver},
    }
    manifest_path = args.out_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"=== Verified & wrote {manifest_path} ===", flush=True)
    print(f"train_tokens={train_ver['tokens']:,} ({train_ver['bytes']:,} B) max_id={train_res['max_token_id']}", flush=True)
    print(f"val_tokens={val_ver['tokens']:,} ({val_ver['bytes']:,} B) max_id={val_res['max_token_id']}", flush=True)
    print(f"train_preview: {train_ver['preview_64tok']!r}", flush=True)
    print(f"val_preview:   {val_ver['preview_64tok']!r}", flush=True)

    if args.cleanup_raw:
        removed = 0
        for p in [val_path, *train_paths]:
            if p.exists():
                p.unlink()
                removed += 1
        print(f"=== Cleaned up {removed} raw parquet files from {args.raw_dir} ===", flush=True)


if __name__ == "__main__":
    main()
