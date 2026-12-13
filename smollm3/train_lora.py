"""Resumable LoRA adaptation loop for SmolLM3-3B-Base (softmax, wstieltjes, aswstieltjes).

Features:
- Deterministic sequential/seeded uint32 SmolLM3 token sampling from FineWeb train/val bins.
- LoRA (r=32, alpha=64) on Q/K/V/O + MLP (`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`),
  plus trainable AS scale parameters (`scale_beta`, `scale_gamma`) for `aswstieltjes`.
- Chunked `lm_head` + CE with gradient checkpointing to avoid 128k-vocab fp32 logits OOM.
- Exact checkpoint/resume with full RNG state restoration (`torch`, `torch.cuda`, `numpy`, `random`),
  `WALL_LIMIT_S` clean exit, `TRAIN_DONE` sentinel, and `metrics.jsonl` streaming.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smollm3.patch_attn import (
    chunked_lm_head_ce,
    get_stieltjes_extra_params,
    load_stieltjes_extras,
    patch_smollm3_attention,
    save_stieltjes_extras,
)

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def set_rng_state(state: dict):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def get_lr(step: int, lr: float, min_lr: float, warmup_steps: int, max_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (lr - min_lr)


def get_batch(data: np.memmap, seq_len: int, batch_size: int, device: str,
              cursor: int | None = None) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return `(x, y, next_cursor)` of shape `(B, seq_len)`.

    When `cursor` is provided, draws sequential non-overlapping windows (1-epoch streaming without
    accidental repetition); otherwise draws random windows.
    """
    n_tok = len(data)
    if cursor is not None:
        xs, ys = [], []
        for _ in range(batch_size):
            if cursor + seq_len + 1 > n_tok:
                cursor = 0
            chunk = np.asarray(data[cursor : cursor + seq_len + 1], dtype=np.int64)
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
            cursor += seq_len
        x = torch.from_numpy(np.stack(xs)).to(device, non_blocking=True)
        y = torch.from_numpy(np.stack(ys)).to(device, non_blocking=True)
        return x, y, cursor
    ix = torch.randint(0, n_tok - seq_len - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(np.asarray(data[i : i + seq_len], dtype=np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(np.asarray(data[i + 1 : i + 1 + seq_len], dtype=np.int64)) for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True), -1


@torch.no_grad()
def eval_val_loss(model, val_data: np.memmap, seq_len: int, eval_seqs: int,
                  chunk_size: int, device: str) -> float:
    model.eval()
    losses = []
    for i in range(eval_seqs):
        start = i * seq_len
        assert start + seq_len + 1 <= len(val_data), "fineweb_val.bin too small for eval_seqs"
        toks = np.asarray(val_data[start : start + seq_len + 1], dtype=np.int64)
        ids = torch.from_numpy(toks).unsqueeze(0).to(device)
        loss = chunked_lm_head_ce(model, ids, targets=None, chunk_size=chunk_size, return_per_token=False)
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


def save_checkpoint(model, optimizer, step: int, cursor: int, tokens_seen: int,
                    args_dict: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    # Save PEFT adapter weights (small ~50 MB) + Stieltjes extras
    model.save_pretrained(out_dir)
    save_stieltjes_extras(model, out_dir)
    # Save trainer/optimizer/RNG state atomically
    state = {
        "step": step,
        "cursor": cursor,
        "tokens_seen": tokens_seen,
        "optimizer": optimizer.state_dict(),
        "rng": get_rng_state(),
        "args": args_dict,
    }
    tmp = os.path.join(out_dir, "trainer_state.pt.tmp")
    dst = os.path.join(out_dir, "trainer_state.pt")
    torch.save(state, tmp)
    os.replace(tmp, dst)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default="HuggingFaceTB/SmolLM3-3B-Base")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--mode", default="wstieltjes", choices=["softmax", "wstieltjes", "aswstieltjes", "entmax", "asentmax"])
    p.add_argument("--layers", default="nope9")
    p.add_argument("--stieltjes_q", type=float, default=3.0)
    p.add_argument("--stieltjes_window", type=float, default=2.0)
    p.add_argument("--stieltjes_num_iter", type=int, default=20)
    p.add_argument("--entmax_niter", type=int, default=10)
    p.add_argument("--logit_scale", type=float, default=1.0)
    p.add_argument("--as_zero_init", type=float, default=0.05)
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument("--seq_len", type=int, default=4096)
    p.add_argument("--micro_batch", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=16)
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--warmup_steps", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min_lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--chunk_size", type=int, default=2048)
    p.add_argument("--eval_interval", type=int, default=100)
    p.add_argument("--eval_seqs", type=int, default=32)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--save_interval", type=int, default=200)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--wall_limit_s", type=int, default=0)
    p.add_argument("--no_grad_ckpt", action="store_true")
    p.add_argument("--no_save", action="store_true", help="Probe mode: skip saving checkpoints")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if os.path.exists(os.path.join(args.out_dir, "TRAIN_DONE")) and not args.no_save:
        print(f"TRAIN_DONE already present in {args.out_dir}; exiting.", flush=True)
        return

    device = "cuda"
    t_wall_start = time.time()
    set_seed(args.seed)

    train_path = os.path.join(args.data_dir, "fineweb_train.bin")
    val_path = os.path.join(args.data_dir, "fineweb_val.bin")
    train_data = np.memmap(train_path, dtype=np.uint32, mode="r")
    val_data = np.memmap(val_path, dtype=np.uint32, mode="r")
    tokens_per_step = args.seq_len * args.micro_batch * args.grad_accum
    total_train_tokens = tokens_per_step * args.max_steps
    print(
        f"DATA_SRC={args.data_dir} train_bin_tokens={len(train_data):,} val_bin_tokens={len(val_data):,} "
        f"train_tokens={total_train_tokens:,} tokens_per_step={tokens_per_step:,} "
        f"mode={args.mode} layers={args.layers} q={args.stieltjes_q} d={args.stieltjes_window} "
        f"num_iter={args.stieltjes_num_iter} logit_scale={args.logit_scale} lr={args.lr} seed={args.seed}",
        flush=True,
    )

    state_path = os.path.join(args.out_dir, "trainer_state.pt")
    resuming = os.path.exists(state_path) and not args.no_save

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    base_model.config.use_cache = False
    base_model.to(device)

    if resuming:
        load_stieltjes_extras(base_model, args.out_dir)
        model = PeftModel.from_pretrained(base_model, args.out_dir, is_trainable=True)
    else:
        patch_smollm3_attention(
            base_model,
            mode=args.mode,
            layers=args.layers,
            stieltjes_q=args.stieltjes_q,
            stieltjes_window=args.stieltjes_window,
            stieltjes_num_iter=args.stieltjes_num_iter,
            logit_scale=args.logit_scale,
            as_zero_init=args.as_zero_init,
            entmax_niter=args.entmax_niter,
        )
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=LORA_TARGETS,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)

    # Ensure Stieltjes extra params (AS scale_beta/scale_gamma) remain trainable after PEFT wrapping
    extra_params = get_stieltjes_extra_params(model)
    for p_ex in extra_params:
        p_ex.requires_grad_(True)

    if not args.no_grad_ckpt:
        # use_reentrant=False works cleanly with LoRA + custom Triton autograd functions
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    n_extra = sum(p.numel() for p in extra_params)
    print(
        f"trainable_params={n_trainable:,} ({100.0 * n_trainable / n_total:.2f}% of {n_total:,}; "
        f"stieltjes_extra={n_extra:,})",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    start_step = 0
    cursor = 0
    tokens_seen = 0
    if resuming:
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        start_step = int(st["step"])
        cursor = int(st["cursor"])
        tokens_seen = int(st["tokens_seen"])
        optimizer.load_state_dict(st["optimizer"])
        set_rng_state(st["rng"])
        print(f"resumed from step {start_step} (tokens_seen={tokens_seen:,}, cursor={cursor:,}); restored RNG state", flush=True)

    metrics_path = os.path.join(args.out_dir, "metrics.jsonl")
    mf = open(metrics_path, "a")

    if start_step == 0 and args.eval_seqs > 0:
        v0 = eval_val_loss(model, val_data, args.seq_len, args.eval_seqs, args.chunk_size, device)
        print(f"step 0: val_loss={v0:.4f}", flush=True)
        mf.write(json.dumps({"event": "eval", "step": 0, "tokens_seen": 0, "val_loss": v0}) + "\n")
        mf.flush()

    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    last_train_loss = None
    last_train_loss_avg = None
    last_val_loss = None
    train_loss_window: list[float] = []

    for step in range(start_step, args.max_steps):
        if args.wall_limit_s > 0 and (time.time() - t_wall_start) >= args.wall_limit_s:
            print(f"wall_limit_s={args.wall_limit_s} reached at step {step}; checkpointing and exiting.", flush=True)
            if not args.no_save:
                save_checkpoint(model, optimizer, step, cursor, tokens_seen, vars(args), args.out_dir)
            mf.close()
            return

        lr_now = get_lr(step, args.lr, args.min_lr, args.warmup_steps, args.max_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(args.grad_accum):
            x, y, cursor = get_batch(train_data, args.seq_len, args.micro_batch, device, cursor=cursor)
            loss = chunked_lm_head_ce(model, x, targets=y, chunk_size=args.chunk_size, return_per_token=False)
            (loss / args.grad_accum).backward()
            loss_accum += float(loss.item()) / args.grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item())
        optimizer.step()
        torch.cuda.synchronize(device)
        dt_ms = (time.time() - t0) * 1000.0
        tokens_seen += tokens_per_step
        tok_per_s = tokens_per_step / max(dt_ms / 1000.0, 1e-6)
        last_train_loss = loss_accum
        train_loss_window.append(loss_accum)

        step_done = step + 1
        if step_done % args.log_interval == 0 or step_done == 1 or step_done == args.max_steps:
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            rec = {
                "event": "train",
                "step": step_done,
                "tokens_seen": tokens_seen,
                "train_loss": round(loss_accum, 5),
                "lr": lr_now,
                "grad_norm": round(grad_norm, 4),
                "dt_ms": round(dt_ms, 1),
                "tok_per_s": round(tok_per_s, 1),
                "peak_vram_gb": round(peak_gb, 2),
            }
            mf.write(json.dumps(rec) + "\n")
            mf.flush()
            print(
                f"step {step_done:5d}/{args.max_steps}: loss={loss_accum:.4f} lr={lr_now:.2e} "
                f"gnorm={grad_norm:.2f} dt={dt_ms:.0f}ms tok/s={tok_per_s:.0f} vram={peak_gb:.2f}GB",
                flush=True,
            )

        if args.eval_interval > 0 and args.eval_seqs > 0 and (
            step_done % args.eval_interval == 0 or step_done == args.max_steps
        ):
            vloss = eval_val_loss(model, val_data, args.seq_len, args.eval_seqs, args.chunk_size, device)
            last_val_loss = vloss
            t_avg = float(np.mean(train_loss_window)) if train_loss_window else loss_accum
            last_train_loss_avg = t_avg
            train_loss_window = []
            gap = vloss - t_avg
            rec = {
                "event": "eval",
                "step": step_done,
                "tokens_seen": tokens_seen,
                "val_loss": round(vloss, 5),
                "train_loss": round(loss_accum, 5),
                "train_loss_avg": round(t_avg, 5),
                "val_minus_train": round(gap, 5),
            }
            mf.write(json.dumps(rec) + "\n")
            mf.flush()
            print(
                f"eval step {step_done:5d}: val_loss={vloss:.4f} train_avg={t_avg:.4f} "
                f"train_last={loss_accum:.4f} val-train_avg={gap:+.4f}",
                flush=True,
            )

        if not args.no_save and args.save_interval > 0 and step_done % args.save_interval == 0 and step_done < args.max_steps:
            save_checkpoint(model, optimizer, step_done, cursor, tokens_seen, vars(args), args.out_dir)

    if not args.no_save:
        save_checkpoint(model, optimizer, args.max_steps, cursor, tokens_seen, vars(args), args.out_dir)
        final = {
            "step": args.max_steps,
            "tokens_seen": tokens_seen,
            "train_loss": last_train_loss,
            "train_loss_avg": last_train_loss_avg,
            "val_loss": last_val_loss,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
            "args": vars(args),
        }
        with open(os.path.join(args.out_dir, "final.json"), "w") as f:
            json.dump(final, f, indent=2)
        with open(os.path.join(args.out_dir, "TRAIN_DONE"), "w") as f:
            f.write(f"done step={args.max_steps} tokens={tokens_seen}\n")
    mf.close()
    print(f"FINISHED step={args.max_steps} tokens_seen={tokens_seen:,}", flush=True)


if __name__ == "__main__":
    main()
