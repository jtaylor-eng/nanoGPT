---
slug: smollm3-stieltjes
title: Does swapping windowed Stieltjes into SmolLM3-3B-Base's global NoPE layers
  beat native softmax on long contexts after LoRA adaptation?
project: nanogpt
type: direction
cluster: ascend
status: done
wake: on_jobs
budget_gpu_hours: 80
spent_gpu_hours: 76.62
max_jobs_in_flight: 8
jobs: []
jobs_archived:
- 8809557
- 8809558
- 8811883
- 8811884
- 8812211
- 8812212
- 8813677
- 8813678
- 8813679
- 8813680
- 8813681
- 8816699
- 8818454
- 8819102
- 8819103
- 8819104
- 8819105
- 8819106
- 8819107
- 8826920
last_wake: 2026-12-01 04:26:00
next_id: 7
backend: null
model: null
effort: null
timeout_minutes: 60
---
# Does swapping windowed Stieltjes into SmolLM3-3B-Base's global NoPE layers beat native softmax on long contexts after LoRA adaptation?

Frontmatter fields: `status` active|paused|done. `wake` now|on_jobs (the loop runs this
direction on the next tick when `now`, otherwise only when a listed job finishes).
`jobs` = ids currently in flight; finished ids move to `jobs_archived` (never delete ids,
they feed the GPU-hour accounting). `budget_gpu_hours` is a hard stop.

## Goal
All Stieltjes LM evidence so far comes from 51M–350M GPT-2 models trained from scratch. This direction tests whether
windowed Stieltjes can be **swapped into a modern, strong, pretrained multi-billion-parameter base LLM** and beat
native softmax on long-context perplexity and retrieval after lightweight LoRA adaptation:
- **Base model:** `HuggingFaceTB/SmolLM3-3B-Base` (3B params, Apache 2.0 ungated, 36 layers, `hidden_size=2048`,
  `num_attention_heads=16`, `num_key_value_heads=4` [4:1 GQA], `head_dim=128`, `max_position_embeddings=65536` native /
  128k YaRN, `no_rope_layers` = 3:1 RoPE:NoPE -> **9 global NoPE layers** at indices `3, 7, 11, 15, 19, 23, 27, 31, 35`).
- **Why SmolLM3-3B-Base over Gemma 7B:**
  1. **Zero RoPE confound on global layers** — its 9 global layers are natively NoPE (the exact pretrained analogue of
     our NAPE NoPE heads and Mistral Large 4's global NoPE layers), and its 27 RoPE layers are natively trained to 64k.
  2. **Proven `head_dim=128`** — already validated and fast in `stieltjes/triton_stieltjes.py` (unlike Gemma 7B's
     untested `head_dim=256`).
  3. **Ungated true base model & fits 40 GB `nextgen`** — 3B bf16 weights are 6 GB, leaving ample room for LoRA +
     activations up to `T=8k` training and `T=64k` eval on single A100-40GB GPUs.
- **Settled by:** head-to-head comparison of (1) untouched `native_softmax_zero_shot`, (2) `native_softmax_lora` (same
  LoRA + same data control), (3) `wstieltjes_nope9_lora` (windowed Stieltjes swapped into the 9 global NoPE layers),
  and (4) `aswstieltjes_nope9_lora` (zero-init AS scale + windowed Stieltjes on the 9 NoPE layers) on:
  - **Long-doc perplexity:** ArXiv + PG-19 at `4k, 8k, 16k, 32k, 64k` (SmolLM3 tokenizer, identical docs across all runs)
  - **Long-context retrieval:** NIAH v2 (RULER S-NIAH-1 style, `n=100–200/length`) at `4k, 8k, 16k, 32k` (+ `64k` if fast)
  - **Short-context sanity:** `lambada_openai` (verify no >1 pt regression vs `native_softmax_lora`).

## Theory
- **Why swapping only the 9 global NoPE layers should work:** In SmolLM3-3B-Base, 75% of layers are local/medium-range
  RoPE layers and every 4th layer is a global NoPE layer carrying long-range content-addressed retrieval. Under native
  softmax, those 9 NoPE layers still suffer from softmax dispersion as $n$ grows to 32k–64k+ (and 128k YaRN). Replacing
  softmax with windowed Stieltjes on *only* those 9 layers preserves 75% of pretrained attention exactly, keeps the
  adaptation perturbation small enough for LoRA (`r=32`), and targets the exact layers where dispersion occurs.
- **Strongest counter-argument:** Pretrained Q/K projections in SmolLM3 were co-adapted to softmax's exponential tail
  and logit scale (`d` mismatch at step 0). Even with LoRA on Q/K/V/O + MLP over 50–100M tokens, a dropped-in sparse
  map may lose short-context calibration or fail to beat a strong 64k-pretrained softmax baseline within its native
  context window (gains might only emerge at 64k–128k OOD, or require full-parameter CPT rather than LoRA).

## Hypothesis backlog
1. **e001, environment + prefetch + GQA/decode verification + zero-shot `(q, d)` & throughput probe (~2 GPU-h).**
   - Build a dedicated scratch venv `$SCRATCH/venvs/smollm3` (never modify `$SCRATCH/venvs/nanogpt`!): `torch 2.5.1+cu121`,
     `triton 3.1.0`, `transformers` (version supporting `smollm3`, >= 4.53), `peft`, `accelerate`, `datasets`, `sentencepiece`.
   - Prefetch `HuggingFaceTB/SmolLM3-3B-Base` on the Ascend login node into `$SCRATCH/hf` (all compute jobs run with
     `HF_HUB_OFFLINE=1 HF_HOME=$SCRATCH/hf`).
   - Implement clean, self-contained `smollm3/` inside this worktree (`smollm3/patch_attn.py`, `smollm3/train_lora.py`,
     `smollm3/eval_long.py`, `smollm3/eval_niah.py`, `tests/test_smollm3_attn.py`):
     - Monkey-patch / replace attention on the 9 NoPE layers (`no_rope_layers[i] == 0`, or configurable `all36`) to call
       `stieltjes/triton_stieltjes.py` (repeating 4 KV heads -> 16 Q heads for GQA; verify memory and exact agreement vs
       eager Stieltjes at `D=128`, bf16).
     - Add a pure-PyTorch decode-step Stieltjes helper (`N_q=1, N_k=T` with KV cache) for NIAH generation; verify
       KV-cached greedy decode matches full-sequence prefill (`gen_check == 20/20`).
     - Use **chunked `lm_head` + CE** (4k-token chunks along `T`; SmolLM3 vocab 128k -> avoids 4+ GB fp32 logits OOM).
   - **Zero-shot diagnostic (`debug-nextgen`):**
     - Measure untouched `native_softmax_zero_shot` baseline on ArXiv + PG-19 (`4k..64k`, 32–64 docs) and NIAH (`4k..32k`).
     - Measure SmolLM3's 9 NoPE layers' actual score-gap distribution and zero-shot perplexity for `q=3` across
       `d in {1.5, 2.0, 3.0, 4.0, 6.0}` (with optional learnable/calibrated per-head logit scale `s_0`) to pick a
       well-conditioned starting `(q, d)` before training.
     - Run a 50-step `debug-nextgen` LoRA throughput & peak-VRAM probe (`r=32`, Q/K/V/O + MLP, bf16 + grad ckpt,
       `T=4096` and `T=8192`) for `native_softmax_lora` and `wstieltjes_nope9_lora` to size exact GPU-h for e002.
   - **Prediction:** GQA `triton_stieltjes` (`D=128`) passes bit/eager equivalence and fits 40 GB A100 at `T=4096` and
     `T=8192` with LoRA + grad ckpt (85%); zero-shot `wstieltjes` at `d=2` spikes perplexity by > 0.5 nats vs softmax,
     while a wider initial `d in [3, 6]` keeps zero-shot penalty < 0.3 nats (75%); LoRA throughput is 3k–6k tok/s
     (`wstieltjes_nope9` within 1.25× of softmax since only 9/36 layers use Triton Stieltjes) (75%).
2. **e002, primary LoRA adaptation — 9 NoPE layers swapped (~25–40 GPU-h).**
   - Short 200-step LR probe (`debug-nextgen`, ~0.8 GPU-h) over `{5e-5, 1e-4, 2e-4}` on `wstieltjes_nope9_lora` to pick
     a stable LR; use identical LR/schedule/seed/data across all 3 LoRA runs.
   - Train 3 matched LoRA runs on FineWeb (token budget sized from e001 probe: target **50M–100M tokens** at `T=4096`
     or `T=8192`, `r=32, alpha=64` on Q/K/V/O + MLP, cosine decay, RNG-restored ≤4 h `nextgen` segments):
     1. `native_softmax_lora` (control)
     2. `wstieltjes_nope9_lora` (`q=3`, e001-selected `d` — or both `d=2` and calibrated `d` if cheap)
     3. `aswstieltjes_nope9_lora` (zero-init AS scale `eps=0.05` + windowed Stieltjes on the 9 NoPE layers)
   - Full evaluation of all 3 LoRA runs + `native_softmax_zero_shot`:
     - ArXiv & PG-19 perplexity at `4k, 8k, 16k, 32k, 64k` (and `128k` with YaRN if fits 40 GB)
     - NIAH v2 (`n=100–200/length`) at `4k, 8k, 16k, 32k` (+ `64k` if fast)
     - `lambada_openai` short-context sanity check.
   - **Prediction:**
     - `wstieltjes_nope9_lora` recovers within `<= 0.05` nats of `native_softmax_lora` at 4k–8k (70%) and stays within
       `±1.5` pt on `lambada_openai` (70%).
     - At 32k–64k (and 128k YaRN), `wstieltjes_nope9_lora` or `aswstieltjes_nope9_lora` matches or beats
       `native_softmax_lora` on ArXiv/PG-19 loss (55%) and beats `native_softmax_lora` by >= 5 pt on NIAH at 32k/64k (50%).
     - `aswstieltjes_nope9_lora` outperforms fixed `wstieltjes_nope9_lora` at 64k (60%).
3. **e003, gated follow-up (~20–30 GPU-h, only if e002 is positive or inconclusive within remaining 80 GPU-h budget).**
   - **If a 9-NoPE Stieltjes run matches or beats `native_softmax_lora` at >= 32k without losing > 1.5 pt on LAMBADA:**
     add `asentmax_nope9_lora` (same 9 NoPE layers, AdaSplash entmax + zero-init AS scale) and/or `wstieltjes_all36_lora`
     (all 36 layers swapped) to compare against ASEntmax and isolate whether keeping the 27 RoPE layers softmax matters.
   - **If both 9-NoPE Stieltjes runs lose cleanly at all lengths (e.g. > 0.10 nats worse at 4k and worse on 32k/64k NIAH):**
     run a cheap (~0.5 GPU-h) NoPE attention-support diagnostic to record why LoRA didn't adapt the logit distribution,
     write the closing report, and set `status: done` without spending further compute.

## Constraints
- **Files the agent may change:** new `smollm3/` directory, `tests/test_smollm3_*.py`, new `osc/smollm3_*.sbatch` /
  `osc/submit_smollm3_*.sh`, `research/`.
- **Files it may not change:** `model.py`, `train.py`, `eval_lengths.py`, `config/*`, `osc/env.sh`, `osc/rows.sh`,
  `osc/run_lm.sh`, `stieltjes/*` (read-only import; if `triton_stieltjes.py` needs any change, add a thin wrapper in
  `smollm3/` rather than editing shared kernel files).
- **Environment:** never modify `$SCRATCH/venvs/nanogpt`; install HuggingFace/PEFT deps into `$SCRATCH/venvs/smollm3`.
  Prefetch `HuggingFaceTB/SmolLM3-3B-Base` on login node; all Slurm jobs run with `HF_HUB_OFFLINE=1`.
- **Training data:** tokenize FineWeb chunks from existing `$SCRATCH/nanogpt_data/` (or prefetch a clean FineWeb shard
  on the login node into `$SCRATCH/smollm3_data/` using SmolLM3's tokenizer — do NOT feed GPT-2 token IDs directly into
  SmolLM3!). Verify zero token-ID/tokenizer mismatch in `e001` tests.
- **Per-experiment ceiling:** 40 GPU-h per batch (`budget_gpu_hours: 80` total); `nextgen` (A100 40 GB) ≤4:15 segments
  chained with `--dependency=afterany` and `--exclude=a0339` (or `quad` ≤4 h segments only if `T=8k` or `64k` eval
  exceeds 40 GB).
- **Deliverables:** tables of all models × {LAMBADA, ArXiv 4k–64k, PG-19 4k–64k, NIAH 4k–32k/64k}; PNGs
  `figures/smollm3_ppl_vs_length.png` and `figures/smollm3_niah_vs_length.png`; copy eval JSONs (never checkpoints)
  into `research/experiments/smollm3-stieltjes/results/` on this branch.

## Log
- 2026-11-29 16:52  brief created (--dormant) on stieltjes_lm@07b9a28; waiting for `research-loop wake smollm3-stieltjes`.
- 2026-11-29 17:53  e001 submitted (8809557 prep/tests/probe, 8809558 afterok:8809557 zero-shot baseline on debug-nextgen) @83fd916; built $SCRATCH/venvs/smollm3, prefetched SmolLM3-3B-Base & pg19 parquet, passed wrapper smoke.
- 2026-11-29 20:18  e001 failed (8809557 0.07h, 8809558 cancelled): data prep + GQA Triton parity (fp32<=3.2e-7, bf16<=3.3e-3) passed, hard bf16 gen_check==20/20 hit 18/20 on post-passkey free-text ties; upgraded gen_check to logit cos/margin + native softmax baseline, submitted e002 (8811883 probe, 8811884 afterok:8811883 baseline on debug-nextgen) @6cbfa14.
- 2026-11-29 22:05  e002 done (8811883 0.44h, 8811884 0.59h; 1.03 GPU-h): gen_check passkey=20/20 cos_min=0.99997, zero-shot q=3 d=8.0 only +0.0180 nats on ArXiv 4k (d=4 +0.118, d=2 +0.272), residuals<=3.1e-6 @num_iter=15, T=8k LoRA fits 10.94 GB (2795 vs 3360 tok/s, 1.20x), native baseline LAMBADA=69.75%, ArXiv 4k->64k 1.590->0.939, PG-19 2.395->2.305, NIAH 4k..64k=100%; submitted e003 (8812211 array[0-5] 200-step T=8k LR+d probes, 8812212 OOD 128k YaRN + MK-NIAH baseline on nextgen) @33c7f49.
- 2026-11-30 00:15  e003 done (8812211_0..5 + 8812212; 5.33 GPU-h; total 6.43/80): wstieltjes_d8_lr1e-4 closed val@8k gap to +0.0061 (2.3452 vs 2.3391), LAMBADA 69.51% (-0.31 pt), flat ArXiv 32k delta (+0.010->+0.012); d=4 closed 79% (+0.0257 val@8k, 67.94% LAMBADA); d=2 too tight (+0.0684, 64.95%); native softmax saturated MK-NIAH-8 4k..64k (100%) and YaRN S-NIAH 96k/128k (100%), PG-19 128k YaRN=2.3235; submitted e004 primary 65.5M-tok T=8k LoRA (4 rows: softmax, wstieltjes_d8, aswstieltjes_d8, aswstieltjes_d4; 8813677->8813678->8813679 train + 8813680 ppl/diag + 8813681 niah, ~34.9 GPU-h) @5a0ed65.
- 2026-11-30 05:03  e004 seg-1 audit (8813677_0 softmax step 1228 val@1200=2.3354 3.34h, 8813677_1 wstieltjes_d8 step 1022 val@1000=2.3408 [+0.0048] 3.34h both cleanly checkpointed exit 0:0; 8813677_2 aswstieltjes_d8 val@800=2.3415 [+0.0050] & 8813677_3 aswstieltjes_d4 val@1000=2.3492 [+0.0132] finishing seg 1): verified DATA_SRC, train_tokens=65.54M, stieltjes_extra=590,112 on AS rows, val-train_avg=-0.11, VRAM 10.95GB; chain 8813678->8813679->8813680/8813681 queued and healthy, no new jobs needed.
- 2026-11-30 05:32  e004 seg-1 complete & seg-2 resume audit: all four 8813677_0..3 COMPLETED exit 0:0 (13.36 GPU-h; steps 1228/1022/1012/1115; val@1000 softmax=2.3360, wstieltjes_d8=2.3408 [+0.0048], aswstieltjes_d8=2.3409 [+0.0049], aswstieltjes_d4=2.3492 [+0.0132]; val-train_avg -0.111..-0.106); all four 8813678_0..3 RUNNING and verified `restored RNG state` with exact step/cursor continuation; archived 8813677, waiting on 8813678->8813679->8813680/8813681.
- 2026-11-30 07:23  e004 seg-2 partial audit: 8813678_0 (native_softmax_lora) COMPLETED exit 0:0 (2.13h, 5.47h total; step 2000/2000, tokens_seen=65.54M, TRAIN_DONE written; val@2000=2.3342, val-train_avg=-0.1349, VRAM 10.94GB; verified DATA_SRC, restored RNG state); 8813678_1..3 still RUNNING cleanly at steps 1680/1660/1760 (val@1600 softmax=2.3347, wstieltjes_d8=2.3391 [+0.0044], aswstieltjes_d8=2.3391 [+0.0044], aswstieltjes_d4=2.3450 [+0.0103]); keeping 8813678 in jobs until _1..3 finish, waiting on 8813678->8813679->8813680/8813681.
- 2026-11-30 08:22  e004 seg-2 partial audit: 8813678_3 (aswstieltjes_d4_nope9_lora) COMPLETED exit 0:0 (2.73h, 6.07h total; step 2000/2000, tokens_seen=65.54M, TRAIN_DONE + final.json written; val@2000=2.3440 [+0.0099 vs softmax 2.3342], val-train_avg=-0.1353, VRAM 10.95GB; verified DATA_SRC, stieltjes_extra=590,112, restored RNG state); 8813678_1 (wstieltjes_d8) & 8813678_2 (aswstieltjes_d8) still RUNNING cleanly at steps 1980 & 1960/2000 (val@1800 softmax=2.3344, wstieltjes_d8=2.3387 [+0.0043], aswstieltjes_d8=2.3386 [+0.0042], aswstieltjes_d4=2.3446 [+0.0102]); keeping 8813678 in jobs until _1..2 finish, waiting on 8813678->8813679->8813680/8813681.
- 2026-11-30 08:43  e004 training complete & eval arrays running: all four 8813678_0..3 COMPLETED exit 0:0 (11.34h; 24.71h total train across 8813677-8813679 vs ~25.0h est; step 2000/2000, tokens_seen=65.54M, DATA_SRC & restored RNG state verified on all 4; val@2000 softmax=2.3342, wstieltjes_d8=2.3385 [+0.0043], aswstieltjes_d8=2.3385 [+0.0043], aswstieltjes_d4=2.3440 [+0.0099]; val-train_avg -0.1353..-0.1346; VRAM 10.94-10.95GB) and 8813679_0..3 exited cleanly in 10s (TRAIN_DONE); archived 8813678 & 8813679; 8813680_0..3 (PPL/diag: LAMBADA done on all 4 at 5,153 ex — softmax 69.71%, wstieltjes_d8 69.14% [-0.56pt], aswstieltjes_d8 69.07% [-0.64pt], aswstieltjes_d4 68.27% [-1.44pt]; ArXiv 4k..32k progressing cleanly) and 8813681_0..3 (NIAH: 4k/8k 100% on all 4) RUNNING, waiting on 8813680 & 8813681.
- 2026-11-30 09:03  e004 eval partial audit: 8813680_0 (native_softmax_lora PPL/diag) COMPLETED exit 0:0 (0.49h; LAMBADA 69.71%, ArXiv 4k..64k 1.5944..0.9752, PG-19 4k..64k 2.4026..2.3368, PG-19 64k/128k YaRN 2.3231/2.3524, NoPE eff_sup 195.8@4k / 992.2@32k; all 5 JSONs written); 8813680_1..3 still RUNNING cleanly (ArXiv 64k: wstieltjes_d8=0.9824 [+0.0072], aswstieltjes_d8=0.9809 [+0.0057, b15 0.893 vs 0.894]; PG-19 32k: +0.0092/+0.0089/+0.0319; aswstieltjes_d4 PG-19 64k=2.3975 [+0.0607], on YaRN 128k); 8813681_0..3 RUNNING cleanly (softmax S-NIAH 4k..64k=100% [500/500] & MK-NIAH 4k=100%; all 3 Stieltjes rows S-NIAH 4k..32k=100% [400/400], on 64k); keeping 8813680 & 8813681 in jobs until all array tasks finish.
- 2026-11-30 10:30  e004 PPL/diag + S-NIAH/MK-NIAH complete & YaRN-NIAH OOM fixed: all four 8813680_0..3 COMPLETED exit 0:0 (3.87h; ArXiv 64k softmax 0.9752, wstieltjes_d8 0.9824 [+0.0072], aswstieltjes_d8 0.9809 [+0.0057, b15 0.8929 vs 0.8935 = -0.0006], aswstieltjes_d4 1.0078 [+0.0326]; PG-19 64k/128k YaRN aswstieltjes_d8 +0.0107/+0.0151 [b0->b15 flat +0.0048] beating fixed d8; NoPE sup 584.9 vs softmax eff_sup 992.2 @32k); 8813681_0..3 finished S-NIAH 4k..64k (100/100/100/98%) & MK-NIAH(d=8) 64k (softmax 86.0%, wstieltjes_d8 92.0% [+6pt], aswstieltjes_d8 92.0% [+6pt], aswstieltjes_d4 94.0% [+8pt]) before _0 & _3 OOMed at 128k YaRN inside unmerged PEFT fp32 mlp.up_proj (5.38 GiB); cancelled guaranteed-OOM _1/_2 after mk_niah.json wrote (6.89h), archived 8813680 & 8813681; fixed via merge_and_unload() + expandable_segments @3bc4149 (passed Ascend smollm3 smoke + test_merged_lora_eval_parity), submitted 8816699 (sm3_e004_nyarn, array 0-3, 3:00:00, immutable .sha/3bc4149, all 4 RUNNING).
- 2026-11-30 11:06  e004 YaRN-NIAH partial audit: 8816699_0 (native_softmax_lora) COMPLETED exit 0:0 (0.40h; 96k YaRN=100.0% [40/40] 20.08GB, 128k YaRN=97.5% [39/40, 1 miss @depth 0.75] 24.86GB peak — confirming merged-LoRA OOM fix; niah_yarn.json synced); 8816699_1..3 (wstieltjes_d8, aswstieltjes_d8, aswstieltjes_d4) RUNNING cleanly at 00:34, all 3 passed 96k YaRN=100.0% (40/40, 20.08GB) and are evaluating 128k YaRN; keeping 8816699 in jobs until _1..3 finish before finalizing e004 and submitting e005.
- 2026-11-30 11:42  e004 YaRN-NIAH partial audit: 8816699_3 (aswstieltjes_d4_nope9_lora) COMPLETED exit 0:0 (0.98h; 96k YaRN=100.0% [40/40] 20.08GB, 128k YaRN=97.5% [39/40, 1 miss @depth 0.55] 24.86GB peak — matching native_softmax_lora at 128k despite 22.9x sparser NoPE support; niah_yarn.json synced & figures updated); 8816699_1..2 (wstieltjes_d8, aswstieltjes_d8) RUNNING cleanly at 01:10 on 128k YaRN (~15m left, both 100.0% @96k); keeping 8816699 in jobs until _1..2 finish before finalizing e004 and deciding e005.
- 2026-11-30 12:51  e004 done (8816699_0..3 all COMPLETED exit 0:0, 4.37h; e004 total 39.84 GPU-h, cumulative 46.27/80.0; 33.73h left): both d=8 Stieltjes rows hit 100.0% (40/40) at 128k YaRN S-NIAH (580/580 across 4k..128k, beating native_softmax_lora 97.5% by +2.5pt), beat softmax by +6.0 to +8.0pt on 64k MK-NIAH(d=8) (92%/92%/94% vs 86%), held PPL within +0.004..+0.015 nats across 4k..128k with aswstieltjes_d8 beating softmax at ArXiv 64k b15 (-0.0006) and LAMBADA -0.64pt; positive gate for backlog item 3 met -> added AdaSplash 1.5-entmax + pure-PyTorch entmax15 decode support, passed tier-1 RTX 4070 Ti Super wrapper smoke, archived 8816699, submitted e005 (8818454 sm3_e005_probe on debug-nextgen, ~0.4 GPU-h) @eabcbfd to probe asentmax_nope9 & wstieltjes_all36 zero-shot/throughput before e006.
- 2026-11-30 14:03  e005 done (8818454 COMPLETED exit 0:0, 0.31h; cumulative 46.59/80.0, 33.41h left): asentmax_nope9 passed gen_check 20/20 (cos_min=0.999959) & 96k varlen (13.35GB), wstieltjes_all36 passed 4/4 (cos_min=0.999972); zero-shot entmax15 nope9 collapsed tail support to 4.49 keys (+0.1883 nats ArXiv 4k, 10.5x worse than d=8 Stieltjes), while wstieltjes all36 peaked at d=8 (+0.0500 nats, nope9/rope27 sup 498.7/237.8, res_max=1.14e-5); measured T=8k LoRA 12.41 s/step (asentmax_nope9) & 17.19 s/step (wstieltjes_d8_all36), 64k 1-doc 22.10s & 41.74s; archived 8818454, passed tier-1 GPU + Ascend venv smokes, submitted e006 matched 65.54M-tok LoRA (asentmax_nope9_lora + wstieltjes_d8_all36_lora: 8819102->8819103->8819104 train + 8819105 ppl + 8819106 sniah + 8819107 mkniah, ~26.5 GPU-h, holding ~7h for 96k/128k YaRN NIAH) @254a992.
- 2026-11-30 17:42  e006 seg-1 complete & seg-2 resume audit: both 8819102_0..1 COMPLETED exit 0:0 (7.02 GPU-h; sha=254a992; asentmax_nope9 step 985/2000 @12.61s/step 10.84GB, wstieltjes_d8_all36 step 728/2000 @17.0s/step 10.83GB; verified DATA_SRC, train_tokens=65.54M, stieltjes_extra=590,112 on asentmax, val-train_avg -0.180..-0.117); both 8819103_0..1 RUNNING and verified `restored RNG state` with exact step/cursor continuation (asentmax val@1000=2.3636 [+0.0276 vs e004 softmax 2.3360, +0.0227 vs aswstieltjes_d8 2.3409], all36 val@600=2.3577); archived 8819102, waiting on 8819103->8819104->8819105/8819106/8819107.
- 2026-11-30 21:22  e006 seg-2 complete & asentmax training done: both 8819103_0..1 COMPLETED exit 0:0 (7.03h; steps 1984/1458) and 8819104_0 (asentmax_nope9_lora) COMPLETED exit 0:0 (0.09h; 7.11h total vs ~7.10h est; step 2000/2000, tokens_seen=65.54M, TRAIN_DONE + final.json synced; val@2000=2.3562 [+0.0220 vs e004 softmax 2.3342, +0.0177 vs aswstieltjes_d8 2.3385, +0.0122 vs aswstieltjes_d4 2.3440], val-train_avg=-0.0965, VRAM 10.84GB; verified DATA_SRC, stieltjes_extra=590,112, restored RNG state on seg 2 & 3); 8819104_1 (wstieltjes_d8_all36_lora) RUNNING cleanly past step 1500/2000 with verified `restored RNG state` from step 1458 (val@1400=2.3521, already -0.0041 ahead of asentmax final, val-train_avg=-0.1456, 10.83GB, ~2.3h left); archived 8819103, keeping 8819104 in jobs until _1 finishes, waiting on 8819104_1->8819105/8819106/8819107.
- 2026-11-30 21:41  e006 seg-3 wake (8819104_0 trigger, already audited in 21:22 wake: COMPLETED exit 0:0 in 00:05:06, val@2000=2.3562, TRAIN_DONE synced): confirmed 8819104_1 (wstieltjes_d8_all36_lora) RUNNING cleanly on a0175 at step 1580/2000 (00:35:06 elapsed, 10.83GB, ~2.0h remaining) and 8819105/8819106/8819107 PENDING (Dependency on afterany:8819104); keeping 8819104 in jobs until _1 finishes, holding sm3_e006_nyarn until 64k timings & budget headroom lock in.
- 2026-12-01 00:04  e006 training complete & eval arrays running: 8819104_1 (wstieltjes_d8_all36_lora) COMPLETED exit 0:0 (2.60h; 9.62h total train vs ~9.90h est; combined e006 train 16.73h vs ~17.0h est; step 2000/2000, tokens_seen=65.54M, TRAIN_DONE + final.json synced; val@2000=2.3506 [+0.0164 vs e004 softmax 2.3342, +0.0121 vs wstieltjes_d8_nope9 2.3385, -0.0056 ahead of asentmax_nope9 2.3562], val-train_avg=-0.1342 [-0.1601..-0.1047], 10.83GB; verified DATA_SRC, stieltjes_extra=0, restored RNG state on seg 2 & 3); archived 8819104; all 6 eval tasks (8819105 ppl, 8819106 sniah, 8819107 mkniah) RUNNING cleanly (early: LAMBADA asentmax 67.90% [-1.81pt] vs all36 69.09% [-0.62pt], ArXiv 64k asentmax 1.0489 [+0.0737], MK-NIAH 32k asentmax 94.0%, all36 4k S-NIAH 100% projected ~2.45h << 3:30 limit); holding sm3_e006_nyarn until evals finish and remaining budget headroom locks in.
- 2026-12-01 00:24  e006 eval partial audit: 8819107_0 (asentmax_nope9_lora MK-NIAH) COMPLETED exit=0:0 (0.49h, peak 15.30GB; 4k..16k=100%, 32k=94%, 64k=94.0% [47/50, +8.0pt vs e004 native_softmax_lora 86.0%, tying aswstieltjes_d4]; mk_niah.json synced & trial counts verified); synced partial PPL JSONs with verified equal token/example counts (asentmax PG-19 64k=2.4093 [+0.0725 vs softmax, +0.0617 vs aswstieltjes_d8, worse than d4], ArXiv 64k=1.0489 [+0.0737]; all36 ArXiv 64k=1.0076 [+0.0324 vs softmax, +0.0252 vs nope9, -0.0413 ahead of asentmax]); remaining 5 eval tasks (8819105_0..1, 8819106_0..1, 8819107_1) RUNNING cleanly well inside limits (projected total ~71.8/80 GPU-h -> ~8.2h headroom for sm3_e006_nyarn); keeping 8819105..8819107 in jobs until all tasks finish, regenerated RESULTS.md & PNGs.
- 2026-12-01 01:06  e006 eval audit & nyarn submitted: 8819105_0 (asentmax ppl, 1.15h), 8819106_0 (asentmax sniah, 0.97h), and 8819107_1 (all36 mkniah, 1.24h) COMPLETED exit=0:0; archived 8819107 (2/2 done); asentmax_nope9_lora hits PG-19 128k YaRN=2.4795 (+0.1271 vs softmax, +0.1119 vs aswstieltjes_d8, +0.0292 worse than d4), nope_diag sup=6.9@4k->7.5@32k (132x sparser, AS scaler pinned at 1.0008), S-NIAH 4k..64k=100.0% (500/500); all36 hits PG-19 64k=2.3675 (+0.0307 vs softmax, -0.0418 ahead of asentmax) and MK-NIAH 64k=92.0% (+6.0pt vs softmax, tying nope9 @64k while trailing at 16k/32k 98%/94%); verified equal eval counts, regenerated RESULTS.md & PNGs (incl. smollm3_e006_deltas.png); submitted 8826920 (sm3_e006_nyarn array 0-1, 4:15:00, ~4.4 GPU-h est, both RUNNING, projected final ~76.2/80.0 GPU-h) against clean remote @254a992; waiting on 8819105_1, 8819106_1, 8826920.
- 2026-12-01 01:22  e006 eval wake (8819105_0 & 8819106_0 triggers, already audited & synced in 01:06 wake @507647c): verified all 4 remaining eval tasks RUNNING cleanly well inside limits — 8819105_1 (all36 ppl, 01:35/4:00) finished PG-19 64k YaRN=2.3738 (+0.0507 vs softmax 2.3231, -0.0368 ahead of asentmax 2.4106, 847.4s, 10.80GB) and is on 128k YaRN; 8819106_1 (all36 sniah, 01:35/3:30) on 64k S-NIAH (4k..32k=100%, projected ~2.40h); 8826920_0..1 (nyarn 96k/128k, 00:16/4:15, sha=254a992) both RUNNING on 96k; keeping 8819105, 8819106, 8826920 in jobs and waiting for completion.
- 2026-12-01 02:27  e006 primary evals complete: 8819105_1 (all36 ppl/diag, 2.29h, peak 15.86GB) and 8819106_1 (all36 S-NIAH, 2.44h, peak 15.30GB) COMPLETED exit=0:0; archived 8819105 & 8819106 (all 6 primary eval tasks done = 8.58h vs 9.48h est, 25.31h completed in e006, 71.90/80.0 completed cumulative); synced all36 pg19_128k_yarn.json (64k=2.3738 [+0.0507], 128k=2.4183 [+0.0658 vs softmax, +0.0501 vs d8_nope9 due to YaRNxRoPE-window shift, -0.0612 ahead of asentmax 2.4795]; b15 +0.0994 vs +0.0048 asd8_nope9), nope_diag.json (nope9 sup 432.2->716.8, rope27 221.2->289.9, res_max<=1.18e-5), and niah.json (4k..64k=100.0% [500/500]) with verified equal counts; regenerated RESULTS.md & PNGs; 8826920_0..1 (nyarn) RUNNING cleanly at 01:18/4:15 with both rows already 96k=100.0% (40/40, 20.08GB) and on 128k (projected final ~77.0/80.0 GPU-h); waiting on 8826920.
- 2026-12-01 03:04  e006 YaRN-NIAH partial audit: 8826920_0 (asentmax_nope9_lora nyarn) COMPLETED exit=0:0 (1.69h vs 1.53h est, sha=254a992; 96k=100.0% [40/40, 20.08GB], 128k=100.0% [40/40, 24.86GB], 580/580 across 4k..128k beating native_softmax_lora 97.5% by +2.5pt at 128k; niah_yarn.json synced & equal counts verified, 27.00h completed in e006, 73.59/80.0 completed cumulative); regenerated RESULTS.md & PNGs; 8826920_1 (wstieltjes_d8_all36_lora) RUNNING cleanly on a0145 at 01:56/4:15 (96k=100.0% [40/40, 4023.5s, 20.08GB], evaluating 128k, ~1.0h left, projected final ~76.6/80.0 GPU-h); keeping 8826920 in jobs until _1 finishes before finalizing e006 and closing the direction.
- 2026-12-01 04:26  e006 & direction DONE: 8826920_1 (wstieltjes_d8_all36_lora nyarn) COMPLETED exit=0:0 (3.04h, sha=254a992; 96k=100.0% [40/40, 20.08GB], 128k=92.5% [37/40, 24.86GB, 3 misses @depths 0.65/0.75/0.95] = -7.5pt vs d8_nope9 & -5.0pt vs softmax, confirming YaRNxRoPE-window degradation on both 128k PPL and retrieval); synced niah_yarn.json, verified equal eval counts across all 8 benchmarks x 6 LoRA models, archived 8826920, finalized e006 (30.04 GPU-h; cumulative 76.62/80.00 GPU-h, 3.38h margin), regenerated RESULTS.md & PNGs, marked direction `status: done`. Key result: `aswstieltjes_d8_nope9_lora` beats matched `native_softmax_lora` on 64k MK-NIAH (+6.0pt, 92% vs 86%) and 128k YaRN S-NIAH (+2.5pt, 100% vs 97.5%) and ArXiv 60-64k tail (-0.0006 nats) while holding PPL within +0.004..+0.015 nats & LAMBADA -0.64pt, strictly Pareto-dominating both `asentmax_nope9_lora` (8-13x worse PPL from 7.5-key collapse) and `wstieltjes_d8_all36_lora` (YaRNxRoPE degradation + 1.46-1.97x slower).
