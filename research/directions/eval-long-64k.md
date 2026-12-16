---
slug: eval-long-64k
title: Does the sparse-attention long-document advantage hold at 32k, 64k, and 128k
  on ArXiv and PG-19? (clean 125M and 350M checkpoints)
project: nanogpt
type: direction
cluster: ascend
status: paused
wake: on_jobs
budget_gpu_hours: 25
spent_gpu_hours: 23.61
max_jobs_in_flight: 12
jobs: []
jobs_archived:
- 8809342
- 8811525
- 8812133
- 8812134
- 8812135
- 8812136
- 8812137
- 8812138
- 8812139
- 8812140
- 8812141
- 9023690
- 9024962
- 9024963
- 9024966
- 9024967
- 9024964
- 9024965
- 9024969
- 9024970
- 9024968
- 9024971
- 9051455
- 9051456
last_wake: 2026-12-15 06:24:11
next_id: 7
backend: null
model: null
effort: null
timeout_minutes: 60
---
# Does the sparse-attention long-document advantage hold at 32k, 64k, and 128k on ArXiv and PG-19? (clean 125M and 350M checkpoints)

Frontmatter fields: `status` active|paused|done. `wake` now|on_jobs (the loop runs this
direction on the next tick when `now`, otherwise only when a listed job finishes).
`jobs` = ids currently in flight; finished ids move to `jobs_archived` (never delete ids,
they feed the GPU-hour accounting). `budget_gpu_hours` is a hard stop.

## Goal
All existing long-document LM evaluations stop at 16k tokens (`data/arxiv_long/arxiv_long.bin` and
`data/pg19_long/pg19_long.bin` are truncated to `doc_len=16385`). At 16k on clean `125m_fw25_rng`, both sparse maps
are still improving or flat while softmax degrades (`ArXiv 2k -> 16k`: `softmax_xs` 3.951 -> 4.269, `asentmax_zi_xs`
3.901 -> 3.604, `wstieltjes_q3_d2_xs` 3.899 -> 3.652, `aswstieltjes_q3_d2_zi_xs` 3.922 -> 3.619).
This direction extends validation to **32k, 64k, and 128k** (no training — read-only evaluation of existing clean
`125m_fw25_rng` checkpoints, plus `350m_fw25_rng` once `lm350m-qdf e012` finishes) to answer:
1. Do windowed Stieltjes and ASEntmax stay flat/improving at **32k, 64k, and 128k**, or does support growth eventually
   cause a turnover?
2. Does the ranking between `wstieltjes_q3_d2_xs`, `aswstieltjes_q3_d2_zi_xs`, and `asentmax_zi_xs` change past 16k
   (especially where adaptive `log(n)` scaling keeps growing)?
3. Does `stieltjes_num_iter=15` remain converged at 32k–128k, or do longer contexts require `num_iter=30`?

## Theory
- **Why >16k discriminates:** At 16k (`attn-viz` e007), NoPE support on `wstieltjes_q3_d2_xs` grew 1.78× from 2k to 16k
  (to 45.1 keys) while `asentmax_zi_xs` grew 2.22× (to 114.8 keys) and `softmax_xs` dispersed to 5,610 effective keys
  (`k90`). Extrapolating to 64k–128k (32×–64× train length `T=2048`):
  - Softmax dispersion ($\propto \log n$ entropy growth) should continue worsening monotonically.
  - Fixed-window Stieltjes (`d=2`) has a constant logit gap threshold, so noise keys entering the window grow slowly
    with $n$ ($\sqrt{\log n}$ logit max drift, proposal §"Adaptive scaling is still required"): at 64k–128k this could
    either stay harmless or begin eroding the gap relative to `aswstieltjes_q3_d2_zi_xs` and `asentmax_zi_xs`.
- **Strongest counter-argument:** Both ArXiv LaTeX papers ≥64k (often long appendices/tables) and PG-19 books ≥64k–128k
  may shift topic/style over long spans, so late-position loss could plateau or rise for *all* models due to topic drift
  rather than attention failure; evaluating matched documents across all lengths `2k -> 64k` (and `2k -> 128k`) plus
  position-bucket curves separates topic drift from attention collapse.

## Hypothesis backlog
1. **e001, build >16k eval sets + fix two OOM traps + solver-residual & throughput probe (~1.5 GPU-h).**
   - **Data build** (run on Ascend login node or prep job; store `.bin` files under `$SCRATCH/nanogpt_data/long_eval/`,
     never commit `.bin` files to git; commit only `data/long_eval/prepare_*.py` and `README.txt` with exact doc counts):
     - `pg19_64k.bin` (target 64 docs × `65537` tokens, `skip_tokens=2048`, from `emozilla/pg19` test split + val split
       if needed) and `pg19_128k.bin` (all available books ≥`131073 + 2048` tokens, target ≥32 docs).
     - `arxiv_64k.bin` (scan `ArmelR/the-pile-splitted` ArXiv test shards `0-95` for up to 128 docs ≥`65537` tokens);
       also record exact count ≥`131073` tokens and build `arxiv_128k.bin` if ≥32 docs exist.
   - **Mandatory OOM fixes before any >16k run:**
     1. **Softmax + NAPE $O(T)$ memory path:** `model.py:251` currently materializes `(1, H, T, T)` bf16 `nape_bias`
        (25.8 GB at 32k, 103 GB at 64k -> OOM). Add an $O(T)$-memory inference path for `pos_emb=='nape'` + `attn_type=='softmax'`
        using `torch.nn.attention.flex_attention` (ALiBi `score_mod` + causal `BlockMask`) or a fused Triton softmax-ALiBi
        kernel, triggered automatically at `T > 16384` (or via flag). Verify max abs diff < `2e-3` and val loss diff < `1e-4`
        vs the existing `nape_bias` SDPA path at `T=2048` and `T=16384`.
     2. **Chunked `lm_head` + CE in `eval_lengths.py`:** `eval_lengths.py:92` materializes `(1, T, 50304)` fp32 logits
        (12.9 GB at 64k, 25.8 GB at 128k). Add `--logits_chunk=4096` (default 4096) to project `lm_head` and compute CE
        in chunks along `T` (<1 GB peak), and ensure `--stats_lengths=` disables eager `T×T` stats above 16k.
     3. **Read-only eval support for `ssmax_xs` and `adatemp_xs`:** port the `attn_scale in ('ssmax', 'adatemp')`
        forward branches (used by the clean `125m_fw25_rng` checkpoints from `lm350m-qdf e009/e010`) into `model.py`
        with unit tests verifying they load and match existing `arxiv.json` at 2k–16k to < `1e-3`.
   - **Tier-2 `debug-nextgen` probe (4 docs at 32k/64k/128k on `softmax_xs`, `asentmax_zi_xs`, `wstieltjes_q3_d2_xs`):**
     measure peak VRAM (must fit A100-40GB `nextgen`), exact tok/s per length, and `stieltjes_solver_residual` at
     `32k, 64k, 128k` for `num_iter=15` vs `num_iter=30`.
   - **Prediction:** all 3 maps run through 64k and 128k on 40 GB A100 with < 30 GB peak VRAM (85%); softmax+NAPE $O(T)$
     path matches SDPA within `1e-4` nats at 16k (95%); `num_iter=15` max solver residual stays `< 1e-3` at 64k (70%) and
     `< 5e-3` at 128k (60%); PG-19 yields >= 50 docs at 64k and >= 25 docs at 128k (85%); ArXiv yields >= 64 docs at 64k (80%).
2. **e002, full 125M >16k evaluation (~5–8 GPU-h).**
   - Evaluate all 6 clean `125m_fw25_rng` checkpoints (`softmax_xs`, `asentmax_zi_xs`, `wstieltjes_q3_d2_xs`,
     `aswstieltjes_q3_d2_zi_xs`, `ssmax_xs`, `adatemp_xs`, all `lr=1.2e-3`, seed `1337`):
     - `arxiv_64k.bin` at `L = 2048, 4096, 8192, 16384, 32768, 65536` (`arxiv_64k.json`)
     - `pg19_64k.bin` at `L = 2048, 4096, 8192, 16384, 32768, 65536` (`pg19_64k.json`)
     - `pg19_128k.bin` at `L = 16384, 32768, 65536, 131072` (`pg19_128k.json`), plus `arxiv_128k.bin` if ≥32 docs exist.
     - If e001 showed `num_iter=15` residual > `1e-3` at 64k/128k, also run `num_iter_override=30` on `wstieltjes_q3_d2_xs`.
   - **Prediction:**
     - `softmax_xs` degrades monotonically from 16k -> 32k -> 64k -> 128k on both ArXiv (+0.3–1.0 nats at 64k vs 16k)
       and PG-19 (+0.2–0.8 nats at 128k vs 16k) (85%).
     - `wstieltjes_q3_d2_xs`, `aswstieltjes_q3_d2_zi_xs`, and `asentmax_zi_xs` stay within ±0.08 nats of their 16k loss
       at 64k on both datasets, beating `softmax_xs` by >= 0.7 nats on ArXiv 64k and >= 0.25 nats on PG-19 64k (75%).
     - `aswstieltjes_q3_d2_zi_xs` and `asentmax_zi_xs` (adaptive `log(n)` scale) gain >= 0.02 nats on fixed `wstieltjes_q3_d2_xs`
       between 16k and 64k/128k as context grows (55%).
     - `ssmax_xs` stays better than `softmax_xs` at 64k but remains >= 0.30 nats worse than all 3 sparse maps on ArXiv 64k (80%).
3. **e003, 350M >16k evaluation (gated on `lm350m-qdf e012` `TRAIN_DONE`, ~8–12 GPU-h).**
   - Check `$LM_RESULTS/350m_fw25_rng/<row>/lr<lr>/TRAIN_DONE` for the 5 clean 350M checkpoints (`softmax_xs` 6e-4/1.2e-3,
     `wstieltjes_q3_d2_xs` 6e-4/1.2e-3, `asentmax_zi_xs` 6e-4). If all 5 are ready, run the exact e002 64k/128k suite on
     them; if `lm350m-qdf e012` is still running when e002 finishes, finalize e002 + figures and pause with a log note
     to resume once `e012` completes.
   - **Prediction:** at 350M, both sparse rows retain >= 0.50 nat advantage over `softmax_xs` at ArXiv 64k and >= 0.15 nat
     advantage at PG-19 64k/128k (75%).

## Constraints
- **Files the agent may change:** `model.py` (only: $O(T)$-memory softmax+NAPE inference path + read-only `ssmax`/`adatemp`
  eval support), `eval_lengths.py` (chunked `lm_head`/CE), `data/long_eval/prepare_*.py`, `tests/`, new `osc/eval_long_*.sbatch`,
  `research/`.
- **Files it may not change:** `train.py`, `stieltjes/*`, `config/*`, `osc/env.sh`, `osc/rows.sh`, `osc/run_lm.sh`,
  existing `data/arxiv_long/arxiv_long.bin` and `data/pg19_long/pg19_long.bin`.
- **Checkpoints are strictly read-only.** Write outputs to `$LM_RESULTS/<tag>/<row>/lr<lr>/{arxiv_64k,pg19_64k,pg19_128k}.json`
  and copy the JSONs into `results/lm1012/<tag>/<row>/lr<lr>/` on this branch.
- **Per-experiment ceiling:** 12 GPU-h per batch; single jobs on `debug-nextgen` (probes) or `nextgen` (≤3 h walltime, `--exclude=a0339`).
- **Deliverables:** tables of all checkpoints × {2k, 4k, 8k, 16k, 32k, 64k, 128k} on ArXiv and PG-19; PNGs
  `figures/arxiv_to_64k.png`, `figures/pg19_to_128k.png`, and `figures/bucket_loss_64k.png` (per-position bucket curves
  at 64k/128k separating early vs tail positions).

## Log
- 2026-11-29 16:52  brief created (--dormant) on stieltjes_lm@07b9a28; waiting for `research-loop wake eval-long-64k`.
- 2026-11-29 17:12  e001 submitted (job 8809342 on debug-nextgen at 2ebf1d8): built & uploaded pg19_64k (64 docs), pg19_128k (29 docs), arxiv_64k (128 docs), arxiv_128k (128 docs); added O(T) Triton softmax+NAPE, chunked lm_head/CE, and ssmax/adatemp eval support; CPU tests/smoke passed (desktop GPU refused exit 75).
- 2026-11-29 19:45  e001 (8809342) failed at 0.07 h due to test-only missing bf16 autocast in tests/test_long_eval.py (all 36 test_attn_paths.py CUDA tests and all 9 fp32 Triton softmax+NAPE tests passed, max_abs <= 8.79e-7); fixed test autocast + wrote probe JSON before verify assert and submitted e002 (job 8811525 on debug-nextgen at da49e94).
- 2026-11-29 21:34  e002 (8811525, 0.50 h) finished all unit tests (36/36 + all long-eval), arxiv.json verify (ssmax/adatemp 0.00 diff, Triton softmax 7.59e-7 at 2k / 1.61e-4 at 16k from bf16 nape_bias rounding — tripped post-write 1e-4 assert after saving eval_long_probe_e002.json), 32k/64k/128k VRAM/throughput probe (5.80 GB peak at 128k across all maps), and Stieltjes solver residual (it15 == it30 to 7+ digits, |loss15-loss30| < 9e-5 through 128k); submitted e003 full 6-checkpoint 125M suite (9 nextgen jobs 8812133..8812141 at bf6d9f3, est. 9.21 GPU-h, arxiv_128k max_docs=64).
- 2026-11-29 23:28  e003 done (9/9 nextgen jobs 8812133..8812141 exit 0:0, 8.93 GPU-h vs 9.21 est; total 9.51/25 GPU-h); pulled all 24 JSONs and generated arxiv_to_64k.png, pg19_to_128k.png, bucket_loss_64k.png. Key 125M results: adaptive sparse maps stay flat through 64k/128k (ArXiv 64k vs softmax 4.748: asentmax 3.850 [-0.898], aswstieltjes 3.905 [-0.842], wstieltjes 3.981 [-0.766], ssmax 4.361 [-0.386], adatemp 4.715 [-0.033]; ArXiv 128k vs softmax 4.323: asentmax 3.564 [-0.759], aswstieltjes 3.631 [-0.691], wstieltjes 3.768 [-0.554]; PG-19 128k vs softmax 3.916: asentmax 3.762 [-0.154], aswstieltjes 3.790 [-0.127], wstieltjes 3.880 [-0.036] turning over and crossing softmax in final 104k–128k buckets); AS-wStieltjes recovers 67–77% of the 128k gap to ASEntmax at 3.1× speed. PAUSED per pre-committed backlog gate: checked ascend 350m_fw25_rng/*/*/TRAIN_DONE (none ready; lm350m-qdf e012 still running segments 2–11); resume for e004 (15.49 GPU-h reserved) once lm350m-qdf e012 completes.
2026-12-12 23:57  user decision: Proceed with e004: lm350m-qdf e012 is complete (5 clean checkpoints in 350m_fw25_rng: softmax_xs/{lr6e-4,lr1.2e-3}, wstieltjes_q3_d2_xs/{lr6e-4,lr1.2e-3}, asentmax_zi_xs/lr6e-4). Run a brief 350M VRAM/throughput probe at 64k/128k if needed, then run the e003 64k/128k suite (arxiv_64k, pg19_64k, arxiv_128k max_docs=64, pg19_128k) on all 5 clean 350M checkpoints inside the remaining 15.49 GPU-h budget (do not wait for new lm350m-qdf runs). Write predictions before submitting, sync JSONs to results/lm1012/350m_fw25_rng/, generate 350M 64k/128k PNGs, and pause when scored.
- 2026-12-13 00:18  e004 submitted (job 9023690 on Tier-2 debug-nextgen at 832e47d, est. 0.35-0.55 GPU-h): verified all 5 clean 350m_fw25_rng checkpoints exist (iter=4771, val-train <= 0.051) and base drift on stieltjes_lm is orthogonal (RoPE/LeRoPE only); probing 350M 2k-128k throughput, peak VRAM, 16k Triton parity, and wstieltjes lr6e-4/lr1.2e-3 solver convergence (it15 vs it30) so e005 fits strictly inside remaining 15.49 GPU-h budget.
- 2026-12-13 01:46  e004 (9023690, 0.37 h) exited 1:0 on a 1-line post-processing dict-mutation bug after 100% of GPU measurements completed and printed: 350M softmax Triton parity 2.44e-5 at 16k (8.9x faster than SDPA, 7.79 vs 19.31 GB), max VRAM 10.98 GB at 128k across all 3 families, wstieltjes it15 vs it30 converged (|dloss|=7.6e-5 on lr6e-4, 2.4e-4 on lr1.2e-3 — proving lr1.2e-3 degradation is genuine), and measured throughput projected 16.42 GPU-h at arxiv_128k=64d (over remaining 15.13 h) vs 11.74-12.78 GPU-h at arxiv_128k=32d. Submitted e005 full 5-checkpoint 350M suite (10 nextgen jobs 9024962..9024971 at 644f3bd, arxiv_128k=32d, SOFTMAX_STREAMING_THRESHOLD=4096, est. 11.7-12.8 GPU-h).
- 2026-12-13 02:22  e005 partial wake: 3/10 jobs COMPLETED exit 0:0 (9024962 sm6 0.45 h, 9024963 sm12 0.44 h, 9024966 ws12_a 0.57 h; 1.46 GPU-h); synced & verified 10 JSONs under results/lm1012/350m_fw25_rng/ (ArXiv 64k: sm6 4.4623, sm12 4.6378, ws12 4.5883; PG-19 64k: sm6 3.7548, sm12 3.7919, ws12 3.9827; ArXiv/PG-19 128k: sm6 3.7920/3.7556, sm12 3.9498/3.8067); 7/10 jobs (9024964, 9024965, 9024967..9024971) still RUNNING on schedule; waiting on_jobs.
- 2026-12-13 02:45  e005 partial wake: 4/10 jobs COMPLETED exit 0:0 (9024967 ws12_b 0.64 h; 2.11 GPU-h completed); synced & verified pg19_128k.json (3.9913, +0.2358 vs sm6) and arxiv_128k.json (3.9164, +0.1244 vs sm6 / -0.0334 vs sm12) for wstieltjes_q3_d2_xs/lr1.2e-3 (12/20 JSONs synced); 6/10 jobs (9024964, 9024965, 9024968..9024971) still RUNNING on their final lengths with >=45 min margin; waiting on_jobs.
- 2026-12-13 03:03  e005 partial wake: 7/10 jobs COMPLETED exit 0:0 (9024964 ws6_a 1.01 h, 9024965 ws6_b 1.18 h, 9024969 ae_p64 1.07 h; 5.36 GPU-h completed); synced & verified 5 JSONs (17/20 synced): wstieltjes_q3_d2_xs/lr6e-4 ArXiv 64k=4.2277 (-0.2346 vs sm6), ArXiv 128k=3.6124 (-0.1797), PG-19 64k=3.7224 (-0.0324), PG-19 128k=3.7412 (-0.0144); asentmax_zi_xs/lr6e-4 PG-19 64k=3.7308 (-0.0240 vs sm6, +0.0084 behind ws6 after 32k->64k jump); 3/10 asentmax jobs (9024968, 9024970, 9024971) still RUNNING on final lengths with ~50 min margin; waiting on_jobs.
- 2026-12-13 03:42  e005 partial wake: 8/10 jobs COMPLETED exit 0:0 (9024970 ae_p128 1.90 h vs 1.90 h est.; 7.26 GPU-h completed); synced & verified pg19_128k.json for asentmax_zi_xs/lr6e-4 (18/20 synced; all 5 checkpoints complete on PG-19 64k & 128k): PG-19 128k=3.7613 (+0.0057 worse than softmax_xs/lr6e-4 3.7556, +0.0201 worse than wstieltjes_q3_d2_xs/lr6e-4 3.7412; 16k->128k drift +0.1304 vs ws6 +0.0938 vs sm6 +0.0784, b15=3.813 vs sm6 3.774), inverting 125M PG-19 128k ordering; 2/10 asentmax ArXiv jobs (9024968, 9024971) still RUNNING on final lengths (~10-20 min left, ~65 min margin); waiting on_jobs.
- 2026-12-13 04:05  e005 done (10/10 nextgen jobs 9024962..9024971 exit 0:0, 11.50 GPU-h vs 11.7-12.8 est; total 21.37/25.00 GPU-h): finished final 2 asentmax ArXiv jobs (9024968 ae_a64 2.14 h, 9024971 ae_a128 2.10 h), synced all 20/20 verified JSONs under results/lm1012/350m_fw25_rng/, and generated 350M PNGs (arxiv_to_64k_350m.png, pg19_to_128k_350m.png, bucket_loss_64k_350m.png, scale_125m_vs_350m.png). Key 350M results (lr6e-4 vs softmax_xs/lr6e-4): ArXiv 64k (4.4623) asentmax 4.1047 (-0.3576), wstieltjes 4.2277 (-0.2346); ArXiv 128k (3.7920) asentmax 3.5494 (-0.2426), wstieltjes 3.6124 (-0.1797); PG-19 64k (3.7548) wstieltjes 3.7224 (-0.0324), asentmax 3.7308 (-0.0240); PG-19 128k (3.7556) wstieltjes 3.7412 (-0.0144), asentmax 3.7613 (+0.0057). Surprise: between 16k and 64k/128k at 350M, asentmax drifts steeper than fixed wstieltjes on 4/4 cohorts (inverting 125M), while wstieltjes runs 3.3x-3.7x faster and finishes #1 on PG-19 64k/128k. PAUSED per 2026-12-12 user decision (backlog complete, 3.63 GPU-h remaining).
2026-12-14 17:04  user decision: Evaluate the new 350M winner from lm350m-qdf e014: 350m_fw25_rng/aswstieltjes_q3_d2_zi_xs/lr6e-4 (TRAIN_DONE verified) on the exact e005 64k/128k suite (arxiv_64k 128 docs, pg19_64k 64 docs, arxiv_128k max_docs=32, pg19_128k 29 docs; est ~2.2 GPU-h, fits remaining 3.63 GPU-h budget). Write predictions before submitting, sync the 4 JSONs to results/lm1012/350m_fw25_rng/aswstieltjes_q3_d2_zi_xs/lr6e-4/, update the 350M 64k/128k figures and RESULTS.md with this row alongside e005, and pause when done.
- 2026-12-14 17:26  e006 submitted (2 Tier-3 nextgen jobs 9051455, 9051456 at 6df3fb8, est. 2.15-2.45 GPU-h inside 3.63 GPU-h remaining): verified 350m_fw25_rng/aswstieltjes_q3_d2_zi_xs/lr6e-4 hygiene (TRAIN_DONE, iter=4771, fineweb25B 2.5B tok, 5/5 resumes restored RNG, val-train=0.0498; 16k baselines ArXiv 3.6758, PG-19 3.6367, 16k speed 1.005x-1.031x wstieltjes) and orthogonal stieltjes_lm drift (pe-rope-lerope, smollm3-stieltjes); Tier-1 desktop GPU smoke of osc/eval_long_suite.sbatch passed (fresh + skip); running exact e005 64k/128k suite (arxiv_64k 128d, pg19_64k 64d, pg19_128k 29d, arxiv_128k 32d); waiting on_jobs.
- 2026-12-15 06:24  e006 done (2/2 nextgen jobs 9051455 1.04 h, 9051456 1.19 h, exit 0:0, 2.23 GPU-h vs 2.15-2.45 est; total 23.61/25.00 GPU-h, 1.39 GPU-h remaining): synced all 4 verified JSONs to results/lm1012/350m_fw25_rng/aswstieltjes_q3_d2_zi_xs/lr6e-4/, updated all 4 350M PNGs (arxiv_to_64k_350m.png, pg19_to_128k_350m.png, bucket_loss_64k_350m.png, scale_125m_vs_350m.png) and RESULTS.md; 6/6 predictions hit. Key 350M results: aswstieltjes_q3_d2_zi_xs/lr6e-4 sweeps #1 on all 4 cohorts with the flattest 16k->64k/128k drift of any 350M model at 3.0x-3.65x asentmax speed (ArXiv 64k 3.9785 [-0.4838 vs sm6, -0.1262 vs ae6, -0.2492 vs ws6, d16->64 +0.0518]; ArXiv 128k 3.4127 [-0.3793 vs sm6, -0.1367 vs ae6, -0.1997 vs ws6, d16->128 +0.0996]; PG-19 64k 3.6735 [-0.0814 vs sm6, -0.0574 vs ae6, -0.0489 vs ws6, d16->64 +0.0273]; PG-19 128k 3.6872 [-0.0684 vs sm6, -0.0741 vs ae6, -0.0540 vs ws6, d16->128 +0.0682]; wins 15/16 buckets on both 64k suites and 16/16 on both 128k suites), ruling out universal attn_scale='as' over-sharpening and flipping the 125M asentmax > aswstieltjes ordering at 350M. PAUSED per 2026-12-14 user decision.
