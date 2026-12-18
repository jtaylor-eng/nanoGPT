---
slug: lm350m-chinchilla-dclm
title: Does windowed Stieltjes + QK-Norm beat Softmax, SSMax, and ASEntmax at 350M
  / 1 Chinchilla (7.08B DCLM-Edu tokens) on 2k-128k PPL and official RULER?
project: nanogpt
type: direction
cluster: ascend
status: active
wake: on_jobs
budget_gpu_hours: 1200
spent_gpu_hours: 197.97
max_jobs_in_flight: 20
jobs:
- 9120091
- 9120092
- 9120093
- 9120094
- 9157006
- 9157007
- 9157008
- 9157009
- 9157010
- 9157011
- 9157012
- 9157013
- 9132652
- 9132653
- 9132654
- 9164032
- 9164033
- 9164034
- 9164035
- 9164036
jobs_archived:
- 9119347
- 9119348
- 9120085
- 9132647
- 9120086
- 9132648
- 9120087
- 9132649
- 9120088
- 9132650
- 9120089
- 9132651
- 9120090
last_wake: 2026-12-18 12:06:00
next_id: 4
backend: agy
model: null
effort: null
---
# Does windowed Stieltjes + QK-Norm beat Softmax, SSMax, and ASEntmax at 350M / 1 Chinchilla (7.08B DCLM-Edu tokens) on 2k-128k PPL and official RULER?

## Goal
Produce a clean, publication-grade 1-Chinchilla (`7.08B` unique tokens = `13,500` steps × `524,288` tok/step) 350M (`24L × 16H × 1024`, `353.6M` params, `T=2048`, NAPE exponential slopes) benchmark on **DCLM-Edu** (`HuggingFaceTB/dclm-edu`, matching arXiv 2506.16640's exact 7B-token corpus) covering both **with and without per-head QK-Norm**, plus **3-seed variance** on the 3 primary QK-Norm models (`softmax_xs_qkn`, `wstieltjes_q3_d2_xs_qkn`, `asentmax_zi_xs_qkn`), and evaluate every checkpoint on:
1. In-length & long-context PPL: `FineWeb/DCLM val@2048`, `ArXiv 2k..128k`, `PG-19 2k..128k`, and NoPE head collapse (`< 1.5` keys).
2. Short-context downstream: `LAMBADA` (acc + PPL) and `HellaSwag` (`eval_downstream.py`).
3. Official RULER retrieval (`eval_ruler.py`, KV-cached): **S-NIAH-1** (noise) and **S-NIAH-2** (Paul Graham essays) at `1k, 2k, 4k, 8k, 16k` (`n=200/length`) for a direct apples-to-apples comparison against arXiv 2506.16640 Table 4 (`420M LLaMA-3, 7B DCLM-Edu`).

## Theory & Prior Evidence (base commit `stieltjes_lm@090aa3f`)
- At `350M / 2.5B` FineWeb (`0.35×` Chinchilla), unnormalized 350M sparse models suffered high-LR instability (`asentmax` NaN at `1.2e-3`, `wstieltjes` 54.7% NoPE head collapse at `1.2e-3` and 7.8% at `6e-4`).
- Adding per-head RMSNorm **QK-Norm** (`qk-norm-350m e003`, `lr=1.2e-3`) eliminated 350M NoPE collapse (`0/192`), tied `softmax_xs_qkn` at train length (`3.246` vs `3.241`), ran **faster than softmax** (`21.98` vs `22.76 GPU-h`), set project-best ArXiv 16k (`3.469`, `-0.613` vs `softmax_qkn`), and on the `9115017` official RULER pre-flight jumped from `5/1/2%` to **`94/58/46/43%` (S-NIAH-1)** and **`95/56/36/21%` (S-NIAH-2)** — already beating arXiv 2506.16640's 7B DCLM-Edu `ASEntmax` at 8k S-NIAH-2 (`36%` vs `25.4%`) on `2.5B` raw FineWeb!
- Surprisingly, with QK-Norm, `aswstieltjes_q3_d2_zi_xs_qkn` degraded sharply vs plain `wstieltjes_q3_d2_xs_qkn` on both ArXiv 16k (`3.564` vs `3.469`) and RULER S-NIAH-2 (`7/0/3%` vs `56/36/21%`), likely because `log(pos)^gamma` overfits `L <= 2048` once QK-Norm stabilizes logit scale.
- **Strongest counter-argument / open questions:** (1) We have never run `asentmax_zi_xs_qkn` at 350M — with QK-Norm + 7B DCLM-Edu tokens, `asentmax_zi_xs_qkn` may recover the strong RULER numbers of arXiv 2506.16640 Table 4 (`97.4%` S-NIAH-1 @16k, `83.2%` S-NIAH-2 @4k). (2) `ssmax_xs_qkn` has never been tested at 350M with QK-Norm and is a strong cheap baseline (`~64 h`). (3) Unnormalized runs over `13,500` steps may require `lr=3e-4` (matching arXiv 2506.16640 App. G.3) rather than `6e-4` to stay uncollapsed across 2.83× more steps.

## Hypothesis Backlog (15 training runs total + full evals, ~1,100 GPU-h)
1. **`e001` — DCLM-Edu 8B token prep + Tier-2 A100 probe (`~1–2 GPU-h`):**
   - Stream/tokenize ungated `HuggingFaceTB/dclm-edu` (`data/000_00000.parquet`..`000_00999.parquet`, verified ungated on Ascend) into `/fs/scratch/PAS2836/jacktaylor/nanogpt_data/dclm_edu_8B/{train.bin,val.bin}` (`uint16` GPT-2 tiktoken with EOT `50256` doc separators): **`>= 7.5B` train tokens** (so `7.08B` is strictly `< 1.0` epoch) and **`>= 20M` val tokens** from disjoint tail shards (verify exact token counts, file sizes, zero overlap, and valid token IDs `< 50257`). Run tokenization on a CPU batch job (`--cpus-per-task=16` on `nextgen` or login/CPU partition — never block GPU time for CPU tokenization, or run a fast multi-process script on login node if allowed; keep scratch tidy by deleting temp parquet cache after writing `.bin`).
   - Run a 50-step Tier-2 `debug-nextgen` throughput & stability probe at `350M` (`micro_batch=8, accum=4`, `T=2048`) on `dclm_edu_8B` for the 2 previously-unprobed 350M rows (`ssmax_xs_qkn` and `asentmax_zi_xs_qkn` at `lr=1.2e-3`) plus sanity-check `wstieltjes_q3_d2_xs_qkn` (`1.2e-3`) and unnormalized `wstieltjes_q3_d2_xs` (`3e-4` vs `6e-4`). Measure exact `s/iter`, peak VRAM, and projected 13,500-step GPU-h.
   - Prediction: `dclm_edu_8B` builds cleanly (`>= 7.5B` train tok, `>= 20M` val tok); all probed rows fit `< 36 GB` VRAM with `0` NaNs and projected 13.5k-step costs `58–66 h` (softmax/ssmax/stieltjes) and `92–100 h` (asentmax): 85%.
2. **`e002` — Primary 5-row QK-Norm 1-Chinchilla sweep, seed `1337` (`~350 GPU-h` train + `~15 h` eval):**
   - Rows (`RESULTS_TAG=350m_dclm_chinchilla`, `lr=1.2e-3`, `min_lr=1.2e-4`, `warmup_iters=500`, `max_iters=13500`, `lr_decay_iters=13500`, `num_iter=15` for Stieltjes):
     1. `softmax_xs_qkn` (`~64 h`)
     2. `ssmax_xs_qkn` (`~64 h`)
     3. `asentmax_zi_xs_qkn` (`~96 h`)
     4. `wstieltjes_q3_d2_xs_qkn` (`~62 h`)
     5. `aswstieltjes_q3_d2_zi_xs_qkn` (`~64 h`)
   - Chain `4:15:00` `nextgen` segments (`WALL_LIMIT_S=13800`, `--exclude=a0339`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) in ≤12-segment batches (e.g. segs 1–10, then 11–18 for `~64 h` rows and 19–26 for `asentmax_zi_xs_qkn`), auditing every resume for `restored RNG state`, `train_tokens=7077888000`, `val - train <= 0.08`, zero NaN.
   - Run full eval suite on all 5 completed checkpoints: `ArXiv/PG-19 2k..128k`, `LAMBADA` + `HellaSwag`, and official RULER `S-NIAH-1` + `S-NIAH-2` (`1k,2k,4k,8k,16k`, `n=200`, `PaulGrahamEssays.json`).
   - Prediction: `wstieltjes_q3_d2_xs_qkn` ties `softmax_xs_qkn` within `±0.015` nats on `val@2048` & `LAMBADA`, runs `<=` softmax GPU-h (`1.5×` faster than `asentmax_zi_xs_qkn`), beats `softmax_xs_qkn` & `ssmax_xs_qkn` on ArXiv 16k/64k/128k, and achieves `>= 75%` on S-NIAH-1 @16k and `>= 65%` @4k / `>= 45%` @8k on S-NIAH-2 (beating `aswstieltjes_q3_d2_zi_xs_qkn` and `softmax_xs_qkn` by `>= +30 pt`): 75%.
3. **`e003` — Unnormalized 4-row 1-Chinchilla comparison, seed `1337` (`~275 GPU-h` train + `~12 h` eval):**
   - Rows (`RESULTS_TAG=350m_dclm_chinchilla`, `max_iters=13500`, `lr_decay_iters=13500`, `warmup_iters=1350` matching arXiv 2506.16640 10% warmup, `lr=3e-4`, `min_lr=3e-5` — matching arXiv 2506.16640 App. G.3 so unnormalized sparse rows stay uncollapsed across 13.5k steps):
     1. `softmax_xs` (`~62 h`)
     2. `asentmax_zi_xs` (`~96 h`)
     3. `wstieltjes_q3_d2_xs` (`~58 h`)
     4. `aswstieltjes_q3_d2_zi_xs` (`~59 h`)
   - Note: `e003` may be overlapped with `e002`'s tail if `max_jobs_in_flight` allows, or run right after `e002`. Run the identical full eval suite (`2k..128k` PPL, `LAMBADA`/`HellaSwag`, RULER `S-NIAH-1/2` `n=200`).
   - Prediction: QK-Norm at `1.2e-3` beats unnormalized `3e-4` on `val@2048` (`-0.03..-0.08` nats), LAMBADA (`+2..5 pt`), ArXiv 16k (`-0.15..-0.35` nats), and RULER S-NIAH-2 (`>= +15 pt` @4k–8k) across all attention maps; within unnormalized `3e-4`, `wstieltjes` and `aswstieltjes` avoid collapse (`< 5%`) and beat `softmax_xs` strongly: 75%.
4. **`e004` — 3-seed replication on the 3 primary QK-Norm rows (`~445 GPU-h` train + `~18 h` eval):**
   - Run seeds `1` and `2` (`_s1`, `_s2`; `seed=1`, `seed=2`, identical `lr=1.2e-3`, `13,500` steps on `dclm_edu_8B`) for:
     1. `softmax_xs_qkn` (`2 × 64 h = 128 h`)
     2. `wstieltjes_q3_d2_xs_qkn` (`2 × 62 h = 124 h`)
     3. `asentmax_zi_xs_qkn` (`2 × 96 h = 192 h`)
   - Note: if `e002` reveals `ssmax_xs_qkn` or `aswstieltjes_q3_d2_zi_xs_qkn` unexpectedly beats `asentmax_zi_xs_qkn` or `wstieltjes_q3_d2_xs_qkn` on BOTH ArXiv 16k and RULER S-NIAH-2, pause and ask the user before spending `e004`'s `~445 GPU-h`.
   - Run the identical full eval suite on all 6 seed checkpoints, sync all JSONs (never checkpoints) into `results/lm1012/350m_dclm_chinchilla/`, regenerate `RESULTS.md`, and generate paper-ready PNGs (`figures/chinchilla_350m_ppl_vs_length.png`, `figures/chinchilla_350m_ruler_vs_length.png` with 3-seed error bars & arXiv 2506.16640 Table 4 overlay, and `figures/chinchilla_350m_pareto.png`).

## Constraints
- **Files the agent may change:** `config/lm_stieltjes_350m_chinchilla.py` (new), `data/dclm_edu/` (new prep script), `osc/submit_chinchilla_*.sh`, `osc/probe_chinchilla.sbatch`, `osc/eval_*.sbatch` (additive only), `research/directions/lm350m-chinchilla-dclm.md`, `research/experiments/lm350m-chinchilla-dclm/*`, `results/lm1012/350m_dclm_chinchilla/**/*.json`. Do **not** alter core attention math in `model.py`, `stieltjes/triton_stieltjes.py`, or `train.py` unless a verified bug blocks execution (and if so, add/run unit tests first).
- **Fixed protocol:**
  - Model: `24L × 16H × 1024` (`353.6M` params), `T=2048`, `bias=False`, `dropout=0.0`, `pos_emb='nape'`, `nape_slope_type='exp'`, `batch_size=8`, `gradient_accumulation_steps=32` (`524,288` tok/step), `max_iters=13500` (`7.078B` tokens = `1.00×` Chinchilla), `final_eval_iters=200`, `stieltjes_num_iter=15`.
  - Data: `/fs/scratch/PAS2836/jacktaylor/nanogpt_data/dclm_edu_8B` (`>= 7.5B` unique train tokens, `MIN_TRAIN_TOKENS=7050000000`, `HF_HUB_OFFLINE=1` on compute nodes).
  - Eval: identical `n_seqs` / token counts across every row; `eval_lengths.py` (`ArXiv`/`PG-19` `512..16384` + `32k..128k` via `--logits_chunk=4096 --softmax_streaming_threshold=16384`), `eval_downstream.py` (`lambada_openai,hellaswag` in `$SCRATCH/venvs/nanogpt-eval`), `eval_ruler.py` (`s_niah_1,s_niah_2`, `1024,2048,4096,8192,16384`, `n_per_length=200`, `$SCRATCH/nanogpt_data/ruler/PaulGrahamEssays.json`, verify `gen_check == 10/10`).
  - Segment hygiene: `nextgen` `4:15:00` (`WALL_LIMIT_S=13800`, `--exclude=a0339`), immutable remote checkout `.sha/<sha>` per submission, 4-point audit (`DATA_SRC` + `train_tokens`, `restored RNG state` on every resume, `val - train <= 0.08`, equal eval counts). Cancel spare no-op segments once `TRAIN_DONE` is written.
  - Checkpoint selection: validation-only (`val@2048`), never select by test/RULER score.
- **Per-experiment ceiling:** `480 GPU-h` per batch (`budget_gpu_hours: 1200` total hard stop). Note: `eval_ruler.py` on `asentmax` with `n_iter=20` takes `~40 min` at `n=200` (`2k..16k`), so use `--time=1:30:00` on `nextgen` (or split `s_niah_1` and `s_niah_2` onto `debug-nextgen` `00:55:00`) to avoid any timeout!

## Log
- 2026-12-16 19:55  brief created on `stieltjes_lm@090aa3f` (user approved a2 DCLM-Edu + b2 hybrid 15-run matrix incl. `ssmax_xs_qkn`); set `status: active`, `wake: now`.
- 2026-12-16 20:10  `e001` submitted at `1fbc971` (`.sha/1fbc971`): prefetched 9 DCLM-Edu shards (26.2 GB) to scratch; submitted `9119347` (CPU-only `dclm_prep`, `debug-nextgen`) -> `afterok` -> `9119348` (Tier-2 A100 50-step probe of 5 rows on `dclm_edu_8B`); set `wake: on_jobs`.
- 2026-12-16 20:42  `9119347` (`dclm_prep`, 0 GPU, `0.36 h`) COMPLETED cleanly: built verified `dclm_edu_8B` (`8,597,071,556` train tok, `30,000,397` val tok, `0` dup IDs, raw parquets cleaned); archived `9119347`; `9119348` (`chinchilla_probe`) still RUNNING, keeping `wake: on_jobs`.
- 2026-12-16 21:08  `9119348` (`chinchilla_probe`, `0.27 GPU-h`) COMPLETED cleanly (`n_fail=0`, all unit tests + 5x 50-step A100 probes PASS, peak VRAM `30.66–34.95 GB`, `ssmax_xs_qkn` `63.43 h`, `wstieltjes_q3_d2_xs_qkn` `63.85 h`, `asentmax_zi_xs_qkn` `95.86 h`); closed `e001` (HIT) and archived `9119348`; submitted `e002` Batch 1 at `e819a40` (`.sha/e819a40`): 5-row QK-Norm 1-Chinchilla sweep (`softmax_xs_qkn`, `ssmax_xs_qkn`, `asentmax_zi_xs_qkn`, `wstieltjes_q3_d2_xs_qkn`, `aswstieltjes_q3_d2_zi_xs_qkn`, `lr=1.2e-3`, `seed=1337`) segs 1–10 (`9120085`..`9120094`, `--array=0-4`, `4:15:00`, `WALL_LIMIT_S=13800`, `~192 GPU-h`); set `wake: on_jobs`.
- 2026-12-17 08:48  `9120085_0` (`chin_e002_s1` `softmax_xs_qkn`, `3.85 h`, `exit=4:0`) hit planned `WALL_LIMIT_S=13800` at `iter 813` (`ckpt.pt` 4.0 GB saved, `e500 gap=+0.0355`); audited all 5 `e002` seg-1 rows (`dclm_edu_8B` `8.597B` tok, `0` NaN, `e500` gaps `-0.0173..+0.0508`, `wstieltjes_q3_d2_xs_qkn` fastest at `16.29 s/step` / `61.1 h` proj; `9120085_1..4` still RUNNING, keeping `9120085` active); submitted overlapping `e003` Batch 1 at `cbe1ad4` (`.sha/cbe1ad4`, Tier-1 GPU wrapper smoke PASS): 4-row unnormalized sweep (`softmax_xs`, `asentmax_zi_xs`, `wstieltjes_q3_d2_xs`, `aswstieltjes_q3_d2_zi_xs`, `lr=3e-4`, `min_lr=3e-5`, `warmup_iters=1350`, `seed=1337`) segs 1–8 (`9132647`..`9132654`, `--array=0-3`, `4:15:00`, `WALL_LIMIT_S=13800`, `~123 GPU-h`, `18/20` jobs in flight); set `wake: on_jobs`.
- 2026-12-17 09:03  `9120085_1` (`ssmax_xs_qkn`, `3.85 h`, `exit=4:0`, `iter 816`) and `9120085_2` (`asentmax_zi_xs_qkn`, `3.85 h`, `exit=4:0`, `iter 542`) hit planned `WALL_LIMIT_S=13800` cleanly (`ckpt.pt` 4.0 GB saved, `0` NaN; `9120085_3..4` still RUNNING at `3.52–3.53 h`, keeping `9120085` active); startup-audited `e003` seg-1 (`9132647_0..3`, all 4 RUNNING cleanly on `dclm_edu_8B`, `warmup_iters=1350` confirmed in `metrics.jsonl`, `num_iter=15` on Stieltjes, `0` NaN); `18/20` jobs in flight, no new submissions, keeping `wake: on_jobs`.
- 2026-12-17 09:24  `9120085` (`chin_e002_s1`, all 5 tasks `19.23 GPU-h`, `exit=4:0`) completed planned `WALL_LIMIT_S=13800` stops cleanly (`wstieltjes_q3_d2_xs_qkn` `iter 840` fastest at `62.1 h` proj, `aswstieltjes_q3_d2_zi_xs_qkn` `iter 815`, all 5 `ckpt.pt` 4.0 GB saved, `DATA_SRC=dclm_edu_8B`, `0` NaN, `e500` gaps `-0.0173..+0.0508`); archived `9120085`; `9120086_0..4` (`chin_e002_s2`) launched cleanly at `09:20` and `9132647_0..3` (`chin_e003_s1`) running cleanly (`iter 70..110`, `0` NaN); `17/20` jobs in flight, no new submissions, keeping `wake: on_jobs`.
- 2026-12-17 12:43  `9132647` (`chin_e003_s1`, all 4 tasks `15.37 GPU-h`, `exit=4:0`) completed planned `WALL_LIMIT_S=13800` stops cleanly (`softmax_xs` `iter 829` / `62.3 h` proj, `asentmax_zi_xs` `iter 545` / `94.6 h` proj, `wstieltjes_q3_d2_xs` `iter 810` / `63.4 h` proj, `aswstieltjes_q3_d2_zi_xs` `iter 778` / `66.1 h` proj; all 4 `ckpt.pt` 4.0 GB saved, `DATA_SRC=dclm_edu_8B`, `warmup_iters=1350`, `0` NaN/errors, `e500` gaps `-0.0131..+0.0336`); archived `9132647`; `9132648_0..3` (`chin_e003_s2`) PENDING (Priority) and `9120086_0..4` (`chin_e002_s2`) RUNNING at `3.34 h` (`iter 1010..1540`, `0` NaN); `16/20` jobs in flight, no new submissions, keeping `wake: on_jobs`.
- 2026-12-17 13:23  `9120086` (`chin_e002_s2`, all 5 tasks `19.26 GPU-h`, `exit=4:0`) completed planned `WALL_LIMIT_S=13800` stops cleanly (`softmax_xs_qkn` `iter 1633` `e1500 val=3.4914`, `ssmax_xs_qkn` `iter 1637` `e1500 val=3.4943`, `asentmax_zi_xs_qkn` `iter 1087` `e1000 val=3.6725`, `wstieltjes_q3_d2_xs_qkn` `iter 1657` `e1500 val=3.4958`, `aswstieltjes_q3_d2_zi_xs_qkn` `iter 1604` `e1500 val=3.5577`; all 5 logged `restored RNG state`, `DATA_SRC=dclm_edu_8B`, `ckpt.pt` 4.0 GB saved, `0` NaN/errors, latest eval gaps `-0.0021..+0.0754 <= 0.08`); archived `9120086`; `9120087_0..4` (`chin_e002_s3`) and `9132648_0..3` (`chin_e003_s2`) PENDING (Priority); `15/20` jobs in flight, no new submissions, keeping `wake: on_jobs`.
- 2026-12-17 22:05  `9132648_0` (`chin_e003_s2` `softmax_xs`, `3.84 h`, `exit=4:0`) completed planned `WALL_LIMIT_S=13800` stop cleanly (`restored RNG state from checkpoint at iter 829` -> `iter 1672`, `ckpt.pt` 4.0 GB saved, `DATA_SRC=dclm_edu_8B`, `0` NaN, `e1500 val=3.8352 gap=+0.0485 <= 0.08`, `~61.3 h` proj); `9132648_1..3` still RUNNING (`3.69–3.78 h`, `iter 1070..1600`, `0` NaN, `wstieltjes_q3_d2_xs` `e1500 val=3.8351`, keeping `9132648` active until all 4 tasks exit) and `9120087_0..4` (`chin_e002_s3`) RUNNING (`3.43–3.61 h`, `iter 1580..2400`, `0` NaN, `wstieltjes_q3_d2_xs_qkn` `e2000 val=3.3829` vs `softmax_xs_qkn` `3.3794`); `15/20` jobs in flight, no new submissions, keeping `wake: on_jobs`.
- 2026-12-17 22:25  `9132648` (`chin_e003_s2`, all 4 tasks `15.38 GPU-h`, `exit=4:0`) completed planned `WALL_LIMIT_S=13800` stops cleanly (`softmax_xs` `iter 1672` `e1500 va=3.8352`, `asentmax_zi_xs` `iter 1090` `e1000 va=4.2133`, `wstieltjes_q3_d2_xs` `iter 1636` `e1500 va=3.8351`, `aswstieltjes_q3_d2_zi_xs` `iter 1575` `e1500 va=3.8942`; all 4 logged `restored RNG state`, `DATA_SRC=dclm_edu_8B`, `ckpt.pt` 4.0 GB saved, `0` NaN, latest eval gaps `+0.0334..+0.0675 <= 0.08`); archived `9132648` (`9132649` PENDING); `9120087_0..2` (`chin_e002_s3`, `11.54 GPU-h`, `exit=4:0`) also completed cleanly (`softmax_xs_qkn` `iter 2451`, `ssmax_xs_qkn` `iter 2462`, `asentmax_zi_xs_qkn` `iter 1630`, all 3 logged `restored RNG state`, `0` NaN; verified `e2000` `va - running_train[1950..2050] = +0.034/+0.032 <= 0.08` on `softmax`/`wstieltjes`); `9120087_3..4` still RUNNING at `3.77 h` (`iter 2380..2440`, keeping `9120087` active); `14/20` jobs in flight, no new submissions, keeping `wake: on_jobs`.
- 2026-12-17 22:45  `9120087` (`chin_e002_s3`, all 5 tasks `19.23 GPU-h`, `exit=4:0`) completed planned `WALL_LIMIT_S=13800` stops cleanly (`wstieltjes_q3_d2_xs_qkn` `iter 2466` `e2000 va=3.3829` vs `softmax_xs_qkn` `iter 2451` `va=3.3794`, `ssmax_xs_qkn` `iter 2462` `va=3.4189`, `aswstieltjes_q3_d2_zi_xs_qkn` `iter 2406` `va=3.3679`, `asentmax_zi_xs_qkn` `iter 1630` `e1500 va=3.5477`; all 5 logged `restored RNG state`, `DATA_SRC=dclm_edu_8B` `8.597B` tok, `ckpt.pt` 4.0 GB saved, `0` NaN/errors, `va - running_train <= 0.08`); archived `9120087`; `9120088_0..4` (`chin_e002_s4`) and `9132649_0..3` (`chin_e003_s3`) PENDING (Priority); `13/20` jobs in flight, no new submissions, keeping `wake: on_jobs`.
- 2026-12-18 03:03  `9132649_0..1` (`chin_e003_s3`, `7.69 GPU-h`, `exit=4:0`) completed planned `WALL_LIMIT_S=13800` stops cleanly (`softmax_xs` `restored RNG state` at `iter 1672` -> `iter 2509`, `e2500 va=3.5241 gap=+0.0286 <= 0.08`, `~61.6 h` proj; `asentmax_zi_xs` `restored RNG state` at `iter 1090` -> `iter 1637`, `e1500 va=3.8749 gap=+0.0652 <= 0.08`, `~94.2 h` proj; both `commit=cbe1ad4`, `DATA_SRC=dclm_edu_8B` `8.597B` tok, `ckpt.pt` 4.0 GB saved, `0` NaN); `9132649_2..3` (`wstieltjes_q3_d2_xs` `iter 2440`, `aswstieltjes_q3_d2_zi_xs` `iter 2340`, `0` NaN) still RUNNING at `3.69 h` (keeping `9132649` active) and `9120088_0..4` (`chin_e002_s4`) RUNNING cleanly (`wstieltjes_q3_d2_xs_qkn` `iter 3260` `e3000 va=3.3116` tying `softmax_xs_qkn` `3.3115`, `0` NaN); `13/20` jobs in flight, no new submissions, keeping `wake: on_jobs`.
- 2026-12-18 03:25  `9132649` (`chin_e003_s3`, all 4 tasks `15.39 GPU-h`, `exit=4:0`) completed planned `WALL_LIMIT_S=13800` stops cleanly (`wstieltjes_q3_d2_xs` `iter 2479` `~61.2 h` proj, `aswstieltjes_q3_d2_zi_xs` `iter 2378` `e2000 va=3.5971`, all 4 logged `restored RNG state`, `DATA_SRC=dclm_edu_8B`, `ckpt.pt` 4.0 GB saved, `0` NaN, `va - avg50 <= 0.08`); archived `9132649`; `9132650_0..3` (`chin_e003_s4`) RUNNING cleanly (`wstieltjes_q3_d2_xs` `e2500 va=3.5375 gap=+0.0291`); `9120088_0..3` (`chin_e002_s4`, `15.39 GPU-h`, `exit=4:0`) also completed cleanly (`softmax_xs_qkn` `iter 3258` `e3000 va=3.3115`, `ssmax_xs_qkn` `iter 3281` `e3000 va=3.3337`, `asentmax_zi_xs_qkn` `iter 2167` `e2000 va=3.3603`, `wstieltjes_q3_d2_xs_qkn` `iter 3300` `e3000 va=3.3116` tying `softmax` and fastest at `61.7 h` proj; all 4 logged `restored RNG state`, `DATA_SRC=dclm_edu_8B`, `ckpt.pt` 4.0 GB saved, `0` NaN; `9120088_4` still RUNNING at `3.07 h`, `iter 3030`, `e3000 va=3.2831`, keeping `9120088` active); submitted `e002` Batch 2 (`segs 11–18`, `9157006..9157013`, `--array=0-4`, `--dependency=afterany:9120094`, `.sha/e819a40`, `20/20` jobs in flight); keeping `wake: on_jobs`.
- 2026-12-18 03:43  Re-verified `9120088_0..3` (`chin_e002_s4`, `15.39 GPU-h`, `exit=4:0`, already audited at `03:25`: all 4 `wall_stop` clean, `3` RNG restores, `DATA_SRC=dclm_edu_8B`, `ckpt.pt` `4.24–4.25 GB`, `0` NaN); `9120088_4` (`aswstieltjes_q3_d2_zi_xs_qkn`) still RUNNING at `3.34 h` (`iter 3100`, `loss=3.2397`, `0` NaN, keeping `9120088` active) and `9132650_0..3` (`chin_e003_s4`) RUNNING cleanly at `0:29` (`iter 1700..2610`, `0` NaN); `20/20` jobs in flight (`max_jobs_in_flight` full), no new submissions, keeping `wake: on_jobs`.
- 2026-12-18 04:24  `9120088` (`chin_e002_s4`, all 5 tasks `19.24 GPU-h`, `exit=4:0`) completed planned `WALL_LIMIT_S=13800` stops cleanly (`9120088_4` `aswstieltjes_q3_d2_zi_xs_qkn` `3.85 h`: `restored RNG state` at `iter 2406` -> `iter 3208`, `med_dt=17.16 s` / `~64.3 h` proj, `31.69 GB` VRAM, `e3000 va=3.2831 gap=+0.0049 <= 0.08`, `ckpt.pt` `4.0 GB` saved, `commit=e819a40`, `DATA_SRC=dclm_edu_8B`, `0` NaN); archived `9120088`; `9120089_0..4` (`chin_e002_s5`) launched cleanly at `04:11` (`iter 2190..3330`, `0` NaN) and `9132650_0..3` (`chin_e003_s4`) RUNNING cleanly at `1:09` (`iter 1800..2760`, `0` NaN, `aswstieltjes_q3_d2_zi_xs` `e2500 va=3.5029 va-avg50=+0.0297`); `19/20` jobs in flight, no new submissions (waiting for a full batch of slots before queueing `e003` Batch 2), keeping `wake: on_jobs`.
- 2026-12-18 07:22  `9132650` (`chin_e003_s4`, all 4 tasks `15.38 GPU-h`, `exit=4:0`) completed planned `WALL_LIMIT_S=13800` stops cleanly (`softmax_xs` `iter 3347` `e3000 va=3.4576` `~61.7 h` proj, `asentmax_zi_xs` `iter 2189` `e2000 va=3.5871` `~93.6 h` proj, `wstieltjes_q3_d2_xs` `iter 3320` `e3000 va=3.4643` fastest at `~61.4 h` proj, `aswstieltjes_q3_d2_zi_xs` `iter 3200` `e3000 va=3.4341` `~62.7 h` proj; all 4 logged `restored RNG state`, `DATA_SRC=dclm_edu_8B` `8.597B` tok, `commit=cbe1ad4`, `ckpt.pt` `4.24–4.25 GB` saved, `0` NaN, `va - avg50 <= 0.08`); archived `9132650`; `9132651_0..3` (`chin_e003_s5`) launched cleanly at `07:02` (`iter 2230..3410`, `0` NaN) and `9120089_0..4` (`chin_e002_s5`) RUNNING cleanly at `3:09` (`wstieltjes_q3_d2_xs_qkn` `e4000 va=3.1889`, `0` NaN); `18/20` jobs in flight, no new submissions (waiting for slots to queue `e003` Batch 2 cleanly), keeping `wake: on_jobs`.
- 2026-12-18 08:23  `9120089` (`chin_e002_s5`, all 5 tasks `19.23 GPU-h`, `exit=4:0`) completed planned `WALL_LIMIT_S=13800` stops cleanly (`softmax_xs_qkn` `iter 4066` `e4000 va=3.1837` `~63.9 h` proj, `ssmax_xs_qkn` `iter 4097` `e4000 va=3.2084` `~63.3 h` proj, `asentmax_zi_xs_qkn` `iter 2709` `e2500 va=3.3185` `~95.3 h` proj, `wstieltjes_q3_d2_xs_qkn` `iter 4146` `e4000 va=3.1889` fastest at `~61.0 h` proj and within `+0.0052` of `softmax_xs_qkn`, `aswstieltjes_q3_d2_zi_xs_qkn` `iter 4016` `e4000 va=3.2345` `~63.9 h` proj; all 5 logged `restored RNG state`, `DATA_SRC=dclm_edu_8B` `8.597B` tok, `commit=e819a40`, `ckpt.pt` `4.24–4.25 GB` saved, `0` NaN/errors, latest `va - avg50 <= 0.08`); archived `9120089`; `9120090_0..4` (`chin_e002_s6`) launched cleanly at `08:02` (`iter 2750..4210`, `0` NaN) and `9132651_0..3` (`chin_e003_s5`) RUNNING cleanly at `1:18` (`iter 2370..3630`, `e3500 va=3.3762/3.3857`, `0` NaN); `17/20` jobs in flight, no new submissions (waiting for slots to queue `e003` Batch 2 cleanly), keeping `wake: on_jobs`.
- 2026-12-18 11:02  `9132651` (`chin_e003_s5`, all 4 tasks `15.38 GPU-h`, `exit=4:0`) completed planned `WALL_LIMIT_S=13800` stops cleanly (`softmax_xs` `iter 4185` `e4000 va=3.2983` `~61.6 h` proj, `asentmax_zi_xs` `iter 2734` `e2500 va=3.4900` `~94.8 h` proj, `wstieltjes_q3_d2_xs` `iter 4160` `e4000 va=3.3016` fastest at `~61.4 h` proj and within `+0.0033` of `softmax_xs`, `aswstieltjes_q3_d2_zi_xs` `iter 4024` `e4000 va=3.3478` `~62.6 h` proj; all 4 logged `restored RNG state`, `DATA_SRC=dclm_edu_8B` `8.597B` tok, `commit=cbe1ad4`, `ckpt.pt` `4.24–4.25 GB` saved, `0` NaN/errors, latest `va - avg50` `+0.0051..+0.0596 <= 0.08`); archived `9132651`; `9132652_0..3` (`chin_e003_s6`) launched cleanly at `10:53` (`iter 2750..4210`, `0` NaN) and `9120090_0..4` (`chin_e002_s6`) RUNNING cleanly at `2:58` (`iter 3130..4790`, `e4500` `wstieltjes_q3_d2_xs_qkn va=3.2456` vs `softmax_xs_qkn 3.2448`, `0` NaN); `16/20` jobs in flight, no new submissions (waiting for a full batch of slots to queue `e003` Batch 2 `segs 9–17` cleanly), keeping `wake: on_jobs`.
- 2026-12-18 12:06  `9120090` (`chin_e002_s6`, all 5 tasks `19.22 GPU-h`, `exit=4:0`) completed planned `WALL_LIMIT_S=13800` stops cleanly (`softmax_xs_qkn` `iter 4890` `~62.7 h` proj, `ssmax_xs_qkn` `iter 4903` `e4500 va=3.1826` `~64.1 h` proj, `asentmax_zi_xs_qkn` `iter 3259` `e3000 va=3.2786` `~93.9 h` proj, `wstieltjes_q3_d2_xs_qkn` `iter 4977` fastest at `~62.2 h` proj and `e5000 va=3.1610 gap=+0.0616` in seg 7, `aswstieltjes_q3_d2_zi_xs_qkn` `iter 4828` `e4500 va=3.1924` `~63.6 h` proj; all 5 logged `restored RNG state`, `DATA_SRC=dclm_edu_8B` `8.597B` tok, `commit=e819a40`, `ckpt.pt` `4.24–4.25 GB` saved, `0` NaN/errors); archived `9120090`; `9120091_0..4` (`chin_e002_s7`) launched cleanly at `11:53` (`iter 3280..5010`, `0` NaN) and `9132652_0..3` (`chin_e003_s6`) RUNNING cleanly at `1:12` (`iter 2890..4430`, `0` NaN); submitted `e003` Batch 2a (`segs 9–13`, `9164032..9164036`, `--array=0-3`, `--dependency=afterany:9132654`, `.sha/cbe1ad4`, `~77 GPU-h`, `20/20` jobs in flight); keeping `wake: on_jobs`.
