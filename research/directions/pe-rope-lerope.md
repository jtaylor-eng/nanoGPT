---
slug: pe-rope-lerope
title: Does windowed Stieltjes' long-context advantage hold under RoPE and LeRoPE,
  and how does it vary with the NoPE head ratio? (125M, 2.5B tokens)
project: nanogpt
type: direction
cluster: ascend
status: done
wake: on_jobs
budget_gpu_hours: 220
spent_gpu_hours: 167.8
max_jobs_in_flight: 18
jobs: []
jobs_archived:
- 8809475
- 8809476
- 8811540
- 8811541
- 8811542
- 8811543
- 8813880
- 8813881
- 8813882
- 8814623
- 8815636
- 8815635
- 8811544
- 8811545
- 8813883
- 8816983
- 8816984
- 8817539
- 8813884
- 8813885
- 8820714
last_wake: 2026-11-30 16:25:00
next_id: 4
backend: null
model: null
effort: null
timeout_minutes: 60
---
# Does windowed Stieltjes' long-context advantage hold under RoPE and LeRoPE, and how does it vary with the NoPE head ratio? (125M, 2.5B tokens)

Frontmatter fields: `status` active|paused|done. `wake` now|on_jobs (the loop runs this
direction on the next tick when `now`, otherwise only when a listed job finishes).
`jobs` = ids currently in flight; finished ids move to `jobs_archived` (never delete ids,
they feed the GPU-hour accounting). `budget_gpu_hours` is a hard stop.

## Goal
All clean LM runs so far (`125m_fw25_rng`, `350m_fw25_rng`) use NAPE (6 ALiBi + 6 NoPE heads at 125M). That leaves
two open questions about generality:
1. **Positional encoding generality:** Does windowed Stieltjes (`wstieltjes_q3_d2`) still match softmax at train length
   (`T=2048`) and beat softmax at long context (`4k–16k` on FineWeb, ArXiv, PG-19) when ALiBi is replaced by **RoPE**
   or **LeRoPE** (Learnable RoPE frequencies, arXiv `2607.10134` / Mistral Large 4)?
2. **NoPE head ratio:** How does the gap between softmax, ASEntmax, and windowed Stieltjes change across **0% NoPE**
   (`12/0` PE/NoPE), **50% NoPE** (`6/6`), and **75% NoPE** (`3/9`) for both RoPE and LeRoPE, evaluated both with
   vanilla RoPE frequencies and with inference-time **ABF** ($\theta = 500{,}000$, matching ASEntmax App. G.3)?

Settled by: complete `2 PE (RoPE, LeRoPE) × 3 NoPE ratios (0%, 50%, 75%) × 3 maps (softmax, wstieltjes_q3_d2, asentmax_zi)`
comparison at 125M (`T=2048`, 2.5B unique FineWeb tokens, seed 1337, `lr=1.2e-3`), reporting `val@2048`, `FineWeb 16k`,
`ArXiv 2k -> 16k`, and `PG-19 16k` (both vanilla and ABF eval) next to the existing clean 6/6 NAPE `125m_fw25_rng`
baselines (`softmax_xs`: val 3.403 / ArXiv 16k 4.269 / PG-19 16k 3.843; `asentmax_zi_xs`: 3.405 / 3.604 / 3.712;
`wstieltjes_q3_d2_xs`: 3.396 / 3.652 / 3.756).

## Theory
- **Why RoPE/LeRoPE + NoPE ratios matter (proposal §"Positional encodings"):** Under vanilla RoPE (0% NoPE), unseen
  rotation angles beyond `T=2048` cause phase wraparound that breaks *every* attention map unless ABF/YaRN is applied
  at inference or some heads are left NoPE. With 50% or 75% NoPE heads, long-range retrieval can route through the
  NoPE heads while PE heads handle local order — analogous to NAPE and Mistral Large 4's hybrid LeRoPE/NoPE layers.
- **LeRoPE (arXiv `2607.10134`):** Parameterizing $\hat{\theta}_m = \theta_m \cdot \exp(\alpha_m)$ with one shared
  vector $\alpha \in \mathbb{R}^{d_h/2}$ across all layers and heads (32 params at 125M, init 0, no weight decay) lets
  the model suppress slow interfering bands and form a dominant positional band (~2.2× train length), improving
  in-distribution perplexity by ~3.4% compute equivalent over static RoPE.
- **Strongest counter-argument:** Under 0% NoPE vanilla RoPE, phase collapse past 2k may overwhelm attention-map
  differences so all three maps fail together; under ABF or 50%–75% NoPE, RoPE/LeRoPE may already carry sharper
  positional localization than ALiBi, narrowing or erasing the sparse-attention gain over softmax. Also, `pe-ssmax-headsplit`
  (pre-RNG-fix NAPE splits) showed ASEntmax was flat across NAPE splits while softmax improved from 6/6 to 2/10 on ArXiv
  but degraded on FineWeb 16k — a similar split-dependent tradeoff may appear under RoPE/LeRoPE.

## Hypothesis backlog
1. **e001, implementation + unit tests + Tier-2 probe (~0.8 GPU-h).**
   - Extend `model.py` (`GPTConfig`, `CausalSelfAttention`, `GPT`):
     - `pos_emb` adds `'rope'` and `'lerope'` (no `wpe` table, `alibi_slopes=None` everywhere).
     - `pe_n_heads: int = -1` (`-1` means all `n_head` for `rope`/`lerope`, and `n_head // 2` for `nape`). For `rope`/`lerope`,
       rotate only `q[:, :n_pe]` and `k[:, :n_pe]` in fp32 (cast back to input dtype); heads `n_pe:` are pure NoPE.
     - `rope_base: float = 10000.0`. For `'lerope'`, register one shared `nn.Parameter` `lerope_alpha` of shape
       `(head_dim // 2,)` on `GPT` (initialized to zeros; 1D -> automatically excluded from weight decay in `configure_optimizers`),
       and compute `inv_freq = base_inv_freq * torch.exp(lerope_alpha)` (clamped/fp32 safe). Pass `cos, sin` into blocks.
     - For `attn_scale == 'as'`: when `pos_emb in ('rope', 'lerope')`, scale the NoPE heads (`n_scaled = n_head - n_pe`)
       if `n_pe < n_head`, and scale **all heads** (`n_scaled = n_head`) when `n_pe == n_head` (0% NoPE) so 0%-NoPE
       `asentmax_zi` does not degenerate to plain `entmax`.
   - Extend `osc/rows.sh`: support optional PE/ratio suffix `_rope_r<N>` and `_lerope_r<N>` (e.g. `softmax_rope_r12`,
     `wstieltjes_q3_d2_lerope_r6`, `asentmax_zi_rope_r3`), while keeping every existing NAPE row name bit-identical.
   - Extend `eval_lengths.py`: add `--rope_base_override=0.0` (when `> 0`, recomputes RoPE base `inv_freq` using that
     base; for LeRoPE multiplies the scaled base `inv_freq` by the trained `exp(lerope_alpha)` so ABF applies cleanly
     to both RoPE and LeRoPE).
   - Add `tests/test_pe_rope.py`: verify (a) relative-position invariance of RoPE dot products, (b) LeRoPE at `alpha=0`
     is bit-identical to RoPE, (c) `lerope_alpha` gets nonzero gradient and zero weight decay, (d) `_r12`/`_r6`/`_r3`
     rotate exact head slices and set `n_scaled` as specified, (e) existing NAPE rows (`softmax_xs`, `asentmax_zi_xs`,
     `wstieltjes_q3_d2_xs`) are bit-identical, (f) RNG save/restore reproduces exact batches.
   - Tier-2 `debug-nextgen` 40-step probe at 125M (`T=2048`, `fineweb25B`) for `{softmax, wstieltjes_q3_d2, asentmax_zi}`
     on `rope_r12` and `lerope_r6` (6 short runs).
   - **Prediction:** all tests pass (95%); step times within ±5% of `stieltjes-kernel-speed` e009 (`softmax` ~6.1–6.4 s,
     `wstieltjes_q3_d2` ~6.2–7.0 s, `asentmax_zi` ~9.6–10.2 s) -> full 125M run ~8.5 / 9.0 / 13.5 GPU-h (85%); no NaN (90%).
2. **e002, Batch 1 — 0% and 50% NoPE across RoPE & LeRoPE (12 runs, ~126 GPU-h).**
   - Grid: `{softmax, wstieltjes_q3_d2, asentmax_zi} × {rope, lerope} × {_r12 (0% NoPE), _r6 (50% NoPE)}` at `lr=1.2e-3`,
     seed `1337`, `CONFIG=lm_stieltjes_125m.py`, `DATA_SRC=$SCRATCH/nanogpt_data/fineweb25B`, `MIN_TRAIN_TOKENS=2490000000`,
     `RESULTS_TAG=125m_pe_rng`, `NUM_ITER=15`, `WALL_LIMIT_S=13800`, `--time=4:15:00`, `--exclude=a0339`.
   - After training + standard 4 evals (`lengths`, `lengths_16k`, `arxiv`, `pg19`), run inference-only ABF (`--rope_base_override=500000`)
     evals (`lengths_16k_abf.json`, `arxiv_abf.json`, `pg19_abf.json`) on all 12 checkpoints (~2 GPU-h on `debug-nextgen`/`nextgen`).
   - **Prediction:**
     - At `val@2048`, RoPE and LeRoPE (`_r12`) beat NAPE 6/6 (`3.40`) by 0.03–0.08 nats across all 3 maps (75%), and
       LeRoPE beats RoPE by 0.005–0.02 nats (60%).
     - Under vanilla `_r12` (0% NoPE), all 3 maps degrade sharply at ArXiv 16k (> 5.0 nats) due to RoPE wraparound (80%);
       ABF (`theta=500k`) rescues ArXiv 16k below 4.5 for all 3 maps (75%).
     - At `_r6` (50% NoPE), sparse maps (`wstieltjes_q3_d2`, `asentmax_zi`) beat `softmax` at ArXiv 16k by >= 0.25 nats
       even under vanilla RoPE/LeRoPE (65%) and under ABF (70%).
     - `wstieltjes_q3_d2` stays within ±0.03 nats of `softmax` at `val@2048` in every `(PE, ratio)` cell (70%).
3. **e003, Batch 2 — 75% NoPE (`_r3`) across RoPE & LeRoPE (6 runs, ~64 GPU-h).**
   - Same protocol + ABF evals for `{softmax, wstieltjes_q3_d2, asentmax_zi} × {rope, lerope} × {_r3 (75% NoPE)}`.
   - **Prediction:** moving from 50% to 75% NoPE raises `val@2048` by 0.01–0.04 nats for all maps (70%), worsens
     `softmax` on FineWeb 16k while keeping `wstieltjes_q3_d2` and `asentmax_zi` flat/improving on ArXiv 16k (65%);
     the sparse-vs-softmax ArXiv 16k gap is at least as wide at `_r3` as at `_r6` (60%).
4. **e004, LR sanity follow-up (only if any e002/e003 row diverges at `1.2e-3` or trails softmax by >0.05 at `val@2048`, ~18–25 GPU-h).**
   - Rerun only diverged/anomalous rows at `lr=6e-4` inside remaining budget; else skip and close with full figures & report.

## Constraints
- **Files the agent may change:** `model.py`, `eval_lengths.py`, `osc/rows.sh`, `tests/`, new `osc/submit_pe_*.sh` /
  `osc/eval_abf.sbatch` scripts, `research/`.
- **Files it may not change:** `train.py` (keep RNG save/restore and `eval_iters` parity untouched), `config/*`, `stieltjes/*`,
  `osc/env.sh`, `osc/run_lm.sh` (pass `DATA_SRC_OVERRIDE`, `RESULTS_TAG`, `WALL_LIMIT_S`, `TRAIN_EXTRA` via env vars).
- **Fixed protocol:** `config/lm_stieltjes_125m.py`, `fineweb25B` (verify `train_tokens=2500000000` and `val_loss - train_loss <= 0.08`
  on every run), `T=2048`, 2.5B tokens, 4770 steps, seed 1337, `lr=1.2e-3`, `NUM_ITER=15`, `eval_iters` parity (mb16 for
  softmax, mb8 for sparse via `run_lm.sh`), `--exclude=a0339`, segments `4:15` (`WALL_LIMIT_S=13800`) chained with `--dependency=afterany`.
- **Per-experiment ceiling:** 135 GPU-h per batch (respecting total `budget_gpu_hours: 220`); never run Tier 3 without
  passing Tier-1/Tier-2 wrapper smoke via `osc/run_lm.sh`.
- **Deliverables:** copy finished json/jsonl/run.log files into `results/lm1012/125m_pe_rng/<row>/lr<lr>/` on this branch;
  generate `figures/pe_arxiv_vs_length.png` (vanilla + ABF panels), `figures/pe_nope_ratio.png` (`val@2048` and `ArXiv 16k`
  vs NoPE ratio for RoPE, LeRoPE, and clean NAPE 6/6), and `figures/lerope_freqs.png` (learned $\exp(\alpha_m)$ vs band index $m$).

## Log
- 2026-11-29 16:52  brief created (--dormant) on stieltjes_lm@07b9a28; waiting for `research-loop wake pe-rope-lerope`.
- 2026-11-29 17:20  e001: implemented RoPE/LeRoPE + NoPE ratios (`model.py`, `osc/rows.sh`, `eval_lengths.py`), passed Tier-1 GPU unit/parity/compile/RNG tests (`tests/test_pe_rope.py`), committed `4b6003a`, cloned on ascend, and submitted Tier-2 `debug-nextgen` 40-step 125M probes `8809475` (`rope_r12` + tests) and `8809476` (`lerope_r6`).
- 2026-11-29 19:52  e001 done (0.61 GPU-h; A100 unit tests + all 6 probes + ABF smoke passed; measured 4770-step times: softmax 4.8h via FlashAttn-2, wstieltjes 11.3h, asentmax 12.5h). Committed `1135503` and submitted e002 (Batch 1: 12 runs, 0%/50% NoPE × RoPE/LeRoPE × 3 maps, ~120.4 GPU-h): softmax 2-seg chain `8811540->8811541`, sparse 4-seg chain `8811542->8811543->8811544->8811545`.
- 2026-11-30 00:45  e002 seg 1 (`8811540`, `8811542`, 46.1 GPU-h) exited cleanly at `WALL_LIMIT_S=13800` (exit 4, 0 NaN; `fineweb25B` 2.5B tokens, `val - train <= 0.05`; verified `restored RNG state` + `val=3.3993/gap=+0.0194` on `softmax_lerope_r6` seg 2; revised e002 total ~112.6 GPU-h). Archived seg 1 ids and submitted e003 (Batch 2: 6 runs, 75% NoPE `_r3`, ~56.3 GPU-h) from immutable `.sha/4046dc2` worktree: softmax `8813880->8813881`, sparse `8813882->8813883->8813884->8813885`.
- 2026-11-30 02:25  e002 softmax seg 2 (`8811541`, 4.47 GPU-h; total 19.84 GPU-h across 4 softmax runs) completed cleanly (exit 0:0); full audit passed (`fineweb25B`, `restored RNG state`, `val-train` +0.019, equal eval tokens). Vanilla softmax results: `val@2048` 3.3869–3.4051 (LeRoPE beats RoPE in both ratios and cuts 4k loss by -0.67/-0.69 nats via damped slow bands `exp(alpha)~0.20-0.41`), while 16k ArXiv collapses to 6.45–7.01 even at 50% NoPE (`_r6`). Copied results locally, generated preliminary figures (`plot_pe.py`), archived `8811541`, and submitted Tier-2 `debug-nextgen` ABF (`theta=500k`) eval `8814623` on the 4 finished softmax checkpoints from immutable `.sha/74d8027`.
- 2026-11-30 03:45  e002 softmax ABF (`8814623`, 0.15 GPU-h, exit 0:0) completed cleanly with verified `rope_base=500000` and exact `n_seqs` parity. ABF rescues ArXiv 16k by -1.80 to -2.46 nats (`softmax_lerope_r12` 4.5549, `softmax_lerope_r6` 4.6587, `softmax_rope_r12` 4.8236, `softmax_rope_r6` 4.9960 — short of `<4.5` prediction and still behind NAPE 6/6 4.2687, with +0.53–0.82 short-context cost at FW 2k); LeRoPE beats RoPE by -0.27 to -0.50 nats across all 16k benchmarks, and `_r12` beats `_r6` for softmax under ABF. Copied ABF JSONs/logs locally, regenerated figures with ABF panels, archived `8814623`; awaiting e002 sparse (`8811543–8811545`) and e003 (`8813880–8813885`).
- 2026-11-30 04:42  e002 sparse seg 2 partial (`8811543_0..4`, 19.21 GPU-h, exit `4:0` at `WALL_LIMIT_S=13800`) audited clean: all 8 tasks verified `fineweb25B` (`train_tokens=2500000000`, `eval_iters` parity); tasks 0–4 verified `restored RNG state`, zero NaNs, and `val-train <= +0.039` (`wstieltjes_q3_d2` × 4 at steps `3855–3902`, step-3750 val `3.401–3.438`, finishing in seg 3 `8811544`; `asentmax_zi_rope_r12` at step `2897`). `8811543_5..7` (3:21–3:42 elapsed) and e003 seg 1 (`8813880`, `8813882`, verified `fineweb25B`) still running; kept `8811543` in `jobs`, nothing new submitted.
- 2026-11-30 05:06  e002 sparse seg 2 update (`8811543_5..6`, +7.70 GPU-h -> 26.91 GPU-h across tasks 0..6, exit `4:0` at `WALL_LIMIT_S=13800`): audited `asentmax_zi_rope_r6` (task 5, step `2908`, step-2750 val `3.5395`, gap `+0.0525`) and `asentmax_zi_lerope_r12` (task 6, step `2868`, step-2750 val `3.4645`, gap `-0.0275`), both clean (`fineweb25B`, `restored RNG state`, zero NaN). `8811543_7` (`asentmax_zi_lerope_r6`, 3:43 elapsed, step `2850+`, gap `+0.0563`) ~7 min from wall limit and e003 seg 1 (`8813880` steps `2890–3010`, `8813882` steps `950–1380`, `val-train <= +0.041`) running cleanly; kept `8811543` in `jobs`, nothing new submitted.
- 2026-11-30 05:28  e002 sparse seg 2 complete (`8811543_0..7`, total `30.75 GPU-h`, exit `4:0` at `WALL_LIMIT_S=13800`): audited final task 7 (`asentmax_zi_lerope_r6`, resumed iter `1455` -> checkpointed iter `2895`, step-2750 val `3.5394`, gap `+0.0563`, `fineweb25B`, `restored RNG state`, zero NaN) and archived `8811543`. Seg 3 (`8811544_0..7`) launched at `05:11` (`fineweb25B` verified on all 8 tasks; `wstieltjes_q3_d2` at steps `3990–4040`, ~1.5 h to finish + evals; `asentmax_zi` at `2960–3000`); e003 seg 1 (`8813880` steps `3260–3400`, `8813882` steps `1090–1590`) running cleanly; nothing new submitted.
- 2026-11-30 06:35  e003 seg 1 complete (`8813880_0..1` `7.68 GPU-h` + `8813882_0..3` `15.36 GPU-h` = `23.03 GPU-h`, all 6 tasks exit `4:0` at `WALL_LIMIT_S=13800`): audited all 6 `run.log` files (`fineweb25B`, `train_tokens=2500000000`, `eval_iters` parity, zero NaN, periodic `val-train` in `[-0.0710, +0.0486]`; checkpointed at steps `3825`/`3699` softmax, `1955`/`1915` wstieltjes, `1448`/`1449` asentmax) and archived `8813880`, `8813882`. Seg 2 (`8813881` softmax at steps `4310–4450`, `8813883` sparse at steps `1490–2020`) and e002 sparse seg 3 (`8811544` wstieltjes at steps `4550–4610`, asentmax at `3370–3420`) running cleanly; nothing new submitted.
- 2026-11-30 07:12  e003 softmax seg 2 (`8813881_0..1`, `2.18 GPU-h`, total `9.86 GPU-h`, exit `0:0`) and e002 `wstieltjes_q3_d2` seg 3 (`8811544_0..3`, `7.57 GPU-h`, total `38.30 GPU-h`, exit `0:0`) completed and audited clean (`fineweb25B`, `restored RNG state`, `val-train` +0.0185..+0.0217, exact `n_seqs` parity). At `val@2048`, `wstieltjes_q3_d2` beats softmax under 0% NoPE (`3.3748` RoPE / `3.3703` LeRoPE vs `3.3896`/`3.3869`) and matches within `+0.002` at 50% NoPE (`3.4070`/`3.4016`), while vanilla LeRoPE `wstieltjes_q3_d2` improves monotonically `2k->4k` across FW/ArXiv/PG-19 (beating softmax by `-0.28` to `-0.51` at 4k and `-1.28/-1.45` at 8k) before collapsing at vanilla 16k (`6.35–7.40`); `softmax_*_r3` reaches `3.4114`/`3.4152` val@2048 and degrades on FW 16k (`6.03`/`5.89`). Copied all 6 finished runs locally, regenerated figures (`10` runs), archived `8813881`, and submitted Tier-2 `debug-nextgen` ABF (`theta=500k`) evals `8815635` (4 `wstieltjes_q3_d2` e002) and `8815636` (2 `softmax_*_r3` e003) from `.sha/74d8027`.
- 2026-11-30 07:27  e003 softmax ABF (`8815636`, `0.09 GPU-h`, exit `0:0`) completed and audited clean (`rope_base=500000.0`, exact `n_seqs`/`bucket_edges` parity); `8811544_0..3` were already audited at 07:12 (`8811544_4..7` still running at ~2:13). ABF rescues `_r3` ArXiv 16k (`softmax_rope_r3` `4.9152` [-1.70], `softmax_lerope_r3` `4.6692` [-1.92]), completing all 6 softmax ABF points: under ABF, raising softmax NoPE `0% -> 50% -> 75%` degrades FW 16k (`4.93->5.18->5.36` RoPE; `4.60->4.68->4.93` LeRoPE) and PG-19 16k monotonically while LeRoPE beats RoPE at every ratio (`-0.25` to `-0.43` nats at `_r3`), and all 6 stay well behind NAPE 6/6 (`4.2687`). Copied ABF JSONs/logs locally, regenerated `RESULTS.md` and figures, archived `8815636`; awaiting `8815635` (e002 `wstieltjes_q3_d2` ABF running — first row `rope_r12` already logged `ArXiv 16k=4.1312`, `FW 16k=3.5572`), `8811544_4..7`/`8811545`, and `8813883–8813885`.
- 2026-11-30 07:42  No-op wake on `8811544_0..3` (already audited, copied locally, and recorded at 07:12; `8811544` kept in `jobs` while `8811544_4..7` run). Verified all in-flight jobs healthy: `8815635` (e002 `wstieltjes_q3_d2` ABF, 30m/45m elapsed) finished 3/4 rows (`rope_r12` Ax16k `4.1312`, `rope_r6` `3.9971`, `lerope_r12` `3.9116` / FW 16k `3.4870` / PG-19 16k `3.8256`; `lerope_r6` running); `8811544_4..7` (`asentmax_zi` seg 3) at steps `3800–3850` (step-3750 `val=3.424–3.447`, `val-train` `+0.019..+0.049`, zero NaN); `8813883_0..3` (e003 sparse seg 2) at steps `2580–2640` (`wstieltjes`) and `1920–1930` (`asentmax`), `val-train <= 0`; nothing new submitted.
- 2026-11-30 08:04  e002 `wstieltjes_q3_d2` ABF (`8815635`, `0.61 GPU-h`, exit `0:0`) completed and audited clean (`rope_base=500000.0`, exact `lerope_alpha` and `n_seqs`/`bucket_edges` parity, zero errors). Decisive sparse-vs-softmax win under zero-shot ABF: `wstieltjes_q3_d2` beats softmax across every PE/ratio/benchmark by `-0.64` to `-1.00` nats on ArXiv 16k (`lerope_r12` `3.9116` [-0.64], `lerope_r6` `3.9354` [-0.72], `rope_r6` `3.9971` [-1.00], `rope_r12` `4.1312` [-0.69] — all 4 beating NAPE 6/6 softmax `4.2687`), `-1.11` to `-1.57` on FW 16k (`3.4870–3.6059` vs `4.60–5.18`), and `-0.63` to `-0.87` on PG-19 16k (`3.8256–3.9466` vs `4.47–4.81`), with 4× smaller 2k distortion (`+0.12–0.18` vs `+0.53–0.82`) and compact 16k entropy (`2.37–2.89` vs `6.35–7.34` nats). Copied all 16 ABF files locally, regenerated `RESULTS.md` and figures, archived `8815635`; verified `8811544_4..7` (steps `3920–3980`) and `8813883_0..3` (steps `2760–2820` wst / `2050–2060` asentmax) healthy; nothing new submitted.
- 2026-11-30 08:24  No-op wake on already-audited `8811544_0..3` (`8811544` kept in `jobs` while `8811544_4..7` run at `3:12` elapsed). Verified all 8 running tasks healthy on `fineweb25B` with zero NaNs: `8811544_4..7` (`asentmax_zi` e002 seg 3) at steps `4060–4120` (step-4000 `val=3.3347–3.4537`, `val-train` in `[-0.0261, +0.0354]`, ~38 min to wall limit -> seg 4 `8811545`); `8813883_0..3` (e003 sparse seg 2, `1:59` elapsed) at steps `2960–3020` (`wstieltjes_q3_d2`, `val-train <= +0.0384`) and `2180–2190` (`asentmax_zi`, `val-train <= -0.0247`); nothing new submitted.
- 2026-11-30 09:22  e002 sparse seg 3 complete (`8811544_4..7` `asentmax_zi` × 4, `15.36 GPU-h`, exit `4:0` at `WALL_LIMIT_S=13800`; full array `22.93 GPU-h`, archived `8811544`): audited all 4 `run.log` files (`fineweb25B`, `train_tokens=2500000000`, `restored RNG state` at `2868–2908`, zero NaN, step-4250 `val=3.3644–3.4443`, `val-train` `+0.0022..+0.0603`; checkpointed at steps `4301–4362`). Seg 4 `8811545_0..3` (`wstieltjes_q3_d2` × 4) no-oped cleanly (`10–11 s`, exit `0:0`); `8811545_4..7` (`asentmax_zi` × 4, final seg) running cleanly on `fineweb25B` at steps `4390–4480` (~1.2 h to finish + evals). Verified `8813883_0..3` (e003 sparse seg 2, `2:56` elapsed) healthy at steps `3470–3540` (`wstieltjes_q3_d2`, `val-train <= +0.0352`) and `2540–2560` (`asentmax_zi`, `val-train <= -0.0245`); nothing new submitted.
- 2026-11-30 10:39  e002 training complete (`8811545_4..7` `asentmax_zi` × 4 finished `exit=0:0`, `5.90 GPU-h` + `0.01 GPU-h` no-ops = `5.91 GPU-h`, total `asentmax_zi` `52.01 GPU-h`, total e002 12-run train+std `110.16 GPU-h`) and e003 sparse seg 2 complete (`8813883_0..3`, `15.39 GPU-h`, `exit=4:0` at `WALL_LIMIT_S=13800`): audited all 8 `run.log` files clean (`fineweb25B`, `train_tokens=2500000000`, `restored RNG state` on every resume, zero NaN, `val-train` `-0.0010..+0.0249` on e002 and `<=+0.0622` on e003, exact `n_seqs`/`bucket_edges` parity). `asentmax_zi` achieves `FW 2k` `3.3794`/`3.3699` (`_r12`) and `3.3920`/`3.3894` (`_r6`, beating softmax & wstieltjes at 50% NoPE) and improves `2k->4k` under vanilla LeRoPE `_r12` (`3.3564` FW / `3.8561` ArXiv) before collapsing at vanilla 16k (`6.70–7.49` ArXiv). Copied all 4 `asentmax_zi` runs locally, regenerated `RESULTS.md` and figures (`14` runs), archived `8811545` and `8813883`, verified `8813884` (e003 seg 3) running cleanly on `fineweb25B`, and submitted Tier-2 `debug-nextgen` ABF (`theta=500k`) evals `8816983` (`rope_r12/r6`) and `8816984` (`lerope_r12/r6`) from `.sha/74d8027` (`~1.02 GPU-h` total).
- 2026-11-30 11:25  e002 done (`111.93 GPU-h` total; `8816983` `0.50 GPU-h` + `8816984` `0.51 GPU-h` = `1.02 GPU-h`, both `exit=0:0`, audited clean: `rope_base=500000.0`, exact `lerope_alpha` & `n_seqs`/`bucket_edges` parity, zero errors/NaNs). All 12 e002 runs now have vanilla + ABF evals: `asentmax_zi` ABF beats `softmax` by `-0.61` to `-0.79` on ArXiv 16k (`rope_r12` `4.2150`, `rope_r6` `4.2896`, `lerope_r12` `3.9243`, `lerope_r6` `3.8681`), `-1.13` to `-1.58` on FW 16k (`3.4734–3.6011`), and `-0.59` to `-0.81` on PG-19 16k (`3.8539–3.9966`), with `asentmax_zi_lerope_r6` taking the overall e002 ArXiv 16k lead (`3.8681`), while `wstieltjes_q3_d2` beats `asentmax_zi` on both static RoPE ratios (`-0.084` at `_r12`, `-0.292` at `_r6`), edges `_r12` LeRoPE (`3.9116` vs `3.9243`), puts 4/4 rows ahead of NAPE 6/6 softmax (`4.2687`), and trains 26% faster. Copied 16 ABF files locally, regenerated `RESULTS.md` and figures, archived `8816983`/`8816984`; verified e003 seg 3 (`8813884_0..3`) healthy on `fineweb25B` (`wstieltjes` at steps `4530–4610`, `asentmax` at `3290–3300`); nothing new submitted.
- 2026-11-30 12:04  e003 `wstieltjes_q3_d2_*_r3` complete (`8813884_0..1`, `3.23 GPU-h`, exit `0:0`; full 3-seg total `18.61 GPU-h` vs `20.1 GPU-h` est.), audited clean (`fineweb25B`, `train_tokens=2500000000`, `restored RNG state` on every resume, zero NaN, final `val-train` `+0.0195/+0.0186`, exact `n_seqs` parity). At 75% NoPE (`_r3`), `wstieltjes_q3_d2` reaches `val@2048` `3.4271` (RoPE, `+0.0201` vs `_r6`) and `3.4312` (LeRoPE, `+0.0296` vs `_r6`), staying within `+0.016` of `softmax_*_r3`; vanilla ArXiv 16k improves `-0.44/-0.48` vs `_r6` (`6.7011`/`6.5629`) while milder LeRoPE slow-band damping (`m=16..31` mean `0.43–0.48`) loses the `_r12/_r6` vanilla `2k->4k` gain. Copied both runs locally, regenerated `RESULTS.md` and figures (`16` runs), kept `8813884` in `jobs` while `8813884_2..3` (`asentmax_zi_*_r3`, steps `3540–3560`, `val-train <= +0.052`) run cleanly, and submitted Tier-2 `debug-nextgen` ABF (`theta=500k`) eval `8817539` (`~0.31 GPU-h`) on `wstieltjes_q3_d2_{rope,lerope}_r3` from `.sha/74d8027`.
- 2026-11-30 13:09  e003 `wstieltjes_q3_d2_*_r3` ABF (`8817539`, `0.25 GPU-h`, exit `0:0`) completed and audited clean (`rope_base=500000.0`, exact `lerope_alpha` & `n_seqs`/`bucket_edges` parity, zero errors/NaNs); `8813884_0..1` were already audited at `12:04`. Under zero-shot ABF, `wstieltjes_q3_d2_*_r3` beats `softmax_*_r3` by `-0.985/-0.627` nats on ArXiv 16k (`rope_r3` `3.9302` vs `4.9152`; `lerope_r3` `4.0427` vs `4.6692`), `-1.714/-1.295` on FW 16k (`3.6448`/`3.6325`), and `-0.885/-0.622` on PG-19 16k (`3.9834`/`3.9730`), keeping 16k NoPE head entropy at `2.37/2.45` vs `6.99/7.06` for softmax (all 6/6 `wstieltjes_q3_d2` ABF cells beat NAPE 6/6 softmax `4.2687`). Across `0%->50%->75%` NoPE, static RoPE `wstieltjes_q3_d2` improves monotonically on ArXiv 16k (`4.1312->3.9971->3.9302`), whereas LeRoPE softens at `_r3` (`3.9116->3.9354->4.0427`) alongside milder slow-band damping. Copied 8 ABF files locally, regenerated `RESULTS.md` and all 3 figures, archived `8817539`; verified `8813884_2..3` (`asentmax_zi_*_r3` seg 3, `2:52` elapsed, steps `3950–3970`, step-3750 `val=3.4338/3.4318`, `val-train` `+0.0183/+0.0173`, zero NaN) healthy; nothing new submitted.
- 2026-11-30 14:10  e003 sparse seg 3 complete (`8813884_2..3` `asentmax_zi_*_r3`, `7.68 GPU-h`, exit `4:0` at `WALL_LIMIT_S=13800`; full `8813884` array `10.91 GPU-h`, archived `8813884`): audited both `run.log` files clean (`fineweb25B`, `train_tokens=2500000000`, `restored RNG state` at `2887`/`2899`, zero NaN, step-4250 `val=3.4438/3.4412`, `val-train` `-0.0287/-0.0281`; checkpointed at iters `4331`/`4354`). Seg 4 `8813885_0..1` (`wstieltjes_q3_d2_*_r3`) no-oped cleanly (`6 s`, `exit=0:0`); `8813885_2..3` (`asentmax_zi_*_r3`, final seg, ~1.5 h incl. evals) running cleanly on `fineweb25B` at iters `4340`/`4360`; nothing new submitted.
- 2026-11-30 15:45  e003 training complete (`8813885_2..3` `asentmax_zi_*_r3`, `2.90 GPU-h` + `0.003 GPU-h` no-ops = `2.91 GPU-h`, exit `0:0`; `asentmax_zi_*_r3` total `25.95 GPU-h`; all 6 e003 runs `54.42 GPU-h` vs `56.3 GPU-h` est.; archived `8813885`): audited both `run.log` files clean (`fineweb25B`, `data_root=/tmp/fineweb25B`, `train_tokens=2500000000`, `restored RNG state` on all 3 resumes, zero NaN, final `val-train` `+0.0098/+0.0102`, exact `n_seqs`/`bucket_edges` parity). At 75% NoPE (`_r3`), `asentmax_zi` beats both softmax and wstieltjes at `val@2048` (`3.4077` RoPE / `3.4064` LeRoPE vs softmax `3.4114`/`3.4152`), confirming all 18/18 runs converged cleanly with max sparse trail `+0.016` (no `e004` trigger), while milder LeRoPE slow-band damping (`m=16..31` mean `0.49–0.51`) collapses vanilla ArXiv 16k (`7.5274`/`7.8999`). Copied both runs locally, regenerated `RESULTS.md` and all 3 figures (`18` runs), and submitted final Tier-2 `debug-nextgen` ABF (`theta=500k`) eval `8820714` (`~0.51 GPU-h`, `--time=0:50:00`) on `asentmax_zi_{rope,lerope}_r3` from `.sha/74d8027` (running).
- 2026-11-30 16:25  e003 & direction complete (`8820714`, `0.51 GPU-h`, exit `0:0`, archived; `e003` total `55.26 GPU-h`; direction total `167.80 / 220 GPU-h`; `status: done`): audited `asentmax_zi_{rope,lerope}_r3` ABF (`theta=500k`) clean (`rope_base=500000.0`, exact `lerope_alpha` & `n_seqs`/`bucket_edges` parity, zero errors/NaNs). Under ABF at `_r3`, `asentmax_zi` beats `softmax` by `-0.827/-0.710` on ArXiv 16k (`4.0880` RoPE / `3.9597` LeRoPE vs `4.9152`/`4.6692`), `-1.750/-1.373` on FW 16k (`3.6087`/`3.5551`), and `-0.917/-0.691` on PG-19 16k (`3.9523`/`3.9040`), maintaining compact 16k support (`92.4/88.1` keys vs `32.0/32.0` `wstieltjes_q3_d2` and `8192.5` `softmax`). Full 18-run verdict: under zero-shot ABF, `wstieltjes_q3_d2` and `asentmax_zi` beat `softmax` in all 6/6 `(PE, NoPE ratio)` cells (`-0.61` to `-1.00` ArXiv 16k, `-1.11` to `-1.75` FW 16k, `-0.59` to `-0.92` PG-19 16k); `wstieltjes_q3_d2` sweeps `asentmax_zi` across all 3 static RoPE ratios (`4.13->4.00->3.93` monotonic with NoPE) and peaks at LeRoPE `_r12` (`3.9116` ArXiv 16k, `3.3703` val@2048, 26% faster), while `asentmax_zi` leads LeRoPE `_r6` (`3.8681`, overall ABF best) and `_r3` (`3.9597`). Copied final 8 ABF files (18/18 dirs complete = 198 files), regenerated `RESULTS.md` and all 3 figures, skipped `e004` (0/18 diverged, max sparse val trail `+0.016`), and closed direction (`status: done`).
