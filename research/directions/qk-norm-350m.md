---
slug: qk-norm-350m
title: Does QK-Norm eliminate 350M high-LR NoPE head collapse and NaN divergence for
  windowed Stieltjes and ASEntmax?
project: nanogpt
type: direction
cluster: ascend
status: paused
wake: on_jobs
budget_gpu_hours: 100
spent_gpu_hours: 90.88
max_jobs_in_flight: 12
jobs: []
jobs_archived:
- 9023603
- 9023604
- 9023966
- 9023969
- 9023967
- 9023970
- 9023968
- 9023971
- 9029439
- 9023972
- 9029440
- 9029441
- 9029442
- 9029443
- 9029444
- 9029445
last_wake: 2026-12-15 10:05:00
next_id: 4
backend: agy
model: gemini-4-neon-high
effort: high
timeout_minutes: 60
---
# Does QK-Norm eliminate 350M high-LR NoPE head collapse and NaN divergence for windowed Stieltjes and ASEntmax?

Frontmatter fields: `status` active|paused|done. `wake` now|on_jobs (the loop runs this
direction on the next tick when `now`, otherwise only when a listed job finishes).
`jobs` = ids currently in flight; finished ids move to `jobs_archived` (never delete ids,
they feed the GPU-hour accounting). `budget_gpu_hours` is a hard stop.

## Goal
In `lm350m-qdf e012` (350M `24L x 16H x 1024`, `T=2048`, 2.5B unique `fineweb25B` tokens, seed `1337`), `softmax_xs`
gains `-0.034` nats at `lr=1.2e-3` (`val@2048 = 3.248` vs `3.282` at `6e-4`), whereas both sparse maps fail at `1.2e-3`:
- `asentmax_zi_xs lr=1.2e-3` NaN-diverged twice (`e002`/`e003`; same NaN at `125M lr=2.4e-3`).
- `wstieltjes_q3_d2_xs lr=1.2e-3` collapsed **53% of NoPE heads** (`101/192 < 1.5` keys on ArXiv 16k; `15%` at `125M lr=2.4e-3`),
  degrading ArXiv 16k to `4.209` (worse than softmax `4.121`) and `val@2048` to `3.274`. Even at `6e-4`, `wstieltjes` still
  has `8.3%` (`16/192`) collapsed early-layer NoPE heads, and both 350M sparse maps step up at `2k->4k` on ArXiv (`15k-16k`
  tail `3.791/3.905` vs 125M `3.510/3.581`).

This direction tests whether adding **per-head QK-Norm** (RMSNorm over `head_dim` on `Q` and `K` before attention) solves
sparse-attention scaling stability:
1. Does QK-Norm eliminate high-LR NoPE head collapse (`< 5%` heads `< 1.5` keys) and NaN divergence at `125M lr=2.4e-3`
   and `350M lr=1.2e-3`?
2. At `350M lr=1.2e-3`, does QK-Norm let `wstieltjes_q3_d2_xs` / `aswstieltjes_q3_d2_zi_xs` match `softmax_xs + QK-Norm`
   at `val@2048` (within `±0.015` nats) while beating `e012`'s best 350M ArXiv 16k (`asentmax 6e-4`: `3.780`) and closing
   the 350M `2k->4k` step-up?

Settled by: (a) cheap 125M `lr=2.4e-3` stress-test gate (`wstieltjes_q3_d2_xs_qkn` & `asentmax_zi_xs_qkn` vs known
unnormalized failures), followed (if gate passes) by (b) 350M `lr=1.2e-3` 3-row comparison (`softmax_xs_qkn`,
`wstieltjes_q3_d2_xs_qkn`, `aswstieltjes_q3_d2_zi_xs_qkn`) on `val@2048`, `FineWeb 16k`, `ArXiv 2k->16k`, `PG-19 16k`,
and NoPE head collapse counts (`< 1.5` keys at 512 and 16k).

## Theory
- **Why QK-Norm should fix 350M sparse collapse:** Windowed Stieltjes's truncation rule (`x_top - x_j < d - 1`, proposal
  `context/stieltjes_proposal.tex` §3.1) and 1.5-entmax's threshold depend directly on pre-attention QK logit scale. Without
  QK-Norm, Q/K norms grow with model depth, width, and LR (`125M lr=2.4e-3` and `350M lr=1.2e-3` hit the same collapse
  boundary shifted 2x down with width), inflating logit spread until a single key dominates the `d=2` window (`sup -> 1`,
  zeroing gradients on all other keys -> permanent head collapse, or bf16 overflow/NaN in entmax). Per-head RMSNorm on `Q`
  and `K` (`q = rmsnorm(q)`, `k = rmsnorm(k)` with learnable per-dim scale initialized to `1.0`, zero weight decay) keeps
  pre-attention dot products $O(1)$ across depth, width, and LR.
- **Strongest counter-argument:** RMSNorm fixes $\|q\|_2 = \|k\|_2 = \sqrt{d_h}$ at init, which may compress early logit
  gaps relative to `d=2` (making Stieltjes denser and slower to sharpen copy heads unless the learnable gain grows), and
  QK-Norm may also improve `softmax_xs` at `val@2048` — hence the mandatory matched `softmax_xs_qkn` control at 350M.

## Hypothesis backlog
1. **e001, implementation + unit tests + Tier-2 125M/350M throughput & logit-scale probe (~0.8 GPU-h).**
   - Add `qk_norm: bool = False` (default `False`) to `GPTConfig` and `CausalSelfAttention` in `model.py`: per-head
     RMSNorm over `head_dim` (eps `1e-6`, fp32 variance, learnable 1D `weight` of shape `(head_dim,)` initialized to ones
     so `configure_optimizers` automatically excludes it from weight decay), applied to `q` and `k` right after reshape
     and **before** RoPE/AS scaling/attention.
   - Add `_qkn` suffix in `osc/rows.sh` (e.g., `softmax_xs_qkn`, `wstieltjes_q3_d2_xs_qkn`, `aswstieltjes_q3_d2_zi_xs_qkn`,
     `asentmax_zi_xs_qkn`), leaving all existing row names bit-identical.
   - Add `tests/test_qk_norm.py`: verify (a) `qk_norm=False` is bit-identical to `stieltjes_lm`, (b) Q/K RMS = 1 at init,
     (c) `q_norm.weight`/`k_norm.weight` get nonzero gradient and zero weight decay, (d) eager == Triton parity, (e) RNG
     save/restore produces bit-identical batches.
   - Tier-2 `debug-nextgen` 50-step probe at **125M** (`lr=2.4e-3`) and **350M** (`lr=1.2e-3`) via `osc/run_lm.sh` for
     `{softmax_xs_qkn, wstieltjes_q3_d2_xs_qkn, aswstieltjes_q3_d2_zi_xs_qkn, asentmax_zi_xs_qkn}`: measure exact tok/s,
     peak VRAM, step-50 QK logit std, and exact GPU-h estimates for e002 and e003.
   - **Prediction:** all tests pass (95%); QK-Norm adds `<= 5%` step time and `< 0.5 GB` VRAM (`125M`: wSt `~8.8 h`, ASE
     `~13.5 h`; `350M`: softmax `~22.5 h`, wSt `~21-23 h`, AS-wSt `~22-24 h`) (85%); zero NaNs in 50-step smokes (90%).
2. **e002, cheap 125M high-LR (`lr=2.4e-3`) stress-test gate (~22 GPU-h).**
   - Test both known 125M `lr=2.4e-3` failure modes on clean `fineweb25B` (1 epoch, 4770 steps, seed `1337`, `RESULTS_TAG=125m_qkn_rng`,
     exact `125m_fw25_rng` protocol + 4 evals + NoPE collapse diagnostic):
     1. `wstieltjes_q3_d2_xs_qkn` (`lr=2.4e-3`, ~9 GPU-h; unnormalized baseline `e007`: `val=3.414`, `ArXiv 16k=4.503` collapse, `15%` collapsed NoPE heads)
     2. `asentmax_zi_xs_qkn` (`lr=2.4e-3`, ~13.5 GPU-h; unnormalized baseline `e007`: NaN divergence @ iter 1690)
   - **Gate to proceed to e003 (350M):** `wstieltjes_q3_d2_xs_qkn` at `125M lr=2.4e-3` avoids ArXiv 16k collapse
     (`ArXiv 16k <= 3.80` vs `4.503`, `< 3%` collapsed NoPE heads) AND achieves `val@2048 <= 3.405` (within `+0.010` of
     unnormalized `softmax_xs lr=2.4e-3` `3.395`).
   - **Prediction:** `wstieltjes_q3_d2_xs_qkn` passes the gate (`ArXiv 16k` in `3.55-3.75`, `val@2048 <= 3.400`, `< 2%`
     collapsed NoPE heads) (75%); `asentmax_zi_xs_qkn` trains cleanly without NaN at `2.4e-3` and reaches `ArXiv 16k <= 3.70` (70%).
3. **e003, 350M `lr=1.2e-3` head-to-head (~67 GPU-h, ONLY if e002 gate passes).**
   - Exact `lm350m-qdf e012` protocol (`config/lm_stieltjes_350m.py`, `RESULTS_TAG=350m_qkn_rng`, `fineweb25B` 1 epoch,
     4770 steps, seed `1337`, `lr=1.2e-3`, `final_eval_iters=200`, RNG restore, 4-point audit, 4 evals + NoPE collapse
     diagnostic at 512 and 16k):
     1. `softmax_xs_qkn` (`lr=1.2e-3`, ~22.5 GPU-h — matched QK-Norm control)
     2. `wstieltjes_q3_d2_xs_qkn` (`lr=1.2e-3`, ~21.5 GPU-h — direct comparison to `e012` collapsed `4.209`)
     3. `aswstieltjes_q3_d2_zi_xs_qkn` (`lr=1.2e-3`, ~22.5 GPU-h — adaptive scale + QK-Norm)
   - **Prediction:** all 3 complete without NaN and `val - train <= 0.08` (85%); both Stieltjes `_qkn` rows cut 350M `1.2e-3`
     NoPE collapse from `53%` to `< 5%` (80%), land within `±0.015` nats of `softmax_xs_qkn` at `val@2048` (65%), and beat
     `e012`'s best 350M ArXiv 16k (`asentmax 6e-4`: `3.780`) with `ArXiv 16k <= 3.70` (60%).
   - Pause after e003 (remaining budget ~8–10 GPU-h) for user decision on adding `asentmax_zi_xs_qkn` at 350M (+35 h) or
     running 64k/128k & NIAH v2 on the `_qkn` checkpoints.
4. **If e002 gate fails:** pause immediately (saving ~67 GPU-h), report QK-norm/logit diagnostics and learned `weight` norms,
   and leave options for the user (e.g., unit-scale QK-Norm with fixed gain or wider `d`).

## Constraints
- **Files the agent may change:** `model.py` (additive `qk_norm` flag only), `osc/rows.sh` (additive `_qkn` suffix only),
  `tests/test_qk_norm.py`, new `osc/probe_qkn.sbatch` / `osc/submit_qkn_*.sh` scripts, `research/`.
- **Files it may not change:** `train.py`, `stieltjes/*`, `eval_lengths.py`, `config/*`, `osc/env.sh`, `osc/run_lm.sh`.
- **Fixed protocol:** `fineweb25B` (`DATA_SRC=$SCRATCH/nanogpt_data/fineweb25B`, `MIN_TRAIN_TOKENS=2490000000`, verify
  `train_tokens=2500000000` and `val - train <= 0.08` on every run), `T=2048`, 2.5B tokens, 4770 steps, seed `1337`,
  `NUM_ITER=15`, `final_eval_iters=200`, `WALL_LIMIT_S=13800`, `--time=4:15:00`, `--exclude=a0339`, segments chained with
  `--dependency=afterany`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Verify `restored RNG state` on every resume.
- **Per-experiment ceiling:** 72 GPU-h per batch (total `budget_gpu_hours: 100`). Pass Tier-1/Tier-2 wrapper smoke via
  `osc/run_lm.sh` before any Tier-3 submission.
- **Deliverables:** copy finished json/jsonl/run.log files into `results/lm1012/{125m_qkn_rng,350m_qkn_rng}/<row>/lr<lr>/`
  (never commit `ckpt.pt`); generate PNGs `figures/qkn_125m_gate.png` and `figures/qkn_350m_lengths.png` (length curves +
  layer-wise NoPE collapse comparison against `e012`).

## Log
- 2026-12-12 23:59  brief written on stieltjes_lm@9d1621e and activated for first wake.
- 2026-12-13 00:08  e001 implemented per-head QK-Norm (`00f577f`), passed local CPU tests + `run_lm.sh` wrapper smoke, submitted Tier-2 `debug-nextgen` probes `9023603` (125M + CUDA tests) and `9023604` (350M).
- 2026-12-13 00:48  e001 done (`9023603` 0.62 h, `9023604` 0.23 h; 0.85 GPU-h total): A100 parity/RNG tests `ALL OK`, 0% QK-Norm walltime overhead (125M wSt 8.96 h / 19.8 GB, ASE 13.37 h / 21.0 GB; 350M soft 22.09 h, wSt 22.12 h / 34.0 GB, AS-wSt 22.72 h); submitted e002 125M `lr=2.4e-3` gate chains at `529efde` (`qkn_e002_wst`: `9023966-9023968`, `qkn_e002_ase`: `9023969-9023972`, ~23.0 GPU-h est).
- 2026-12-13 04:43  e002 seg-1 audit (`9023966` wst 3.84 h exit 4 -> iter 2063, step 2000 `train 3.5847 / val 3.5948`; `9023969` ase 3.84 h exit 4 -> iter 1369, step 1250 `train 3.8176 / val 3.7938`; both `fineweb25B` `2.5B` tokens, zero NaNs): archived `9023966`/`9023969`, seg-2 (`9023967`/`9023970`) running and resumed cleanly; waiting on remaining e002 segments before e003 gate decision.
- 2026-12-13 08:42  e002 seg-2 audit (`9023967` wst 3.84 h exit 4 -> iter 4138, `restored RNG state` verified at 2063, step 4000 `train 3.3994 / val 3.4283`; `9023970` ase 3.84 h exit 4 -> iter 2757, `restored RNG state` verified at 1369, crossed unnormalized `e007` NaN point 1690 cleanly with zero NaNs, step 2750 `train 3.4829 / val 3.5375`): archived `9023967`/`9023970`; seg-3 (`9023968` wst past iter 4240, will finish train+evals in ~1.3 h; `9023971` ase past iter 2820) running cleanly; waiting on e002 completion for e003 gate decision.
- 2026-12-13 10:10  e002 `wstieltjes_q3_d2_xs_qkn` (`9023968_0` 1.33 h exit `0:0`, `9.01 GPU-h` total) COMPLETE and **PASSED e003 gate**: `val@2048=3.3864` (`gap=+0.0221`), `FW 16k=3.4151`, `ArXiv 2k->16k=3.9039->3.7625` (`-0.740` vs unnorm `4.503`), `PG-19 16k=3.7136`, `0/72 (0.0%)` collapsed NoPE heads (4/4 audit checks passed, plotted `figures/qkn_125m_gate.png`); archived `9023968` (`9023971` ase RUNNING at iter `3290`, zero NaNs). Passed Tier-1 GPU `run_lm.sh` wrapper smoke for `e003`, deployed immutable `.sha/02db9a2`, and submitted `e003` (350M `lr=1.2e-3` 3-row array `softmax_xs_qkn`, `wstieltjes_q3_d2_xs_qkn`, `aswstieltjes_q3_d2_zi_xs_qkn`, 7x 4:15 segs: `9029439`–`9029445`, `~62 GPU-h` est; `9029439_{0,1,2}` RUNNING).
- 2026-12-13 12:22  e002 `asentmax_zi_xs_qkn` seg-3 audit (`9023971_0` 3.84 h exit `4:0` -> iter `4123`, `restored RNG state` verified at `2757`, `fineweb25B`/`2.5B` tokens verified, step 4000 `train 3.4114 / val 3.4472`, zero NaNs): archived `9023971`, final seg-4 `9023972_0` RUNNING (`647` steps + evals left, `~2.2 h`); mid-run check on `e003` seg-1 (`9029439_{0,1,2}` RUNNING cleanly at iter `460-470`, `31.1-31.7k tok/s`, zero NaNs); waiting on `9023972` and `e003` segments.
- 2026-12-13 14:02  e003 seg-1 audit (`9029439_{0,1,2}` 3.84 h x 3 = `11.52 GPU-h`, exit `4:0`, `fineweb25B`/`2.5B` tokens, 350M `24L x 16H x 1024`, `4.0G` ckpts saved cleanly, zero NaNs): `softmax_xs_qkn` iter `817` (step 750 `4.0088 / 3.9704`), `wstieltjes_q3_d2_xs_qkn` iter `825` (step 750 `4.0248 / 3.9857`), `aswstieltjes_q3_d2_zi_xs_qkn` iter `816` (step 750 `3.9718 / 3.9533`); archived `9029439`, seg-2 `9029440_[0-2]` PENDING (Priority), `e002` `asentmax_zi_xs_qkn` final seg-4 `9023972_0` RUNNING at iter `4720+` (~30 min left); waiting on `9023972` and `e003` segments.
- 2026-12-13 14:44  e002 DONE (`22.66 GPU-h` total): `asentmax_zi_xs_qkn` (`9023972_0`, `2.13 h` exit `0:0`, `13.65 GPU-h` total) passed 4/4 audit checks (`fineweb25B`/`2.5B`, RNG restored at `1369/2757/4123`, zero NaNs, `val@2048=3.3666` gap `+0.0001`), achieving best 125M `val@2048` (`3.3666`), `FW 16k=3.4062`, `PG-19 16k=3.7049`, and `0/72 (0.0%)` collapsed NoPE heads, but QK-Norm over-densified 1.5-entmax at 16k (`mean_NoPE=309.1` keys vs `wst` `90.9`), yielding `ArXiv 2k->16k=3.8820->3.8831` (`+0.121` nats worse than `wstieltjes_q3_d2_xs_qkn` `3.7625`); regenerated `RESULTS.md` and `figures/qkn_125m_gate.png`, archived `9023972`; waiting on `e003` seg-2+ (`9029440`–`9029445`, seg-2 PENDING est `18:07`).
- 2026-12-13 21:22  e003 seg-2 audit (`9029440_{0,1,2}` `3.84+3.85+3.84=11.53 GPU-h`, exit `4:0`, `23.05 GPU-h` cumulative on `e003`, `46.56/100 GPU-h` total): verified `fineweb25B`/`2.5B` tokens, `restored RNG state` at `817/825/816`, `4.0G` ckpts saved cleanly, zero NaNs: `softmax_xs_qkn` iter `1650` (step 1500 `3.5584 / 3.5558`), `wstieltjes_q3_d2_xs_qkn` iter `1666` (step 1500 `3.5737 / 3.5721`), `aswstieltjes_q3_d2_zi_xs_qkn` iter `1613` (step 1500 `3.6006 / 3.6325`); archived `9029440`, waiting on `e003` seg-3+ (`9029441`–`9029445`, seg-3 PENDING Priority est `2026-12-14 00:54`).
- 2026-12-14 03:43  e003 seg-3 audit (`9029441_{0,1,2}` `3.84+3.84+3.84=11.53 GPU-h`, exit `4:0`, `34.58 GPU-h` cumulative on `e003`, `58.09/100 GPU-h` completed / `58.65` incl. in-flight seg 4): verified `fineweb25B`/`2.5B` tokens, `restored RNG state` at `1650/1666/1613`, `4.0G` ckpts saved cleanly, zero NaNs: `softmax_xs_qkn` iter `2468` (step 2250 `3.3906 / 3.4338`; seg-4 step 2500 `3.3818 / 3.4533`), `wstieltjes_q3_d2_xs_qkn` iter `2517` (step 2500 `3.3900 / 3.4616`), `aswstieltjes_q3_d2_zi_xs_qkn` iter `2438` (step 2250 `3.4430 / 3.4526`); archived `9029441`, seg-4 `9029442_{0,1,2}` RUNNING cleanly (`iter 2470–2560`), waiting on segs 4–7 (`9029442`–`9029445`).
- 2026-12-14 07:23  e003 seg-4 audit (`9029442_{0,1,2}` `3.84+3.84+3.84=11.53 GPU-h`, exit `4:0`, `46.11 GPU-h` cumulative on `e003`, `69.62/100 GPU-h` total): verified `fineweb25B`/`2.5B` tokens, `restored RNG state` at `2468/2517/2438`, `4.0G` ckpts saved cleanly, zero NaNs/infs: `softmax_xs_qkn` iter `3282` (step 3250 `3.3458 / 3.3380`), `wstieltjes_q3_d2_xs_qkn` iter `3382` (step 3250 `3.3521 / 3.3432`), `aswstieltjes_q3_d2_zi_xs_qkn` iter `3264` (step 3000 `3.3692 / 3.3530`, step 3250 `3.2759 / 3.3624`); archived `9029442`, waiting on segs 5–7 (`9029443`–`9029445`, seg-5 PENDING Priority est `2026-12-14 14:00`).
- 2026-12-14 18:02  e003 seg-5 partial audit (`9029443_0` `softmax_xs_qkn` `3.84 h` exit `4:0` -> iter `4097`, verified `fineweb25B`/`2.5B` tokens, `data_root=/tmp/fineweb25B`, `restored RNG state` at `3282`, `4.0G` ckpt saved, `nan_inf=0`, step 4000 `3.2255 / 3.2712`; `9029443_1` `wstieltjes_q3_d2_xs_qkn` RUNNING at iter `4140+`, step 4000 `3.2335 / 3.2744`; `9029443_2` `aswstieltjes_q3_d2_zi_xs_qkn` RUNNING at iter `3990+`, step 3750 `3.2569 / 3.2264`): kept `9029443` in `jobs` until `_1`/`_2` finish (~25 min); all 3 rows on track to finish training + 4 evals in seg-6 (`9029444`).
- 2026-12-14 18:45  e003 seg-5 complete audit (`9029443_{0,1,2}` `3.84+3.85+3.85=11.53 GPU-h`, exit `4:0`, `57.64 GPU-h` cumulative on `e003`, `81.15/100 GPU-h` total): verified `fineweb25B`/`2.5B` tokens, `data_root=/tmp/fineweb25B`, `restored RNG state` (`3282`/`3382`/`3264`), `4.0G` ckpts saved cleanly, `nan_inf=0` across all 3 rows: `softmax_xs_qkn` iter `4097` (step 4000 `3.2255 / 3.2712`, `673` left), `wstieltjes_q3_d2_xs_qkn` iter `4241` (step 4000 `3.2335 / 3.2744`, `529` left), `aswstieltjes_q3_d2_zi_xs_qkn` iter `4102` (step 4000 `3.2095 / 3.2598`, `668` left); archived `9029443`, waiting on seg-6 (`9029444`, PENDING Priority; all 3 rows on track to finish training + 4 evals in seg-6) and seg-7 (`9029445`).
- 2026-12-15 09:05  e003 seg-6 partial audit (`9029444_1` `wstieltjes_q3_d2_xs_qkn` `2.76 h` exit `0:0`, `21.98 GPU-h` total) COMPLETE and passed 4/4 audit checks (`fineweb25B`/`2.5B`, RNG restored on all 5 resumes, `nan_inf=0`, equal eval token counts): `val@2048=3.2462` (`train=3.1972`, `gap=+0.0491`), `FW 16k=3.2429`, `ArXiv 2k->4k->16k=3.7092->3.6294->3.4685` (`15k-16k` tail `3.4147`, `-0.740` vs unnorm `4.2087`, `-0.312` vs `e012` best `3.7801`), `PG-19 16k=3.5462`, `0/192 (0.0%)` collapsed NoPE heads (`min=12.93 / mean=61.0`); copied results locally and plotted preliminary `figures/qkn_350m_lengths.png`. Kept `9029444` in `jobs`: `9029444_0` `softmax_xs_qkn` finished training (`val@2048=3.2413`, `gap=+0.0504`, `FW 16k=3.2373`) and is finishing `arxiv`/`pg19` evals (`~7 min` left); `9029444_2` `aswstieltjes_q3_d2_zi_xs_qkn` RUNNING at `iter 4660/4770` (`~50 min` left); seg-7 `9029445` PENDING Dependency.
- 2026-12-15 09:24  e003 seg-6 partial audit (`9029444_0` `softmax_xs_qkn` `3.55 h` exit `0:0`, `22.76 GPU-h` total) COMPLETE and passed 4/4 audit checks (`fineweb25B`/`2.5B`, RNG restored on all 5 resumes, `nan_inf=0`, equal eval token counts): `val@2048=3.2413` (`train=3.1909`, `gap=+0.0504`), `FW 16k=3.2373`, `ArXiv 2k->4k->16k=3.7228->3.7372->4.0812` (`15k-16k` tail `4.3553`), `PG-19 16k=3.6055` (`wstieltjes_q3_d2_xs_qkn` matches `val@2048` within `+0.0049` nats while beating `softmax_xs_qkn` by `-0.6127` nats on ArXiv 16k, `-0.9406` on the `15k-16k` tail, and `-0.0593` on PG-19 16k); copied results locally and regenerated `figures/qkn_350m_lengths.png`. Kept `9029444`/`9029445` in `jobs`: `9029444_2` `aswstieltjes_q3_d2_zi_xs_qkn` RUNNING at `iter 4730/4770` (`~26 min` left incl. evals).
- 2026-12-15 10:05  e003 DONE (`67.37 GPU-h` total; `90.88 / 100 GPU-h` cumulative): `aswstieltjes_q3_d2_zi_xs_qkn` (`9029444_2` `3.43 h` exit `0:0`, `22.64 GPU-h` total) passed 4/4 audit checks (`fineweb25B`/`2.5B`, RNG restored on all 5 resumes, `nan_inf=0`, equal eval token counts): `val@2048=3.2544` (`train=3.2002`, `gap=+0.0542`; `FW 2k=3.2365`), `FW 16k=3.2494`, `ArXiv 2k->4k->16k=3.7163->3.6825->3.5637` (`15k-16k` tail `3.5146`), `PG-19 16k=3.5566`, `0/192 (0.0%)` collapsed NoPE heads (`min=12.40 / mean=58.1`). Plain `wstieltjes_q3_d2_xs_qkn` is the clear 350M winner (`val@2048=3.2462` vs `softmax_xs_qkn` `3.2413`, `ArXiv 16k=3.4685` vs `aswst` `3.5637` and `softmax_xs_qkn` `4.0812`, `PG-19 16k=3.5462`, `0/192` collapsed). Cancelled redundant seg-7 `9029445` (`0.00 h`), archived `9029444`/`9029445`, copied task-2 results locally, regenerated `RESULTS.md` and `figures/qkn_350m_lengths.png`. **PAUSED** per pre-committed post-`e003` gate (`9.12 GPU-h` remaining) for user decision: (a) 64k/128k & NIAH v2 on existing 350M `_qkn` checkpoints within remaining budget, (b) top up budget (+35 h) for `asentmax_zi_xs_qkn` at 350M `lr=1.2e-3`, or (c) multi-seed/merge into `stieltjes_lm`.
