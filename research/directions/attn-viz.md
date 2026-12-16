---
slug: attn-viz
title: Where does attention mass go at 16k? Support size and entropy per head vs position,
  and NoPE attention rows, per map (existing 125M checkpoints)
project: nanogpt
cluster: ascend
status: paused
wake: on_jobs
budget_gpu_hours: 30
spent_gpu_hours: 1.65
max_jobs_in_flight: 8
jobs: []
jobs_archived:
- 8367344
- 8367420
- 8459148
- 8459225
- 8459655
- 8459719
- 8459720
- 8459721
- 8459722
- 8460032
- 8460033
- 8460034
- 8496002
- 8496003
- 8807296
- 8807297
- 8807298
- 8807400
- 8807401
- 8807402
- 8807403
- 8807404
last_wake: '2026-11-29T14:08:00-05:00'
next_id: 9
model: null
effort: null
wakes: 1
---
# Where does attention mass go at 16k?

Frontmatter: `status` active|paused|done; `wake` now|on_jobs; `jobs` in flight, finished ids move to `jobs_archived`
(never delete ids); `budget_gpu_hours` is the only compute limit (dollars autoscale).

## Goal
Figures for the write-up and a mechanism check (proposal section "Attention visualisations"). No training. Checkpoints:
`/fs/scratch/PAS2836/jacktaylor/nanogpt_results/lm1012/125m/{softmax_xs,asentmax_zi_xs,wstieltjes_q3_d2_xs}/lr1.2e-3/ckpt.pt`
(plus the q/d sweep rows if cheap). Two plots per row on ArXiv papers:
(a) support size and entropy per head as a function of query position out to 16k, one curve per head group (ALiBi
vs NoPE); (b) for a few NoPE heads, the attention row at query positions 1k, 4k, 16k, drawn against key position and,
separately, sorted by score gap from the top key with the window threshold marked.

## Theory
`eval_lengths.py --stats_lengths` logs only last-quarter means today. The per-position curve shows whether NoPE heads
sharpen, plateau, or disperse with position and whether that differs between maps. The sorted row shows the window;
the positional row shows whether softmax's dispersed mass lands on the document start (an attention sink) or on
scattered mid-document keys. Counter-argument: with 12 layers x 12 heads the picture may be head-specific and not
summarise; the head-group means in (a) guard against cherry-picking in (b).

## Hypothesis backlog
1. **e001, per-position statistics (~1 GPU-h).** `viz_attention.py`: chunked eager attention (query chunks of 512
   against all keys, fp32, one head at a time, so a 16k x 16k row block never materialises for all heads) on 8 ArXiv
   papers of >= 16k tokens from `data/arxiv_long`; per layer, head, query position: support size (sparse maps: exact
   count of nonzero weights; softmax: number of keys needed for 90 % of mass) and entropy. Save `.npz` per row under
   `$LM_RESULTS/125m/<row>/lr<lr>/attn_stats/`; plot curves averaged over papers, one line per head group, per row,
   on shared axes: `figures/support_vs_position.png`, `figures/entropy_vs_position.png`. Prediction: softmax NoPE
   entropy rises with position through 16k (70 %); windowed Stieltjes NoPE support plateaus below 64 keys (60 %);
   ASEntmax support grows but stays below 256 (55 %).
2. **e002, attention rows (~0.5 GPU-h, same pass if convenient).** Pick the 3 NoPE heads with the largest support
   growth from 2k to 16k in e001 and plot, for each row and for query positions 1k, 4k, 16k: weight vs key position
   (log y) and weight vs rank sorted by score gap, with the window threshold marked for Stieltjes:
   `figures/rows_<row>_L<layer>H<head>.png`. Prediction: softmax's NoPE mass at 16k is dominated by the first
   ~64 keys plus a flat floor (70 %); windowed Stieltjes' support at 16k lies mostly within the last 2k positions
   with a few far keys (60 %).
3. **e003, only if e002 shows a sink:** fraction of mass on the first 64 keys vs query position for every row and
   head group, one PNG. Same pass, no new compute beyond re-reading the `.npz`.

4. **e003-e005 (added 2026-11-09 after the user approved the per-query adaptive window follow-up).** e003: does the
   trained AS window (`aswstieltjes_q3_d2_zi_xs`, trained by `learnable-qd` e001; AS scale s is exactly window d/s)
   flatten NoPE support in n? e004/e005: impose `window = d / (1 + a ln(max(i, 2048)/2048))` on fixed q3/d2's NoPE
   heads at inference, a in [-0.2, 0.2]: does flat support (a > 0) or wider support (a < 0) lower loss past 2k?

## Constraints
- Files the agent may add: `viz_attention.py`, `osc/viz_attention.sbatch`, `research/`. It may not change
  `model.py`, `train.py`, `eval_lengths.py` (import from them; subclass or wrap for weight extraction).
- Checkpoints are read-only. Figures are committed to `research/experiments/attn-viz/figures/` as PNG under 500 KB each;
  `.npz` stay on scratch.
- Per-experiment ceiling: 3 GPU-h; single `nextgen` jobs <= 2 h.
- Report: the PNGs plus one table per row of mean support and entropy at positions 512, 2k, 8k, 16k for each head group.

## Log
- 2026-11-06 09:45 wake 1 (manual): wrote `viz_attention.py`, `osc/viz_attention.sbatch`, `plot_attn.py`; cloned
  `wt/nanogpt/attn-viz`. GPU smoke 8367344 (1 paper x 3 rows, ~0.05 GPU-h): wrapped vs stock loss within 0.0011,
  8/47/11 s per 16k paper (softmax/ASEntmax/wstieltjes q3d2); plots render on the login node with /usr/bin/python3.
  Submitted e001 = array 8367420 (7 rows at lr1.2e-3 x 8 papers, est 0.35 GPU-h), sha 12d868f. e002/e003 need no new
  compute (rows.npz + first64 already saved). Next wake: plot on the login node into
  `/fs/scratch/PAS2836/jacktaylor/attn_viz_figs/`; copying PNGs into this worktree needs local shell write approval
  (blocked this session for `>` / tar into the worktree), so if still blocked, report figures by scratch path.
- 2026-11-06 10:35 wake 2 (jobs 8367420_1..7 COMPLETED, 0.28 GPU-h; spent 0.05 + 0.28 = 0.33): e001 done, 5/7
  predictions hit. NoPE k90 at 16k: softmax 5846, ASEntmax 39, q3/d2 21; every map's NoPE support grows ~1.7-2x from
  2k to 16k (softmax k90 10x), ALiBi heads flat. No sink at 16k (softmax NoPE first64 0.055); sparse NoPE heads
  retrieve scattered far keys (local2k ~0.18). e002 recorded from the same pass (0/2: no sink, support not local).
  e003 closed (conditional on a sink). 26 PNGs copied by scp into `research/experiments/attn-viz/figures/`.
  PAUSED: backlog empty and goal met; nothing further to submit. Report for
  `asentmax/context/reproduction_lm_<MMDD>.md` not written (outside this worktree); e001 tables are ready to paste.
  Suggested follow-up (user decision): per-query adaptive window, target = NoPE support flat in n.
2026-11-09 21:33  user decision: go ahead with suggested follow up
- 2026-11-09 22:15 wake 3 (manual, after the user's go-ahead): the per-query adaptive window already exists as
  `aswstieltjes_q3_d2_zi_xs` (AS scale s = window d/s exactly; trained by learnable-qd e001, gate failed), so tested
  the mechanism training-free on debug-nextgen, 0.49 GPU-h total (spent 0.84 / 30). e003 (8459148, 8459225): its NoPE
  AS scale is ~1.13 at 2k and ~1.14-1.18 at 16k, support still grows 1.73x (fixed q3/d2 1.76x): the learned window has
  no n-dependence. e004/e005 (8459655, 8459719-22, 8460032-34): an imposed NoPE window schedule
  d / (1 + a ln(n/2048)) on fixed q3/d2: tail loss (positions 2k-16k, 8 papers) is minimised at a = 0; flattening
  (a = 0.2, support 34 -> 24) costs +0.020 (8/8 papers), widening (a = -0.2, 34 -> 58) +0.018 (8/8). Within-model
  support elasticity to the window is ~1, not the ~3 of the across-model d sweep. Figures `scale_vs_position.png`,
  `sched_support_loss.png`; e001 position plots now include the AS row. PAUSED: "NoPE support flat in n" is the wrong
  target at 125M, and nothing here justifies a trained n-dependent window run (~19 GPU-h at 125M); that call is the
  user's. Code: `viz_attention.py` gained `scale` stat, `--nope_sched_a`, per-position loss.
- 2026-11-10 interactive (synced 2026-11-29 audit): e006 done (jobs 8496002, 8496003, 0.22 GPU-h; spent 1.04 / 30):
  clean 51M (0 resumes) attention stats match 125M softmax/Stieltjes qualitatively; ASEntmax 51M NoPE support ~10x wider.
  Audit note (2026-11-29): e001-e005 125M checkpoints had fineweb10B + RNG replay contamination, and e003-e005 relied on
  the false identity q*s == window d/s (s^q != 1 in sum w = 1); rerun on clean 125m_fw25_rng before citing 125M figures.
- 2026-11-10 (interactive, synced 2026-11-29): e006 done (jobs 8496002, 8496003; 0.22 GPU-h, total 1.04 / 30): 51M clean (0-resume) attention stats; softmax & Stieltjes match 125M picture, ASEntmax ~10x wider at 51M. AUDIT NOTE (2026-11-29): e001-e005 125M checkpoints had fineweb10B + 2-5.9x RNG replay, and e003-e005 conflated q*s with window d/s (s^q != 1 in root eq); rerun on clean 125m_fw25_rng with true per-row window d(i).
2026-11-29 13:06  user decision: Clean rerun on 125m_fw25_rng (RNG-restored FineWeb 2.5B checkpoints) using pushed HEAD efc4e20 (which merges stieltjes_lm and adds true per-row nope_win_a, exact fp32 AS scaler, weights_only=False, parameterized DATA_FILE/DOC_LEN). Step 1 (e007): run viz_attention.sbatch on debug-nextgen (or nextgen, ~0.5 GPU-h total) with TAG=125m_fw25_rng and ROWS='softmax_xs/lr1.2e-3 asentmax_zi_xs/lr1.2e-3 wstieltjes_q3_d2_xs/lr1.2e-3 aswstieltjes_q3_d2_zi_xs/lr1.2e-3' on ArXiv 16k (STATS_DIR=attn_stats_clean), plus a 2-job debug-nextgen test of true per-row window shrinking nope_win_a=0.1 and nope_win_a=0.2 on wstieltjes_q3_d2_xs/lr1.2e-3 (STATS_DIR=attn_stats_win_a0.1 and attn_stats_win_a0.2) to compare true d/s against query scaling q*s. Write e007.md with predictions before submitting, pull efc4e20 on ascend worktree, submit, and record job IDs.
- 2026-11-29 13:16 wake 4 (manual, after user decision): audited all four `125m_fw25_rng` checkpoints (`fineweb25B`, every resume restored RNG state, val-train +0.021..+0.029; ArXiv 16k: softmax 4.269, asentmax 3.604, q3d2 3.652, as-q3d2 3.619); hardened `osc/viz_attention.sbatch` exit-code propagation and env overrides (sha `c663b2c` atop `efc4e20`); Tier-1 `gpu-run` smoke of `osc/viz_attention.sbatch` from empty dir passed for softmax, entmax+AS, and aswstieltjes+`--nope_win_a=0.1` (`check L=256 diff <= 0.0005`), plus throughput probe of eager per-row solver (~3.5-4.0 min/job). Wrote `e007.md` with pre-registered predictions; checked out `c663b2c` on ascend and submitted on `debug-nextgen` (~0.37 GPU-h est): array `8807296` (1-4, `attn_stats_clean`), `8807297` (`nope_win_a=0.1`), `8807298` (`nope_win_a=0.2`).
- 2026-11-29 13:52 wake 5 (jobs `8807296_1..4`, `8807297`, `8807298` COMPLETED 0:0, 0.36 GPU-h; spent 1.42 / 30): e007 done, 10/12 predictions hit. Clean `125m_fw25_rng` NoPE k90@16k: softmax 5610, asentmax 47.8 (sup 114.8, 2.22x; confirms 51M->125M narrowing is scale, not replay), q3/d2 27.8 (sup 45.1, 1.78x), as-q3/d2 29.2 (sup 46.3, 1.80x; AS scale grows 1.114->1.180 and beats fixed q3/d2 by -0.0245 nats tail loss). True per-row window `nope_win_a` has within-model elasticity `+3.21/+3.14` (overturning e004's ~1.0 from `q*s`): `a=0.1` flattens support (`25.3->24.6`, `0.97x`) at near-neutral tail loss (`+0.0056+-0.0043`, 5/8 worse), while `a=0.2` overshoots (`15.2`, `0.60x`, `+0.0409` 8/8 worse). Rendered 20 PNGs under `figures/125m_clean/`. Tier-1 `gpu-run` smoke passed for `--nope_win_a=-0.05` and `--nope_sched_a=0.1`; submitted e008 (`8807400-8807404` on `debug-nextgen`, sha `e5d8a2f`, ~0.26 GPU-h est): controlled clean head-to-head of `nope_sched_a in {0.1, 0.2}` vs `nope_win_a in {-0.05, 0.05}` plus audited clean `wstieltjes_q3_d1.5_xs/lr1.2e-3`.
- 2026-11-29 14:08 wake 6 (jobs `8807400-8807404` COMPLETED 0:0, 0.23 GPU-h; spent 1.65 / 30): e008 done, 8/10 predictions hit. On the exact same clean `wstieltjes_q3_d2_xs/lr1.2e-3` checkpoint, true per-row window `d(i)` has elasticity `+3.14..+3.28` vs query scaling `q*s` `+0.98` (3.3x gap confirming `s^q != 1`; clean across-model `q3_d1.5` vs `q3_d2` elasticity `+3.43` at 2k, `+2.68` at 16k, ALiBi flat `5.5`). Both `d(i)` and `q*s` collapse onto the same U-shaped `(sup_16k, tail_loss)` frontier with a shallow clean optimum at mild tightening (`sched 0.1`: `sup 37.5`, `-0.0040 +- 0.0019`, 5/8 better; `win 0.05`: `sup 32.7`, `-0.0022 +- 0.0022`, 5/8 better; `sched 0.2`: `sup 32.1`, `-0.0009 +- 0.0034`; `win 0.1` flat `24.6`: `+0.0056`; widening `win -0.05` `64.6`: `+0.0158` 8/8 worse; `win 0.2` `15.2`: `+0.0409` 8/8 worse) — overturning contaminated e004's monotonic penalty while remaining 6x smaller than trained `aswstieltjes` (`-0.0245` nats). Updated 23 PNGs in `figures/125m_clean/` (including 3-panel `win_support_loss.png` and 5-row position/row plots). PAUSED: backlog and 2026-11-29 clean rerun directive complete; next step (write-up vs PG-19/multi-seed check vs trained layer-selective window) is user's call.
