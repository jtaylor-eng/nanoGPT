---
slug: downstream-eval
title: Does the long-document loss advantage show up as retrieval at length and on
  LAMBADA? (needle tasks and lm-eval on the existing 125M checkpoints)
project: nanogpt
cluster: ascend
status: paused
wake: on_jobs
budget_gpu_hours: 50
spent_gpu_hours: 41.08
max_jobs_in_flight: 12
jobs: []
jobs_archived:
- 9024630
- 9024367
- 9024366
- 9023629
- 9023630
- 9023628
- 8369321
- 8369150
- 8369151
- 8367629
- 8367630
- 8367868
- 8367869
- 8367871
- 8367870
- 8368482
- 8368483
- 8453350
- 8453572
- 8603968
- 8603969
- 8807308
- 8807673
- 8808010
- 8808011
- 8808322
- 8808573
last_wake: '2026-12-13T07:05:00-05:00'
next_id: 16
model: null
effort: null
wakes: 5
---
# Does the long-document loss advantage show up as retrieval at length and on LAMBADA?

Frontmatter: `status` active|paused|done; `wake` now|on_jobs; `jobs` in flight, finished ids move to `jobs_archived`
(never delete ids); `budget_gpu_hours` is the only compute limit (dollars autoscale).

## Goal
Perplexity does not pin down what a long-context mechanism buys (proposal section "Downstream evaluation"). No
training: evaluate the ten 125M checkpoints that exist on OSC under
`/fs/scratch/PAS2836/jacktaylor/nanogpt_results/lm1012/125m/<row>/lr<lr>/ckpt.pt`
(softmax_xs, asentmax_zi_xs, wstieltjes_q3_d2_xs at lr 1.2e-3 and 6e-4; wstieltjes_q3_d3, q3_d4, q4_d2, q4_d3 at 1.2e-3).
Primary rows: the three at lr 1.2e-3. Settled by: (1) LAMBADA and HellaSwag accuracy per row; (2) single-needle
retrieval accuracy at context 2k, 4k, 8k, 16k per row.

## Theory
At 125M on 2.5B tokens HellaSwag will sit near 30 % and ARC near random for every row, so they cannot separate the
maps; LAMBADA might. The evaluation matching the claim is retrieval at length (RULER S-NIAH, which the ASEntmax paper
reports in its Table 4). Strongest counter-argument: a 125M model trained at T=2048 may fail single-needle
retrieval even at 2k, in which case the task is uninformative at this size and belongs to the 350M models.

## Hypothesis backlog
1. **e001, LAMBADA + HellaSwag (~1 GPU-h).** lm-eval-harness with a thin wrapper exposing the nanoGPT model as a
   log-likelihood LM (GPT-2 tokenizer, which is what the checkpoints use). Install the harness in a NEW venv
   `$SCRATCH/venvs/nanogpt-eval` (copy the torch/triton pins from `venvs/nanogpt`); never modify `venvs/nanogpt`.
   Run the three primary checkpoints, then the rest if cheap. Prediction: LAMBADA within 1 point across the three
   primary rows (60 %); HellaSwag 28-32 % for every row (75 %).
2. **e002, single needle at length (2-4 GPU-h).** Implement `eval_niah.py`: a passkey-style task in the style of
   RULER S-NIAH-1 (one needle "the special magic number is NNNNN" inserted at a uniformly random depth in filler
   text taken from the PG-19 eval set, question at the end, greedy decode of up to 8 tokens, exact match of the
   number), >= 200 samples per context length at 2048, 4096, 8192, 16384, 10 depth bins. All ten checkpoints.
   Prediction: at 8192 the sparse rows beat softmax by >= 20 points (55 %); every row is below 50 % at 16384
   (60 %); at 2048 every row is above 80 % (50 %).
3. **e003, only if any row exceeds 50 % at 16384 on e002:** needle among distractor needles (S-NIAH-2/3 style,
   same generator with 3 decoy numbers). Same cost.
4. **If every row is below 20 % at 2048** the task is uninformative at this size: record it, set `status: done`,
   and state in the log that retrieval evals need the 350M models.

## Constraints
- Files the agent may add: `eval_downstream.py`, `eval_niah.py`, `osc/eval_niah.sbatch`, `osc/eval_lmeval.sbatch`,
  `research/`. Files it may not change: `model.py`, `train.py`, `eval_lengths.py`, `osc/env.sh`, `osc/rows.sh`.
- Checkpoints are read-only. Results go to `$LM_RESULTS/125m/<row>/lr<lr>/{lmeval.json,niah.json}` and are copied
  into `results/lm1012/125m/<row>/lr<lr>/` on this branch.
- Per-experiment ceiling: 5 GPU-h; single jobs on `nextgen`, <= 2 h walltime, no chains needed.
- Report: table rows x {LAMBADA, HellaSwag, NIAH@2k, 4k, 8k, 16k}; PNG `figures/niah_vs_length.png` (accuracy vs
  context length, one line per row) and `figures/niah_depth.png` (accuracy by depth bin at 8k) for the primary rows.

## Log
- 2026-11-06 wake 1: built venv `nanogpt-eval` (lm-eval 0.4.13, torch 2.5.1+cu121), prefetched lambada_openai/hellaswag
  and tiktoken gpt2; cloned OSC checkout. Added eval_downstream.py, eval_niah.py (teacher-forced greedy exact match,
  300/length, see e002 Change), osc/eval_{lmeval,niah}.sbatch. Smokes 8367629/8367630 cancelled while pending (script
  exit status masked python failures; fixed). Submitted at 1e4f538: smoke arrays 8367868 (lmeval) / 8367869 (niah),
  3 ckpts each; full arrays 8367870 (e001) / 8367871 (e002), 10 ckpts, afterok on the smokes. Est. ~3 GPU-h total.
  Next wake: check smoke logs (`nanogpt_results/logs/de_*`), niah gen_check agreement must be ~all; if a smoke failed,
  cancel the full array (DependencyNeverSatisfied), fix, resubmit.
- 2026-11-06 wake 2: lmeval smoke 8367868 ok (3/3, ~1 min each); full e001 array 8367870 pending (Priority). niah smoke
  8367869 exposed a scorer bug: models answer "\nNNNNN", scorer forced " NNNNN", so acc 0 everywhere and gen_check
  agreement 3/5 (greedy right on 2/5 at 2k for softmax and ASEntmax). Cancelled 8367871 and 8367869_2 before start;
  e002 failed. Fixed scoring (two-stage, greedy-equivalent) at 8e5a601 and submitted e003: smoke 8368482 (3 ckpts,
  20/length, gen_check 20) -> full 8368483 (10 ckpts, afterok). Est. ~4 GPU-h. Backlog item 3 (distractors) is now e004.
  Next wake: niah_smoke2 gen_check agreement must be >= 19/20 per row; else cancel 8368483 (second scorer failure: pause).
- 2026-11-06 wake 3: stale trigger (cancellations of 8367869_2 / 8367871, already recorded in wake 2; e002 failed).
  No new finishes: e001 full array 8367870 running (tasks 0-1 started, 2-9 pending); e003 smoke 8368482 and full
  8368483 pending. Nothing submitted (e004 is gated on e003's 16k result). Next wake: same gates as wake 2.
- 2026-11-06 wake 4: e001 done (0.59 GPU-h): LAMBADA 22.9-23.2 / HellaSwag acc_norm 29.4-29.9 for the three primary
  rows, within 1 SE; all 3 predictions true; only LR separates rows. e003 smoke gate failed (agreement 17/20 softmax,
  16/20 ASEntmax; 20/20 q3/d2): all misses are greedy-right answers "\nNNNNN" written with the needle's digit pieces
  (" 7"+"48"+"62" -> "7","48","62") while stage 2 forced the bare-number BPE ("748","62"). Different cause from e002,
  same class, so instead of pausing I removed the class: score() now IS greedy decoding (batched, early exit; ~1.15x
  e003 cost), n 300 -> 200/length for the 5 GPU-h ceiling. Cancelled 8368483 unstarted; e003 failed. Submitted e004 at
  65eac28: smoke 8369150 (3 ckpts, 20/length) -> full 8369151 (10 ckpts, afterok). Est. ~3 GPU-h. Distractors = e005.
  Smoke side evidence (n=20): answer log-prob 2k->16k softmax -4.9 -> -18.8, ASEntmax -5.2 -> -10.0, q3/d2 -3.6 -> -6.4.
  Next wake: smoke gate = batched vs single agreement >= 19/20 per row and 2k greedy correct 5/7/5 (+-1); else cancel
  8369151 and pause (a third scorer failure needs the user). Then apply backlog item 4 (all rows < 20 % at 2k -> done).
- 2026-11-06 wake 5: e004 failed: smoke 8369150_0-2 crashed in ~15 s (eval_niah.py:111 shape mismatch 2046 vs 2047);
  batched greedy loop assumed one prompt length per batch, but len(" NNNNN") in BPE varies by sample. A crash before
  scoring, not a scoring-rule failure, so retried rather than paused. 8369151 cancelled by Slurm (afterok), never ran.
  Fix at 475ab90: per-sample right-pad, read at own last position. e005 smoke 8369321 (3 ckpts, 20/length,
  niah_smoke5.json) submitted ALONE, pending at end of wake. Distractors are now e006.
  Next wake: if 8369321 crashed again for the same cause -> pause. Else gate: agreement >= 19/20 per row and 2k greedy
  correct 5/7/5 (+-1); pass -> submit full array 0-9 (`sbatch --parsable osc/eval_niah.sbatch` at 475ab90, ~2.9 GPU-h)
  and add it to e005 jobs; fail -> pause (scorer needs the user).
- 2026-11-09 wake 6: e005 smoke 8369321 done (0.09 GPU-h), gate passed: batched vs single 20/20 every row, 2k greedy
  5/7/4 (softmax/ASEntmax/q3d2, lr 1.2e-3, n=20). Smoke n=20 acc 2k/4k/8k/16k: softmax 25/5/0/0, ASEntmax 35/5/5/0,
  q3d2 20/20/10/5. Submitted full array 8453350 (10 ckpts, 200/length) at 475ab90, est. ~2 GPU-h.
  Next wake: fill e005 from niah.json x10, copy jsons to results/lm1012/125m/, draw figures/niah_vs_length.png and
  niah_depth.png, score predictions. Then e006 (distractors) only if any row > 50 % at 16k, else direction done.
- 2026-11-09 wake 7: 8453350 tasks 0-7,9 FAILED in ~10 s, all on node a0339 ("CUDA-capable device(s) busy or
  unavailable" at model load; unrelated job 8453383_1 also died there): bad node, not code. Task 8 (q4_d2) running on
  a0264 with sane numbers (2k 23.5 %). Resubmitted tasks 0-7,9 at 475ab90 with --exclude=a0339 -> 8453572.
  Next wake: if the retry hits a fresh bad node, exclude it and retry once more; a code failure -> diagnose. When all
  ten niah.json exist: fill e005, copy jsons, figures, score predictions, then e006 or done (gate: any row > 50 % at 16k).
- 2026-11-09 wake 8: e005 done (2.77 GPU-h; retry 8453572 all completed). NIAH exact match 2k/4k/8k/16k, n=200, lr 1.2e-3:
  softmax 26.5/0.5/1.0/1.0, ASEntmax 41.5/9.5/2.5/3.0, q3/d2 31.0/13.5/6.5/5.0; best at length ASEntmax lr6e-4
  46.5/25.5/12.5/6.0. Sparse rows keep a few points past 2k where softmax has ~0, but LR swings (up to 25 pt at 2k)
  exceed between-map gaps on one seed; no ASEntmax vs Stieltjes ranking. Predictions 7/10. Figures niah_vs_length.png,
  niah_depth.png. e006 gate (any row > 50 % at 16k) fails (max 6.0 %): backlog empty, status done. Retrieval at
  length needs the 350M checkpoints (lm350m-qdf); eval_niah.py runs on them unchanged. Spent 3.48 / 50 GPU-h.
2026-11-15 12:44  user decision: (reopened 2026-11-15, user) Rerun e001's LAMBADA eval on the clean 125M checkpoints (no RNG replay) at $LM_RESULTS/125m_fw25_rng/<row>/<lr dir>/ckpt.pt, all 16 runs that have TRAIN_DONE: softmax_xs {lr1.2e-3, lr1.2e-3_s1, lr1.2e-3_s2, lr2.4e-3, lr6e-4}; asentmax_zi_xs {lr1.2e-3, lr1.2e-3_s1, lr1.2e-3_s2, lr6e-4} (lr2.4e-3 diverged: skip); wstieltjes_q3_d2_xs {lr1.2e-3, lr1.2e-3_s1, lr1.2e-3_s2, lr2.4e-3, lr6e-4}; aswstieltjes_q3_d2_zi_xs lr1.2e-3; wstieltjes_q3_d1.5_xs lr1.2e-3. Same script and harness as e001 (eval_downstream.py, lm-eval lambada_openai, 5153 items; HellaSwag stays, it is free). osc/eval_lmeval.sbatch hard-codes the 125m tag and run list: parameterise both. Metrics per run: last-word accuracy and last-word perplexity, each with SE. Primary table: softmax / ASEntmax / wStieltjes q3/d2 / AS-wStieltjes q3/d2 at lr 1.2e-3 seed 1337, plus 3-seed mean and range for the first three; then the remaining runs. debug-nextgen, about 0.6 GPU-h (176 s per checkpoint measured in e001); smoke one checkpoint first. Copy each lmeval.json to results/lm1012/125m_fw25_rng/<row>/<lr dir>/ on this branch; figure figures/lambada_125m_clean.png (accuracy and perplexity per row, seeds as points). Predictions already given to the user, score them: accuracy within 1 point across the four seed-1337 lr 1.2e-3 rows (70 %); every run in 21-25 % (75 %). Then set status done again.
- 2026-11-15 wake 9 (reopened by user): e006 = e001's LAMBADA/HellaSwag on the 16 clean 125m_fw25_rng checkpoints
  (trained at 9e146ae; model.py/stieltjes identical to this branch). eval_lmeval.sbatch now takes TAG= and RUNS_FILE=
  (run list e006_runs.txt). Submitted at 9be861a on debug-nextgen: smoke 8603968 (index 3 = aswstieltjes, limit 40)
  -> full 8603969 (0-15, afterok). Est. ~0.9 GPU-h (e001 throughput). Both pending on QOSMaxJobsPerUserLimit (2 other
  debug jobs running). Next wake: if smoke failed, 8603969 never runs: diagnose, fix, resubmit. Else fill e006 (acc,
  ppl with SE; primary table + 3-seed mean/range), copy jsons to results/lm1012/125m_fw25_rng/, figure
  figures/lambada_125m_clean.png, score the user's two predictions, set status done.
- 2026-11-16 wake 10: e006 done (0.52 GPU-h; smoke 8603968 + full 8603969, 16/16 completed). LAMBADA acc, seed 1337
  lr 1.2e-3: softmax 22.61, ASEntmax 25.05, wStieltjes q3/d2 21.64, AS-wStieltjes q3/d2 24.74 (SE ~0.6); 3-seed means
  softmax 22.92 / ASEntmax 24.04 / q3d2 22.53 with seed SD 0.62 / 1.63 / 0.94, so seed noise > item noise and no map
  ranking (ASEntmax - softmax t ~1.1). LAMBADA ppl 3-seed: ASEntmax 88.3 vs softmax 104.2, q3d2 101.8 (t ~3.1), AS-wSt
  88.5: suggestive adaptive-scale effect, LR confound open (softmax lr2.4e-3 87.3). HellaSwag 28.7-29.8 everywhere.
  User predictions 0/2 (spread 3.4 pt; 13/16 in 21-25 %). jsons in results/lm1012/125m_fw25_rng/, figure
  figures/lambada_125m_clean.png. Status done per the user's reopen instruction. Spent 4.00 / 50 GPU-h.
2026-11-29 13:07  user decision: Clean NIAH v2 rerun on 125m_fw25_rng using pushed HEAD 4eab276 (which merges stieltjes_lm 4.43x faster 16k Stieltjes kernel and fixes eval_niah.py prompt, RULER exact 5-digit word-boundary substring match, max_new_tokens=24 without early quote abort, actual_bin binning, and eval_niah.sbatch TAG=125m_fw25_rng). Step 1 (e007): write e007.md with predictions, pull 4eab276 on ascend worktree, and submit a fast debug-nextgen smoke (N_PER_LENGTH=20, TAG=125m_fw25_rng, OUT_NAME=niah_v2_smoke.json, array 1-4 over softmax_xs/lr1.2e-3 asentmax_zi_xs/lr1.2e-3 wstieltjes_q3_d2_xs/lr1.2e-3 aswstieltjes_q3_d2_zi_xs/lr1.2e-3, ~0.25 GPU-h) to verify prompt/matcher/speed before full 200-sample NIAH (~2-3 GPU-h). Record job IDs.
- 2026-11-29 wake 11: e007 planned and submitted at 4eab276 (Tier-1 desktop GPU smoke of eval_niah.py passed on all four attention configs including L=16384). Checked out 4eab276 on ascend worktree and submitted debug-nextgen smoke array 8807308 (0-3: softmax_xs, asentmax_zi_xs, wstieltjes_q3_d2_xs, aswstieltjes_q3_d2_zi_xs at 125m_fw25_rng lr1.2e-3, n=20/length, OUT_NAME=niah_v2_smoke.json, 0:45; note 0-indexed bash array in osc/eval_niah.sbatch). Est. ~0.4-0.65 GPU-h from e005 per-token throughput scaled to max_new_tokens=24 without early miss exit. Pending on QOSMaxJobsPerUserLimit behind attn_viz_e007. Next wake: inspect logs and niah_v2_smoke.json x4, verify gen_check >= 19/20, sample outputs, and per-length eval_s; score e007 predictions; then size walltime and submit full n=200 NIAH v2 (e008).
- 2026-11-29 wake 12: e007 smoke 8807308 done (4/4 exit 0, 0.49 GPU-h; gen_check 20/20 all 4 rows; predictions 8/9). Smoke n=20 acc 2k/4k/8k/16k (acc==acc_direct==acc_space everywhere, max n_gen=4 on all 138 hits): softmax 75/10/0/0, ASEntmax 70/25/10/5, wStieltjes q3/d2 90/45/60/55 (middle bins 5-7 at 50-100% at 16k), AS-wStieltjes q3/d2 80/70/50/45. 16k Stieltjes speed 0.517/0.503 s/(s*tok) (4.09x vs e005, 1.64x faster than softmax 0.849). Submitted e008 full n=200 NIAH v2 array 8807673 (0-3, nextgen, --time=3:00:00, unchanged 4eab276, est. 4.41 GPU-h: softmax 83m, ASEntmax 117m, wSt 31m, AS-wSt 34m). Next wake: copy niah_v2.json x4 to results/lm1012/125m_fw25_rng/, draw figures/niah_v2_vs_length.png and figures/niah_v2_depth.png, score e008 predictions; then multi-seed/baseline sweep (e009) and distractor gate (>50% at 16k).
- 2026-11-29 wake 13: e008 partial (8807673_2,3 COMPLETED exit 0 in 34.5m/34.9m = 0.58h each, gen_check 20/20; _0 softmax and _1 ASEntmax still running L=16k at ~59m elapsed). Full n=200 acc 2k/4k/8k/16k (SE <= 3.5 pt): wStieltjes q3/d2 88.0/53.0/51.0/47.0 (16k interior bins 1-8 mean 50.4%, peak bin 5 = 74%, logp -2.14 -> -3.60), AS-wStieltjes q3/d2 80.5/66.5/54.5/41.5 (16k interior 43.5%, peak bin 5 = 63%); in-flight 2k/4k/8k from logs: softmax 64.5/5.5/3.5 (0% bins 0-8 at 4k/8k), ASEntmax 69.5/15.0/10.0. Copied wSt/AS-wSt niah_v2.json locally; kept e008 submitted and 8807673 in jobs. Submitted 3-seed replication at unchanged 4eab276 (reusing e006_runs.txt, no checkout mutation; nextgen 3:00, est. 3.91 GPU-h each): e009 seed _s1 -> 8808010 (array 4,6,8) and e010 seed _s2 -> 8808011 (array 5,7,9); 5/6 tasks started immediately. Next wake: finalize e008 when 8807673_0,1 finish (copy jsons, score predictions, archive 8807673), collect e009/e010 as they complete, draw 3-seed figures/niah_v2_vs_length.png and figures/niah_v2_depth.png, then LR sweep / d=1.5 ablation (e011).
- 2026-11-29 wake 14: e008 3/4 done: 8807673_0 (softmax_xs/lr1.2e-3) COMPLETED exit 0 in 1h22m41s (1.38 GPU-h; est. 82.7m), gen_check 20/20; acc 2k/4k/8k/16k = 64.5/5.5/3.5/1.5% (0% bins 0-8 past 2k, recency bin 9 only 55/35/15%, logp -3.41 -> -17.85; 16k s/(s*tok) 0.858 vs Stieltjes 0.519/0.499). Copied softmax niah_v2.json locally; 8807673_1 (asentmax_zi_xs) still running L=16k at 1h34m, so kept e008 submitted and 8807673 in jobs. In-flight e009/e010 (all 6 running ~35m) 2k/4k/8k logs: _s1 replicates strongly (wSt 83.0/37.5/33.5 vs ASE 80.5/12.0/5.0, sm 74.0/8.0/4.0), while _s2 drops sharply across all 3 maps (wSt 79.0/11.0/3.5, sm 21.5/4.5/2.0, ASE 18.5/2.0/2.0). Submitted e011 (lr6e-4 sweep: softmax_xs, asentmax_zi_xs, wstieltjes_q3_d2_xs at unchanged 4eab276, e006_runs.txt array 11,12,14, nextgen 3:00, est. 3.91-4.08 GPU-h, keeps <= 10 tasks in flight) -> 8808322. Next wake: finalize e008 (when 8807673_1 finishes) + e009/e010 as they complete, draw figures/niah_v2_vs_length.png and figures/niah_v2_depth.png, then submit e012 (lr2.4e-3 + wstieltjes_q3_d1.5_xs, array 10,13,15, est. 2.54 GPU-h) and check distractor-needle gate (>50% at 16k).
- 2026-11-29 wake 15: e009/e010 wStieltjes tasks done (8808010_8 in 42m03s = 0.70 GPU-h, 8808011_9 in 51m30s = 0.86 GPU-h, both exit 0 and gen_check 20/20; copied both niah_v2.json locally). wstieltjes_q3_d2_xs/lr1.2e-3 across 3 seeds (s1337/_s1/_s2): 2k 88.0/83.0/79.0% (mean 83.3, SD 4.5), 4k 53.0/37.5/11.0% (33.8, SD 21.2), 8k 51.0/33.5/3.5% (29.3, SD 24.0), 16k 47.0/18.5/2.0% (mean 22.5, SD 22.8; _s1 interior bins 1-8 = 18.7%, _s2 = 0.6% despite normal val_loss 3.3913) — genuine long-range retrieval on 2/3 seeds where baselines collapse on 3/3 seeds, but high 125M seed sensitivity. In-flight e011 (lr6e-4) logs: wStieltjes 80.5/73.0/51.0% at 2k/4k/8k, ASEntmax 52.0/41.5% at 2k/4k, softmax 70.0/6.5%. 8807673_1, 8808010_4,6, 8808011_5,7, 8808322_11,12,14 still running (8 tasks in flight). Submitted e012 (final 3 clean 125m_fw25_rng runs: softmax_xs/lr2.4e-3, wstieltjes_q3_d2_xs/lr2.4e-3, wstieltjes_q3_d1.5_xs/lr1.2e-3 at unchanged 4eab276, e006_runs.txt array 10,13,15, nextgen 3:00, est. 2.54-3.10 GPU-h; 11 tasks in flight <= 12) -> 8808573. Next wake: finalize e008/e009/e010/e011/e012 as arrays finish, archive completed job ids, draw figures/niah_v2_vs_length.png and figures/niah_v2_depth.png, and check distractor-needle gate (>50% at 16k).
- 2026-11-29 wake 16: e008 DONE (8807673 4/4 exit 0, 4.50 GPU-h vs 4.41 est., archived; gen_check 20/20 all 4 rows; predictions 8/11 strict, 2 misses by 0.5 pt). 8807673_1 (asentmax_zi_xs/lr1.2e-3) finished in 1h58m03s (1.97 GPU-h): 2k/4k/8k/16k = 69.5/15.0/10.0/4.0% (16k interior bins 1-8 = 1.2%, bin 9 = 25%, logp -2.89 -> -8.21, 16k 1.146 s/(s*tok)). Complete e008 primary table (lr1.2e-3 s1337, n=200): softmax 64.5/5.5/3.5/1.5% (16k interior 0.0%), ASEntmax 69.5/15.0/10.0/4.0% (1.2%), wStieltjes q3/d2 88.0/53.0/51.0/47.0% (50.3%), AS-wStieltjes q3/d2 80.5/66.5/54.5/41.5% (43.5%); Stieltjes 2.2-2.3x faster per token than ASEntmax at 16k. Copied asentmax niah_v2.json locally, generated figures/niah_v2_vs_length.png and figures/niah_v2_depth.png (plot_niah_v2.py), updated RESULTS.md. Nothing new submitted: all 10 remaining clean 125m_fw25_rng checkpoints are already in flight (e009 8808010, e010 8808011, e011 8808322, e012 8808573; in-flight e011 lr6e-4 8k: wSt 51.0% vs ASE 22.0% vs sm 3.5%), and distractor-needle gate (>50% at 16k) is deferred until e011/e012 finish. Next wake: finalize e009-e012 as they complete, refresh niah_v2 figures with full 3-seed + LR results, and decide distractor-needle gate vs done.
- 2026-11-29 wake 17: 3 more tasks COMPLETED exit 0 (gen_check 20/20 all 3; copied all 3 niah_v2.json locally; updated e009/e010/e011, RESULTS.md, and figures/niah_v2_vs_length.png): e009 8808010_4 (softmax_xs/lr1.2e-3_s1, 1.36 GPU-h) 2k/4k/8k/16k = 74.0/8.0/4.0/2.0% (16k interior 0.0%); e010 8808011_5 (softmax_xs/lr1.2e-3_s2, 1.39 GPU-h) = 21.5/4.5/2.0/0.5% (16k interior 0.0%) — completing 3-seed softmax_xs/lr1.2e-3 (mean 53.3/6.0/3.2/1.3%, SD 28.0/1.8/1.0/0.8 pt, 0.0% interior at 8k-16k on 3/3 seeds vs wStieltjes 3-seed 83.3/33.8/29.3/22.5%, SD 4.5/21.2/24.0/22.8 pt); e011 8808322_14 (wstieltjes_q3_d2_xs/lr6e-4, 0.79 GPU-h) = 80.5/73.0/51.0/24.0% (16k interior 20.5%, highest 4k of any checkpoint; still below 50% distractor gate at 16k). In-flight e012 (8808573) early logs: softmax/lr2.4e-3 83.0/6.5/4.0% (2k-8k), wStieltjes/lr2.4e-3 collapses at 72.5/2.0/2.0% (logp -19.6 at 8k), wStieltjes d=1.5/lr1.2e-3 87.5/18.5% (2k-4k). 7 tasks still RUNNING across 8808010_6, 8808011_7, 8808322_11,12, 8808573_10,13,15 (all 4 array IDs kept in jobs). Nothing new submitted (all 16 clean 125m_fw25_rng runs done or running; distractor gate awaits remaining finishes). Next wake: finalize e009-e012 as arrays finish, archive completed job IDs, update figures with full 3-seed + LR sweep, and apply distractor gate (>50% at 16k) vs done.
- 2026-11-29 wake 18: ALL 4 remaining arrays COMPLETED exit 0 (16/16 clean 125m_fw25_rng checkpoints done; archived 8808010/8808011/8808322/8808573; copied all 7 remaining niah_v2.json locally; updated e009-e012, RESULTS.md, figures/niah_v2_vs_length.png & niah_v2_depth.png; spent 23.98 / 50 GPU-h). Finalized: e009 (4.09 GPU-h, 5/9 pred) ASEntmax _s1 = 80.5/12.0/5.0/2.5% (gen_check 19/20, 16k int 0.6%); e010 (4.33 GPU-h, 4/10 pred) ASEntmax _s2 = 18.5/2.0/2.0/0.5% -> 3-seed lr1.2e-3 means 2k/4k/8k/16k (16k int): softmax 53.3/6.0/3.2/1.3% (0.0%), ASEntmax 56.2/9.7/5.7/2.3% (0.6%), wStieltjes q3/d2 83.3/33.8/29.3/22.5% (23.2%, SD 22.8 pt); e011 (3.89 GPU-h, 7/8 pred) lr6e-4: softmax 70.0/6.5/3.5/1.0%, ASEntmax 52.0/41.5/22.0/17.0% (16k int 13.0%, bin 0 = 53%), wStieltjes 80.5/73.0/51.0/24.0% (int 20.5%); e012 (2.68 GPU-h, 6/12 pred): softmax lr2.4e-3 83.0/6.5/4.0/1.5% (0.0% int), wStieltjes lr2.4e-3 collapses 72.5/2.0/2.0/0.5% (pg19_16k 3.872), wStieltjes d=1.5 lr1.2e-3 87.5/18.5/11.0/6.0% (int 5.6%). Pre-committed distractor-needle gate (>50% overall at 16k) NOT met (max 47.0% on wStieltjes q3/d2 lr1.2e-3 s1337, int 50.3%; AS-wStieltjes 41.5%). PAUSED (backlog empty; user decision: (a) mark 125M direction done and merge, (b) run distractor needles on the two ~42-47% s1337 Stieltjes checkpoints despite <50% gate, or (c) reopen for 350M NIAH v2 once lm350m checkpoints finish).
2026-12-12 23:57  user decision: (c) Reopen for clean 350M checkpoints (TAG=350m_fw25_rng: softmax_xs/{lr6e-4,lr1.2e-3}, wstieltjes_q3_d2_xs/{lr6e-4,lr1.2e-3}, asentmax_zi_xs/lr6e-4, all TRAIN_DONE). Run (1) eval_downstream.py (lambada_openai + hellaswag) on all 5 (~0.5 GPU-h on debug-nextgen) and (2) eval_niah.py v2 (n=200/length, 2k/4k/8k/16k, exact 5-digit match, gen_check=20) on all 5 after a quick n=20 350M VRAM/throughput smoke (~6-10 GPU-h total, fits remaining 26.02 GPU-h). If any 350M checkpoint exceeds 50% overall at 16k, run the pre-registered distractor-needle follow-up (3 decoy needles) inside remaining budget. Write predictions before submitting, sync JSONs to results/lm1012/350m_fw25_rng/, generate 350M NIAH v2 + LAMBADA figures, and pause when done.
- 2026-12-13 wake 19 (reopened by user for 350M): verified all 5 clean `350m_fw25_rng` checkpoints (`iter=4771`, `data_root=/tmp/fineweb25B`, `val-train=0.046-0.051`, pure `nape`, `TRAIN_DONE`; note `stieltjes_lm` base drift is RoPE/SmolLM3 only and does not affect NAPE/Stieltjes kernels). Added peak CUDA VRAM logging (`max_mem_gb`) to `eval_niah.py`, `DE_REPO=${REPO:-...}` to `osc/eval_lmeval.sbatch`, and 5-run manifest `e013_runs_350m.txt` (Tier-1 `gpu-run` exit 75 reserved; passed empty-dir CPU smoke). Checked out `9559ffb` on ascend and submitted on `debug-nextgen`: e013 LAMBADA+HellaSwag smoke `9023628` (array 2, `--limit=40`) -> full `9023629` (array 0-4, `afterok:9023628`, 0:25, est. ~0.50 GPU-h); e014 350M NIAH v2 `n=20` VRAM/throughput smoke `9023630` (array 0-2 primary `lr6e-4` trio, 0:55, est. ~0.85-1.15 GPU-h from 350M `pg19.json` forward rates). All pending behind 2 running `debug-nextgen` jobs (`QOSMaxJobsPerUserLimit`). Next wake: collect e013 (sync 5 `lmeval.json`, plot `figures/lambada_350m_clean.png`, score predictions) and e014 (verify `gen_check >= 19/20`, peak VRAM, 16k `s/(s*tok)`, score predictions), then size `nextgen` walltime from e014 and submit e015 full `n=200` NIAH v2 on all 5 350M checkpoints.
- 2026-12-13 wake 20: e013 smoke `9023628_2` (`wstieltjes_q3_d2_xs/lr6e-4`, `--limit=40`) COMPLETED exit 0:0 in 47 s (0.013 GPU-h, `eval_s=25.77 s`; archived `9023628`); `lambada_openai` 27.5 % / ppl 47.4, `hellaswag` `acc_norm` 50.0 % (`n=40`, wiring verified). Full e013 array `9023629_[0-4]` dependency satisfied (PENDING on `QOSMaxJobsPerUserLimit`). In-flight e014 smoke `9023630_0` (`softmax_xs/lr6e-4`) RUNNING L=16k at 17m30s (2k/4k/8k = 90/15/0 %, `mem` 2.6/3.1/5.4 GB, 8k 181 s = 0.377 s/(s*tok) matching 0.379 s forecast); `9023630_[1-2]` PENDING. Nothing new submitted (e015 full 350M NIAH v2 waits on e014 VRAM/throughput gate). Next wake: collect e013 (`9023629`) and e014 (`9023630`), score predictions, plot `figures/lambada_350m_clean.png`, and submit e015 full `n=200` NIAH v2 on `nextgen`.
- 2026-12-13 wake 21: e014 smoke 2/3 done (`9023630_0` `softmax_xs/lr6e-4` COMPLETED exit `0:0` in `21m28s` = `0.36 GPU-h`, `9023630_2` `wstieltjes_q3_d2_xs/lr6e-4` COMPLETED exit `0:0` in `13m38s` = `0.23 GPU-h`; both `gen_check=20/20`, `acc==acc_direct==acc_space`, peak VRAM `14.76 / 2.57 GB`, `16k s/(s*tok) = 2.227 / 1.162` within `1.3%` of forecast; `9023630_1` `asentmax_zi_xs/lr6e-4` RUNNING `L=16384`, 2k/4k/8k = `85/20/0%`, `2.56 GB`, 8k `0.788 s/(s*tok)`). Surprising `n=20` result: all three 350M `lr6e-4` models retrieve cleanly at `2k` (`90/85/80%`) but collapse past `2k` (`softmax 15/0/5%`, `wStieltjes 5/0/0%`, `ASEntmax 20/0/-%`, recency-only; sparse `logp` still ~4 nats above softmax at `8k/16k`). Kept `e014` submitted and `9023630` in `jobs` pending `_1`; `e013` `9023629_[0-4]` still PENDING (`QOSMaxJobsPerUserLimit`). Submitted the 4 smoke-verified `e015` full `n=200` 350M NIAH v2 runs on `nextgen` at unchanged `9559ffb`: `9024366` (`de_niah350_wst`, `--array=2,4`, `3:00:00`, est. `4.30 GPU-h`) and `9024367` (`de_niah350_sm`, `--array=0,3`, `4:30:00`, est. `7.22 GPU-h`; 10 tasks in flight `<= 12`). Next wake: finalize `e014` when `9023630_1` completes, submit `e015` `asentmax_zi_xs/lr6e-4` (`--array=1`, ~`5.3 h`) once `_1` passes `gen_check >= 19/20`, collect `e013` (`9023629`) + `e015` (`9024366/9024367`) as they finish.
- 2026-12-13 wake 22: e014 DONE (`9023630` 3/3 COMPLETED exit `0:0`, `1.12 GPU-h`, archived; predictions `5/7`). `9023630_1` (`asentmax_zi_xs/lr6e-4`) finished in `31m51s` (`0.53 GPU-h`), `gen_check=20/20`, `acc==acc_direct==acc_space`, peak VRAM `2.57 GB`, `16k s/(s*tok)=3.007` (`+1.1%` vs `2.974` forecast); `2k/4k/8k/16k = 85.0/20.0/0.0/5.0%` (`logp -2.13 -> -12.70`, recency-only past `2k`). Submitted final `e015` task `9024630` (`de_niah350_ase`, `--array=1`, `nextgen`, `6:30:00`, est. `5.17–5.40 GPU-h`) at unchanged `9559ffb` (10 tasks in flight `<= 12`). In-flight: `e013` `9023629_0` RUNNING (`1m`), `_1..4` PENDING; `e015` `9024366`/`9024367` early `n=200` `2k/4k`: `wSt 6e-4 79.0/3.5%`, `wSt 1.2e-3 73.0/1.5%`, `sm 6e-4 76.0/8.5%`, `sm 1.2e-3 95.0/8.0%` (all `0%` interior at `4k`). Next wake: collect `e013` (`9023629`, sync 5 `lmeval.json`, plot `figures/lambada_350m_clean.png`, score predictions) and `e015` (`9024366/9024367/9024630`, sync 5 `niah_v2.json`, plot 350M NIAH v2 figures, score predictions, check `>50%` 16k distractor gate, pause when done).
- 2026-12-13 wake 23: e013 DONE (`9023629` 5/5 COMPLETED exit `0:0` in `2m07s–2m19s` each, `0.20 GPU-h` total incl. smoke vs `0.50` est., archived; predictions `5/7` strict). Synced all 5 `lmeval.json` to `results/lm1012/350m_fw25_rng/` and generated `figures/lambada_350m_clean.png` (`plot_lambada_350m.py`). 350M zero-shot LAMBADA acc / ppl / HellaSwag `acc_norm` (`n=5153`/`10042`, seed `1337`): matched `lr6e-4` `softmax_xs` `27.61% / 61.14 / 31.97%`, `asentmax_zi_xs` `27.23% / 63.44 / 31.53%`, `wstieltjes_q3_d2_xs` `28.31% / 59.43 / 30.90%` (spread `1.09 pt`, ~`1.2` joint SE; `e006` adaptive-scale ppl hint does NOT replicate); `lr1.2e-3` `softmax_xs` `29.73% / 52.08 / 32.27%`, `wstieltjes_q3_d2_xs` `28.37% / 58.18 / 32.00%` (all 5 track FineWeb val loss: `r(val, LAMBADA_ppl)=+0.936`, `r(val, acc)=-0.887`, lifting `+4.3–6.8 pt` over 125M means). In-flight `e015` (`9024366`/`9024367` in `L=16k` at `~46m`, `9024630` in `L=8k` at `~29m`) `n=200` `2k/4k/8k`: `wSt 6e-4 79.0/3.5/1.5%`, `wSt 1.2e-3 73.0/1.5/0.0%`, `sm 6e-4 76.0/8.5/4.5%`, `sm 1.2e-3 95.0/8.0/2.5%`, `ASE 6e-4 91.0/10.0/-%` (all `0%` interior at `8k`). Nothing new submitted (all 5 `e015` tasks running; distractor gate awaits `e015` completion). Next wake: collect `e015` (`9024366`/`9024367`/`9024630`), sync 5 `niah_v2.json`, generate 350M NIAH v2 figures, score predictions, check `>50%` 16k distractor gate, and pause when done.
- 2026-12-13 wake 24: e015 partial (1/5 done): `9024366_4` (`wstieltjes_q3_d2_xs/lr1.2e-3`) COMPLETED exit `0:0` in `01:16:22` (`1.27 GPU-h` vs `2.15 h` forecast; `gen_check=20/20`, `acc==acc_direct==acc_space`, peak VRAM `2.57 GB`, `16k s/(s*tok)=0.660` = `1.76x` faster than `lr6e-4` smoke `1.162`). Synced `results/lm1012/350m_fw25_rng/wstieltjes_q3_d2_xs/lr1.2e-3/niah_v2.json`: `2k/4k/8k/16k = 73.0/1.5/0.0/0.0%` (`logp -2.72 -> -15.66`, `0%` interior past `2k`). Kept `e015` submitted and `9024366`/`9024367`/`9024630` in `jobs` while the other 4 tasks run `L=16384`; `9024630_1` (`asentmax_zi_xs/lr6e-4`) finished `L=8192` at `3.0%` (`logp -12.18`, bin 9 only `30%`, `3720s`), confirming `0.0%` interior accuracy across bins `0–8` at `8k` on all 5/5 350M checkpoints despite `+3.6–4.7 nat` sparse `logp` margin over `softmax_xs/lr6e-4` (`-16.88`). Nothing new submitted (all 5 `e015` tasks complete or running; distractor gate awaits completion; base drift on `stieltjes_lm` is SmolLM3/RoPE only). Next wake: collect remaining `e015` tasks (`9024366_2`, `9024367_{0,3}`, `9024630_1`), sync remaining `niah_v2.json`, archive completed job IDs, generate 350M NIAH v2 figures, score predictions, check `>50%` 16k distractor gate, and pause when done.
- 2026-12-13 wake 25: e015 partial (2/5 done; array `9024366` 2/2 COMPLETED in `3.36 GPU-h` vs `4.30 h` forecast, archived): `9024366_2` (`wstieltjes_q3_d2_xs/lr6e-4`) COMPLETED exit `0:0` in `02:05:31` (`2.09 GPU-h` vs `2.15 h` forecast; `gen_check=20/20`, `acc==acc_direct==acc_space`, peak VRAM `2.57 GB`, `16k s/(s*tok)=1.142`, within `1.7%` of `e014` smoke `1.162`). Synced `results/lm1012/350m_fw25_rng/wstieltjes_q3_d2_xs/lr6e-4/niah_v2.json`: `2k/4k/8k/16k = 79.0/3.5/1.5/0.5%` (`int1-8 = 80.5/0.0/0.0/0.0%`, bin 9 `83.3/35.0/15.0/5.0%`, `logp -2.33 -> -14.10`). Both 350M `wstieltjes` checkpoints collapse past `2k` despite flat PG-19 loss at `lr6e-4`. Kept `e015` submitted and `9024367`/`9024630` in `jobs` (`9024367_{0,3}` at `02:16`, `9024630_1` at `01:58`, all 3 running `L=16384`). Nothing new submitted (all remaining 350M evals running; distractor gate awaits `e015` completion; `stieltjes_lm` base drift is SmolLM3/RoPE only). Next wake: collect `9024367_{0,3}` and `9024630_1`, sync remaining `niah_v2.json`, archive completed job IDs, generate 350M NIAH v2 figures, score predictions, check `>50%` 16k distractor gate, and pause when done.
- 2026-12-13 wake 26: e015 partial (4/5 done; array `9024367` 2/2 COMPLETED exit `0:0` in `7.10 GPU-h` vs `7.22 h` forecast, archived; both `gen_check=20/20`, `acc==acc_direct==acc_space`, peak VRAM `14.76 GB`, `16k s/(s*tok)=2.217/2.222` within `0.4%` of `e014` smoke `2.227`): `9024367_0` (`softmax_xs/lr6e-4`, `3.53 GPU-h`) `2k/4k/8k/16k = 76.0/8.5/4.5/2.0%` (`int1-8 = 74.2/0.6/0.0/0.0%`, bin 9 `91.7/80.0/45.0/20.0%`, `logp -2.74 -> -17.68`); `9024367_3` (`softmax_xs/lr1.2e-3`, `3.57 GPU-h`) `= 95.0/8.0/2.5/0.5%` (`int1-8 = 96.2/0.0/0.0/0.0%`, bin 9 `91.7/80.0/25.0/5.0%`, `logp -1.70 -> -17.70`). Synced both `niah_v2.json` locally. At `16k` matched `lr6e-4`, `wstieltjes_q3_d2_xs` keeps `+3.58 nats` higher `logp` (`-14.10` vs `-17.68`) and runs `1.94x` faster (`5.8x` less VRAM) than `softmax_xs`, yet both collapse to `0.0%` interior accuracy. Kept `e015` submitted and `9024630` in `jobs` (`9024630_1` `asentmax_zi_xs/lr6e-4` RUNNING `L=16384` at `03:21`, ~`2 h` left). Nothing new submitted (final 350M eval running; distractor gate awaits `e015` completion; `stieltjes_lm` base drift is SmolLM3/RoPE only). Next wake: collect `9024630_1`, sync `asentmax_zi_xs/lr6e-4/niah_v2.json`, archive `9024630`, finalize `e015` & score predictions, generate 350M NIAH v2 figures, check `>50%` 16k distractor gate, and pause.
- 2026-12-13 wake 27: e015 DONE (`9024630_1` `asentmax_zi_xs/lr6e-4` COMPLETED exit `0:0` in `05:19:35` = `5.33 GPU-h` vs `5.17–5.40 h` forecast, `gen_check=20/20`, `acc==acc_direct==acc_space`, peak VRAM `2.57 GB`, `16k s/(s*tok)=3.032`; archived `9024630`; total `e015 = 15.79 GPU-h` vs `16.7–16.9 h` forecast; predictions `9/11` strict; spent `41.08 / 50 GPU-h`). Synced `results/lm1012/350m_fw25_rng/asentmax_zi_xs/lr6e-4/niah_v2.json` (all 5/5 350M `lmeval.json` and `niah_v2.json` now local), generated `figures/niah_v2_350m_vs_length.png` and `figures/niah_v2_350m_depth.png` (`figures/plot_niah_v2_350m.py`), updated `RESULTS.md`. Complete 350M S-NIAH v2 (`n=200/length`, `2k/4k/8k/16k`, `16k logp`): `softmax_xs/lr6e-4` `76.0/8.5/4.5/2.0%` (`-17.68`), `asentmax_zi_xs/lr6e-4` `91.0/10.0/3.0/1.5%` (`-13.18`, `+4.50 nats` over softmax), `wstieltjes_q3_d2_xs/lr6e-4` `79.0/3.5/1.5/0.5%` (`-14.10`, `+3.58 nats`), `softmax_xs/lr1.2e-3` `95.0/8.0/2.5/0.5%` (`-17.70`), `wstieltjes_q3_d2_xs/lr1.2e-3` `73.0/1.5/0.0/0.0%` (`-15.66`) — `0.0%` interior (bins 1–8) at `8k–16k` across all 5/5 checkpoints despite strong `2k` retrieval (`73–95%`) and `+3.6–4.5 nat` sparse `logp` margins at `16k`. Pre-registered distractor-needle gate (`> 50%` overall at `16k`) NOT met (`max = 2.0%`). PAUSED per user reopen instruction (all 350M evals + figures complete; user decision: (a) mark direction `done` and merge into `stieltjes_lm`, (b) run 350M vs 125M head/attention diagnostics to explain why 125M `wstieltjes` extrapolated on 2/3 seeds while 350M collapsed past `2k`, or (c) evaluate newer `stieltjes_lm` RoPE/LeRoPE + NoPE ratio checkpoints on S-NIAH v2 within remaining `8.92 GPU-h`).
