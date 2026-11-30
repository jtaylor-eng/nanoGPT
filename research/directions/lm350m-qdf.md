---
slug: lm350m-qdf
title: Windowed stieltjes does better at 51M than softmax and ASEntmax at 51M params,
  but not 125M. Is 125M a fluke? (trying ~350M params)
project: nanogpt
cluster: ascend
status: active
wake: on_jobs
budget_gpu_hours: 900
spent_gpu_hours: 813.54
max_jobs_in_flight: 16
backend: agy
model: gemini-4-neon-high
effort: high
max_turns: 120
timeout_minutes: 60
jobs:
- 8807913
- 8807914
- 8807915
- 8807916
- 8807917
- 8807918
- 8807919
jobs_archived:
- 8353512
- 8365020
- 8365021
- 8365022
- 8365023
- 8365024
- 8365025
- 8365026
- 8365027
- 8365028
- 8365029
- 8365030
- 8365031
- 8365032
- 8365033
- 8453383
- 8453387
- 8453455
- 8453456
- 8453457
- 8453458
- 8453459
- 8453460
- 8453461
- 8453462
- 8453463
- 8453464
- 8453466
- 8453467
- 8453468
- 8453469
- 8496164
- 8496165
- 8496354
- 8496355
- 8496386
- 8496387
- 8496388
- 8496389
- 8496390
- 8496391
- 8524596
- 8524597
- 8525287
- 8525683
- 8525684
- 8525685
- 8525686
- 8525687
- 8525688
- 8604163
- 8604164
- 8604171
- 8604172
- 8604302
- 8604303
- 8604304
- 8604305
- 8604306
- 8604307
- 8604308
- 8807340
- 8807909
- 8807910
- 8807911
- 8807912
last_wake: '2026-11-30T07:05:00-05:00'
next_id: 13
wakes: 44
---
# Windowed stieltjes does better at 51M than softmax and ASEntmax at 51M params, but not 125M. Is 125M a fluke? (trying ~350M params)

Frontmatter fields: `status` active|paused|done. `wake` now|on_jobs (the loop runs this
direction on the next tick when `now`, otherwise only when a listed job finishes).
`jobs` = ids currently in flight; finished ids move to `jobs_archived` (never delete ids,
they feed the GPU-hour accounting). `budget_gpu_hours` is a hard stop.

## Goal
What question this direction answers and what result would settle it.
Establish better scaling understanding of current stieltjes variants, ASEntmax, and softmax. 50 and 125M have been tried. A bigger scale is in order.

## Theory
Not much developed theory yet on scaling laws of our method, not sure what to expect.

## Prior results (125M, T=2048, 2.5B tokens, 1 seed; from results/lm1012/125m)
| row | lr | val@2048 | FineWeb 16k | ArXiv 2k | ArXiv 16k | PG-19 16k |
|---|---|---|---|---|---|---|
| softmax_xs | 1.2e-3 | 3.461 | 3.437 | 4.035 | 4.353 | 3.881 |
| asentmax_zi_xs | 1.2e-3 | 3.476 | 3.458 | 4.037 | 3.874 | 3.800 |
| wstieltjes_q3_d2_xs | 1.2e-3 | 3.534 | 3.493 | 4.141 | 3.948 | 3.880 |
| wstieltjes_q4_d2_xs | 1.2e-3 | 3.493 | 3.494 | 4.125 | 3.992 | 3.873 |
| wstieltjes_q3_d3_xs | 1.2e-3 | 3.505 | 3.489 | 4.097 | 3.985 | 3.847 |
| softmax_xs | 6e-4 | 3.512 | 3.503 | 4.202 | 4.481 | 3.961 |
| asentmax_zi_xs | 6e-4 | 3.518 | 3.520 | 4.075 | 3.821 | 3.842 |
| wstieltjes_q3_d2_xs | 6e-4 | 3.541 | 3.555 | 4.150 | 4.019 | 3.915 |

125M walltime on nextgen (A100 40 GB, 0.5M tok/step, 4770 steps): softmax 8.3 h (83k tok/s, micro-batch 16),
ASEntmax 13.4 h (52k tok/s, micro-batch 8), Stieltjes q3/d2 18.1 h (38k tok/s, micro-batch 8, num_iter 15).

## Hypothesis backlog
1. e001: throughput / memory probe of the 350M shape (24L x 16H x 1024) per row and micro-batch; measured
   GPU-hour estimate for the stage. ~0.5 GPU-h.
2. e002: the stage itself. softmax_xs, asentmax_zi_xs, wstieltjes_q3_d2_xs x 3 LRs (planned 3e-4, 6e-4, 1.2e-3:
   the 125M optimum 1.2e-3 and two halvings, since the optimum moves down with width), 1 seed, 2.5B tokens
   (7 tok/param) unless the probe shows 7B tokens (20 tok/param) fits the budget. Chains of 4 h segments, one
   array per LR. The same four evals as 125M (lengths, 16k, ArXiv, PG-19).
3. If Stieltjes at 350M again trails softmax at 2048 but leads at 16k: wstieltjes_q4_d2_xs at the best LR (the
   125M q/d sweep's best train-length row) to separate the q/d choice from scale.
4. Seeds at the best LR only if the ordering is within ~0.01 nats.

Open decision for the user if the probe says the 9-run stage does not fit 500 GPU-h at 2.5B tokens:
(a) 2 LRs per row, (b) drop ASEntmax, (c) raise the budget.
Note 2026-11-05: `OSCusage -P PAS2836` shows Remaining Budget 287.8 (dollars); my 125M week cost ~40.5 for
~5650 billing-hours, so 500 GPU-h is roughly 70 dollars, but other users spent ~1040 in the last day.

## Constraints
- Files the agent may change: Same as the 50M and 125M experiments
- Fixed protocol (data, eval, seeds, metric, checkpoint selection): same data, T=2048, same metrics. 3 lr, 1 seed per variant.
- Per-experiment ceiling (GPU-hours, walltime): N/A, just fit in budget_gpu_hours 

## Decision 2026-11-09 (user): option (c)
Context: `osc/env.sh:6` sets `DATA_SRC` unconditionally and `osc/run_lm.sh:9` re-sources it, so `DATA_SRC_OVERRIDE`
never took effect. Every 125M and 350M run trained 2.5B tokens on the 1.0B-token fineweb10B shard (2.5 epochs). The 51M
stage (T=512, 7630 steps) was exactly 1 epoch. At 125M the train/val gap is softmax 0.13, ASEntmax 0.18, Stieltjes
0.20-0.27, and the train-loss ordering (q4/d3 3.230 < q3/d2 3.288 < ASEntmax 3.298 < softmax 3.332) is the reverse of
the val ordering: an overfitting signature, so the 51M -> 125M "degradation" is confounded with 1 vs 2.5 epochs.
1. Cancel every remaining e002 job (`scancel` the held arrays 8365026-8365033 and any running task). Mark e002
   `failed`, cause "2.5 epochs of fineweb10B via env.sh:6", keep all ids. The softmax rows stay recorded as a
   repeated-data data point, not as the 350M result.
2. Fix `osc/env.sh:6` to `export DATA_SRC=${DATA_SRC:-$SCRATCH/nanogpt_data/fineweb10B}` and make the submit scripts
   export `DATA_SRC=$SCRATCH/nanogpt_data/fineweb25B` (drop DATA_SRC_OVERRIDE or make run_lm.sh honour it). Smoke on
   debug-nextgen first; the smoke log must print the fineweb25B path. After segment 1 of any chain, confirm the effective
   data path and that 4770 steps = 1 epoch before the chain continues.
3. e003: the 9-run 350M stage on fineweb25B, 2.5B tokens (1 epoch), 3 LRs, as planned in backlog item 2 (~300 GPU-h).
4. e004: redo the 125M rows softmax_xs, asentmax_zi_xs, wstieltjes_q3_d2_xs at lr {6e-4, 1.2e-3} on fineweb25B
   (1 epoch), otherwise the `config/lm_stieltjes_125m.py` protocol, results under `$LM_RESULTS/125m_fw25/<row>/lr<lr>/`
   so the existing 125M results stay intact (~75 GPU-h). Hypothesis: the Stieltjes gap excess disappears at 1 epoch
   and the val ordering follows the train ordering (Stieltjes <= ASEntmax <= softmax at 2048), as at 51M. Prediction
   with confidence before submission as usual.
5. Budget raised 500 -> 900 GPU-h. Submit e003 and e004 together if `max_jobs_in_flight` allows; otherwise e004 first
   (cheaper, answers the confound directly).

## Log
One line per wake, newest last. Format: `YYYY-MM-DD HH:MM  eNNN submitted <jobids> | eNNN done <metric> | paused: <reason>`
2026-11-05 19:10  e001 submitted 8353512 (350M throughput/memory probe, nextgen, ~0.5 GPU-h) | env: scratch purge killed venvs/asentmax, built venvs/nanogpt; checkout wt/nanogpt/lm350m-qdf created at 4465367 | OSCusage remaining 287.8 dollars
2026-11-06 08:30  e001 done: tok/s softmax 32.4k / ASEntmax 21.0k / Stieltjes q3d2 15.0k at micro-batch 8 (all fit, 28-31 GB; softmax bs16 OOM), 9-run stage = 302.6 GPU-h train, fits budget | e002 submitted 8365020-8365033 (14 chained 4:15 segment arrays, 3 rows x 3e-4/6e-4/1.2e-3, 2.5B tok, est 300-360 GPU-h) at 27a87fb | env: pip entmax 1.3 added to venvs/nanogpt (missing, broke ASEntmax eager path) | OSCusage remaining 271.86 dollars
2026-11-06 20:00  e002 segment 1 (8365020_0-8) done: all 9 exit 4 = planned wall-limit checkpoint (not a failure; every e002 segment ends this way), ckpt.pt written, s/iter 16.3/25.2/35.1 matches e001; softmax 840, ASEntmax 545, Stieltjes 391 iters per segment, chain lengths suffice | segment 2 (8365021) pending on Priority | nothing new submitted (backlog 3/4 wait on e002) | ascend checkout stays at 27a87fb until the chain ends
2026-11-08 13:05  e002 softmax rows done (8365025_0-2 exit 0): best lr 1.2e-3 val@2048 3.532, ArXiv 16k 4.396, worse than 125M (3.461) | DATA BUG: run_lm.sh re-sources env.sh, which resets DATA_SRC to fineweb10B (1.0B tok), so DATA_SRC_OVERRIDE=fineweb25B was ignored; every 125M and 350M run trained 2.5 epochs on 1B tokens (val flat after epoch 1, iter 1907; 350M train/val gap 0.65) | held 8365026-8365033 (scontrol hold, reversible); 8365025_3,4,6-8 still running and will checkpoint | paused: user decision needed. (a) release the hold and finish e002 on fineweb10B (~95 GPU-h; consistent with 125M as actually run, but tests overfitting to repeated data); (b) cancel e002, fix env.sh:6 to `${DATA_SRC:-...}`, rerun the 9-run stage on fineweb25B at 1 epoch (~300 GPU-h, total ~490 of 500, so no margin); (c) (b) plus a budget raise, and also redo 125M on fineweb25B, since the 51M->125M crossover is confounded by 1 vs 2.5 epochs. Recommend (c), or (b) with 2 LRs per row if the budget stays at 500.
2026-11-09 17:38  resumed: by user
2026-11-09 18:00  e002 failed (2.5 epochs of fineweb10B via env.sh:6; 195.34 GPU-h; held arrays 8365026-33 scancelled per decision (c)) | fix at 5c5d8c0: env.sh keeps DATA_SRC, run_lm.sh data guard (MIN_TRAIN_TOKENS) + RESULTS_TAG + DIVERGED skip, mixed-config manifests | smoke debug-nextgen 8453383/8453387 ok, fineweb25B path printed (8453383_1 node fault a0339, rerun ok) | e003 (350M x9) + e004 (125M x6) submitted as one 14-segment chain 8453455-8453469 at fec70ed, segments 2-14 HELD: next wake verifies segment-1 data path, then scontrol release | est ~400 GPU-h, budget 900, spent 195.68
2026-11-09 19:05  segment 1 check: fineweb25B path + 2.5e9-token guard confirmed in all 15 run.logs | 8453455_5,_8,_10 failed on node a0339 (CUDA device busy, node fault, same as smoke 8453383_1), ~0.02 GPU-h; pending arrays 8453456-8453469 updated ExcNodeList=a0339 and released; the three tasks restart in segment 2 (enough segments left; 125M Stieltjes 1.2e-3 may need a separate eval job) | nothing new submitted
2026-11-09 22:15  segment 1 (8453455) ended: 12 tasks exit 4 = planned wall-limit checkpoint, ckpt.pt written; _5,_8,_10 = a0339 node fault (diagnosed last wake, restarted from iter 0 in segment 2) | 8453455 archived | segment 2 (8453456_0-14) running, resumes verified | nothing new submitted (backlog 3/4 wait on e003/e004)
2026-11-10 02:05  segment 2 (8453456_0-14) ended: all 15 exit 4 = planned wall-limit checkpoint, ckpt.pt written, no divergence | 8453456 archived | segment 3 (8453457) running | partial val: 125M softmax 1.2e-3 3.434 @4250, 350M softmax 6e-4 3.639 @1500 | nothing new submitted (backlog 3/4 wait on e003/e004)
2026-11-10 03:10  e004 125M softmax_xs done (8453457_0/_1 exit 0, 17.4 GPU-h): lr 1.2e-3 val@2048 3.431 (2.5-ep 3.461), FineWeb 16k 3.424, ArXiv 2k/16k 4.051/4.370 (no ArXiv gain from fresh data), PG-19 16k 3.858; lr 6e-4 3.488; figure figures/e004_lengths.png | 8453457_2-14 still running, array stays in jobs | nothing new submitted (backlog 3/4 wait on e003/e004)
2026-11-10 04:30  e003 350M asentmax_zi_xs 1.2e-3 diverged (8453457_11 exit 3, NaN at iter 1400 with no loss spike, last ckpt val 3.730 @1250; e002 same cell NaN @1710): second divergence, cell dropped, no retry (fix would change protocol); ASEntmax 350M = best of {3e-4, 6e-4}, caveat that 1.2e-3 led 3e-4 by 0.10 @1000 | prediction 'diverges again' (45 %) hit | cell cost 9.89 GPU-h | 8453457 stays in jobs (other tasks running) | nothing new submitted (backlog 3/4 wait on e003/e004)
2026-11-10 13:40  e004 125M asentmax_zi_xs done (8453458_2/_3, 27.5 GPU-h): best lr 1.2e-3 val@2048 3.448 (softmax 3.431), ArXiv 16k 3.707 (2.5-ep 3.874), PG-19 16k 3.749 | e004 wstieltjes_q3_d2_xs 6e-4 done (8453459_4, 18.7 GPU-h): val@2048 3.519 (same-lr softmax 3.488, gap +0.031, 2.5-ep +0.029), ArXiv 16k 3.792 (2.5-ep 4.019) | provisional: fresh data helps all rows ~0.03 at 2048, sparse rows gain 0.17-0.23 at ArXiv 16k, overfitting does not explain the Stieltjes 2048 deficit at 6e-4 | Stieltjes 1.2e-3 resumes @4000 in its last segment 8453460_5 (~3.4 h incl. evals) | 350M segments 3-5 all planned exit 4, no new divergence | 8453457-8453459 archived | figure e004_lengths regenerated | nothing new submitted (backlog 3/4 wait on e003)
2026-11-10 14:00  8453460_4 exit 0 (125M Stieltjes 6e-4 already done, no-op) and 8453460_11 exit 3 (DIVERGED guard, dropped 350M ASEntmax 1.2e-3 cell), both expected, ~0 GPU-h | 125M Stieltjes 1.2e-3 (8453460_5) at iter 4150, ETA ~17:00 incl. evals | 350M segment 6 running | 8453460 stays in jobs | nothing new submitted (backlog 3/4 wait on e003)
2026-11-10 16:50  e003 350M softmax_xs 3e-4/6e-4 done (8453460_6/_7, 44.7 GPU-h): val@2048 3.503/3.491, worse than 125M softmax 3.431 on every eval, train-val gap 0.32/0.50 | e004 125M Stieltjes 1.2e-3 trained: val@2048 3.486 (softmax 3.431, gap +0.055), ArXiv/PG-19 evals still running in 8453460_5 | BUG: train.py reseeds 1337 on every resume and ckpt.pt has no RNG state, so each segment replays segment 1's batch windows (CPU simulation: 99 % overlap). Unique data = one segment: 125M softmax/ASEntmax/Stieltjes 2.2x/3.5x/4.7x repeats, 350M 5.7x/8.8x/12.2x. Biased against the slow sparse kernels; confounds e002, e003, e004 and the original 125M stage (51M only if chained, unverified); other directions chaining this train.py too. Figure figures/e003_replay.png | scontrol hold 8453461-8453464, 8453466-8453469 (reversible); segment 6 running tasks left to checkpoint | paused: user decision needed. (a) fix (store/restore CPU+CUDA RNG in ckpt.pt), scancel the held arrays, rerun e004 125M x6 first (~86 GPU-h), then 350M; (b) (a) but 350M with 2 LRs per row (softmax 6e-4/1.2e-3, ASEntmax 3e-4/6e-4, Stieltjes 6e-4/1.2e-3; ~200 GPU-h, total ~290 of ~395 left); (c) release the hold and finish e003 as a repeated-data point (~110 GPU-h, not informative for scaling). Full 9-run 350M rerun + e004 rerun is ~386 GPU-h = the whole remaining budget, no margin. Recommend (b).
2026-11-10 17:33  user decision: (a) Apply the RNG fix (save and restore CPU+CUDA RNG state in ckpt.pt), scancel the held arrays 8453461-8453464 and 8453466-8453469, rerun e004 125M x6 first (~86 GPU-h), then stop for a user decision on 350M. Before submitting, test that a resumed run draws the same batch indices as an uninterrupted one. Context checked 2026-11-10 from local run.logs: the 51M T=512 stage is clean (64/64 runs, 0 resumes); 51M T=2048 has 4 seed-1337 sparse runs with one resume each (asentmax 1.5e-3/3e-3 at iter 7300/7340, wstieltjes_q3_d2 1.5e-3/3e-3 at iter 5520 of 7620); softmax and all _s1/_s2 replicates are clean.
2026-11-10 18:00  e004 done (8453460_5 exit 0, 82.42 GPU-h, replayed data): best LR 1.2e-3 all rows, val@2048 softmax 3.431 / ASEntmax 3.448 / Stieltjes q3d2 3.486, ArXiv 16k 4.370 / 3.707 / 3.981 (Stieltjes 6e-4: 3.792) | e003 failed: segment 6 (8453460_8-10,12-14) planned exit 4, held arrays 8453461-64, 8453466-69 scancelled per decision (a), 185.39 GPU-h | RNG fix aac000a (ckpt.pt stores batch-sampler CPU+CUDA RNG): tests/test_resume_rng.py tier 1 softmax/stieltjes/entmax 803/803 batches identical, losses bit-equal; tier 2 smoke 8496354->8496355 wall-stop + resume reproduces uninterrupted 8496164 losses exactly | e005 submitted 8496386-8496391 (125M x6 rerun, fw25B, tag 125m_fw25_rng, 6 x 4:15 afterany, est 78-92 GPU-h) | after e005: pause for user decision on 350M
2026-11-10 22:05  e005 segment 1 (8496386_0-5) ended: all 6 exit 4 = planned wall-limit checkpoint, ckpt.pt written, fineweb25B confirmed; iters softmax 2194, ASEntmax 1377, Stieltjes 1004 per segment (segment allotment suffices) | val@1000 lr1.2e-3 softmax 3.921 / ASEntmax 3.907 / Stieltjes 3.913 | 8496386 archived | segment 2 (8496387) running, resumed | nothing new submitted (after e005: pause for user decision on 350M)
2026-11-11 01:45  e005 segment 2 (8496387_0-5) ended: all 6 exit 4 = planned wall-limit checkpoint, RNG restore logged in every run | stop iters softmax 4335/4337, ASEntmax 2766/2713, Stieltjes 2012/2011 | val softmax 1.2e-3 3.412 @4250 (e004 replayed final 3.431), ASEntmax 3.532 @2750, Stieltjes 3.541 @2000 | 8496387 archived | segment 3 (8496388) running | nothing new submitted (after e005: pause for user decision on 350M)
2026-11-11 02:45  e005 softmax_xs done (8496388_0/_1 exit 0, 17.3 GPU-h for both softmax runs): lr 1.2e-3 val@2048 3.403 (e004 replayed 3.431), FineWeb 16k 3.415, ArXiv 2k/16k 3.951/4.269, PG-19 16k 3.843; lr 6e-4 3.472 | figure figures/e005_lengths.png | 8496388_2-5 (ASEntmax, Stieltjes) running, 8496388 stays in jobs | nothing new submitted (after e005: pause for user decision on 350M)
2026-11-11 05:45  e005 segment 3 sparse tasks (8496388_2-5) ended: all 4 exit 4 = planned wall-limit checkpoint, RNG restore logged, 15.4 GPU-h; stop iters ASEntmax 4138/4084, Stieltjes 3020/3023; 8496389_0/_1 softmax no-op exit 0 | matched-iter val vs softmax (lr 1.2e-3): ASEntmax +0.059 @4000, Stieltjes +0.035 @3000 | 8496388 archived | segment 4 (8496389_2-5) running, resumed | nothing new submitted (after e005: pause for user decision on 350M)
2026-11-11 06:10  trigger 8496389_0/_1 = softmax no-op exit 0 (already recorded last wake), ~0 GPU-h | segment 4 (8496389_2-5) running: ASEntmax @4360/4310 (ends this segment), Stieltjes @3180/3190 | nothing new submitted (after e005: pause for user decision on 350M)
2026-11-11 08:00  e005 asentmax_zi_xs done (8496389_2/_3 exit 0, 27.4 GPU-h for both runs): lr 1.2e-3 val@2048 3.405 (softmax 3.403, tie; e004 replayed 3.448), FineWeb 16k 3.415, ArXiv 2k/16k 3.901/3.604 (softmax 4.269), PG-19 16k 3.712; lr 6e-4 3.459 | 8496389_0/_1 softmax no-op | figure e005_lengths regenerated | Stieltjes (8496389_4/_5) in segment 4, ends in 8496390 | 8496389 stays in jobs | nothing new submitted (after e005: pause for user decision on 350M)
2026-11-11 09:45  e005 segment 4 Stieltjes (8496389_4/_5) ended: both exit 4 = planned wall-limit checkpoint @4019/4028, 7.7 GPU-h; 8496390_2/_3 ASEntmax no-op exit 0 | 8496389 archived | segment 5 (8496390_4/_5) resumed, RNG restore logged, ~2.9 h + evals left | matched-iter val @4000 vs softmax: Stieltjes q3d2 -0.018 (1.2e-3) / -0.033 (6e-4), ASEntmax +0.059 / +0.044 (provisional) | nothing new submitted (after e005: pause for user decision on 350M)
2026-11-11 10:05  trigger 8496390_2/_3 = ASEntmax no-op exit 0 (10 s each, TRAIN_DONE + evals present, already recorded 09:45), ~0 GPU-h | segment 5 Stieltjes (8496390_4/_5) running 40 min, resumed @4010/4020, fineweb25B confirmed | 8496390 stays in jobs, 8496391_4-5 pending | nothing new submitted (after e005: pause for user decision on 350M)
2026-11-11 12:55  e005 done (8496390_4/_5 exit 0; 8496391_4/_5 no-op exit 0; e005 82.22 GPU-h, prediction 8/9 hit): 125M unique data, lr 1.2e-3 best for all rows, val@2048 Stieltjes q3d2 3.396 / softmax 3.403 / ASEntmax 3.405 (three-way tie, spread 0.009 < +-0.05 bounce, seed 1337); ArXiv 16k 3.652 / 4.269 / 3.604; PG-19 16k 3.756 / 3.843 / 3.712; FineWeb 16k 3.455 / 3.415 / 3.415. The 125M Stieltjes train-length deficit (e004 +0.055, original stage +0.073) was replay/repeated data; ASEntmax keeps a ~0.045 lead over Stieltjes on every 16k eval | figure figures/e005_lengths.png | 8496390, 8496391 archived, no jobs in flight | paused: user decision on 350M (planned stop after e005). Remaining ~348 GPU-h. 350M costs from e001 tok/s (32.4k/21.0k/15.0k): softmax 21.4, ASEntmax 33.1, Stieltjes 46.3 GPU-h per run + ~4 % segment/eval overhead. (a) 350M 8 runs (3 LRs, minus ASEntmax 1.2e-3 which diverged twice under replay) ~280 GPU-h; (b) 350M 2 LRs per row (softmax and Stieltjes 6e-4/1.2e-3, ASEntmax 3e-4/6e-4) ~210 GPU-h; (c) 125M seeds 1 and 2 at lr 1.2e-3 for the 3 rows (backlog 4, triggered by the 0.009 spread) ~82 GPU-h; (d) (b)+(c) together ~292 GPU-h, fits with ~55 margin, 350M Stieltjes ~4 days wall incl. queue; (e) (a)+(c) ~362 GPU-h, needs ~+20 budget. Recommend (d): seeds settle whether the 125M tie is real, 2 LRs bracket the 125M optimum at 350M.
2026-11-11 16:16  user decision: 125M follow-ups before any 350M run (user, 2026-11-11). All on the fixed train.py (aac000a or later), fineweb25B 1 epoch, config lm_stieltjes_125m.py, same four evals, results under $LM_RESULTS/125m_fw25_rng/<row>/lr<lr>[_s<seed>]/, same chain pattern as e005. This overrides the brief's '3 lr, 1 seed per variant' line. (a) Seeds 1 and 2 at lr 1.2e-3 for softmax_xs, asentmax_zi_xs, wstieltjes_q3_d2_xs (6 runs, ~82 GPU-h). (b) lr 2.4e-3, seed 1337, for the same three rows (3 runs, ~43 GPU-h); the best LR was the top of the grid for every row in e005, so this brackets it; keep the DIVERGED guard. (c) Two Stieltjes variants at lr 1.2e-3, seed 1337: aswstieltjes_q3_d2_zi_xs (adaptive scale, like-for-like with ASEntmax; its learnable-qd result had 5.9x replay; ~24 GPU-h) and wstieltjes_q3_d1.5_xs (narrower window, untested at 125M; ~20 GPU-h). Both row names already parse in osc/rows.sh; probe/smoke each on debug-nextgen first. Total ~170 GPU-h of ~354 left. If max_jobs_in_flight binds, order is (a), (c), (b). One record per item with predictions before submission. Report seeds as mean and range per row and say whether the ASEntmax-minus-Stieltjes 16k gap (0.04-0.05 in e005) is outside the seed range. Do not submit 350M; pause for a user decision when a, b, c are scored.
2026-11-11 17:00  user decision 16:16 executed: e006 (seeds 1, 2 at lr 1.2e-3 x 3 rows), e007 (lr 2.4e-3 x 3 rows), e008 (aswstieltjes_q3_d2_zi_xs, wstieltjes_q3_d1.5_xs at 1.2e-3) submitted as one chain 8525683-8525688 (6 x 4:15 segment arrays, 11 tasks, manifest order a, c, b) at 9e146ae, 125M fineweb25B 1 epoch, tag 125m_fw25_rng | smoke debug-nextgen 8524596_0-3 ok (both new rows, seed path, lr 2.4e-3 path; fineweb25B printed; tok/s 37.5k aswstieltjes, 38.3k d1.5, as e005) | residual probe 8524597, 8525287: num_iter 15 == 30 in every cell; beyond train length the floor is 1.8e-4 for both new rows and 1.2e-4 for the accepted e005 q3/d2 row at 16k (over the 1e-4 rule, not fixable by num_iter 30), kept NUM_ITER=15 | smoke cost 0.46 GPU-h | est 82.1 + 41.0 + 37.8 = 161 GPU-h of ~354 left | no 350M submitted; after e006-e008 are scored: pause for user decision
2026-11-12 01:30  e006/e007/e008 segment 1 (8525683_0-10, queued 4.2 h, ran 21:10 -> 01:04) ended: all 11 exit 4 = planned wall-limit checkpoint, ckpt.pt written, fineweb25B + 2.5e9-token guard confirmed, no divergence at lr 2.4e-3, 42.2 GPU-h | stop iters softmax 2134-2159, ASEntmax 1370-1385, Stieltjes 987-1007 (allotted 4/5/6 segments suffice) | periodic val (12 iters, +-0.04 across seeds): softmax 2.4e-3 = 1.2e-3 from iter 750 (3.623 both @2000), ASEntmax 2.4e-3 +0.02 @1000, Stieltjes 2.4e-3 +0.06 @1000, aswstieltjes level with fixed-window @1000 (3.915 vs 3.913), d1.5 +0.07 @1000; seeds not readable yet | 8525683 archived | segment 2 (8525684_0-10) running since 01:04, resumed by iter continuity, RNG-restore line to be checked at segment end (stdout buffered) | nothing new submitted (after e006-e008 are scored: pause for user decision; no 350M)
2026-11-13 00:30  e006, e007, e008 done (chain 8525684-8525688 finished 2026-11-12 20:00; 152.05 GPU-h for the chain: e006 82.64 incl. smoke, e007 32.11, e008 37.75; all resumes logged `restored RNG state`, fineweb25B confirmed) | e006 seeds {1337, 1, 2} at lr 1.2e-3, mean (range): val@2048 softmax 3.399 (0.007) / ASEntmax 3.399 (0.028) / Stieltjes q3d2 3.394 (0.005): tie holds; ArXiv 16k 4.256 (0.068) / 3.667 (0.136) / 3.663 (0.022); PG-19 16k 3.829 (0.029) / 3.728 (0.041) / 3.737 (0.038); FineWeb 16k 3.411 (0.006) / 3.516 (0.230) / 3.469 (0.073). The ASEntmax-minus-Stieltjes 16k gap (0.04-0.05 in e005) is NOT outside the seed range on any eval: seed 1337 was ASEntmax's best seed, mean gaps Stieltjes-minus-ASEntmax -0.047 / -0.004 / +0.008 (FineWeb / ArXiv / PG-19); softmax is 0.54-0.66 worse than both sparse rows at ArXiv 16k in every seed; prediction 7/10 | e007 lr 2.4e-3 (seed 1337): softmax val@2048 3.395 (1.2e-3: 3.403; best LR moves to 2.4e-3 by 0.008 = its seed range, ArXiv 16k 4.144, optimum not bracketed from above); Stieltjes q3d2 3.414 (worse, bracketed) and its ArXiv 16k collapses to 4.503 (1.2e-3: 3.652) with a narrower support; asentmax_zi_xs 2.4e-3 DIVERGED at iter 1690 (8525684_9 exit 3, NaN with no loss spike, 4.74 GPU-h; 8525685_9/8525686_9/8525687_9 exit 3 = DIVERGED guard; dropped, no retry as pre-registered) | e008 (seed 1337, 1.2e-3): aswstieltjes_q3_d2_zi_xs val@2048 3.410, FineWeb/ArXiv/PG-19 16k 3.440 / 3.619 / 3.720 (ArXiv -0.033 vs fixed window, outside its seed range; inside ASEntmax's seed range; single seed); wstieltjes_q3_d1.5_xs 3.433, 3.509 / 3.838 / 3.803: worse everywhere, dropped | figure figures/e006_e008_lengths.png | all ids archived, no jobs in flight, nothing submitted | paused: user decision (planned stop after e006-e008; no 350M without it). Remaining 201.85 GPU-h. 350M per run (e001 tok/s, e003 softmax measured 22.3): softmax 22.3, ASEntmax 34.4, Stieltjes 48.2 GPU-h. (a) 350M, 5 runs: softmax_xs and wstieltjes_q3_d2_xs at {6e-4, 1.2e-3}, asentmax_zi_xs at 6e-4 only (1.2e-3 went NaN twice at 350M, 2.4e-3 at 125M), ~175 GPU-h, 27 margin, ~3-4 days wall; (b) (a) plus asentmax_zi_xs 3e-4 so every row has 2 LRs, ~210 GPU-h, needs budget +~30; (c) close 125M first: softmax 4.8e-3 (8.7) + softmax seeds 1, 2 at 2.4e-3 (17.3) + aswstieltjes seeds 1, 2 (38.2) + Stieltjes 2.4e-3 at seed 1 to confirm the ArXiv collapse (18.7) = ~83 GPU-h, after which 350M needs a budget raise; (d) raise the budget to ~1050 and run (b) + (c), ~293 GPU-h; (e) stop here and write up 125M. Sub-choice for any 350M stage: softmax grid {6e-4, 1.2e-3} (as planned) or {1.2e-3, 2.4e-3} (125M softmax now prefers 2.4e-3). Recommend (a): the 125M question is answered (three-way tie at train length, no ordering between the sparse rows, softmax far behind on long documents), and 350M is the direction's goal; two LRs for Stieltjes because e007 shows its long-range result is LR-sensitive.
2026-11-15 12:44  user decision: (extension 2026-11-15, user) Add two softmax-family rows to the BOTTOM row of figures/e006_e008_lengths.png: 125M, fineweb25B, results tag 125m_fw25_rng, seed 1337, same protocol and RNG fix as e005-e008. (1) SSMax: port row ssmax_xs from direction/pe-ssmax-headsplit (attn_scale=ssmax in model.py, the rows.sh entry, tests/test_split_ssmax.py; introduced at 2bf7b37; port the SSMax part only, not the a2/a4 head split) and train at lr 1.2e-3 and 2.4e-3 (8.95 GPU-h per run measured there). (2) Adaptive-temperature softmax, arXiv 2410.01104 (https://arxiv.org/pdf/2410.01104; local copy ~/Desktop/research/Stieltjes/context/adaptive_temp_softmax.pdf and context/adaptive_temp_softmax_latex/; a torch port of the paper's function is in ~/Desktop/research/Stieltjes/submodules/CLRS_Eval/clrs_eval/attn.py): TRAIN with the mechanism in the loop (user chose training over inference-only), read the paper for the implementation rather than relying on the port alone, apply it to the NoPE heads only (like SSMax and the AS rows; ALiBi heads plain softmax), add the row to rows.sh and model.py together with a test that the training path matches the materialised eager path (as tests/test_attn_paths.py does). It needs each row's entropy, so SDPA cannot be used, and materialised maps do not fit 40 GB at micro-batch 16: pick the implementation (smaller micro-batch with more accumulation at the same 524,288 tok/step, per-head eager, or a fused kernel) from a measured throughput and memory probe on debug-nextgen BEFORE any training and record the estimate in the record. Train at lr 1.2e-3; add lr 2.4e-3 only if the probe puts one run at <= 15 GPU-h. If one run would exceed 40 GPU-h do not submit it: pause with the probe numbers. Cap for this whole extension: 60 GPU-h. Then regenerate the figure with both new rows in the bottom row (top row unchanged) and report val@2048, FineWeb 16k, ArXiv 2k/16k, PG-19 16k per run. Predictions already given to the user, score them: SSMax lr 1.2e-3 val@2048 within 0.01 of softmax 3.403 (75 %); SSMax ArXiv 16k in 3.95-4.20 (65 %). The 350M decision (options a-e) stays open: pause for it again when this extension is scored.
2026-11-15 13:45  extension 2026-11-15 started: ssmax row ported from pe-ssmax-headsplit 2bf7b37 (SSMax only) and adatemp row implemented (adaptive-temperature softmax, arXiv 2410.01104 Fig. 7 function, NoPE heads only, gradient through beta; streamed row entropy with analytic backward, no stored T x T map) at fa842c7 | tier 1 (desktop GPU): tests/test_ssmax_adatemp.py ALL OK (old rows bit-identical vs 2240e48; training path == materialised paper function, logits 5e-06, grads 1e-05), tests/test_attn_paths.py ALL OK both slope types | e009 (ssmax_xs 1.2e-3, 2.4e-3) and e010 (adatemp_xs) planned with predictions | tier 2 submitted on debug-nextgen: probe 8604163 (tests on OSC torch, tok/s + peak memory softmax/ssmax/adatemp at micro-batch 16/8, per-head materialised alternative, 16k eval paths) and smoke 8604164_0-1 (ssmax_xs 2.4e-3, adatemp_xs 1.2e-3, 30 iters), both queued behind other directions' debug jobs (2-job QoS cap) | no training submitted yet: the chain (`bash osc/submit_ext.sh` with ADATEMP_MB / ADATEMP_NSEG / ADATEMP_LR24 from the probe) goes in when the probe is read; rule: adatemp lr 2.4e-3 only if one run <= 15 GPU-h, no adatemp run above 40 GPU-h, extension cap 60 GPU-h | 350M decision (options a-e, log 2026-11-13) still open
2026-11-15 13:50  8604163 / 8604164 scancelled while PENDING (0 GPU-h; debug-nextgen 2-job QoS cap held by other directions' jobs, ~18 queued tasks ahead), archived | same probe and smoke resubmitted on nextgen (25 idle nodes) with `PART=nextgen` at fdd868c: probe 8604171, smoke 8604172_0-1 | nothing else changed
2026-11-15 14:00  probe 8604171 + smoke 8604172_0-1 done (nextgen, all exit 0, 0.33 GPU-h, archived): tests ALL OK on torch 2.5.1 / triton 3.1.0; tok/s at micro-batch 16: softmax_xs 84.2k (31.4 GB), ssmax_xs 83.0k (31.9 GB, 8.37 h/run), adatemp_xs streamed 35.0k (31.9 GB with expandable_segments, 19.84 h/run; OOM without the allocator flag), streamed micro-batch 8 32.8k (17.6 GB, 21.2 h); per-head materialised 13.2k at micro-batch 2 (52.5 h), OOM at 4; 16k eval paths fit (10.4 GB) | decision by the user's rule: adatemp one run ~20.5 GPU-h is > 15, so lr 2.4e-3 is NOT run; < 40, so lr 1.2e-3 is submitted (streamed, micro-batch 16 x 16) | e009 (ssmax_xs 1.2e-3, 2.4e-3) + e010 (adatemp_xs 1.2e-3) submitted as one chain 8604302-8604308 (7 x 4:15 segment arrays, afterany; ssmax tasks 0-1 in segments 1-4, adatemp task 2 in all 7) at 8d6f00e, 125M fineweb25B 1 epoch, tag 125m_fw25_rng, seed 1337 | est 17.9 + 20.5 = 38.4 GPU-h, extension total ~38.8 of the 60 cap; budget 900, spent 698.48 | next: score segment by segment, then figure e006_e008_lengths (script already draws the new rows) and pause again for the 350M decision (options a-e, log 2026-11-13)
2026-11-16 00:48  e009 done (ssmax_xs, 125M fineweb25B 1 epoch, seed 1337; 8604302_0/_1, 8604303_0/_1 planned exit 4, 8604304_0/_1 exit 0; 17.52 GPU-h incl. smoke; prediction 7/8, both user-facing claims hit): lr 1.2e-3 (selected by val) val@2048 3.402 (softmax 3.403), FineWeb 16k 3.442 (3.415), ArXiv 2k/16k 3.915/3.979 (3.951/4.269), PG-19 16k 3.778 (3.843); lr 2.4e-3 val@2048 3.407, FineWeb 16k 3.427, ArXiv 2k/16k 3.939/4.225 (softmax 2.4e-3: 4.144), PG-19 16k 3.846. SSMax ties at train length, closes ~45 % of the softmax-to-sparse ArXiv 16k gap (flat curve past 2k; still 0.24 above the worst sparse seed 3.741), is +0.027 worse than softmax at FineWeb 16k, and loses the long-document gain at 2.4e-3 | e010 adatemp_xs 1.2e-3 in flight: segments 1-2 (8604302_2, 8604303_2) planned exit 4 at iter 915/1824, RNG restore logged, segment 3 (8604304_2) at iter 2570, 34.8k tok/s, no NaN/OOM; periodic val tracks softmax within 0.006 (3.561 vs 3.555 @2500, paired windows); training ends in segment 6 (8604307), ETA ~10:30 on 11-16, projected ~20.9 GPU-h, extension ~38.4 of 60 | figure figures/e006_e008_lengths.png regenerated with the two SSMax curves | 8604302, 8604303 archived; 8604304-8604308 stay in jobs (8604305_0/_1 will no-op) | nothing new submitted: when e010 is scored, pause for the 350M decision (options a-e, log 2026-11-13; an ssmax_xs 350M row would cost ~22 GPU-h)
2026-11-16 01:09  trigger 8604304_0/_1 = ssmax_xs final segment, exit 0, already scored at 00:48 (e009 done, 17.52 GPU-h); nothing new finished | e010 adatemp_xs 1.2e-3: segment 3 (8604304_2) running 3.55 h at iter 2670 of 4770, 34.8k tok/s, 32.4 GB, no NaN/OOM, wall-limit checkpoint due ~01:27; segments 4-7 (8604305-8604308) pending on Dependency, 8604305_0/_1 will no-op; training ends in segment 6, ETA ~10:30 | 8604304-8604308 stay in jobs | nothing new submitted: when e010 is scored, figure e006_e008_lengths and pause for the 350M decision (options a-e, log 2026-11-13)
2026-11-16 02:05  e010 adatemp_xs 1.2e-3 segment 3 (8604304_2, 3.84 h) ended: exit 4 = planned wall-limit checkpoint at iter 2739, RNG restore from 1824 logged, fineweb25B confirmed, no NaN/OOM | 8604305_0/_1 = ssmax no-ops (9 s, exit 0; e009 already scored 00:48) | segment 4 (8604305_2) running since 01:26, resumed, iter 2880, 35.1k tok/s | periodic val @2750 adatemp 3.554 vs softmax 3.552 (+0.002, paired windows) | 8604304 archived; 8604305-8604308 stay in jobs | training ends in segment 6 (8604307), ETA ~10:45, e010 finished cost 11.79 GPU-h, projected ~20.9 | nothing new submitted: when e010 is scored, figure e006_e008_lengths and pause for the 350M decision (options a-e, log 2026-11-13)
2026-11-16 05:25  e010 adatemp_xs 1.2e-3 segment 4 (8604305_2, 3.84 h) ended: exit 4 = planned wall-limit checkpoint at iter 3660, RNG restore from 2739 logged, fineweb25B confirmed, no NaN/OOM | 8604305_0/_1 = ssmax no-ops (9 s, exit 0; recorded 02:05) | segment 5 (8604306_2) running since 05:17, resumed, iter 3670, 35.0k tok/s | periodic val adatemp vs softmax (paired windows): 3.502 / 3.498 @3000, 3.501 / 3.498 @3250, 3.431 / 3.426 @3500 (+0.003 to +0.005) | 8604305 archived; 8604306-8604308 stay in jobs | training ends in segment 6 (8604307), ETA ~10:40, e010 finished cost 15.63 GPU-h, projected ~21.0 | nothing new submitted: when e010 is scored, figure e006_e008_lengths and pause for the 350M decision (options a-e, log 2026-11-13)
2026-11-16 10:35  e010 done (adatemp_xs 1.2e-3, 125M fineweb25B 1 epoch, seed 1337; 8604306_2 planned exit 4 at iter 4580, 8604307_2 exit 0 = train to 4770 + 4 evals, 8604308_2 no-op exit 0; all 5 resumes logged `restored RNG state`, no NaN/OOM; 20.57 GPU-h incl. probe + smoke, predicted 20.5; prediction 9/10): val@2048 3.406 (softmax 3.403, paired +0.003), FineWeb 16k 3.415 (3.415), ArXiv 2k/16k 3.945/4.231 (3.951/4.269; softmax 3-seed range at 16k 4.215-4.283), PG-19 16k 3.826 (3.843). Adaptive-temperature softmax = softmax at 125M: ArXiv 2k -> 16k +0.287 (softmax +0.318, ssmax +0.064), closes 6 % of the softmax-to-sparse ArXiv 16k gap vs ssmax ~45 %; NoPE heads sharper than softmax at 512 (entropy 4.06 vs 4.54) and more diffuse at 16k (7.94 vs 7.66), beyond the 5.95 nats where the paper's beta returns to 1; 2.4x softmax cost per step; lr 2.4e-3 not run (user cost rule) | extension 2026-11-15 scored: e009 17.52 + e010 20.57 = 38.09 of the 60 GPU-h cap; figure figures/e006_e008_lengths.png regenerated with adatemp (bottom row); RESULTS.md regenerated | 8604306-8604308 archived, no jobs in flight, nothing submitted | paused: user decision on 350M (required by the 2026-11-15 instruction). Spent 736.24, remaining 163.76 GPU-h. 350M per run: softmax 22.3 (measured e003), ASEntmax 34.4, Stieltjes q3/d2 48.2 (e001 tok/s), ssmax ~22 (softmax speed at 125M, not probed at 350M), adatemp ~54 (2.4x softmax, not probed). Options of 2026-11-13 against the current remainder: (a) 5 runs, softmax_xs and wstieltjes_q3_d2_xs at {6e-4, 1.2e-3} + asentmax_zi_xs 6e-4, ~175 GPU-h: now 12 over, needs budget +~30 (to ~930); (b) (a) + asentmax_zi_xs 3e-4, ~210, needs +~60; (c) close 125M first (softmax 4.8e-3, softmax seeds at 2.4e-3, aswstieltjes seeds, Stieltjes 2.4e-3 seed 1), ~83, fits, then 350M needs a raise; (d) raise to ~1050-1100 and run (b) + (c), ~293; (e) stop here and write up 125M; (f) new, fits the 900 budget: 4 runs softmax_xs {6e-4, 1.2e-3}, wstieltjes_q3_d2_xs 1.2e-3, asentmax_zi_xs 6e-4, ~127 GPU-h, optionally + ssmax_xs 1.2e-3 (~22) = ~149, margin 15. Caveats for any 350M stage: asentmax_zi_xs 1.2e-3 went NaN twice at 350M (both on repeated data) and 6e-4 was 0.054 worse than 1.2e-3 at 125M, so a 6e-4-only ASEntmax cell may be off its optimum; one Stieltjes LR in (f) drops the LR-sensitivity check that e007 motivated. Recommend (a) with +30 GPU-h, or (f) with ssmax if the budget stays at 900.
2026-11-29 13:07  user decision: Resume 350M scale-up on pushed HEAD 6d63f89 (which merges stieltjes_lm with the 2.24x Triton Stieltjes kernel, DDP RNG save/restore, eval_iters=200 parity, and switches this direction to agy/gemini-4-neon-high). Budget remaining: 163.8 GPU-h of 200 GPU-h (e004 marked failed). Step 1 (e005): write e005.md with predictions and measured-throughput plan, pull 6d63f89 on ascend worktree, and submit a short debug-nextgen 350M throughput probe (100-200 steps, ~0.2 GPU-h) for softmax vs wstieltjes_q3_d2 vs asentmax_zi at T=2048 so we have measured GPU-h/run with the new 2.24x kernel before launching the full 5-run 350M grid (softmax & wstieltjes q3/d2 at lr 6e-4 and 1.2e-3, plus asentmax_zi at best LR) inside the remaining 163.8 GPU-h budget. Record job IDs.
2026-11-29 13:30  e011 submitted 8807340 (user Step 1 350M throughput probe v2 on debug-nextgen, 0:50, ~0.28 GPU-h est, assigned e011 per next_id=11 so e005-e010 stay intact) at 1a26feb (6d63f89 + osc/probe_350m_v2.sbatch via run_lm.sh + non-clobbering env.sh) | tier 1: test_stieltjes_kernel, test_rows, test_attn_paths, test_resume_rng stieltjes (803/803 batches identical) ALL OK; run_lm.sh empty-dir smoke + MIN_TRAIN_TOKENS guard (rc=5) ALL OK | ascend wt/nanogpt/lm350m-qdf checked out at 1a26feb; fineweb25B verified 2.5B tok | next: score 8807340, verify 5-run 350M grid fits remaining 163.76 GPU-h, then submit e012
2026-11-29 14:26  e011 done (8807340 exit 0, 0.39 GPU-h, prediction 6/8; test_stieltjes_kernel ALL OK on OSC A100, fineweb25B 2.5B tok verified): 350M bs=8 tok/s softmax_xs 31.9k (21.80 h, 31.0 GB) / asentmax_zi_xs 20.7k (33.61 h, 31.0 GB) / wstieltjes_q3_d2_xs 30.6k (22.69 h, 28.1 GB; 2.04x over e001 15.0k, within 3.9% of SDPA softmax); 5-run 350M grid = 122.6 train / 127.5 GPU-h (+4% ovh), fits remaining 163.36 GPU-h with 35.9 h margin | e012 submitted 8807909-8807919 (5-run 350M grid: softmax_xs & wstieltjes_q3_d2_xs lr 6e-4/1.2e-3, asentmax_zi_xs lr 6e-4; fineweb25B 1 epoch, seed 1337, RNG restore, RESULTS_TAG=350m_fw25_rng; 11 chained 4:15 nextgen arrays, 7/8/11 segs, afterany) at 63f607f; dry-run + empty-dir run_lm.sh wrapper smoke + MIN_TRAIN_TOKENS guard ALL OK (tier 1 gpu-run exit 75) | 8807340 archived; next: verify seg 1 fineweb25B + seg 2 RNG restore, then score e012 and plot 350M length curves
2026-11-29 19:27  e012 segment 1 (8807909_0-4) ended: all 5 exit 4 = planned wall-limit checkpoint, 19.25 GPU-h, ckpt.pt written, fineweb25B (2.5B tok) + num_iter=15 (stieltjes) confirmed, no NaN/OOM; stop iters softmax 842/839 (32.1k tok/s), wstieltjes 6e-4 840 (32.7k), wstieltjes 1.2e-3 938 (accelerated to 40.2k->41.3k tok/s in seg 2, +28% faster than softmax), asentmax 6e-4 541 (20.7k); all segment allotments suffice; early val@750 softmax 1.2e-3 3.970 / wstieltjes 1.2e-3 4.049 / wstieltjes 6e-4 4.057 / softmax 6e-4 4.070 (val-train -0.04..+0.03) | 8807909 archived | segment 2 (8807910_0-4) running (~36 min, iter continuity verified; RNG-restore line buffered in run.log, to verify at seg 2 end); 8807911-8807919 pending | nothing new submitted (e012 in flight; remote checkout stays at 63f607f)
2026-11-29 23:23  e012 segment 2 (8807910_0-4) ended: all 5 exit 4 = planned wall-limit checkpoint, 19.22 GPU-h (38.47 total), ckpt.pt written, fineweb25B (2.5B tok) + `restored RNG state` confirmed in all 5 run.logs (paired-window val-train identical across aligned runs through @1750: -0.001..+0.000), no NaN/OOM; stop iters softmax 1687/1683 (32.2k tok/s), wstieltjes 6e-4 1717 (34.7k->35.1k), wstieltjes 1.2e-3 2032 (41.8k, +30% faster than softmax, +1094 iters/seg), asentmax 6e-4 1084 (20.7k); projected total ~118-121 GPU-h; val@1750 softmax 1.2e-3 3.534 / softmax 6e-4 3.572 / wstieltjes 1.2e-3 3.580 / wstieltjes 6e-4 3.586 (val-train <= 0.071 everywhere) | 8807910 archived | segment 3 (8807911_0-4) running (~35 min, iter continuity verified); 8807912-8807919 pending | nothing new submitted (e012 in flight; remote checkout stays at 63f607f)
2026-11-30 02:42  e012 segment 3 (8807911_0-4) ended: all 5 exit 4 = planned wall-limit checkpoint, 19.23 GPU-h (57.70 total), ckpt.pt written, fineweb25B (2.5B tok) + `restored RNG state` confirmed in all 5 run.logs (paired-window val-train lockstep through @2500: +0.069..+0.072; all gaps <= 0.074), no NaN/OOM; stop iters softmax 2528/2520 (31.9k tok/s), wstieltjes 6e-4 2646 (35.7k, +12% vs softmax), wstieltjes 1.2e-3 3113 (41.2k, +29% vs softmax, +1081 iters/seg), asentmax 6e-4 1627 (20.8k); val@2500 softmax 1.2e-3 3.464 / softmax 6e-4 3.493 / wstieltjes 1.2e-3 3.496 (+0.032 vs softmax, narrowed from +0.045 @1750; @3000 3.404) / wstieltjes 6e-4 3.504 (+0.011); asentmax 6e-4 val@1500 3.675; projected total ~117-120 GPU-h (fits remaining 105.67 GPU-h) | 8807911 archived | segment 4 (8807912_0-4) PENDING (Priority, ETA 03:59), 8807913-8807919 PENDING (Dependency) | nothing new submitted (e012 in flight; remote checkout stays at 63f607f)
2026-11-30 07:05  e012 segment 4 (8807912_0-4) ended: all 5 exit 4 = planned wall-limit checkpoint, 19.21 GPU-h (76.91 total), ckpt.pt written, fineweb25B (2.5B tok) + `restored RNG state` confirmed in all 5 run.logs (paired-window val-train lockstep through @3250: -0.012..-0.014; all gaps <= 0.064), no NaN/OOM; stop iters softmax 3375/3353 (32.3k/31.6k tok/s), wstieltjes 6e-4 3588 (36.2k, +12% vs softmax), wstieltjes 1.2e-3 4180 (40.4k, +28% vs softmax, +1067 iters/seg), asentmax 6e-4 2172 (20.8k); val@3250 softmax 1.2e-3 3.343 / wstieltjes 1.2e-3 3.373 (+0.030 vs softmax; @3750 3.267, @4000 3.302) / softmax 6e-4 3.373 / wstieltjes 6e-4 3.385 (+0.012; @3500 3.328); asentmax 6e-4 val@2000 3.538; projected total ~118 GPU-h (fits remaining 86.46 GPU-h with ~45 margin) | 8807912 archived | segment 5 (8807913_0-4) RUNNING since 07:02 (wstieltjes 1.2e-3 finishes + 4 evals in seg 5, ETA ~09:45), 8807914-8807919 PENDING (Dependency) | nothing new submitted (e012 in flight; remote checkout stays at 63f607f)
