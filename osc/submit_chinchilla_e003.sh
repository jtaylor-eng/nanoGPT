#!/usr/bin/env bash
# Submit e003 (350M 1-Chinchilla 4-row unnormalized sweep on dclm_edu_8B, 13,500 steps = 7.078B tokens,
# lr=3e-4, min_lr=3e-5, warmup_iters=1350 matching arXiv 2506.16640 App. G.3, seed 1337).
# Uses CONFIG=lm_stieltjes_350m_chinchilla.py with TRAIN_EXTRA=--warmup_iters=1350.
#
# Right-sized from e001 Tier-2 A100 probe (9119348) + e002 seg-1 actuals (WALL_LIMIT_S=13800 = 3.833 h/seg, --time=4:15:00):
#   - softmax_xs                 (~62 h train + ~1.6 h eval/overhead -> ~17 segs)
#   - asentmax_zi_xs             (~95 h train + ~2.3 h eval/overhead -> ~26 segs)
#   - wstieltjes_q3_d2_xs        (~61-65 h train + ~1.6 h eval/overhead -> ~17-18 segs)
#   - aswstieltjes_q3_d2_zi_xs   (~62-64 h train + ~1.6 h eval/overhead -> ~17-18 segs)
#
# Batch controls (all optional env vars):
#   START_SEG=1 END_SEG=8        segment range to submit (keeps total jobs_in_flight <= 20 alongside e002)
#   PREV_JOB=""                  optional prior array job ID to chain afterany:PREV_JOB
#   ROWS="all"                   space-separated row subset (default: all 4 rows; e.g. "asentmax_zi_xs" for segs 19-26)
#   DRY_RUN=0                    if 1, print sbatch commands without submitting
#
# Usage on ascend login node:
#   REPO=/fs/scratch/PAS2836/jacktaylor/wt/nanogpt/lm350m-chinchilla-dclm/.sha/<sha> bash $REPO/osc/submit_chinchilla_e003.sh
set -euo pipefail

export SCRATCH=${SCRATCH:-/fs/scratch/PAS2836/$USER}
export REPO=${REPO:?REPO must be set}
export DATA_SRC_OVERRIDE=${DATA_SRC_OVERRIDE:-$SCRATCH/nanogpt_data/dclm_edu_8B}
source "$REPO/osc/env.sh"

cd "$REPO"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "ERROR: dirty tree in $REPO" >&2; exit 1; }
SHA=$(git rev-parse --short HEAD)

# Pre-submit integrity checks
NI=$(cat "$LM_RESULTS/NUM_ITER" 2>/dev/null || echo "")
[ "$NI" = "15" ] || { echo "ERROR: expected $LM_RESULTS/NUM_ITER=15, got '$NI'" >&2; exit 1; }
[ -f "$REPO/config/lm_stieltjes_350m_chinchilla.py" ] || { echo "ERROR: missing config/lm_stieltjes_350m_chinchilla.py" >&2; exit 1; }
[ -s "$REPO/data/arxiv_long/arxiv_long.bin" ] || { echo "ERROR: missing data/arxiv_long/arxiv_long.bin" >&2; exit 1; }
[ -s "$REPO/data/pg19_long/pg19_long.bin" ] || { echo "ERROR: missing data/pg19_long/pg19_long.bin" >&2; exit 1; }

NTOK=$(( $(stat -L -c %s "$DATA_SRC_OVERRIDE/train.bin") / 2 ))
VTOK=$(( $(stat -L -c %s "$DATA_SRC_OVERRIDE/val.bin") / 2 ))
[ "$NTOK" -ge 7050000000 ] || { echo "ERROR: train_tokens=$NTOK < 7050000000" >&2; exit 1; }
[ "$VTOK" -ge 20000000 ] || { echo "ERROR: val_tokens=$VTOK < 20000000" >&2; exit 1; }

START_SEG=${START_SEG:-1}
END_SEG=${END_SEG:-8}
PREV_JOB=${PREV_JOB:-}
ROWS=${ROWS:-all}
DRY_RUN=${DRY_RUN:-0}

SLURM_DIR=$LM_RESULTS/350m_dclm_chinchilla/slurm
mkdir -p "$SLURM_DIR"
cd "$SLURM_DIR"

MANIFEST=$SLURM_DIR/manifest_e003_s${START_SEG}_${END_SEG}.txt
: > "$MANIFEST"
if [ "$ROWS" = "all" ]; then
  ROW_LIST=(
    softmax_xs
    asentmax_zi_xs
    wstieltjes_q3_d2_xs
    aswstieltjes_q3_d2_zi_xs
  )
else
  read -r -a ROW_LIST <<< "$ROWS"
fi

# Validate every row name via rows.sh before writing manifest
source "$REPO/osc/rows.sh"
for r in "${ROW_LIST[@]}"; do
  row_args "$r" > /dev/null
  echo "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRAIN_EXTRA=--warmup_iters=1350 $r 3e-4 1337" >> "$MANIFEST"
done

unset MICRO_BATCH TRAIN_EXTRA SKIP_EVAL || true
COMMON_EXP="ALL,REPO=$REPO,CONFIG=lm_stieltjes_350m_chinchilla.py,DATA_SRC_OVERRIDE=$DATA_SRC_OVERRIDE,MIN_TRAIN_TOKENS=7050000000,RESULTS_TAG=350m_dclm_chinchilla,WALL_LIMIT_S=13800,MANIFEST=$MANIFEST"

N_TASKS=$(( $(wc -l < "$MANIFEST") - 1 ))
prev="$PREV_JOB"
ids=()
for seg in $(seq "$START_SEG" "$END_SEG"); do
  dep=()
  [ -n "$prev" ] && dep=(--dependency="afterany:$prev")
  cmd=(sbatch --parsable
    --job-name="chin_e003_s${seg}"
    --time=4:15:00
    --exclude=a0339
    --output="$SLURM_DIR/%x_%A_%a.log"
    --array="0-$N_TASKS"
    "${dep[@]}"
    --export="$COMMON_EXP"
    "$REPO/osc/lm_array.sbatch")
  if [ "$DRY_RUN" = "1" ]; then
    echo "DRY_RUN: ${cmd[*]}"
    ids+=("DRY_${seg}")
    prev="DRY_${seg}"
  else
    jid=$("${cmd[@]}")
    ids+=("$jid")
    prev="$jid"
  fi
done

echo "=== lm350m-chinchilla-dclm e003 submit commit=$SHA repo=$REPO num_iter=$NI train_tokens=$NTOK val_tokens=$VTOK ==="
echo "manifest ($((N_TASKS + 1)) rows): $MANIFEST"
echo "chin_e003 segs ${START_SEG}..${END_SEG}: ${ids[*]}"
