#!/usr/bin/env bash
# Submit e003 (350M lr=1.2e-3 3-row QK-Norm head-to-head on fineweb25B, 4770 steps, seed 1337).
# Matches lm350m-qdf e012 architecture/protocol via CONFIG=lm_stieltjes_125m.py + MICRO_BATCH=8
# (sets batch_size=8, accum=32, eval_iters=24, final_eval_iters=200) + TRAIN_EXTRA="--n_layer=24 --n_head=16 --n_embd=1024"
# without modifying config/* or osc/run_lm.sh.
#
# Right-sized from e001 Tier-2 A100 probes + e012 full-accum actuals (WALL_LIMIT_S=13800 = 3.833 h/seg, --time=4:15:00):
#   - softmax_xs_qkn                (e001 22.09 h, e012 22.2 h + 0.41 h evals): ~22.6 h -> 6 segs (7 max)
#   - wstieltjes_q3_d2_xs_qkn       (e001 22.12 h, e012 17.7 h + 0.22 h evals): ~18-22.3 h -> 5-6 segs (7 max)
#   - aswstieltjes_q3_d2_zi_xs_qkn  (e001 22.72 h + ~0.25 h evals):             ~18.5-23.0 h -> 5-6 segs (7 max)
# Submitted as a single 3-task array (--array=0-2) chained over 7 segments (7 job IDs <= max_jobs_in_flight).
# Finished rows exit immediately (<10 s) on any trailing segment once TRAIN_DONE and all 4 eval jsons exist.
#
# Usage on ascend login node (use immutable .sha/<sha> worktree if earlier jobs are still running):
#   REPO=/fs/scratch/PAS2836/jacktaylor/wt/nanogpt/qk-norm-350m/.sha/<sha> bash $REPO/osc/submit_qkn_e003.sh
set -euo pipefail
export SCRATCH=/fs/scratch/PAS2836/$USER
export REPO=${REPO:?REPO must be set}
export DATA_SRC_OVERRIDE=$SCRATCH/nanogpt_data/fineweb25B
source "$REPO/osc/env.sh"

cd "$REPO"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "dirty tree in $REPO"; exit 1; }
SHA=$(git rev-parse --short HEAD)

# Sanity-check NUM_ITER=15 and fineweb25B before submitting
NI=$(cat "$LM_RESULTS/NUM_ITER" 2>/dev/null || echo "")
[ "$NI" = "15" ] || { echo "ERROR: expected $LM_RESULTS/NUM_ITER=15, got '$NI'"; exit 1; }
NTOK=$(( $(stat -L -c %s "$DATA_SRC_OVERRIDE/train.bin") / 2 ))
[ "$NTOK" -ge 2490000000 ] || { echo "ERROR: fineweb25B train_tokens=$NTOK < 2490000000"; exit 1; }

SLURM_DIR=$LM_RESULTS/350m_qkn_rng/slurm
mkdir -p "$SLURM_DIR"
cd "$SLURM_DIR"

MANIFEST=$SLURM_DIR/manifest_e003.txt
cat > "$MANIFEST" <<'EOF'
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True softmax_xs_qkn 1.2e-3 1337
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True wstieltjes_q3_d2_xs_qkn 1.2e-3 1337
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True aswstieltjes_q3_d2_zi_xs_qkn 1.2e-3 1337
EOF

# Export TRAIN_EXTRA so --export=ALL,... inherits spaces cleanly without comma-splitting ambiguity.
export TRAIN_EXTRA="--n_layer=24 --n_head=16 --n_embd=1024"
export MICRO_BATCH=8
COMMON_EXP="ALL,REPO=$REPO,CONFIG=lm_stieltjes_125m.py,MICRO_BATCH=8,DATA_SRC_OVERRIDE=$DATA_SRC_OVERRIDE,MIN_TRAIN_TOKENS=2490000000,RESULTS_TAG=350m_qkn_rng,WALL_LIMIT_S=13800,MANIFEST=$MANIFEST"

N_SEGS=${N_SEGS:-7}
N_TASKS=$(( $(wc -l < "$MANIFEST") - 1 ))
prev=""
ids=()
for seg in $(seq 1 "$N_SEGS"); do
  dep=()
  [ -n "$prev" ] && dep=(--dependency="afterany:$prev")
  jid=$(sbatch --parsable \
    --job-name="qkn_e003_s${seg}" \
    --time=4:15:00 \
    --exclude=a0339 \
    --output="$SLURM_DIR/%x_%A_%a.log" \
    --array="0-$N_TASKS" \
    "${dep[@]}" \
    --export="$COMMON_EXP" \
    "$REPO/osc/lm_array.sbatch")
  ids+=("$jid")
  prev="$jid"
done

echo "=== qk-norm-350m e003 submit commit=$SHA repo=$REPO num_iter=$NI train_tokens=$NTOK ==="
echo "qkn_e003 (3 rows x ${N_SEGS} segs): ${ids[*]}"
