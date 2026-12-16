#!/usr/bin/env bash
# Submit e002 (125M high-LR lr=2.4e-3 stress-test gate on fineweb25B, 4770 steps, seed 1337).
# Right-sized from e001 Tier-2 A100 probes (WALL_LIMIT_S=13800 = 3.83 h/seg, --time=4:15:00):
#   - wstieltjes_q3_d2_xs_qkn (8.96 h train + ~0.35 h evals = ~9.3 h): 3 segments
#   - asentmax_zi_xs_qkn      (13.37 h train + ~0.35 h evals = ~13.7 h): 4 segments
# Usage on ascend login node:
#   REPO=/fs/scratch/PAS2836/jacktaylor/wt/nanogpt/qk-norm-350m bash osc/submit_qkn_e002.sh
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

SLURM_DIR=$LM_RESULTS/125m_qkn_rng/slurm
mkdir -p "$SLURM_DIR"
cd "$SLURM_DIR"

M_WST=$SLURM_DIR/manifest_e002_wst.txt
cat > "$M_WST" <<'EOF'
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True wstieltjes_q3_d2_xs_qkn 2.4e-3 1337
EOF

M_ASE=$SLURM_DIR/manifest_e002_ase.txt
cat > "$M_ASE" <<'EOF'
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True asentmax_zi_xs_qkn 2.4e-3 1337
EOF

COMMON_EXP="ALL,REPO=$REPO,CONFIG=lm_stieltjes_125m.py,DATA_SRC_OVERRIDE=$DATA_SRC_OVERRIDE,MIN_TRAIN_TOKENS=2490000000,RESULTS_TAG=125m_qkn_rng,WALL_LIMIT_S=13800"

submit_chain() {
  local name=$1 manifest=$2 n_segs=$3
  local n_tasks=$(( $(wc -l < "$manifest") - 1 ))
  local prev="" ids=()
  for seg in $(seq 1 "$n_segs"); do
    local dep=()
    [ -n "$prev" ] && dep=(--dependency="afterany:$prev")
    local jid
    jid=$(sbatch --parsable \
      --job-name="${name}_s${seg}" \
      --time=4:15:00 \
      --exclude=a0339 \
      --output="$SLURM_DIR/%x_%A_%a.log" \
      --array="0-$n_tasks" \
      "${dep[@]}" \
      --export="$COMMON_EXP,MANIFEST=$manifest" \
      "$REPO/osc/lm_array.sbatch")
    ids+=("$jid")
    prev="$jid"
  done
  echo "${name}: ${ids[*]}"
}

echo "=== qk-norm-350m e002 submit commit=$SHA repo=$REPO num_iter=$NI train_tokens=$NTOK ==="
submit_chain qkn_e002_wst "$M_WST" 3
submit_chain qkn_e002_ase "$M_ASE" 4
