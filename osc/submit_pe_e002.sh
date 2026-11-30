#!/usr/bin/env bash
# Submit e002 (Batch 1: 0% and 50% NoPE across RoPE & LeRoPE, 12 runs at 125M, T=2048, 2.5B tokens).
# Right-sized from e001 A100 probes:
#   - softmax (4 tasks, ~4.8h train + ~0.2h evals): 2 segments of 4:15 (WALL_LIMIT_S=13800)
#   - sparse  (8 tasks, ~11.2-12.5h train + ~0.35h evals): 4 segments of 4:15 (WALL_LIMIT_S=13800)
# Usage on ascend login node:
#   REPO=/fs/scratch/PAS2836/jacktaylor/wt/nanogpt/pe-rope-lerope bash osc/submit_pe_e002.sh
set -euo pipefail
export SCRATCH=/fs/scratch/PAS2836/$USER
export REPO=${REPO:?REPO must be set}
export DATA_SRC_OVERRIDE=$SCRATCH/nanogpt_data/fineweb25B
source "$REPO/osc/env.sh"

cd "$REPO"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "dirty tree in $REPO"; exit 1; }
SHA=$(git rev-parse --short HEAD)

SLURM_DIR=$LM_RESULTS/125m_pe_rng/slurm
mkdir -p "$SLURM_DIR"
cd "$SLURM_DIR"

M_SOFT=$SLURM_DIR/manifest_e002_soft.txt
cat > "$M_SOFT" <<'EOF'
softmax_rope_r12 1.2e-3 1337
softmax_rope_r6 1.2e-3 1337
softmax_lerope_r12 1.2e-3 1337
softmax_lerope_r6 1.2e-3 1337
EOF

M_SPARSE=$SLURM_DIR/manifest_e002_sparse.txt
cat > "$M_SPARSE" <<'EOF'
wstieltjes_q3_d2_rope_r12 1.2e-3 1337
wstieltjes_q3_d2_rope_r6 1.2e-3 1337
wstieltjes_q3_d2_lerope_r12 1.2e-3 1337
wstieltjes_q3_d2_lerope_r6 1.2e-3 1337
asentmax_zi_rope_r12 1.2e-3 1337
asentmax_zi_rope_r6 1.2e-3 1337
asentmax_zi_lerope_r12 1.2e-3 1337
asentmax_zi_lerope_r6 1.2e-3 1337
EOF

COMMON_EXP="ALL,REPO=$REPO,CONFIG=lm_stieltjes_125m.py,DATA_SRC_OVERRIDE=$DATA_SRC_OVERRIDE,MIN_TRAIN_TOKENS=2490000000,RESULTS_TAG=125m_pe_rng,WALL_LIMIT_S=13800"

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

echo "=== e002 submit commit=$SHA repo=$REPO ==="
submit_chain pe_e002_soft "$M_SOFT" 2
submit_chain pe_e002_sp   "$M_SPARSE" 4
