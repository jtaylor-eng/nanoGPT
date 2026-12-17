#!/usr/bin/env bash
# Submit e001: CPU-only DCLM-Edu tokenization job (dclm_prep) + gated Tier-2 A100 probe (chinchilla_probe).
# Precondition: raw parquet shards already downloaded on login node via data/dclm_edu/fetch_parquets.sh.
# Usage on ascend login node:
#   REPO=/fs/scratch/PAS2836/jacktaylor/wt/nanogpt/lm350m-chinchilla-dclm bash $REPO/osc/submit_chinchilla_e001.sh
set -euo pipefail

export SCRATCH=${SCRATCH:-/fs/scratch/PAS2836/$USER}
export REPO=${REPO:?REPO must be set}
export DATA_DIR=${DATA_DIR:-$SCRATCH/nanogpt_data/dclm_edu_8B}
source "$REPO/osc/env.sh"

cd "$REPO"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "dirty tree in $REPO"; exit 1; }
SHA=$(git rev-parse --short HEAD)

NI=$(cat "$LM_RESULTS/NUM_ITER" 2>/dev/null || echo "")
[ "$NI" = "15" ] || { echo "ERROR: expected $LM_RESULTS/NUM_ITER=15, got '$NI'"; exit 1; }

SLURM_DIR=$LM_RESULTS/350m_dclm_chinchilla/slurm
mkdir -p "$SLURM_DIR"
cd "$SLURM_DIR"

dep=()
prep_jid=""
if [ -f "$DATA_DIR/train.bin" ] && [ -f "$DATA_DIR/val.bin" ] && [ -f "$DATA_DIR/manifest.json" ]; then
  echo "dclm_edu_8B already built in $DATA_DIR; skipping dclm_prep"
else
  for f in 000_00000.parquet 000_00001.parquet 000_00002.parquet 000_00003.parquet \
           000_00004.parquet 000_00005.parquet 000_00006.parquet 000_00007.parquet \
           099_00009.parquet; do
    [ -s "$DATA_DIR/raw/$f" ] || { echo "ERROR: missing $DATA_DIR/raw/$f (run fetch_parquets.sh first)" >&2; exit 1; }
  done
  prep_jid=$(sbatch --parsable \
    --output="$SLURM_DIR/%x_%j.log" \
    --export="ALL,REPO=$REPO,OUT_DIR=$DATA_DIR,RAW_DIR=$DATA_DIR/raw" \
    "$REPO/data/dclm_edu/prep_dclm_edu.sbatch")
  dep=(--dependency="afterok:$prep_jid")
fi

probe_jid=$(sbatch --parsable \
  --output="$SLURM_DIR/%x_%j.log" \
  "${dep[@]}" \
  --export="ALL,REPO=$REPO,DATA_SRC_OVERRIDE=$DATA_DIR,RUN_TESTS=1" \
  "$REPO/osc/probe_chinchilla.sbatch")

echo "=== lm350m-chinchilla-dclm e001 submit commit=$SHA repo=$REPO num_iter=$NI ==="
[ -n "$prep_jid" ] && echo "dclm_prep (CPU-only):     $prep_jid"
echo "chinchilla_probe (Tier-2): $probe_jid"
