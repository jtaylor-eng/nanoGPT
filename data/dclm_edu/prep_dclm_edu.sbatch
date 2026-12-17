#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=dclm_prep
#SBATCH --partition=debug-nextgen
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=0:55:00
#SBATCH --exclude=a0339
#SBATCH --output=%x_%j.log
# CPU-only tokenization of prefetched HuggingFaceTB/dclm-edu parquet shards -> uint16 train.bin / val.bin.
# Zero GPUs requested (0 GPU-hours). Deletes raw/*.parquet only after all assertions pass.
set -euo pipefail

export SCRATCH=${SCRATCH:-/fs/scratch/PAS2836/$USER}
export REPO=${REPO:?REPO must be set}
export OUT_DIR=${OUT_DIR:-$SCRATCH/nanogpt_data/dclm_edu_8B}
export RAW_DIR=${RAW_DIR:-$OUT_DIR/raw}
export TIKTOKEN_CACHE_DIR=${TIKTOKEN_CACHE_DIR:-$SCRATCH/.tiktoken-cache}
export HF_HUB_OFFLINE=1
VENV=${EVAL_VENV:-$SCRATCH/venvs/nanogpt-eval}

echo "=== dclm_prep host=$(hostname) job=$SLURM_JOB_ID cpus=${SLURM_CPUS_PER_TASK:-16} commit=$(git -C "$REPO" rev-parse --short HEAD) ==="
"$VENV/bin/python" "$REPO/data/dclm_edu/tokenize_dclm_edu.py" \
  --raw-dir "$RAW_DIR" \
  --out-dir "$OUT_DIR" \
  --train-shards 000_00000.parquet 000_00001.parquet 000_00002.parquet 000_00003.parquet \
                 000_00004.parquet 000_00005.parquet 000_00006.parquet 000_00007.parquet \
  --val-shard 099_00009.parquet \
  --val-target-tokens 30000000 \
  --min-train-tokens 7500000000 \
  --min-val-tokens 20000000 \
  --num-threads "${SLURM_CPUS_PER_TASK:-16}" \
  --batch-size 8192 \
  --cleanup-raw

ls -lh "$OUT_DIR/train.bin" "$OUT_DIR/val.bin" "$OUT_DIR/manifest.json"
echo "=== dclm_prep DONE ==="
