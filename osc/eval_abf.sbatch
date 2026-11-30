#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=pe_eval_abf
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:30:00
#SBATCH --exclude=a0339
#SBATCH --output=%x_%j.log
# Inference-only ABF (--rope_base_override=500000) evaluation on trained PE checkpoints.
# Usage:
#   Single job:  sbatch --export=ALL,REPO=$REPO,ROWS="softmax_rope_r12 softmax_rope_r6" $REPO/osc/eval_abf.sbatch
#   Array job:   sbatch --array=0-7 --export=ALL,REPO=$REPO,MANIFEST=$M $REPO/osc/eval_abf.sbatch
set -euo pipefail
export SCRATCH=/fs/scratch/PAS2836/$USER
export DATA_SRC_OVERRIDE=${DATA_SRC_OVERRIDE:-$SCRATCH/nanogpt_data/fineweb25B}
export DATA_SRC=$DATA_SRC_OVERRIDE
source "${REPO:?REPO must be set}/osc/env.sh"
source "$VENV/bin/activate"

RESULTS_TAG=${RESULTS_TAG:-125m_pe_rng}
LR=${LR:-1.2e-3}
SEED=${SEED:-1337}
ROPE_BASE=${ROPE_BASE:-500000}
OUT_SUFFIX=${OUT_SUFFIX:-_abf}
FORCE=${FORCE:-0}

echo "=== eval_abf host=$(hostname) job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-none} commit=$(git -C "$REPO" rev-parse --short HEAD) rope_base=$ROPE_BASE ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Stage only val.bin to node-local NVMe
VAL_DIR=${TMPDIR:-/tmp}/eval_abf_val
mkdir -p "$VAL_DIR"
if [ ! -f "$VAL_DIR/val.bin" ]; then
  cp -L "$DATA_SRC/val.bin" "$VAL_DIR/val.bin"
fi

# Run from an empty working directory with absolute paths
EMPTY_CWD=${TMPDIR:-/tmp}/eval_abf_cwd
mkdir -p "$EMPTY_CWD"
cd "$EMPTY_CWD"

# Resolve target (row, lr, seed) list from MANIFEST (array mode) or ROWS (loop mode)
TARGETS=()
if [ -n "${MANIFEST:-}" ]; then
  LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
  [ -n "$LINE" ] || { echo "empty manifest line for task $SLURM_ARRAY_TASK_ID"; exit 2; }
  TARGETS+=("$LINE")
elif [ -n "${ROWS:-}" ]; then
  for r in $ROWS; do
    TARGETS+=("$r $LR $SEED")
  done
else
  echo "Either ROWS or MANIFEST must be set"
  exit 2
fi

for entry in "${TARGETS[@]}"; do
  read -r row lr seed <<< "$entry"
  lr=${lr:-$LR}
  seed=${seed:-$SEED}
  OUT="$LM_RESULTS/$RESULTS_TAG/$row/lr$lr"
  [ "$seed" != "1337" ] && OUT="${OUT}_s$seed"
  if [ ! -f "$OUT/TRAIN_DONE" ] || [ ! -f "$OUT/ckpt.pt" ]; then
    echo "ERROR: $OUT missing TRAIN_DONE or ckpt.pt"
    exit 3
  fi
  LOG="$OUT/eval_abf.log"
  echo "[$(date '+%m-%d %H:%M:%S')] eval_abf $row lr=$lr seed=$seed rope_base=$ROPE_BASE host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git -C "$REPO" rev-parse --short HEAD)" | tee -a "$LOG"

  if [ "$FORCE" = "1" ] || [ ! -f "$OUT/lengths_16k${OUT_SUFFIX}.json" ]; then
    python "$REPO/eval_lengths.py" --out_dir="$OUT" --data_dir="$VAL_DIR" \
      --lengths=512,1024,2048,4096,8192,16384 --batch_tokens=16384 \
      --stats_lengths=512,4096,16384 --stats_seqs=2 \
      --rope_base_override="$ROPE_BASE" --out_name="lengths_16k${OUT_SUFFIX}.json" >> "$LOG" 2>&1
    echo "[$(date '+%m-%d %H:%M:%S')] eval16k${OUT_SUFFIX} exit $?" | tee -a "$LOG"
  fi

  if [ "$FORCE" = "1" ] || [ ! -f "$OUT/arxiv${OUT_SUFFIX}.json" ]; then
    python "$REPO/eval_lengths.py" --out_dir="$OUT" --data_file="$REPO/data/arxiv_long/arxiv_long.bin" --doc_len=16385 \
      --lengths=512,1024,2048,4096,8192,16384 --batch_tokens=16384 \
      --stats_lengths=512,16384 --stats_seqs=2 \
      --rope_base_override="$ROPE_BASE" --out_name="arxiv${OUT_SUFFIX}.json" >> "$LOG" 2>&1
    echo "[$(date '+%m-%d %H:%M:%S')] arxiv${OUT_SUFFIX} exit $?" | tee -a "$LOG"
  fi

  if [ "$FORCE" = "1" ] || [ ! -f "$OUT/pg19${OUT_SUFFIX}.json" ]; then
    python "$REPO/eval_lengths.py" --out_dir="$OUT" --data_file="$REPO/data/pg19_long/pg19_long.bin" --doc_len=16385 \
      --lengths=512,1024,2048,4096,8192,16384 --batch_tokens=16384 \
      --stats_lengths= \
      --rope_base_override="$ROPE_BASE" --out_name="pg19${OUT_SUFFIX}.json" >> "$LOG" 2>&1
    echo "[$(date '+%m-%d %H:%M:%S')] pg19${OUT_SUFFIX} exit $?" | tee -a "$LOG"
  fi

  python - "$row" "$OUT" "$OUT_SUFFIX" <<'PY'
import json, sys
row, out, suf = sys.argv[1], sys.argv[2], sys.argv[3]
fw = json.load(open(f"{out}/lengths_16k{suf}.json"))["lengths"]
ax = json.load(open(f"{out}/arxiv{suf}.json"))["lengths"]
pg = json.load(open(f"{out}/pg19{suf}.json"))["lengths"]
print(
    f"ABF {row:28s} "
    f"FW(2k={fw['2048']['val_loss']:.4f}, 4k={fw['4096']['val_loss']:.4f}, 16k={fw['16384']['val_loss']:.4f}) "
    f"ArXiv(2k={ax['2048']['val_loss']:.4f}, 4k={ax['4096']['val_loss']:.4f}, 16k={ax['16384']['val_loss']:.4f}) "
    f"PG19(2k={pg['2048']['val_loss']:.4f}, 16k={pg['16384']['val_loss']:.4f})"
)
PY
done
echo "=== eval_abf DONE ($(date '+%H:%M:%S')) ==="
