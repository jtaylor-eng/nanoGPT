#!/bin/bash
# Official RULER S-NIAH-1 + S-NIAH-2 pre-flight / suite array over checkpoints.
# Usage: sbatch --array=0-N --export=ALL,REPO=...,RUNS_FILE=... osc/eval_ruler.sbatch
# Each line of RUNS_FILE is: <tag>/<row>/<lr>  (e.g., 350m_qkn_rng/wstieltjes_q3_d2_xs_qkn/lr1.2e-3)
#SBATCH --job-name=eval_ruler
#SBATCH --account=PAS2836
#SBATCH --partition=debug-nextgen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:55:00
#SBATCH --exclude=a0339
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err

set -euo pipefail
source "$REPO/osc/env.sh"
VENV=${EVAL_VENV:-$SCRATCH/venvs/nanogpt-eval}
export TIKTOKEN_CACHE_DIR=${TIKTOKEN_CACHE_DIR:-$SCRATCH/.tiktoken-cache}

RUNS_FILE=${RUNS_FILE:?pass RUNS_FILE}
ESSAY_JSON=${ESSAY_JSON:-$SCRATCH/nanogpt_data/ruler/PaulGrahamEssays.json}
TASKS=${TASKS:-s_niah_1,s_niah_2}
LENGTHS=${LENGTHS:-2048,4096,8192,16384}
N_PER_LENGTH=${N_PER_LENGTH:-100}
OUT_NAME=${OUT_NAME:-ruler_sniah.json}

RUN_REL=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$RUNS_FILE")
[ -n "$RUN_REL" ] || { echo "empty RUN_REL for task $SLURM_ARRAY_TASK_ID" >&2; exit 2; }
OUT_DIR="$LM_RESULTS/$RUN_REL"
[ -f "$OUT_DIR/ckpt.pt" ] || { echo "missing $OUT_DIR/ckpt.pt" >&2; exit 3; }

echo "=== eval_ruler task=$SLURM_ARRAY_TASK_ID run=$RUN_REL host=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$VENV/bin/python" "$REPO/eval_ruler.py" \
  --out_dir="$OUT_DIR" \
  --tasks="$TASKS" \
  --essay_json="$ESSAY_JSON" \
  --lengths="$LENGTHS" \
  --n_per_length="$N_PER_LENGTH" \
  --out_name="$OUT_NAME"
