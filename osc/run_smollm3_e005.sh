#!/bin/bash
# Exact wrapper invoked by osc/smollm3_e005_probe.sbatch (and pre-submit smoke).
# Always runs from an isolated empty directory using absolute paths.
set -euo pipefail

MODE="${1:?usage: run_smollm3_e005.sh <smoke|probe>}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
source "$REPO/osc/smollm3_env.sh"

if [ "${ALLOW_DIRTY:-0}" != "1" ]; then
  if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
    echo "ERROR: dirty git tree in $REPO; commit before submitting." >&2
    exit 2
  fi
fi

SHA="$(git -C "$REPO" rev-parse --short HEAD)"
RUNDIR="${TMPDIR:-/tmp}/smollm3_e005_${MODE}_${SLURM_JOB_ID:-$$}"
mkdir -p "$RUNDIR"
cd "$RUNDIR"

PYTHON="${PYTHON_BIN:-$VENV/bin/python}"
echo "=== smollm3 e005 ($MODE) sha=$SHA cwd=$(pwd) python=$PYTHON ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
fi

case "$MODE" in
  smoke)
    "$PYTHON" "$REPO/tests/test_smollm3_attn.py"
    "$PYTHON" -m py_compile \
      "$REPO/smollm3/patch_attn.py" \
      "$REPO/smollm3/train_lora.py" \
      "$REPO/smollm3/eval_long.py" \
      "$REPO/smollm3/eval_niah.py" \
      "$REPO/smollm3/eval_lambada.py" \
      "$REPO/smollm3/diag_nope.py" \
      "$REPO/smollm3/probe_e005.py" \
      "$REPO/smollm3/plot_results.py"
    echo "SMOKE_E005_OK sha=$SHA"
    ;;

  probe)
    OUT_DIR="$RES_DIR/e005"
    mkdir -p "$OUT_DIR"
    "$PYTHON" "$REPO/tests/test_smollm3_attn.py"
    "$PYTHON" "$REPO/smollm3/probe_e005.py" \
      --model_id "$MODEL_ID" \
      --data_dir "$DATA_DIR" \
      --n_docs_sweep 16 \
      --out_json "$OUT_DIR/probe_e005.json"
    echo "PROBE_E005_DONE sha=$SHA"
    ;;

  *)
    echo "Unknown mode: $MODE" >&2
    exit 1
    ;;
esac
