#!/bin/bash
# Exact wrapper invoked by osc/smollm3_e001_*.sbatch (and pre-submit smoke).
# Always runs from an isolated empty directory using absolute paths.
set -euo pipefail

MODE="${1:?usage: run_smollm3_e001.sh <smoke|prep_probe|baseline>}"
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
RUNDIR="${TMPDIR:-/tmp}/smollm3_${MODE}_${SLURM_JOB_ID:-$$}"
mkdir -p "$RUNDIR"
cd "$RUNDIR"

PYTHON="${PYTHON_BIN:-$VENV/bin/python}"
echo "=== smollm3 e001 ($MODE) sha=$SHA cwd=$(pwd) python=$PYTHON ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
fi

case "$MODE" in
  smoke)
    "$PYTHON" "$REPO/tests/test_smollm3_attn.py"
    "$PYTHON" -m py_compile \
      "$REPO/smollm3/patch_attn.py" \
      "$REPO/smollm3/data_prep.py" \
      "$REPO/smollm3/eval_long.py" \
      "$REPO/smollm3/eval_niah.py" \
      "$REPO/smollm3/eval_lambada.py" \
      "$REPO/smollm3/train_lora.py" \
      "$REPO/smollm3/probe_e001.py"
    echo "SMOKE_OK sha=$SHA"
    ;;

  prep_probe)
    OUT="$RES_DIR/e001"
    mkdir -p "$OUT" "$DATA_DIR"
    if [ ! -f "$DATA_DIR/meta.json" ] || [ ! -f "$DATA_DIR/fineweb_train.bin" ] || [ ! -f "$DATA_DIR/arxiv_65536.bin" ] || [ ! -f "$DATA_DIR/pg19_65536.bin" ]; then
      echo "--- Step 1: Preparing SmolLM3 uint32 datasets into $DATA_DIR ---"
      "$PYTHON" "$REPO/smollm3/data_prep.py" \
        --model_id "$MODEL_ID" \
        --out_dir "$DATA_DIR" \
        --fineweb_dir "$SCRATCH/nanogpt_data/fineweb10B" \
        --long_eval_dir "$SCRATCH/nanogpt_data/long_eval" \
        --pg19_parquet "$DATA_DIR/raw/pg19_test.parquet" \
        --train_tokens 120000000 \
        --val_tokens 2500000 \
        --n_long_docs 64
    else
      echo "--- Step 1: $DATA_DIR already prepared, skipping data_prep.py ---"
    fi

    echo "--- Step 2: CUDA unit, GQA parity, tokenizer, and 20/20 gen_check tests ---"
    RUN_SMOLLM3_MODEL_TESTS=1 SMOLLM3_MODEL_ID="$MODEL_ID" SMOLLM3_DATA_DIR="$DATA_DIR" \
      "$PYTHON" "$REPO/tests/test_smollm3_attn.py"

    echo "--- Step 3: Native NoPE score gaps, zero-shot (q,d,s0) sweep, residuals, LoRA throughput probe ---"
    "$PYTHON" "$REPO/smollm3/probe_e001.py" \
      --model_id "$MODEL_ID" \
      --data_dir "$DATA_DIR" \
      --out_json "$OUT/probe_e001.json" \
      --stage all \
      --n_docs_sweep 16 \
      --n_probe_steps 15 \
      --num_iter 20
    echo "PREP_PROBE_DONE sha=$SHA"
    ;;

  baseline)
    OUT="$RES_DIR/e001/native_softmax_zero_shot"
    mkdir -p "$OUT"
    if [ ! -f "$OUT/lambada.json" ]; then
      echo "--- Baseline 1/4: LAMBADA OpenAI ---"
      "$PYTHON" "$REPO/smollm3/eval_lambada.py" \
        --model_id "$MODEL_ID" \
        --mode softmax \
        --batch_size 16 \
        --out_json "$OUT/lambada.json"
    else
      echo "--- Baseline 1/4: $OUT/lambada.json exists, skipping ---"
    fi

    if [ ! -f "$OUT/arxiv_64k.json" ]; then
      echo "--- Baseline 2/4: ArXiv 4k..64k (32 docs) ---"
      "$PYTHON" "$REPO/smollm3/eval_long.py" \
        --model_id "$MODEL_ID" \
        --mode softmax \
        --data_file "$DATA_DIR/arxiv_65536.bin" \
        --doc_len 65537 \
        --lengths 4096,8192,16384,32768,65536 \
        --max_docs 32 \
        --chunk_size 2048 \
        --out_json "$OUT/arxiv_64k.json"
    else
      echo "--- Baseline 2/4: $OUT/arxiv_64k.json exists, skipping ---"
    fi

    if [ ! -f "$OUT/pg19_64k.json" ]; then
      echo "--- Baseline 3/4: PG-19 4k..64k (32 docs) ---"
      "$PYTHON" "$REPO/smollm3/eval_long.py" \
        --model_id "$MODEL_ID" \
        --mode softmax \
        --data_file "$DATA_DIR/pg19_65536.bin" \
        --doc_len 65537 \
        --lengths 4096,8192,16384,32768,65536 \
        --max_docs 32 \
        --chunk_size 2048 \
        --out_json "$OUT/pg19_64k.json"
    else
      echo "--- Baseline 3/4: $OUT/pg19_64k.json exists, skipping ---"
    fi

    if [ ! -f "$OUT/niah.json" ]; then
      echo "--- Baseline 4/4: NIAH v2 4k..64k (100 trials/length) ---"
      "$PYTHON" "$REPO/smollm3/eval_niah.py" \
        --model_id "$MODEL_ID" \
        --mode softmax \
        --haystack_bin "$DATA_DIR/pg19_65536.bin" \
        --lengths 4096,8192,16384,32768,65536 \
        --n_trials 100 \
        --gen_check 20 \
        --seed 42 \
        --out_json "$OUT/niah.json"
    else
      echo "--- Baseline 4/4: $OUT/niah.json exists, skipping ---"
    fi
    echo "BASELINE_DONE sha=$SHA"
    ;;

  *)
    echo "Unknown mode: $MODE" >&2
    exit 1
    ;;
esac
