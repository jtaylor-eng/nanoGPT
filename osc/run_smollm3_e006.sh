#!/bin/bash
# Exact wrapper invoked by osc/smollm3_e006_*.sbatch (and pre-submit smoke).
# Always runs from an isolated empty directory using absolute paths.
set -euo pipefail

MODE="${1:?usage: run_smollm3_e006.sh <smoke|train_task|eval_ppl_task|eval_sniah_task|eval_mkniah_task|eval_niah_yarn_task> [task_idx]}"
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
RUNDIR="${TMPDIR:-/tmp}/smollm3_e006_${MODE}_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$RUNDIR"
cd "$RUNDIR"

PYTHON="${PYTHON_BIN:-$VENV/bin/python}"
echo "=== smollm3 e006 ($MODE) sha=$SHA cwd=$(pwd) python=$PYTHON ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
fi

# 2-row backlog item 3 matched 65.54M-token LoRA adaptation manifest (exact e004 protocol):
# T=8192, mb=1, ga=4 -> 32,768 tok/step, 2000 steps = 65,536,000 tokens (0.55 epochs of 120M train.bin)
# lr=1e-4 -> min_lr=1e-5, warmup=100, r=32, alpha=64, seed=1337, q=3.0, num_iter=15, entmax_niter=10, as_zero_init=0.05
# Format: tag mode layers window
ROWS=(
  "asentmax_nope9_lora asentmax nope9 0.0"
  "wstieltjes_d8_all36_lora wstieltjes all36 8.0"
)

_resolve_row() {
  local idx="$1"
  if [ "$idx" -lt 0 ] || [ "$idx" -ge "${#ROWS[@]}" ]; then
    echo "ERROR: invalid task idx $idx (0..$((${#ROWS[@]} - 1)))" >&2
    exit 1
  fi
  read -r TAG PMODE LAYERS WIN <<< "${ROWS[$idx]}"
  OUT="$RES_DIR/e006/$TAG"
}

case "$MODE" in
  smoke)
    "$PYTHON" "$REPO/tests/test_smollm3_attn.py"
    "$PYTHON" -m py_compile \
      "$REPO/smollm3/patch_attn.py" \
      "$REPO/smollm3/data_prep.py" \
      "$REPO/smollm3/eval_long.py" \
      "$REPO/smollm3/eval_niah.py" \
      "$REPO/smollm3/eval_lambada.py" \
      "$REPO/smollm3/diag_nope.py" \
      "$REPO/smollm3/train_lora.py" \
      "$REPO/smollm3/probe_e005.py" \
      "$REPO/smollm3/plot_results.py"
    for i in "${!ROWS[@]}"; do
      read -r tag pmode layers win <<< "${ROWS[$i]}"
      echo "  row[$i]: tag=$tag mode=$pmode layers=$layers d=$win"
    done
    echo "SMOKE_E006_OK sha=$SHA"
    ;;

  train_task)
    IDX="${2:-${SLURM_ARRAY_TASK_ID:?missing task idx}}"
    _resolve_row "$IDX"
    mkdir -p "$OUT"
    echo "--- e006 train_task[$IDX]: tag=$TAG mode=$PMODE layers=$LAYERS d=$WIN out=$OUT ---"

    "$PYTHON" "$REPO/smollm3/train_lora.py" \
      --model_id "$MODEL_ID" \
      --data_dir "$DATA_DIR" \
      --out_dir "$OUT" \
      --mode "$PMODE" \
      --layers "$LAYERS" \
      --stieltjes_q 3.0 \
      --stieltjes_window "$WIN" \
      --stieltjes_num_iter 15 \
      --entmax_niter 10 \
      --logit_scale 1.0 \
      --as_zero_init 0.05 \
      --lora_r 32 \
      --lora_alpha 64 \
      --seq_len 8192 \
      --micro_batch 1 \
      --grad_accum 4 \
      --max_steps 2000 \
      --warmup_steps 100 \
      --lr 1e-4 \
      --min_lr 1e-5 \
      --weight_decay 0.01 \
      --grad_clip 1.0 \
      --chunk_size 2048 \
      --eval_interval 200 \
      --eval_seqs 32 \
      --log_interval 20 \
      --save_interval 200 \
      --seed 1337 \
      --wall_limit_s "${WALL_LIMIT_S:-12600}"

    if [ -f "$OUT/TRAIN_DONE" ]; then
      echo "TRAIN_TASK_COMPLETE tag=$TAG sha=$SHA"
    else
      echo "TRAIN_TASK_SEGMENT_CHECKPOINTED tag=$TAG sha=$SHA"
    fi
    ;;

  eval_ppl_task)
    IDX="${2:-${SLURM_ARRAY_TASK_ID:?missing task idx}}"
    _resolve_row "$IDX"
    if [ ! -f "$OUT/TRAIN_DONE" ]; then
      echo "ERROR: TRAIN_DONE missing in $OUT; refusing to eval incomplete adapter." >&2
      exit 3
    fi
    echo "--- e006 eval_ppl_task[$IDX]: tag=$TAG out=$OUT ---"

    if [ ! -f "$OUT/lambada.json" ]; then
      echo "--- Eval PPL 1/5: LAMBADA OpenAI ($TAG) ---"
      "$PYTHON" "$REPO/smollm3/eval_lambada.py" \
        --model_id "$MODEL_ID" \
        --adapter_dir "$OUT" \
        --batch_size 16 \
        --out_json "$OUT/lambada.json"
    fi

    if [ ! -f "$OUT/arxiv_64k.json" ]; then
      echo "--- Eval PPL 2/5: ArXiv 4k..64k 32 docs ($TAG) ---"
      "$PYTHON" "$REPO/smollm3/eval_long.py" \
        --model_id "$MODEL_ID" \
        --adapter_dir "$OUT" \
        --data_file "$DATA_DIR/arxiv_65536.bin" \
        --doc_len 65537 \
        --lengths 4096,8192,16384,32768,65536 \
        --max_docs 32 \
        --chunk_size 2048 \
        --out_json "$OUT/arxiv_64k.json"
    fi

    if [ ! -f "$OUT/pg19_64k.json" ]; then
      echo "--- Eval PPL 3/5: PG-19 4k..64k 32 docs ($TAG) ---"
      "$PYTHON" "$REPO/smollm3/eval_long.py" \
        --model_id "$MODEL_ID" \
        --adapter_dir "$OUT" \
        --data_file "$DATA_DIR/pg19_65536.bin" \
        --doc_len 65537 \
        --lengths 4096,8192,16384,32768,65536 \
        --max_docs 32 \
        --chunk_size 2048 \
        --out_json "$OUT/pg19_64k.json"
    fi

    if [ ! -f "$OUT/pg19_128k_yarn.json" ]; then
      echo "--- Eval PPL 4/5: PG-19 64k,128k YaRN=2.0 18 docs ($TAG) ---"
      "$PYTHON" "$REPO/smollm3/eval_long.py" \
        --model_id "$MODEL_ID" \
        --adapter_dir "$OUT" \
        --yarn_factor 2.0 \
        --data_file "$DATA_DIR/pg19_131072.bin" \
        --doc_len 131073 \
        --lengths 65536,131072 \
        --max_docs 18 \
        --chunk_size 2048 \
        --out_json "$OUT/pg19_128k_yarn.json"
    fi

    if [ ! -f "$OUT/nope_diag.json" ]; then
      echo "--- Eval PPL 5/5: Attention-support/AS-scaler/residual diag ($TAG) ---"
      "$PYTHON" "$REPO/smollm3/diag_nope.py" \
        --model_id "$MODEL_ID" \
        --adapter_dir "$OUT" \
        --data_file "$DATA_DIR/arxiv_65536.bin" \
        --doc_len 65537 \
        --lengths 4096,32768 \
        --n_docs 4 \
        --out_json "$OUT/nope_diag.json"
    fi
    echo "EVAL_PPL_DONE tag=$TAG sha=$SHA"
    ;;

  eval_sniah_task)
    IDX="${2:-${SLURM_ARRAY_TASK_ID:?missing task idx}}"
    _resolve_row "$IDX"
    if [ ! -f "$OUT/TRAIN_DONE" ]; then
      echo "ERROR: TRAIN_DONE missing in $OUT; refusing to eval incomplete adapter." >&2
      exit 3
    fi
    echo "--- e006 eval_sniah_task[$IDX]: tag=$TAG out=$OUT ---"
    if [ ! -f "$OUT/niah.json" ]; then
      echo "--- Eval S-NIAH-1 4k..64k 100 trials/len ($TAG) ---"
      "$PYTHON" "$REPO/smollm3/eval_niah.py" \
        --model_id "$MODEL_ID" \
        --adapter_dir "$OUT" \
        --haystack_bin "$DATA_DIR/pg19_65536.bin" \
        --lengths 4096,8192,16384,32768,65536 \
        --n_trials 100 \
        --n_distractors 0 \
        --seed 42 \
        --out_json "$OUT/niah.json"
    fi
    echo "EVAL_SNIAH_DONE tag=$TAG sha=$SHA"
    ;;

  eval_mkniah_task)
    IDX="${2:-${SLURM_ARRAY_TASK_ID:?missing task idx}}"
    _resolve_row "$IDX"
    if [ ! -f "$OUT/TRAIN_DONE" ]; then
      echo "ERROR: TRAIN_DONE missing in $OUT; refusing to eval incomplete adapter." >&2
      exit 3
    fi
    echo "--- e006 eval_mkniah_task[$IDX]: tag=$TAG out=$OUT ---"
    if [ ! -f "$OUT/mk_niah.json" ]; then
      echo "--- Eval MK-NIAH (8 distractors) 4k..64k 50 trials/len ($TAG) ---"
      "$PYTHON" "$REPO/smollm3/eval_niah.py" \
        --model_id "$MODEL_ID" \
        --adapter_dir "$OUT" \
        --haystack_bin "$DATA_DIR/pg19_65536.bin" \
        --lengths 4096,8192,16384,32768,65536 \
        --n_trials 50 \
        --n_distractors 8 \
        --seed 42 \
        --out_json "$OUT/mk_niah.json"
    fi
    echo "EVAL_MKNIAH_DONE tag=$TAG sha=$SHA"
    ;;

  eval_niah_yarn_task)
    IDX="${2:-${SLURM_ARRAY_TASK_ID:?missing task idx}}"
    _resolve_row "$IDX"
    if [ ! -f "$OUT/TRAIN_DONE" ]; then
      echo "ERROR: TRAIN_DONE missing in $OUT; refusing to eval incomplete adapter." >&2
      exit 3
    fi
    echo "--- e006 eval_niah_yarn_task[$IDX]: tag=$TAG out=$OUT ---"
    if [ ! -f "$OUT/niah_yarn.json" ]; then
      echo "--- Eval S-NIAH-1 96k,128k YaRN=2.0 40 trials/len ($TAG) ---"
      "$PYTHON" "$REPO/smollm3/eval_niah.py" \
        --model_id "$MODEL_ID" \
        --adapter_dir "$OUT" \
        --yarn_factor 2.0 \
        --haystack_bin "$DATA_DIR/pg19_131072.bin" \
        --lengths 98304,131072 \
        --n_trials 40 \
        --n_distractors 0 \
        --seed 42 \
        --out_json "$OUT/niah_yarn.json"
    fi
    echo "EVAL_NIAH_YARN_DONE tag=$TAG sha=$SHA"
    ;;

  *)
    echo "Unknown mode: $MODE" >&2
    exit 1
    ;;
esac
