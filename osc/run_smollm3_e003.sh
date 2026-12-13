#!/bin/bash
# Exact wrapper invoked by osc/smollm3_e003_*.sbatch (and pre-submit smoke).
# Always runs from an isolated empty directory using absolute paths.
set -euo pipefail

MODE="${1:?usage: run_smollm3_e003.sh <smoke|probe_task|baseline_ood> [task_idx]}"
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
RUNDIR="${TMPDIR:-/tmp}/smollm3_e003_${MODE}_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$RUNDIR"
cd "$RUNDIR"

PYTHON="${PYTHON_BIN:-$VENV/bin/python}"
echo "=== smollm3 e003 ($MODE) sha=$SHA cwd=$(pwd) python=$PYTHON ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
fi

# 6-row LR + window-width probe manifest (T=8192, mb=1, ga=4 -> 32,768 tok/step, 200 steps = 6.55M tok)
# Format: tag mode window lr min_lr
PROBE_ROWS=(
  "wstieltjes_d8_lr5e-5 wstieltjes 8.0 5e-5 5e-6"
  "wstieltjes_d8_lr1e-4 wstieltjes 8.0 1e-4 1e-5"
  "wstieltjes_d8_lr2e-4 wstieltjes 8.0 2e-4 2e-5"
  "wstieltjes_d4_lr1e-4 wstieltjes 4.0 1e-4 1e-5"
  "wstieltjes_d2_lr1e-4 wstieltjes 2.0 1e-4 1e-5"
  "softmax_lr1e-4 softmax 8.0 1e-4 1e-5"
)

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
      "$REPO/smollm3/probe_e001.py" \
      "$REPO/smollm3/plot_results.py"
    for i in "${!PROBE_ROWS[@]}"; do
      read -r tag pmode win lr min_lr <<< "${PROBE_ROWS[$i]}"
      echo "  row[$i]: tag=$tag mode=$pmode d=$win lr=$lr min_lr=$min_lr"
    done
    echo "SMOKE_E003_OK sha=$SHA"
    ;;

  probe_task)
    IDX="${2:-${SLURM_ARRAY_TASK_ID:?missing task idx}}"
    if [ "$IDX" -lt 0 ] || [ "$IDX" -ge "${#PROBE_ROWS[@]}" ]; then
      echo "ERROR: invalid task idx $IDX (0..$((${#PROBE_ROWS[@]} - 1)))" >&2
      exit 1
    fi
    read -r TAG PMODE WIN LR MIN_LR <<< "${PROBE_ROWS[$IDX]}"
    OUT="$RES_DIR/e003/$TAG"
    mkdir -p "$OUT"
    echo "--- e003 probe_task[$IDX]: tag=$TAG mode=$PMODE d=$WIN lr=$LR min_lr=$MIN_LR out=$OUT ---"

    "$PYTHON" "$REPO/smollm3/train_lora.py" \
      --model_id "$MODEL_ID" \
      --data_dir "$DATA_DIR" \
      --out_dir "$OUT" \
      --mode "$PMODE" \
      --layers nope9 \
      --stieltjes_q 3.0 \
      --stieltjes_window "$WIN" \
      --stieltjes_num_iter 15 \
      --logit_scale 1.0 \
      --lora_r 32 \
      --lora_alpha 64 \
      --seq_len 8192 \
      --micro_batch 1 \
      --grad_accum 4 \
      --max_steps 200 \
      --warmup_steps 20 \
      --lr "$LR" \
      --min_lr "$MIN_LR" \
      --weight_decay 0.01 \
      --grad_clip 1.0 \
      --chunk_size 2048 \
      --eval_interval 50 \
      --eval_seqs 32 \
      --log_interval 10 \
      --save_interval 100 \
      --seed 1337 \
      --wall_limit_s 3600

    if [ ! -f "$OUT/TRAIN_DONE" ]; then
      echo "ERROR: TRAIN_DONE missing after train_lora.py for $TAG" >&2
      exit 3
    fi

    if [ ! -f "$OUT/lambada.json" ]; then
      echo "--- Eval 1/3: LAMBADA OpenAI ($TAG) ---"
      "$PYTHON" "$REPO/smollm3/eval_lambada.py" \
        --model_id "$MODEL_ID" \
        --adapter_dir "$OUT" \
        --batch_size 16 \
        --out_json "$OUT/lambada.json"
    fi

    if [ ! -f "$OUT/arxiv_4k_32k.json" ]; then
      echo "--- Eval 2/3: ArXiv 4k,32k 16 docs ($TAG) ---"
      "$PYTHON" "$REPO/smollm3/eval_long.py" \
        --model_id "$MODEL_ID" \
        --adapter_dir "$OUT" \
        --data_file "$DATA_DIR/arxiv_65536.bin" \
        --doc_len 65537 \
        --lengths 4096,32768 \
        --max_docs 16 \
        --chunk_size 2048 \
        --out_json "$OUT/arxiv_4k_32k.json"
    fi

    if [ ! -f "$OUT/pg19_4k_32k.json" ]; then
      echo "--- Eval 3/3: PG-19 4k,32k 16 docs ($TAG) ---"
      "$PYTHON" "$REPO/smollm3/eval_long.py" \
        --model_id "$MODEL_ID" \
        --adapter_dir "$OUT" \
        --data_file "$DATA_DIR/pg19_65536.bin" \
        --doc_len 65537 \
        --lengths 4096,32768 \
        --max_docs 16 \
        --chunk_size 2048 \
        --out_json "$OUT/pg19_4k_32k.json"
    fi
    echo "PROBE_TASK_DONE tag=$TAG sha=$SHA"
    ;;

  baseline_ood)
    OUT="$RES_DIR/e001/native_softmax_zero_shot"
    mkdir -p "$OUT"

    if [ ! -f "$OUT/pg19_128k_yarn.json" ]; then
      echo "--- OOD Baseline 1/3: PG-19 64k,128k YaRN=2.0 (18 docs) ---"
      "$PYTHON" "$REPO/smollm3/eval_long.py" \
        --model_id "$MODEL_ID" \
        --mode softmax \
        --yarn_factor 2.0 \
        --data_file "$DATA_DIR/pg19_131072.bin" \
        --doc_len 131073 \
        --lengths 65536,131072 \
        --max_docs 18 \
        --chunk_size 2048 \
        --out_json "$OUT/pg19_128k_yarn.json"
    else
      echo "--- OOD Baseline 1/3: $OUT/pg19_128k_yarn.json exists, skipping ---"
    fi

    if [ ! -f "$OUT/mk_niah.json" ]; then
      echo "--- OOD Baseline 2/3: MK-NIAH (8 distractors) 4k..64k (50 trials/len) ---"
      "$PYTHON" "$REPO/smollm3/eval_niah.py" \
        --model_id "$MODEL_ID" \
        --mode softmax \
        --haystack_bin "$DATA_DIR/pg19_65536.bin" \
        --lengths 4096,8192,16384,32768,65536 \
        --n_trials 50 \
        --n_distractors 8 \
        --seed 42 \
        --out_json "$OUT/mk_niah.json"
    else
      echo "--- OOD Baseline 2/3: $OUT/mk_niah.json exists, skipping ---"
    fi

    if [ ! -f "$OUT/niah_yarn.json" ]; then
      echo "--- OOD Baseline 3/3: S-NIAH-1 96k,128k YaRN=2.0 (40 trials/len) ---"
      "$PYTHON" "$REPO/smollm3/eval_niah.py" \
        --model_id "$MODEL_ID" \
        --mode softmax \
        --yarn_factor 2.0 \
        --haystack_bin "$DATA_DIR/pg19_131072.bin" \
        --lengths 98304,131072 \
        --n_trials 40 \
        --n_distractors 0 \
        --seed 42 \
        --out_json "$OUT/niah_yarn.json"
    else
      echo "--- OOD Baseline 3/3: $OUT/niah_yarn.json exists, skipping ---"
    fi
    echo "BASELINE_OOD_DONE sha=$SHA"
    ;;

  *)
    echo "Unknown mode: $MODE" >&2
    exit 1
    ;;
esac
