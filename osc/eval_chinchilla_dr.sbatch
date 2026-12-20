#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=chin_eval_dr
#SBATCH --partition=nextgen
#SBATCH --exclude=a0339
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:45:00
#SBATCH --output=%x_%A_%a.log
# Batched post-train Downstream (LAMBADA-openai, HellaSwag) + Official RULER (S-NIAH-1, S-NIAH-2)
# evaluator for lm350m-chinchilla-dclm.
# Required env: REPO, RUNS_FILE (lines of <row>/<lr_dir> under $LM_RESULTS/$TAG/).
set -euo pipefail

export USER=${USER:-$(id -un)}
export SCRATCH=${SCRATCH:-/fs/scratch/PAS2836/$USER}
export REPO=${REPO:?REPO must be set}
source "$REPO/osc/env.sh"

EVAL_VENV=${EVAL_VENV:-$SCRATCH/venvs/nanogpt-eval}
export HF_HOME=${HF_HOME:-$SCRATCH/hf}
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TIKTOKEN_CACHE_DIR=${TIKTOKEN_CACHE_DIR:-$SCRATCH/.tiktoken-cache}
source "$EVAL_VENV/bin/activate"

TMPDIR=${TMPDIR:-$(mktemp -d)}
mkdir -p "$TMPDIR"
export TMPDIR
if [ ! -d "$SCRATCH" ]; then
  export TRITON_CACHE_DIR="$TMPDIR/.triton-cache" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/.inductor-cache"
fi
cd "$TMPDIR"

if [ "${ALLOW_DIRTY:-0}" != "1" ] && [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then
  echo "ERROR: dirty repo at $REPO" >&2
  exit 2
fi

TAG=${TAG:-350m_dclm_chinchilla}
RUNS_FILE=${RUNS_FILE:?RUNS_FILE must be set}
TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
RUN_REL=$(grep -vE '^\s*(#|$)' "$RUNS_FILE" | sed -n "$((TASK_ID + 1))p")
[ -n "$RUN_REL" ] || { echo "ERROR: empty RUN_REL for task $TASK_ID in $RUNS_FILE" >&2; exit 3; }

OUT_DIR="$LM_RESULTS/$TAG/$RUN_REL"
[ -f "$OUT_DIR/TRAIN_DONE" ] || { echo "ERROR: missing TRAIN_DONE at $OUT_DIR" >&2; exit 4; }
[ -f "$OUT_DIR/ckpt.pt" ] || { echo "ERROR: missing ckpt.pt at $OUT_DIR" >&2; exit 5; }

DEVICE=${DEVICE:-cuda}
LMEVAL_OUT=${LMEVAL_OUT:-lmeval.json}
LMEVAL_TASKS=${LMEVAL_TASKS:-lambada_openai,hellaswag}
LMEVAL_LIMIT=${LMEVAL_LIMIT:-0}
LMEVAL_BS=${LMEVAL_BS:-64}
SKIP_LMEVAL=${SKIP_LMEVAL:-0}

RULER_OUT=${RULER_OUT:-ruler_sniah_n200.json}
RULER_TASKS=${RULER_TASKS:-s_niah_1,s_niah_2}
RULER_LENGTHS=${RULER_LENGTHS:-1024,2048,4096,8192,16384}
RULER_N=${RULER_N:-200}
RULER_GEN_CHECK=${RULER_GEN_CHECK:-10}
RULER_GEN_CHECK_MIN=${RULER_GEN_CHECK_MIN:-8}
ESSAY_JSON=${ESSAY_JSON:-$SCRATCH/nanogpt_data/ruler/PaulGrahamEssays.json}
SKIP_RULER=${SKIP_RULER:-0}

SHA=$(git -C "$REPO" rev-parse --short HEAD)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "$DEVICE")
echo "=== chin_eval_dr commit=$SHA gpu=$GPU host=$(hostname) task=$TASK_ID run=$TAG/$RUN_REL start=$(date -Iseconds) ==="

if [ "$SKIP_LMEVAL" != "1" ]; then
  if [ -s "$OUT_DIR/$LMEVAL_OUT" ] && python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d.get('results')" "$OUT_DIR/$LMEVAL_OUT" 2>/dev/null; then
    echo "=== SKIP lmeval (valid $OUT_DIR/$LMEVAL_OUT exists) ==="
  else
    echo "=== RUN lmeval ($LMEVAL_TASKS, limit=$LMEVAL_LIMIT, bs=$LMEVAL_BS) $(date '+%H:%M:%S') ==="
    TMP_NAME=".tmp_${LMEVAL_OUT}.$$"
    python "$REPO/eval_downstream.py" \
      --out_dir="$OUT_DIR" \
      --tasks="$LMEVAL_TASKS" \
      --limit="$LMEVAL_LIMIT" \
      --batch_size="$LMEVAL_BS" \
      --device="$DEVICE" \
      --out_name="$TMP_NAME" 2>&1 | grep -vE "it/s\]|s/it\]"
    python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d.get('results')" "$OUT_DIR/$TMP_NAME"
    mv -f "$OUT_DIR/$TMP_NAME" "$OUT_DIR/$LMEVAL_OUT"
    echo "=== SAVED $OUT_DIR/$LMEVAL_OUT $(date '+%H:%M:%S') ==="
  fi
fi

if [ "$SKIP_RULER" != "1" ]; then
  [ -s "$ESSAY_JSON" ] || { echo "ERROR: missing ESSAY_JSON at $ESSAY_JSON" >&2; exit 6; }
  if [ -s "$OUT_DIR/$RULER_OUT" ] && python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d.get('tasks')" "$OUT_DIR/$RULER_OUT" 2>/dev/null; then
    echo "=== SKIP ruler (valid $OUT_DIR/$RULER_OUT exists) ==="
  else
    echo "=== RUN ruler ($RULER_TASKS, L=$RULER_LENGTHS, n=$RULER_N, gen_check=$RULER_GEN_CHECK) $(date '+%H:%M:%S') ==="
    TMP_NAME=".tmp_${RULER_OUT}.$$"
    python "$REPO/eval_ruler.py" \
      --out_dir="$OUT_DIR" \
      --tasks="$RULER_TASKS" \
      --essay_json="$ESSAY_JSON" \
      --lengths="$RULER_LENGTHS" \
      --n_per_length="$RULER_N" \
      --gen_check="$RULER_GEN_CHECK" \
      --device="$DEVICE" \
      --out_name="$TMP_NAME"
    python -c "
import json, sys
d = json.load(open(sys.argv[1]))
min_ok = int(sys.argv[2])
assert d.get('tasks'), 'empty tasks'
for t, by_l in d['tasks'].items():
    for L, r in by_l.items():
        gc = r.get('gen_check')
        if gc is not None:
            need = min(gc['n'], min_ok)
            assert gc['agree'] >= need, f'gen_check mismatch {t} L={L}: {gc} (min={need})'
            if gc['agree'] < gc['n']:
                print(f'WARN: bf16 gen_check {t} L={L}: {gc} (accepted >= {need}; inspect tie)', file=sys.stderr)
print('RULER_JSON_OK', list(d['tasks'].keys()))
" "$OUT_DIR/$TMP_NAME" "$RULER_GEN_CHECK_MIN"
    mv -f "$OUT_DIR/$TMP_NAME" "$OUT_DIR/$RULER_OUT"
    echo "=== SAVED $OUT_DIR/$RULER_OUT $(date '+%H:%M:%S') ==="
  fi
fi

echo "DONE $(date -Iseconds)"
