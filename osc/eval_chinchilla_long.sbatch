#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=chin_eval_long
#SBATCH --partition=nextgen
#SBATCH --exclude=a0339
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:30:00
#SBATCH --output=%x_%A_%a.log
# Batched >16k long-document PPL array evaluator (ArXiv/PG-19 2k..128k) for lm350m-chinchilla-dclm.
# Required env: REPO, RUNS_FILE (lines of <row>/<lr_dir> under $LM_RESULTS/$TAG/).
set -euo pipefail

export USER=${USER:-$(id -un)}
export SCRATCH=${SCRATCH:-/fs/scratch/PAS2836/$USER}
export REPO=${REPO:?REPO must be set}
source "$REPO/osc/env.sh"
source "$VENV/bin/activate"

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

SUITES=${SUITES:-arxiv_64k,pg19_64k,pg19_128k,arxiv_128k}
LONG_DATA=${LONG_DATA:-$SCRATCH/nanogpt_data/long_eval}
ARXIV_128K_MAX_DOCS=${ARXIV_128K_MAX_DOCS:-64}
BATCH_TOKENS=${BATCH_TOKENS:-16384}
LOGITS_CHUNK=${LOGITS_CHUNK:-4096}
SOFTMAX_STREAMING_THRESHOLD=${SOFTMAX_STREAMING_THRESHOLD:-16384}
DEVICE=${DEVICE:-cuda}
LENGTHS_64K=${LENGTHS_64K:-2048,4096,8192,16384,32768,65536}
LENGTHS_128K=${LENGTHS_128K:-16384,32768,65536,131072}
DOC_LEN_64K=${DOC_LEN_64K:-65537}
DOC_LEN_128K=${DOC_LEN_128K:-131073}

SHA=$(git -C "$REPO" rev-parse --short HEAD)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "$DEVICE")
echo "=== chin_eval_long commit=$SHA gpu=$GPU host=$(hostname) task=$TASK_ID run=$TAG/$RUN_REL suites=$SUITES arxiv128_max_docs=$ARXIV_128K_MAX_DOCS start=$(date -Iseconds) ==="

IFS=',:' read -ra SUITE_LIST <<< "$SUITES"
for SUITE in "${SUITE_LIST[@]}"; do
  [ -z "$SUITE" ] && continue
  DEST="$OUT_DIR/${SUITE}.json"
  if [ -s "$DEST" ] && python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d.get('lengths')" "$DEST" 2>/dev/null; then
    echo "=== SKIP $SUITE (valid JSON already exists at $DEST) ==="
    continue
  fi

  case "$SUITE" in
    arxiv_64k)
      BIN_NAME="arxiv_64k.bin"
      DOC_LEN="$DOC_LEN_64K"
      MAX_DOCS=0
      LENGTHS="$LENGTHS_64K"
      ;;
    pg19_64k)
      BIN_NAME="pg19_64k.bin"
      DOC_LEN="$DOC_LEN_64K"
      MAX_DOCS=0
      LENGTHS="$LENGTHS_64K"
      ;;
    pg19_128k)
      BIN_NAME="pg19_128k.bin"
      DOC_LEN="$DOC_LEN_128K"
      MAX_DOCS=0
      LENGTHS="$LENGTHS_128K"
      ;;
    arxiv_128k)
      BIN_NAME="arxiv_128k.bin"
      DOC_LEN="$DOC_LEN_128K"
      MAX_DOCS="$ARXIV_128K_MAX_DOCS"
      LENGTHS="$LENGTHS_128K"
      ;;
    *)
      echo "ERROR: unknown suite '$SUITE'" >&2
      exit 6
      ;;
  esac

  SRC_BIN="$LONG_DATA/$BIN_NAME"
  [ -f "$SRC_BIN" ] || { echo "ERROR: missing dataset $SRC_BIN" >&2; exit 7; }
  LOCAL_BIN="$TMPDIR/$BIN_NAME"
  if [ ! -f "$LOCAL_BIN" ]; then
    cp "$SRC_BIN" "$LOCAL_BIN"
  fi

  LOCAL_OUT="$TMPDIR/${SUITE}.json"
  echo "=== RUN $SUITE ($RUN_REL, doc_len=$DOC_LEN, max_docs=$MAX_DOCS, lengths=$LENGTHS) $(date '+%H:%M:%S') ==="
  python "$REPO/eval_lengths.py" \
    --out_dir="$OUT_DIR" \
    --data_file="$LOCAL_BIN" \
    --doc_len="$DOC_LEN" \
    --max_docs="$MAX_DOCS" \
    --lengths="$LENGTHS" \
    --batch_tokens="$BATCH_TOKENS" \
    --logits_chunk="$LOGITS_CHUNK" \
    --softmax_streaming_threshold="$SOFTMAX_STREAMING_THRESHOLD" \
    --stats_lengths= \
    --device="$DEVICE" \
    --out_path="$LOCAL_OUT"

  python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d.get('lengths')" "$LOCAL_OUT"
  cp "$LOCAL_OUT" "$DEST.tmp.$$"
  mv -f "$DEST.tmp.$$" "$DEST"
  echo "=== SAVED $DEST $(date '+%H:%M:%S') ==="
done

echo "DONE $(date -Iseconds)"
