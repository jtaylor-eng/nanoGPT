#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=eval_long
#SBATCH --partition=nextgen
#SBATCH --exclude=a0339
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:30:00
#SBATCH --output=%x_%j.log
# Read-only >16k long-document evaluation runner for eval-long-64k (125M and 350M checkpoints).
# Required env: ROW. Optional: CKPT_ROOT, LR, SUITES, ARXIV_128K_MAX_DOCS, REPO, LONG_DATA.
set -euo pipefail

: "${ROW:?ROW must be set (e.g. softmax_xs)}"
export USER=${USER:-$(id -un)}
export SCRATCH=${SCRATCH:-/fs/scratch/PAS2836/$USER}
export REPO=${REPO:-$SCRATCH/wt/nanogpt/eval-long-64k}
source "$REPO/osc/env.sh"
source "$VENV/bin/activate"

TMPDIR=${TMPDIR:-$(mktemp -d)}
mkdir -p "$TMPDIR"
export TMPDIR
if [ ! -d "$SCRATCH" ]; then
  export TRITON_CACHE_DIR="$TMPDIR/.triton-cache" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/.inductor-cache"
fi
cd "$TMPDIR"

if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
  echo "ERROR: dirty repo at $REPO" >&2
  exit 2
fi

CKPT_ROOT=${CKPT_ROOT:-$LM_RESULTS/125m_fw25_rng}
LR=${LR:-1.2e-3}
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

OUT_DIR="$CKPT_ROOT/$ROW/lr$LR"
if [ ! -f "$OUT_DIR/ckpt.pt" ]; then
  echo "ERROR: missing checkpoint at $OUT_DIR/ckpt.pt" >&2
  exit 3
fi

SHA=$(git -C "$REPO" rev-parse --short HEAD)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "$DEVICE")
echo "commit=$SHA gpu=$GPU repo=$REPO host=$(hostname) row=$ROW lr=$LR suites=$SUITES arxiv128_max_docs=$ARXIV_128K_MAX_DOCS start=$(date -Iseconds)"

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
      exit 4
      ;;
  esac

  SRC_BIN="$LONG_DATA/$BIN_NAME"
  if [ ! -f "$SRC_BIN" ]; then
    echo "ERROR: missing dataset $SRC_BIN" >&2
    exit 5
  fi
  LOCAL_BIN="$TMPDIR/$BIN_NAME"
  if [ ! -f "$LOCAL_BIN" ]; then
    cp "$SRC_BIN" "$LOCAL_BIN"
  fi

  LOCAL_OUT="$TMPDIR/${SUITE}.json"
  echo "=== RUN $SUITE ($ROW lr$LR, doc_len=$DOC_LEN, max_docs=$MAX_DOCS, lengths=$LENGTHS) $(date '+%H:%M:%S') ==="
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
