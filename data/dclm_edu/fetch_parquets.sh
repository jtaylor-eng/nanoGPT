#!/usr/bin/env bash
# Download 8 train shards (000_00000..000_00007) + 1 disjoint tail val shard (099_00009)
# of ungated HuggingFaceTB/dclm-edu into $SCRATCH/nanogpt_data/dclm_edu_8B/raw/.
# Run on the OSC login node (compute nodes have no HF internet access).
set -euo pipefail

SCRATCH=${SCRATCH:-/fs/scratch/PAS2836/$USER}
OUT_DIR=${OUT_DIR:-$SCRATCH/nanogpt_data/dclm_edu_8B}
RAW_DIR=$OUT_DIR/raw
mkdir -p "$RAW_DIR"

BASE_URL="https://huggingface.co/datasets/HuggingFaceTB/dclm-edu/resolve/main/data"
TRAIN_SHARDS=(
  000_00000.parquet
  000_00001.parquet
  000_00002.parquet
  000_00003.parquet
  000_00004.parquet
  000_00005.parquet
  000_00006.parquet
  000_00007.parquet
)
VAL_SHARD="099_00009.parquet"
ALL_SHARDS=("${TRAIN_SHARDS[@]}" "$VAL_SHARD")

MAX_JOBS=${MAX_JOBS:-4}

download_one() {
  local f=$1
  local dst="$RAW_DIR/$f"
  local url="$BASE_URL/$f"
  local expected
  expected=$(curl -sfI -L "$url" | awk 'BEGIN{IGNORECASE=1} /^content-length:/{v=$2} END{gsub(/\r/,"",v); print v}')
  if [ -z "$expected" ] || [ "$expected" -lt 100000000 ]; then
    echo "ERROR: bad content-length '$expected' for $f" >&2
    return 1
  fi
  if [ -f "$dst" ] && [ "$(stat -c %s "$dst")" -eq "$expected" ]; then
    echo "[skip] $f already complete ($expected B)"
    return 0
  fi
  echo "[fetch] $f ($expected B)..."
  curl -sfL --retry 5 --retry-delay 5 -C - -o "$dst.part" "$url"
  local got
  got=$(stat -c %s "$dst.part")
  if [ "$got" -ne "$expected" ]; then
    echo "ERROR: size mismatch for $f: got $got expected $expected" >&2
    return 1
  fi
  mv -f "$dst.part" "$dst"
  echo "[done] $f ($got B)"
}

export RAW_DIR BASE_URL
export -f download_one

printf "%s\n" "${ALL_SHARDS[@]}" | xargs -P "$MAX_JOBS" -I {} bash -c 'download_one "$@"' _ {}

MANIFEST="$RAW_DIR/download_manifest.tsv"
printf "shard\tbytes\n" > "$MANIFEST"
for f in "${ALL_SHARDS[@]}"; do
  printf "%s\t%s\n" "$f" "$(stat -c %s "$RAW_DIR/$f")" >> "$MANIFEST"
done

echo "=== FETCH_DONE: ${#ALL_SHARDS[@]} shards in $RAW_DIR ==="
cat "$MANIFEST"
