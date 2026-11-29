#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=pe_probe
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:55:00
#SBATCH --exclude=a0339
#SBATCH --output=%x_%j.log
set -euo pipefail
export SCRATCH=/fs/scratch/PAS2836/$USER
export DATA_SRC_OVERRIDE=$SCRATCH/nanogpt_data/fineweb25B
source ${REPO:?REPO must be set}/osc/env.sh
source $VENV/bin/activate
echo "=== pe_probe host=$(hostname) job=$SLURM_JOB_ID commit=$(git -C $REPO rev-parse --short HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ "${RUN_TESTS:-0}" = "1" ]; then
  echo "--- running tests/test_attn_paths.py ---"
  python $REPO/tests/test_attn_paths.py
  echo "--- running tests/test_pe_rope.py ---"
  python $REPO/tests/test_pe_rope.py
fi

export CONFIG=lm_stieltjes_125m.py
export RESULTS_TAG=125m_pe_probe
export MIN_TRAIN_TOKENS=2490000000
export SKIP_EVAL=1
export WALL_LIMIT_S=3000
export TRAIN_EXTRA="--max_iters=40 --eval_interval=100000 --eval_iters=4 --final_eval_iters=4 --log_interval=5"

mkdir -p $TMPDIR/empty_cwd
cd $TMPDIR/empty_cwd

for row in ${ROWS:?ROWS must be set}; do
  OUT=$LM_RESULTS/$RESULTS_TAG/$row/lr1.2e-3
  rm -rf "$OUT"
  echo "--- probe $row ($(date '+%H:%M:%S')) ---"
  bash $REPO/osc/run_lm.sh "$row" 1.2e-3 1337
  python - "$row" "$OUT" <<'PY'
import json, statistics as st, sys
row, out = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(f"{out}/metrics.jsonl") if '"train"' in l]
steady = [r for r in rows if r["iter"] >= 10]
med_ms = st.median(r["dt_ms"] for r in steady)
med_tps = st.median(r["tok_per_s"] for r in steady)
est_h = med_ms * 4770 / 3.6e6
fin = json.load(open(f"{out}/final.json"))
print(f"PROBE {row:28s} n={len(steady)} med_s={med_ms/1000:.2f}s tok/s={med_tps:.0f} est_4770={est_h:.2f}h train={fin['train_loss']:.4f} val={fin['val_loss']:.4f}")
PY
  if [[ $row == wstieltjes_q3_d2_* ]]; then
    echo "--- ABF eval smoke on $row ---"
    python $REPO/eval_lengths.py --out_dir="$OUT" --data_dir=$TMPDIR/fineweb25B \
      --lengths=2048,4096 --tokens_per_length=8192 --batch_tokens=8192 \
      --stats_lengths=2048 --stats_seqs=1 --rope_base_override=500000 --out_name=lengths_abf_smoke.json
    python - "$row" "$OUT" <<'PY'
import json, sys
row, out = sys.argv[1], sys.argv[2]
d = json.load(open(f"{out}/lengths_abf_smoke.json"))
alpha = d.get("lerope_alpha")
a_str = f"alpha_max_abs={max(abs(x) for x in alpha):.4e}" if alpha is not None else "no_alpha"
losses = {k: round(v["val_loss"], 4) for k, v in d["lengths"].items()}
print("ABF_SMOKE", row, losses, a_str)
PY
  fi
  rm -f "$OUT/ckpt.pt"
done
echo "=== pe_probe DONE ($(date '+%H:%M:%S')) ==="
