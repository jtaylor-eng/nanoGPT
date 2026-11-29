#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=lm350m_probe_v2
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:50:00
#SBATCH --output=%x_%j.log
# 350M throughput probe (e011) after merging the 2.24x Triton Stieltjes kernel (6d63f89+).
# Runs softmax_xs, asentmax_zi_xs, and wstieltjes_q3_d2_xs through the exact osc/run_lm.sh wrapper
# (config/lm_stieltjes_350m.py, T=2048, bs=8, accum=4, 100 steps, fineweb25B, NUM_ITER=15, compile=True).
# Checkpoints land on node-local $TMPDIR and are removed between rows; logs, metrics.jsonl, and speed.tsv
# are written to $ORIG_LM_RESULTS/350m/probe_v2/.
# Submit with --export=ALL,REPO=<direction checkout>.
set -uo pipefail
export SCRATCH=/fs/scratch/PAS2836/$USER
export REPO=${REPO:-$SCRATCH/nanoGPT}
source $REPO/osc/env.sh
source $VENV/bin/activate

ORIG_LM_RESULTS=$LM_RESULTS
P=$ORIG_LM_RESULTS/350m/probe_v2
mkdir -p "$P"

TMP_RESULTS=$TMPDIR/probe_out
mkdir -p "$TMP_RESULTS"
[ -f "$ORIG_LM_RESULTS/NUM_ITER" ] && cp "$ORIG_LM_RESULTS/NUM_ITER" "$TMP_RESULTS/NUM_ITER"
NI=30; [ -f "$TMP_RESULTS/NUM_ITER" ] && NI=$(cat "$TMP_RESULTS/NUM_ITER")

cd "$TMPDIR"
echo "commit $(git -C "$REPO" rev-parse --short HEAD) num_iter=$NI $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

echo "== test_stieltjes_kernel $(date '+%H:%M:%S')"
python "$REPO/tests/test_stieltjes_kernel.py" > "$P/test_stieltjes_kernel.log" 2>&1
test_rc=$?
tail -n 5 "$P/test_stieltjes_kernel.log"
if [ "$test_rc" -ne 0 ]; then
  echo "ERROR: test_stieltjes_kernel.py failed (rc=$test_rc); aborting probe"
  exit "$test_rc"
fi

T=$P/speed.tsv
printf "row\tmicro_batch\tnum_iter\trc\tms_step_a4_med15\ttok_s_med15\ttok_s_med60\tpeak_mem_gb\th_4770_med15\th_4770_med60\n" > "$T"

export LM_RESULTS=$TMP_RESULTS
export DATA_SRC=$SCRATCH/nanogpt_data/fineweb25B
export MIN_TRAIN_TOKENS=2490000000
export CONFIG=lm_stieltjes_350m.py
export RESULTS_TAG=350m_probe_v2
export SKIP_EVAL=1
export WALL_LIMIT_S=2400
export TRAIN_EXTRA="--gradient_accumulation_steps=4 --max_iters=100 --lr_decay_iters=4770 --eval_interval=100000 --final_eval_iters=0 --log_interval=5 --always_save_checkpoint=False"

probe_row() {
  local row=$1 lr=6e-4
  local out=$TMP_RESULTS/$RESULTS_TAG/$row/lr$lr
  rm -rf "$out"
  echo "== $row $(date '+%H:%M:%S')"
  bash "$REPO/osc/run_lm.sh" "$row" "$lr" 1337
  local rc=$?
  cp -f "$out/run.log" "$P/${row}.log" 2>/dev/null || true
  cp -f "$out/metrics.jsonl" "$P/${row}.jsonl" 2>/dev/null || true
  rm -rf "$out"
  python - "$row" "8" "$NI" "$rc" "$P/${row}.jsonl" <<'EOF' | tee -a "$T"
import json, os, statistics as s, sys
row, bs, ni, rc, f = sys.argv[1:]
r = []
if os.path.exists(f):
    r = [json.loads(l) for l in open(f) if '"train"' in l]
r15 = [x for x in r if x['iter'] >= 15]
r60 = [x for x in r if x['iter'] >= 60]
if rc != '0' or len(r15) < 3:
    print(f"{row}\t{bs}\t{ni}\t{rc}\tnan\tnan\tnan\tnan\tnan\tnan")
    sys.exit()
ms15 = s.median(x['dt_ms'] for x in r15)
tps15 = s.median(x['tok_per_s'] for x in r15)
tps60 = s.median(x['tok_per_s'] for x in r60) if len(r60) >= 3 else float('nan')
mem = max(x.get('mem_gb', 0.0) for x in r15)
h15 = 4770 * (2**19) / tps15 / 3600.0
h60 = 4770 * (2**19) / tps60 / 3600.0 if tps60 == tps60 else float('nan')
print(f"{row}\t{bs}\t{ni}\t{rc}\t{ms15:.0f}\t{tps15:.0f}\t{tps60:.0f}\t{mem:.1f}\t{h15:.2f}\t{h60:.2f}")
EOF
  grep -E "data DATA_SRC=|out of memory|Error|diverged" "$P/${row}.log" | head -5 || true
}

probe_row softmax_xs
probe_row asentmax_zi_xs
probe_row wstieltjes_q3_d2_xs

echo "== done $(date '+%H:%M:%S')"
cat "$T"
python - "$T" <<'EOF'
import csv, sys
rows = {}
with open(sys.argv[1]) as fh:
    for d in csv.DictReader(fh, delimiter='\t'):
        if d['rc'] == '0':
            rows[d['row']] = (float(d['h_4770_med15']), float(d['h_4770_med60']))
if all(k in rows for k in ('softmax_xs', 'asentmax_zi_xs', 'wstieltjes_q3_d2_xs')):
    t15 = 2*rows['softmax_xs'][0] + 2*rows['wstieltjes_q3_d2_xs'][0] + rows['asentmax_zi_xs'][0]
    t60 = 2*rows['softmax_xs'][1] + 2*rows['wstieltjes_q3_d2_xs'][1] + rows['asentmax_zi_xs'][1]
    print(f"5-run grid train GPU-h: med15={t15:.1f} (+4% ovh={t15*1.04:.1f}), med60={t60:.1f} (+4% ovh={t60*1.04:.1f})")
EOF
