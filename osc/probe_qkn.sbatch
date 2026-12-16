#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=qkn_probe
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:55:00
#SBATCH --exclude=a0339
#SBATCH --output=%x_%j.log
# Tier-2 QK-Norm throughput, peak-VRAM, and step-50 QK-logit-scale probe (e001).
# Runs through the exact osc/run_lm.sh wrapper from an empty $TMPDIR cwd on fineweb25B.
# Env vars (pass via --export):
#   REPO       (required) path to direction checkout
#   MODEL_SIZE 125m (default, lr=2.4e-3, full accum) | 350m (lr=1.2e-3, bs=8, accum=4)
#   RUN_TESTS  1 to run test_attn_paths.py and test_qk_norm.py before probing (default 0)
#   ROWS       space-separated row names
#   LR         optional override (default 2.4e-3 for 125m, 1.2e-3 for 350m)
set -uo pipefail
export SCRATCH=/fs/scratch/PAS2836/$USER
export REPO=${REPO:?REPO must be set}
export DATA_SRC_OVERRIDE=$SCRATCH/nanogpt_data/fineweb25B
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$REPO/osc/env.sh"
source "$VENV/bin/activate"

MODEL_SIZE=${MODEL_SIZE:-125m}
LR=${LR:-$([ "$MODEL_SIZE" = "350m" ] && echo "1.2e-3" || echo "2.4e-3")}
ROWS=${ROWS:-"wstieltjes_q3_d2_xs softmax_xs_qkn wstieltjes_q3_d2_xs_qkn aswstieltjes_q3_d2_zi_xs_qkn asentmax_zi_xs_qkn"}

ORIG_LM_RESULTS=$LM_RESULTS
P=$ORIG_LM_RESULTS/qkn_probe/$MODEL_SIZE
mkdir -p "$P"

TMP_RESULTS=$TMPDIR/probe_out
mkdir -p "$TMP_RESULTS"
[ -f "$ORIG_LM_RESULTS/NUM_ITER" ] && cp "$ORIG_LM_RESULTS/NUM_ITER" "$TMP_RESULTS/NUM_ITER"
NI=30; [ -f "$TMP_RESULTS/NUM_ITER" ] && NI=$(cat "$TMP_RESULTS/NUM_ITER")

echo "=== qkn_probe size=$MODEL_SIZE lr=$LR host=$(hostname) job=$SLURM_JOB_ID commit=$(git -C "$REPO" rev-parse --short HEAD) num_iter=$NI ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ "${RUN_TESTS:-0}" = "1" ]; then
  echo "--- running tests/test_attn_paths.py ($(date '+%H:%M:%S')) ---"
  python "$REPO/tests/test_attn_paths.py" > "$P/test_attn_paths.log" 2>&1
  rc_ap=$?
  tail -n 5 "$P/test_attn_paths.log"
  [ "$rc_ap" -eq 0 ] || { echo "ERROR: test_attn_paths.py failed (rc=$rc_ap)"; exit "$rc_ap"; }

  echo "--- running tests/test_qk_norm.py ($(date '+%H:%M:%S')) ---"
  python "$REPO/tests/test_qk_norm.py" > "$P/test_qk_norm.log" 2>&1
  rc_qkn=$?
  tail -n 20 "$P/test_qk_norm.log"
  [ "$rc_qkn" -eq 0 ] || { echo "ERROR: test_qk_norm.py failed (rc=$rc_qkn)"; exit "$rc_qkn"; }
fi

export LM_RESULTS=$TMP_RESULTS
export CONFIG=lm_stieltjes_125m.py
export RESULTS_TAG=qkn_probe_${MODEL_SIZE}
export MIN_TRAIN_TOKENS=2490000000
export SKIP_EVAL=1
export WALL_LIMIT_S=2800

if [ "$MODEL_SIZE" = "350m" ]; then
  export MICRO_BATCH=8
  export TRAIN_EXTRA="--n_layer=24 --n_head=16 --n_embd=1024 --gradient_accumulation_steps=4 --max_iters=50 --lr_decay_iters=4770 --eval_interval=100000 --final_eval_iters=0 --log_interval=5"
else
  unset MICRO_BATCH || true
  export TRAIN_EXTRA="--max_iters=50 --lr_decay_iters=4770 --eval_interval=100000 --final_eval_iters=0 --log_interval=5"
fi

TSV=$P/speed_${MODEL_SIZE}.tsv
printf "row\tsize\tlr\tnum_iter\trc\tms_step_med15\ttok_s_med15\tpeak_mem_gb\th_4770\tloss_50\tlogit_std_all\tlogit_std_alibi\tlogit_std_nope\tq_w_rms\tk_w_rms\n" > "$TSV"

mkdir -p "$TMPDIR/empty_cwd"
cd "$TMPDIR/empty_cwd"

for row in $ROWS; do
  out=$TMP_RESULTS/$RESULTS_TAG/$row/lr$LR
  rm -rf "$out"
  mem_log=$TMPDIR/mem_${row}.txt
  rm -f "$mem_log"
  echo "--- probe [$MODEL_SIZE] $row lr=$LR ($(date '+%H:%M:%S')) ---"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > "$mem_log" 2>/dev/null &
  mon_pid=$!
  bash "$REPO/osc/run_lm.sh" "$row" "$LR" 1337
  rc=$?
  kill "$mon_pid" 2>/dev/null || true
  wait "$mon_pid" 2>/dev/null || true

  cp -f "$out/run.log" "$P/${row}.log" 2>/dev/null || true
  cp -f "$out/metrics.jsonl" "$P/${row}.jsonl" 2>/dev/null || true

  # Compute step-50 QK logit std & learned QK-Norm weight RMS on 2 val seqs of length 2048
  qk_json=$P/${row}_qk50.json
  rm -f "$qk_json"
  if [ "$rc" -eq 0 ] && [ -f "$out/ckpt.pt" ]; then
    python - "$REPO" "$out/ckpt.pt" "$TMPDIR/fineweb25B/val.bin" "$qk_json" <<'PY'
import json, math, sys
import numpy as np
import torch
repo, ckpt_path, val_path, out_json = sys.argv[1:]
sys.path.insert(0, repo)
from model import GPT, GPTConfig

ckpt = torch.load(ckpt_path, map_location='cuda', weights_only=False)
m = GPT(GPTConfig(**ckpt['model_args']))
sd = {k.removeprefix('_orig_mod.'): v for k, v in ckpt['model'].items()}
m.load_state_dict(sd)
m.cuda().eval()

val = np.memmap(val_path, dtype=np.uint16, mode='r')
T = 2048
seqs = torch.stack([torch.from_numpy(val[i * T:(i + 1) * T].astype(np.int64)) for i in range(2)]).cuda()

for blk in m.transformer.h:
    blk.attn.capture_qk = True
with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
    m(seqs, return_all_logits=True)

tril = torch.ones(T, T, dtype=torch.bool, device='cuda').tril()
n_head = m.config.n_head
n_alibi = n_head // 2
head_dim = m.config.n_embd // n_head
scale = 1.0 / math.sqrt(head_dim)

sum_sq_all = sum_all = cnt_all = 0.0
sum_sq_al = sum_al = cnt_al = 0.0
sum_sq_no = sum_no = cnt_no = 0.0
layer_stds = []
qw_rms, kw_rms = [], []

with torch.no_grad():
    for blk in m.transformer.h:
        q, k = blk.attn.last_qk
        blk.attn.last_qk = None
        if blk.attn.qk_norm:
            qw_rms.append(blk.attn.q_norm.weight.float().pow(2).mean().sqrt().item())
            kw_rms.append(blk.attn.k_norm.weight.float().pow(2).mean().sqrt().item())
        # Compute causal QK logits head-by-head to keep peak VRAM small
        lsum = lsq = lcnt = 0.0
        for h in range(n_head):
            s = (q[:, h].float() @ k[:, h].float().transpose(-2, -1)) * scale
            vals = s[:, tril]
            c = float(vals.numel())
            v1 = vals.double().sum().item()
            v2 = vals.double().pow(2).sum().item()
            lsum += v1; lsq += v2; lcnt += c
            sum_all += v1; sum_sq_all += v2; cnt_all += c
            if h < n_alibi:
                sum_al += v1; sum_sq_al += v2; cnt_al += c
            else:
                sum_no += v1; sum_sq_no += v2; cnt_no += c
        var_l = max(0.0, lsq / lcnt - (lsum / lcnt) ** 2)
        layer_stds.append(math.sqrt(var_l))

def std_from(s1, s2, c):
    return math.sqrt(max(0.0, s2 / c - (s1 / c) ** 2)) if c > 0 else float('nan')

out = {
    'iter': int(ckpt['iter_num']),
    'qk_norm': bool(m.transformer.h[0].attn.qk_norm),
    'logit_std_all': std_from(sum_all, sum_sq_all, cnt_all),
    'logit_std_alibi': std_from(sum_al, sum_sq_al, cnt_al),
    'logit_std_nope': std_from(sum_no, sum_sq_no, cnt_no),
    'layer_logit_stds': [round(x, 4) for x in layer_stds],
    'q_weight_rms_mean': sum(qw_rms) / len(qw_rms) if qw_rms else None,
    'k_weight_rms_mean': sum(kw_rms) / len(kw_rms) if kw_rms else None,
    'q_weight_rms_range': [min(qw_rms), max(qw_rms)] if qw_rms else None,
    'k_weight_rms_range': [min(kw_rms), max(kw_rms)] if kw_rms else None,
}
with open(out_json, 'w') as f:
    json.dump(out, f, indent=2)
PY
  fi

  python - "$row" "$MODEL_SIZE" "$LR" "$NI" "$rc" "$P/${row}.jsonl" "$mem_log" "$qk_json" <<'PY' | tee -a "$TSV"
import json, os, statistics as st, sys
row, size, lr, ni, rc, jf, mf, qf = sys.argv[1:]
rows = [json.loads(l) for l in open(jf) if '"train"' in l] if os.path.exists(jf) else []
r15 = [x for x in rows if x['iter'] >= 15]
peak_gb = float('nan')
if os.path.exists(mf):
    vals = [float(l.strip()) for l in open(mf) if l.strip().isdigit()]
    if vals:
        peak_gb = max(vals) / 1024.0
if rc != '0' or len(r15) < 3:
    print(f"{row}\t{size}\t{lr}\t{ni}\t{rc}\tnan\tnan\t{peak_gb:.2f}\tnan\tnan\tnan\tnan\tnan\tnan\tnan")
    sys.exit()
ms15 = st.median(x['dt_ms'] for x in r15)
tps15 = st.median(x['tok_per_s'] for x in r15)
h4770 = 4770 * (2**19) / tps15 / 3600.0
loss50 = rows[-1]['loss']
qk = json.load(open(qf)) if os.path.exists(qf) else {}
sa = qk.get('logit_std_all', float('nan'))
sal = qk.get('logit_std_alibi', float('nan'))
sno = qk.get('logit_std_nope', float('nan'))
qw = qk.get('q_weight_rms_mean')
kw = qk.get('k_weight_rms_mean')
qws = f"{qw:.4f}" if qw is not None else "n/a"
kws = f"{kw:.4f}" if kw is not None else "n/a"
print(f"{row}\t{size}\t{lr}\t{ni}\t{rc}\t{ms15:.0f}\t{tps15:.0f}\t{peak_gb:.2f}\t{h4770:.2f}\t{loss50:.4f}\t{sa:.3f}\t{sal:.3f}\t{sno:.3f}\t{qws}\t{kws}")
PY
  grep -E "data DATA_SRC=|out of memory|Error|diverged|train exit" "$P/${row}.log" | head -6 || true
  rm -rf "$out" "$mem_log"
done

echo "=== qkn_probe [$MODEL_SIZE] DONE ($(date '+%H:%M:%S')) ==="
cat "$TSV"
