#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=chinchilla_probe
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:55:00
#SBATCH --exclude=a0339
#SBATCH --output=%x_%j.log
# Tier-2 350M Chinchilla DCLM-Edu throughput, peak-VRAM, and stability probe (e001).
# Runs through the exact osc/run_lm.sh wrapper with CONFIG=lm_stieltjes_350m_chinchilla.py
# from an empty $TMPDIR cwd on $SCRATCH/nanogpt_data/dclm_edu_8B.
set -uo pipefail

export SCRATCH=${SCRATCH:-/fs/scratch/PAS2836/$USER}
export REPO=${REPO:?REPO must be set}
export DATA_SRC_OVERRIDE=${DATA_SRC_OVERRIDE:-$SCRATCH/nanogpt_data/dclm_edu_8B}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$REPO/osc/env.sh"
source "$VENV/bin/activate"

ORIG_LM_RESULTS=$LM_RESULTS
P=$ORIG_LM_RESULTS/350m_dclm_chinchilla/probe_e001
mkdir -p "$P"

TMP_RESULTS=$TMPDIR/probe_out
mkdir -p "$TMP_RESULTS"
[ -f "$ORIG_LM_RESULTS/NUM_ITER" ] && cp "$ORIG_LM_RESULTS/NUM_ITER" "$TMP_RESULTS/NUM_ITER"
NI=30; [ -f "$TMP_RESULTS/NUM_ITER" ] && NI=$(cat "$TMP_RESULTS/NUM_ITER")

echo "=== chinchilla_probe host=$(hostname) job=$SLURM_JOB_ID commit=$(git -C "$REPO" rev-parse --short HEAD) num_iter=$NI data=$DATA_SRC_OVERRIDE ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ "${RUN_TESTS:-1}" = "1" ]; then
  echo "--- running unit checks (test_attn_paths, test_qk_norm, ssmax_xs_qkn) ($(date '+%H:%M:%S')) ---"
  python "$REPO/tests/test_attn_paths.py" > "$P/test_attn_paths.log" 2>&1
  rc_ap=$?
  tail -n 5 "$P/test_attn_paths.log"
  [ "$rc_ap" -eq 0 ] || { echo "ERROR: test_attn_paths.py failed (rc=$rc_ap)"; exit "$rc_ap"; }

  python "$REPO/tests/test_qk_norm.py" > "$P/test_qk_norm.log" 2>&1
  rc_qkn=$?
  tail -n 10 "$P/test_qk_norm.log"
  [ "$rc_qkn" -eq 0 ] || { echo "ERROR: test_qk_norm.py failed (rc=$rc_qkn)"; exit "$rc_qkn"; }

  # Quick ssmax_xs_qkn CUDA forward/backward + eager equivalence check
  python - "$REPO" <<'PY'
import sys, torch
sys.path.insert(0, sys.argv[1])
from model import GPT, GPTConfig
torch.manual_seed(0)
cfg = GPTConfig(n_layer=2, n_head=8, n_embd=256, block_size=64, vocab_size=512,
                bias=False, dropout=0.0, attn_type='softmax', pos_emb='nape',
                nape_slope_type='exp', attn_scale='ssmax_qkn')
m = GPT(cfg).cuda().eval()
x = torch.randint(0, 512, (2, 64), device='cuda')
with torch.no_grad():
    y_fast, _ = m(x, return_all_logits=True)
    for blk in m.transformer.h:
        blk.attn.force_per_head = True
    y_eager, _ = m(x, return_all_logits=True)
max_diff = (y_fast - y_eager).abs().max().item()
assert max_diff < 1e-4, f"ssmax_xs_qkn fast vs eager diff={max_diff}"
# Backward check in bf16
for blk in m.transformer.h:
    blk.attn.force_per_head = False
m.train()
with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    _, loss = m(x, x)
loss.backward()
for name, p in m.named_parameters():
    assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad {name}"
print(f"ssmax_xs_qkn CUDA check PASS (max_diff={max_diff:.2e}, loss={loss.item():.4f})")
PY
  rc_ss=$?
  [ "$rc_ss" -eq 0 ] || { echo "ERROR: ssmax_xs_qkn check failed (rc=$rc_ss)"; exit "$rc_ss"; }
fi

export LM_RESULTS=$TMP_RESULTS
export CONFIG=lm_stieltjes_350m_chinchilla.py
export RESULTS_TAG=probe_350m_chinchilla
export MIN_TRAIN_TOKENS=7050000000
export SKIP_EVAL=1
export WALL_LIMIT_S=2800
unset MICRO_BATCH || true
export TRAIN_EXTRA="--gradient_accumulation_steps=4 --max_iters=50 --lr_decay_iters=13500 --eval_interval=100000 --eval_iters=2 --final_eval_iters=0 --log_interval=5"

TSV=$P/speed_350m_dclm.tsv
printf "row\tlr\tnum_iter\trc\tms_a4_med15\ts_a32_proj\ttok_s_med15\tpeak_mem_gb\th_13500\tloss_50\tlogit_std_all\tlogit_std_alibi\tlogit_std_nope\tq_w_rms\tk_w_rms\n" > "$TSV"

SPECS=(
  "ssmax_xs_qkn 1.2e-3"
  "asentmax_zi_xs_qkn 1.2e-3"
  "wstieltjes_q3_d2_xs_qkn 1.2e-3"
  "wstieltjes_q3_d2_xs 3e-4"
  "wstieltjes_q3_d2_xs 6e-4"
)

mkdir -p "$TMPDIR/empty_cwd"
cd "$TMPDIR/empty_cwd"

n_fail=0
for spec in "${SPECS[@]}"; do
  read -r row lr <<< "$spec"
  tag="${row}_lr${lr}"
  out=$TMP_RESULTS/$RESULTS_TAG/$row/lr$lr
  rm -rf "$out"
  mem_log=$TMPDIR/mem_${tag}.txt
  rm -f "$mem_log"
  echo "--- probe $row lr=$lr ($(date '+%H:%M:%S')) ---"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > "$mem_log" 2>/dev/null &
  mon_pid=$!
  bash "$REPO/osc/run_lm.sh" "$row" "$lr" 1337
  rc=$?
  kill "$mon_pid" 2>/dev/null || true
  wait "$mon_pid" 2>/dev/null || true
  [ "$rc" -eq 0 ] || n_fail=$((n_fail + 1))

  cp -f "$out/run.log" "$P/${tag}.log" 2>/dev/null || true
  cp -f "$out/metrics.jsonl" "$P/${tag}.jsonl" 2>/dev/null || true

  # Compute step-50 QK logit std & learned QK-Norm weight RMS on 2 DCLM val seqs of length 2048
  qk_json=$P/${tag}_qk50.json
  rm -f "$qk_json"
  if [ "$rc" -eq 0 ] && [ -f "$out/ckpt.pt" ]; then
    python - "$REPO" "$out/ckpt.pt" "$TMPDIR/dclm_edu_8B/val.bin" "$qk_json" <<'PY'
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
qw_rms, kw_rms = [], []

with torch.no_grad():
    for blk in m.transformer.h:
        q, k = blk.attn.last_qk
        blk.attn.last_qk = None
        if blk.attn.qk_norm:
            qw_rms.append(blk.attn.q_norm.weight.float().pow(2).mean().sqrt().item())
            kw_rms.append(blk.attn.k_norm.weight.float().pow(2).mean().sqrt().item())
        for h in range(n_head):
            s = (q[:, h].float() @ k[:, h].float().transpose(-2, -1)) * scale
            vals = s[:, tril]
            c = float(vals.numel())
            v1 = vals.double().sum().item()
            v2 = vals.double().pow(2).sum().item()
            sum_all += v1; sum_sq_all += v2; cnt_all += c
            if h < n_alibi:
                sum_al += v1; sum_sq_al += v2; cnt_al += c
            else:
                sum_no += v1; sum_sq_no += v2; cnt_no += c

def std_from(s1, s2, c):
    return math.sqrt(max(0.0, s2 / c - (s1 / c) ** 2)) if c > 0 else float('nan')

out = {
    'iter': int(ckpt['iter_num']),
    'qk_norm': bool(m.transformer.h[0].attn.qk_norm),
    'logit_std_all': std_from(sum_all, sum_sq_all, cnt_all),
    'logit_std_alibi': std_from(sum_al, sum_sq_al, cnt_al),
    'logit_std_nope': std_from(sum_no, sum_sq_no, cnt_no),
    'q_weight_rms_mean': sum(qw_rms) / len(qw_rms) if qw_rms else None,
    'k_weight_rms_mean': sum(kw_rms) / len(kw_rms) if kw_rms else None,
}
with open(out_json, 'w') as f:
    json.dump(out, f, indent=2)
PY
  fi

  python - "$row" "$lr" "$NI" "$rc" "$P/${tag}.jsonl" "$mem_log" "$qk_json" <<'PY' | tee -a "$TSV"
import json, os, statistics as st, sys
row, lr, ni, rc, jf, mf, qf = sys.argv[1:]
rows = [json.loads(l) for l in open(jf) if '"train"' in l] if os.path.exists(jf) else []
r15 = [x for x in rows if x['iter'] >= 15]
peak_gb = float('nan')
if os.path.exists(mf):
    vals = [float(l.strip()) for l in open(mf) if l.strip().isdigit()]
    if vals:
        peak_gb = max(vals) / 1024.0
if rc != '0' or len(r15) < 3:
    print(f"{row}\t{lr}\t{ni}\t{rc}\tnan\tnan\tnan\t{peak_gb:.2f}\tnan\tnan\tnan\tnan\tnan\tnan\tnan")
    sys.exit()
ms15 = st.median(x['dt_ms'] for x in r15)
tps15 = st.median(x['tok_per_s'] for x in r15)
s_a32 = (2**19) / tps15
h13500 = 13500 * (2**19) / tps15 / 3600.0
loss50 = rows[-1]['loss']
qk = json.load(open(qf)) if os.path.exists(qf) else {}
sa = qk.get('logit_std_all', float('nan'))
sal = qk.get('logit_std_alibi', float('nan'))
sno = qk.get('logit_std_nope', float('nan'))
qw = qk.get('q_weight_rms_mean')
kw = qk.get('k_weight_rms_mean')
qws = f"{qw:.4f}" if qw is not None else "n/a"
kws = f"{kw:.4f}" if kw is not None else "n/a"
print(f"{row}\t{lr}\t{ni}\t{rc}\t{ms15:.0f}\t{s_a32:.2f}\t{tps15:.0f}\t{peak_gb:.2f}\t{h13500:.2f}\t{loss50:.4f}\t{sa:.3f}\t{sal:.3f}\t{sno:.3f}\t{qws}\t{kws}")
PY
  grep -E "data DATA_SRC=|out of memory|Error|diverged|train exit" "$P/${tag}.log" | head -6 || true
  rm -rf "$out" "$mem_log"
done

echo "=== chinchilla_probe DONE (n_fail=$n_fail, $(date '+%H:%M:%S')) ==="
cat "$TSV"
[ "$n_fail" -eq 0 ]
