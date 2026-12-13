#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=lm350m_probe_asw
#SBATCH --partition=debug-nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:25:00
#SBATCH --exclude=a0339
#SBATCH --output=%x_%j.log
# 350M throughput & VRAM probe (e013) for aswstieltjes_q3_d2_zi_xs on the hardened 2.24x Triton Stieltjes kernel.
# Runs fused-vs-eager parity checks, 100 steps through the exact osc/run_lm.sh wrapper
# (config/lm_stieltjes_350m.py, T=2048, bs=8, accum=4, fineweb25B, NUM_ITER=15, compile=True),
# and a 1-seq L=16384 eager stats eval memory check.
# Submit with --export=ALL,REPO=<direction checkout>.
set -uo pipefail
export SCRATCH=/fs/scratch/PAS2836/$USER
export REPO=${REPO:-$SCRATCH/nanoGPT}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$REPO/osc/env.sh"
source "$VENV/bin/activate"

ORIG_LM_RESULTS=$LM_RESULTS
P=$ORIG_LM_RESULTS/350m/probe_asw
mkdir -p "$P"

TMP_RESULTS=$TMPDIR/probe_asw_out
mkdir -p "$TMP_RESULTS"
[ -f "$ORIG_LM_RESULTS/NUM_ITER" ] && cp "$ORIG_LM_RESULTS/NUM_ITER" "$TMP_RESULTS/NUM_ITER"
NI=30; [ -f "$TMP_RESULTS/NUM_ITER" ] && NI=$(cat "$TMP_RESULTS/NUM_ITER")

cd "$TMPDIR"
echo "commit $(git -C "$REPO" rev-parse --short HEAD) num_iter=$NI $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

echo "== test_attn_paths (SLOPES=exp) $(date '+%H:%M:%S')"
SLOPES=exp python "$REPO/tests/test_attn_paths.py" > "$P/test_attn_paths.log" 2>&1
test_rc=$?
tail -n 10 "$P/test_attn_paths.log"
if [ "$test_rc" -ne 0 ]; then
  echo "ERROR: test_attn_paths.py failed (rc=$test_rc); aborting probe"
  exit "$test_rc"
fi

echo "== aswstieltjes_q3_d2_zi_xs 350M-head parity check $(date '+%H:%M:%S')"
python - "$REPO" <<'EOF' | tee "$P/parity_q3_d2.log"
import copy, sys, torch
sys.path.insert(0, sys.argv[1])
from model import GPTConfig, CausalSelfAttention

torch.manual_seed(0)
ok = True
for dtype in (torch.float32, torch.bfloat16):
    cfg = GPTConfig(
        n_layer=1, n_head=16, n_embd=1024, block_size=256, bias=False,
        pos_emb='nape', nape_slope_type='exp',
        attn_type='stieltjes', stieltjes_q=3.0, stieltjes_window=2.0, stieltjes_num_iter=15,
        attn_scale='as', attn_scale_zero_init=0.05,
    )
    a = CausalSelfAttention(cfg).cuda()
    a.reset_scale_params()
    with torch.no_grad():
        a.scale_beta.weight.normal_(0, 0.02)
        a.scale_gamma.weight.normal_(0, 0.02)
    b = copy.deepcopy(a)
    b.collect_stats = True
    x = (torch.randn(2, 256, 1024, device='cuda') * 2.0).requires_grad_(True)
    x2 = x.detach().clone().requires_grad_(True)
    with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
        ya = a(x)
        yb = b(x2)
    g = torch.randn_like(ya)
    ya.backward(g)
    yb.backward(g)
    tol = 2e-3 if dtype == torch.float32 else 4e-2
    rel = lambda u, v: ((u.float() - v.float()).norm() / v.float().norm().clamp_min(1e-12)).item()
    eo = rel(ya, yb)
    eg = rel(a.c_attn.weight.grad, b.c_attn.weight.grad)
    eb = rel(a.scale_beta.weight.grad, b.scale_beta.weight.grad)
    egm = rel(a.scale_gamma.weight.grad, b.scale_gamma.weight.grad)
    ex = rel(x.grad, x2.grad)
    good = eo < tol and eg < tol * 5 and eb < tol * 5 and egm < tol * 5 and ex < tol * 5
    ok &= good
    print(f"{'OK ' if good else 'BAD'} {str(dtype)[6:]:8s} aswstieltjes_q3_d2_zi_xs  out {eo:.1e}  dW {eg:.1e}  dbeta {eb:.1e}  dgamma {egm:.1e}  dx {ex:.1e}")
if not ok:
    sys.exit(1)
print("PARITY_Q3_D2 ALL OK")
EOF
parity_rc=${PIPESTATUS[0]}
if [ "$parity_rc" -ne 0 ]; then
  echo "ERROR: parity_q3_d2 failed (rc=$parity_rc); aborting probe"
  exit "$parity_rc"
fi

T=$P/speed.tsv
printf "row\tmicro_batch\tnum_iter\trc\tms_step_a4_med15\ttok_s_med15\ttok_s_med60\tpeak_mem_gb\th_4770_med15\th_4770_med60\n" > "$T"

export LM_RESULTS=$TMP_RESULTS
export DATA_SRC=$SCRATCH/nanogpt_data/fineweb25B
export MIN_TRAIN_TOKENS=2490000000
export CONFIG=lm_stieltjes_350m.py
export RESULTS_TAG=350m_probe_asw
export SKIP_EVAL=1
export WALL_LIMIT_S=1200
export TRAIN_EXTRA="--gradient_accumulation_steps=4 --max_iters=100 --lr_decay_iters=4770 --eval_interval=100000 --final_eval_iters=0 --log_interval=5 --always_save_checkpoint=False"

row=aswstieltjes_q3_d2_zi_xs
lr=6e-4
out=$TMP_RESULTS/$RESULTS_TAG/$row/lr$lr
rm -rf "$out"
echo "== $row $(date '+%H:%M:%S')"
bash "$REPO/osc/run_lm.sh" "$row" "$lr" 1337
rc=$?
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
if [ "$rc" -ne 0 ]; then
  echo "ERROR: $row probe failed (rc=$rc)"
  exit "$rc"
fi

echo "== 16k eager eval memory check $(date '+%H:%M:%S')"
python - "$REPO" "$NI" <<'EOF' | tee "$P/eval16k_mem.log"
import sys, time, torch
sys.path.insert(0, sys.argv[1])
from model import GPTConfig, GPT

ni = int(sys.argv[2])
torch.manual_seed(0)
cfg = GPTConfig(
    n_layer=24, n_head=16, n_embd=1024, block_size=2048, vocab_size=50304, bias=False,
    dropout=0.0, pos_emb='nape', nape_slope_type='exp',
    attn_type='stieltjes', stieltjes_q=3.0, stieltjes_window=2.0, stieltjes_num_iter=ni,
    attn_scale='as', attn_scale_zero_init=0.05,
)
model = GPT(cfg).cuda().eval()
for blk in model.transformer.h:
    blk.attn.collect_stats = True
x = torch.randint(0, 50257, (1, 16384), device='cuda')
y = torch.randint(0, 50257, (1, 16384), device='cuda')
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
    _, loss = model(x, y)
torch.cuda.synchronize()
dt = time.time() - t0
peak = torch.cuda.max_memory_allocated() / 2**30
print(f"eval16k_stats: loss={loss.item():.4f} dt={dt:.2f}s peak_mem_gb={peak:.2f}")
EOF
eval_rc=${PIPESTATUS[0]}
if [ "$eval_rc" -ne 0 ]; then
  echo "ERROR: 16k eval memory check failed (rc=$eval_rc)"
  exit "$eval_rc"
fi

echo "== done $(date '+%H:%M:%S')"
cat "$T"
python - "$T" <<'EOF'
import csv, sys
with open(sys.argv[1]) as fh:
    for d in csv.DictReader(fh, delimiter='\t'):
        if d['rc'] == '0':
            h15 = float(d['h_4770_med15'])
            h60 = float(d['h_4770_med60'])
            est15 = h15 * 1.04
            est60 = h60 * 1.04
            # wstieltjes_q3_d2_xs lr=3e-4 bounds: 20.55 h (e012 6e-4 actual) to 23.60 h (e011 unaccelerated * 1.04)
            print(f"aswstieltjes_q3_d2_zi_xs lr=6e-4: train med15={h15:.2f} h (+4%={est15:.2f} h), med60={h60:.2f} h (+4%={est60:.2f} h)")
            print(f"combined with wstieltjes lr=3e-4 (20.55..23.60 h): {est15+20.55:.2f}..{est15+23.60:.2f} GPU-h vs ~45.85 remaining")
EOF
