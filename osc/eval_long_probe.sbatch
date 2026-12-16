#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=eval_long_e001
#SBATCH --partition=debug-nextgen
#SBATCH --exclude=a0339
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:55:00
#SBATCH --output=%x_%j.log
# Tier-2 debug-nextgen verification + throughput/VRAM/solver-residual probe for eval-long-64k e001.
set -euo pipefail

export SCRATCH=/fs/scratch/PAS2836/$USER
export REPO=${REPO:-$SCRATCH/wt/nanogpt/eval-long-64k}
source "$REPO/osc/env.sh"
source "$VENV/bin/activate"
cd "$TMPDIR"

if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
  echo "ERROR: dirty repo at $REPO" >&2
  exit 2
fi

SHA=$(git -C "$REPO" rev-parse --short HEAD)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
echo "commit=$SHA gpu=$GPU repo=$REPO host=$(hostname) start=$(date -Iseconds)"

LONG_DATA=${LONG_DATA:-$SCRATCH/nanogpt_data/long_eval}
CKPT_ROOT=${CKPT_ROOT:-$LM_RESULTS/125m_fw25_rng}
OUT_JSON=${OUT_JSON:-$CKPT_ROOT/eval_long_probe_e001.json}

ls -lh "$LONG_DATA"

echo "=== [1/4] Unit tests: test_attn_paths.py ==="
python "$REPO/tests/test_attn_paths.py"

echo "=== [2/4] Unit tests: test_long_eval.py ==="
python "$REPO/tests/test_long_eval.py"

echo "=== [3/4] Verify 125M checkpoints against existing arxiv.json (2k, 16k) ==="
python "$REPO/eval_lengths.py" \
  --out_dir="$CKPT_ROOT/softmax_xs/lr1.2e-3" \
  --data_file="$REPO/data/arxiv_long/arxiv_long.bin" --doc_len=16385 \
  --lengths=2048,16384 --batch_tokens=16384 --logits_chunk=4096 \
  --softmax_streaming_threshold=0 --stats_lengths= \
  --out_path="$TMPDIR/verify_softmax_xs.json"

for ROW in ssmax_xs adatemp_xs; do
  python "$REPO/eval_lengths.py" \
    --out_dir="$CKPT_ROOT/$ROW/lr1.2e-3" \
    --data_file="$REPO/data/arxiv_long/arxiv_long.bin" --doc_len=16385 \
    --lengths=2048,16384 --batch_tokens=16384 --logits_chunk=4096 \
    --stats_lengths= \
    --out_path="$TMPDIR/verify_${ROW}.json"
done

echo "=== [4/4] Throughput/VRAM probe (4 docs at 32k, 64k, 128k on pg19_128k.bin) ==="
for ROW in softmax_xs asentmax_zi_xs wstieltjes_q3_d2_xs adatemp_xs; do
  echo "--- probe $ROW ($(date '+%H:%M:%S')) ---"
  python "$REPO/eval_lengths.py" \
    --out_dir="$CKPT_ROOT/$ROW/lr1.2e-3" \
    --data_file="$LONG_DATA/pg19_128k.bin" --doc_len=131073 --max_docs=4 \
    --lengths=32768,65536,131072 --batch_tokens=16384 --logits_chunk=4096 \
    --stats_lengths= \
    --out_path="$TMPDIR/probe_${ROW}.json"
done

echo "--- probe wstieltjes_q3_d2_xs num_iter=30 ($(date '+%H:%M:%S')) ---"
python "$REPO/eval_lengths.py" \
  --out_dir="$CKPT_ROOT/wstieltjes_q3_d2_xs/lr1.2e-3" \
  --data_file="$LONG_DATA/pg19_128k.bin" --doc_len=131073 --max_docs=4 \
  --lengths=32768,65536,131072 --batch_tokens=16384 --logits_chunk=4096 \
  --num_iter_override=30 --stats_lengths= \
  --out_path="$TMPDIR/probe_wstieltjes_q3_d2_xs_it30.json"

echo "=== [4b/4] Stieltjes solver residual at 32k, 64k, 128k (num_iter=15 vs 30) ==="
REPO="$REPO" CKPT_ROOT="$CKPT_ROOT" LONG_DATA="$LONG_DATA" OUT_JSON="$OUT_JSON" SHA="$SHA" GPU="$GPU" \
python - <<'PY'
import os, sys, json, time
import numpy as np
import torch

REPO = os.environ["REPO"]
CKPT_ROOT = os.environ["CKPT_ROOT"]
LONG_DATA = os.environ["LONG_DATA"]
OUT_JSON = os.environ["OUT_JSON"]
TMPDIR = os.environ["TMPDIR"]
sys.path.insert(0, REPO)

from model import GPTConfig, GPT
from stieltjes.triton_stieltjes import stieltjes_solver_residual

# 1. Check verification diffs against existing arxiv.json (defer assertion until OUT_JSON is written)
verify = {}
verify_failures = []
for row, tol in (("softmax_xs", 1e-4), ("ssmax_xs", 1e-3), ("adatemp_xs", 1e-3)):
    ref = json.load(open(f"{CKPT_ROOT}/{row}/lr1.2e-3/arxiv.json"))
    got = json.load(open(f"{TMPDIR}/verify_{row}.json"))
    verify[row] = {}
    for L in ("2048", "16384"):
        r_loss = ref["lengths"][L]["val_loss"]
        g_loss = got["lengths"][L]["val_loss"]
        diff = abs(r_loss - g_loss)
        ok = diff < tol
        verify[row][L] = {"ref": r_loss, "got": g_loss, "abs_diff": diff, "tol": tol, "ok": ok}
        print(f"VERIFY {row:12s} L={L:5s}: ref={r_loss:.6f} got={g_loss:.6f} diff={diff:.2e} (tol={tol:.0e}) {'OK' if ok else 'WARN'}", flush=True)
        if not ok:
            verify_failures.append(f"{row} L={L}: diff={diff:.2e} >= {tol:.0e}")

# 2. Collect probe metrics (val_loss, eval_s, tok_per_s, peak_vram_gb)
probe = {}
for key in ("softmax_xs", "asentmax_zi_xs", "wstieltjes_q3_d2_xs", "wstieltjes_q3_d2_xs_it30", "adatemp_xs"):
    d = json.load(open(f"{TMPDIR}/probe_{key}.json"))
    probe[key] = {L: {k: v[k] for k in ("val_loss", "n_seqs", "eval_s", "tok_per_s", "peak_vram_gb")}
                  for L, v in d["lengths"].items()}

# 3. Stieltjes solver residual on 4 docs of pg19_128k.bin (1 doc at a time for O(T) VRAM)
ckpt = torch.load(f"{CKPT_ROOT}/wstieltjes_q3_d2_xs/lr1.2e-3/ckpt.pt", map_location="cuda")
args = dict(ckpt["model_args"])
args["stieltjes_num_iter"] = 30
model = GPT(GPTConfig(**args))
model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()})
model.cuda().eval()
for b in model.transformer.h:
    b.attn.capture_qk = True

val = np.memmap(f"{LONG_DATA}/pg19_128k.bin", dtype=np.uint16, mode="r")
doc_len = 131073
n_docs = 4
slopes = model.transformer.h[0].attn.nape_slopes if args["pos_emb"] == "nape" else None
window = None if args["stieltjes_window"] <= 0 else args["stieltjes_window"]
hd = args["n_embd"] // args["n_head"]
ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

residual = {}
for L in (32768, 65536, 131072):
    t0 = time.time()
    stats = {it: {"max": 0.0, "worst_p999": 0.0, "mean_sum": 0.0, "n": 0, "per_layer_max": [0.0] * len(model.transformer.h)}
             for it in (15, 30)}
    for di in range(n_docs):
        tok = torch.from_numpy(val[di * doc_len : di * doc_len + L].astype(np.int64)).unsqueeze(0).cuda()
        with torch.no_grad(), ctx:
            h = model.transformer.drop(model.transformer.wte(tok))
            for b in model.transformer.h:
                h = b(h)
        qks = [b.attn.last_qk for b in model.transformer.h]
        for b in model.transformer.h:
            b.attn.last_qk = None
        for li, (q, k) in enumerate(qks):
            qc, kc = q.contiguous(), k.contiguous()
            for it in (15, 30):
                r = stieltjes_solver_residual(
                    qc, kc, kc, causal=True, sm_scale=1.0 / (hd ** 0.5),
                    stieltjes_q=args["stieltjes_q"], num_iter=it, window=window, alibi_slopes=slopes,
                )
                rmax = r.max().item()
                rp999 = torch.quantile(r.flatten()[:2**24].float(), 0.999).item()
                rmean = r.mean().item()
                st = stats[it]
                st["max"] = max(st["max"], rmax)
                st["worst_p999"] = max(st["worst_p999"], rp999)
                st["mean_sum"] += rmean
                st["n"] += 1
                st["per_layer_max"][li] = max(st["per_layer_max"][li], rmax)
        del qks
    residual[str(L)] = {
        str(it): {
            "max": st["max"],
            "worst_p999": st["worst_p999"],
            "mean": st["mean_sum"] / st["n"],
            "per_layer_max": st["per_layer_max"],
        }
        for it, st in stats.items()
    }
    dl = abs(probe["wstieltjes_q3_d2_xs"][str(L)]["val_loss"] - probe["wstieltjes_q3_d2_xs_it30"][str(L)]["val_loss"])
    residual[str(L)]["val_loss_diff_15_vs_30"] = dl
    print(f"RESIDUAL L={L:6d} ({time.time()-t0:.1f}s): "
          f"it15 max={stats[15]['max']:.2e} p999={stats[15]['worst_p999']:.2e} | "
          f"it30 max={stats[30]['max']:.2e} p999={stats[30]['worst_p999']:.2e} | "
          f"|loss15-loss30|={dl:.2e}", flush=True)

summary = {
    "sha": os.environ["SHA"],
    "gpu": os.environ["GPU"],
    "verify_arxiv_16k": verify,
    "probe_pg19_4docs": probe,
    "stieltjes_solver_residual": residual,
}
with open(OUT_JSON, "w") as f:
    json.dump(summary, f, indent=2)
print("WROTE", OUT_JSON, flush=True)
if verify_failures:
    raise AssertionError("verify failed: " + "; ".join(verify_failures))
PY

echo "DONE $(date -Iseconds)"
