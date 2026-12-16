#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=el64_e004_p350
#SBATCH --partition=debug-nextgen
#SBATCH --exclude=a0339
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:55:00
#SBATCH --output=%x_%j.log
# Tier-2 debug-nextgen 350M VRAM, throughput, 16k parity, and Stieltjes solver-residual probe (e004).
set -euo pipefail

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

LONG_DATA=${LONG_DATA:-$SCRATCH/nanogpt_data/long_eval}
CKPT_ROOT=${CKPT_ROOT:-$LM_RESULTS/350m_fw25_rng}
OUT_JSON=${OUT_JSON:-$CKPT_ROOT/eval_long_probe_350m_e004.json}
ARXIV_16K_BIN=${ARXIV_16K_BIN:-$REPO/data/arxiv_long/arxiv_long.bin}
ARXIV_16K_DOC_LEN=${ARXIV_16K_DOC_LEN:-16385}
ARXIV_16K_LENGTHS=${ARXIV_16K_LENGTHS:-2048,16384}
PROBE_BIN_NAME=${PROBE_BIN_NAME:-pg19_128k.bin}
PROBE_DOC_LEN=${PROBE_DOC_LEN:-131073}
PROBE_DOCS=${PROBE_DOCS:-2}
PROBE_LENGTHS=${PROBE_LENGTHS:-2048,4096,8192,16384,32768,65536,131072}
CONVERGENCE_LENGTHS=${CONVERGENCE_LENGTHS:-65536,131072}
RESIDUAL_LENGTHS=${RESIDUAL_LENGTHS:-65536,131072}
RUN_RESIDUAL=${RUN_RESIDUAL:-1}
BATCH_TOKENS=${BATCH_TOKENS:-16384}
LOGITS_CHUNK=${LOGITS_CHUNK:-4096}
DEVICE=${DEVICE:-cuda}

SHA=$(git -C "$REPO" rev-parse --short HEAD)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "$DEVICE")
echo "commit=$SHA gpu=$GPU repo=$REPO host=$(hostname) ckpt_root=$CKPT_ROOT start=$(date -Iseconds)"

for d in softmax_xs/lr6e-4 softmax_xs/lr1.2e-3 wstieltjes_q3_d2_xs/lr6e-4 wstieltjes_q3_d2_xs/lr1.2e-3 asentmax_zi_xs/lr6e-4; do
  if [ ! -f "$CKPT_ROOT/$d/ckpt.pt" ]; then
    echo "ERROR: missing checkpoint $CKPT_ROOT/$d/ckpt.pt" >&2
    exit 3
  fi
done

cp "$LONG_DATA/$PROBE_BIN_NAME" "$TMPDIR/$PROBE_BIN_NAME"
LOCAL_PROBE_BIN="$TMPDIR/$PROBE_BIN_NAME"
cp "$ARXIV_16K_BIN" "$TMPDIR/arxiv_16k.bin"
LOCAL_ARXIV_16K="$TMPDIR/arxiv_16k.bin"

echo "=== [1/3] Verify 350M softmax_xs/lr6e-4 against existing arxiv.json ($ARXIV_16K_LENGTHS, forced Triton) $(date '+%H:%M:%S') ==="
python "$REPO/eval_lengths.py" \
  --out_dir="$CKPT_ROOT/softmax_xs/lr6e-4" \
  --data_file="$LOCAL_ARXIV_16K" --doc_len="$ARXIV_16K_DOC_LEN" \
  --lengths="$ARXIV_16K_LENGTHS" --batch_tokens="$BATCH_TOKENS" --logits_chunk="$LOGITS_CHUNK" \
  --softmax_streaming_threshold=0 --stats_lengths= \
  --device="$DEVICE" \
  --out_path="$TMPDIR/verify_softmax_6e4.json"

echo "=== [2/3] 350M Throughput & VRAM probe ($PROBE_DOCS docs, lengths=$PROBE_LENGTHS) $(date '+%H:%M:%S') ==="
for SPEC in "softmax_xs:lr6e-4" "wstieltjes_q3_d2_xs:lr6e-4" "asentmax_zi_xs:lr6e-4"; do
  ROW="${SPEC%%:*}"
  LR_DIR="${SPEC##*:}"
  KEY="${ROW}_${LR_DIR}"
  echo "--- probe $KEY ($(date '+%H:%M:%S')) ---"
  python "$REPO/eval_lengths.py" \
    --out_dir="$CKPT_ROOT/$ROW/$LR_DIR" \
    --data_file="$LOCAL_PROBE_BIN" --doc_len="$PROBE_DOC_LEN" --max_docs="$PROBE_DOCS" \
    --lengths="$PROBE_LENGTHS" --batch_tokens="$BATCH_TOKENS" --logits_chunk="$LOGITS_CHUNK" \
    --softmax_streaming_threshold=16384 --stats_lengths= \
    --device="$DEVICE" \
    --out_path="$TMPDIR/probe_${KEY}.json"
done

echo "--- probe wstieltjes_q3_d2_xs/lr6e-4 num_iter=30 ($PROBE_DOCS docs, $CONVERGENCE_LENGTHS) ($(date '+%H:%M:%S')) ---"
python "$REPO/eval_lengths.py" \
  --out_dir="$CKPT_ROOT/wstieltjes_q3_d2_xs/lr6e-4" \
  --data_file="$LOCAL_PROBE_BIN" --doc_len="$PROBE_DOC_LEN" --max_docs="$PROBE_DOCS" \
  --lengths="$CONVERGENCE_LENGTHS" --batch_tokens="$BATCH_TOKENS" --logits_chunk="$LOGITS_CHUNK" \
  --num_iter_override=30 --stats_lengths= \
  --device="$DEVICE" \
  --out_path="$TMPDIR/probe_wstieltjes_q3_d2_xs_lr6e-4_it30.json"

echo "--- probe wstieltjes_q3_d2_xs/lr1.2e-3 it15 vs it30 (1 doc, $CONVERGENCE_LENGTHS) ($(date '+%H:%M:%S')) ---"
for IT in 15 30; do
  python "$REPO/eval_lengths.py" \
    --out_dir="$CKPT_ROOT/wstieltjes_q3_d2_xs/lr1.2e-3" \
    --data_file="$LOCAL_PROBE_BIN" --doc_len="$PROBE_DOC_LEN" --max_docs=1 \
    --lengths="$CONVERGENCE_LENGTHS" --batch_tokens="$BATCH_TOKENS" --logits_chunk="$LOGITS_CHUNK" \
    --num_iter_override="$IT" --stats_lengths= \
    --device="$DEVICE" \
    --out_path="$TMPDIR/probe_wstieltjes_q3_d2_xs_lr1.2e-3_it${IT}.json"
done

echo "=== [3/3] 350M Stieltjes solver residual (layer-streaming O(T) VRAM) + budget projection ($(date '+%H:%M:%S')) ==="
REPO="$REPO" CKPT_ROOT="$CKPT_ROOT" LOCAL_PROBE_BIN="$LOCAL_PROBE_BIN" OUT_JSON="$OUT_JSON" \
SHA="$SHA" GPU="$GPU" PROBE_DOC_LEN="$PROBE_DOC_LEN" ARXIV_16K_LENGTHS="$ARXIV_16K_LENGTHS" \
CONVERGENCE_LENGTHS="$CONVERGENCE_LENGTHS" RESIDUAL_LENGTHS="$RESIDUAL_LENGTHS" \
RUN_RESIDUAL="$RUN_RESIDUAL" DEVICE="$DEVICE" \
python - <<'PY'
import os, sys, json, time
import numpy as np
import torch

REPO = os.environ["REPO"]
CKPT_ROOT = os.environ["CKPT_ROOT"]
LOCAL_PROBE_BIN = os.environ["LOCAL_PROBE_BIN"]
OUT_JSON = os.environ["OUT_JSON"]
TMPDIR = os.environ["TMPDIR"]
PROBE_DOC_LEN = int(os.environ["PROBE_DOC_LEN"])
ARXIV_16K_LENGTHS = [x for x in os.environ["ARXIV_16K_LENGTHS"].split(",") if x]
CONVERGENCE_LENGTHS = [x for x in os.environ["CONVERGENCE_LENGTHS"].split(",") if x]
RESIDUAL_LENGTHS = [int(x) for x in os.environ["RESIDUAL_LENGTHS"].split(",") if x]
RUN_RESIDUAL = int(os.environ["RUN_RESIDUAL"])
DEVICE = os.environ["DEVICE"]
sys.path.insert(0, REPO)

# 1. Verify softmax_xs/lr6e-4 against existing arxiv.json (if present)
verify = {}
ref_path = f"{CKPT_ROOT}/softmax_xs/lr6e-4/arxiv.json"
got = json.load(open(f"{TMPDIR}/verify_softmax_6e4.json"))
if os.path.exists(ref_path):
    ref = json.load(open(ref_path))
    for L in ARXIV_16K_LENGTHS:
        if L in ref.get("lengths", {}) and L in got.get("lengths", {}):
            r_loss = ref["lengths"][L]["val_loss"]
            g_loss = got["lengths"][L]["val_loss"]
            diff = abs(r_loss - g_loss)
            verify[L] = {"ref": r_loss, "got": g_loss, "abs_diff": diff}
            print(f"VERIFY softmax_xs/lr6e-4 L={L:5s}: ref={r_loss:.6f} got={g_loss:.6f} diff={diff:.2e}", flush=True)
else:
    verify["note"] = "no reference arxiv.json (smoke mode)"

# 2. Collect probe metrics
probe_keys = [
    "softmax_xs_lr6e-4",
    "wstieltjes_q3_d2_xs_lr6e-4",
    "asentmax_zi_xs_lr6e-4",
    "wstieltjes_q3_d2_xs_lr6e-4_it30",
    "wstieltjes_q3_d2_xs_lr1.2e-3_it15",
    "wstieltjes_q3_d2_xs_lr1.2e-3_it30",
]
probe = {}
for key in probe_keys:
    d = json.load(open(f"{TMPDIR}/probe_{key}.json"))
    probe[key] = {
        L: {k: v[k] for k in ("val_loss", "n_seqs", "eval_s", "tok_per_s", "peak_vram_gb")}
        for L, v in d["lengths"].items()
    }

# 3. Convergence comparison (it15 vs it30 val_loss diff)
convergence = {}
for label, k15, k30 in (
    ("wstieltjes_q3_d2_xs_lr6e-4", "wstieltjes_q3_d2_xs_lr6e-4", "wstieltjes_q3_d2_xs_lr6e-4_it30"),
    ("wstieltjes_q3_d2_xs_lr1.2e-3", "wstieltjes_q3_d2_xs_lr1.2e-3_it15", "wstieltjes_q3_d2_xs_lr1.2e-3_it30"),
):
    convergence[label] = {}
    for L in CONVERGENCE_LENGTHS:
        l15 = probe[k15][L]["val_loss"]
        l30 = probe[k30][L]["val_loss"]
        dl = abs(l15 - l30)
        convergence[label][L] = {"it15": l15, "it30": l30, "abs_diff": dl}
        print(f"CONV {label:30s} L={L:6s}: it15={l15:.6f} it30={l30:.6f} |diff|={dl:.2e}", flush=True)

# 4. Per-layer streaming Stieltjes solver residual (O(T) VRAM, 1 layer Q/K live at a time)
residual = {}
if RUN_RESIDUAL and DEVICE.startswith("cuda"):
    from model import GPTConfig, GPT
    from stieltjes.triton_stieltjes import stieltjes_solver_residual

    val = np.memmap(LOCAL_PROBE_BIN, dtype=np.uint16, mode="r")
    ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

    for lr_dir in ("lr6e-4", "lr1.2e-3"):
        ckpt = torch.load(f"{CKPT_ROOT}/wstieltjes_q3_d2_xs/{lr_dir}/ckpt.pt", map_location="cuda")
        args = dict(ckpt["model_args"])
        model = GPT(GPTConfig(**args))
        model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()})
        model.cuda().eval()
        slopes = model.transformer.h[0].attn.nape_slopes if args["pos_emb"] == "nape" else None
        window = None if args["stieltjes_window"] <= 0 else float(args["stieltjes_window"])
        hd = args["n_embd"] // args["n_head"]
        n_layers = len(model.transformer.h)

        residual[lr_dir] = {}
        for L in RESIDUAL_LENGTHS:
            t0 = time.time()
            stats = {
                it: {"max": 0.0, "worst_p999": 0.0, "mean_sum": 0.0, "n": 0, "per_layer_max": [0.0] * n_layers}
                for it in (15, 30)
            }
            tok = torch.from_numpy(val[:L].astype(np.int64)).unsqueeze(0).cuda()
            with torch.no_grad(), ctx:
                h = model.transformer.drop(model.transformer.wte(tok))
                for li, b in enumerate(model.transformer.h):
                    b.attn.capture_qk = True
                    h = b(h)
                    q, k = b.attn.last_qk
                    b.attn.last_qk = None
                    b.attn.capture_qk = False
                    qc, kc = q.contiguous(), k.contiguous()
                    del q, k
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
                    del qc, kc
            del h, tok
            residual[lr_dir][str(L)] = {
                str(it): {
                    "max": st["max"],
                    "worst_p999": st["worst_p999"],
                    "mean": st["mean_sum"] / st["n"],
                    "per_layer_max": st["per_layer_max"],
                }
                for it, st in stats.items()
            }
            print(
                f"RESIDUAL {lr_dir:8s} L={L:6d} ({time.time()-t0:.1f}s): "
                f"it15 max={stats[15]['max']:.2e} p999={stats[15]['worst_p999']:.2e} | "
                f"it30 max={stats[30]['max']:.2e} p999={stats[30]['worst_p999']:.2e}",
                flush=True,
            )
        del model, ckpt
        torch.cuda.empty_cache()

# 5. Project exact GPU-hours for all 5 350M checkpoints from measured tok/s
suite_specs = {
    "arxiv_64k":  (128, [2048, 4096, 8192, 16384, 32768, 65536]),
    "pg19_64k":   (64,  [2048, 4096, 8192, 16384, 32768, 65536]),
    "pg19_128k":  (29,  [16384, 32768, 65536, 131072]),
    "arxiv_128k_64d": (64, [16384, 32768, 65536, 131072]),
    "arxiv_128k_32d": (32, [16384, 32768, 65536, 131072]),
}
proj = {}
for family, pkey, mult in (
    ("softmax_xs", "softmax_xs_lr6e-4", 2),
    ("wstieltjes_q3_d2_xs", "wstieltjes_q3_d2_xs_lr6e-4", 2),
    ("asentmax_zi_xs", "asentmax_zi_xs_lr6e-4", 1),
):
    p = probe[pkey]
    if all(str(L) in p for L in (2048, 4096, 8192, 16384, 32768, 65536, 131072)):
        fam = {}
        for sname, (ndocs, lens) in suite_specs.items():
            sec = sum((ndocs * L) / p[str(L)]["tok_per_s"] for L in lens)
            fam[sname + "_h"] = round(sec / 3600.0, 3)
        fam["per_ckpt_64d_h"] = round(fam["arxiv_64k_h"] + fam["pg19_64k_h"] + fam["pg19_128k_h"] + fam["arxiv_128k_64d_h"], 3)
        fam["per_ckpt_32d_h"] = round(fam["arxiv_64k_h"] + fam["pg19_64k_h"] + fam["pg19_128k_h"] + fam["arxiv_128k_32d_h"], 3)
        fam["n_ckpts"] = mult
        proj[family] = fam
if len(proj) == 3:
    fams = list(proj.values())
    proj["total_5ckpts_arxiv128_64d_h"] = round(sum(v["per_ckpt_64d_h"] * v["n_ckpts"] for v in fams), 2)
    proj["total_5ckpts_arxiv128_32d_h"] = round(sum(v["per_ckpt_32d_h"] * v["n_ckpts"] for v in fams), 2)
    print(
        f"PROJECTION 5-ckpt total: arxiv128=64d -> {proj['total_5ckpts_arxiv128_64d_h']:.2f} GPU-h | "
        f"arxiv128=32d -> {proj['total_5ckpts_arxiv128_32d_h']:.2f} GPU-h",
        flush=True,
    )

summary = {
    "sha": os.environ["SHA"],
    "gpu": os.environ["GPU"],
    "ckpt_root": CKPT_ROOT,
    "verify_arxiv_16k": verify,
    "probe_pg19": probe,
    "convergence_it15_vs_it30": convergence,
    "stieltjes_solver_residual": residual,
    "projected_gpu_hours": proj,
}
os.makedirs(os.path.dirname(OUT_JSON) or ".", exist_ok=True)
with open(OUT_JSON + ".tmp", "w") as f:
    json.dump(summary, f, indent=2)
os.replace(OUT_JSON + ".tmp", OUT_JSON)
print("WROTE", OUT_JSON, flush=True)
PY

echo "DONE $(date -Iseconds)"
