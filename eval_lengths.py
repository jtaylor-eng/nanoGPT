"""
Length-extrapolation eval for a trained checkpoint (fork addition).

For each context length L: val loss over the same deterministic, non-overlapping L-token
windows from the start of val.bin (identical tokens for every method), plus loss by
position bucket (so "loss at positions 2048-4095 given a 4096 context" is separable from
"loss at short positions"). Then attention statistics per layer/head (entropy, exact
support size, max prob; all rows and last-quarter rows) from the eager path on a few
sequences at stats_lengths.

    python eval_lengths.py --out_dir=<run> [--lengths=512,1024,2048,4096] [--tokens_per_length=2097152]
writes <run>/lengths.json
"""
import os, sys, json, math, time, contextlib
import numpy as np
import torch
import torch.nn.functional as F
from model import GPTConfig, GPT

out_dir = 'out'
data_dir = 'data/fineweb10B'
lengths = '512,1024,2048,4096'
tokens_per_length = 2 * 1024 * 1024
batch_tokens = 8192           # tokens per forward batch (logits are 50k-wide: 8k tok = 1.6 GB fp32)
logits_chunk = 4096           # >0: project lm_head + CE in chunks along T (avoids (1, T, V) fp32 OOM > 16k)
softmax_streaming_threshold = 16384  # >T (CUDA eval): O(T)-memory Triton FlashAttention+ALiBi path
stats_lengths = '512,4096'
stats_seqs = 4
out_name = 'lengths.json'        # output file name (override to keep an existing lengths.json)
out_path = ''                    # optional explicit output file path (overrides out_dir/out_name)
data_file = ''                   # '' = <data_dir>/val.bin, consecutive non-overlapping windows
doc_len = 0                      # >0: data_file holds documents of exactly doc_len tokens; each window = first L+1 tokens of a doc
max_docs = 0                     # doc mode: use only the first max_docs documents (0 = all)
q_override = 0.0                 # >0: evaluate a Stieltjes checkpoint with this q instead of the trained one
window_override = -1.0           # >=0: evaluate with this window d (0 = dense) instead of the trained one
nope_cap = 0                     # >0: NoPE heads see only the last nope_cap keys (eager per-head path, slow at 16k)
num_iter_override = 0         # >0: evaluate with a different Stieltjes Newton-sweep count
rope_base_override = 0.0      # >0: override RoPE/LeRoPE base frequency theta at inference (ABF)
device = 'cuda'
for arg in sys.argv[1:]:
    k, v = arg.lstrip('-').split('=', 1)
    g = globals()[k]
    globals()[k] = type(g)(v) if not isinstance(g, str) else v

ckpt = torch.load(os.path.join(out_dir, 'ckpt.pt'), map_location=device, weights_only=False)
args = dict(ckpt['model_args'])
if num_iter_override > 0:
    args['stieltjes_num_iter'] = num_iter_override
if rope_base_override > 0:
    args['rope_base'] = float(rope_base_override)
model = GPT(GPTConfig(**args))
sd = {k.removeprefix('_orig_mod.'): v for k, v in ckpt['model'].items()}
model.load_state_dict(sd)
model.to(device).eval()
attns = [b.attn for b in model.transformer.h]
for a in attns:
    a.softmax_streaming_threshold = int(softmax_streaming_threshold)
    if q_override > 0:
        a.stieltjes_q = float(q_override)
    if window_override >= 0:
        a.stieltjes_window = None if window_override == 0 else float(window_override)
    if nope_cap > 0:
        a.nope_cap = int(nope_cap); a.force_per_head = True
args['eval_overrides'] = {
    'q': q_override, 'window': window_override, 'nope_cap': nope_cap,
    'rope_base': rope_base_override, 'num_iter': num_iter_override,
    'logits_chunk': logits_chunk, 'softmax_streaming_threshold': softmax_streaming_threshold,
}
is_cuda = device.startswith('cuda')
ctx = torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16) if is_cuda else contextlib.nullcontext()
val = np.memmap(data_file if data_file else os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')


def forward_hidden(idx):
    b, t = idx.size()
    tok_emb = model.transformer.wte(idx)
    if model.pos_emb_mode == 'learned':
        assert t <= model.config.block_size, f"Cannot forward sequence of length {t}, block size is only {model.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=idx.device)
        tok_emb = tok_emb + model.transformer.wpe(pos)
    rope = model._rope_cos_sin(t, idx.device)
    h = model.transformer.drop(tok_emb)
    for block in model.transformer.h:
        h = block(h, rope=rope)
    return model.transformer.ln_f(h)


def windows(L, n):
    if doc_len > 0:
        assert L + 1 <= doc_len, f'L={L} exceeds doc_len={doc_len}'
        n = min(n, len(val) // doc_len)
        idx = np.arange(n) * doc_len
    else:
        idx = np.arange(n) * (L + 1)
    assert idx[-1] + L + 1 <= len(val), 'val.bin too small'
    w = np.stack([val[i:i + L + 1].astype(np.int64) for i in idx])
    return torch.from_numpy(w)

res = {'iter': ckpt['iter_num'], 'model_args': args, 'lengths': {}}
if hasattr(model, 'lerope_alpha'):
    res['lerope_alpha'] = model.lerope_alpha.detach().cpu().tolist()
for L in [int(x) for x in lengths.split(',')]:
    if args['pos_emb'] == 'learned' and L > args['block_size']:
        continue
    n = max(1, tokens_per_length // L)
    if doc_len > 0:
        n = len(val) // doc_len          # every document at every length
        if max_docs > 0:
            n = min(n, max_docs)
    W = windows(L, n)
    bs = max(1, batch_tokens // L)
    nb = 16                                     # position buckets
    bucket_sum = torch.zeros(nb, dtype=torch.float64); bucket_cnt = torch.zeros(nb, dtype=torch.float64)
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, n, bs):
            w = W[i:i + bs].to(device)
            x, y = w[:, :-1], w[:, 1:]
            if logits_chunk > 0:
                with ctx:
                    h = forward_hidden(x)
                nll = torch.empty(y.shape, device=device, dtype=torch.float32)
                step = max(1, logits_chunk // y.shape[0])
                for t0_c in range(0, L, step):
                    t1_c = min(L, t0_c + step)
                    with ctx:
                        logits_c = model.lm_head(h[:, t0_c:t1_c, :])
                    nll[:, t0_c:t1_c] = F.cross_entropy(
                        logits_c.float().reshape(-1, logits_c.size(-1)),
                        y[:, t0_c:t1_c].reshape(-1),
                        reduction='none',
                    ).view(y.shape[0], t1_c - t0_c)
                del h
            else:
                with ctx:
                    logits, _ = model(x, return_all_logits=True)
                nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction='none').view(y.shape)
            b = (torch.arange(L, device=device) * nb // L)
            bucket_sum += torch.zeros(nb, device=device, dtype=torch.float64).index_add_(0, b, nll.double().sum(0)).cpu()
            bucket_cnt += torch.bincount(b, minlength=nb).double().cpu() * y.shape[0]
    if is_cuda:
        torch.cuda.synchronize()
    eval_s = time.time() - t0
    peak_vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if is_cuda else 0.0
    tok_per_s = (n * L) / max(eval_s, 1e-6)
    loss = (bucket_sum.sum() / bucket_cnt.sum()).item()
    res['lengths'][L] = {'val_loss': loss, 'n_seqs': n, 'eval_s': eval_s,
                         'tok_per_s': tok_per_s, 'peak_vram_gb': peak_vram_gb,
                         'bucket_edges': [L * j // nb for j in range(nb + 1)],
                         'bucket_loss': (bucket_sum / bucket_cnt).tolist()}
    print(f"L={L}: val loss {loss:.4f} over {n} seqs ({eval_s:.1f}s, {tok_per_s/1e3:.1f}k tok/s, {peak_vram_gb:.2f} GB); "
          f"first/last bucket {res['lengths'][L]['bucket_loss'][0]:.3f}/{res['lengths'][L]['bucket_loss'][-1]:.3f}", flush=True)

res['stats'] = {}
for L in [int(x) for x in stats_lengths.split(',') if x]:
    if args['pos_emb'] == 'learned' and L > args['block_size']:
        continue
    if L > 16384:
        print(f"stats L={L}: skipped (>16384 eager T x T OOM guard)", flush=True)
        continue
    W = windows(L, stats_seqs)
    for a in attns:
        a.collect_stats = True
    acc = None
    with torch.no_grad():
        for i in range(stats_seqs):
            with ctx:
                forward_hidden(W[i:i + 1, :-1].to(device))
            s = [{k: v for k, v in a.last_stats.items()} for a in attns]
            acc = s if acc is None else [{k: acc[l][k] + s[l][k] for k in s[l]} for l in range(len(s))]
    for a in attns:
        a.collect_stats = False
    # per layer, per head lists
    res['stats'][L] = [{k: (v / stats_seqs).tolist() for k, v in layer.items()} for layer in acc]
    sup = np.mean([np.mean(l['support_tail']) for l in res['stats'][L]])
    ent = np.mean([np.mean(l['entropy_tail']) for l in res['stats'][L]])
    print(f"stats L={L}: last-quarter rows mean support {sup:.1f} keys, entropy {ent:.3f} nats", flush=True)

final_out = out_name if (num_iter_override <= 0 or out_name != 'lengths.json') else f'lengths_it{num_iter_override}.json'
dest = out_path if out_path else os.path.join(out_dir, final_out)
with open(dest, 'w') as f:
    json.dump(res, f, indent=1)
print('wrote', dest)
