r"""
Single-needle retrieval at length (RULER S-NIAH-1 style passkey) on a nanoGPT checkpoint (fork addition).

Audit-fixed version (2026-11-29):
- Short structured Q/A prompt avoids PG-19's 72-char line-wrap/dialogue quote trap that caused '\n"' on 21-65% of samples.
- Batched greedy decoding up to `max_new_tokens` (default 24) with RULER-style exact 5-digit word-boundary substring match
  (`re.search(rf'(?<!\d){num}(?!\d)', text)`), stopping early only once matched (never killing valid quoted/recited answers
  at token 2). Also logs `acc_direct` (strict leading-digit match) for comparison against e005.
- Bins `acc_by_bin` by actual snapped `depth_tok` bin and clamps padded vocab IDs consistently across all paths.

    python eval_niah.py --out_dir=<run> --data_file=<pg19_long.bin> [--lengths=2048,4096,8192,16384] [--n_per_length=200]
writes <run>/<out_name> (default niah.json)
"""
import os, sys, json, time, re
import numpy as np
import torch
import torch.nn.functional as F
import tiktoken
from eval_downstream import load_model, hidden

out_dir = 'out'
data_file = ''
doc_len = 16385
lengths = '2048,4096,8192,16384'
n_per_length = 200
n_bins = 10
seed = 1234
batch_tokens = 16384
max_new_tokens = 24
gen_check = 20
out_name = 'niah.json'
device = 'cuda'
for arg in sys.argv[1:]:
    k, v = arg.lstrip('-').split('=', 1)
    g = globals()[k]
    globals()[k] = type(g)(v) if not isinstance(g, str) else v

enc = tiktoken.get_encoding('gpt2')
model, args, it = load_model(out_dir, device)
ctx = torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)
docs = np.memmap(data_file, dtype=np.uint16, mode='r')
n_docs = len(docs) // doc_len
QUESTION = enc.encode_ordinary('\n\nQuestion: What is the special magic number mentioned in the text above?\nAnswer: The special magic number is')
digit_led = torch.tensor([bool(re.match(r'\s*\d', enc.decode([t]))) for t in range(enc.n_vocab)]
                         + [False] * (args['vocab_size'] - enc.n_vocab), device=device)
sent_end = {t for t in range(enc.n_vocab) if re.search(r'[.!?]["\')]*\s*$', enc.decode([t]))}


def _safe_tok(tid):
    return min(int(tid), enc.n_vocab - 1)


def match_substring(text, num):
    """Exact 5-digit word-boundary match anywhere in generated text (RULER S-NIAH-1 style)."""
    return bool(re.search(rf'(?<!\d){num}(?!\d)', text))


def match_direct(text, num):
    """Legacy strict leading-digit match (e005 comparability)."""
    m = re.match(r'\s*(\d+)(?:\D|$)', text)
    return bool(m) and int(m.group(1)) == int(num)


def make_sample(L, i, rng):
    num = int(rng.integers(10000, 100000))
    b = i % n_bins
    depth = (b + rng.random()) / n_bins
    needle = enc.encode_ordinary(f'\nThe special magic number is {num}.\n')
    answer = enc.encode_ordinary(f' {num}')
    n_fill = L - len(needle) - len(QUESTION) - len(answer)
    fill = docs[(i % n_docs) * doc_len:(i % n_docs) * doc_len + n_fill].astype(np.int64).tolist()
    pos = int(depth * n_fill)
    if pos > 0:
        pos = next((p for p in range(pos, min(pos + 200, n_fill)) if fill[p - 1] in sent_end), pos)
    toks = fill[:pos] + needle + fill[pos:] + QUESTION + answer
    assert len(toks) == L
    depth_tok = pos / n_fill
    actual_bin = min(int(depth_tok * n_bins), n_bins - 1)
    return dict(num=num, bin=b, actual_bin=actual_bin, depth=depth, depth_tok=depth_tok, toks=toks, na=len(answer))


def tf_check(pairs):
    """One right-padded forward; per pair: (exact space-prefixed TF match, log p(' NNNNN' | prefix), argmax tok 1)."""
    T = max(len(p) + len(a) for p, a in pairs)
    x = torch.full((len(pairs), (T + 63) // 64 * 64), enc.eot_token, dtype=torch.long, device=device)
    for j, (p, a) in enumerate(pairs):
        x[j, :len(p) + len(a)] = torch.tensor(p + a, device=device)
    with torch.no_grad(), ctx:
        h = hidden(model, x)
    out = []
    for j, (p, a) in enumerate(pairs):
        P, m = len(p), len(a)
        with torch.no_grad(), ctx:
            lp = F.log_softmax(model.lm_head(h[j, P - 1:P + m]).float(), dim=-1)
        tgt = torch.tensor(a, device=device)
        am = lp.argmax(-1)
        out.append((bool((am[:m] == tgt).all()) and not bool(digit_led[am[m]]),
                    lp[:m].gather(-1, tgt[:, None]).sum().item(), _safe_tok(am[0])))
    return out


def verdict(g, num):
    """Early-exit ONLY once exact 5-digit needle appears cleanly followed by non-digit (never aborts on quotes)."""
    if re.search(rf'(?<!\d){num}\D', g):
        return True
    return None


def score(batch):
    """Batched greedy decoding up to `max_new_tokens` with safe early exit on confirmed match."""
    s1 = tf_check([(s['toks'][:-s['na']], s['toks'][-s['na']:]) for s in batch])
    gen = [[a0] for _, _, a0 in s1]
    res = [verdict(enc.decode(g), s['num']) for g, s in zip(gen, batch)]
    for _ in range(max_new_tokens - 1):
        live = [j for j, r in enumerate(res) if r is None]
        if not live:
            break
        seqs = [batch[j]['toks'][:-batch[j]['na']] + gen[j] for j in live]
        Ts = [len(q) for q in seqs]
        x = torch.full((len(live), (max(Ts) + 63) // 64 * 64), enc.eot_token, dtype=torch.long, device=device)
        for i, q in enumerate(seqs):
            x[i, :Ts[i]] = torch.tensor(q, device=device)
        last = torch.tensor(Ts, device=device) - 1
        with torch.no_grad(), ctx:
            h = hidden(model, x)
            nxt = model.lm_head(h[torch.arange(len(live), device=device), last]).float().argmax(-1).tolist()
        for i, j in enumerate(live):
            gen[j].append(_safe_tok(nxt[i]))
            res[j] = verdict(enc.decode(gen[j]), batch[j]['num'])
    out = []
    for s, (ok1, lp1, a0), g, r in zip(batch, s1, gen, res):
        text = enc.decode(g)
        ok_sub = True if r is True else match_substring(text, s['num'])
        ok_dir = match_direct(text, s['num'])
        out.append(dict(correct=bool(ok_sub), correct_direct=bool(ok_dir), correct_space=ok1,
                        logp=lp1, gen=text, n_gen=len(g),
                        first_tok=enc.decode([a0]), first_tok_ok=a0 == s['toks'][-s['na']]))
    return out


def greedy(toks, n_new=None):
    n_new = max_new_tokens if n_new is None else n_new
    seq = list(toks)
    for _ in range(n_new):
        T = len(seq)
        Lp = (T + 63) // 64 * 64
        x = torch.full((1, Lp), enc.eot_token, dtype=torch.long, device=device)
        x[0, :T] = torch.tensor(seq, device=device)
        with torch.no_grad(), ctx:
            nxt = _safe_tok(model.lm_head(hidden(model, x)[0, T - 1]).float().argmax())
        seq.append(nxt)
    return enc.decode(seq[len(toks):])


res = {'iter': it, 'model_args': args, 'cfg': dict(lengths=lengths, n_per_length=n_per_length, n_bins=n_bins,
       max_new_tokens=max_new_tokens, seed=seed, data_file=data_file), 'lengths': {}}
for L in [int(v) for v in lengths.split(',')]:
    rng = np.random.default_rng([seed, L])
    samples = [make_sample(L, i, rng) for i in range(n_per_length)]
    bs = max(1, batch_tokens // L)
    if torch.cuda.is_available() and device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    scored = []
    for k in range(0, len(samples), bs):
        scored += score(samples[k:k + bs])
    max_mem_gb = float(torch.cuda.max_memory_allocated(device) / 1e9) if (torch.cuda.is_available() and device.startswith('cuda')) else 0.0
    acc = np.mean([r['correct'] for r in scored])
    acc_dir = np.mean([r['correct_direct'] for r in scored])
    by_bin = [float(np.mean([r['correct'] for r, s in zip(scored, samples) if s['actual_bin'] == b]))
              if any(s['actual_bin'] == b for s in samples) else float('nan') for b in range(n_bins)]
    res['lengths'][L] = dict(acc=float(acc), acc_direct=float(acc_dir),
                             mean_logp=float(np.mean([r['logp'] for r in scored])),
                             first_tok_acc=float(np.mean([r['first_tok_ok'] for r in scored])),
                             acc_space=float(np.mean([r['correct_space'] for r in scored])),
                             mean_n_gen=float(np.mean([r['n_gen'] for r in scored])),
                             first_ws_rate=float(np.mean([r['first_tok'].strip() == '' for r in scored])),
                             max_mem_gb=round(max_mem_gb, 3),
                             acc_by_bin=by_bin, n=len(scored), eval_s=time.time() - t0,
                             samples=[dict(num=s['num'], bin=s['bin'], actual_bin=s['actual_bin'],
                                           depth=round(s['depth_tok'], 4), **r)
                                      for s, r in zip(samples, scored)])
    print(f'L={L}: acc {acc:.3f} (direct {acc_dir:.3f})  logp {res["lengths"][L]["mean_logp"]:.2f}  '
          f'tok/sample {res["lengths"][L]["mean_n_gen"]:.2f}  mem {max_mem_gb:.1f}GB  by bin '
          + ' '.join(f'{a:.2f}' for a in by_bin) + f'  ({time.time() - t0:.0f}s)', flush=True)

if gen_check > 0:
    L = min(int(v) for v in lengths.split(','))
    rng = np.random.default_rng([seed, L])
    samples = [make_sample(L, i, rng) for i in range(gen_check)]
    agree, gens = 0, []
    for s, r in zip(samples, res['lengths'][L]['samples'][:gen_check]):
        g = greedy(s['toks'][:-s['na']])
        hit = match_substring(g, s['num'])
        agree += hit == r['correct']
        gens.append(dict(num=s['num'], gen=g, gen_correct=hit, batch_correct=r['correct']))
    res['gen_check'] = dict(L=L, n=gen_check, agree=agree, samples=gens)
    print(f'gen_check L={L}: batched vs single greedy agree {agree}/{gen_check}; e.g. {gens[0]}', flush=True)

with open(os.path.join(out_dir, out_name), 'w') as f:
    json.dump(res, f, indent=1)
print('wrote', os.path.join(out_dir, out_name))
