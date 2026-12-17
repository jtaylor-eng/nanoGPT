r"""
Official RULER S-NIAH-1 (synthetic noise haystack) & S-NIAH-2 (Paul Graham essay haystack) evaluator
with fast KV-cached greedy decoding on nanoGPT checkpoints.

Matches NVIDIA/RULER `scripts/data/synthetic/niah.py` + `constants.py` verbatim:
- Upfront task preamble:
    "A special magic number is hidden within the following text. Make sure to memorize it. I will quiz you about the number afterwards.\n"
- Needle (7-digit number, unique {adj}-{noun} key):
    "One of the special magic numbers for {key} is: {value}."
- Haystack:
    - s_niah_1 (noise): "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again." repeated
    - s_niah_2 (essay): PaulGrahamEssays.json (whitespace-normalized, sentence-split, no 72-char wraps)
- Query + answer prefix:
    "\nWhat is the special magic number for {key} mentioned in the provided text? The special magic number for {key} mentioned in the provided text is"
- Scoring: greedy decode up to `max_new_tokens` (default 32), RULER substring match `value in text` (word-boundary),
  plus `first_tok_acc`, `acc_by_bin`, `max_mem_gb`, and KV-cache vs full-prefill `gen_check`.

Usage:
    python eval_ruler.py --out_dir=<run> --tasks=s_niah_1,s_niah_2 --essay_json=<PaulGrahamEssays.json> \
        [--lengths=2048,4096,8192,16384] [--n_per_length=100] [--out_name=ruler_sniah.json]
"""
import os, sys, json, time, re
import numpy as np
import torch
import torch.nn.functional as F
import tiktoken
from eval_downstream import load_model

out_dir = 'out'
tasks = 's_niah_1,s_niah_2'
essay_json = ''
lengths = '2048,4096,8192,16384'
n_per_length = 100
n_bins = 10
seed = 42
max_new_tokens = 32
gen_check = 10
out_name = 'ruler_sniah.json'
device = 'cuda'

for arg in sys.argv[1:]:
    k, v = arg.lstrip('-').split('=', 1)
    g = globals()[k]
    globals()[k] = type(g)(v) if not isinstance(g, str) else v

enc = tiktoken.get_encoding('gpt2')
model, args, it = load_model(out_dir, device)
# Ensure O(T) streaming softmax+NAPE is active for long prefills (>8k) to keep VRAM low on softmax
for b in model.transformer.h:
    b.attn.softmax_streaming_threshold = 4096
ctx = torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16) if device.startswith('cuda') else torch.amp.autocast(device_type='cpu', enabled=False)

NOISE_SENT = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
PREAMBLE = "A special magic number is hidden within the following text. Make sure to memorize it. I will quiz you about the number afterwards.\n"

ADJS = [
    "silent", "bright", "calm", "swift", "amber", "silver", "golden", "hollow", "gentle", "steady",
    "velvet", "scarlet", "crimson", "cobalt", "ivory", "shadow", "crystal", "coastal", "northern", "winter",
    "autumn", "ancient", "modern", "narrow", "hidden", "distant", "hollow", "vivid", "subtle", "rugged",
    "serene", "brisk", "warm", "frosty", "lunar", "solar", "meadow", "granite", "rustic", "emerald",
]
NOUNS = [
    "river", "mountain", "harbor", "lantern", "compass", "forest", "valley", "bridge", "meadow", "canyon",
    "island", "glacier", "orchard", "beacon", "temple", "garden", "summit", "prairie", "stream", "cavern",
    "ridge", "cedar", "maple", "willow", "falcon", "sparrow", "dolphin", "panther", "quartz", "basalt",
    "anchor", "vessel", "scroll", "mirror", "prism", "cipher", "ribbon", "ticket", "pocket", "window",
]
KEYS = sorted({f"{a}-{n}" for a in ADJS for n in NOUNS})


def load_essay_sentences(path):
    with open(path, encoding='utf-8') as f:
        text = json.load(f)['text']
    text = re.sub(r'\s+', ' ', text).strip()
    sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 20]
    return sents


essay_sents = load_essay_sentences(essay_json) if essay_json else []
essay_sent_toks = [enc.encode_ordinary(s + ' ') for s in essay_sents] if essay_sents else []
noise_tok = enc.encode_ordinary(NOISE_SENT + '\n')


def make_sample(task, L, i, rng):
    key = KEYS[int(rng.integers(0, len(KEYS)))]
    val = str(int(rng.integers(1000000, 10000000)))  # 7-digit RULER number
    b = i % n_bins
    depth = (b + rng.random()) / n_bins
    preamble_toks = enc.encode_ordinary(PREAMBLE)
    needle_str = f"One of the special magic numbers for {key} is: {val}."
    sep = '\n' if task == 's_niah_1' else ' '
    needle_toks = enc.encode_ordinary(needle_str + sep)
    query_str = (
        f"\nWhat is the special magic number for {key} mentioned in the provided text?"
        f" The special magic number for {key} mentioned in the provided text is"
    )
    query_toks = enc.encode_ordinary(query_str)
    budget = L - max_new_tokens - len(preamble_toks) - len(needle_toks) - len(query_toks)
    assert budget > 64, f"L={L} too small for RULER prompt"

    if task == 's_niah_1':
        n_rep = max(1, budget // len(noise_tok))
        ins = int(round(depth * n_rep))
        ctx_toks = noise_tok * ins + needle_toks + noise_tok * (n_rep - ins)
        depth_tok = (ins * len(noise_tok)) / max(1, n_rep * len(noise_tok))
    elif task == 's_niah_2':
        assert essay_sent_toks, "s_niah_2 requires --essay_json=<PaulGrahamEssays.json>"
        start_s = int(rng.integers(0, len(essay_sent_toks)))
        sents_tok, total = [], 0
        idx_s = start_s
        while total < budget:
            st = essay_sent_toks[idx_s % len(essay_sent_toks)]
            if total + len(st) > budget and sents_tok:
                break
            sents_tok.append(st)
            total += len(st)
            idx_s += 1
        ins = int(round(depth * len(sents_tok)))
        before = [t for st in sents_tok[:ins] for t in st]
        after = [t for st in sents_tok[ins:] for t in st]
        ctx_toks = before + needle_toks + after
        depth_tok = len(before) / max(1, len(before) + len(after))
    else:
        raise ValueError(f"unknown task {task!r}")

    prompt_toks = preamble_toks + ctx_toks + query_toks
    ans_toks = enc.encode_ordinary(' ' + val)
    actual_bin = min(int(depth_tok * n_bins), n_bins - 1)
    return dict(key=key, val=val, bin=b, actual_bin=actual_bin, depth=depth, depth_tok=depth_tok,
                prompt=prompt_toks, ans_first=ans_toks[0])


def match_val(text, val):
    return bool(re.search(rf'(?<!\d){val}(?!\d)', text))


@torch.no_grad()
def greedy_kv(prompt_toks, n_new):
    x = torch.tensor([prompt_toks], dtype=torch.long, device=device)
    with ctx:
        logits, kvs = model.forward_kv(x, past_kvs=None)
    tok = int(logits[0, -1, :].argmax(-1).item())
    gen = [tok]
    for _ in range(n_new - 1):
        # Stop early once a clean 7-digit match is followed by a non-digit
        if len(gen) >= 4:
            gtxt = enc.decode([min(t, enc.n_vocab - 1) for t in gen])
            if re.search(r'(?<!\d)\d{7}\D', gtxt):
                break
        xt = torch.tensor([[tok]], dtype=torch.long, device=device)
        with ctx:
            logits, kvs = model.forward_kv(xt, past_kvs=kvs)
        tok = int(logits[0, -1, :].argmax(-1).item())
        gen.append(tok)
    del kvs
    return gen


@torch.no_grad()
def greedy_full_prefill(prompt_toks, n_new):
    seq = list(prompt_toks)
    gen = []
    for _ in range(n_new):
        x = torch.tensor([seq], dtype=torch.long, device=device)
        with ctx:
            logits, _ = model(x)
        tok = int(logits[0, -1, :].argmax(-1).item())
        gen.append(tok)
        seq.append(tok)
        if len(gen) >= 4:
            gtxt = enc.decode([min(t, enc.n_vocab - 1) for t in gen])
            if re.search(r'(?<!\d)\d{7}\D', gtxt):
                break
    return gen


res = {
    'iter': it, 'model_args': args, 'tasks': {},
    'eval_cfg': dict(tasks=tasks, lengths=lengths, n_per_length=n_per_length, n_bins=n_bins,
                     seed=seed, max_new_tokens=max_new_tokens, essay_json=essay_json),
}

for task in [t.strip() for t in tasks.split(',') if t.strip()]:
    res['tasks'][task] = {}
    for L in [int(x) for x in lengths.split(',')]:
        rng = np.random.default_rng(seed + L + (0 if task == 's_niah_1' else 100000))
        samples = [make_sample(task, L, i, rng) for i in range(n_per_length)]
        if device.startswith('cuda'):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        hits, ftok, gens = [], [], []
        by_bin = [[] for _ in range(n_bins)]
        for s in samples:
            g = greedy_kv(s['prompt'], max_new_tokens)
            gtxt = enc.decode([min(t, enc.n_vocab - 1) for t in g])
            ok = match_val(gtxt, s['val'])
            hits.append(ok)
            # RULER prompt ends in "... is" and needle has "is: {val}.", so models emit ": {val}" or " {val}"
            m_dig = re.search(r'\d+', gtxt)
            ftok.append(bool(m_dig and s['val'].startswith(m_dig.group(0)[:2])))
            by_bin[s['actual_bin']].append(ok)
            gens.append((s['val'], s['actual_bin'], ok, gtxt))
        dt = time.time() - t0
        mem_gb = (torch.cuda.max_memory_allocated() / 2**30) if device.startswith('cuda') else 0.0

        # KV-cache vs full-prefill verification on first `gen_check` samples at shortest length
        gchk = None
        if gen_check > 0 and L == int(lengths.split(',')[0]):
            nc = min(gen_check, len(samples))
            agree = 0
            for j in range(nc):
                g_kv = greedy_kv(samples[j]['prompt'], min(8, max_new_tokens))
                g_ref = greedy_full_prefill(samples[j]['prompt'], min(8, max_new_tokens))
                agree += int(g_kv == g_ref)
            gchk = dict(n=nc, agree=agree)

        acc = float(np.mean(hits))
        ft = float(np.mean(ftok))
        int_hits = [h for s, h in zip(samples, hits) if 1 <= s['actual_bin'] <= n_bins - 2]
        acc_int = float(np.mean(int_hits)) if int_hits else 0.0
        bin_acc = [float(np.mean(b)) if b else 0.0 for b in by_bin]
        sample_misses = [dict(val=v, bin=b, gen=gt[:80]) for v, b, ok, gt in gens if not ok][:5]
        res['tasks'][task][str(L)] = dict(
            n=len(samples), acc=acc, acc_interior=acc_int, first_tok_acc=ft,
            acc_by_bin=bin_acc, eval_s=dt, max_mem_gb=mem_gb, gen_check=gchk,
            sample_misses=sample_misses,
        )
        gchk_s = f" gen_check={gchk['agree']}/{gchk['n']}" if gchk else ""
        print(f"{task} L={L:5d}: acc={acc*100:5.1f}% (int={acc_int*100:5.1f}%, 1st={ft*100:5.1f}%) "
              f"{dt:5.1f}s {mem_gb:.2f}GB{gchk_s}", flush=True)

out_path = os.path.join(out_dir, out_name)
with open(out_path, 'w') as f:
    json.dump(res, f, indent=1)
print('wrote', out_path)
