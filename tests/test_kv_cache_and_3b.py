"""Verify KV-cache incremental decoding parity against full prefill + HEAD_DIM=128 3B shape parity."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import GPTConfig, GPT

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Testing KV cache + HEAD_DIM=128 on {device}")

ROWS = [
    ("softmax_xs",                  dict(attn_type='softmax',   pos_emb='nape', nape_slope_type='exp')),
    ("softmax_xs_qkn",              dict(attn_type='softmax',   pos_emb='nape', nape_slope_type='exp', attn_scale='qkn')),
    ("ssmax_xs",                    dict(attn_type='softmax',   pos_emb='nape', nape_slope_type='exp', attn_scale='ssmax')),
    ("adatemp_xs",                  dict(attn_type='softmax',   pos_emb='nape', nape_slope_type='exp', attn_scale='adatemp')),
    ("asentmax_zi_xs",              dict(attn_type='entmax',    pos_emb='nape', nape_slope_type='exp', entmax_alpha=1.5, attn_scale='as', attn_scale_zero_init=0.05)),
    ("wstieltjes_q3_d2_xs",         dict(attn_type='stieltjes', pos_emb='nape', nape_slope_type='exp', stieltjes_q=3.0, stieltjes_window=2.0, stieltjes_num_iter=15)),
    ("wstieltjes_q3_d2_xs_qkn",     dict(attn_type='stieltjes', pos_emb='nape', nape_slope_type='exp', stieltjes_q=3.0, stieltjes_window=2.0, stieltjes_num_iter=15, attn_scale='qkn')),
    ("aswstieltjes_q3_d2_zi_xs_qkn",dict(attn_type='stieltjes', pos_emb='nape', nape_slope_type='exp', stieltjes_q=3.0, stieltjes_window=2.0, stieltjes_num_iter=15, attn_scale='as_qkn', attn_scale_zero_init=0.05)),
    ("wstieltjes_rope_r2",          dict(attn_type='stieltjes', pos_emb='rope_r2', stieltjes_q=3.0, stieltjes_window=2.0, stieltjes_num_iter=15)),
]

for name, kw in ROWS:
    torch.manual_seed(0)
    cfg = GPTConfig(block_size=128, vocab_size=256, n_layer=2, n_head=4, n_embd=128, dropout=0.0, bias=False, **kw)
    m = GPT(cfg).to(device).eval()
    # Non-zero AS projections so AS scaling actually varies with position & content
    for b in m.transformer.h:
        if hasattr(b.attn, 'scale_beta'):
            with torch.no_grad():
                b.attn.scale_beta.weight.normal_(0, 0.1)
                b.attn.scale_gamma.weight.normal_(0, 0.1)
    idx = torch.randint(0, 256, (1, 77), device=device)  # non-multiple of 64
    with torch.no_grad():
        logits_kv, kvs = m.forward_kv(idx)
        seq = idx
        max_diff = 0.0
        for step in range(5):
            logits_ref, _ = m(seq)
            diff = (logits_kv.float() - logits_ref.float()).abs().max().item()
            max_diff = max(max_diff, diff)
            nxt = logits_kv[:, -1, :].argmax(-1, keepdim=True)
            assert int(nxt.item()) == int(logits_ref[:, -1, :].argmax(-1).item()), f"{name} step {step} token mismatch"
            seq = torch.cat([seq, nxt], dim=1)
            logits_kv, kvs = m.forward_kv(nxt, past_kvs=kvs)
    tol = 2e-4 if kw['attn_type'] != 'entmax' else 5e-3
    assert max_diff < tol, f"{name} fp32 KV diff {max_diff} >= {tol}"
    print(f"OK  kv_parity  {name:30s} max_logit_diff={max_diff:.2e}")

# Verify HEAD_DIM=128 (3B config shape) forward + backward on Triton Stieltjes + AdaSplash
if device == 'cuda':
    for name, kw in [
        ("3b_head128_wstieltjes_qkn", dict(attn_type='stieltjes', pos_emb='nape', nape_slope_type='exp', stieltjes_q=3.0, stieltjes_window=2.0, stieltjes_num_iter=15, attn_scale='qkn')),
        ("3b_head128_aswstieltjes_qkn", dict(attn_type='stieltjes', pos_emb='nape', nape_slope_type='exp', stieltjes_q=3.0, stieltjes_window=2.0, stieltjes_num_iter=15, attn_scale='as_qkn', attn_scale_zero_init=0.05)),
        ("3b_head128_asentmax_qkn", dict(attn_type='entmax', pos_emb='nape', nape_slope_type='exp', entmax_alpha=1.5, attn_scale='as_qkn', attn_scale_zero_init=0.05)),
    ]:
        torch.manual_seed(0)
        cfg = GPTConfig(block_size=256, vocab_size=256, n_layer=1, n_head=4, n_embd=512, dropout=0.0, bias=False, **kw)  # head_dim=128
        m = GPT(cfg).to(device)
        x = torch.randint(0, 256, (2, 128), device=device)
        y = torch.randint(0, 256, (2, 128), device=device)
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            _, loss = m(x, y)
        loss.backward()
        assert torch.isfinite(loss), f"{name} non-finite loss"
        print(f"OK  head128    {name:30s} loss={loss.item():.4f}")

print("ALL_KV_AND_3B_TESTS_OK")
