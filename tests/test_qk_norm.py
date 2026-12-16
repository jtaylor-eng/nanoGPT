"""Unit and parity tests for per-head QK-Norm (`qk_norm` / `_qkn`, direction qk-norm-350m).
    python tests/test_qk_norm.py
Checks:
  (a) qk_norm=False is bit-identical to stieltjes_lm (no extra modules/params, exact forward/backward).
  (b) Q/K RMS = 1 at init, shorthand equivalence (qk_norm=True == attn_scale='qkn'/'as_qkn'),
      and QK-Norm is applied BEFORE RoPE and BEFORE adaptive scale (AS).
  (c) q_norm.weight / k_norm.weight receive nonzero finite gradients and weight_decay=0.0.
  (d) osc/rows.sh preserves all legacy rows bit-identically and parses all _qkn rows.
  (e) Eager vs fused/Triton parity in fp32 and bf16 across all 4 _qkn attention families (CUDA).
  (f) train.py RNG save/restore produces bit-identical batches across resumes and clean ckpt reload.
"""
import copy
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from model import GPT, GPTConfig, CausalSelfAttention, apply_rope, rope_base_inv_freq


def test_legacy_bit_identical():
    configs = [
        dict(attn_type='softmax', pos_emb='nape', nape_slope_type='exp'),
        dict(attn_type='stieltjes', stieltjes_q=3.0, stieltjes_window=2.0, stieltjes_impl='eager',
             pos_emb='nape', nape_slope_type='exp'),
        dict(attn_type='entmax', entmax_alpha=1.5, attn_scale='as', attn_scale_zero_init=0.05,
             stieltjes_impl='eager', pos_emb='nape', nape_slope_type='exp'),
    ]
    for kw in configs:
        torch.manual_seed(42)
        m_default = GPT(GPTConfig(n_layer=2, n_head=4, n_embd=64, block_size=32, vocab_size=128, bias=False, **kw))
        torch.manual_seed(42)
        m_false = GPT(GPTConfig(n_layer=2, n_head=4, n_embd=64, block_size=32, vocab_size=128, bias=False, qk_norm=False, **kw))
        assert list(m_default.state_dict().keys()) == list(m_false.state_dict().keys())
        for b in m_default.transformer.h:
            assert b.attn.qk_norm is False
            assert not hasattr(b.attn, 'q_norm') and not hasattr(b.attn, 'k_norm')
        idx = torch.randint(0, 128, (2, 16))
        tgt = torch.randint(0, 128, (2, 16))
        l1, loss1 = m_default(idx, tgt)
        l2, loss2 = m_false(idx, tgt)
        assert torch.equal(l1, l2) and torch.equal(loss1, loss2), f"mismatch on {kw}"
        loss1.backward(); loss2.backward()
        for (n1, p1), (n2, p2) in zip(m_default.named_parameters(), m_false.named_parameters()):
            assert n1 == n2 and torch.equal(p1.grad, p2.grad), f"grad mismatch on {n1}"
    print("OK  test_legacy_bit_identical")


def test_qk_rms_one_and_placement():
    # 1. Shorthand equivalence: qk_norm=True == attn_scale='qkn' / 'as_qkn'
    for base_scale, shorthand in [('none', 'qkn'), ('as', 'as_qkn')]:
        zi = 0.05 if base_scale == 'as' else 0.0
        torch.manual_seed(7)
        m1 = GPT(GPTConfig(n_layer=2, n_head=4, n_embd=64, block_size=32, vocab_size=128, bias=False,
                           pos_emb='nape', nape_slope_type='exp', attn_type='softmax',
                           attn_scale=base_scale, attn_scale_zero_init=zi, qk_norm=True))
        torch.manual_seed(7)
        m2 = GPT(GPTConfig(n_layer=2, n_head=4, n_embd=64, block_size=32, vocab_size=128, bias=False,
                           pos_emb='nape', nape_slope_type='exp', attn_type='softmax',
                           attn_scale=shorthand, attn_scale_zero_init=zi))
        assert list(m1.state_dict().keys()) == list(m2.state_dict().keys())
        idx = torch.randint(0, 128, (2, 20))
        o1, _ = m1(idx, return_all_logits=True)
        o2, _ = m2(idx, return_all_logits=True)
        assert torch.equal(o1, o2), f"shorthand mismatch for {shorthand}"

    # 2. Q/K RMS == 1.0 at init for normal/large input scales (and matches eps-regularized RMS at tiny scale)
    cfg = GPTConfig(n_layer=1, n_head=4, n_embd=128, block_size=32, bias=False,
                    pos_emb='nape', nape_slope_type='exp', attn_type='softmax', attn_scale='qkn')
    attn = CausalSelfAttention(cfg)
    attn.capture_qk = True
    for scale, tol in ((0.5, 5e-4), (1.0, 1e-4), (10.0, 1e-5)):
        x = torch.randn(2, 16, 128) * scale
        _ = attn(x)
        q, k = attn.last_qk
        q_rms = q.float().pow(2).mean(dim=-1).sqrt()
        k_rms = k.float().pow(2).mean(dim=-1).sqrt()
        assert (q_rms - 1.0).abs().max().item() < tol, f"q_rms={q_rms.min()}..{q_rms.max()} at scale={scale}"
        assert (k_rms - 1.0).abs().max().item() < tol, f"k_rms={k_rms.min()}..{k_rms.max()} at scale={scale}"

    # 3. Placement BEFORE AS scaling: non-trivial AS scales NoPE heads of Q above RMS=1 while ALiBi heads & K stay 1
    cfg_as = GPTConfig(n_layer=1, n_head=4, n_embd=128, block_size=32, bias=False,
                       pos_emb='nape', nape_slope_type='exp', attn_type='softmax',
                       attn_scale='as_qkn', attn_scale_zero_init=0.05)
    attn_as = CausalSelfAttention(cfg_as)
    attn_as.reset_scale_params()
    with torch.no_grad():
        attn_as.scale_beta.bias.fill_(1.0)
        attn_as.scale_gamma.bias.fill_(0.0)
    attn_as.capture_qk = True
    _ = attn_as(torch.randn(2, 16, 128))
    q, k = attn_as.last_qk
    q_alibi_rms = q[:, :2].float().pow(2).mean(dim=-1).sqrt()
    q_nope_rms = q[:, 2:].float().pow(2).mean(dim=-1).sqrt()
    k_rms = k.float().pow(2).mean(dim=-1).sqrt()
    assert (q_alibi_rms - 1.0).abs().max().item() < 1e-4
    assert (k_rms - 1.0).abs().max().item() < 1e-4
    assert q_nope_rms.min().item() > 2.0, f"expected AS scaling after QK-Norm, got min RMS {q_nope_rms.min()}"

    # 4. Placement BEFORE RoPE: non-uniform weight does NOT commute with RoPE rotation
    cfg_rope = GPTConfig(n_layer=1, n_head=4, n_embd=64, block_size=32, bias=False,
                         pos_emb='rope_r4', attn_type='softmax', attn_scale='qkn')
    attn_rope = CausalSelfAttention(cfg_rope)
    with torch.no_grad():
        attn_rope.q_norm.weight.copy_(torch.linspace(0.5, 2.0, 16))
        attn_rope.k_norm.weight.copy_(torch.linspace(2.0, 0.5, 16))
    attn_rope.capture_qk = True
    x = torch.randn(2, 12, 64)
    _ = attn_rope(x)
    q_got, k_got = attn_rope.last_qk
    q_raw, k_raw, _ = attn_rope.c_attn(x).split(64, dim=2)
    q_raw = q_raw.view(2, 12, 4, 16).transpose(1, 2)
    k_raw = k_raw.view(2, 12, 4, 16).transpose(1, 2)
    inv_freq = rope_base_inv_freq(16)
    freqs = torch.outer(torch.arange(12, dtype=torch.float32), inv_freq)
    cos, sin = freqs.cos().view(1, 1, 12, -1), freqs.sin().view(1, 1, 12, -1)
    q_before = apply_rope(attn_rope.q_norm(q_raw), cos, sin)
    q_after = attn_rope.q_norm(apply_rope(q_raw, cos, sin))
    assert (q_got - q_before).abs().max().item() < 1e-6
    assert (q_got - q_after).abs().max().item() > 1e-2
    print("OK  test_qk_rms_one_and_placement")


def test_grad_and_zero_weight_decay():
    for kw in [
        dict(attn_type='softmax', attn_scale='qkn'),
        dict(attn_type='stieltjes', stieltjes_q=3.0, stieltjes_window=2.0, stieltjes_impl='eager', attn_scale='qkn'),
        dict(attn_type='stieltjes', stieltjes_q=3.0, stieltjes_window=2.0, stieltjes_impl='eager',
             attn_scale='as_qkn', attn_scale_zero_init=0.05),
        dict(attn_type='entmax', entmax_alpha=1.5, stieltjes_impl='eager',
             attn_scale='as_qkn', attn_scale_zero_init=0.05),
    ]:
        torch.manual_seed(11)
        m = GPT(GPTConfig(n_layer=2, n_head=4, n_embd=64, block_size=32, vocab_size=128, bias=False,
                          pos_emb='nape', nape_slope_type='exp', **kw))
        opt = m.configure_optimizers(weight_decay=0.1, learning_rate=1e-3, betas=(0.9, 0.95), device_type='cpu')
        decay_ids = {id(p) for p in opt.param_groups[0]['params']}
        nodecay_ids = {id(p) for p in opt.param_groups[1]['params']}
        assert opt.param_groups[0]['weight_decay'] == 0.1
        assert opt.param_groups[1]['weight_decay'] == 0.0

        idx = torch.randint(0, 128, (2, 24))
        tgt = torch.randint(0, 128, (2, 24))
        _, loss = m(idx, tgt)
        loss.backward()
        qk_params = [(n, p) for n, p in m.named_parameters() if 'q_norm.weight' in n or 'k_norm.weight' in n]
        assert len(qk_params) == 4, f"expected 4 qk_norm weights (2 layers x Q/K), got {len(qk_params)}"
        for name, p in qk_params:
            assert p.dim() == 1 and p.shape == (16,)
            assert id(p) in nodecay_ids and id(p) not in decay_ids, f"{name} got weight decay!"
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert p.grad.norm().item() > 0.0, f"{name} has zero grad!"
    print("OK  test_grad_and_zero_weight_decay")


def test_rows_sh():
    cases = {
        # Legacy rows must be bit-identical
        'softmax_xs': '--attn_type=softmax --nape_slope_type=exp',
        'asentmax_zi_xs': '--attn_type=entmax --entmax_alpha=1.5 --attn_scale=as --attn_scale_zero_init=0.05 --nape_slope_type=exp',
        'wstieltjes_q3_d2_xs': '--attn_type=stieltjes --stieltjes_q=3.0 --stieltjes_window=2.0 --nape_slope_type=exp',
        'aswstieltjes_q3_d2_zi_xs': '--attn_type=stieltjes --stieltjes_q=3.0 --stieltjes_window=2.0 --attn_scale=as --attn_scale_zero_init=0.05 --nape_slope_type=exp',
        'softmax_rope_r12': '--attn_type=softmax --pos_emb=rope_r12',
        # New _qkn rows
        'softmax_xs_qkn': '--attn_type=softmax --attn_scale=qkn --nape_slope_type=exp',
        'wstieltjes_q3_d2_xs_qkn': '--attn_type=stieltjes --stieltjes_q=3.0 --stieltjes_window=2.0 --attn_scale=qkn --nape_slope_type=exp',
        'aswstieltjes_q3_d2_zi_xs_qkn': '--attn_type=stieltjes --stieltjes_q=3.0 --stieltjes_window=2.0 --attn_scale=as_qkn --attn_scale_zero_init=0.05 --nape_slope_type=exp',
        'asentmax_zi_xs_qkn': '--attn_type=entmax --entmax_alpha=1.5 --attn_scale=as_qkn --attn_scale_zero_init=0.05 --nape_slope_type=exp',
        'softmax_rope_r12_qkn': '--attn_type=softmax --attn_scale=qkn --pos_emb=rope_r12',
    }
    for row, expected in cases.items():
        r = subprocess.run(['bash', '-c', f'source "{REPO}/osc/rows.sh" && row_args "{row}"'],
                           capture_output=True, text=True, check=True)
        got = r.stdout.strip()
        assert got == expected, f"row_args({row}): got {got!r}, expected {expected!r}"
    # is_stieltjes check
    for row, exp_st in [('wstieltjes_q3_d2_xs_qkn', True), ('aswstieltjes_q3_d2_zi_xs_qkn', True),
                        ('softmax_xs_qkn', False), ('asentmax_zi_xs_qkn', False)]:
        r = subprocess.run(['bash', '-c', f'source "{REPO}/osc/rows.sh" && is_stieltjes "{row}"'])
        assert (r.returncode == 0) == exp_st, f"is_stieltjes({row}) wrong"
    # invalid row must fail
    r_bad = subprocess.run(['bash', '-c', f'source "{REPO}/osc/rows.sh" && row_args "bogus_xs_qkn"'],
                           capture_output=True, text=True)
    assert r_bad.returncode != 0
    print("OK  test_rows_sh")


def test_eager_triton_parity():
    if not torch.cuda.is_available():
        print("SKIP test_eager_triton_parity (no CUDA device in this shell)")
        return
    rows = {
        'softmax_xs_qkn': dict(attn_type='softmax', attn_scale='qkn'),
        'wstieltjes_q3_d2_xs_qkn': dict(attn_type='stieltjes', stieltjes_q=3.0, stieltjes_window=2.0,
                                        stieltjes_num_iter=15, attn_scale='qkn'),
        'aswstieltjes_q3_d2_zi_xs_qkn': dict(attn_type='stieltjes', stieltjes_q=3.0, stieltjes_window=2.0,
                                             stieltjes_num_iter=15, attn_scale='as_qkn', attn_scale_zero_init=0.05),
        'asentmax_zi_xs_qkn': dict(attn_type='entmax', entmax_alpha=1.5, attn_scale='as_qkn',
                                   attn_scale_zero_init=0.05),
    }
    torch.manual_seed(0)
    ok = True
    for dtype in (torch.float32, torch.bfloat16):
        for name, kw in rows.items():
            for T in (64, 300):
                cfg = GPTConfig(n_layer=1, n_head=8, n_embd=512, block_size=256, bias=False,
                                pos_emb='nape', nape_slope_type='exp', **kw)
                a = CausalSelfAttention(cfg).cuda()
                a.reset_scale_params()
                with torch.no_grad():
                    a.q_norm.weight.uniform_(0.7, 1.5)
                    a.k_norm.weight.uniform_(0.7, 1.5)
                    if a.attn_scale == 'as':
                        a.scale_beta.weight.normal_(0, 0.02)
                        a.scale_gamma.weight.normal_(0, 0.02)
                b = copy.deepcopy(a)
                b.collect_stats = True
                x = (torch.randn(2, T, 512, device='cuda') * 3).requires_grad_(True)
                x2 = x.detach().clone().requires_grad_(True)
                with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
                    ya = a(x)
                    yb = b(x2)
                g = torch.randn_like(ya)
                ya.backward(g)
                yb.backward(g)
                tol = 2e-3 if dtype == torch.float32 else 4e-2
                def rel(u, v):
                    return ((u.float() - v.float()).norm() / v.float().norm().clamp_min(1e-12)).item()
                eo = rel(ya, yb)
                eg = rel(a.c_attn.weight.grad, b.c_attn.weight.grad)
                eq = rel(a.q_norm.weight.grad, b.q_norm.weight.grad)
                ek = rel(a.k_norm.weight.grad, b.k_norm.weight.grad)
                ex = rel(x.grad, x2.grad)
                good = eo < tol and eg < tol * 5 and eq < tol * 5 and ek < tol * 5 and ex < tol * 5
                ok &= good
                print(f"{'OK ' if good else 'BAD'} {str(dtype)[6:]:8s} {name:28s} T={T:3d} "
                      f"out {eo:.1e} dW {eg:.1e} dqn {eq:.1e} dkn {ek:.1e} dx {ex:.1e}")
    assert ok, "Eager vs fused parity failed"
    print("OK  test_eager_triton_parity")


def test_resume_rng_and_ckpt_reload():
    cuda = torch.cuda.is_available()
    impl = 'triton' if cuda else 'eager'
    dev = 'cuda' if cuda else 'cpu'
    dt = 'bfloat16' if cuda else 'float32'
    variants = [
        ('wstieltjes_qkn', ['--attn_type=stieltjes', '--stieltjes_q=3.0', '--stieltjes_window=2.0',
                            '--stieltjes_num_iter=15', '--stieltjes_impl=' + impl,
                            '--pos_emb=nape', '--nape_slope_type=exp', '--attn_scale=qkn']),
        ('asentmax_qkn', ['--attn_type=entmax', '--entmax_alpha=1.5', '--stieltjes_impl=' + impl,
                          '--pos_emb=nape', '--nape_slope_type=exp',
                          '--attn_scale=as_qkn', '--attn_scale_zero_init=0.05']),
    ]
    with tempfile.TemporaryDirectory(prefix='qkn_resume_') as tmp:
        data = os.path.join(tmp, 'data')
        os.makedirs(data)
        rng = np.random.default_rng(0)
        rng.integers(0, 1000, 100_000, dtype=np.uint16).tofile(os.path.join(data, 'train.bin'))
        rng.integers(0, 1000, 10_000, dtype=np.uint16).tofile(os.path.join(data, 'val.bin'))
        for label, extra_args in variants:
            base = ['--data_root=' + data, '--n_layer=2', '--n_head=4', '--n_embd=64', '--block_size=32',
                    '--batch_size=4', '--gradient_accumulation_steps=2', '--lr_decay_iters=30',
                    '--warmup_iters=5', '--eval_interval=15', '--eval_iters=2', '--log_interval=10',
                    '--final_eval_iters=2', '--compile=False', '--device=' + dev, '--dtype=' + dt, *extra_args]
            def run(out, log, *more):
                r = subprocess.run([sys.executable, os.path.join(REPO, 'train.py'), *base,
                                    '--out_dir=' + out, '--batch_log=' + log, *more],
                                   cwd=tmp, capture_output=True, text=True)
                assert r.returncode in (0, 4), r.stdout[-2000:] + r.stderr[-3000:]
                return r.returncode, r.stdout

            A, B = os.path.join(tmp, label + '_A'), os.path.join(tmp, label + '_B')
            run(A, A + '.log', '--max_iters=30')
            rc1, _ = run(B, B + '1.log', '--max_iters=15')
            rc2, o2 = run(B, B + '2.log', '--max_iters=30', '--init_from=resume')
            assert (rc1, rc2) == (0, 0), (rc1, rc2)
            assert 'restored RNG state' in o2
            a = open(A + '.log').read().splitlines()
            b = open(B + '1.log').read().splitlines()[:-1] + open(B + '2.log').read().splitlines()
            assert a == b, f"{label}: batch mismatch ({len(a)} vs {len(b)})"
            fa = json.load(open(os.path.join(A, 'final.json')))
            fb = json.load(open(os.path.join(B, 'final.json')))
            assert abs(fa['val_loss'] - fb['val_loss']) < 0.02, (fa['val_loss'], fb['val_loss'])
            # Verify eval_lengths.py-style checkpoint reload
            ckpt = torch.load(os.path.join(B, 'ckpt.pt'), map_location='cpu', weights_only=False)
            m = GPT(GPTConfig(**ckpt['model_args']))
            sd = {k.removeprefix('_orig_mod.'): v for k, v in ckpt['model'].items()}
            m.load_state_dict(sd)
            assert all(blk.attn.qk_norm for blk in m.transformer.h)
            print(f"OK  test_resume_rng_and_ckpt_reload[{label}] batches={len(a)} "
                  f"valA={fa['val_loss']:.4f} valB={fb['val_loss']:.4f}")


if __name__ == '__main__':
    test_legacy_bit_identical()
    test_qk_rms_one_and_placement()
    test_grad_and_zero_weight_decay()
    test_rows_sh()
    test_eager_triton_parity()
    test_resume_rng_and_ckpt_reload()
    print("ALL OK")
