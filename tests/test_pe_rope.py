"""Unit tests for RoPE, LeRoPE, NoPE head ratios, rows.sh, ABF override, and resume RNG.
    python tests/test_pe_rope.py   (runs CUDA fused/compile checks when CUDA is available)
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

from model import GPT, GPTConfig, apply_rope, rope_base_inv_freq  # noqa: E402


def test_rope_relative_invariance():
    torch.manual_seed(0)
    D = 64
    T = 128
    inv_freq = rope_base_inv_freq(D, 10000.0)
    freqs = torch.outer(torch.arange(T, dtype=torch.float32), inv_freq)
    cos = freqs.cos().view(1, 1, T, -1)
    sin = freqs.sin().view(1, 1, T, -1)

    q_vec = torch.randn(1, 1, 1, D)
    k_vec = torch.randn(1, 1, 1, D)
    q = apply_rope(q_vec.expand(1, 1, T, D), cos, sin)
    k = apply_rope(k_vec.expand(1, 1, T, D), cos, sin)

    # Norm preservation
    assert torch.allclose(q.norm(dim=-1), q_vec.norm(dim=-1).expand(1, 1, T), atol=1e-5)

    # Dot product <R_i q, R_j k> depends only on (i - j)
    dots = (q[0, 0] @ k[0, 0].T)
    for delta in (0, 1, 7, 31, 63, -5, -40):
        vals = []
        for i in range(T):
            j = i - delta
            if 0 <= j < T:
                vals.append(dots[i, j].item())
        spread = max(vals) - min(vals)
        assert spread < 1e-4, f"delta={delta} spread={spread}"
    print("OK  rope_relative_invariance")


def test_lerope_zero_matches_rope():
    torch.manual_seed(1)
    idx = torch.randint(0, 256, (2, 32))
    targets = torch.randint(0, 256, (2, 32))
    for attn_kw in (
        dict(attn_type='softmax'),
        dict(attn_type='stieltjes', stieltjes_q=3.0, stieltjes_window=2.0, stieltjes_impl='eager'),
        dict(attn_type='entmax', entmax_alpha=1.5, attn_scale='as', attn_scale_zero_init=0.05, stieltjes_impl='eager'),
    ):
        for r in (12, 6, 3):
            torch.manual_seed(42)
            m_rope = GPT(GPTConfig(
                vocab_size=256, block_size=64, n_layer=2, n_head=12, n_embd=192,
                bias=False, pos_emb=f'rope_r{r}', **attn_kw
            ))
            torch.manual_seed(42)
            m_lerope = GPT(GPTConfig(
                vocab_size=256, block_size=64, n_layer=2, n_head=12, n_embd=192,
                bias=False, pos_emb=f'lerope_r{r}', **attn_kw
            ))
            assert torch.equal(m_lerope.lerope_alpha, torch.zeros_like(m_lerope.lerope_alpha))
            # copy weights identically (lerope init doesn't consume extra RNG, verify anyway)
            sd_r = m_rope.state_dict()
            sd_l = m_lerope.state_dict()
            for k, v in sd_r.items():
                assert torch.equal(sd_l[k], v), f"init mismatch on {k}"
            logits_r, loss_r = m_rope(idx, targets)
            logits_l, loss_l = m_lerope(idx, targets)
            assert torch.equal(logits_r, logits_l), f"logits mismatch for {attn_kw} r={r}"
            assert torch.equal(loss_r, loss_l), f"loss mismatch for {attn_kw} r={r}"
    print("OK  lerope_zero_matches_rope")


def test_lerope_grad_and_no_weight_decay():
    torch.manual_seed(2)
    idx = torch.randint(0, 256, (2, 32))
    targets = torch.randint(0, 256, (2, 32))
    for attn_kw in (
        dict(attn_type='softmax'),
        dict(attn_type='stieltjes', stieltjes_q=3.0, stieltjes_window=2.0, stieltjes_impl='eager'),
        dict(attn_type='entmax', entmax_alpha=1.5, attn_scale='as', attn_scale_zero_init=0.05, stieltjes_impl='eager'),
    ):
        m = GPT(GPTConfig(
            vocab_size=256, block_size=64, n_layer=2, n_head=12, n_embd=192,
            bias=False, pos_emb='lerope_r6', **attn_kw
        ))
        assert 'wpe' not in m.transformer
        assert m.lerope_alpha.shape == (192 // 12 // 2,)
        opt = m.configure_optimizers(weight_decay=0.1, learning_rate=1e-3, betas=(0.9, 0.95), device_type='cpu')
        decay_ids = {id(p) for p in opt.param_groups[0]['params']}
        nodecay_ids = {id(p) for p in opt.param_groups[1]['params']}
        assert id(m.lerope_alpha) not in decay_ids
        assert id(m.lerope_alpha) in nodecay_ids
        assert opt.param_groups[1]['weight_decay'] == 0.0

        _, loss = m(idx, targets)
        loss.backward()
        g = m.lerope_alpha.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum().item() > 0, f"bad lerope_alpha grad for {attn_kw}"
    print("OK  lerope_grad_and_no_weight_decay")


def test_head_slices_and_n_scaled():
    torch.manual_seed(3)
    idx = torch.randint(0, 256, (1, 16))
    for mode in ('rope', 'lerope'):
        for r, expected_scaled in ((12, 12), (6, 6), (3, 9)):
            cfg_short = GPTConfig(
                vocab_size=256, block_size=32, n_layer=1, n_head=12, n_embd=192,
                bias=False, pos_emb=f'{mode}_r{r}', attn_type='entmax', attn_scale='as',
                attn_scale_zero_init=0.05, stieltjes_impl='eager',
            )
            cfg_explicit = GPTConfig(
                vocab_size=256, block_size=32, n_layer=1, n_head=12, n_embd=192,
                bias=False, pos_emb=mode, pe_n_heads=r, attn_type='entmax', attn_scale='as',
                attn_scale_zero_init=0.05, stieltjes_impl='eager',
            )
            torch.manual_seed(10)
            m1 = GPT(cfg_short)
            torch.manual_seed(10)
            m2 = GPT(cfg_explicit)
            a1, a2 = m1.transformer.h[0].attn, m2.transformer.h[0].attn
            assert a1.pe_n_heads == r and a2.pe_n_heads == r
            assert a1.n_scaled == expected_scaled and a2.n_scaled == expected_scaled
            assert not hasattr(a1, 'nape_slopes')
            l1, _ = m1(idx, return_all_logits=True)
            l2, _ = m2(idx, return_all_logits=True)
            assert torch.equal(l1, l2)

            # Verify exact head slices rotated vs unrotated (NoPE) on plain softmax (no AS)
            m_plain = GPT(GPTConfig(
                vocab_size=256, block_size=32, n_layer=1, n_head=12, n_embd=192,
                bias=False, pos_emb=f'{mode}_r{r}', attn_type='softmax',
            ))
            attn = m_plain.transformer.h[0].attn
            attn.capture_qk = True
            with torch.no_grad():
                m_plain(idx)
                q_cap, k_cap = attn.last_qk
                x_ln = m_plain.transformer.h[0].ln_1(m_plain.transformer.wte(idx))
                q_raw, k_raw, _ = attn.c_attn(x_ln).split(192, dim=2)
                q_raw = q_raw.view(1, 16, 12, 16).transpose(1, 2)
                k_raw = k_raw.view(1, 16, 12, 16).transpose(1, 2)
            # Heads r..11 must be unrotated (bit-identical to raw projections)
            if r < 12:
                assert torch.equal(q_cap[:, r:], q_raw[:, r:]), f"NoPE q heads modified for {mode}_r{r}"
                assert torch.equal(k_cap[:, r:], k_raw[:, r:]), f"NoPE k heads modified for {mode}_r{r}"
            # Heads 0..r-1 at pos > 0 must be rotated (differ from raw projections)
            assert not torch.allclose(q_cap[:, :r, 1:], q_raw[:, :r, 1:]), f"PE q heads not rotated for {mode}_r{r}"
            assert not torch.allclose(k_cap[:, :r, 1:], k_raw[:, :r, 1:]), f"PE k heads not rotated for {mode}_r{r}"
            # At pos 0, angle is 0 -> exact match
            assert torch.allclose(q_cap[:, :r, 0], q_raw[:, :r, 0], atol=1e-6)
    print("OK  head_slices_and_n_scaled")


def test_rows_sh_and_nape_parity():
    def call_row(name):
        r = subprocess.run(
            ['bash', '-c', f'source {REPO}/osc/rows.sh && row_args "{name}"'],
            capture_output=True, text=True, check=True,
        )
        return r.stdout.strip()

    expected = {
        'softmax_xs': '--attn_type=softmax --nape_slope_type=exp',
        'asentmax_zi_xs': '--attn_type=entmax --entmax_alpha=1.5 --attn_scale=as --attn_scale_zero_init=0.05 --nape_slope_type=exp',
        'wstieltjes_q3_d2_xs': '--attn_type=stieltjes --stieltjes_q=3.0 --stieltjes_window=2.0 --nape_slope_type=exp',
        'softmax_rope_r12': '--attn_type=softmax --pos_emb=rope_r12',
        'wstieltjes_q3_d2_lerope_r6': '--attn_type=stieltjes --stieltjes_q=3.0 --stieltjes_window=2.0 --pos_emb=lerope_r6',
        'asentmax_zi_rope_r3': '--attn_type=entmax --entmax_alpha=1.5 --attn_scale=as --attn_scale_zero_init=0.05 --pos_emb=rope_r3',
        'asentmax_zi_lerope_r12': '--attn_type=entmax --entmax_alpha=1.5 --attn_scale=as --attn_scale_zero_init=0.05 --pos_emb=lerope_r12',
    }
    for row, exp in expected.items():
        got = call_row(row)
        assert got == exp, f"{row}: expected {exp!r}, got {got!r}"

    # Verify NAPE model still builds exact exp slopes and n_scaled == n_head // 2
    m = GPT(GPTConfig(
        vocab_size=256, block_size=32, n_layer=1, n_head=12, n_embd=192,
        bias=False, pos_emb='nape', nape_slope_type='exp',
        attn_type='entmax', attn_scale='as', attn_scale_zero_init=0.05, stieltjes_impl='eager',
    ))
    a = m.transformer.h[0].attn
    assert a.pe_n_heads == 6 and a.n_scaled == 6
    h = torch.arange(1, 7, dtype=torch.float32)
    ref_slopes = torch.cat((torch.exp2(-8.0 * h / 6), torch.zeros(6)))
    assert torch.equal(a.nape_slopes, ref_slopes)
    print("OK  rows_sh_and_nape_parity")


def test_abf_override():
    torch.manual_seed(5)
    idx = torch.randint(0, 256, (1, 64))
    for mode in ('rope_r12', 'lerope_r6'):
        m1 = GPT(GPTConfig(
            vocab_size=256, block_size=32, n_layer=1, n_head=12, n_embd=192,
            bias=False, pos_emb=mode, rope_base=10000.0, attn_type='softmax',
        ))
        if hasattr(m1, 'lerope_alpha'):
            with torch.no_grad():
                m1.lerope_alpha.copy_(torch.linspace(-0.5, 0.5, 8))
        sd = m1.state_dict()
        # Load same state dict into model with rope_base=500000.0 (ABF)
        m2 = GPT(GPTConfig(
            vocab_size=256, block_size=32, n_layer=1, n_head=12, n_embd=192,
            bias=False, pos_emb=mode, rope_base=500000.0, attn_type='softmax',
        ))
        m2.load_state_dict(sd)
        expected_base = rope_base_inv_freq(16, 500000.0)
        assert torch.allclose(m2.rope_base_inv_freq, expected_base)
        if hasattr(m2, 'lerope_alpha'):
            assert torch.equal(m2.lerope_alpha, m1.lerope_alpha)
        with torch.no_grad():
            l1, _ = m1(idx, return_all_logits=True)
            l2, _ = m2(idx, return_all_logits=True)
        assert torch.isfinite(l2).all()
        assert not torch.allclose(l1, l2), f"ABF override had no effect on {mode}"
    print("OK  abf_override")


def test_resume_rng_lerope():
    tmp = tempfile.mkdtemp(prefix='pe_resume_rng_')
    data = os.path.join(tmp, 'data')
    os.makedirs(data)
    rng = np.random.default_rng(0)
    rng.integers(0, 50000, 200_000, dtype=np.uint16).tofile(os.path.join(data, 'train.bin'))
    rng.integers(0, 50000, 20_000, dtype=np.uint16).tofile(os.path.join(data, 'val.bin'))
    cuda = torch.cuda.is_available()
    base = [
        '--data_root=' + data, '--n_layer=2', '--n_head=4', '--n_embd=64', '--block_size=64',
        '--batch_size=4', '--gradient_accumulation_steps=2', '--lr_decay_iters=60', '--warmup_iters=5',
        '--eval_interval=20', '--eval_iters=2', '--log_interval=10', '--final_eval_iters=2',
        '--compile=False', '--pos_emb=lerope_r2', '--attn_type=softmax',
        '--device=' + ('cuda' if cuda else 'cpu'), '--dtype=' + ('bfloat16' if cuda else 'float32'),
    ]

    def run(out, log, *extra):
        r = subprocess.run(
            [sys.executable, os.path.join(REPO, 'train.py'), *base, '--out_dir=' + out, '--batch_log=' + log, *extra],
            cwd=tmp, capture_output=True, text=True,
        )
        assert r.returncode in (0, 4), r.stdout[-2000:] + r.stderr[-3000:]
        return r.returncode, r.stdout

    A, B = os.path.join(tmp, 'A'), os.path.join(tmp, 'B')
    run(A, A + '.log', '--max_iters=60')
    rc1, _ = run(B, B + '1.log', '--max_iters=30')
    rc2, o2 = run(B, B + '2.log', '--max_iters=60', '--init_from=resume')
    assert (rc1, rc2) == (0, 0), (rc1, rc2)
    assert 'restored RNG state' in o2
    a = open(A + '.log').read().splitlines()
    b = open(B + '1.log').read().splitlines()[:-1] + open(B + '2.log').read().splitlines()
    assert a == b, f"batch mismatch: {len(a)} vs {len(b)}"
    ckpt_a = torch.load(os.path.join(A, 'ckpt.pt'), map_location='cpu', weights_only=False)
    ckpt_b = torch.load(os.path.join(B, 'ckpt.pt'), map_location='cpu', weights_only=False)
    assert ckpt_b['model_args']['pos_emb'] == 'lerope_r2'
    assert 'lerope_alpha' in ckpt_b['model']
    assert torch.allclose(ckpt_a['model']['lerope_alpha'], ckpt_b['model']['lerope_alpha'], atol=1e-4)
    fa = json.load(open(os.path.join(A, 'final.json')))
    fb = json.load(open(os.path.join(B, 'final.json')))
    assert abs(fa['val_loss'] - fb['val_loss']) < 0.02, (fa['val_loss'], fb['val_loss'])
    print(f"OK  resume_rng_lerope (batches={len(a)}, val A={fa['val_loss']:.4f} B={fb['val_loss']:.4f})")


def test_cuda_fused_vs_eager_and_compile():
    if not torch.cuda.is_available():
        print("SKIP cuda_fused_vs_eager_and_compile (no CUDA)")
        return
    torch.manual_seed(7)
    idx = torch.randint(0, 512, (2, 128), device='cuda')
    targets = torch.randint(0, 512, (2, 128), device='cuda')
    configs = [
        ('softmax_rope_r12', dict(attn_type='softmax', pos_emb='rope_r12')),
        ('wstieltjes_q3_d2_lerope_r6', dict(attn_type='stieltjes', stieltjes_q=3.0, stieltjes_window=2.0, stieltjes_num_iter=15, pos_emb='lerope_r6')),
        ('asentmax_zi_rope_r3', dict(attn_type='entmax', entmax_alpha=1.5, attn_scale='as', attn_scale_zero_init=0.05, pos_emb='rope_r3')),
        ('asentmax_zi_lerope_r12', dict(attn_type='entmax', entmax_alpha=1.5, attn_scale='as', attn_scale_zero_init=0.05, pos_emb='lerope_r12')),
    ]
    for name, kw in configs:
        cfg = GPTConfig(vocab_size=512, block_size=128, n_layer=2, n_head=12, n_embd=384, bias=False, **kw)
        m_fused = GPT(cfg).cuda()
        if cfg.attn_scale == 'as':
            with torch.no_grad():
                for blk in m_fused.transformer.h:
                    blk.attn.scale_beta.weight.normal_(0, 0.02)
                    blk.attn.scale_gamma.weight.normal_(0, 0.02)
        if hasattr(m_fused, 'lerope_alpha'):
            with torch.no_grad():
                m_fused.lerope_alpha.normal_(0, 0.1)
        m_eager = copy.deepcopy(m_fused)
        for blk in m_eager.transformer.h:
            blk.attn.collect_stats = True

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            lf, loss_f = m_fused(idx, targets)
            le, loss_e = m_eager(idx, targets)
        loss_f.backward()
        loss_e.backward()

        rel_l = ((lf.float() - le.float()).norm() / le.float().norm().clamp_min(1e-12)).item()
        assert rel_l < 5e-2, f"{name} fused-vs-eager rel_logits={rel_l:.3e}"
        assert torch.isfinite(loss_f)
        if hasattr(m_fused, 'lerope_alpha'):
            gf, ge = m_fused.lerope_alpha.grad, m_eager.lerope_alpha.grad
            assert gf is not None and torch.isfinite(gf).all()
            rel_ga = ((gf.float() - ge.float()).norm() / ge.float().norm().clamp_min(1e-12)).item()
            assert rel_ga < 1e-1, f"{name} lerope_alpha grad mismatch={rel_ga:.3e}"
        print(f"OK  cuda_parity {name:28s} rel_logits={rel_l:.2e}")

        # torch.compile check (forward + backward)
        m_c = torch.compile(copy.deepcopy(m_fused))
        m_c.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            _, loss_c = m_c(idx, targets)
        loss_c.backward()
        assert torch.isfinite(loss_c)
        print(f"OK  cuda_compile {name:27s} loss={loss_c.item():.4f}")


if __name__ == '__main__':
    test_rope_relative_invariance()
    test_lerope_zero_matches_rope()
    test_lerope_grad_and_no_weight_decay()
    test_head_slices_and_n_scaled()
    test_rows_sh_and_nape_parity()
    test_abf_override()
    test_resume_rng_lerope()
    test_cuda_fused_vs_eager_and_compile()
    print("ALL TESTS PASSED")
