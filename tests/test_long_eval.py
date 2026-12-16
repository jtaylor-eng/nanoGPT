"""Tests for >16k long-context eval additions:
1. Chunked lm_head + CE equivalence vs unchunked forward (CPU or CUDA).
2. Read-only ssmax / adatemp forward equivalence vs eager (CPU or CUDA).
3. eval_lengths.py end-to-end smoke from an unrelated empty temp dir with absolute paths.
4. (CUDA) O(T)-memory Triton softmax+NAPE vs SDPA+nape_bias at T=64, 300, 2048, 16384
   (max abs diff and full-model val-loss diff), plus 64k peak-VRAM check.

    python tests/test_long_eval.py
"""
import os
import sys
import json
import copy
import tempfile
import subprocess
import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from model import GPTConfig, GPT, CausalSelfAttention


def test_ssmax_adatemp_cpu():
    torch.manual_seed(0)
    for scale in ('ssmax', 'adatemp'):
        cfg = GPTConfig(n_layer=1, n_head=4, n_embd=64, block_size=64, bias=False,
                        attn_type='softmax', pos_emb='nape', nape_slope_type='exp', attn_scale=scale)
        a = CausalSelfAttention(cfg).eval()
        if scale == 'ssmax':
            with torch.no_grad():
                a.ssmax_s.copy_(torch.tensor([0.9, 1.15]))
        b = copy.deepcopy(a)
        b.collect_stats = True
        x = torch.randn(2, 48, 64)
        with torch.no_grad():
            ya = a(x)
            yb = b(x)
        diff = (ya - yb).abs().max().item()
        assert diff < 1e-5, f"{scale} CPU max_abs_diff={diff}"
        print(f"OK  cpu  {scale:10s} max_abs_diff={diff:.2e}")


def test_eval_lengths_chunked_smoke():
    """Run eval_lengths.py from an empty directory with absolute paths and compare chunked vs unchunked."""
    torch.manual_seed(1)
    with tempfile.TemporaryDirectory() as work, tempfile.TemporaryDirectory() as empty_cwd:
        for scale in ('none', 'ssmax', 'adatemp'):
            cfg = GPTConfig(n_layer=2, n_head=4, n_embd=64, block_size=64, vocab_size=256, bias=False,
                            attn_type='softmax', pos_emb='nape', nape_slope_type='exp', attn_scale=scale)
            m = GPT(cfg)
            run_dir = os.path.join(work, f"run_{scale}")
            os.makedirs(run_dir)
            ckpt = {'model': m.state_dict(), 'model_args': cfg.__dict__, 'iter_num': 10}
            torch.save(ckpt, os.path.join(run_dir, 'ckpt.pt'))

            data = np.random.RandomState(42).randint(0, 256, size=3 * 129, dtype=np.uint16)
            data_path = os.path.join(work, 'synth.bin')
            data.tofile(data_path)

            base_cmd = [
                sys.executable, os.path.join(REPO, 'eval_lengths.py'),
                f'--out_dir={run_dir}', f'--data_file={data_path}', '--doc_len=129',
                '--lengths=64,128', '--batch_tokens=256', '--stats_lengths=', '--device=cpu',
            ]
            subprocess.check_call(base_cmd + ['--logits_chunk=0', '--out_name=unchunked.json'], cwd=empty_cwd)
            subprocess.check_call(base_cmd + ['--logits_chunk=32', '--out_name=chunked.json'], cwd=empty_cwd)

            r0 = json.load(open(os.path.join(run_dir, 'unchunked.json')))
            r1 = json.load(open(os.path.join(run_dir, 'chunked.json')))
            for L in ('64', '128'):
                dl = abs(r0['lengths'][L]['val_loss'] - r1['lengths'][L]['val_loss'])
                assert dl < 1e-5, f"{scale} L={L} chunked vs unchunked diff={dl}"
                db = max(abs(a - b) for a, b in zip(r0['lengths'][L]['bucket_loss'], r1['lengths'][L]['bucket_loss']))
                assert db < 1e-5, f"{scale} L={L} bucket diff={db}"
            print(f"OK  smoke eval_lengths ({scale:7s}) from empty cwd: chunked vs unchunked diff < 1e-5")


def test_streaming_softmax_cuda():
    if not torch.cuda.is_available():
        print("SKIP cuda streaming softmax tests (no CUDA device)")
        return
    torch.manual_seed(0)
    # 1. Layer-level accuracy vs SDPA+nape_bias across T and dtypes (run under autocast like eval_lengths.py)
    for dtype, max_tol, rel_tol in ((torch.float32, 2e-4, 1e-4), (torch.bfloat16, 5e-2, 1e-2)):
        for scale in ('none', 'ssmax', 'adatemp'):
            for T in (64, 300, 2048, 16384):
                if dtype == torch.float32 and T == 16384:
                    continue  # 16k fp32 nape_bias is 12.9 GB
                if scale == 'adatemp' and T == 16384:
                    continue  # covered at 2048; real ckpt verified separately
                cfg = GPTConfig(n_layer=1, n_head=12, n_embd=768, block_size=2048, bias=False,
                                attn_type='softmax', pos_emb='nape', nape_slope_type='exp', attn_scale=scale)
                a = CausalSelfAttention(cfg).cuda().eval()
                if scale == 'ssmax':
                    with torch.no_grad():
                        a.ssmax_s.copy_(torch.linspace(0.8, 1.2, a.n_scaled, device='cuda'))
                x = torch.randn(1, T, 768, device='cuda')
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
                    a.softmax_streaming_threshold = 1 << 30
                    y_sdpa = a(x)
                    a.softmax_streaming_threshold = 0
                    y_triton = a(x)
                max_abs = (y_sdpa.float() - y_triton.float()).abs().max().item()
                rel = ((y_sdpa.float() - y_triton.float()).norm() / y_sdpa.float().norm().clamp_min(1e-12)).item()
                assert max_abs < max_tol and rel < rel_tol, (
                    f"streaming softmax mismatch {dtype} {scale} T={T}: max_abs={max_abs:.2e} rel={rel:.2e}"
                )
                print(f"OK  cuda {str(dtype)[6:]:8s} {scale:7s} T={T:5d}  max_abs={max_abs:.2e}  rel={rel:.2e}", flush=True)

    # 2. Full-model val loss diff at T=2048 and T=16384 (bf16 autocast)
    cfg = GPTConfig(n_layer=4, n_head=12, n_embd=768, block_size=2048, vocab_size=50304, bias=False,
                    attn_type='softmax', pos_emb='nape', nape_slope_type='exp', attn_scale='none')
    m = GPT(cfg).cuda().eval()
    for T in (2048, 16384):
        idx = torch.randint(0, 50304, (1, T + 1), device='cuda')
        x, y = idx[:, :-1], idx[:, 1:]
        losses = {}
        for name, thr in (('sdpa', 1 << 30), ('triton', 0)):
            for b in m.transformer.h:
                b.attn.softmax_streaming_threshold = thr
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                h = m.transformer.drop(m.transformer.wte(x))
                for b in m.transformer.h:
                    h = b(h)
                h = m.transformer.ln_f(h)
                tot = 0.0
                for t0 in range(0, T, 4096):
                    t1 = min(T, t0 + 4096)
                    lg = m.lm_head(h[:, t0:t1, :])
                    tot += F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), y[:, t0:t1].reshape(-1), reduction='sum').item()
                losses[name] = tot / T
        dl = abs(losses['sdpa'] - losses['triton'])
        assert dl < 5e-4, f"val_loss diff at T={T}: {dl:.2e} ({losses})"
        print(f"OK  cuda val_loss T={T:5d}  sdpa={losses['sdpa']:.6f}  triton={losses['triton']:.6f}  diff={dl:.2e}", flush=True)

    # 3. O(T) VRAM check at T=65536 (would be 103 GB with nape_bias)
    cfg = GPTConfig(n_layer=1, n_head=12, n_embd=768, block_size=2048, bias=False,
                    attn_type='softmax', pos_emb='nape', nape_slope_type='exp', attn_scale='none')
    a = CausalSelfAttention(cfg).cuda().eval()
    x = torch.randn(1, 65536, 768, device='cuda', dtype=torch.bfloat16)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        y = a(x)
    torch.cuda.synchronize()
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert peak_gb < 2.0, f"expected O(T) VRAM < 2 GB at 64k, got {peak_gb:.2f} GB"
    print(f"OK  cuda 64k single-layer peak VRAM = {peak_gb:.2f} GB", flush=True)


if __name__ == '__main__':
    test_ssmax_adatemp_cpu()
    test_eval_lengths_chunked_smoke()
    test_streaming_softmax_cuda()
    print("ALL LONG-EVAL TESTS OK")
