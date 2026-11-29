"""Comprehensive Triton Stieltjes kernel test suite (audit addition). CUDA required.
    python tests/test_stieltjes_kernel.py

Covers regimes previously untested in test_attn_paths.py:
  - causal=False (the public API default) and causal=True, with and without ALiBi slopes
  - HEAD_DIM in {32, 64, 128}
  - dtypes: float32, bfloat16, float16
  - q in {1.0, 2.0, 2.5, 3.0, 4.0, 8.0, 16.0}
  - edge sequence lengths N in {1, 7, 31, 63, 64, 65, 300}
  - num_iter=0
  - fp32 c underflow guard (q=16, window=1000 -> c=1e-48 -> dense)
  - NaN propagation in Q/lam (FLAGS_OUT must not zero out backward via dead flags)
  - PyTorch saved_tensors_hooks compatibility (live saved via ctx.save_for_backward)
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from stieltjes.stieltjes_eager import stieltjes_normalize
from stieltjes.triton_stieltjes import stieltjes_attention


def _eager_attn(q, k, v, causal, sq, num_iter, window, slopes):
    B, H, N, D = q.shape
    s = (q.float() @ k.float().transpose(-2, -1)) * (1.0 / math.sqrt(D))
    if slopes is not None:
        i = torch.arange(N, device=q.device)
        diff = (i[None, :] - i[:, None]).clamp(max=0).float()
        s = s + slopes.view(1, H, 1, 1).float() * diff.view(1, 1, N, N)
    if causal:
        mask = torch.ones(N, N, dtype=torch.bool, device=q.device).tril()
        s = s.masked_fill(~mask, -1e30)
    p = stieltjes_normalize(s, q=sq, num_iter=num_iter, window=window)
    return (p.to(v.dtype) @ v).to(q.dtype)


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def check_case(name, B, H, N, D, dtype, causal, sq, window, use_slopes, num_iter=30, tol=None):
    torch.manual_seed(42)
    q = (torch.randn(B, H, N, D, device="cuda", dtype=dtype) * 1.5).detach().requires_grad_(True)
    k = (torch.randn(B, H, N, D, device="cuda", dtype=dtype) * 1.5).detach().requires_grad_(True)
    v = torch.randn(B, H, N, D, device="cuda", dtype=dtype).detach().requires_grad_(True)
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    slopes = torch.linspace(0.25, 0.0, H, device="cuda", dtype=torch.float32) if use_slopes else None
    g = torch.randn(B, H, N, D, device="cuda", dtype=dtype)

    out_t = stieltjes_attention(q, k, v, causal=causal, stieltjes_q=sq, num_iter=num_iter,
                                window=window, alibi_slopes=slopes)
    out_t.backward(g)

    out_e = _eager_attn(q2, k2, v2, causal=causal, sq=sq, num_iter=num_iter, window=window, slopes=slopes)
    out_e.backward(g)

    if tol is None:
        tol = 3e-3 if dtype == torch.float32 else (2e-2 if dtype == torch.float16 else 4e-2)
    eo = _rel(out_t, out_e)
    eq = _rel(q.grad, q2.grad)
    ek = _rel(k.grad, k2.grad)
    ev = _rel(v.grad, v2.grad)
    ok = (eo < tol) and (eq < tol * 4) and (ek < tol * 4) and (ev < tol * 4)
    print(f"{'OK ' if ok else 'BAD'} {name:42s} out={eo:.1e} dq={eq:.1e} dk={ek:.1e} dv={ev:.1e}")
    return ok


def main():
    assert torch.cuda.is_available(), "CUDA required"
    ok = True

    # 1. causal=False and causal=True across dtypes and slopes
    for causal in (False, True):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            for use_slopes in (False, True):
                ok &= check_case(
                    f"c={int(causal)} {str(dtype)[6:]:8s} sl={int(use_slopes)} q3 d2",
                    2, 4, 193, 64, dtype, causal, 3.0, 2.0, use_slopes, num_iter=20,
                )

    # 2. HEAD_DIM in {32, 64, 128}
    for D in (32, 64, 128):
        for causal in (False, True):
            ok &= check_case(f"D={D:3d} c={int(causal)} bf16 q3 d2", 2, 4, 130, D, torch.bfloat16, causal, 3.0, 2.0, True, 20)
            ok &= check_case(f"D={D:3d} c={int(causal)} fp32 q3 d2", 1, 2, 97, D, torch.float32, causal, 3.0, 2.0, False, 20)

    # 3. All _pow_pair q branches (1, 2, 2.5, 3, 4, 8, 16)
    for sq in (1.0, 2.0, 2.5, 3.0, 4.0, 8.0, 16.0):
        ok &= check_case(f"q={sq:4g} d=2 c=0 fp32", 1, 2, 96, 64, torch.float32, False, sq, 2.0, False, 30)
        ok &= check_case(f"q={sq:4g} d=2 c=1 bf16", 1, 2, 96, 64, torch.bfloat16, True, sq, 2.0, True, 30)

    # 4. Boundary N (< BLOCK_N, exact multiples, non-multiples)
    for N in (1, 7, 31, 63, 64, 65, 300):
        ok &= check_case(f"N={N:3d} c=0 bf16 q3 d2", 1, 2, N, 64, torch.bfloat16, False, 3.0, 2.0, False, 20)
        ok &= check_case(f"N={N:3d} c=1 bf16 q3 d2", 1, 2, N, 64, torch.bfloat16, True, 3.0, 2.0, True, 20)

    # 5. fp32 c underflow guard: q=16, window=1000 -> c = 1e-48 -> 0.0 in fp32 (must match dense!)
    ok &= check_case("fp32_c_underflow q=16 d=1000 c=0", 1, 2, 128, 64, torch.float32, False, 16.0, 1000.0, False, 30)
    ok &= check_case("fp32_c_underflow q=16 d=1000 c=1", 1, 2, 128, 64, torch.float32, True, 16.0, 1000.0, False, 30)

    # 6. num_iter=0 must run cleanly without crashing
    q = torch.randn(1, 2, 64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 2, 64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 2, 64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    o = stieltjes_attention(q, k, v, causal=True, stieltjes_q=3.0, num_iter=0, window=2.0)
    o.sum().backward()
    ni0_ok = torch.isfinite(o).all().item() and torch.isfinite(q.grad).all().item()
    print(f"{'OK ' if ni0_ok else 'BAD'} {'num_iter=0':42s} finite={ni0_ok}")
    ok &= ni0_ok

    # 7. NaN safety: skipped kernel must match unskipped kernel identically when Q contains NaN
    import stieltjes.triton_stieltjes as ts
    q_base = torch.randn(1, 2, 128, 64, device="cuda", dtype=torch.float32)
    q_base[:, :, 0, 0] = float("nan")
    k_base = torch.randn(1, 2, 128, 64, device="cuda", dtype=torch.float32)
    v_base = torch.randn(1, 2, 128, 64, device="cuda", dtype=torch.float32)
    g_base = torch.randn(1, 2, 128, 64, device="cuda", dtype=torch.float32)
    res_nan = {}
    for skip_flag in (True, False):
        ts._SKIP_TILES = skip_flag
        q = q_base.clone().requires_grad_(True)
        k = k_base.clone().requires_grad_(True)
        v = v_base.clone().requires_grad_(True)
        o = stieltjes_attention(q, k, v, causal=False, stieltjes_q=3.0, num_iter=15, window=2.0)
        o.backward(g_base)
        res_nan[skip_flag] = (o.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach())
    ts._SKIP_TILES = True
    nan_ok = all((((a == b) | (torch.isnan(a) & torch.isnan(b))).all().item())
                 for a, b in zip(res_nan[True], res_nan[False]))
    print(f"{'OK ' if nan_ok else 'BAD'} {'nan_in_q_matches_unskipped':42s} ok={nan_ok}")
    ok &= nan_ok

    # 8. saved_tensors_hooks compatibility (save_on_cpu must see Live too and run cleanly)
    saved_count = [0]
    def pack(t):
        saved_count[0] += 1
        return t.cpu()
    def unpack(t):
        return t.cuda()
    q = torch.randn(1, 2, 128, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 2, 128, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 2, 128, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        o = stieltjes_attention(q, k, v, causal=True, stieltjes_q=3.0, num_iter=15, window=2.0)
        o.sum().backward()
    hook_ok = saved_count[0] == 7 and torch.isfinite(q.grad).all().item()
    print(f"{'OK ' if hook_ok else 'BAD'} {'saved_tensors_hooks (7 saved incl Live)':42s} saved={saved_count[0]}")
    ok &= hook_ok

    print("ALL OK" if ok else "FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
