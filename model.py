"""
Full definition of a GPT Language Model, all of it in this single file.
References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import math
import inspect
import re
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

# --- Stieltjes / NAPE / adaptive-scale additions (fork: jtaylor-eng/nanoGPT, branch stieltjes_lm) ---
# Semantics match jtaylor-eng/asentmax synthetic/src/models/architectures/sparse_gemma.py:
#   NAPE: first n_head//2 heads ALiBi with linear slopes 1/(1..H/2), the rest NoPE (no positional signal).
#   Stieltjes: w_j = [(lam - s_j)^-q - d^-q]_+ with lam solved per row (window d=0 -> dense).
#   AS ('adapt-softplus-tanh'): NoPE-head queries scaled by 1 + softplus(Wb x) * log(pos+2)^(2 tanh(Wg x)).
from stieltjes.stieltjes_eager import stieltjes_normalize, stieltjes_normalize_qd
try:
    from stieltjes.triton_stieltjes import stieltjes_attention as _triton_stieltjes
except Exception:  # no triton (CPU-only box)
    _triton_stieltjes = None
try:
    from stieltjes.adasplash_entmax import sparse_attn as _adasplash_entmax   # AdaSplash alpha-entmax (NAPE slopes)
except Exception:
    _adasplash_entmax = None
try:
    from entmax import entmax_bisect as _entmax_bisect                        # eager reference (pip entmax)
except Exception:
    _entmax_bisect = None
try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
    tl = None


_ROPE_RE = re.compile(r'^(rope|lerope)_r(\d+)$')


def parse_pos_emb(pos_emb, n_head, pe_n_heads=-1):
    """Resolve (pos_emb_mode, pe_n_heads). Supports 'learned', 'nape', 'rope', 'lerope',
    and CLI shorthands 'rope_r<N>' / 'lerope_r<N>' (used by osc/rows.sh without editing train.py)."""
    if pos_emb == 'learned':
        return 'learned', 0
    if pos_emb == 'nape':
        n_pe = n_head // 2 if pe_n_heads < 0 else int(pe_n_heads)
        if not (0 <= n_pe <= n_head):
            raise ValueError(f"pe_n_heads={n_pe} out of range [0, {n_head}]")
        return 'nape', n_pe
    if pos_emb in ('rope', 'lerope'):
        n_pe = n_head if pe_n_heads < 0 else int(pe_n_heads)
        if not (0 <= n_pe <= n_head):
            raise ValueError(f"pe_n_heads={n_pe} out of range [0, {n_head}]")
        return pos_emb, n_pe
    m = _ROPE_RE.match(pos_emb)
    if m:
        mode, n_pe = m.group(1), int(m.group(2))
        if pe_n_heads >= 0 and int(pe_n_heads) != n_pe:
            raise ValueError(f"conflicting pos_emb={pos_emb!r} and pe_n_heads={pe_n_heads}")
        if not (0 <= n_pe <= n_head):
            raise ValueError(f"pe_n_heads={n_pe} out of range [0, {n_head}]")
        return mode, n_pe
    raise ValueError(f"pos_emb {pos_emb!r}")


def parse_attn_scale(attn_scale, qk_norm=False):
    """Resolve (attn_scale_mode, qk_norm). Supports 'none', 'as', 'ssmax', 'adatemp',
    and CLI shorthands '<mode>_qkn' / 'qkn' (used by osc/rows.sh without editing train.py)."""
    valid = ('none', 'as', 'ssmax', 'adatemp')
    if attn_scale in valid:
        return attn_scale, bool(qk_norm)
    if attn_scale == 'qkn':
        return 'none', True
    if attn_scale.endswith('_qkn') and attn_scale[:-4] in valid and attn_scale != 'none_qkn':
        return attn_scale[:-4], True
    raise ValueError(f"attn_scale {attn_scale!r}")


def rope_base_inv_freq(head_dim, base=10000.0, device=None):
    assert head_dim % 2 == 0, f"RoPE requires even head_dim, got {head_dim}"
    return 1.0 / (float(base) ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))


def apply_rope(x, cos, sin):
    """Rotate (B, H, T, D) in fp32 using half-split cos/sin of shape (1, 1, T, D//2); cast back to x.dtype."""
    half = x.shape[-1] // 2
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).to(x.dtype)


def nape_slopes(n_head, slope_type='linear', n_alibi=None):
    """ALiBi slopes for the first n_alibi (default n_head//2) heads, zeros (NoPE) for the rest.
    'linear': 1/h (asentmax synthetic-task NAPE; very local, ~e^-1 per token on head 0).
    'exp':    2^(-8h/n_alibi), the original ALiBi geometric slopes spread over the ALiBi heads (0.25 .. 2^-8 for 4
              heads); the paper's LM runs use 'original exponential ALiBi slopes' (arXiv 2506.16640 App. G.3)."""
    if n_alibi is None:
        n_alibi = n_head // 2
    if n_alibi == 0:
        return torch.zeros(n_head, dtype=torch.float32)
    h = torch.arange(1, n_alibi + 1, dtype=torch.float32)
    if slope_type == 'linear':
        s = 1.0 / h
    elif slope_type == 'exp':
        s = torch.exp2(-8.0 * h / n_alibi)
    else:
        raise ValueError(slope_type)
    return torch.cat((s, torch.zeros(n_head - n_alibi)))


def nape_bias(slopes, T, device, dtype, causal_fill=None):
    """(1, H, T, T) additive bias: slope_h * min(j - i, 0); optionally causal_fill above the diagonal.
    Built head by head in the target dtype so long-context eval (16k: 8 x T x T) does not allocate fp32 temporaries."""
    i = torch.arange(T, device=device)
    diff = (i[None, :] - i[:, None]).clamp(max=0)
    out = torch.empty(1, slopes.numel(), T, T, device=device, dtype=dtype)
    for h, s in enumerate(slopes.tolist()):
        out[0, h] = (diff * s).to(dtype) if s != 0 else 0.0
    if causal_fill is not None:
        out.masked_fill_(torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), 1).view(1, 1, T, T), causal_fill)
    return out


@torch.compiler.disable
def _entmax_fused(q, k, v, alpha, niter, slopes):
    # AdaSplash applies 1/sqrt(D) internally; slopes are added to the scaled scores as in make_bias_window.
    B, _, T, _ = q.shape
    varlen = torch.full((B,), T, dtype=torch.long, device=q.device)   # kernel needs varlen unless T is a power of 2
    return _adasplash_entmax(q.contiguous(), k.contiguous(), v.contiguous(), alpha=alpha, is_causal=True, varlen=varlen,
                             niter=niter, alibi_slopes=None if slopes is None else slopes.to(q.device, q.dtype))


@torch.compiler.disable
def _stieltjes_fused(q, k, v, sm_scale, sq, num_iter, window, slopes):
    return _triton_stieltjes(q.contiguous(), k.contiguous(), v.contiguous(), causal=True, sm_scale=sm_scale,
                             stieltjes_q=sq, num_iter=num_iter, window=window, alibi_slopes=slopes)


# --- O(T)-memory causal FlashAttention-2 forward with NAPE/ALiBi slopes (inference for T > 16k) ---
if triton is not None:
    @triton.jit
    def _softmax_nape_fwd_kernel(
        Q, K, V, O, Slopes,
        stride_qb, stride_qh, stride_qm, stride_qk,
        stride_kb, stride_kh, stride_kn, stride_kk,
        stride_vb, stride_vh, stride_vn, stride_vk,
        stride_ob, stride_oh, stride_om, stride_ok,
        sm_scale, N_CTX, H,
        HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        q_mask = offs_m < N_CTX

        q_ptrs = Q + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
        q_block = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)
        slope = tl.load(Slopes + h).to(tl.float32)

        m_i = tl.full([BLOCK_M], -float('inf'), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        k_base = K + b * stride_kb + h * stride_kh
        v_base = V + b * stride_vb + h * stride_vh
        max_n = tl.minimum((pid_m + 1) * BLOCK_M, N_CTX)

        for start_n in tl.range(0, max_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            k_mask = offs_n < N_CTX
            k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kk
            v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vk
            k_block = tl.load(k_ptrs, mask=k_mask[:, None], other=0.0)
            v_block = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0)

            qk = tl.dot(q_block, tl.trans(k_block), input_precision="ieee") * sm_scale
            diff = (offs_n[None, :] - offs_m[:, None]).to(tl.float32)
            qk = qk + slope * tl.minimum(diff, 0.0)
            valid = (offs_n[None, :] < N_CTX) & (offs_m[:, None] >= offs_n[None, :])
            qk = tl.where(valid, qk, -float('inf'))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            m_safe = tl.where(m_new == -float('inf'), 0.0, m_new)
            alpha = tl.exp(m_i - m_safe)
            p = tl.exp(qk - m_safe[:, None])

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_block.dtype), v_block, input_precision="ieee")
            m_i = m_new

        o_block = (acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]).to(O.dtype.element_ty)
        o_ptrs = O + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
        tl.store(o_ptrs, o_block, mask=q_mask[:, None])


@torch.compiler.disable
def _softmax_nape_fused(q, k, v, sm_scale, slopes):
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    B, H, T, D = q.shape
    assert D in {16, 32, 64, 128, 256}, f"unsupported head_dim {D}"
    o = torch.empty_like(q)
    sl = slopes.reshape(-1).to(device=q.device, dtype=torch.float32).contiguous()
    BLOCK_M = 64
    BLOCK_N = 64 if (q.element_size() <= 2 and D <= 64) else 32
    grid = (triton.cdiv(T, BLOCK_M), B * H)
    _softmax_nape_fwd_kernel[grid](
        q, k, v, o, sl,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        sm_scale, T, H,
        HEAD_DIM=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )
    return o


# --- adaptive-temperature softmax (arXiv 2410.01104, Fig. 7 "Our implementation of adaptive temperature in JAX") ---
ADATEMP_POLY = (-0.037, 0.481, -2.3, 4.917, -1.791)   # poly_fit, highest degree first (jnp.polyval); beta = 1 / theta
ADATEMP_CHUNK = 1 << 26                               # entries of the transient score block in _RowEntropy (256 MB fp32)


def adatemp_beta(entropy):
    """beta = where(H > 0.5, max(polyval(poly_fit, H), 1), 1): never raises the entropy, leaves low-entropy rows alone.
    With these coefficients beta > 1 only for 0.87 < H < 5.95 nats (peak 2.39 at H = 4.1)."""
    p = torch.zeros_like(entropy)
    for c in ADATEMP_POLY:
        p = p * entropy + c
    return torch.where(entropy > 0.5, p.clamp(min=1.0), torch.ones_like(entropy))


def adaptive_temperature_softmax(scores, causal):
    """The paper's function on materialised scores (..., T, T), fp32: softmax(scores * beta(H(softmax(scores)))).
    The gradient flows through beta (the paper's code has no stop_gradient). scores must be finite (unmasked): the
    mask is applied after the multiplication, because d(-inf * beta)/d beta = -inf turns the backward into NaN."""
    p = F.softmax(scores.masked_fill(~causal, float('-inf')), dim=-1)
    entropy = torch.sum(-p * torch.log(p + 1e-9), dim=-1, keepdim=True)
    return F.softmax((scores * adatemp_beta(entropy)).masked_fill(~causal, float('-inf')), dim=-1)


class _RowEntropy(torch.autograd.Function):
    """H_i = -sum_j p_ij log(p_ij + 1e-9), p = causal softmax(q k^T * scale), for q, k (B, H, T, D) -> (B, H, T) fp32.
    No T x T map is kept: query rows go in chunks of ADATEMP_CHUNK entries (keys j < chunk end only) and the backward
    recomputes each chunk, so the extra memory is one transient block (the paper's App. 'streamed' algorithm solves the
    same problem inside a flash kernel). Analytic backward: dH/ds = p * (g - sum_j p g), g = -(log(p + eps) + p / (p + eps))."""

    @staticmethod
    def _p(q, k, r0, r1, scale):
        s = (q[:, :, r0:r1] @ k[:, :, :r1].transpose(-2, -1)) * scale
        future = torch.arange(r1, device=q.device)[None, :] > torch.arange(r0, r1, device=q.device)[:, None]
        return F.softmax(s.masked_fill_(future, float('-inf')), dim=-1)

    @staticmethod
    def _rows(q):
        B, H, T, _ = q.shape
        return max(1, ADATEMP_CHUNK // (B * H * T))

    @staticmethod
    def forward(ctx, q, k, scale):
        ctx.save_for_backward(q, k); ctx.scale = scale
        T = q.shape[2]
        with torch.autocast(q.device.type, enabled=False):
            qf, kf = q.float(), k.float()
            ent = qf.new_empty(q.shape[:3])
            for r0 in range(0, T, _RowEntropy._rows(q)):
                r1 = min(T, r0 + _RowEntropy._rows(q))
                p = _RowEntropy._p(qf, kf, r0, r1, scale)
                ent[:, :, r0:r1] = -(p * torch.log(p + 1e-9)).sum(-1)
        return ent

    @staticmethod
    def backward(ctx, g_ent):
        q, k = ctx.saved_tensors
        T = q.shape[2]
        with torch.autocast(q.device.type, enabled=False):
            qf, kf = q.float(), k.float()
            gq, gk = torch.zeros_like(qf), torch.zeros_like(kf)
            for r0 in range(0, T, _RowEntropy._rows(q)):
                r1 = min(T, r0 + _RowEntropy._rows(q))
                p = _RowEntropy._p(qf, kf, r0, r1, ctx.scale)
                g = -(torch.log(p + 1e-9) + p / (p + 1e-9))
                ds = p * (g - (p * g).sum(-1, keepdim=True)) * (g_ent[:, :, r0:r1, None].float() * ctx.scale)
                gq[:, :, r0:r1] = ds @ kf[:, :, :r1]
                gk[:, :, :r1] += ds.transpose(-2, -1) @ qf[:, :, r0:r1]
        return gq.to(q.dtype), gk.to(k.dtype), None


@torch.compiler.disable
def _row_entropy(q, k, scale):
    return _RowEntropy.apply(q, k, scale)

class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False """

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class RMSNorm(nn.Module):
    """Per-head RMSNorm over the last dim (fp32 variance, learnable 1D weight, no bias)."""

    def __init__(self, ndim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.eps = float(eps)

    def forward(self, x):
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms * self.weight.float()).to(x.dtype)

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        self.attn_type = config.attn_type
        self.pos_emb = config.pos_emb
        self.pos_emb_mode, self.pe_n_heads = parse_pos_emb(config.pos_emb, config.n_head, config.pe_n_heads)
        self.rope_base = float(config.rope_base)
        self.head_dim = config.n_embd // config.n_head
        if self.attn_type not in ('softmax', 'stieltjes', 'entmax'):
            raise ValueError(f"attn_type {self.attn_type!r}")
        self.entmax_alpha = float(config.entmax_alpha)
        self.entmax_niter = int(config.entmax_niter)
        if self.pos_emb_mode == 'nape':
            self.register_buffer('nape_slopes', nape_slopes(config.n_head, config.nape_slope_type, self.pe_n_heads), persistent=False)
        self.stieltjes_q = float(config.stieltjes_q)
        self.stieltjes_window = None if config.stieltjes_window <= 0 else float(config.stieltjes_window)
        self.stieltjes_num_iter = int(config.stieltjes_num_iter)
        self.stieltjes_impl = config.stieltjes_impl
        # adaptive length scale on the NoPE heads (all heads if learned or 0% NoPE) + optional per-head QK-Norm
        self.attn_scale, self.qk_norm = parse_attn_scale(config.attn_scale, config.qk_norm)
        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=1e-6)
            self.k_norm = RMSNorm(self.head_dim, eps=1e-6)
        if self.attn_scale != 'none':
            if self.pos_emb_mode in ('nape', 'rope', 'lerope') and self.pe_n_heads < config.n_head:
                self.n_scaled = config.n_head - self.pe_n_heads
            else:
                self.n_scaled = config.n_head
        if self.attn_scale == 'ssmax':
            # SSMax (arXiv 2501.19399) = asentmax attn_scale_type='nakanishi': NoPE-head queries times s_h * log(pos+2),
            # s_h ~ N(1, 0.01) learnable per head. 1-D so configure_optimizers does not weight-decay it.
            self.ssmax_s = nn.Parameter(torch.empty(self.n_scaled).normal_(1.0, 0.01))
        if self.attn_scale == 'adatemp' and self.attn_type != 'softmax':
            raise ValueError("attn_scale 'adatemp' (adaptive-temperature softmax) needs attn_type 'softmax'")
        if self.attn_scale == 'as':
            self.scale_beta = nn.Linear(config.n_embd, self.n_scaled, bias=True)
            self.scale_gamma = nn.Linear(config.n_embd, self.n_scaled, bias=True)
            self.attn_scale_zero_init = float(config.attn_scale_zero_init)
        self.collect_stats = False   # set by eval_lengths.py: materialise P and record entropy/support
        self.last_stats = None
        self.capture_qk = False      # set by residual_probe.py: keep the (scaled) q, k of the last forward
        self.last_qk = None
        # diagnostics (eval only): force the per-head eager path; per-head q / window overrides (tensors of shape (H,)
        # or None); cap NoPE heads (slope == 0) to the last nope_cap keys (0 = no cap); O(T) Triton softmax+NAPE cutoff
        self.force_per_head = False
        self.head_q = None
        self.head_window = None
        self.nope_cap = 0
        self.softmax_streaming_threshold = 16384
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def reset_scale_params(self):
        """AS zero-init (asentmax attn_scale_zero_init): scaler = 1 + eps for every query at step 0."""
        if self.attn_scale != 'as' or self.attn_scale_zero_init <= 0:
            return
        eps = self.attn_scale_zero_init
        with torch.no_grad():
            self.scale_beta.weight.zero_(); self.scale_gamma.weight.zero_(); self.scale_gamma.bias.zero_()
            self.scale_beta.bias.fill_(math.log(math.expm1(eps)))

    def _apply_scale(self, q, x, k=None, pos_offset=0):
        B, H, T, D = q.shape
        if self.attn_scale == 'adatemp':
            # adaptive-temperature softmax on the NoPE heads: their logits are q.k / sqrt(D) with no bias, so
            # softmax(logits * beta) is the ordinary softmax path with the query times beta (per query, from the
            # entropy of the unscaled row). ALiBi heads stay plain softmax.
            qs = q[:, H - self.n_scaled:]
            ks = k[:, H - self.n_scaled:]
            if pos_offset > 0 or T != ks.shape[2]:
                with torch.autocast(q.device.type, enabled=False):
                    s = (qs.float() @ ks.float().transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
                    if T > 1:
                        q_pos = torch.arange(pos_offset, pos_offset + T, device=q.device)
                        k_pos = torch.arange(ks.shape[2], device=q.device)
                        s = s.masked_fill(k_pos[None, :] > q_pos[:, None], float('-inf'))
                    p = F.softmax(s, dim=-1)
                    ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)
            else:
                ent = _row_entropy(qs, ks, 1.0 / math.sqrt(self.head_dim))
            return torch.cat((q[:, :H - self.n_scaled], qs * adatemp_beta(ent).unsqueeze(-1).to(q.dtype)), dim=1)
        log_pos = torch.log(torch.arange(2 + pos_offset, 2 + pos_offset + T, device=q.device, dtype=torch.float32)).view(1, 1, T, 1)
        if self.attn_scale == 'ssmax':
            scaler = (self.ssmax_s.float().view(1, -1, 1, 1) * log_pos).to(q.dtype)
            return torch.cat((q[:, :H - self.n_scaled], q[:, H - self.n_scaled:] * scaler), dim=1)
        beta = F.softplus(self.scale_beta(x).float()).view(B, T, self.n_scaled, 1).transpose(1, 2)
        gamma = 2.0 * torch.tanh(self.scale_gamma(x).float()).view(B, T, self.n_scaled, 1).transpose(1, 2)
        scaler = (1.0 + beta * log_pos ** gamma).to(q.dtype)
        if self.n_scaled == H:
            return q * scaler
        return torch.cat((q[:, :H - self.n_scaled], q[:, H - self.n_scaled:] * scaler), dim=1)

    def _scores(self, q, k):
        T = q.shape[2]
        s = (q.float() @ k.float().transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        if self.pos_emb_mode == 'nape':
            s = s + nape_bias(self.nape_slopes, T, q.device, torch.float32)
        causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
        return s.masked_fill(~causal, float('-inf') if self.attn_type in ('softmax', 'entmax') else -1e30)

    def _probs(self, q, k):
        s = self._scores(q, k)
        if self.attn_type == 'softmax':
            return F.softmax(s, dim=-1)
        if self.attn_type == 'entmax':
            return _entmax_bisect(s, alpha=self.entmax_alpha, dim=-1, n_iter=50)
        return stieltjes_normalize(s, q=self.stieltjes_q, num_iter=self.stieltjes_num_iter, window=self.stieltjes_window)

    def _probs_head(self, q, k, h):
        # q, k: (B, 1, T, D) for head h; same math as _probs but with that head's slope only
        T = q.shape[2]
        if self.attn_scale == 'adatemp' and h >= self.n_head - self.n_scaled:
            # materialised reference of the training path (forward leaves q unscaled on this path)
            causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
            if self.nope_cap > 0:
                causal = causal & torch.ones(T, T, dtype=torch.bool, device=q.device).triu(-(self.nope_cap - 1))
            with torch.autocast(q.device.type, enabled=False):
                s = (q.float() @ k.float().transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
                return adaptive_temperature_softmax(s, causal)
        s = (q.float() @ k.float().transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        if self.pos_emb_mode == 'nape':
            s = s + nape_bias(self.nape_slopes[h:h + 1], T, q.device, torch.float32)
        causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
        is_nope = ((self.pos_emb_mode == 'nape' and float(self.nape_slopes[h]) == 0.0)
                   or (self.pos_emb_mode in ('rope', 'lerope') and h >= self.pe_n_heads))
        if self.nope_cap > 0 and is_nope:
            causal = causal & torch.ones(T, T, dtype=torch.bool, device=q.device).triu(-(self.nope_cap - 1))
        s = s.masked_fill(~causal, float('-inf') if self.attn_type in ('softmax', 'entmax') else -1e30)
        if self.attn_type == 'softmax':
            return F.softmax(s, dim=-1)
        if self.attn_type == 'entmax':
            return _entmax_bisect(s, alpha=self.entmax_alpha, dim=-1, n_iter=50)
        if self.head_q is not None or self.head_window is not None:
            # per-head q / d as tensors (differentiable: used by the q/d gradient probe)
            hq = self.head_q[h] if self.head_q is not None else torch.tensor(self.stieltjes_q, device=s.device)
            hd = self.head_window[h] if self.head_window is not None else torch.tensor(self.stieltjes_window or 0.0, device=s.device)
            return stieltjes_normalize_qd(s, hq, hd, num_iter=self.stieltjes_num_iter)
        return stieltjes_normalize(s, q=self.stieltjes_q, num_iter=self.stieltjes_num_iter, window=self.stieltjes_window)

    def _head_stats(self, p):
        # p: (B, 1, T, T) fp32, causal. Scalars per stat: mean over all rows and over last-quarter rows.
        T = p.shape[-1]
        ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)              # (B,1,T)
        nnz = (p > 0).sum(-1).float()
        pmax = p.amax(-1)
        tail = slice(3 * T // 4, T)
        out = {k: v.mean().cpu() for k, v in (('entropy', ent), ('support', nnz), ('pmax', pmax))}
        out.update({k + '_tail': v[:, :, tail].mean().cpu() for k, v in (('entropy', ent), ('support', nnz), ('pmax', pmax))})
        return out

    def forward(self, x, rope=None, past_kv=None, use_cache=False):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)
        pos_offset = 0 if past_kv is None else past_kv[0].shape[2]

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.pos_emb_mode in ('rope', 'lerope') and self.pe_n_heads > 0:
            if rope is None:
                inv_freq = rope_base_inv_freq(self.head_dim, self.rope_base, device=q.device)
                freqs = torch.outer(torch.arange(pos_offset, pos_offset + T, device=q.device, dtype=torch.float32), inv_freq)
                cos = freqs.cos().view(1, 1, T, -1)
                sin = freqs.sin().view(1, 1, T, -1)
            else:
                cos, sin = rope
            if self.pe_n_heads == self.n_head:
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)
            else:
                n_pe = self.pe_n_heads
                q = torch.cat((apply_rope(q[:, :n_pe], cos, sin), q[:, n_pe:]), dim=1)
                k = torch.cat((apply_rope(k[:, :n_pe], cos, sin), k[:, n_pe:]), dim=1)
        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        present = (k, v) if use_cache else None
        eager = self.collect_stats or self.force_per_head
        if self.attn_scale in ('as', 'ssmax') or (self.attn_scale == 'adatemp' and not eager):
            q = self._apply_scale(q, x, k, pos_offset=pos_offset)
        if self.capture_qk:
            self.last_qk = (q.detach(), k.detach())

        if past_kv is not None:
            # Incremental KV-cache decode (T_q << T_total): O(T_q * T_total) exact fp32 map over cached K/V.
            T_tot = k.shape[2]
            with torch.autocast(q.device.type, enabled=False):
                s = (q.float() @ k.float().transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
                q_pos = torch.arange(pos_offset, pos_offset + T, device=q.device)
                k_pos = torch.arange(T_tot, device=q.device)
                if self.pos_emb_mode == 'nape':
                    diff = (k_pos[None, :] - q_pos[:, None]).clamp(max=0).float()
                    s = s + self.nape_slopes.float().view(1, -1, 1, 1) * diff.view(1, 1, T, T_tot)
                if T > 1:
                    causal = k_pos[None, :] <= q_pos[:, None]
                    s = s.masked_fill(~causal.view(1, 1, T, T_tot),
                                      float('-inf') if self.attn_type in ('softmax', 'entmax') else -1e30)
                if self.attn_type == 'softmax':
                    att = F.softmax(s, dim=-1)
                elif self.attn_type == 'entmax':
                    att = _entmax_bisect(s, alpha=self.entmax_alpha, dim=-1, n_iter=20)
                else:
                    att = stieltjes_normalize(s, q=self.stieltjes_q, num_iter=self.stieltjes_num_iter,
                                              window=self.stieltjes_window)
            y = att.to(v.dtype) @ v
        elif eager:
            # materialised eager path, one head at a time (a 16k x 16k fp32 map is 1 GB per head)
            ys, stats = [], []
            for h in range(self.n_head):
                att = self._probs_head(q[:, h:h + 1], k[:, h:h + 1], h)
                if self.collect_stats:
                    stats.append(self._head_stats(att.detach()))
                ys.append(att.to(v.dtype) @ v[:, h:h + 1])
                del att
            y = torch.cat(ys, dim=1)
            if self.collect_stats:
                self.last_stats = {key: torch.stack([s[key] for s in stats]) for key in stats[0]}
        elif self.attn_type in ('stieltjes', 'entmax') and (self.stieltjes_impl == 'eager' or not q.is_cuda):
            att = self._probs(q, k)
            y = self.attn_dropout(att).to(v.dtype) @ v
        elif self.attn_type == 'entmax':
            slopes = self.nape_slopes if self.pos_emb_mode == 'nape' else None
            y = _entmax_fused(q, k, v, self.entmax_alpha, self.entmax_niter, slopes)
        elif self.attn_type == 'stieltjes':
            slopes = self.nape_slopes if self.pos_emb_mode == 'nape' else None
            y = _stieltjes_fused(q, k, v, 1.0 / math.sqrt(self.head_dim), self.stieltjes_q,
                                 self.stieltjes_num_iter, self.stieltjes_window, slopes)
        elif self.pos_emb_mode == 'nape':
            if (not self.training) and q.is_cuda and triton is not None and T > self.softmax_streaming_threshold:
                # O(T)-memory fused causal FlashAttention-2 with NAPE/ALiBi slopes (avoids O(T^2) nape_bias OOM > 16k)
                y = _softmax_nape_fused(q, k, v, 1.0 / math.sqrt(self.head_dim), self.nape_slopes)
            else:
                # softmax + NAPE: additive bias with the causal -inf folded in (mem-efficient SDPA backend)
                mask = nape_bias(self.nape_slopes, T, q.device, q.dtype, causal_fill=float('-inf'))
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0)
        elif self.flash:
            # efficient attention using Flash Attention CUDA kernels
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            # manual implementation of attention (stock nanoGPT path, learned positions + softmax only)
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        if use_cache:
            return y, present
        return y

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x, rope=None, past_kv=None, use_cache=False):
        if use_cache:
            a, present = self.attn(self.ln_1(x), rope=rope, past_kv=past_kv, use_cache=True)
            x = x + a
            x = x + self.mlp(self.ln_2(x))
            return x, present
        x = x + self.attn(self.ln_1(x), rope=rope)
        x = x + self.mlp(self.ln_2(x))
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster
    attn_type: str = 'softmax'      # 'softmax' | 'stieltjes' | 'entmax'
    entmax_alpha: float = 1.5       # alpha-entmax (AdaSplash kernel; eager entmax_bisect for stats)
    entmax_niter: int = 10          # AdaSplash Halley-bisection iterations for tau
    pos_emb: str = 'learned'        # 'learned' | 'nape' | 'rope' | 'lerope' (or 'rope_r<N>' / 'lerope_r<N>')
    pe_n_heads: int = -1            # -1: n_head//2 for nape, n_head for rope/lerope; >=0: explicit PE head count
    rope_base: float = 10000.0      # RoPE / LeRoPE base frequency theta
    nape_slope_type: str = 'linear' # 'linear' (1/h) | 'exp' (2^-8h/n_alibi, original ALiBi)
    stieltjes_q: float = 4.0
    stieltjes_window: float = 0.0   # d; 0 = dense
    stieltjes_num_iter: int = 30
    stieltjes_impl: str = 'triton'  # 'triton' | 'eager'
    attn_scale: str = 'none'        # 'none' | 'as' | 'ssmax' | 'adatemp' (or 'qkn' / '<mode>_qkn' CLI shorthands)
    attn_scale_zero_init: float = 0.0  # >0: zero-init the AS projections, scaler = 1 + eps at step 0
    qk_norm: bool = False           # per-head RMSNorm on Q and K before RoPE/AS/attention

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config
        self.pos_emb_mode, self.pe_n_heads = parse_pos_emb(config.pos_emb, config.n_head, config.pe_n_heads)
        head_dim = config.n_embd // config.n_head
        if self.pos_emb_mode in ('rope', 'lerope'):
            self.register_buffer('rope_base_inv_freq', rope_base_inv_freq(head_dim, config.rope_base), persistent=False)
        if self.pos_emb_mode == 'lerope':
            # shared across all layers and heads (arXiv 2607.10134); 1D -> automatically no weight decay
            self.lerope_alpha = nn.Parameter(torch.zeros(head_dim // 2, dtype=torch.float32))

        mods = dict(wte = nn.Embedding(config.vocab_size, config.n_embd))
        if self.pos_emb_mode == 'learned':
            mods['wpe'] = nn.Embedding(config.block_size, config.n_embd)
        self.transformer = nn.ModuleDict(dict(
            **mods,
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # with weight tying when using torch.compile() some warnings get generated:
        # "UserWarning: functional_call was passed multiple values for tied weights.
        # This behavior is deprecated and will be an error in future versions"
        # not 100% sure what this is, so far seems to be harmless. TODO investigate
        self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))
        for block in self.transformer.h:
            block.attn.reset_scale_params()

        # report number of parameters
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding and 'wpe' in self.transformer:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _rope_cos_sin(self, t, device, pos_offset=0):
        if self.pos_emb_mode not in ('rope', 'lerope') or self.pe_n_heads == 0:
            return None
        inv_freq = self.rope_base_inv_freq.float()
        if self.pos_emb_mode == 'lerope':
            inv_freq = inv_freq * torch.exp(self.lerope_alpha.float().clamp(-20.0, 20.0))
        pos = torch.arange(pos_offset, pos_offset + t, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        return freqs.cos().view(1, 1, t, -1), freqs.sin().view(1, 1, t, -1)

    def forward_kv(self, idx, past_kvs=None):
        """Inference forward with KV cache. Returns (last_token_logits, new_past_kvs)."""
        device = idx.device
        b, t = idx.size()
        pos_offset = 0 if past_kvs is None else past_kvs[0][0].shape[2]
        tok_emb = self.transformer.wte(idx)
        if self.pos_emb_mode == 'learned':
            assert pos_offset + t <= self.config.block_size, f"seq len {pos_offset + t} > block_size {self.config.block_size}"
            pos = torch.arange(pos_offset, pos_offset + t, dtype=torch.long, device=device)
            tok_emb = tok_emb + self.transformer.wpe(pos)
        rope = self._rope_cos_sin(t, device, pos_offset=pos_offset)
        x = self.transformer.drop(tok_emb)
        new_kvs = []
        for i, block in enumerate(self.transformer.h):
            pkv = None if past_kvs is None else past_kvs[i]
            x, nkv = block(x, rope=rope, past_kv=pkv, use_cache=True)
            new_kvs.append(nkv)
        x = self.transformer.ln_f(x)
        return self.lm_head(x[:, [-1], :]), new_kvs

    def forward(self, idx, targets=None, return_all_logits=False):
        device = idx.device
        b, t = idx.size()
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        if self.pos_emb_mode == 'learned':
            assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
            pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)
            tok_emb = tok_emb + self.transformer.wpe(pos) # position embeddings of shape (t, n_embd)
        # NAPE / RoPE / LeRoPE: no absolute position table, so t may exceed block_size (length-extrapolation eval)
        rope = self._rope_cos_sin(t, device)
        x = self.transformer.drop(tok_emb)
        for block in self.transformer.h:
            x = block(x, rope=rope)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        elif return_all_logits:
            logits = self.lm_head(x)
            loss = None
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss

    def crop_block_size(self, block_size):
        # model surgery to decrease the block size if necessary
        # e.g. we may load the GPT2 pretrained model checkpoint (block size 1024)
        # but want to use a smaller block size for some smaller, simpler model
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        if 'wpe' not in self.transformer:
            return
        self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                block.attn.bias = block.attn.bias[:,:,:block_size,:block_size]

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        override_args = override_args or {} # default to empty dict
        # only dropout can be overridden see more notes below
        assert all(k == 'dropout' for k in override_args)
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        config_args['bias'] = True # always True for GPT model checkpoints
        # we can override the dropout rate, if desired
        if 'dropout' in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args['dropout'] = override_args['dropout']
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS """
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        flops_achieved = flops_per_iter * (1.0/dt) # per second
        flops_promised = 312e12 # A100 GPU bfloat16 peak flops is 312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
