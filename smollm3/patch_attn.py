"""Monkey-patch SmolLM3-3B-Base attention layers with windowed Stieltjes or AdaSplash 1.5-entmax (+ optional AS scale).

Supports:
- Fused Triton Stieltjes (`stieltjes/triton_stieltjes.py`) and AdaSplash entmax (`stieltjes/adasplash_entmax.py`)
  on square causal prefill / training (GQA 4->16 via repeat_kv).
- Exact pure-PyTorch Stieltjes & closed-form 1.5-entmax decode helpers (`N_q=1, N_k=T` with KV cache) and general masked/eager fallback.
- Zero-init adaptive length scale (`aswstieltjes`, `asentmax`): `scaler = 1 + softplus(beta(x)) * log(pos + 2) ** (2 * tanh(gamma(x)))`.
- Chunked `lm_head` + cross-entropy loss (with gradient checkpointing during training) to avoid 128k-vocab fp32 OOM.
- Tail-query score-gap and attention-support diagnostics (O(64 * T_k) memory, safe up to T=64k).
"""
from __future__ import annotations

import json
import math
import os
import types
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from stieltjes.stieltjes_eager import _solve_lambda, _window_c, stieltjes_normalize
from stieltjes.triton_stieltjes import stieltjes_attention, stieltjes_solver_residual
try:
    from stieltjes.adasplash_entmax import sparse_attn as adasplash_sparse_attn
except Exception:
    adasplash_sparse_attn = None

VALID_MODES = ("softmax", "wstieltjes", "aswstieltjes", "entmax", "asentmax")


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads from (B, H_kv, T, D) to (B, H_kv * n_rep, T, D)."""
    if n_rep == 1:
        return hidden_states
    b, n_kv, slen, d = hidden_states.shape
    return hidden_states[:, :, None, :, :].expand(b, n_kv, n_rep, slen, d).reshape(b, n_kv * n_rep, slen, d)


def get_nope_layer_indices(config) -> list[int]:
    """Return layer indices where SmolLM3 uses NoPE (`no_rope_layers[i] == 0`)."""
    no_rope = getattr(config, "no_rope_layers", None)
    if no_rope is None:
        interval = getattr(config, "no_rope_layer_interval", 4)
        no_rope = [0 if (i + 1) % interval == 0 else 1 for i in range(config.num_hidden_layers)]
    return [i for i, use_rope in enumerate(no_rope) if int(use_rope) == 0]


def resolve_target_layers(config, layers: str | Iterable[int]) -> list[int]:
    if isinstance(layers, str):
        if layers == "nope9":
            return get_nope_layer_indices(config)
        if layers == "all36" or layers == "all":
            return list(range(config.num_hidden_layers))
        return [int(x) for x in layers.split(",") if x.strip()]
    return [int(x) for x in layers]


def _unwrap_smollm3_for_causal_lm(model):
    """Return the underlying SmolLM3ForCausalLM whether `model` is raw or PEFT-wrapped."""
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model
    return model


def _get_decoder_layers(model):
    base = _unwrap_smollm3_for_causal_lm(model)
    return base.model.layers


def _apply_mask_for_stieltjes(scores: torch.Tensor, attention_mask: Optional[torch.Tensor],
                              t_q: int, t_k: int) -> torch.Tensor:
    """Apply causal or explicit HF attention_mask, filling masked entries with -1e30."""
    if attention_mask is not None:
        m = attention_mask[..., :t_k]
        if m.dtype == torch.bool:
            return scores.masked_fill(~m, -1e30)
        masked = m < -1e4
        return torch.where(masked, torch.full_like(scores, -1e30), scores + m.to(scores.dtype))
    if t_q == 1:
        # Single-token decode step attends to all T_k cached keys (all <= current position).
        return scores
    offset = t_k - t_q
    q_idx = torch.arange(offset, offset + t_q, device=scores.device)[:, None]
    k_idx = torch.arange(t_k, device=scores.device)[None, :]
    causal = k_idx <= q_idx
    return scores.masked_fill(~causal.view(1, 1, t_q, t_k), -1e30)


def stieltjes_eager_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    sm_scale: float,
    stieltjes_q: float = 3.0,
    stieltjes_window: Optional[float] = 2.0,
    num_iter: int = 30,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact fp32 Stieltjes attention for decode (`T_q=1`), non-square, or masked inputs.

    Inputs: query `(B, H, T_q, D)`, key/value `(B, H, T_k, D)` (already GQA-repeated).
    Returns: `(B, H, T_q, D)` in `query.dtype`.
    """
    t_q, t_k = query.shape[2], key.shape[2]
    scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * float(sm_scale)
    scores = _apply_mask_for_stieltjes(scores, attention_mask, t_q, t_k)

    if not torch.is_grad_enabled() and t_q == 1:
        # Fast uncompiled decode path: avoids torch.compile dynamic-shape churn as T_k grows by 1 per token.
        c = _window_c(float(stieltjes_q), stieltjes_window)
        x = scores - scores.max(dim=-1, keepdim=True).values
        lam = _solve_lambda(x, float(stieltjes_q), c, num_iter=max(30, int(num_iter)), eps=eps)
        inv = (lam - x).clamp(min=eps).reciprocal()
        w = inv.pow(float(stieltjes_q)) - c
        on = torch.isfinite(scores) & (scores > -1e30) & (w > 0)
        w = torch.where(on, w, torch.zeros_like(w))
        probs = w / w.sum(dim=-1, keepdim=True).clamp(min=eps)
    else:
        probs = stieltjes_normalize(
            scores,
            q=float(stieltjes_q),
            num_iter=max(30, int(num_iter)),
            window=stieltjes_window,
            eps=eps,
        )
    out = torch.matmul(probs, value.float())
    return out.to(query.dtype)


def entmax15_normalize(scores: torch.Tensor) -> torch.Tensor:
    """Exact closed-form 1.5-entmax normalization along the last dimension (`p_j = [0.5*s_j - tau]_+^2`).

    Uses float64 cumulative moments over entries strictly inside the intrinsic window `(z - z_max > -1.0)`,
    matching `stieltjes/adasplash_entmax.py` (`alpha=1.5`) without external `entmax` dependency and without
    float32 cancellation at `T_k = 131,072`. Masked positions should be `<= -1e20` or `-inf`.
    """
    valid = torch.isfinite(scores) & (scores > -1e20)
    s_clean = torch.where(valid, scores.float(), torch.full_like(scores.float(), float("-inf")))
    z = 0.5 * s_clean
    z_max = z.max(dim=-1, keepdim=True).values
    z_max_safe = torch.where(torch.isfinite(z_max), z_max, torch.zeros_like(z_max))
    z_shift = z - z_max_safe
    z_sorted, _ = torch.sort(z_shift, dim=-1, descending=True)
    # Any key with z_sorted <= -1.0 can never lie in the support of 1.5-entmax (since sum (z_i - tau)^2 = 1 => tau >= -1).
    active = torch.isfinite(z_sorted) & (z_sorted > -1.0)
    z_s = torch.where(active, z_sorted, torch.zeros_like(z_sorted)).double()
    t_k = scores.shape[-1]
    ks = torch.arange(1, t_k + 1, device=scores.device, dtype=torch.float64).view(
        *([1] * (scores.dim() - 1)), t_k
    )
    s1 = z_s.cumsum(dim=-1)
    s2 = (z_s * z_s).cumsum(dim=-1)
    mean = s1 / ks
    var = (s2 / ks - mean * mean).clamp(min=0.0)
    disc = (1.0 / ks - var).clamp(min=0.0)
    tau_k = mean - torch.sqrt(disc)
    support = active & (tau_k < z_sorted.double()) & ((1.0 / ks) >= var - 1e-12)
    k_star = support.sum(dim=-1, keepdim=True).clamp(min=1) - 1
    tau = tau_k.gather(dim=-1, index=k_star).float()
    p = (z_shift - tau).clamp(min=0.0).pow(2)
    p = torch.where(valid, p, torch.zeros_like(p))
    return p / p.sum(dim=-1, keepdim=True).clamp(min=1e-12)


def entmax15_eager_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    sm_scale: float,
) -> torch.Tensor:
    """Exact fp32 1.5-entmax attention for decode (`T_q=1`), non-square, or masked inputs."""
    t_q, t_k = query.shape[2], key.shape[2]
    scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * float(sm_scale)
    scores = _apply_mask_for_stieltjes(scores, attention_mask, t_q, t_k)
    probs = entmax15_normalize(scores)
    out = torch.matmul(probs, value.float())
    return out.to(query.dtype)


def _compute_tail_diagnostics(
    q: torch.Tensor,
    k_rep: torch.Tensor,
    sm_scale: float,
    stieltjes_q: float,
    stieltjes_window: Optional[float],
    num_iter: int,
    n_sample_q: int = 64,
    collect_gaps: bool = False,
    collect_stats: bool = False,
    attn_family: str = "stieltjes",
) -> dict:
    """Sample up to `n_sample_q` queries from the last quarter of the sequence and compute
    score-gap quantiles and/or Stieltjes vs softmax support/entropy stats in O(n_sample_q * T_k)."""
    with torch.no_grad():
        _, _, t_q, _ = q.shape
        t_k = k_rep.shape[2]
        start = max(0, (3 * t_q) // 4)
        n = min(n_sample_q, t_q - start)
        if n <= 0:
            return {}
        q_pos = torch.linspace(start, t_q - 1, steps=n, device=q.device).round().long()
        q_sub = q[:, :, q_pos, :]  # (B, H, n, D)
        scores = torch.matmul(q_sub.float(), k_rep.float().transpose(-2, -1)) * float(sm_scale)
        offset = t_k - t_q
        k_idx = torch.arange(t_k, device=q.device)[None, :]
        causal = k_idx <= (offset + q_pos)[:, None]
        scores = scores.masked_fill(~causal.view(1, 1, n, t_k), -1e30)

        out = {}
        if collect_gaps:
            # Top-k gaps s_max - s_(k) for k in {2, 4, 8, 16, 32, 64} + softmax entropy & eff_support
            k_top = min(64, t_k)
            topv = torch.topk(scores, k=k_top, dim=-1).values  # (B, H, n, k_top)
            smax = topv[..., :1]
            gaps = smax - topv  # >= 0
            # Mask out positions where topv is -1e30 (shouldn't happen for tail queries at T>=256)
            valid_top = topv > -1e20
            gap_summary = {}
            for k in (2, 4, 8, 16, 32, 64):
                if k <= k_top:
                    g = gaps[..., k - 1][valid_top[..., k - 1]]
                    if g.numel() > 0:
                        gap_summary[f"gap_top{k}_median"] = float(g.median().item())
                        gap_summary[f"gap_top{k}_mean"] = float(g.mean().item())
                        gap_summary[f"gap_top{k}_p90"] = float(torch.quantile(g, 0.90).item())
            # Fraction of keys within d of s_max for candidate windows
            diff_all = smax - scores
            valid_all = scores > -1e20
            for d_cand in (1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0):
                cnt = ((diff_all <= d_cand) & valid_all).sum(dim=-1).float()
                gap_summary[f"keys_within_d{d_cand:g}_mean"] = float(cnt.mean().item())
                gap_summary[f"keys_within_d{d_cand:g}_median"] = float(cnt.median().item())
            # Softmax entropy & effective support on the same tail queries
            sm_scores = scores.masked_fill(~valid_all, float("-inf"))
            p_sm = F.softmax(sm_scores, dim=-1)
            ent_sm = -(p_sm * torch.log(p_sm.clamp_min(1e-30))).sum(dim=-1)
            gap_summary["softmax_entropy_mean"] = float(ent_sm.mean().item())
            gap_summary["softmax_pmax_mean"] = float(p_sm.amax(dim=-1).mean().item())
            gap_summary["softmax_eff_support"] = float(torch.exp(ent_sm).mean().item())
            out["gaps"] = gap_summary

        if collect_stats:
            if attn_family == "entmax":
                p = entmax15_normalize(scores)
            else:
                c = _window_c(float(stieltjes_q), stieltjes_window)
                x = scores - scores.max(dim=-1, keepdim=True).values
                lam = _solve_lambda(x, float(stieltjes_q), c, num_iter=max(30, int(num_iter)), eps=1e-6)
                inv = (lam - x).clamp(min=1e-6).reciprocal()
                w = inv.pow(float(stieltjes_q)) - c
                on = (scores > -1e20) & (w > 0)
                w = torch.where(on, w, torch.zeros_like(w))
                p = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            ent = -(p * torch.log(p.clamp_min(1e-30))).sum(dim=-1)
            nnz = (p > 0).sum(dim=-1).float()
            pmax = p.amax(dim=-1)
            out["stats"] = {
                "entropy_tail": ent.mean(dim=(0, 2)).cpu().tolist(),
                "support_tail": nnz.mean(dim=(0, 2)).cpu().tolist(),
                "pmax_tail": pmax.mean(dim=(0, 2)).cpu().tolist(),
            }
        return out


def _reset_scale_params(scale_beta: nn.Linear, scale_gamma: nn.Linear, eps: float):
    """Exact AS zero-init from model.py: scaler = 1 + eps for every query at step 0."""
    with torch.no_grad():
        scale_beta.weight.zero_()
        scale_gamma.weight.zero_()
        scale_gamma.bias.zero_()
        scale_beta.bias.fill_(math.log(math.expm1(float(eps))))


def _make_stieltjes_forward():
    """Return a bound-method-compatible forward replacement for SmolLM3Attention."""
    from transformers.models.smollm3.modeling_smollm3 import apply_rotary_pos_emb

    def stieltjes_attn_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values=None,
        cache_position: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        b, t_q = input_shape[0], input_shape[1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        if self.use_rope:
            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            cache_kwargs = {"cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        t_k = key_states.shape[2]
        cfg = self._stieltjes_cfg

        # Optional zero-init adaptive length scale on query states (exact position awareness for KV cache).
        if cfg["mode"] in ("aswstieltjes", "asentmax"):
            if cache_position is not None:
                log_pos = torch.log(cache_position.to(torch.float32) + 2.0).view(1, 1, t_q, 1)
            elif position_ids is not None:
                log_pos = torch.log(position_ids.to(torch.float32) + 2.0).view(b, 1, t_q, 1)
            else:
                offset = t_k - t_q
                pos = torch.arange(offset, offset + t_q, device=query_states.device, dtype=torch.float32)
                log_pos = torch.log(pos + 2.0).view(1, 1, t_q, 1)
            x_scale = hidden_states.to(self.scale_beta.weight.dtype)
            beta = F.softplus(self.scale_beta(x_scale).float()).view(b, t_q, -1, 1).transpose(1, 2)
            gamma = 2.0 * torch.tanh(self.scale_gamma(x_scale).float()).view(b, t_q, -1, 1).transpose(1, 2)
            scaler = (1.0 + beta * (log_pos ** gamma)).to(query_states.dtype)
            query_states = query_states * scaler

        # Optional per-head logit scale (or scalar logit_scale applied via sm_scale)
        head_scale = getattr(self, "stieltjes_head_scale", None)
        if head_scale is not None:
            query_states = query_states * head_scale.to(query_states.dtype).view(1, -1, 1, 1)

        k_rep = repeat_kv(key_states, self.num_key_value_groups)
        v_rep = repeat_kv(value_states, self.num_key_value_groups)
        logit_scale = float(cfg["logit_scale"])
        sm_scale = float(self.scaling) * logit_scale
        is_entmax = cfg["mode"] in ("entmax", "asentmax")
        sq = float(cfg["stieltjes_q"])
        window = cfg["stieltjes_window"]
        num_iter = int(cfg["stieltjes_num_iter"])
        entmax_alpha = float(cfg.get("entmax_alpha", 1.5))
        entmax_niter = int(cfg.get("entmax_niter", 10))

        # Optional diagnostics on sampled tail queries (works at T=64k in <20 MB)
        if getattr(self, "collect_score_gaps", False) or getattr(self, "collect_stats", False):
            self.last_diag = _compute_tail_diagnostics(
                query_states,
                k_rep,
                sm_scale=sm_scale,
                stieltjes_q=sq,
                stieltjes_window=window,
                num_iter=num_iter,
                collect_gaps=getattr(self, "collect_score_gaps", False),
                collect_stats=getattr(self, "collect_stats", False),
                attn_family="entmax" if is_entmax else "stieltjes",
            )

        use_triton = (
            query_states.is_cuda
            and not getattr(self, "force_eager", False)
            and t_q == t_k
            and t_q > 1
            and attention_mask is None
        )
        if is_entmax:
            can_adasplash = (
                use_triton
                and adasplash_sparse_attn is not None
                and (query_states.dtype in (torch.bfloat16, torch.float16) or query_states.shape[-1] <= 64)
            )
            if can_adasplash:
                q_in = query_states * logit_scale if logit_scale != 1.0 else query_states
                varlen = (
                    None
                    if (t_q & (t_q - 1)) == 0
                    else torch.full((b,), t_q, dtype=torch.int32, device=query_states.device)
                )
                attn_out = adasplash_sparse_attn(
                    q_in.contiguous(),
                    k_rep.contiguous(),
                    v_rep.contiguous(),
                    alpha=entmax_alpha,
                    is_causal=True,
                    varlen=varlen,
                    niter=entmax_niter,
                    alibi_slopes=None,
                )
            else:
                attn_out = entmax15_eager_attention(
                    query_states,
                    k_rep,
                    v_rep,
                    attention_mask=attention_mask,
                    sm_scale=sm_scale,
                )
        elif use_triton:
            attn_out = stieltjes_attention(
                query_states.contiguous(),
                k_rep.contiguous(),
                v_rep.contiguous(),
                causal=True,
                sm_scale=sm_scale,
                stieltjes_q=sq,
                num_iter=num_iter,
                window=window,
                alibi_slopes=None,
            )
            if getattr(self, "collect_residual", False):
                self.last_residual = stieltjes_solver_residual(
                    query_states.contiguous(),
                    k_rep.contiguous(),
                    v_rep.contiguous(),
                    causal=True,
                    sm_scale=sm_scale,
                    stieltjes_q=sq,
                    num_iter=num_iter,
                    window=window,
                    alibi_slopes=None,
                )
        else:
            attn_out = stieltjes_eager_attention(
                query_states,
                k_rep,
                v_rep,
                attention_mask=attention_mask,
                sm_scale=sm_scale,
                stieltjes_q=sq,
                stieltjes_window=window,
                num_iter=num_iter,
            )

        attn_output = attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, None

    return stieltjes_attn_forward


def patch_smollm3_attention(
    model,
    mode: str = "wstieltjes",
    layers: str | Iterable[int] = "nope9",
    stieltjes_q: float = 3.0,
    stieltjes_window: Optional[float] = 2.0,
    stieltjes_num_iter: int = 20,
    logit_scale: float = 1.0,
    as_zero_init: float = 0.05,
    entmax_alpha: float = 1.5,
    entmax_niter: int = 10,
) -> list[int]:
    """Patch target attention layers of a SmolLM3ForCausalLM in place.

    Returns the list of patched layer indices. When `mode == 'softmax'`, leaves the model
    untouched and returns `[]`.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode: {mode!r}")
    base = _unwrap_smollm3_for_causal_lm(model)
    cfg = base.config
    target_indices = resolve_target_layers(cfg, layers)
    window_val = None if (stieltjes_window is None or float(stieltjes_window) <= 0) else float(stieltjes_window)

    base._stieltjes_patch_meta = {
        "mode": mode,
        "layers": layers if isinstance(layers, str) else list(target_indices),
        "patched_indices": [] if mode == "softmax" else list(target_indices),
        "stieltjes_q": float(stieltjes_q),
        "stieltjes_window": window_val,
        "stieltjes_num_iter": int(stieltjes_num_iter),
        "logit_scale": float(logit_scale),
        "as_zero_init": float(as_zero_init),
        "entmax_alpha": float(entmax_alpha),
        "entmax_niter": int(entmax_niter),
    }

    if mode == "softmax":
        return []

    fwd_fn = _make_stieltjes_forward()
    num_heads = cfg.num_attention_heads
    hidden_size = cfg.hidden_size
    decoder_layers = _get_decoder_layers(base)
    for idx in target_indices:
        attn = decoder_layers[idx].self_attn
        attn._stieltjes_cfg = {
            "mode": mode,
            "stieltjes_q": float(stieltjes_q),
            "stieltjes_window": window_val,
            "stieltjes_num_iter": int(stieltjes_num_iter),
            "logit_scale": float(logit_scale),
            "as_zero_init": float(as_zero_init),
            "entmax_alpha": float(entmax_alpha),
            "entmax_niter": int(entmax_niter),
        }
        attn.force_eager = False
        attn.collect_score_gaps = False
        attn.collect_stats = False
        attn.collect_residual = False
        attn.last_diag = None
        attn.last_residual = None
        if mode in ("aswstieltjes", "asentmax"):
            dev = attn.q_proj.weight.device
            attn.scale_beta = nn.Linear(hidden_size, num_heads, bias=True, device=dev, dtype=torch.float32)
            attn.scale_gamma = nn.Linear(hidden_size, num_heads, bias=True, device=dev, dtype=torch.float32)
            _reset_scale_params(attn.scale_beta, attn.scale_gamma, eps=as_zero_init)
        attn.forward = types.MethodType(fwd_fn, attn)
    return target_indices


def set_patch_params(
    model,
    stieltjes_q: Optional[float] = None,
    stieltjes_window: Optional[float] = -1.0,
    logit_scale: Optional[float] = None,
    stieltjes_num_iter: Optional[int] = None,
) -> None:
    """Update Stieltjes hyperparameters on all already-patched layers in place."""
    base = _unwrap_smollm3_for_causal_lm(model)
    meta = getattr(base, "_stieltjes_patch_meta", None)
    if meta is None:
        return
    for idx in meta["patched_indices"]:
        attn = base.model.layers[idx].self_attn
        if stieltjes_q is not None:
            attn._stieltjes_cfg["stieltjes_q"] = float(stieltjes_q)
            meta["stieltjes_q"] = float(stieltjes_q)
        if stieltjes_window != -1.0:
            w = None if (stieltjes_window is None or float(stieltjes_window) <= 0) else float(stieltjes_window)
            attn._stieltjes_cfg["stieltjes_window"] = w
            meta["stieltjes_window"] = w
        if logit_scale is not None:
            attn._stieltjes_cfg["logit_scale"] = float(logit_scale)
            meta["logit_scale"] = float(logit_scale)
        if stieltjes_num_iter is not None:
            attn._stieltjes_cfg["stieltjes_num_iter"] = int(stieltjes_num_iter)
            meta["stieltjes_num_iter"] = int(stieltjes_num_iter)


def get_stieltjes_extra_params(model) -> list[nn.Parameter]:
    """Return trainable parameters added by Stieltjes patching (e.g. AS scale_beta/scale_gamma)."""
    base = _unwrap_smollm3_for_causal_lm(model)
    meta = getattr(base, "_stieltjes_patch_meta", None)
    if meta is None:
        return []
    params = []
    for idx in meta["patched_indices"]:
        attn = base.model.layers[idx].self_attn
        for name in ("scale_beta", "scale_gamma"):
            mod = getattr(attn, name, None)
            if mod is not None:
                for p in mod.parameters():
                    params.append(p)
    return params


def save_stieltjes_extras(model, out_dir: str) -> None:
    """Save patch metadata and any extra Stieltjes parameters (AS scale) atomically into `out_dir`."""
    os.makedirs(out_dir, exist_ok=True)
    base = _unwrap_smollm3_for_causal_lm(model)
    meta = getattr(base, "_stieltjes_patch_meta", {"mode": "softmax", "patched_indices": []})
    meta_tmp = os.path.join(out_dir, "stieltjes_patch.json.tmp")
    meta_dst = os.path.join(out_dir, "stieltjes_patch.json")
    with open(meta_tmp, "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(meta_tmp, meta_dst)
    sd = {}
    for idx in meta.get("patched_indices", []):
        attn = base.model.layers[idx].self_attn
        for name in ("scale_beta", "scale_gamma"):
            mod = getattr(attn, name, None)
            if mod is not None:
                for k, v in mod.state_dict().items():
                    sd[f"layer_{idx}.{name}.{k}"] = v.detach().cpu()
    if sd:
        pt_tmp = os.path.join(out_dir, "stieltjes_extras.pt.tmp")
        pt_dst = os.path.join(out_dir, "stieltjes_extras.pt")
        torch.save(sd, pt_tmp)
        os.replace(pt_tmp, pt_dst)


def load_stieltjes_extras(model, out_dir: str) -> dict:
    """Load `stieltjes_patch.json`, apply patching, and restore `stieltjes_extras.pt` if present."""
    patch_path = os.path.join(out_dir, "stieltjes_patch.json")
    with open(patch_path) as f:
        meta = json.load(f)
    if meta["mode"] != "softmax":
        patch_smollm3_attention(
            model,
            mode=meta["mode"],
            layers=meta["patched_indices"],
            stieltjes_q=meta["stieltjes_q"],
            stieltjes_window=meta["stieltjes_window"],
            stieltjes_num_iter=meta["stieltjes_num_iter"],
            logit_scale=meta.get("logit_scale", 1.0),
            as_zero_init=meta.get("as_zero_init", 0.05),
            entmax_alpha=meta.get("entmax_alpha", 1.5),
            entmax_niter=meta.get("entmax_niter", 10),
        )
    extras_path = os.path.join(out_dir, "stieltjes_extras.pt")
    if os.path.exists(extras_path):
        sd = torch.load(extras_path, map_location="cpu", weights_only=True)
        base = _unwrap_smollm3_for_causal_lm(model)
        for idx in meta["patched_indices"]:
            attn = base.model.layers[idx].self_attn
            for name in ("scale_beta", "scale_gamma"):
                mod = getattr(attn, name, None)
                if mod is not None:
                    prefix = f"layer_{idx}.{name}."
                    sub = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
                    if sub:
                        mod.load_state_dict(sub)
    return meta


def _chunk_ce_sum(h_chunk: torch.Tensor, y_chunk: torch.Tensor, lm_head_weight: torch.Tensor) -> torch.Tensor:
    logits = F.linear(h_chunk, lm_head_weight)
    return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y_chunk.reshape(-1), reduction="sum")


def chunked_lm_head_ce(
    model,
    input_ids: torch.Tensor,
    targets: Optional[torch.Tensor] = None,
    chunk_size: int = 2048,
    return_per_token: bool = False,
):
    """Compute LM cross-entropy loss with chunked `lm_head` projection along sequence length.

    Avoids materializing `(B, T, 128256)` fp32 logits (~33 GB at T=64k).
    - If `targets is None`: predicts `input_ids[:, 1:]` from `input_ids[:, :-1]` (passing full
      `input_ids[:, :-1]` through the transformer, or passing `input_ids` and slicing `hidden[:, :-1]`).
    - When `targets is not None`: expects `targets.shape == input_ids.shape` (aligned per position).
    - During training (`torch.is_grad_enabled()`), checkpoints each chunk so peak logits memory
      stays at 1 chunk during both forward and backward.
    """
    base = _unwrap_smollm3_for_causal_lm(model)
    if targets is None:
        x = input_ids[:, :-1]
        y = input_ids[:, 1:]
    else:
        x = input_ids
        y = targets

    # Call the transformer backbone (preserving PEFT hooks on layers inside base.model).
    outputs = base.model(input_ids=x, use_cache=False)
    hidden = outputs.last_hidden_state  # (B, T, hidden_size)
    lm_head = base.lm_head
    assert lm_head.bias is None, "Expected SmolLM3 lm_head to have bias=None"

    b, t, _ = hidden.shape
    if return_per_token:
        nll = torch.empty((b, t), dtype=torch.float32, device=hidden.device)
        for s in range(0, t, chunk_size):
            e = min(t, s + chunk_size)
            logits = lm_head(hidden[:, s:e, :])
            chunk_nll = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                y[:, s:e].reshape(-1),
                reduction="none",
            ).view(b, e - s)
            nll[:, s:e] = chunk_nll
        return nll.mean(), nll

    total_tokens = b * t
    loss_sum = torch.zeros((), dtype=torch.float32, device=hidden.device)
    use_ckpt = torch.is_grad_enabled() and hidden.requires_grad
    for s in range(0, t, chunk_size):
        e = min(t, s + chunk_size)
        h_c = hidden[:, s:e, :]
        y_c = y[:, s:e]
        if use_ckpt:
            loss_sum = loss_sum + grad_checkpoint(_chunk_ce_sum, h_c, y_c, lm_head.weight, use_reentrant=False)
        else:
            loss_sum = loss_sum + _chunk_ce_sum(h_c, y_c, lm_head.weight)
    return loss_sum / total_tokens


@torch.no_grad()
def measure_native_nope_score_gaps(
    model,
    input_ids: torch.Tensor,
    layers: str | Iterable[int] = "nope9",
    n_sample_q: int = 64,
) -> dict[int, dict]:
    """Run an untouched softmax forward pass and collect tail-query score-gap stats on target layers.

    Does NOT alter the forward outputs of the model; restores original hooks before returning.
    """
    base = _unwrap_smollm3_for_causal_lm(model)
    target_indices = resolve_target_layers(base.config, layers)
    captured: dict[int, dict] = {}
    handles = []

    def _make_pre_hook(layer_idx: int, attn_mod):
        def _hook(_mod, args, kwargs):
            hidden_states = args[0] if len(args) > 0 else kwargs["hidden_states"]
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, attn_mod.head_dim)
            q = attn_mod.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            k = attn_mod.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            if attn_mod.use_rope:
                from transformers.models.smollm3.modeling_smollm3 import apply_rotary_pos_emb
                pos_emb = args[1] if len(args) > 1 else kwargs["position_embeddings"]
                q, k = apply_rotary_pos_emb(q, k, pos_emb[0], pos_emb[1])
            k_rep = repeat_kv(k, attn_mod.num_key_value_groups)
            diag = _compute_tail_diagnostics(
                q,
                k_rep,
                sm_scale=float(attn_mod.scaling),
                stieltjes_q=3.0,
                stieltjes_window=2.0,
                num_iter=30,
                n_sample_q=n_sample_q,
                collect_gaps=True,
                collect_stats=False,
            )
            captured[layer_idx] = diag.get("gaps", {})
        return _hook

    try:
        for idx in target_indices:
            attn_mod = base.model.layers[idx].self_attn
            handles.append(attn_mod.register_forward_pre_hook(_make_pre_hook(idx, attn_mod), with_kwargs=True))
        base.model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return captured

