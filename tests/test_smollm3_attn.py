"""Unit and parity tests for SmolLM3-3B-Base windowed Stieltjes attention & data pipeline.

Runs CPU tests always; runs CUDA / SmolLM3-3B-Base model tests when CUDA is available
(and `--model_checks` or `RUN_SMOLLM3_MODEL_TESTS=1` is set).
"""
from __future__ import annotations

import copy
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.models.smollm3.configuration_smollm3 import SmolLM3Config
from transformers.models.smollm3.modeling_smollm3 import SmolLM3ForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smollm3.eval_niah import greedy_generate_full_prefill, greedy_generate_kv
from smollm3.patch_attn import (
    chunked_lm_head_ce,
    entmax15_eager_attention,
    get_nope_layer_indices,
    measure_native_nope_score_gaps,
    patch_smollm3_attention,
    repeat_kv,
    stieltjes_eager_attention,
)
from stieltjes.adasplash_entmax import sparse_attn as adasplash_sparse_attn
from stieltjes.triton_stieltjes import stieltjes_attention


def _tiny_smollm3_config() -> SmolLM3Config:
    return SmolLM3Config(
        vocab_size=256,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=8,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,
        no_rope_layer_interval=4,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
        use_sliding_window=False,
    )


def test_nope_indices_and_patch_selection():
    cfg = SmolLM3Config(
        num_hidden_layers=36,
        no_rope_layer_interval=4,
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=4,
    )
    nope = get_nope_layer_indices(cfg)
    assert nope == [3, 7, 11, 15, 19, 23, 27, 31, 35], f"Unexpected NoPE indices: {nope}"

    tiny_cfg = _tiny_smollm3_config()
    m = SmolLM3ForCausalLM(tiny_cfg)
    patched = patch_smollm3_attention(m, mode="wstieltjes", layers="nope9", stieltjes_q=3.0, stieltjes_window=3.0)
    assert patched == [3, 7]
    for i in range(8):
        attn = m.model.layers[i].self_attn
        if i in (3, 7):
            assert hasattr(attn, "_stieltjes_cfg")
            assert attn.use_rope == 0
        else:
            assert not hasattr(attn, "_stieltjes_cfg")
            assert attn.use_rope == 1
    print("OK test_nope_indices_and_patch_selection")


def test_chunked_lm_head_ce_parity():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = _tiny_smollm3_config()
    m1 = SmolLM3ForCausalLM(cfg).to(dev)
    m2 = copy.deepcopy(m1)
    ids = torch.randint(0, cfg.vocab_size, (2, 73), device=dev)

    # Full forward + CE
    out_full = m1(input_ids=ids[:, :-1], use_cache=False)
    loss_full = F.cross_entropy(out_full.logits.float().reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1))
    loss_full.backward()

    # Chunked forward + CE with small chunk_size=19 (tests non-divisible chunks + grad checkpointing)
    loss_chunk = chunked_lm_head_ce(m2, ids, targets=None, chunk_size=19, return_per_token=False)
    loss_chunk.backward()

    assert abs(loss_full.item() - loss_chunk.item()) < 1e-5, (loss_full.item(), loss_chunk.item())
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2
        diff = (p1.grad - p2.grad).abs().max().item()
        assert diff < 1e-4, f"grad mismatch on {n1}: {diff}"

    # Per-token eval path
    with torch.no_grad():
        mean_l, per_tok = chunked_lm_head_ce(m2, ids, targets=None, chunk_size=19, return_per_token=True)
        assert per_tok.shape == (2, 72)
        assert abs(mean_l.item() - loss_full.item()) < 1e-5
    print("OK test_chunked_lm_head_ce_parity")


def test_tiny_kv_cache_decode_parity():
    """Verify KV-cached greedy decode matches full prefill for wstieltjes, aswstieltjes, entmax, asentmax, and all36."""
    torch.manual_seed(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = _tiny_smollm3_config()
    cfg._attn_implementation = "sdpa"
    for mode, layers in (
        ("wstieltjes", "nope9"),
        ("aswstieltjes", "nope9"),
        ("entmax", "nope9"),
        ("asentmax", "nope9"),
        ("wstieltjes", "all36"),
    ):
        m = SmolLM3ForCausalLM(cfg).to(dev).eval()
        patched = patch_smollm3_attention(
            m, mode=mode, layers=layers, stieltjes_q=3.0, stieltjes_window=3.0, as_zero_init=0.05
        )
        if mode in ("aswstieltjes", "asentmax"):
            # Perturb AS scale weights so log(pos+2)**gamma is non-trivial across positions!
            with torch.no_grad():
                for idx in patched:
                    a = m.model.layers[idx].self_attn
                    a.scale_beta.weight.normal_(0, 0.05)
                    a.scale_gamma.weight.normal_(0, 0.05)
        ids = torch.randint(0, cfg.vocab_size, (1, 48), device=dev)
        # Check last-step logits directly
        with torch.no_grad():
            cache = DynamicCache()
            o_pre = m.model(input_ids=ids[:, :-1], past_key_values=cache, use_cache=True)
            pos = torch.tensor([47], device=dev, dtype=torch.long)
            o_dec = m.model(
                input_ids=ids[:, -1:],
                past_key_values=cache,
                cache_position=pos,
                position_ids=pos.unsqueeze(0),
                use_cache=True,
            )
            o_full = m.model(input_ids=ids, use_cache=False)
            max_diff = (o_dec.last_hidden_state[:, -1] - o_full.last_hidden_state[:, -1]).abs().max().item()
            assert max_diff < 5e-4, f"{mode}/{layers}: KV decode vs full prefill hidden diff={max_diff}"

            kv_toks, kv_logits = greedy_generate_kv(m, ids, max_new_tokens=10, return_step_logits=True)
            full_toks, full_logits = greedy_generate_full_prefill(m, ids, max_new_tokens=10, return_step_logits=True)
            assert kv_toks == full_toks, f"{mode}/{layers}: kv={kv_toks} != full={full_toks}"
            s1_diff = (kv_logits[1] - full_logits[1]).abs().max().item()
            assert s1_diff < 5e-4, f"{mode}/{layers}: step1 logit diff={s1_diff}"
        print(f"OK test_tiny_kv_cache_decode_parity ({mode}/{layers}, max_diff={max_diff:.2e}, s1_logit_diff={s1_diff:.2e})")


def test_gqa_triton_vs_eager_cuda():
    """Verify GQA (4 KV -> 16 Q, head_dim=128, bf16 & fp32) Triton vs eager forward + backward grads."""
    if not torch.cuda.is_available():
        print("SKIP test_gqa_triton_vs_eager_cuda (no CUDA)")
        return
    torch.manual_seed(42)
    B, H_q, H_kv, D = 1, 16, 4, 128
    n_rep = H_q // H_kv
    sm_scale = D ** -0.5

    for dtype in (torch.float32, torch.bfloat16):
        for T in (256, 1024):
            for window in (2.0, 4.0):
                q = (torch.randn(B, H_q, T, D, device="cuda", dtype=dtype) * 1.5).requires_grad_(True)
                k = (torch.randn(B, H_kv, T, D, device="cuda", dtype=dtype) * 1.5).requires_grad_(True)
                v = torch.randn(B, H_kv, T, D, device="cuda", dtype=dtype).requires_grad_(True)
                q2 = q.detach().clone().requires_grad_(True)
                k2 = k.detach().clone().requires_grad_(True)
                v2 = v.detach().clone().requires_grad_(True)

                o_tri = stieltjes_attention(
                    q.contiguous(),
                    repeat_kv(k, n_rep).contiguous(),
                    repeat_kv(v, n_rep).contiguous(),
                    causal=True,
                    sm_scale=sm_scale,
                    stieltjes_q=3.0,
                    num_iter=20,
                    window=window,
                )
                o_eag = stieltjes_eager_attention(
                    q2,
                    repeat_kv(k2, n_rep),
                    repeat_kv(v2, n_rep),
                    attention_mask=None,
                    sm_scale=sm_scale,
                    stieltjes_q=3.0,
                    stieltjes_window=window,
                    num_iter=30,
                )
                g = torch.randn_like(o_tri)
                o_tri.backward(g)
                o_eag.backward(g)

                def rel(a, b):
                    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()

                tol = 2e-3 if dtype == torch.float32 else 3e-2
                eo, eq, ek, ev = rel(o_tri, o_eag), rel(q.grad, q2.grad), rel(k.grad, k2.grad), rel(v.grad, v2.grad)
                assert eo < tol and eq < tol * 4 and ek < tol * 4 and ev < tol * 4, (
                    f"Mismatch {dtype} T={T} d={window}: out={eo:.2e} dq={eq:.2e} dk={ek:.2e} dv={ev:.2e}"
                )
                print(
                    f"OK GQA Triton vs eager {str(dtype)[6:]:8s} T={T:4d} d={window:.1f} "
                    f"out={eo:.1e} dq={eq:.1e} dk={ek:.1e} dv={ev:.1e}"
                )

    # Also verify AdaSplash 1.5-entmax GQA (4->16, D=128, bf16) vs pure-PyTorch entmax15_eager_attention
    # for power-of-2 (varlen=None), non-power-of-2 (384, e.g. 96k YaRN), and non-multiple-of-64 (73, e.g. LAMBADA)
    for T, use_vl in ((512, False), (384, True), (73, True)):
        q = (torch.randn(B, H_q, T, D, device="cuda", dtype=torch.bfloat16) * 1.5).requires_grad_(True)
        k = (torch.randn(B, H_kv, T, D, device="cuda", dtype=torch.bfloat16) * 1.5).requires_grad_(True)
        v = (torch.randn(B, H_kv, T, D, device="cuda", dtype=torch.bfloat16) * 1.5).requires_grad_(True)
        q2, k2, v2 = [x.detach().clone().requires_grad_(True) for x in (q, k, v)]
        vl = torch.full((B,), T, dtype=torch.int32, device="cuda") if use_vl else None
        o_tri = adasplash_sparse_attn(
            q.contiguous(),
            repeat_kv(k, n_rep).contiguous(),
            repeat_kv(v, n_rep).contiguous(),
            alpha=1.5,
            is_causal=True,
            varlen=vl,
            niter=10,
            alibi_slopes=None,
        )
        o_eag = entmax15_eager_attention(
            q2,
            repeat_kv(k2, n_rep),
            repeat_kv(v2, n_rep),
            attention_mask=None,
            sm_scale=sm_scale,
        )
        g = torch.randn_like(o_tri)
        o_tri.backward(g)
        o_eag.backward(g)

        def rel(a, b):
            return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()

        eo, eq, ek, ev = rel(o_tri, o_eag), rel(q.grad, q2.grad), rel(k.grad, k2.grad), rel(v.grad, v2.grad)
        assert eo < 2e-2 and eq < 3e-2 and ek < 3e-2 and ev < 3e-2, (
            f"Entmax15 mismatch T={T} vl={use_vl}: out={eo:.2e} dq={eq:.2e} dk={ek:.2e} dv={ev:.2e}"
        )
        print(
            f"OK GQA AdaSplash entmax15 bf16 T={T:4d} vl={str(use_vl):5s} "
            f"out={eo:.1e} dq={eq:.1e} dk={ek:.1e} dv={ev:.1e}"
        )


def test_real_smollm3_gen_check_and_data():
    """Run real SmolLM3-3B-Base KV-cache gen_check (20/20) and uint32 data tokenizer verification."""
    if not torch.cuda.is_available() or not os.environ.get("RUN_SMOLLM3_MODEL_TESTS"):
        print("SKIP test_real_smollm3_gen_check_and_data (set RUN_SMOLLM3_MODEL_TESTS=1 on CUDA)")
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from smollm3.eval_niah import run_gen_check

    model_id = os.environ.get("SMOLLM3_MODEL_ID", "HuggingFaceTB/SmolLM3-3B-Base")
    data_dir = os.environ.get("SMOLLM3_DATA_DIR", "/fs/scratch/PAS2836/jacktaylor/smollm3_data")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)

    # Verify zero GPT-2/SmolLM3 tokenizer mismatch on prepared uint32 files
    for fname in ("fineweb_val.bin", "arxiv_65536.bin", "pg19_65536.bin"):
        fpath = os.path.join(data_dir, fname)
        assert os.path.exists(fpath), f"Missing prepared data file: {fpath}"
        arr = np.memmap(fpath, dtype=np.uint32, mode="r")
        assert len(arr) > 65536
        assert int(arr[:100000].max()) < 128256, f"Token ID out of SmolLM3 vocab in {fname}"
        # Confirm decoded text looks like real UTF-8 English/LaTeX (not gibberish from GPT-2 IDs)
        sample = tok.decode(arr[:200].tolist())
        ascii_ratio = sum(32 <= ord(c) < 127 or c in "\n\t\r" for c in sample) / max(1, len(sample))
        assert ascii_ratio > 0.85, f"Suspicious decoded text in {fname} (ascii_ratio={ascii_ratio:.2f}): {sample[:120]!r}"
        print(f"OK data check {fname}: len={len(arr):,} max_id={int(arr[:100000].max())} ascii={ascii_ratio:.2f}")

    # Load real SmolLM3-3B-Base in bf16; measure native softmax bf16 SDPA baseline first,
    # then verify wstieltjes (eager + Triton) and aswstieltjes KV-cache decode parity.
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda().eval()
    haystack = np.memmap(os.path.join(data_dir, "pg19_65536.bin"), dtype=np.uint32, mode="r")

    gc_sm = run_gen_check(
        model, tok, haystack, n_checks=20, prompt_len=512, max_new_tokens=12, device="cuda", label="native_softmax_bf16"
    )
    assert gc_sm["passkey_matches"] == 20, f"native softmax passkey mismatch: {gc_sm}"
    assert gc_sm["step1_cos_sim_min"] is not None and gc_sm["step1_cos_sim_min"] > 0.999, f"softmax logit drift: {gc_sm}"

    patched = patch_smollm3_attention(
        model, mode="wstieltjes", layers="nope9", stieltjes_q=3.0, stieltjes_window=4.0, stieltjes_num_iter=20
    )
    # (a) Force eager on both prefill & decode (isolates KV-cache wiring from Triton-vs-eager bf16 rounding)
    for idx in patched:
        model.model.layers[idx].self_attn.force_eager = True
    gc_eag = run_gen_check(
        model, tok, haystack, n_checks=4, prompt_len=512, max_new_tokens=12, device="cuda", label="wstieltjes_eager_bf16"
    )
    assert gc_eag["passkey_matches"] == 4, f"wstieltjes eager passkey mismatch: {gc_eag}"
    assert gc_eag["step1_cos_sim_min"] is not None and gc_eag["step1_cos_sim_min"] > 0.9995, f"eager logit drift: {gc_eag}"

    # (b) Production path: Triton prefill + fp32 eager decode (20 trials)
    for idx in patched:
        model.model.layers[idx].self_attn.force_eager = False
    gc_res = run_gen_check(
        model, tok, haystack, n_checks=20, prompt_len=512, max_new_tokens=12, device="cuda", label="wstieltjes_triton_bf16"
    )
    assert gc_res["passkey_matches"] == 20, f"wstieltjes passkey agreement failed: {gc_res}"
    assert gc_res["step1_cos_sim_min"] is not None and gc_res["step1_cos_sim_min"] > 0.999, f"logit drift: {gc_res}"
    assert gc_res["matches"] >= 15, f"too many bf16 tie flips: {gc_res}"
    for m in gc_res["mismatches"]:
        assert m["margin_full"] < 0.5 and m["cos_at_div"] > 0.999, (
            f"Non-tie divergence detected (possible KV-cache bug): {m}"
        )

    # (c) Verify aswstieltjes (with non-trivial AS scale weights) KV-cache position awareness on real 3B bf16
    patch_smollm3_attention(
        model, mode="aswstieltjes", layers="nope9", stieltjes_q=3.0, stieltjes_window=4.0, stieltjes_num_iter=20, as_zero_init=0.05
    )
    torch.manual_seed(99)
    with torch.no_grad():
        for idx in patched:
            a = model.model.layers[idx].self_attn
            a.scale_beta.weight.normal_(0, 0.01)
            a.scale_gamma.weight.normal_(0, 0.01)
    gc_as = run_gen_check(
        model, tok, haystack, n_checks=4, prompt_len=512, max_new_tokens=12, device="cuda", label="aswstieltjes_triton_bf16"
    )
    assert gc_as["passkey_matches"] == 4, f"aswstieltjes passkey mismatch: {gc_as}"
    assert gc_as["step1_cos_sim_min"] is not None and gc_as["step1_cos_sim_min"] > 0.999, f"aswstieltjes logit drift: {gc_as}"
    print(
        f"OK real SmolLM3-3B-Base gen_check: softmax={gc_sm['matches']}/20 "
        f"wstieltjes={gc_res['matches']}/20 (passkey=20/20, cos_min={gc_res['step1_cos_sim_min']}) "
        f"aswstieltjes={gc_as['matches']}/4"
    )


def test_score_gaps_and_padded_batch_parity():
    """Verify native score-gap hook doesn't alter outputs and right-padded batch matches bs=1."""
    torch.manual_seed(7)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = _tiny_smollm3_config()
    cfg._attn_implementation = "sdpa"
    m = SmolLM3ForCausalLM(cfg).to(dev).eval()
    ids = torch.randint(1, cfg.vocab_size, (1, 64), device=dev)
    with torch.no_grad():
        h_ref = m.model(input_ids=ids, use_cache=False).last_hidden_state
        gaps = measure_native_nope_score_gaps(m, ids, layers="nope9", n_sample_q=16)
        h_after = m.model(input_ids=ids, use_cache=False).last_hidden_state
    assert set(gaps.keys()) == {3, 7}
    assert "gap_top2_median" in gaps[3] and "softmax_entropy_mean" in gaps[3]
    assert (h_ref - h_after).abs().max().item() == 0.0

    # Patch wstieltjes and verify padded batch vs unpadded bs=1
    patch_smollm3_attention(m, mode="wstieltjes", layers="nope9", stieltjes_q=3.0, stieltjes_window=3.0)
    s1 = torch.randint(1, cfg.vocab_size, (1, 20), device=dev)
    s2 = torch.randint(1, cfg.vocab_size, (1, 35), device=dev)
    batch = torch.zeros((2, 35), dtype=torch.long, device=dev)
    mask = torch.zeros((2, 35), dtype=torch.long, device=dev)
    batch[0, :20] = s1[0]
    mask[0, :20] = 1
    batch[1, :35] = s2[0]
    mask[1, :35] = 1
    with torch.no_grad():
        h1 = m.model(input_ids=s1, use_cache=False).last_hidden_state[0]
        h2 = m.model(input_ids=s2, use_cache=False).last_hidden_state[0]
        hb = m.model(input_ids=batch, attention_mask=mask, use_cache=False).last_hidden_state
    d1 = (h1 - hb[0, :20]).abs().max().item()
    d2 = (h2 - hb[1, :35]).abs().max().item()
    assert d1 < 1e-4 and d2 < 1e-4, f"Padded batch mismatch: d1={d1}, d2={d2}"
    print(f"OK test_score_gaps_and_padded_batch_parity (d1={d1:.1e}, d2={d2:.1e})")


def test_extras_roundtrip_and_mk_niah_prompt():
    """Verify save/load_stieltjes_extras preserves aswstieltjes weights and MK-NIAH prompt builder."""
    import random
    import tempfile
    import numpy as np
    from smollm3.eval_niah import build_niah_prompt
    from smollm3.patch_attn import load_stieltjes_extras, save_stieltjes_extras

    torch.manual_seed(11)
    cfg = _tiny_smollm3_config()
    cfg._attn_implementation = "sdpa"
    m1 = SmolLM3ForCausalLM(cfg).eval()
    patch_smollm3_attention(m1, mode="aswstieltjes", layers="nope9", stieltjes_q=3.0, stieltjes_window=8.0)
    with torch.no_grad():
        for idx in (3, 7):
            m1.model.layers[idx].self_attn.scale_beta.weight.normal_(0, 0.1)
            m1.model.layers[idx].self_attn.scale_gamma.weight.normal_(0, 0.1)

    m2 = SmolLM3ForCausalLM(cfg).eval()
    m2.load_state_dict(m1.state_dict(), strict=False)
    with tempfile.TemporaryDirectory() as tmp:
        save_stieltjes_extras(m1, tmp)
        meta = load_stieltjes_extras(m2, tmp)
    assert meta["mode"] == "aswstieltjes" and meta["stieltjes_window"] == 8.0
    ids = torch.randint(1, cfg.vocab_size, (1, 32))
    with torch.no_grad():
        y1 = m1(input_ids=ids).logits
        y2 = m2(input_ids=ids).logits
    assert (y1 - y2).abs().max().item() < 1e-6

    # Fake char-level tokenizer for CPU test of MK-NIAH prompt construction
    class _DummyTok:
        def encode(self, s, add_special_tokens=False):
            return [ord(c) for c in s]
        def decode(self, toks, skip_special_tokens=True):
            return "".join(chr(t) for t in toks)

    tok = _DummyTok()
    hay = np.full(10000, ord("a"), dtype=np.uint32)
    p0, pk0 = build_niah_prompt(hay, tok, target_len=2000, depth=0.5, trial_idx=3, rng=random.Random(7), n_distractors=0)
    assert len(p0) == 2000 and pk0 in tok.decode(p0)
    p8, pk8 = build_niah_prompt(hay, tok, target_len=2000, depth=0.5, trial_idx=3, rng=random.Random(7), n_distractors=8)
    dec8 = tok.decode(p8)
    assert len(p8) == 2000 and pk8 in dec8
    assert dec8.count("The special magic number for ") == 10  # 1 target + 8 distractors + 1 Answer prefix
    print("OK test_extras_roundtrip_and_mk_niah_prompt")


def test_lora_resume_parity_and_diag_nope():
    """Verify LoRA+aswstieltjes checkpoint/resume produces exact optimizer & loss parity, and diag_nope works."""
    import tempfile
    import numpy as np
    from smollm3.diag_nope import run_nope_diag

    cfg = _tiny_smollm3_config()
    cfg._attn_implementation = "sdpa"
    data = np.random.default_rng(123).integers(1, cfg.vocab_size, size=2048, dtype=np.uint32)

    # Always test diag_nope for softmax & aswstieltjes (no peft needed)
    with tempfile.TemporaryDirectory() as tmp:
        bin_path = os.path.join(tmp, "tiny.bin")
        data.tofile(bin_path)
        m_sm = SmolLM3ForCausalLM(cfg).eval()
        d_sm = run_nope_diag(m_sm, {"mode": "softmax"}, bin_path, doc_len=65, lengths=[32], n_docs=2, device="cpu")
        assert d_sm["lengths"]["32"]["mean_across_nope9"]["softmax_eff_support"] > 0
        patch_smollm3_attention(m_sm, mode="aswstieltjes", layers="nope9", stieltjes_q=3.0, stieltjes_window=4.0)
        d_as = run_nope_diag(m_sm, m_sm._stieltjes_patch_meta, bin_path, doc_len=65, lengths=[32], n_docs=2, device="cpu")
        assert d_as["lengths"]["32"]["mean_across_nope9"]["support_tail_mean"] > 0
        assert d_as["lengths"]["32"]["as_scaler_summary"]["scaler_4096_mean"] > 0.5

    try:
        from peft import LoraConfig, PeftModel, get_peft_model
        from smollm3.patch_attn import get_stieltjes_extra_params, load_stieltjes_extras
        from smollm3.train_lora import LORA_TARGETS, get_batch, save_checkpoint, set_rng_state, set_seed
    except ImportError:
        print("SKIP LoRA resume parity (peft not installed in this venv)")
        return

    for mode in ("wstieltjes", "aswstieltjes", "asentmax"):
        # Reference 4-step uninterrupted run
        set_seed(42)
        base_ref = SmolLM3ForCausalLM(cfg)
        base_init_sd = {k: v.clone() for k, v in base_ref.state_dict().items()}
        patch_smollm3_attention(base_ref, mode=mode, layers="nope9", stieltjes_q=3.0, stieltjes_window=4.0, as_zero_init=0.05)
        lora_cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM")
        m_ref = get_peft_model(base_ref, lora_cfg)
        for p_ex in get_stieltjes_extra_params(m_ref):
            p_ex.requires_grad_(True)
        params_ref = [p for p in m_ref.parameters() if p.requires_grad]
        opt_ref = torch.optim.AdamW(params_ref, lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)

        losses_ref = []
        cursor = 0
        for step in range(4):
            opt_ref.zero_grad(set_to_none=True)
            x, y, cursor = get_batch(data, 32, 1, "cpu", cursor=cursor)
            loss = chunked_lm_head_ce(m_ref, x, targets=y, chunk_size=16)
            loss.backward()
            opt_ref.step()
            losses_ref.append(float(loss.item()))

        # 2-step -> checkpoint -> resume -> 2-step run
        set_seed(42)
        base_a = SmolLM3ForCausalLM(cfg)
        base_a.load_state_dict(base_init_sd)
        patch_smollm3_attention(base_a, mode=mode, layers="nope9", stieltjes_q=3.0, stieltjes_window=4.0, as_zero_init=0.05)
        m_a = get_peft_model(base_a, lora_cfg)
        for p_ex in get_stieltjes_extra_params(m_a):
            p_ex.requires_grad_(True)
        params_a = [p for p in m_a.parameters() if p.requires_grad]
        opt_a = torch.optim.AdamW(params_a, lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)

        losses_res = []
        cursor_a = 0
        with tempfile.TemporaryDirectory() as tmp:
            for step in range(2):
                opt_a.zero_grad(set_to_none=True)
                x, y, cursor_a = get_batch(data, 32, 1, "cpu", cursor=cursor_a)
                loss = chunked_lm_head_ce(m_a, x, targets=y, chunk_size=16)
                loss.backward()
                opt_a.step()
                losses_res.append(float(loss.item()))
            save_checkpoint(m_a, opt_a, 2, cursor_a, 64, {"mode": mode}, tmp)

            # Reload from scratch into fresh base model
            base_b = SmolLM3ForCausalLM(cfg)
            base_b.load_state_dict(base_init_sd)
            load_stieltjes_extras(base_b, tmp)
            m_b = PeftModel.from_pretrained(base_b, tmp, is_trainable=True)
            for p_ex in get_stieltjes_extra_params(m_b):
                p_ex.requires_grad_(True)
            params_b = [p for p in m_b.parameters() if p.requires_grad]
            assert [tuple(p.shape) for p in params_b] == [tuple(p.shape) for p in params_a], (
                f"Trainable param order/shape mismatch on resume for {mode}"
            )
            opt_b = torch.optim.AdamW(params_b, lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
            st = torch.load(os.path.join(tmp, "trainer_state.pt"), map_location="cpu", weights_only=False)
            opt_b.load_state_dict(st["optimizer"])
            set_rng_state(st["rng"])
            cursor_b = int(st["cursor"])
            for step in range(2, 4):
                opt_b.zero_grad(set_to_none=True)
                x, y, cursor_b = get_batch(data, 32, 1, "cpu", cursor=cursor_b)
                loss = chunked_lm_head_ce(m_b, x, targets=y, chunk_size=16)
                loss.backward()
                opt_b.step()
                losses_res.append(float(loss.item()))

            # Also verify run_nope_diag on the resumed model
            bin_path = os.path.join(tmp, "tiny.bin")
            data.tofile(bin_path)
            m_b.eval()
            diag = run_nope_diag(m_b, base_b._stieltjes_patch_meta, bin_path, doc_len=65, lengths=[32], n_docs=2, device="cpu")
            assert "32" in diag["lengths"] and diag["lengths"]["32"]["mean_across_nope9"]["support_tail_mean"] > 0
            if mode in ("aswstieltjes", "asentmax"):
                assert "as_scaler_summary" in diag["lengths"]["32"]
                assert diag["lengths"]["32"]["as_scaler_summary"]["scaler_4096_mean"] > 0.5

        max_diff = max(abs(a - b) for a, b in zip(losses_ref, losses_res))
        assert max_diff < 1e-5, f"Resume loss mismatch for {mode}: ref={losses_ref} res={losses_res} diff={max_diff}"
    print("OK test_lora_resume_parity_and_diag_nope")


def test_merged_lora_eval_parity():
    """Verify merge_and_unload() + load_stieltjes_extras() matches unmerged PEFT for softmax & aswstieltjes."""
    try:
        from peft import LoraConfig, PeftModel, get_peft_model
        from smollm3.patch_attn import load_stieltjes_extras, save_stieltjes_extras
        from smollm3.train_lora import LORA_TARGETS
    except ImportError:
        print("SKIP test_merged_lora_eval_parity (peft not installed in this venv)")
        return
    import tempfile

    torch.manual_seed(17)
    cfg = _tiny_smollm3_config()
    cfg._attn_implementation = "sdpa"
    ids = torch.randint(1, cfg.vocab_size, (1, 32))
    lora_cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM")

    for mode, layers in (("softmax", "nope9"), ("aswstieltjes", "nope9"), ("asentmax", "nope9"), ("wstieltjes", "all36")):
        base = SmolLM3ForCausalLM(cfg).eval()
        init_sd = {k: v.clone() for k, v in base.state_dict().items()}
        if mode != "softmax":
            patch_smollm3_attention(base, mode=mode, layers=layers, stieltjes_q=3.0, stieltjes_window=4.0, as_zero_init=0.05)
        m_unmerged = get_peft_model(base, lora_cfg).eval()
        with torch.no_grad():
            for n, p in m_unmerged.named_parameters():
                if "lora_A" in n or "lora_B" in n:
                    p.normal_(0, 0.02)
            if mode in ("aswstieltjes", "asentmax"):
                for idx in (3, 7):
                    a = m_unmerged.base_model.model.model.layers[idx].self_attn
                    a.scale_beta.weight.normal_(0, 0.05)
                    a.scale_gamma.weight.normal_(0, 0.05)
            y_unmerged = m_unmerged(input_ids=ids).logits
            kv_unmerged = greedy_generate_kv(m_unmerged, ids, max_new_tokens=6)

        with tempfile.TemporaryDirectory() as tmp:
            m_unmerged.save_pretrained(tmp)
            save_stieltjes_extras(m_unmerged, tmp)

            # Replicate load_model_for_eval order: PeftModel -> merge_and_unload() -> load_stieltjes_extras()
            base2 = SmolLM3ForCausalLM(cfg).eval()
            base2.load_state_dict(init_sd)
            m_merged = PeftModel.from_pretrained(base2, tmp, is_trainable=False)
            m_merged = m_merged.merge_and_unload().eval()
            meta = load_stieltjes_extras(m_merged, tmp)
            assert meta["mode"] == mode
            with torch.no_grad():
                y_merged = m_merged(input_ids=ids).logits
                kv_merged = greedy_generate_kv(m_merged, ids, max_new_tokens=6)

        diff = (y_unmerged - y_merged).abs().max().item()
        assert diff < 1e-4, f"Merged vs unmerged logit mismatch for {mode}: {diff}"
        assert kv_unmerged == kv_merged, f"Merged vs unmerged KV decode mismatch for {mode}: {kv_unmerged} != {kv_merged}"
    print("OK test_merged_lora_eval_parity")


if __name__ == "__main__":
    test_nope_indices_and_patch_selection()
    test_chunked_lm_head_ce_parity()
    test_tiny_kv_cache_decode_parity()
    test_score_gaps_and_padded_batch_parity()
    test_extras_roundtrip_and_mk_niah_prompt()
    test_lora_resume_parity_and_diag_nope()
    test_merged_lora_eval_parity()
    test_gqa_triton_vs_eager_cuda()
    test_real_smollm3_gen_check_and_data()
    print("ALL SMOLLM3 TESTS PASSED")
