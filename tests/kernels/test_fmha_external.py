"""The external attention lanes: cuDNN, FlashAttention-3 and FlashInfer as ``fmha`` lanes.

``oasr.functionals.attention_external`` serves a call on a library only where
the library computes exactly what :func:`oasr.fmha` means -- top-left causal and
window diagonals, per-row ``[start, len)`` keys, zeros for an empty row.  So
every lane is checked three ways on one table of calls: it matches the SDPA
oracle where it serves, it refuses by name where it does not (a named backend
raises), and a tuning region naming it falls back to the untuned route
bit-exactly when a call is refused.

FlashAttention-3 and FlashInfer are optional libraries, declared in
``tests/assets.py`` (``FLASH_ATTN_3``, ``FLASHINFER``); cuDNN ships with torch.
"""

import math

import assets
import pytest
import torch
from helpers import FMHA_TOL, assert_graph_replay, ref_fmha

import oasr.functionals.attention as fa
import oasr.functionals.attention_external as ext
from oasr.jit import attention_select as S
from oasr.tune import database as db

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_ASSET = {"fa3": "FLASH_ATTN_3", "flashinfer": "FLASHINFER"}


def _sm() -> int:
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


def _need(lane: str) -> None:
    """Skip by design where the lane cannot exist, gate on its library, then insist."""
    if lane == "fa3" and _sm() != 90:
        pytest.skip("FlashAttention-3 is built for sm_90 only")
    if lane in _ASSET:
        assets.require(_ASSET[lane])
    why = ext.unavailable(lane)
    assert why is None, f"{lane} imports but cannot run: {why}"


# =============================================================================
# Calls
# =============================================================================


def _call(
    *,
    B=4,
    H=8,
    H_kv=8,
    T_q=128,
    T_k=128,
    D=64,
    lens=False,
    starts=False,
    page=0,
    causal=False,
    window=(-1, -1),
    bias=False,
    dtype=torch.bfloat16,
    seed=0,
):
    """``(fmha kwargs, oracle kwargs)`` for one call; the oracle's K/V are dense."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(B, H, T_q, D, device="cuda", dtype=dtype, generator=g)
    k = torch.randn(B, H_kv, T_k, D, device="cuda", dtype=dtype, generator=g)
    v = torch.randn(B, H_kv, T_k, D, device="cuda", dtype=dtype, generator=g)
    kw = {"softmax_scale": 1.0 / math.sqrt(D), "causal": causal}
    kw["window_left"], kw["window_right"] = window
    if lens or page:
        kw["cache_seqlens"] = torch.randint(
            T_k // 2, T_k + 1, (B,), device="cuda", dtype=torch.int32, generator=g
        )
    if starts:
        st = torch.randint(0, T_k // 4, (B,), device="cuda", dtype=torch.int32, generator=g)
        st[1] = kw["cache_seqlens"][1]  # an empty row: [len, len)
        kw["cache_seqstarts"] = st
    if bias:
        kw["attn_bias"] = (torch.randn(B, H, T_q, T_k, device="cuda", generator=g) * 2).to(dtype)
    ref = {"q": q, "k": k, "v": v, **kw}
    if page:
        per = T_k // page
        pool_k = torch.zeros(B * per + 1, page, H_kv, D, device="cuda", dtype=dtype)
        pool_v = torch.zeros_like(pool_k)
        table = (torch.randperm(B * per, device="cuda", generator=g) + 1).view(B, per).int()
        pool_k[table] = k.view(B, H_kv, per, page, D).permute(0, 2, 3, 1, 4)
        pool_v[table] = v.view(B, H_kv, per, page, D).permute(0, 2, 3, 1, 4)
        return {"q": q, "k": pool_k, "v": pool_v, "block_table": table, **kw}, ref
    return {"q": q, "k": k, "v": v, **kw}, ref


def _fmha(call, **kw):
    c = dict(call)
    return fa.fmha(c.pop("q"), c.pop("k"), c.pop("v"), **c, **kw)


def _oracle(ref):
    r = dict(ref)
    return ref_fmha(r.pop("q"), r.pop("k"), r.pop("v"), **r)


#: ``{case: (call args, {lane: words its refusal must contain})}``; an unlisted lane serves it.
CASES = {
    "dense": ({}, {}),
    "dense_fp16": ({"dtype": torch.float16}, {}),
    "gqa_d128": ({"H_kv": 2, "D": 128}, {}),
    "causal_self": ({"causal": True, "T_q": 160, "T_k": 160}, {}),
    "window_self": ({"window": (17, 5)}, {"flashinfer": "one-sided"}),
    "lens_cross": ({"T_q": 48, "T_k": 160, "lens": True}, {"flashinfer": "host"}),
    "starts_empty_row": (
        {"T_q": 48, "T_k": 160, "lens": True, "starts": True},
        {"flashinfer": "host"},
    ),
    "paged_chunk": ({"T_q": 16, "T_k": 320, "page": 16}, {"flashinfer": "host"}),
    "paged_step": (
        {"T_q": 1, "T_k": 320, "page": 16, "D": 128},
        {"cudnn": "single-query", "flashinfer": "host"},
    ),
    "dense_step": ({"T_q": 1, "T_k": 200, "H": 6, "H_kv": 6}, {"cudnn": "single-query"}),
    "bias": ({"T_q": 64, "T_k": 96, "bias": True}, {"fa3": "additive bias", "flashinfer": "bias"}),
    "causal_cross": (
        {"T_q": 16, "T_k": 64, "lens": True, "causal": True},
        {"fa3": "bottom-right", "flashinfer": "bottom-right"},
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("lane", ext.LANES)
def test_named_lane_serves_or_refuses_by_name(lane, case):
    _need(lane)
    args, refusals = CASES[case]
    call, ref = _call(**args)
    if lane in refusals:
        with pytest.raises(NotImplementedError, match=refusals[lane]):
            _fmha(call, backend=lane)
        return
    out = torch.full_like(call["q"], float("nan"))
    ret = _fmha(call, backend=lane, out=out)
    assert ret.data_ptr() == out.data_ptr()
    assert not out.isnan().any()
    torch.testing.assert_close(out, _oracle(ref).nan_to_num(0.0), **FMHA_TOL)
    if args.get("starts"):
        assert out[1].abs().max().item() == 0.0  # an empty row is zeros, as the fused lanes'


@pytest.mark.parametrize("lane", ext.LANES)
@pytest.mark.parametrize("extra", [{"window_chunk": 4}, {"window_offset": 8}])
def test_a_window_only_our_kernels_have_is_refused(lane, extra):
    """Before the library is asked: its own window argument would be the plain diagonal."""
    call, _ = _call(window=(16, 0))
    with pytest.raises(NotImplementedError, match="moves in chunks or starts at an offset"):
        _fmha(call, backend=lane, **extra)


def test_an_unknown_backend_names_every_lane():
    call, _ = _call()
    with pytest.raises(ValueError, match="flashinfer"):
        _fmha(call, backend="triton")


@pytest.mark.parametrize("lane", ext.LANES)
def test_graph_replay_recomputes(lane):
    """Captured once, the lane reads the captured buffers: no plan or copy pinned to data."""
    _need(lane)
    call, ref = _call(T_q=96, T_k=96)
    out = torch.empty_like(call["q"])

    def mutate():
        for name in ("q", "k", "v"):
            call[name].copy_(torch.randn_like(call[name]))

    assert_graph_replay(
        lambda: _fmha(call, backend=lane, out=out),
        out=out,
        mutate=mutate,
        expected=lambda: _oracle(ref),
        **FMHA_TOL,
    )


def test_flashinfer_plans_a_shape_once():
    _need("flashinfer")
    call, _ = _call(T_q=80, T_k=80, seed=4)
    _fmha(call, backend="flashinfer")
    n = len(ext._FI_WRAPPERS)
    _fmha(call, backend="flashinfer")
    assert len(ext._FI_WRAPPERS) == n


# =============================================================================
# Static refusals: what a tuning signature fixes
# =============================================================================


def _shape(**kw):
    base = {
        "dtype": "bfloat16",
        "head_dim": 64,
        "num_heads": 8,
        "num_kv_heads": 8,
        "mask": "none",
        "bias": False,
        "block_size": 0,
        "seqstart": False,
        "batch": 4,
        "t_q": 128,
        "t_k": 128,
    }
    base.update(kw)
    return S.AttnShape(**base)


@pytest.mark.parametrize(
    "lane, kw, words",
    [
        ("cudnn", {"t_q": 1}, "single-query"),
        ("fa3", {"bias": True}, "bias"),
        ("fa3", {"mask": "causal", "t_q": 16, "t_k": 64}, "bottom-right"),
        ("fa3", {"mask": "causal", "block_size": 16}, "bottom-right"),
        ("flashinfer", {"block_size": 16}, "host"),
        ("flashinfer", {"seqstart": True}, "host"),
        ("flashinfer", {"mask": "window"}, "one-sided"),
        ("flashinfer", {"head_dim": 80}, "head dims"),
        ("cudnn", {"head_dim": 260}, "multiple of 8"),
    ],
)
def test_static_refusal(lane, kw, words):
    why = ext.static_refusal(lane, _shape(**kw))
    assert why is not None and words in why


@pytest.mark.parametrize("lane", ext.LANES)
def test_static_acceptance(lane):
    assert ext.static_refusal(lane, _shape()) is None
    assert ext.static_refusal(lane, _shape(mask="causal")) is None


# =============================================================================
# Tuned regions
# =============================================================================


@pytest.fixture
def user_db(tmp_path, monkeypatch):
    """A user tier in a temp dir and an empty system tier, for one test."""
    system = tmp_path / "system"
    system.mkdir()
    monkeypatch.setattr(db, "system_dir", lambda: system)
    monkeypatch.setenv("OASR_TUNE_USER_DB", str(tmp_path))
    db.reload()
    db.reset_tier_counts()
    ext.reset_refusals()
    yield tmp_path
    monkeypatch.undo()
    monkeypatch.setenv("OASR_TUNE_USER_DB", "off")
    db.reload()
    ext.reset_refusals()


def _write_region(root, shape, choice):
    from oasr.jit.core import _get_target_sm

    sm = _get_target_sm()
    tf = db.new_file("fmha", sm, "attention")
    cid = S.config_id(choice)
    tf.configs[cid] = S.choice_to_params(choice)
    tf.entries[S.sig_key(shape)] = db.Entry(regions=[(None, cid)])
    db.save_file(tf, root / f"sm{sm}" / "fmha.json")
    db.reload()


def _sig(call, **kw):
    q, k = call["q"], call["k"]
    paged = "block_table" in call
    return _shape(
        dtype="bfloat16" if q.dtype == torch.bfloat16 else "float16",
        head_dim=q.size(3),
        num_heads=q.size(1),
        num_kv_heads=k.size(2) if paged else k.size(1),
        block_size=k.size(1) if paged else 0,
        batch=q.size(0),
        t_q=q.size(2),
        t_k=call["block_table"].size(1) * k.size(1) if paged else k.size(2),
        **kw,
    )


def test_a_tuned_region_is_a_policy_hit(user_db):
    from oasr.layers._backend import policy_hits, reset_backend_stats

    _need("cudnn")
    call, ref = _call(T_q=64, T_k=96, bias=True)
    _write_region(user_db, _sig(call, bias=True, bias_aligned=True), S.AttnChoice("cudnn"))
    reset_backend_stats()
    out = _fmha(call)
    assert policy_hits().get("tuned-cudnn:fmha.fmha") == 1
    torch.testing.assert_close(out, _oracle(ref), **FMHA_TOL)


def test_a_statically_refused_region_falls_through_at_lookup(user_db):
    """cuDNN named for a decode-step signature: the region is unusable, the step runs untuned."""
    _need("cudnn")
    call, _ = _call(T_q=1, T_k=320, page=16, D=128)
    untuned = _fmha(call)
    _write_region(user_db, _sig(call), S.AttnChoice("cudnn"))
    assert torch.equal(_fmha(call), untuned)
    assert not ext.refusal_report()  # never sent to the lane, so never refused by it


def test_a_call_refusal_runs_untuned_bit_exactly(monkeypatch, user_db):
    """A per-call refusal under a tuned region is counted, warned once, and runs untuned."""
    _need("cudnn")
    call, _ = _call(T_q=48, T_k=160, lens=True)
    untuned = _fmha(call)
    _write_region(user_db, _sig(call), S.AttnChoice("cudnn"))
    monkeypatch.setattr(ext, "call_refusal", lambda lane, *a, **kw: "a test refusal")
    first, second = _fmha(call), _fmha(call)
    assert torch.equal(first, untuned) and torch.equal(second, untuned)
    report = "\n".join(ext.refusal_report())
    assert "2x cudnn: a test refusal" in report


def test_a_tuned_flashinfer_region_refuses_row_lengths(user_db):
    """The signature has no lengths in it; FlashInfer refuses a call that has them."""
    _need("flashinfer")
    call, _ = _call(T_q=48, T_k=160, lens=True)
    untuned = _fmha(call)
    _write_region(user_db, _sig(call), S.AttnChoice("flashinfer"))
    assert torch.equal(_fmha(call), untuned)
    assert any("flashinfer" in line for line in ext.refusal_report())
    dense, ref = _call(T_q=48, T_k=160)
    torch.testing.assert_close(_fmha(dense), _oracle(ref), **FMHA_TOL)


def test_refusals_reach_the_coverage_report(user_db):
    from oasr.jit.fmha import fmha_coverage_report

    ext.note_refusal("fa3", "a test refusal")
    assert any("fa3: a test refusal" in line for line in fmha_coverage_report())
