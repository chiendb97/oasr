# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""The Hopper (sm_90a) FMHA lane: TMA + wgmma, warp-specialised, persistent.

``test_fmha.py`` and ``test_fmha_cpp.py`` hold the contract every lane meets;
this file holds what exists *because* the Hopper lane is built differently:

* **Its loads are TMA**, which zero-fills only past a tensor's extent.  Rows of
  a dense buffer past ``cache_seqlens``, and every row past the length in a
  paged pool, arrive holding whatever the buffer held -- so a ``NaN`` planted
  there is the test that the V tail is cleared (``clear_v_tail``).
* **Paged K/V is one 16-row TMA box per producer lane**, each resolving its own
  page.  The sharpest check is ``atol=0`` against the *same kernel* reading the
  same keys densely: both run identical tile arithmetic and differ only in the
  addressing.
* **The grid is persistent**: a CTA walks several tiles, and a tile with no
  keys (an empty stream, a fully windowed-out Q tile) is skipped by producer
  and consumers alike without touching a barrier.  Mixed empty and non-empty
  tiles in one launch are what would desynchronise the Q barrier's phase.
* **The output is defined bit-for-bit by the inputs**: replaying a graph and
  re-running eagerly must agree exactly (rule 11).

Parity is against the shared SDPA oracle (``ref_fmha``) at ``FMHA_TOL`` and, as
a ratio, against the Ampere-class lane on the same device
(``backend_ratio_ok``): the new lane is not further from the oracle than the old.
"""

from __future__ import annotations

import math

import pytest
import torch
from helpers import FMHA_TOL, assert_graph_replay, backend_ratio_ok, device_sm, ref_fmha

pytestmark = pytest.mark.cuda

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


@pytest.fixture(scope="module", autouse=True)
def _requires_hopper():
    if not torch.cuda.is_available() or device_sm() != 90:
        pytest.skip("the Hopper FMHA lane runs on sm_90 only")


# Every test runs at each tile the routing can pick (`SM90_ROUTED_TILES`): one
# consumer warpgroup with two CTAs an SM, two warpgroups, the wide tile (three
# warpgroups at head dim 64), and head dim 64's two-warpgroup 128-column tile.
# They differ in everything the kernel shell decides -- ping-pong or not,
# `setmaxnreg` or not, grid size.
_TILE_IDX = 0


@pytest.fixture(params=[0, 1, 2, 3], ids=["m64n64", "m128n64", "wide", "m128n128"], autouse=True)
def _routed_tile(request):
    global _TILE_IDX
    _TILE_IDX = request.param
    yield


def _tile(D):
    from oasr.jit.fmha import SM90_ROUTED_TILES

    tiles = SM90_ROUTED_TILES[D]
    if _TILE_IDX >= len(tiles):
        pytest.skip(f"head dim {D} routes {len(tiles)} tiles")
    return tiles[_TILE_IDX]


def _rule(D, T_q, T_k, *, bias=False, causal=False, local=False, bh=8, sms=132):
    from oasr.jit.fmha import sm90_tile_for

    return sm90_tile_for(
        D,
        T_q=T_q,
        T_k=T_k,
        has_bias=bias,
        causal=causal,
        local=local,
        batch_heads=bh,
        num_sms=sms,
    )


def _fn(dtype, D, **variant):
    from oasr.jit.fmha import get_fmha_sm90_fn

    variant.setdefault("tile", _tile(D))
    return get_fmha_sm90_fn(dtype_str=dtype, head_dim=D, **variant)


def _ampere_fn(dtype, D, **variant):
    from oasr.jit.fmha import get_fmha_fn

    return get_fmha_fn(dtype_str=dtype, head_dim=D, sm=90, **variant)


def _qkv(B, H, T_q, T_k, D, *, H_kv=None, dtype=torch.bfloat16, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    H_kv = H if H_kv is None else H_kv
    mk = lambda *s: torch.randn(*s, dtype=dtype, device="cuda", generator=g)  # noqa: E731
    return mk(B, H, T_q, D), mk(B, H_kv, T_k, D), mk(B, H_kv, T_k, D)


def _call(
    fn,
    q,
    k,
    v,
    *,
    bias=None,
    lens=None,
    starts=None,
    block_table=None,
    window=(-1, -1, 1, 0),
    out=None,
    scale=None,
):
    out = torch.empty_like(q) if out is None else out
    scale = 1.0 / math.sqrt(q.size(-1)) if scale is None else scale
    fn(out, q, k, v, bias, lens, starts, block_table, scale, *window)
    return out


#: The per-row window of each mask, as the launcher takes it: left, right, the
#: chunk of rows that share it, and the key column of row 0's own frame.
_WINDOWS = {"local": (37, 5, 1, 0), "chunked": (56, 0, 14, 0), "cached": (56, 0, 4, 61)}


def _mask(mask):
    """``(variant flags, the launcher's window, the oracle's arguments)`` of a mask."""
    window = _WINDOWS.get(mask, (-1, -1, 1, 0))
    causal = mask == "causal"
    names = ("window_left", "window_right", "window_chunk", "window_offset")
    variant = {"causal": causal, "local": mask in _WINDOWS}
    return variant, window, {"causal": causal, **dict(zip(names, window))}


def _split_call(fn, q, k, v, splits, *, bias=None, lens=None, starts=None, block_table=None):
    B, H, T_q, D = q.shape
    out = torch.empty_like(q)
    o_part = torch.empty(splits, B, H, T_q, D, dtype=torch.float32, device="cuda")
    lse_part = torch.empty(splits, B, H, T_q, dtype=torch.float32, device="cuda")
    fn(
        out,
        o_part,
        lse_part,
        q,
        k,
        v,
        bias,
        lens,
        starts,
        block_table,
        splits,
        1.0 / math.sqrt(D),
        -1,
        -1,
    )
    return out


def _to_paged(k, v, page_size, *, seed=0):
    """Scatter dense ``(B, H_kv, T_k, D)`` K/V into a shuffled page pool."""
    B, H_kv, T_k, D = k.shape
    pages_per_seq = -(-T_k // page_size)
    num_pages = B * pages_per_seq + 3  # a few never-referenced pages
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(num_pages, generator=g)[: B * pages_per_seq]
    table = perm.view(B, pages_per_seq).to(torch.int32).cuda()
    pad = pages_per_seq * page_size - T_k

    def scatter(x):
        pool = torch.full(
            (num_pages, page_size, H_kv, D), float("nan"), dtype=x.dtype, device="cuda"
        )
        xp = torch.nn.functional.pad(x, (0, 0, 0, pad))  # (B, H_kv, T_pad, D)
        xp = xp.view(B, H_kv, pages_per_seq, page_size, D).permute(0, 2, 3, 1, 4)
        pool[table.long().view(-1).cpu()] = xp.reshape(-1, page_size, H_kv, D)
        return pool

    return scatter(k), scatter(v), table


# ---------------------------------------------------------------------------
# Parity
# ---------------------------------------------------------------------------

# (B, H, H_kv, T_q, T_k): partial M and N tiles, T_q != T_k both ways, a single
# row, GQA, and enough tiles to make every persistent CTA walk several.
_SHAPES = [
    (1, 1, 1, 1, 1),
    (2, 4, 4, 249, 249),
    (3, 2, 2, 17, 300),
    (2, 8, 2, 130, 77),
    (16, 4, 4, 148, 148),
    (1, 2, 1, 513, 1030),
]


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("mask", ["none", "causal", *_WINDOWS])
@pytest.mark.parametrize("shape", _SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_parity_with_sdpa(dtype, D, mask, shape):
    B, H, H_kv, T_q, T_k = shape
    tdt = _DTYPES[dtype]
    q, k, v = _qkv(B, H, T_q, T_k, D, H_kv=H_kv, dtype=tdt)
    variant, window, named = _mask(mask)
    out = _call(_fn(dtype, D, **variant), q, k, v, window=window)
    ref = ref_fmha(q.float(), k.float(), v.float(), 1.0 / math.sqrt(D), **named)
    torch.testing.assert_close(out.float(), ref, **FMHA_TOL)
    old = _call(_ampere_fn(dtype, D, **variant), q, k, v, window=window)
    err_new = (out.float() - ref).abs().max().item()
    err_old = (old.float() - ref).abs().max().item()
    assert backend_ratio_ok(err_new, err_old), (err_new, err_old)


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("mask", ["none", "causal", *_WINDOWS])
def test_lengths_and_left_padding(dtype, D, mask):
    """Per-stream ``[seqstart_k, seqlen_k)`` -- including a start that straddles a
    K tile, a length that ends mid-tile, an empty stream, and a stream whose
    window leaves Q rows with no key at all (those rows must be zero)."""
    tdt = _DTYPES[dtype]
    B, H, T_q, T_k = 6, 2, 200, 400
    q, k, v = _qkv(B, H, T_q, T_k, D, dtype=tdt, seed=1)
    lens = torch.tensor([400, 1, 129, 0, 255, 300], dtype=torch.int32, device="cuda")
    starts = torch.tensor([0, 0, 70, 0, 128, 290], dtype=torch.int32, device="cuda")
    variant, window, named = _mask(mask)
    out = _call(_fn(dtype, D, **variant), q, k, v, lens=lens, starts=starts, window=window)
    ref = ref_fmha(
        q.float(),
        k.float(),
        v.float(),
        1.0 / math.sqrt(D),
        cache_seqlens=lens,
        cache_seqstarts=starts,
        **named,
    )
    torch.testing.assert_close(out.float(), ref, **FMHA_TOL)
    assert torch.all(out[3] == 0), "an empty stream is zero, not NaN"


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("T_k", [148, 249, 80])
def test_bias(dtype, D, T_k):
    """A dense ``(B, H, T_q, T_k)`` bias: vectorisable (even ``T_k``) and not
    (odd), with lengths, and as WeNet and the streaming encoders pass it."""
    tdt = _DTYPES[dtype]
    B, H, T_q = 5, 4, 200 if T_k != 80 else 16
    q, k, v = _qkv(B, H, T_q, T_k, D, dtype=tdt, seed=2)
    bias = torch.randn(B, H, T_q, T_k, dtype=tdt, device="cuda") * 3
    lens = torch.tensor([T_k, T_k - 1, 1, T_k // 2, 17], dtype=torch.int32, device="cuda")
    out = _call(_fn(dtype, D, has_bias=True), q, k, v, bias=bias, lens=lens)
    ref = ref_fmha(
        q.float(),
        k.float(),
        v.float(),
        1.0 / math.sqrt(D),
        attn_bias=bias.float(),
        cache_seqlens=lens,
    )
    torch.testing.assert_close(out.float(), ref, **FMHA_TOL)


def test_infinite_bias_beside_a_large_finite_one():
    """Rule 10 on this lane: a fully ``-inf`` K tile must not become the
    carried row max beside a large finite bias elsewhere in the row."""
    D, B, H, T_q, T_k = 64, 2, 2, 64, 384
    q, k, v = _qkv(B, H, T_q, T_k, D, dtype=torch.float16, seed=3)
    bias = torch.zeros(B, H, T_q, T_k, dtype=torch.float16, device="cuda")
    bias[..., 256:] = float("-inf")  # the first-processed (highest) K tile: all -inf
    bias[..., :128] = 30.0
    out = _call(_fn("float16", D, has_bias=True), q, k, v, bias=bias)
    ref = ref_fmha(q.float(), k.float(), v.float(), 1.0 / math.sqrt(D), attn_bias=bias.float())
    torch.testing.assert_close(out.float(), ref, **FMHA_TOL)
    assert out.abs().amax(-1).min() > 0, "a row was flushed to zero"


def test_broadcast_and_strided_bias():
    """A bias expanded over batch and head (stride 0) and one sliced out of a
    wider buffer (row stride != T_k): the loader takes the strides it is given."""
    D, B, H, T_q, T_k = 64, 3, 4, 100, 130
    q, k, v = _qkv(B, H, T_q, T_k, D, seed=4)
    base = torch.randn(1, 1, T_q, T_k + 6, dtype=torch.bfloat16, device="cuda")
    bias = base[..., 3 : 3 + T_k].expand(B, H, T_q, T_k)
    out = _call(_fn("bfloat16", D, has_bias=True), q, k, v, bias=bias)
    ref = ref_fmha(q.float(), k.float(), v.float(), 1.0 / math.sqrt(D), attn_bias=bias.float())
    torch.testing.assert_close(out.float(), ref, **FMHA_TOL)


# ---------------------------------------------------------------------------
# What TMA brings in past the length
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("has_bias", [False, True])
def test_stale_rows_past_the_length_are_inert(D, has_bias):
    """``NaN`` in K and V rows past ``cache_seqlens`` (a capacity buffer's stale
    tail) must not reach the output: ``0 * NaN`` is ``NaN``."""
    B, H, T_q, T_k = 4, 2, 40, 300
    q, k, v = _qkv(B, H, T_q, T_k, D, seed=5)
    lens = torch.tensor([300, 1, 130, 255], dtype=torch.int32, device="cuda")
    bias = torch.randn(B, H, T_q, T_k, dtype=q.dtype, device="cuda") if has_bias else None
    clean = _call(_fn("bfloat16", D, has_bias=has_bias), q, k, v, bias=bias, lens=lens)
    kd, vd = k.clone(), v.clone()
    for b, n in enumerate(lens.tolist()):
        kd[b, :, n:] = float("nan")
        vd[b, :, n:] = float("nan")
    dirty = _call(_fn("bfloat16", D, has_bias=has_bias), q, kd, vd, bias=bias, lens=lens)
    assert torch.isfinite(dirty).all()
    assert torch.equal(clean, dirty)


# ---------------------------------------------------------------------------
# Paged
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("page_size", [16, 32, 64, 256])
@pytest.mark.parametrize("mask", ["none", "causal", "cached"])
@pytest.mark.parametrize("has_bias", [False, True])
def test_paged_equals_dense_exactly(D, page_size, mask, has_bias):
    """Paged and dense run the same tile arithmetic; only the addressing differs,
    so the outputs are bit-identical -- with the pool's unreferenced rows NaN."""
    B, H, H_kv, T_q, T_k = 5, 4, 2, 16 if mask == "none" else 150, 272
    q, k, v = _qkv(B, H, T_q, T_k, D, H_kv=H_kv, seed=6)
    lens = torch.tensor([272, 16, 80, 1, 209], dtype=torch.int32, device="cuda")
    starts = torch.tensor([0, 0, 3, 0, 100], dtype=torch.int32, device="cuda")
    bias = torch.randn(B, H, T_q, T_k, dtype=q.dtype, device="cuda") if has_bias else None
    variant, window, named = _mask(mask)
    variant["has_bias"] = has_bias
    common = {"bias": bias, "lens": lens, "starts": starts, "window": window}
    dense = _call(_fn("bfloat16", D, **variant), q, k, v, **common)
    kp, vp, table = _to_paged(k, v, page_size)
    paged = _call(
        _fn("bfloat16", D, paged=True, **variant),
        q,
        kp,
        vp,
        block_table=table,
        **common,
    )
    assert torch.isfinite(paged).all()
    assert torch.equal(dense, paged)
    ref = ref_fmha(
        q.float(),
        k.float(),
        v.float(),
        1.0 / math.sqrt(D),
        attn_bias=None if bias is None else bias.float(),
        cache_seqlens=lens,
        cache_seqstarts=starts,
        **named,
    )
    torch.testing.assert_close(paged.float(), ref, **FMHA_TOL)


# ---------------------------------------------------------------------------
# Split-KV
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("splits", [2, 3, 7])
def test_split_matches_unsplit(D, paged, splits):
    B, H, T_q, T_k = 3, 4, 16, 1000
    q, k, v = _qkv(B, H, T_q, T_k, D, seed=7)
    lens = torch.tensor([1000, 129, 1], dtype=torch.int32, device="cuda")
    table = None
    if paged:
        k, v, table = _to_paged(k, v, 16)
    whole = _call(_fn("bfloat16", D, paged=paged), q, k, v, lens=lens, block_table=table)
    split = _split_call(
        _fn("bfloat16", D, paged=paged, split=True), q, k, v, splits, lens=lens, block_table=table
    )
    torch.testing.assert_close(split, whole, rtol=1e-2, atol=1e-2)


# ---------------------------------------------------------------------------
# Views, persistence, graphs
# ---------------------------------------------------------------------------


def test_head_split_views_are_read_in_place():
    """``q/k/v`` as head-split views of one packed projection, and an output
    written into a strided view: the tensor maps take the strides as given."""
    B, T, H, D = 4, 249, 4, 64
    qkv = torch.randn(B, T, 3, H, D, dtype=torch.bfloat16, device="cuda")
    q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
    out_buf = torch.zeros(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    out = out_buf.transpose(1, 2)
    _call(_fn("bfloat16", D), q, k, v, out=out)
    ref = ref_fmha(q.float(), k.float(), v.float(), 1.0 / math.sqrt(D))
    torch.testing.assert_close(out.float(), ref, **FMHA_TOL)


def test_unaddressable_page_size_is_refused():
    """A page that is not a whole number of 16-row TMA boxes is refused by the
    launcher rather than issued; the router never sends one (it checks first).
    (Misaligned bases and strides are already refused by the shared launcher
    checks, for every lane.)"""
    B, H, T, D = 1, 1, 64, 64
    q, k, v = _qkv(B, H, T, T, D, seed=11)
    kp, vp, table = _to_paged(k, v, 8)
    lens = torch.full((B,), T, dtype=torch.int32, device="cuda")
    with pytest.raises(Exception, match="Hopper lane needs"):
        _call(_fn("bfloat16", D, paged=True), q, kp, vp, lens=lens, block_table=table)


def test_many_tiles_with_empty_ones_interleaved():
    """More tiles than SMs, every other stream empty: the persistent loop skips
    the empty tiles on both sides of the pipeline without losing its phase."""
    D, B, H, T = 64, 64, 4, 249
    q, k, v = _qkv(B, H, T, T, D, seed=8)
    lens = torch.tensor(
        [0 if b % 2 else 249 - b for b in range(B)], dtype=torch.int32, device="cuda"
    )
    out = _call(_fn("bfloat16", D), q, k, v, lens=lens)
    ref = ref_fmha(q.float(), k.float(), v.float(), 1.0 / math.sqrt(D), cache_seqlens=lens)
    torch.testing.assert_close(out.float(), ref, **FMHA_TOL)


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("T", [1024, 1031])
def test_causal_pairs_walk_many_tiles(D, T):
    """Under a causal mask the grid strides over ``(N - 1 - p, p)`` pairs of Q tiles.

    Many more pairs than CTAs, so every CTA walks several; an even and an odd
    tile count (the middle tile of an odd count is a pair by itself); and
    ragged lengths, so some pairs' tiles are empty.  A pair handed out twice or
    not at all is a wrong or unwritten row -- the output is ``NaN``-seeded.
    """
    B, H = 4, 16
    q, k, v = _qkv(B, H, T, T, D, seed=11)
    lens = torch.tensor([T, T - 100, 1, 517], dtype=torch.int32, device="cuda")
    out = torch.full_like(q, float("nan"))
    _call(_fn("bfloat16", D, causal=True), q, k, v, lens=lens, out=out)
    ref = ref_fmha(
        q.float(), k.float(), v.float(), 1.0 / math.sqrt(D), cache_seqlens=lens, causal=True
    )
    torch.testing.assert_close(out.float(), ref, **FMHA_TOL)


@pytest.mark.parametrize("has_bias", [False, True])
def test_graph_replay_is_eager_exactly(has_bias):
    D, B, H, T = 64, 8, 4, 249
    q, k, v = _qkv(B, H, T, T, D, seed=9)
    bias = torch.randn(B, H, T, T, dtype=q.dtype, device="cuda") if has_bias else None
    lens = torch.full((B,), 200, dtype=torch.int32, device="cuda")
    fn = _fn("bfloat16", D, has_bias=has_bias)
    out = torch.empty_like(q)

    def step():
        _call(fn, q, k, v, bias=bias, lens=lens, out=out)

    def mutate():
        q.copy_(torch.randn_like(q))
        lens.fill_(131)

    # The replay must recompute, and land exactly where an eager launch does.
    assert_graph_replay(
        step,
        out=out,
        mutate=mutate,
        expected=lambda: _call(fn, q, k, v, bias=bias, lens=lens),
        rtol=0,
        atol=0,
    )


def test_deterministic():
    D, B, H, T = 128, 8, 4, 300
    q, k, v = _qkv(B, H, T, T, D, seed=10)
    fn = _fn("bfloat16", D, causal=True)
    first = _call(fn, q, k, v)
    for _ in range(3):
        assert torch.equal(first, _call(fn, q, k, v))


# ---------------------------------------------------------------------------
# The bias: through TMA, or from global memory
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("broadcast_head", [False, True])
def test_bias_tma_and_global_paths_agree_exactly(D, broadcast_head):
    """The same bias values, read through TMA or element by element: equal bits.

    A bias whose rows start on 16-byte boundaries rides K's TMA stage and is
    read with ``ldmatrix``; an odd row width is read thread by thread from
    global memory.  Both add the same values in the same order, so the outputs
    must be identical -- including a head-broadcast (stride-0) bias, which TMA
    addresses as an extent of one.
    """
    B, H, T = 3, 4, 249
    q, k, v = _qkv(B, H, T, T, D)
    g = torch.Generator(device="cuda").manual_seed(5)
    wide = torch.randn(
        B, 1 if broadcast_head else H, T, 256, dtype=q.dtype, device="cuda", generator=g
    )
    aligned = wide[..., :T]  # rows 512 bytes apart: TMA
    unaligned = aligned.contiguous()  # rows 498 bytes apart: global loads
    if broadcast_head:
        aligned, unaligned = aligned.expand(B, H, T, T), unaligned.expand(B, H, T, T)
    fn = _fn("bfloat16", D, has_bias=True)
    out_tma = _call(fn, q, k, v, bias=aligned)
    out_global = _call(fn, q, k, v, bias=unaligned)
    torch.testing.assert_close(out_tma, out_global, rtol=0, atol=0)
    ref = ref_fmha(q.float(), k.float(), v.float(), 1.0 / math.sqrt(D), attn_bias=unaligned.float())
    torch.testing.assert_close(out_tma.float(), ref, **FMHA_TOL)


@pytest.mark.parametrize("broadcast_head", [False, True])
def test_an_odd_width_bias_is_restaged_without_changing_a_bit(broadcast_head):
    """`fmha` re-stages an odd-stride bias into 16-byte rows (`_sm90_bias_rows`).

    The re-staged bias rides TMA, the original would have been read element by
    element; the two paths are bit-identical, so the routed output must equal
    the kernel called directly on the unaligned bias.  A head broadcast stays
    a broadcast (no per-head copy).
    """
    from oasr.functionals.attention import _sm90_bias_rows, fmha

    B, H, T, D = 2, 4, 249, 64
    q, k, v = _qkv(B, H, T, T, D)
    bias = torch.randn(B, 1 if broadcast_head else H, T, T, dtype=q.dtype, device="cuda")
    if broadcast_head:
        bias = bias.expand(B, H, T, T)
    staged = _sm90_bias_rows(bias)
    assert staged.stride(-2) % 8 == 0 and torch.equal(staged, bias)
    assert (staged.stride(1) == 0) == broadcast_head
    tile = _rule(D, T, T, bias=True, bh=B * H)
    fn = _fn("bfloat16", D, has_bias=True, tile=(tile.block_m, tile.block_n, tile.stages))
    direct = _call(fn, q, k, v, bias=bias)
    routed = fmha(q, k, v, softmax_scale=1.0 / math.sqrt(D), attn_bias=bias, backend="cxx")
    assert torch.equal(routed, direct)


# ---------------------------------------------------------------------------
# Routing: what `fmha` sends to this lane, and with which tile
# ---------------------------------------------------------------------------


def test_tile_rule():
    """`sm90_tile_for` is the measured table; a change to it is a decision."""
    from oasr.jit.fmha import Sm90Tile, sm90_fit_bias

    t = _rule
    assert t(64, 248, 248, bias=True, bh=256) == Sm90Tile(64, 64, 2)  # U2++ offline
    assert t(64, 16, 272, bias=True, bh=256) == Sm90Tile(64, 64, 2)  # U2++ streaming
    assert t(128, 16, 80, bias=True, bh=128) == Sm90Tile(64, 64, 2)  # Nemotron streaming
    assert t(128, 52, 166, bh=32) == Sm90Tile(64, 64, 2)  # Paraformer cross
    # Paraformer self: a 64-row grid that fits one wave, else two warpgroups.
    assert t(128, 166, 166, bh=8 * 4) == Sm90Tile(64, 64, 2)
    assert t(128, 166, 166, bh=64 * 4) == Sm90Tile(128, 64, 2)
    # Speech-LLM prefill (causal, 32 heads): 64 rows while the equal-work pairs
    # fit one wave, two warpgroups once they do not.
    assert t(128, 285, 288, causal=True, bh=32) == Sm90Tile(64, 64, 2)
    assert t(128, 285, 288, causal=True, bh=8 * 32) == Sm90Tile(128, 64, 2)
    assert t(128, 4096, 4096, causal=True, bh=16) == Sm90Tile(128, 64, 2)
    assert t(128, 4096, 4096, local=True, bh=16) == Sm90Tile(64, 64, 2)
    # A causal or windowed head dim 64: 64 rows past one 128-row tile.
    assert t(64, 448, 448, causal=True, bh=6) == Sm90Tile(64, 64, 2)
    assert t(64, 1500, 1500, local=True, bh=64 * 20) == Sm90Tile(64, 64, 2)
    assert t(64, 128, 128, causal=True, bh=6) == Sm90Tile(128, 64, 2)
    # Whisper / Qwen2-Audio tower (20 heads x 64, 1500 frames): batch 1 runs two
    # part-empty waves of 192 rows, so 128 rows; batch 4 fills them.
    assert t(64, 1500, 1500, bh=20) == Sm90Tile(128, 128, 2)
    assert t(64, 1500, 1500, bh=4 * 20) == Sm90Tile(192, 128, 2)
    # Few heads: the 64-row grid fits a wave -- unless the keys are long
    # enough that a split bigger tile fills the machine for less.
    assert t(64, 768, 768, bh=8) == Sm90Tile(64, 64, 2)
    assert t(128, 1500, 1500, bh=4) == Sm90Tile(64, 64, 2)
    assert t(64, 6000, 6000, bh=1) == Sm90Tile(192, 128, 2)
    assert t(128, 6000, 6000, bh=1) == Sm90Tile(128, 128, 2)
    # The wave is counted on the device's SMs: fewer SMs, a bigger tile.
    assert t(64, 768, 768, bh=32, sms=132) == Sm90Tile(192, 128, 2)
    assert t(64, 384, 384, bh=32, sms=132) == Sm90Tile(64, 64, 2)
    assert t(64, 384, 384, bh=32, sms=78) == Sm90Tile(192, 128, 2)
    assert t(128, 2048, 2048, bh=32) == Sm90Tile(128, 128, 2)
    # A mask never widens the K tile past a bias's: the two spellings agree exactly.
    for D in (64, 128):
        for T in (100, 320, 1500, 4096):
            for bh in (1, 8, 256, 4096):
                for causal in (True, False):
                    masked = t(D, T, T, causal=causal, local=not causal, bh=bh)
                    assert masked.block_n == t(D, T, T, bias=True, bh=bh).block_n == 64
    # What a bias variant actually runs (`fmhaSm90FitBias`).
    assert sm90_fit_bias(Sm90Tile(192, 128, 2), 64, True) == Sm90Tile(128, 128, 2)
    assert sm90_fit_bias(Sm90Tile(128, 128, 2), 128, True) == Sm90Tile(128, 64, 2)
    assert sm90_fit_bias(Sm90Tile(64, 64, 2), 128, True) == Sm90Tile(64, 64, 2)


def test_split_counts_the_hopper_tile():
    """`sm90_splits` cuts the keys by the Hopper grid, not the Ampere-class one.

    One head of 6000 frames at head dim 64 is 32 CTAs of 192 rows -- a quarter
    of a wave, which the Ampere-class count (94 CTAs of 64 rows) left unsplit.
    Short keys stay whole: the split's partials cost more than they fill.
    """
    from oasr.jit.fmha import Sm90Tile, sm90_clamp_splits, sm90_splits

    wide = Sm90Tile(192, 128, 2)
    assert sm90_splits(batch_heads=1, T_q=6000, T_k=6000, tile=wide, num_sms=132) > 1
    assert sm90_splits(batch_heads=1, T_q=384, T_k=384, tile=Sm90Tile(64, 64, 2), num_sms=132) == 1
    assert sm90_splits(batch_heads=512, T_q=1500, T_k=1500, tile=wide, num_sms=132) == 1
    # A measured count is cut to what the tile's own K tiles can carry.
    assert sm90_clamp_splits(16, T_k=512, tile=Sm90Tile(128, 128, 2)) == 2
    assert sm90_clamp_splits(16, T_k=512, tile=Sm90Tile(128, 64, 2)) == 4


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("T", [3000, 6000])
def test_a_routed_split_prefill_matches_the_oracle(D, T, monkeypatch):
    """`fmha` routes a few-head long prefill to a split Hopper cell, correctly.

    The routing (tile and split) is the rule's whatever tile the module fixture
    names, so only the first parametrisation runs it.
    """
    import oasr.jit.fmha as jit_fmha
    from oasr.functionals.attention import fmha

    if _TILE_IDX:
        pytest.skip("routing test: runs once, not per tile")
    calls = []
    real = jit_fmha.get_fmha_sm90_fn

    def spy(*args, **kwargs):
        calls.append((kwargs.get("tile"), kwargs.get("split")))
        return real(*args, **kwargs)

    monkeypatch.setattr(jit_fmha, "get_fmha_sm90_fn", spy)
    q, k, v = _qkv(1, 1, T, T, D, seed=13)
    out = fmha(q, k, v, softmax_scale=1.0 / math.sqrt(D), backend="cxx")
    rule = _rule(D, T, T, bh=1, sms=torch.cuda.get_device_properties(0).multi_processor_count)
    assert calls == [((rule.block_m, rule.block_n, rule.stages), True)]
    ref = ref_fmha(q.float(), k.float(), v.float(), 1.0 / math.sqrt(D))
    torch.testing.assert_close(out.float(), ref, **FMHA_TOL)


@pytest.mark.parametrize("D", [64, 128])
def test_fmha_routes_here_and_the_switch_routes_back(D, monkeypatch):
    """`fmha` on sm_90 takes this lane; ``OASR_FMHA_SM90=0`` restores the Ampere one.

    Which lane ran is read off the dispatch (the two can agree bit for bit on a
    given input, so the output alone cannot say), and what it returned must be
    exactly what that lane, called directly with the routed tile, returns.
    """
    import oasr.jit.fmha as jit_fmha
    from oasr.functionals.attention import fmha

    calls = []
    for name in ("get_fmha_sm90_fn", "get_fmha_fn"):
        real = getattr(jit_fmha, name)

        def spy(*args, _real=real, _name=name, **kwargs):
            calls.append((_name, kwargs.get("tile")))
            return _real(*args, **kwargs)

        monkeypatch.setattr(jit_fmha, name, spy)

    q, k, v = _qkv(2, 4, 148, 148, D)
    bias = torch.randn(2, 4, 148, 152, dtype=q.dtype, device="cuda")[..., :148]
    scale = 1.0 / math.sqrt(D)
    tile = _rule(D, 148, 148, bias=True, bh=8)
    routed = fmha(q, k, v, softmax_scale=scale, attn_bias=bias, backend="cxx")
    assert calls == [("get_fmha_sm90_fn", (tile.block_m, tile.block_n, tile.stages))]
    direct = _call(_fn("bfloat16", D, has_bias=True, tile=calls[0][1]), q, k, v, bias=bias)
    assert torch.equal(routed, direct)

    calls.clear()
    monkeypatch.setenv("OASR_FMHA_SM90", "0")
    jit_fmha.sm90_lane_enabled.cache_clear()
    try:
        routed = fmha(q, k, v, softmax_scale=scale, attn_bias=bias, backend="cxx")
    finally:
        monkeypatch.delenv("OASR_FMHA_SM90")
        jit_fmha.sm90_lane_enabled.cache_clear()
    assert [c[0] for c in calls] == ["get_fmha_fn"]
    assert torch.equal(routed, _call(_ampere_fn("bfloat16", D, has_bias=True), q, k, v, bias=bias))


def test_a_view_tma_cannot_address_stays_on_the_ampere_lane():
    """A q whose head stride is not 16-byte aligned is served, not refused."""
    from oasr.functionals.attention import _sm90_lane_serves, fmha

    base = torch.randn(2, 4, 64, 65, dtype=torch.bfloat16, device="cuda")
    q = base[..., :64]  # rows 130 bytes apart
    _, k, v = _qkv(2, 4, 64, 64, 64)
    assert not _sm90_lane_serves(
        q, k, v, torch.empty_like(k), D=64, dtype_str="bfloat16", paged=False
    )
    out = fmha(q, k, v, softmax_scale=0.125, backend="cxx")
    ref = ref_fmha(q.float(), k.float(), v.float(), 0.125)
    torch.testing.assert_close(out.float(), ref, **FMHA_TOL)
