# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""The CuTeDSL lane's Hopper kernel (``oasr/kernels/cute/attention/fmha_sm90.py``).

The C++ Hopper lane's design written a second time, in CuTe DSL: TMA loads,
wgmma, a producer warp and one to three consumer warpgroups, a persistent grid.
``test_fmha_sm90.py`` pins the C++ kernel; this file pins what the second one
has to agree with it on, and what only it does:

* **Equivalence with the C++ Hopper kernel, bit for bit.**  At one tile, with
  the keys unsplit, both walk the same key tiles in the same order and round in
  the same places -- the deferred ``O`` rescale, ``P`` cast to the input dtype
  before ``P @ V`` -- so their outputs are equal, not close.  For a kernel
  written twice that is a far sharper oracle than SDPA's tolerance, and it
  covers the masks, the bias and the lengths at once.
* **TMA zero-fills only past a tensor's extent**: rows past a stream's length
  arrive holding whatever the buffer held, so a ``NaN`` planted there is the
  test that the ``V`` tail is cleared.
* **Paged K/V is one TMA box per 16 to 64 rows**, each resolving its own page;
  read densely or through a shuffled pool, the same keys give the same bits.
* **The bias is read through its own strides**: broadcast, padded and
  2-byte-aligned layouts give the bits the contiguous copy does.
* **The grid is persistent** and causal units are paired long-with-short; empty
  streams interleaved with full ones must not desynchronise the barriers.
* **Split-KV is the C++ lane's, bit for bit.**  The same split rule, the same
  ceil-sized key ranges (the trailing ones empty for a short stream), the same
  base-2 LSE, and a combine pass written operation for operation like the C++
  one: at one tile and one split count the two lanes' outputs are equal.  A
  Whisper decode step's tail -- a few streams over 1500 frames -- is what it
  is for.
* **q, k, v and the output are read through their strides.**  A head-split
  view of a packed projection costs no copy; what TMA cannot address (an odd
  stride, a misaligned base, a pool whose pages are not consecutive rows) is
  copied and still computes the same bits.
* **Rule 11**: a graph replay lands exactly where an eager launch does.
* **Routing**: ``backend="cute"`` reaches this kernel on sm_90,
  ``OASR_FMHA_SM90=0`` returns the lane to its Ampere-class mainloop, ``auto``
  still prefers the C++ lane, and what the kernel is not built for (head dim
  96 / 256, a page of 8) is served by the Ampere-class mainloop.
"""

from __future__ import annotations

import math

import pytest
import torch
from helpers import FMHA_TOL, assert_graph_replay, device_sm, ref_fmha

pytestmark = pytest.mark.cuda

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


@pytest.fixture(scope="module", autouse=True)
def _requires_hopper_cutedsl():
    """sm_90 with the CuTeDSL import chain, and the Hopper kernel switched on.

    ``OASR_FMHA_SM90`` is pinned to ``auto`` for the module rather than read:
    the switch is a routing knob, not an asset, and a shell that exported
    ``0`` for an A/B must not turn this file into silent skips.
    """
    if not torch.cuda.is_available() or device_sm() != 90:
        pytest.skip("the CuTeDSL Hopper kernel runs on sm_90 only")
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    import oasr.jit.fmha as jit_fmha
    from oasr.jit.attention import cute_hopper_enabled

    mp = pytest.MonkeyPatch()
    mp.setenv("OASR_FMHA_SM90", "auto")
    jit_fmha.sm90_lane_enabled.cache_clear()
    cute_hopper_enabled.cache_clear()
    yield
    mp.undo()
    jit_fmha.sm90_lane_enabled.cache_clear()
    cute_hopper_enabled.cache_clear()


#: The tiles the C++ lane's rule routes (``SM90_ROUTED_TILES``), each of which
#: this kernel is built for too: one consumer warpgroup at two CTAs an SM, two
#: warpgroups, the 192-row tile, and the 128-column one.  They differ in
#: everything the kernel shell decides -- ping-pong or not, ``setmaxnreg`` or
#: not, the grid.
_TILES = {
    64: ((64, 64), (128, 64), (192, 128), (128, 128)),
    128: ((64, 64), (128, 64), (128, 128)),
}


def _cute(tile=None, splits=1):
    """The CuTeDSL Hopper kernel at ``tile`` -- keys unsplit unless ``splits``
    says otherwise (0: the lane's rule)."""
    from oasr.jit.attention_select import AttnChoice

    if tile is None:
        return "cute"
    return AttnChoice("cute", m_block=tile[0], n_block=tile[1], threads=128, splits=splits)


def _cxx(tile, splits=1):
    """The C++ Hopper kernel at ``tile``, keys unsplit unless ``splits`` says
    otherwise (0: the lane's rule)."""
    from oasr.jit.attention_select import AttnChoice

    return AttnChoice("cxx", splits=splits, tile=(tile[0], tile[1], 2))


def _qkv(B, H, T_q, T_k, D, *, H_kv=None, dtype=torch.bfloat16, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    H_kv = H if H_kv is None else H_kv
    mk = lambda *s: torch.randn(*s, dtype=dtype, device="cuda", generator=g)  # noqa: E731
    return mk(B, H, T_q, D), mk(B, H_kv, T_k, D), mk(B, H_kv, T_k, D)


def _attend(q, k, v, backend, **kw):
    from oasr.functionals.attention import fmha

    return fmha(q, k, v, softmax_scale=1.0 / math.sqrt(q.size(-1)), backend=backend, **kw)


def _ref(q, k, v, **kw):
    bias = kw.pop("attn_bias", None)
    return ref_fmha(
        q.float(),
        k.float(),
        v.float(),
        1.0 / math.sqrt(q.size(-1)),
        attn_bias=None if bias is None else bias.float(),
        **kw,
    )


def _kernels(launch):
    """The names of the CUDA kernels ``launch`` runs, after a warm-up call."""
    from torch.profiler import ProfilerActivity, profile

    launch()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA], acc_events=True) as prof:
        launch()
        torch.cuda.synchronize()
    return [e.name for e in prof.events() if e.device_type.name == "CUDA"]


def _ran_hopper_kernel(names):
    """The CuTeDSL Hopper kernel is the ``kernel_sm90`` method of ``FmhaSm90``."""
    return any("FmhaSm90" in n and "kernel_sm90" in n for n in names)


def _ran_combine(names):
    """The CuTeDSL split-KV combine pass ran (``FmhaCombine.kernel``)."""
    return any("FmhaCombine" in n for n in names)


def _copied(names):
    """An operand was copied: an elementwise copy kernel (a strided source), or
    a device-to-device memcpy (a contiguous one at a misaligned base)."""
    return any("direct_copy" in n or "Memcpy DtoD" in n for n in names)


def _to_paged(k, v, page_size, *, seed=0):
    """Scatter dense ``(B, H_kv, T_k, D)`` K/V into a shuffled page pool whose
    unreferenced rows are ``NaN``."""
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
        xp = torch.nn.functional.pad(x, (0, 0, 0, pad))
        xp = xp.view(B, H_kv, pages_per_seq, page_size, D).permute(0, 2, 3, 1, 4)
        pool[table.long().view(-1).cpu()] = xp.reshape(-1, page_size, H_kv, D)
        return pool

    return scatter(k), scatter(v), table


# ---------------------------------------------------------------------------
# Equivalence with the C++ Hopper kernel
# ---------------------------------------------------------------------------


def _masks(B, H, T_q, T_k, dtype, mask, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    kw = {}
    if "causal" in mask:
        kw["causal"] = True
    if "lens" in mask:
        kw["cache_seqlens"] = torch.tensor(
            [T_k, max(1, T_k // 3)] + [T_k - 7] * (B - 2), dtype=torch.int32, device="cuda"
        )[:B]
    if "starts" in mask:
        kw["cache_seqstarts"] = torch.tensor(
            [0, min(5, T_k // 4)] + [11] * (B - 2), dtype=torch.int32, device="cuda"
        )[:B]
    if "bias" in mask:
        kw["attn_bias"] = torch.randn(B, H, T_q, T_k, dtype=dtype, device="cuda", generator=g)
    return kw


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize(
    "D, tile",
    [(D, tile) for D, tiles in _TILES.items() for tile in tiles],
    ids=lambda x: "x".join(map(str, x)) if isinstance(x, tuple) else f"d{x}",
)
@pytest.mark.parametrize(
    "mask", ["none", "causal", "lens", "lens+starts", "bias", "bias+lens+causal"]
)
def test_equals_the_cxx_hopper_kernel_exactly(dtype, D, tile, mask):
    """At one tile, unsplit, the two Hopper kernels agree bit for bit -- and
    both sit within the SDPA oracle's tolerance.

    Under a bias the C++ kernel narrows its tile (``sm90_fit_bias``: the bias
    stages beside K in shared memory, and in registers it spills three
    warpgroups); this kernel reads the bias from global memory and needs no
    such fit, so both are run at the fitted tile.
    """
    from oasr.jit.fmha import Sm90Tile, sm90_fit_bias

    if "bias" in mask:
        fit = sm90_fit_bias(Sm90Tile(*tile, 2), D, True)
        tile = (fit.block_m, fit.block_n)
    B, H, H_kv, T_q, T_k = 3, 4, 2, 200, 333
    q, k, v = _qkv(B, H, T_q, T_k, D, H_kv=H_kv, dtype=_DTYPES[dtype], seed=tile[0] + tile[1])
    kw = _masks(B, H, T_q, T_k, q.dtype, mask, seed=7)
    got = _attend(q, k, v, _cute(tile), **kw)
    want = _attend(q, k, v, _cxx(tile), **kw)
    assert torch.equal(got, want), (got.float() - want.float()).abs().max().item()
    torch.testing.assert_close(got.float(), _ref(q, k, v, **kw), **FMHA_TOL)


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("T", [249, 250, 1000])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
def test_routed_equals_the_cxx_kernel_at_its_tile(D, T, causal, has_bias):
    """Untuned, the lane takes the C++ rule's tile (``sm90_tile_for``) except
    for an unbiased causal call longer than one 128-row tile; given that tile,
    and each lane its own split rule (the same rule), the C++ kernel computes
    the same bits -- an odd-width bias included, which the C++ lane re-staged
    into 16-byte rows and this one reads as it is."""
    from oasr.functionals.attention import _cute_hopper_tile, _multiprocessor_count

    B, H = 2, 8
    q, k, v = _qkv(B, H, T, T, D, seed=3)
    kw = {"causal": causal}
    if has_bias:
        kw["attn_bias"] = torch.randn(B, H, T, T, dtype=q.dtype, device="cuda")
    tile = _cute_hopper_tile(D, T, T, B * H, has_bias, causal, False, 0, _multiprocessor_count())
    got = _attend(q, k, v, "cute", **kw)
    assert torch.equal(got, _attend(q, k, v, _cute(tile[:2], splits=0), **kw))
    assert torch.equal(got, _attend(q, k, v, _cxx(tile[:2], splits=0), **kw))


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("T_q, T_k", [(300, 300), (1000, 1000), (100, 333)])
def test_a_causal_mask_equals_the_same_mask_as_a_bias(D, T_q, T_k):
    """Whichever tile the routing takes, a causal call's K tiles are the 64
    columns a bias call's are, so the parameter and an ``-inf`` triangle passed
    as the bias give the same bits -- the reason no masked tile is wider."""
    from helpers import window_bias

    B, H = 2, 4
    q, k, v = _qkv(B, H, T_q, T_k, D, dtype=torch.float16, seed=17)
    tri = window_bias(T_q, T_k, causal=True, dtype=q.dtype, device="cuda").expand(B, H, -1, -1)
    got = _attend(q, k, v, "cute", causal=True)
    assert torch.equal(got, _attend(q, k, v, "cute", attn_bias=tri.contiguous()))


# ---------------------------------------------------------------------------
# Parity with the oracle, through the routing
# ---------------------------------------------------------------------------

# (B, H, H_kv, T_q, T_k): a single row and key, partial M and N tiles,
# T_q != T_k both ways, GQA, and enough units for every persistent CTA to walk
# several.
_SHAPES = [
    (1, 1, 1, 1, 1),
    (2, 4, 4, 249, 249),
    (3, 2, 2, 17, 300),
    (2, 8, 2, 130, 77),
    (16, 4, 4, 148, 148),
    (1, 2, 1, 513, 1030),
    (2, 16, 16, 1024, 1024),
]


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", _SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_parity_with_sdpa(dtype, D, causal, shape):
    B, H, H_kv, T_q, T_k = shape
    q, k, v = _qkv(B, H, T_q, T_k, D, H_kv=H_kv, dtype=_DTYPES[dtype], seed=1)
    got = _attend(q, k, v, "cute", causal=causal)
    torch.testing.assert_close(got.float(), _ref(q, k, v, causal=causal), **FMHA_TOL)


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("has_bias", [False, True])
def test_stale_rows_past_the_length_are_inert(D, has_bias):
    """TMA fills only past the buffer, so ``NaN`` in the rows past each length
    reaches shared memory; it must reach no output."""
    B, H, T_q, T_k = 4, 4, 96, 300
    q, k, v = _qkv(B, H, T_q, T_k, D, seed=2)
    lens = torch.tensor([300, 1, 129, 64], dtype=torch.int32, device="cuda")
    bias = torch.randn(B, H, T_q, T_k, dtype=q.dtype, device="cuda") if has_bias else None
    want = _ref(q, k, v, attn_bias=bias, cache_seqlens=lens)
    for b, n in enumerate(lens.tolist()):
        k[b, :, n:] = float("nan")
        v[b, :, n:] = float("nan")
    for tile in _TILES[D]:
        got = _attend(q, k, v, _cute(tile), attn_bias=bias, cache_seqlens=lens)
        assert torch.isfinite(got).all(), f"NaN leaked at tile {tile}"
        torch.testing.assert_close(got.float(), want, **FMHA_TOL)


def test_infinite_bias_beside_a_large_finite_one():
    """Rule 10: a fully masked K tile's clamp must stay local to the tile, or a
    row whose finite scores are large flushes to zero in the cast before P @ V."""
    D, B, H, T = 64, 2, 4, 256
    q, k, v = _qkv(B, H, T, T, D, dtype=torch.float16, seed=4)
    bias = torch.full((B, H, T, T), 30.0, dtype=q.dtype, device="cuda")
    bias[..., : T // 2] = float("-inf")  # the first K tiles walked last are all -inf
    for tile in _TILES[D]:
        got = _attend(q, k, v, _cute(tile), attn_bias=bias)
        want = _ref(q, k, v, attn_bias=bias)
        assert got.abs().amax(dim=-1).min() > 0, f"a row was flushed at tile {tile}"
        torch.testing.assert_close(got.float(), want, **FMHA_TOL)


def test_rows_with_no_key_are_zero():
    """An empty stream and an all ``-inf`` bias row are defined as zero, not
    NaN: the next layer reads a pad row through ``0 * x``."""
    D, B, H, T = 128, 3, 2, 140
    q, k, v = _qkv(B, H, T, T, D, seed=5)
    lens = torch.tensor([T, 0, 33], dtype=torch.int32, device="cuda")
    bias = torch.randn(B, H, T, T, dtype=q.dtype, device="cuda")
    bias[2, 1, 7] = float("-inf")
    got = _attend(q, k, v, "cute", attn_bias=bias, cache_seqlens=lens)
    assert torch.isfinite(got).all()
    assert torch.equal(got[1], torch.zeros_like(got[1]))
    assert torch.equal(got[2, 1, 7], torch.zeros_like(got[2, 1, 7]))
    torch.testing.assert_close(
        got.float(), _ref(q, k, v, attn_bias=bias, cache_seqlens=lens), **FMHA_TOL
    )


# ---------------------------------------------------------------------------
# Paged K/V
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("page_size", [16, 64, 128, 256])
@pytest.mark.parametrize("mask", ["none", "causal"])
@pytest.mark.parametrize("has_bias", [False, True])
def test_paged_equals_dense_exactly(D, page_size, mask, has_bias):
    """The same keys read densely or through a shuffled pool whose unreferenced
    rows are ``NaN``: the same tile arithmetic, so the same bits.  Pages larger
    than a K tile included -- the Ampere-class kernel cannot take those."""
    B, H, H_kv, T_q, T_k = 5, 4, 2, 16 if mask == "none" else 150, 272
    q, k, v = _qkv(B, H, T_q, T_k, D, H_kv=H_kv, seed=6)
    lens = torch.tensor([272, 16, 80, 1, 209], dtype=torch.int32, device="cuda")
    starts = torch.tensor([0, 0, 3, 0, 100], dtype=torch.int32, device="cuda")
    bias = torch.randn(B, H, T_q, T_k, dtype=q.dtype, device="cuda") if has_bias else None
    kw = {"attn_bias": bias, "cache_seqlens": lens, "cache_seqstarts": starts}
    kw["causal"] = mask == "causal"
    tile = (64, 64)
    dense = _attend(q, k, v, _cute(tile), **kw)
    kp, vp, table = _to_paged(k, v, page_size)
    paged = _attend(q, kp, vp, _cute(tile), block_table=table, **kw)
    assert torch.isfinite(paged).all()
    assert torch.equal(dense, paged)
    torch.testing.assert_close(paged.float(), _ref(q, k, v, **kw), **FMHA_TOL)
    # And through the routing, which may take a taller tile.
    routed = _attend(q, kp, vp, "cute", block_table=table, **kw)
    torch.testing.assert_close(routed.float(), _ref(q, k, v, **kw), **FMHA_TOL)


# ---------------------------------------------------------------------------
# The bias, through its own strides
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("T", [249, 256])
@pytest.mark.parametrize("layout", ["head-broadcast", "all-broadcast", "padded-rows", "offset"])
def test_bias_layouts_give_the_contiguous_bits(D, T, layout):
    """A broadcast (stride-0), a padded-row and a 2-byte-aligned bias add the
    same values in the same order as their contiguous copy: equal outputs."""
    B, H = 3, 4
    q, k, v = _qkv(B, H, T, T, D, dtype=torch.float16, seed=8)
    if layout == "head-broadcast":
        bias = torch.randn(B, 1, T, T, dtype=q.dtype, device="cuda").expand(B, H, T, T)
    elif layout == "all-broadcast":
        bias = torch.randn(1, 1, T, T, dtype=q.dtype, device="cuda").expand(B, H, T, T)
    elif layout == "padded-rows":
        bias = torch.randn(B, H, T, T + 5, dtype=q.dtype, device="cuda")[..., :T]
    else:
        flat = torch.randn(B * H * T * T + 1, dtype=q.dtype, device="cuda")
        bias = flat[1:].view(B, H, T, T)
    got = _attend(q, k, v, "cute", attn_bias=bias)
    assert torch.equal(got, _attend(q, k, v, "cute", attn_bias=bias.contiguous().clone()))
    torch.testing.assert_close(got.float(), _ref(q, k, v, attn_bias=bias), **FMHA_TOL)


# ---------------------------------------------------------------------------
# The persistent grid
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_many_tiles_with_empty_streams_interleaved(D, causal):
    """Far more units than CTAs, with empty and one-key streams between full
    ones: a CTA skipping a tile must leave every barrier phase where the next
    tile expects it."""
    B, H, T = 6, 16, 1024
    q, k, v = _qkv(B, H, T, T, D, seed=9)
    lens = torch.tensor([T, 0, 1, 0, 77, T - 3], dtype=torch.int32, device="cuda")
    for tile in _TILES[D]:
        got = _attend(q, k, v, _cute(tile), cache_seqlens=lens, causal=causal)
        assert torch.equal(got[1], torch.zeros_like(got[1]))
        torch.testing.assert_close(
            got.float(), _ref(q, k, v, cache_seqlens=lens, causal=causal), **FMHA_TOL
        )


# ---------------------------------------------------------------------------
# Rule 11
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("has_bias", [False, True])
def test_graph_replay_is_eager_exactly(has_bias):
    from oasr.functionals.attention import fmha

    D, B, H, T = 64, 8, 4, 249
    q, k, v = _qkv(B, H, T, T, D, seed=10)
    bias = torch.randn(B, H, T, T, dtype=q.dtype, device="cuda") if has_bias else None
    lens = torch.full((B,), 200, dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)

    def step():
        fmha(
            q,
            k,
            v,
            softmax_scale=1.0 / math.sqrt(D),
            attn_bias=bias,
            cache_seqlens=lens,
            out=out,
            backend="cute",
        )

    def mutate():
        q.copy_(torch.randn_like(q))
        if bias is not None:
            bias.copy_(torch.randn_like(bias))
        lens.fill_(131)

    assert_graph_replay(
        step,
        out=out,
        mutate=mutate,
        expected=lambda: _attend(q, k, v, "cute", attn_bias=bias, cache_seqlens=lens),
        rtol=0,
        atol=0,
    )


def test_deterministic():
    D, B, H, T = 128, 8, 4, 300
    q, k, v = _qkv(B, H, T, T, D, seed=11)
    first = _attend(q, k, v, "cute", causal=True)
    for _ in range(3):
        assert torch.equal(first, _attend(q, k, v, "cute", causal=True))


# ---------------------------------------------------------------------------
# Single-query steps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("paged", [False, True])
def test_a_single_query_step_runs_its_heads_as_rows(D, paged):
    """A decode step's query heads sharing a KV head are packed into the rows
    of one Q tile -- the Hopper kernel's only way to fill a 64-row tile."""
    B, H, H_kv, T_k = 4, 32, 8, 700
    q, k, v = _qkv(B, H, 1, T_k, D, H_kv=H_kv, seed=12)
    lens = torch.tensor([700, 1, 333, 64], dtype=torch.int32, device="cuda")
    kw = {"cache_seqlens": lens}
    if paged:
        kp, vp, table = _to_paged(k, v, 16)
        launch = lambda: _attend(q, kp, vp, "cute", block_table=table, **kw)  # noqa: E731
    else:
        launch = lambda: _attend(q, k, v, "cute", **kw)  # noqa: E731
    assert _ran_hopper_kernel(_kernels(launch))
    torch.testing.assert_close(launch().float(), _ref(q, k, v, **kw), **FMHA_TOL)


# ---------------------------------------------------------------------------
# Split-KV
# ---------------------------------------------------------------------------


def _split_case(case, D, dtype):
    """``(q, k, v, kwargs, dense k, dense v)`` of one split-KV case."""
    if case.startswith("decode"):
        H, H_kv = (6, 6) if "mha" in case else (32, 8)
        B, T_k = 3, 1500
        q, k, v = _qkv(B, H, 1, T_k, D, H_kv=H_kv, dtype=dtype, seed=21)
        lens = torch.tensor([1500, 777, 129], dtype=torch.int32, device="cuda")
        kw = {"cache_seqlens": lens}
        if "paged" in case:
            kp, vp, table = _to_paged(k, v, int(case.rsplit("paged", 1)[1]))
            return q, kp, vp, {**kw, "block_table": table}, k, v
        return q, k, v, kw, k, v
    B, H, T_q, T_k = 2, 2, 200, 3000
    q, k, v = _qkv(B, H, T_q, T_k, D, dtype=dtype, seed=22)
    kw = {}
    if "bias" in case:
        g = torch.Generator(device="cuda").manual_seed(23)
        kw["attn_bias"] = torch.randn(B, H, T_q, T_k, dtype=dtype, device="cuda", generator=g)
    if "lens" in case:
        kw["cache_seqlens"] = torch.tensor([3000, 500], dtype=torch.int32, device="cuda")
    return q, k, v, kw, k, v


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize(
    "case",
    ["decode-mha-paged16", "decode-mha-paged64", "decode-gqa", "prefill", "prefill+bias+lens"],
)
@pytest.mark.parametrize("splits", [2, 5, 12])
def test_split_equals_the_cxx_split_exactly(dtype, D, case, splits):
    """At one tile and one split count the two lanes cut the keys into the
    same ranges, store the same partials and combine them the same way."""
    q, k, v, kw, k_dense, v_dense = _split_case(case, D, _DTYPES[dtype])
    got = _attend(q, k, v, _cute((64, 64), splits=splits), **kw)
    want = _attend(q, k, v, _cxx((64, 64), splits=splits), **kw)
    assert torch.equal(got, want), (got.float() - want.float()).abs().max().item()
    kw.pop("block_table", None)
    torch.testing.assert_close(got.float(), _ref(q, k_dense, v_dense, **kw), **FMHA_TOL)


@pytest.mark.parametrize("tile", [(64, 64), (128, 128)])
def test_empty_splits_contribute_nothing(tile):
    """Streams of 0, 1 and 70 keys among long ones leave most of their 12
    splits empty: each still stores a ``-inf`` LSE and a zero partial, which
    the combine weights out -- and a row with no key at all comes back zero."""
    D, B, H, T_k = 64, 6, 6, 1500
    q, k, v = _qkv(B, H, 1, T_k, D, seed=24)
    if tile[0] > 64:
        q, k, v = _qkv(B, H, 130, T_k, D, seed=24)
    lens = torch.tensor([0, 1, 70, 1500, 640, 129], dtype=torch.int32, device="cuda")
    got = _attend(q, k, v, _cute(tile, splits=12), cache_seqlens=lens)
    want = _attend(q, k, v, _cxx(tile, splits=12), cache_seqlens=lens)
    assert torch.equal(got, want), (got.float() - want.float()).abs().max().item()
    assert got[0].abs().max().item() == 0.0
    torch.testing.assert_close(
        got[1:].float(), _ref(q[1:], k[1:], v[1:], cache_seqlens=lens[1:]), **FMHA_TOL
    )


@pytest.mark.parametrize("B", [1, 4, 10])
def test_a_decode_tail_splits_by_the_cxx_rule(B):
    """Whisper's decode tail -- a few streams, six heads, 1500 frames, 16-row
    pages -- is what the split is for: untuned, the lane splits it by the C++
    lane's single-query rule and lands on the C++ lane's bits."""
    D, H, T_k = 64, 6, 1500
    q, k, v = _qkv(B, H, 1, T_k, D, seed=25)
    kp, vp, table = _to_paged(k, v, 16)
    lens = torch.full((B,), T_k, dtype=torch.int32, device="cuda")
    kw = {"cache_seqlens": lens, "block_table": table}
    launch = lambda: _attend(q, kp, vp, "cute", **kw)  # noqa: E731
    names = _kernels(launch)
    assert _ran_hopper_kernel(names) and _ran_combine(names)
    assert torch.equal(launch(), _attend(q, kp, vp, None, **kw))


def test_split_graph_replay_is_eager_exactly():
    from oasr.functionals.attention import fmha

    D, B, H, T_k = 64, 2, 6, 1500
    q, k, v = _qkv(B, H, 1, T_k, D, seed=26)
    kp, vp, table = _to_paged(k, v, 16)
    lens = torch.tensor([1500, 900], dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)

    def step():
        fmha(
            q,
            kp,
            vp,
            softmax_scale=1.0 / math.sqrt(D),
            cache_seqlens=lens,
            block_table=table,
            out=out,
            backend="cute",
        )

    def mutate():
        q.copy_(torch.randn_like(q))
        lens.copy_(torch.tensor([33, 1499], dtype=torch.int32, device="cuda"))

    assert_graph_replay(
        step,
        out=out,
        mutate=mutate,
        expected=lambda: _attend(q, kp, vp, "cute", cache_seqlens=lens, block_table=table),
        rtol=0,
        atol=0,
    )


def test_a_causal_call_is_never_split():
    """The C++ lane renders split variants for unmasked attention only; a
    split count named for a causal call is not applied by either lane."""
    q, k, v = _qkv(1, 2, 300, 3000, 64, seed=27)
    launch = lambda: _attend(q, k, v, _cute((64, 64), splits=8), causal=True)  # noqa: E731
    assert not _ran_combine(_kernels(launch))
    assert torch.equal(launch(), _attend(q, k, v, _cute((64, 64)), causal=True))


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("D", [64, 128])
def test_the_combine_pass(dtype, D):
    """The combine on its own: ``sum_s 2^(L_s - max L) O_s / sum_s 2^(L_s - max L)``
    into a strided output, a ``-inf`` split weighted out, and a row whose
    every split is empty written as zeros."""
    from oasr.functionals.attention import _current_stream
    from oasr.jit.attention import get_compiled_fmha_combine

    S, B, H, T_q = 7, 2, 3, 5
    g = torch.Generator(device="cuda").manual_seed(28)
    o_part = torch.randn(S, B, H, T_q, D, device="cuda", generator=g)
    lse = torch.randn(S, B, H, T_q, device="cuda", generator=g) * 4
    lse[2] = float("-inf")
    lse[:, 1, 2, 3] = float("-inf")
    out_buf = torch.full((B, T_q, H, D), float("nan"), dtype=_DTYPES[dtype], device="cuda")
    out = out_buf.transpose(1, 2)  # (B, H, T_q, D) through its strides
    get_compiled_fmha_combine(head_dim=D, dtype_str=dtype)(out, o_part, lse, _current_stream())
    torch.cuda.synchronize()
    w = torch.exp2(lse - lse.amax(0, keepdim=True)).nan_to_num(0.0)
    want = (w[..., None] * o_part).sum(0) / w.sum(0)[..., None].clamp_min(1e-30)
    want[1, 2, 3] = 0.0
    assert out[1, 2, 3].abs().max().item() == 0.0
    torch.testing.assert_close(out.float(), want, atol=2e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# Operands through their strides
# ---------------------------------------------------------------------------


def _packed_views(B, T, H, D, *, dtype=torch.bfloat16, seed=30):
    """The Conformer's layout: q a head-split view of its own projection,
    k and v of a fused 2*H*D-wide one."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    q_proj = torch.randn(B, T, H * D, dtype=dtype, device="cuda", generator=g)
    kv = torch.randn(B, T, 2 * H * D, dtype=dtype, device="cuda", generator=g)
    q = q_proj.view(B, T, H, D).transpose(1, 2)
    k = kv[..., : H * D].view(B, T, H, D).transpose(1, 2)
    v = kv[..., H * D :].view(B, T, H, D).transpose(1, 2)
    return q, k, v


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("has_bias", [False, True])
def test_strided_operands_are_read_in_place(D, has_bias):
    """Head-split views of packed projections -- q, k, v and the output -- run
    without an elementwise copy and give the bits contiguous copies give."""
    B, T, H = 4, 249, 4
    q, k, v = _packed_views(B, T, H, D)
    kw = {}
    if has_bias:
        kw["attn_bias"] = torch.randn(B, H, T, T, dtype=q.dtype, device="cuda")
    out = torch.empty(B, T, H, D, dtype=q.dtype, device="cuda").transpose(1, 2)
    launch = lambda: _attend(q, k, v, "cute", out=out, **kw)  # noqa: E731
    names = _kernels(launch)
    assert _ran_hopper_kernel(names) and not _copied(names), names
    launch()
    want = _attend(q.contiguous(), k.contiguous(), v.contiguous(), "cute", **kw)
    assert torch.equal(out, want)


@pytest.mark.parametrize("layout", ["odd-row-stride", "misaligned-base", "unit-length-axis"])
def test_layouts_tma_cannot_address_are_copied(layout):
    """An operand whose stride is not a whole 16 bytes, or whose base is not
    16-byte aligned, is copied first and computes the same bits; a length-1
    axis's stride is rewritten for free, not copied."""
    D, B, H, T = 64, 2, 4, 200
    q, k, v = _qkv(B, H, T, T, D, seed=31)
    if layout == "odd-row-stride":
        wide = torch.zeros(B, H, T, D + 1, dtype=q.dtype, device="cuda")
        wide[..., :D] = q
        q_view = wide[..., :D]
    elif layout == "misaligned-base":
        flat = torch.zeros(q.numel() + 1, dtype=q.dtype, device="cuda")
        flat[1:] = q.reshape(-1)
        q_view = flat[1:].view_as(q)
    else:
        q, k, v = _qkv(B, H, 1, T, D, seed=31)
        q_view = q.clone().as_strided(q.shape, (H * D, D, 1, 1))
    launch = lambda: _attend(q_view, k, v, "cute")  # noqa: E731
    assert _copied(_kernels(launch)) == (layout != "unit-length-axis")
    assert torch.equal(launch(), _attend(q.contiguous(), k, v, "cute"))


def test_a_pool_whose_pages_are_not_consecutive_rows_is_copied():
    """The kernel reads a paged pool as rows -- page ``p`` row ``r`` at
    ``(p * page + r) * row_stride`` -- so a pool view with a gap between pages
    is copied first, and computes the paged bits."""
    D, B, H, T_k, page = 64, 2, 4, 300, 16
    q, k, v = _qkv(B, H, 1, T_k, D, seed=32)
    kp, vp, table = _to_paged(k, v, page)
    gapped_k = torch.cat([kp, torch.zeros_like(kp)], dim=1)[:, :page]
    gapped_v = torch.cat([vp, torch.zeros_like(vp)], dim=1)[:, :page]
    lens = torch.tensor([300, 41], dtype=torch.int32, device="cuda")
    kw = {"cache_seqlens": lens, "block_table": table}
    got = _attend(q, gapped_k, gapped_v, "cute", **kw)
    assert torch.equal(got, _attend(q, kp, vp, "cute", **kw))


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("D", [64, 128])
def test_backend_cute_runs_the_hopper_kernel(D):
    q, k, v = _qkv(2, 4, 200, 200, D, seed=13)
    assert _ran_hopper_kernel(_kernels(lambda: _attend(q, k, v, "cute")))


@pytest.mark.parametrize("D", [96, 256])
def test_a_head_dim_it_is_not_built_for_takes_the_ampere_mainloop(D):
    q, k, v = _qkv(2, 4, 130, 130, D, seed=14)
    names = _kernels(lambda: _attend(q, k, v, "cute"))
    assert not _ran_hopper_kernel(names)
    assert any("FmhaSm90" in n for n in names), names
    torch.testing.assert_close(_attend(q, k, v, "cute").float(), _ref(q, k, v), **FMHA_TOL)


def test_a_page_tma_cannot_box_takes_the_ampere_mainloop():
    """A page of 8 rows is below the 16-row TMA box."""
    D = 64
    q, k, v = _qkv(2, 4, 40, 200, D, seed=15)
    lens = torch.tensor([200, 57], dtype=torch.int32, device="cuda")
    kp, vp, table = _to_paged(k, v, 8)
    launch = lambda: _attend(q, kp, vp, "cute", block_table=table, cache_seqlens=lens)  # noqa: E731
    assert not _ran_hopper_kernel(_kernels(launch))
    torch.testing.assert_close(launch().float(), _ref(q, k, v, cache_seqlens=lens), **FMHA_TOL)


def test_the_switch_returns_the_lane_to_the_ampere_mainloop(monkeypatch):
    """``OASR_FMHA_SM90=0`` is the A/B arm for both Hopper kernels."""
    import oasr.jit.fmha as jit_fmha
    from oasr.jit.attention import cute_hopper_enabled

    q, k, v = _qkv(2, 4, 200, 200, 64, seed=16)
    hopper = _attend(q, k, v, "cute")
    monkeypatch.setenv("OASR_FMHA_SM90", "0")
    jit_fmha.sm90_lane_enabled.cache_clear()
    cute_hopper_enabled.cache_clear()
    try:
        assert not cute_hopper_enabled()
        assert not _ran_hopper_kernel(_kernels(lambda: _attend(q, k, v, "cute")))
        ampere = _attend(q, k, v, "cute")
    finally:
        monkeypatch.setenv("OASR_FMHA_SM90", "auto")
        jit_fmha.sm90_lane_enabled.cache_clear()
        cute_hopper_enabled.cache_clear()
    torch.testing.assert_close(ampere.float(), hopper.float(), **FMHA_TOL)
    assert _ran_hopper_kernel(_kernels(lambda: _attend(q, k, v, "cute")))


def test_auto_still_prefers_the_cxx_lane():
    """The CuTeDSL lane is reachable by name; ``auto`` and the tuning file still
    resolve to the C++ lane until a measurement says otherwise."""
    from oasr.jit import attention as ja
    from oasr.jit.attention_select import AttnChoice, AttnShape, unusable_reason

    previous = ja._BACKEND_MODE
    ja.set_backend_mode("auto")
    try:
        assert ja.select_backend() == "cxx"
        shape = AttnShape(
            dtype="float16",
            head_dim=64,
            num_heads=8,
            num_kv_heads=8,
            mask="none",
            bias=False,
            block_size=0,
            seqstart=False,
            batch=4,
            t_q=256,
            t_k=256,
        )
        assert unusable_reason(AttnChoice("cute"), shape) is not None
    finally:
        ja.set_backend_mode(previous)


def test_the_cute_tile_rule():
    """The C++ rule's tile, except a causal call past one 128-row tile; a pure
    function of the shape and the SM count (rule 11)."""
    from oasr.functionals.attention import _CUTE_DEFAULT_TILE, _cute_hopper_tile
    from oasr.jit.fmha import sm90_tile_for

    for D in (64, 128):
        assert _cute_hopper_tile(D, 1024, 1024, 64, False, True, False, 0, 132)[:2] == (128, 64)
    for D in (64, 128):
        for T_q, T_k, causal in ((1024, 1024, False), (100, 100, True), (16, 320, False)):
            rule = sm90_tile_for(
                D,
                T_q=T_q,
                T_k=T_k,
                has_bias=False,
                causal=causal,
                local=False,
                batch_heads=64,
                num_sms=132,
            )
            got = _cute_hopper_tile(D, T_q, T_k, 64, False, causal, False, 0, 132)
            assert got[:2] == (rule.block_m, rule.block_n)
    assert _cute_hopper_tile(64, 1024, 1024, 64, False, False, True, 8, 132) == _CUTE_DEFAULT_TILE


def test_hopper_supports_is_what_the_kernel_is_built_for():
    from oasr.kernels.cute.attention.fmha_sm90 import FmhaSm90

    ok = FmhaSm90.hopper_supports
    assert ok(head_dim=64, m_block_size=192, n_block_size=128)
    assert ok(head_dim=128, m_block_size=128, n_block_size=128)
    assert not ok(head_dim=96, m_block_size=64, n_block_size=64)
    assert not ok(head_dim=64, m_block_size=64, n_block_size=32)
    assert not ok(head_dim=64, m_block_size=64, n_block_size=64, varlen=True)
    assert ok(head_dim=64, m_block_size=64, n_block_size=64, paged=True, block_size=256)
    assert not ok(head_dim=64, m_block_size=64, n_block_size=64, paged=True, block_size=8)
    assert not ok(head_dim=64, m_block_size=64, n_block_size=64, paged=True, block_size=48)
    # The shared-memory bound is the one the kernel allocates against.
    for D, m, n in ((64, 192, 128), (128, 192, 128), (128, 128, 128)):
        need = FmhaSm90.hopper_smem_bytes(
            head_dim=D, m_block_size=m, n_block_size=n, kv_stages=FmhaSm90.HOPPER_KV_STAGES
        )
        assert ok(head_dim=D, m_block_size=m, n_block_size=n) == (
            need <= FmhaSm90._smem_capacity_in_bytes()
        )
