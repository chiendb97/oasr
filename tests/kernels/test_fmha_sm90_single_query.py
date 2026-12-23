# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Single-query steps on sm_90: the Hopper lane, with a grouped call's heads packed.

On sm_90 ``fmha`` runs a single-query step -- one query row, no bias, no mask but
the key window -- on the Hopper kernel wherever TMA can address it, viewing
``(B, H, 1, D)`` as ``(B, H_kv, H / H_kv, D)``: each KV head's query heads become
the rows of one unmasked prefill.  That is the same computation only because
every row of a decode step sees the same keys, so what is pinned here is:

* parity with the SDPA oracle over MHA and grouped heads, dense and paged K/V,
  ragged lengths, left padding and an empty window (zero, not NaN);
* that the packing is a view: the routed output is *bit for bit* the Hopper
  kernel's on the packed views, and nothing is copied;
* the split count is a pure function of shape (graph replay equals eager);
* what TMA cannot address -- a page of 8 rows -- still takes the decode kernel.

``test_fmha_decode.py`` covers the decode kernel itself, with this lane off.
"""

from __future__ import annotations

import math

import pytest
import torch
from helpers import FMHA_TOL, assert_graph_replay, device_sm, ref_fmha

from oasr.jit import fmha as jf
from oasr.jit.attention_select import AttnChoice

pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module", autouse=True)
def _requires_hopper():
    if not torch.cuda.is_available() or device_sm() != 90:
        pytest.skip("the Hopper FMHA lane runs on sm_90 only")


def _step(B, H, H_kv, T, D, *, dtype=torch.bfloat16, page=0, left_pad=False, seed=0):
    """A decode step's operands, dense or paged, and the dense K/V the oracle reads."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(B, H, 1, D, device="cuda", dtype=dtype, generator=g)
    k = torch.randn(B, H_kv, T, D, device="cuda", dtype=dtype, generator=g)
    v = torch.randn(B, H_kv, T, D, device="cuda", dtype=dtype, generator=g)
    lens = torch.randint(T // 2, T + 1, (B,), device="cuda", dtype=torch.int32, generator=g)
    lens[0] = T
    starts = None
    if left_pad:
        starts = torch.randint(0, T // 4, (B,), device="cuda", dtype=torch.int32, generator=g)
        starts[0] = 0
    ops = {"q": q, "k": k, "v": v, "cache_seqlens": lens, "cache_seqstarts": starts}
    if page:
        per = -(-T // page)
        pad = per * page - T
        perm = torch.randperm(B * per, device="cuda", generator=g) + 1
        table = perm.view(B, per).to(torch.int32)

        def scatter(x):
            # Rows past a sequence's length hold NaN: never read as a key.
            pool = torch.full(
                (B * per + 1, page, H_kv, D), float("nan"), device="cuda", dtype=dtype
            )
            xp = torch.nn.functional.pad(x, (0, 0, 0, pad))
            xp = xp.view(B, H_kv, per, page, D).permute(0, 2, 3, 1, 4)
            pool[table.long().view(-1)] = xp.reshape(-1, page, H_kv, D)
            return pool

        ops.update(k=scatter(k), v=scatter(v), block_table=table)
    return ops, (k, v)


def _run(ops, splits=0, out=None):
    from oasr.functionals.attention import fmha

    D = ops["q"].size(-1)
    return fmha(
        ops["q"],
        ops["k"],
        ops["v"],
        softmax_scale=1.0 / math.sqrt(D),
        cache_seqlens=ops["cache_seqlens"],
        cache_seqstarts=ops.get("cache_seqstarts"),
        block_table=ops.get("block_table"),
        backend=AttnChoice("cxx", splits=splits),
        out=out,
    )


def _ref(ops, ref_kv):
    D = ops["q"].size(-1)
    return ref_fmha(
        ops["q"].float(),
        ref_kv[0].float(),
        ref_kv[1].float(),
        1.0 / math.sqrt(D),
        cache_seqlens=ops["cache_seqlens"],
        cache_seqstarts=ops.get("cache_seqstarts"),
    )


@pytest.fixture
def lanes(monkeypatch):
    """Which launchers a call fetched: ``"sm90"`` (with its tile) or ``"decode"``."""
    calls = []
    real_sm90, real_decode = jf.get_fmha_sm90_fn, jf.get_fmha_decode_fn

    def sm90(*args, **kw):
        calls.append(("sm90", kw.get("tile"), kw.get("split")))
        return real_sm90(*args, **kw)

    def decode(*args, **kw):
        calls.append(("decode", None, None))
        return real_decode(*args, **kw)

    monkeypatch.setattr(jf, "get_fmha_sm90_fn", sm90)
    monkeypatch.setattr(jf, "get_fmha_decode_fn", decode)
    return calls


# (B, H, H_kv, T_k, D): MHA, groups of 2, 4 and 7 (28/4: Qwen2-7B), and a
# short cache; long enough at B=1 that the rule splits.
_SHAPES = [
    (3, 6, 6, 1024, 64),
    (1, 20, 20, 2048, 64),
    (2, 32, 32, 640, 128),
    (4, 16, 8, 512, 64),
    (5, 32, 8, 768, 128),
    (1, 28, 4, 4096, 128),
    (64, 32, 8, 96, 128),
]


class TestParity:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("page", [0, 16])
    @pytest.mark.parametrize("shape", _SHAPES, ids=lambda s: "x".join(map(str, s)))
    def test_against_the_oracle(self, shape, page, dtype, lanes):
        B, H, H_kv, T, D = shape
        ops, ref_kv = _step(B, H, H_kv, T, D, dtype=dtype, page=page)
        torch.testing.assert_close(_run(ops).float(), _ref(ops, ref_kv), **FMHA_TOL)
        assert [c[0] for c in lanes] == ["sm90"]

    @pytest.mark.parametrize("splits", [1, 3, 8])
    @pytest.mark.parametrize("H_kv", [8, 2])
    def test_left_padding_and_a_measured_split(self, H_kv, splits):
        ops, ref_kv = _step(4, 8, H_kv, 1024, 128, page=16, left_pad=True)
        torch.testing.assert_close(_run(ops, splits).float(), _ref(ops, ref_kv), **FMHA_TOL)

    @pytest.mark.parametrize("splits", [0, 1, 6])
    @pytest.mark.parametrize("page", [0, 16])
    def test_a_row_with_no_live_key_is_zero(self, page, splits):
        ops, ref_kv = _step(4, 8, 2, 1024, 64, page=page, left_pad=True)
        ops["cache_seqlens"][1] = ops["cache_seqstarts"][1]  # an empty window
        ops["cache_seqlens"][2] = 0
        ops["cache_seqstarts"][2] = 0
        out = _run(ops, splits)
        assert torch.isfinite(out).all()
        assert torch.equal(out[1:3], torch.zeros_like(out[1:3]))
        torch.testing.assert_close(out.float(), _ref(ops, ref_kv), **FMHA_TOL)


class TestPacking:
    @pytest.mark.parametrize("H, H_kv", [(32, 8), (6, 6)])
    def test_the_routed_call_is_the_kernel_on_the_packed_views(self, H, H_kv, lanes):
        """Bit for bit: the routing adds nothing but a view."""
        B, T, D = 2, 640, 128
        ops, _ = _step(B, H, H_kv, T, D, page=16)
        routed = _run(ops)
        ((lane, tile, split),) = lanes
        assert lane == "sm90" and tile == (64, 64, 2)
        G = H // H_kv
        splits = jf.sm90_single_query_splits(
            cta_count=B * H_kv,
            T_k=ops["block_table"].size(1) * 16,
            head_dim=D,
            tile=jf.Sm90Tile(*tile),
            num_sms=torch.cuda.get_device_properties(0).multi_processor_count,
        )
        assert split == (splits > 1)
        fn = jf.get_fmha_sm90_fn(
            dtype_str="bfloat16", head_dim=D, paged=True, split=splits > 1, tile=tile
        )
        q = ops["q"].view(B, H_kv, G, D)
        out = torch.empty_like(ops["q"])
        args = (ops["k"], ops["v"], None, ops["cache_seqlens"], None, ops["block_table"])
        if splits > 1:
            o_part = torch.empty(splits, B, H_kv, G, D, dtype=torch.float32, device="cuda")
            lse_part = torch.empty(splits, B, H_kv, G, dtype=torch.float32, device="cuda")
            fn(
                out.view(B, H_kv, G, D),
                o_part,
                lse_part,
                q,
                *args,
                splits,
                1 / math.sqrt(D),
                -1,
                -1,
            )
        else:
            fn(out.view(B, H_kv, G, D), q, *args, 1 / math.sqrt(D), -1, -1, 1, 0)
        assert torch.equal(routed, out)

    def test_a_strided_destination(self):
        ops, ref_kv = _step(3, 8, 2, 512, 64, page=16)
        wide = torch.full((3, 8, 2, 64), float("nan"), device="cuda", dtype=torch.bfloat16)
        out = wide[:, :, :1]
        _run(ops, out=out)
        torch.testing.assert_close(out.float(), _ref(ops, ref_kv), **FMHA_TOL)
        assert torch.isnan(wide[:, :, 1:]).all()  # nothing written past the view

    def test_a_page_tma_cannot_address_takes_the_decode_kernel(self, lanes):
        ops, ref_kv = _step(2, 8, 2, 512, 64, page=8)
        torch.testing.assert_close(_run(ops).float(), _ref(ops, ref_kv), **FMHA_TOL)
        assert [c[0] for c in lanes] == ["decode"]

    @pytest.mark.parametrize("mask", ["causal", "window"])
    def test_a_masked_single_query_is_not_packed(self, mask):
        """Packed rows would read as positions 0..G-1: a mask must keep its own call."""
        from oasr.functionals.attention import fmha

        ops, ref_kv = _step(2, 8, 2, 512, 64)
        kw = {"causal": True} if mask == "causal" else {"window_left": 3, "window_right": 2}
        got = fmha(ops["q"], ops["k"], ops["v"], softmax_scale=0.125, backend="cxx", **kw)
        ref_kw = {"causal": True} if mask == "causal" else {"window_left": 3, "window_right": 2}
        want = ref_fmha(ops["q"].float(), *(t.float() for t in ref_kv), 0.125, **ref_kw)
        torch.testing.assert_close(got.float(), want, **FMHA_TOL)


class TestGraphs:
    @pytest.mark.parametrize("H_kv", [8, 2])
    def test_replay_recomputes_and_equals_eager(self, H_kv):
        """The split count is a function of shape alone (rule 11)."""
        ops, _ = _step(1, 8, H_kv, 4096, 128, page=16)
        out = torch.empty_like(ops["q"])

        def mutate():
            ops["q"].copy_(torch.randn_like(ops["q"]))
            ops["cache_seqlens"].fill_(3001)

        assert_graph_replay(
            lambda: _run(ops, out=out),
            out=out,
            mutate=mutate,
            expected=lambda: _run(ops),
            rtol=0,
            atol=0,
        )
