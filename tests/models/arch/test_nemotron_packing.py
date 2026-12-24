# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Nemotron sequence packing: one gapless row, each utterance computed as if alone.

What differs from the Conformer's packing (``test_conformer_packing.py``) is the
stem, whose stages pad: a segment's edge taps land on its neighbours' side of a
spare output slot, and the layout names the rows to zero there.  Checked on a
small randomly-initialised model:

* **the layout** -- the gapped extents and every edge row, against a direct
  construction, and the C++ planner against the numpy one;
* **the stem and the encoder** -- each segment equals its row alone, at every
  remainder of the subsampling rate, where the edge rows fall differently;
* **isolation** -- bit for bit, by changing one utterance;
* **the prompt** -- each token takes its own row's;
* **the graphs** -- a replay is the eager forward at its capacity.
"""

from __future__ import annotations

import random
from typing import List

import pytest
import torch

from oasr.models.conformer import packing
from oasr.models.conformer.packing import layout_from_extent, packed_capacity
from oasr.models.nemotron.config import NemotronEncoderConfig, NemotronModelConfig
from oasr.models.nemotron.encoder import PACKED_GAP
from oasr.models.nemotron.model import NemotronModel

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

MELS = 32
PROMPTS = {"en-US": 0, "fr-FR": 2, "auto": 3}
#: Every remainder of the rate, a row of one frame, and rows longer than the window.
LENGTHS = [96, 97, 98, 99, 100, 101, 102, 103, 1, 700, 8, 333]


def _model(device="cpu", dtype=torch.float32) -> NemotronModel:
    torch.manual_seed(5)
    encoder = NemotronEncoderConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=128,
        conv_kernel_size=9,
        num_mel_bins=MELS,
        subsampling_conv_channels=16,
        sliding_window=13,
        default_num_lookahead_tokens=3,
    )
    config = NemotronModelConfig(
        encoder=encoder,
        vocab_size=16,
        decoder_hidden_size=16,
        num_decoder_layers=1,
        num_prompts=4,
        prompt_intermediate_size=32,
        prompt_dictionary=PROMPTS,
        default_prompt_id=3,
    )
    model = NemotronModel.from_config(config)
    for layer in model.encoder.layers:  # zero until a checkpoint loads: their terms would be too
        torch.nn.init.normal_(layer.self_attn.bias_u, std=0.5)
        torch.nn.init.normal_(layer.self_attn.bias_v, std=0.5)
    return model.to(device, dtype).eval()


def _batch(lengths: List[int], device, dtype, seed: int = 0) -> tuple:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(len(lengths), max(lengths), MELS, generator=g)
    for row, n in zip(x, lengths):
        row[n:] = 0
    return x.to(device, dtype), torch.tensor(lengths, device=device, dtype=torch.int32)


@pytest.fixture(
    params=[
        ("cpu", torch.float32),
        pytest.param(("cuda", torch.float32), marks=cuda_only),
        pytest.param(("cuda", torch.float16), marks=cuda_only),
        pytest.param(("cuda", torch.bfloat16), marks=cuda_only),
    ],
    ids=lambda p: f"{p[0]}-{str(p[1]).split('.')[-1]}",
)
def target(request):
    """``(device, dtype)``: the kernels in the served dtypes, and the reference lanes."""
    return request.param


def _tol(dtype) -> dict:
    return (
        {"rtol": 1e-3, "atol": 1e-3}
        if dtype == torch.float32
        else {
            "rtol": 3e-2,
            "atol": 6e-2 if dtype == torch.bfloat16 else 2e-2,
        }
    )


# ---------------------------------------------------------------------------
# The layout
# ---------------------------------------------------------------------------


def test_the_edge_rows_are_the_padding_each_stage_reads():
    """At every stage a segment holds rows ``[first, first + n)`` and its kernel-3,
    stride-2 convolution reads ``2i - 2 .. 2i``: two rows before it and, when ``n``
    is even, one past it.  Those rows belong to no segment at any length."""
    enc = _model().encoder
    layout = enc.packed_layout(enc.packed_extent(LENGTHS, max(LENGTHS)), torch.device("cpu"))
    outs = [enc.subsampling.output_frames(n) for n in LENGTHS]
    assert layout.out_lengths.tolist() == outs
    assert layout.input_frames == 8 * (sum(outs) + PACKED_GAP * (len(outs) + 1))
    slots, slot = [], PACKED_GAP
    for n in outs:
        slots.append(slot)
        slot += n + PACKED_GAP
    lens, per_slot = list(LENGTHS), 8
    for edges in layout.stem_edges:
        owned = set()
        for s, n in zip(slots, lens):
            owned |= set(range(per_slot * s, per_slot * s + n))
        want = []
        for s, n in zip(slots, lens):
            first = per_slot * s
            want += [first - 2, first - 1, first + n]
        assert edges.tolist() == want
        assert not owned & set(want), "an edge row is another segment's frame"
        assert max(want) < layout.input_frames // 8 * per_slot
        lens, per_slot = [n // 2 + 1 for n in lens], per_slot // 2
    assert lens == outs
    want_stem = [s + i for s, n in zip(slots, outs) for i in range(n)]
    assert layout.stem_index.tolist() == want_stem


def test_the_native_planner_plans_what_the_reference_plans(monkeypatch):
    if packing._NATIVE is None:
        pytest.skip("this build has no _C")
    enc, gen = _model().encoder, random.Random(7)
    cpu, cases = torch.device("cpu"), []
    for _ in range(300):
        width = gen.randint(1, 700)
        lengths = [gen.randint(0, width + 3) for _ in range(gen.randint(0, 10))]
        ext = enc.packed_extent(lengths, width)
        seg_len = max(ext.max_seg_len, 1) + gen.choice([0, 2, 40])
        cap = enc.packed_capacity(ext.num_tokens + gen.choice([0, 1, 9, 90]) or 4, 12, seg_len)
        cases.append((lengths, width, ext, [c for c in (None, cap) if c is None or c.holds(ext)]))
    assert sum(len(c[3]) == 2 for c in cases) > 200
    plans = [[layout_from_extent(e, cpu, c) for c in caps] for _, _, e, caps in cases]
    monkeypatch.setattr(packing, "_NATIVE", None)
    names = "cu_seqlens positions seq_ids input_index stem_index unpack_index".split()
    names += ["out_lengths", "token_rows", "stem_edges"]
    for (lengths, width, ext, caps), got in zip(cases, plans):
        ref = enc.packed_extent(lengths, width)
        assert (ref.input_frames, ref.num_tokens) == (ext.input_frames, ext.num_tokens)
        for cap, layout in zip(caps, got):
            want = layout_from_extent(ref, cpu, cap)
            for name in names:
                assert torch.equal(getattr(layout, name), getattr(want, name)), (name, lengths)


def test_a_capacity_holds_every_batch_within_its_tokens_and_rows():
    enc, gen = _model().encoder, random.Random(3)
    for _ in range(200):
        lengths = [gen.randint(0, 400) for _ in range(gen.randint(1, 8))]
        ext = enc.packed_extent(lengths, 400)
        assert enc.packed_capacity(ext.num_tokens, 8, ext.max_seg_len).holds(ext), lengths
    ungapped = packed_capacity(4096, 8, 512, 8, enc.subsampling.output_frames)
    assert not ungapped.holds(ext)


def test_the_binding_refuses_a_stem_its_extent_does_not_come_from():
    if packing._NATIVE is None:
        pytest.skip("this build has no _C")
    ext = _model().encoder.packed_extent([100, 60], 100)
    args = (ext.lengths, ext.out_frames, ext.rows, 100, 8, ext.out_width)
    dims = (ext.num_tokens, ext.num_segs, ext.batch, ext.input_frames, ext.max_seg_len)
    words = torch.zeros(1 << 14, dtype=torch.int64)
    packing._NATIVE.fill_layout(*args, *dims, words, 1, ext.conv_specs)
    with pytest.raises(RuntimeError, match="not its stem's"):
        packing._NATIVE.fill_layout(*args, *dims, words, 1, ((1, 2),) * 3)
    with pytest.raises(RuntimeError, match="multiply to its rate"):
        packing._NATIVE.fill_layout(*args, *dims, words, 1, ((0, 2),) * 2)
    with pytest.raises(RuntimeError, match="does not fit"):
        short = (*dims[:3], ext.input_frames - 8, dims[4])
        packing._NATIVE.fill_layout(*args, *short, words, 1, ext.conv_specs)


# ---------------------------------------------------------------------------
# The forward
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_the_packed_stem_gives_each_segment_its_rows_outputs(target):
    device, dtype = target
    enc = _model(device, dtype).encoder
    x, lens = _batch(LENGTHS, device, dtype)
    x[0, LENGTHS[0] :] = 9.0  # what lies past a row's length is not part of it
    layout = enc.packed_layout(enc.packed_extent(LENGTHS, x.size(1)), x.device)
    got = layout.unpack(enc.subsampling.forward_packed(layout.pack(x), layout))
    for i, n in enumerate(LENGTHS):
        want, _ = enc.subsampling(x[i : i + 1, :n], lens[i : i + 1])
        frames = want.size(1)
        assert frames == int(layout.out_lengths[i])
        torch.testing.assert_close(got[i, :frames], want[0], **_tol(dtype), msg=f"row {i}, {n}")
        assert not got[i, frames:].any()


@torch.no_grad()
@pytest.mark.parametrize("prompted", [False, True])
def test_packed_equals_each_utterance_alone(target, prompted):
    device, dtype = target
    model = _model(device, dtype)
    x, lens = _batch(LENGTHS, device, dtype)
    ids = torch.arange(len(LENGTHS), device=device) % 4 if prompted else None
    kw = (lambda s: {}) if ids is None else (lambda s: {"prompt_ids": ids[s]})
    got, got_lens = model.encode_offline_packed(x, lens, LENGTHS, **kw(slice(None)))
    _, want_lens = model.encode_offline(x, lens)
    assert got_lens.tolist() == want_lens.tolist()
    for i, n in enumerate(LENGTHS):
        row = slice(i, i + 1)
        want, _ = model.encode_offline(x[row, :n], lens[row], **kw(row))
        frames = int(got_lens[i])
        torch.testing.assert_close(got[i, :frames], want[0, :frames], **_tol(dtype), msg=f"{i}")
        assert not got[i, frames:].any()
    if ids is not None:
        plain, _ = model.encode_offline_packed(x, lens)
        same = [torch.equal(a, b) for a, b in zip(got, plain)]
        assert same == [int(p) == PROMPTS["auto"] for p in ids]


@torch.no_grad()
def test_no_utterance_reads_another(target):
    device, dtype = target
    model = _model(device, dtype)
    x, lens = _batch(LENGTHS, device, dtype)
    base, _ = model.encode_offline_packed(x, lens, LENGTHS)
    for changed in (0, 5, 9):
        y = x.clone()
        y[changed, : LENGTHS[changed]] = 7 * torch.randn_like(y[changed, : LENGTHS[changed]])
        got, _ = model.encode_offline_packed(y, lens, LENGTHS)
        same = [torch.equal(a, b) for a, b in zip(got, base)]
        assert same == [i != changed for i in range(len(LENGTHS))]


def test_who_packs(monkeypatch):
    """Only where the attention kernel takes the trained window; the padded forward
    serves the rest in query blocks."""
    assert not _model().encoder.supports_packing  # CPU
    if not torch.cuda.is_available():
        return
    assert not _model("cuda").encoder.supports_packing  # fp32
    model = _model("cuda", torch.float16)
    encoder = model.encoder
    from oasr.jit.attention import fmha_backend_for

    served = fmha_backend_for(head_dim=64, dtype_str="float16", local=True) == "cxx"
    assert encoder.supports_packing == served
    monkeypatch.setattr("oasr.layers.attention.core._KERNEL_WINDOW", False)
    assert not encoder.supports_packing


# ---------------------------------------------------------------------------
# The graphs
# ---------------------------------------------------------------------------


@cuda_only
class TestEncoderOnlyGraphs:
    @pytest.fixture(autouse=True)
    def _no_grad(self):  # as a class decorator it returns a function, which pytest does not collect
        with torch.no_grad():
            yield

    def _cache(self, model, **kw):
        from oasr.engine.packed_graph import PackedOfflineGraphs

        if not model.encoder.supports_packing:
            pytest.skip("this GPU has no kernel for the packed forward")
        return PackedOfflineGraphs(
            model=model,
            device=torch.device("cuda"),
            max_tokens=512,
            max_rows=16,
            max_frames=800,
            encoder_only=True,
            **kw,
        )

    def test_a_replay_is_the_eager_forward_at_its_capacity(self):
        model = _model("cuda", torch.float16)
        cache = self._cache(model)
        x, lens = _batch(LENGTHS, "cuda", torch.float16)
        first, _ = cache.run(x, lens, LENGTHS)
        other, other_lens = _batch([len_ + 1 for len_ in LENGTHS], "cuda", torch.float16, seed=9)
        cache.run(other, other_lens)  # the static buffers now hold another batch
        replayed, out_lens = cache.run(x, lens, LENGTHS)
        assert cache.captures <= 2 and cache.hits == 3
        eager = self._cache(model)
        with eager.deferring():
            want, want_lens = eager.run(x, lens, LENGTHS)
        assert eager.fallback_deferred == 1 and not eager.captures
        assert torch.equal(first, want) and torch.equal(replayed, want)
        assert torch.equal(out_lens, want_lens)
        exact, _ = model.encode_offline_packed(x, lens, LENGTHS)
        torch.testing.assert_close(replayed, exact, **_tol(torch.float16))
        assert torch.isfinite(replayed).all()

    def test_a_conditioned_batch_runs_its_own_prompts(self):
        """Eager, at the same capacity: a graph would replay the prompt it captured."""
        model = _model("cuda", torch.float16)
        cache = self._cache(model)
        x, lens = _batch(LENGTHS, "cuda", torch.float16)
        plain, _ = cache.run(x, lens, LENGTHS)
        ids = torch.arange(len(LENGTHS), device="cuda") % 4
        got, _ = cache.run(x, lens, LENGTHS, {"prompt_ids": ids})
        assert cache.hits == 1
        same = [torch.equal(a, b) for a, b in zip(got, plain)]
        assert same == [int(p) == PROMPTS["auto"] for p in ids]

    def test_startup_captures_from_an_empty_batch(self):
        model = _model("cuda", torch.float16)
        cache = self._cache(model, capture_mode="startup")
        taken = cache.prewarm(MELS, torch.float16)
        assert taken == len(cache.token_buckets)
        x, lens = _batch(LENGTHS, "cuda", torch.float16)
        got, _ = cache.run(x, lens, LENGTHS)
        assert cache.hits == 1
        exact, _ = model.encode_offline_packed(x, lens, LENGTHS)
        torch.testing.assert_close(got, exact, **_tol(torch.float16))
