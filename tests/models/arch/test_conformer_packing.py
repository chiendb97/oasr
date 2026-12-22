# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Conformer sequence packing (``oasr/models/conformer/packing.py`` and the packed forward).

Packing runs a micro-batch as one gapless row, and each utterance must still
get the arithmetic a row of its own gets.  Checked here without a checkpoint,
on a small randomly-initialised encoder:

* **the layout** -- every index, against a direct per-segment construction;
* **the stem** -- one input row of stride-aligned segments gives each segment
  the padded forward's outputs, at every subsampling rate;
* **the convolution module** -- a causal segment reads ``GLU(pw1(0))`` before
  its first frame, as the padded forward's left padding does, not zero;
* **the attention** -- the rel-pos term folded at positions within a segment;
* **the encoder** -- packed equals the padded forward per row, causal or not.

Isolation is checked by perturbation: changing one segment's input leaves every
other segment's output *bit for bit* the same, which a tolerance cannot show.
The varlen depthwise kernel is in ``tests/kernels/test_conv.py``.
"""

from __future__ import annotations

import dataclasses
from typing import List

import pytest
import torch

from oasr.layers.attention.attention import RelPositionMultiHeadedAttention
from oasr.models.conformer import ConformerEncoder, ConformerEncoderConfig
from oasr.models.conformer.model import (
    Conv2dSubsampling2,
    Conv2dSubsampling4,
    Conv2dSubsampling6,
    Conv2dSubsampling8,
    ConvolutionModule,
    make_pad_mask,
)
from oasr.models.conformer.packing import (
    PackedCapacity,
    build_packed_layout,
    layout_from_extent,
    packed_capacity,
    packed_extent,
)

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

STEMS = [Conv2dSubsampling2, Conv2dSubsampling4, Conv2dSubsampling6, Conv2dSubsampling8]


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=cuda_only)])
def device(request):
    """Both devices: CUDA runs the kernels, and CPU the torch paths that are
    their references -- the per-segment convolution, the SDPA varlen lane."""
    return torch.device(request.param)


def _tol(dtype: torch.dtype) -> dict:
    if dtype == torch.float32:
        return {"rtol": 2e-3, "atol": 2e-3}
    return {"rtol": 3e-2, "atol": 3e-2}


def _skip_unsupported(dtype: torch.dtype, device) -> None:
    if torch.device(device).type != "cuda" and dtype != torch.float32:
        pytest.skip("half precision runs on CUDA")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("bf16 unsupported")


def _identity_layout(lengths: List[int], device) -> object:
    """A layout over already-subsampled segments: rate 1, ``n`` frames give ``n``."""
    return build_packed_layout(lengths, max(lengths), 1, lambda n: n, torch.device(device))


def _segments(layout) -> List[tuple]:
    """``(start, end)`` of each segment of the packed row."""
    cu = layout.cu_seqlens.tolist()
    return list(zip(cu[:-1], cu[1:]))


# ---------------------------------------------------------------------------
# The layout
# ---------------------------------------------------------------------------


class TestPackedLayout:
    LENGTHS = [37, 5, 80, 0, 52, 7]
    WIDTH = 80

    def _build(self, device="cpu"):
        sub = Conv2dSubsampling4(80, 64)
        lay = build_packed_layout(
            self.LENGTHS, self.WIDTH, 4, sub.output_frames, torch.device(device)
        )
        return sub, lay

    def test_every_index(self):
        sub, lay = self._build()
        outs = [sub.output_frames(t) for t in self.LENGTHS]
        rows = [b for b, n in enumerate(outs) if n > 0]
        width = sub.output_frames(self.WIDTH)
        assert (lay.batch, lay.out_width) == (len(self.LENGTHS), width)
        assert (lay.num_segs, lay.num_tokens) == (len(rows), sum(outs))
        assert lay.max_seg_len == max(outs)
        assert lay.out_lengths.tolist() == outs
        assert lay.valid_tokens == lay.num_tokens
        for name in ("cu_seqlens", "out_lengths", "positions", "seq_ids", "input_index"):
            assert getattr(lay, name).dtype == torch.int32, name
        assert lay.stem_index.dtype == torch.int32
        assert lay.unpack_index.dtype == torch.int64

        offset = 0
        for s, ((start, end), b) in enumerate(zip(_segments(lay), rows)):
            n_in, n_out = self.LENGTHS[b], outs[b]
            ar = torch.arange(n_out)
            assert end - start == n_out
            assert torch.equal(lay.positions[start:end].long(), ar)
            assert torch.equal(lay.seq_ids[start:end].long(), torch.full_like(ar, s))
            assert torch.equal(lay.stem_index[start:end].long(), ar + offset // 4)
            assert torch.equal(lay.unpack_index[start:end], ar + b * width)
            got = lay.input_index[offset : offset + n_in].long()
            assert torch.equal(got, torch.arange(n_in) + b * self.WIDTH)
            offset += -(-n_in // 4) * 4
        assert lay.input_frames == offset

    def test_rows_too_short_for_a_frame_have_no_segment(self):
        sub = Conv2dSubsampling4(80, 64)
        lay = build_packed_layout([3, 0], 3, 4, sub.output_frames, torch.device("cpu"))
        assert (lay.num_segs, lay.num_tokens, lay.input_frames) == (0, 0, 0)
        assert lay.cu_seqlens.tolist() == [0]
        assert lay.out_lengths.tolist() == [0, 0]

    def test_lengths_are_capped_at_the_width(self):
        sub = Conv2dSubsampling4(80, 64)
        capped = build_packed_layout([120], 80, 4, sub.output_frames, torch.device("cpu"))
        exact = build_packed_layout([80], 80, 4, sub.output_frames, torch.device("cpu"))
        assert capped.out_lengths.tolist() == exact.out_lengths.tolist()
        assert torch.equal(capped.input_index, exact.input_index)

    @cuda_only
    def test_a_cuda_layout_is_the_same(self):
        _, cpu = self._build("cpu")
        _, gpu = self._build("cuda")
        for name in LAYOUT_TENSORS:
            assert getattr(gpu, name).is_cuda
            assert torch.equal(getattr(gpu, name).cpu(), getattr(cpu, name)), name


LAYOUT_TENSORS = (
    "cu_seqlens",
    "positions",
    "seq_ids",
    "input_index",
    "stem_index",
    "unpack_index",
    "out_lengths",
)


class TestPackedCapacity:
    """A layout at fixed extents: what a packed CUDA graph replays."""

    LENGTHS = [37, 5, 80, 0, 52, 7]
    WIDTH = 80

    @staticmethod
    def _sub():
        return Conv2dSubsampling4(80, 64)

    def _extent(self, lengths=None):
        sub = self._sub()
        return sub, packed_extent(lengths or self.LENGTHS, self.WIDTH, 4, sub.output_frames)

    def test_the_batch_keeps_its_layout_and_the_padding_is_one_segment(self):
        sub, ext = self._extent()
        cap = packed_capacity(64, 8, 40, 4, sub.output_frames)
        exact = layout_from_extent(ext, torch.device("cpu"))
        lay = layout_from_extent(ext, torch.device("cpu"), cap)
        N, S, pad = ext.num_tokens, ext.num_segs, 64 - ext.num_tokens
        assert (lay.num_tokens, lay.valid_tokens, lay.num_segs) == (64, N, cap.segments)
        assert (lay.max_seg_len, lay.input_frames) == (cap.seg_len, cap.input_frames)
        # The batch's own tokens are laid out as at its own extents.
        for name in ("positions", "seq_ids", "stem_index"):
            assert torch.equal(getattr(lay, name)[:N], getattr(exact, name)), name
        assert torch.equal(lay.unpack_index, exact.unpack_index)
        assert torch.equal(lay.out_lengths, exact.out_lengths)
        F = ext.input_frames
        assert torch.equal(lay.input_index[:F], exact.input_index)
        assert torch.equal(
            lay.input_index[F:], torch.zeros(cap.input_frames - F, dtype=torch.int32)
        )
        # The padding: one more segment, positions from 0, then empty slots.
        cu = lay.cu_seqlens.tolist()
        assert cu[: S + 1] == exact.cu_seqlens.tolist()
        assert cu[S + 1 :] == [64] * (cap.segments - S)
        assert lay.positions[N:].tolist() == list(range(pad))
        assert lay.seq_ids[N:].tolist() == [S] * pad
        assert lay.stem_index[N:].tolist() == [0] * pad

    def test_a_full_capacity_has_no_padding_segment(self):
        sub, ext = self._extent()
        cap = packed_capacity(ext.num_tokens, 8, 40, 4, sub.output_frames)
        lay = layout_from_extent(ext, torch.device("cpu"), cap)
        assert lay.cu_seqlens.tolist()[ext.num_segs :] == [ext.num_tokens] * (
            cap.segments - ext.num_segs + 1
        )

    def test_what_a_capacity_holds(self):
        sub, ext = self._extent()
        N, S, Tm = ext.num_tokens, ext.num_segs, ext.max_seg_len

        def cap(**kw):
            base = {
                "tokens": N + 4,
                "rows": 8,
                "segments": S + 1,
                "seg_len": Tm,
                "input_frames": ext.input_frames,
            }
            base.update(kw)
            return PackedCapacity(**base)

        assert cap().holds(ext)
        assert not cap(tokens=N - 1).holds(ext)
        assert not cap(rows=ext.batch - 1).holds(ext)
        assert not cap(segments=S).holds(ext)  # no slot for the padding
        assert cap(tokens=N, segments=S).holds(ext)  # no padding, no slot for it
        assert not cap(seg_len=Tm - 1).holds(ext)
        # Padding longer than a segment splits, a segment slot each.
        assert not cap(tokens=N + Tm + 1).holds(ext)
        assert cap(tokens=N + Tm + 1, segments=S + 2).holds(ext)
        assert not cap(input_frames=ext.input_frames - 1).holds(ext)
        with pytest.raises(ValueError, match="does not fit"):
            layout_from_extent(ext, torch.device("cpu"), cap(tokens=N - 1))

    def test_a_batch_with_no_tokens_is_all_padding(self):
        """A row too short for one output frame, alone: the capacity is all
        padding, so the bucket still runs -- what a capture before any traffic
        lays out."""
        sub, ext = self._extent()
        N, S, Tm = ext.num_tokens, ext.num_segs, ext.max_seg_len
        empty = packed_extent([3], 3, 4, sub.output_frames)
        assert empty.num_tokens == 0 and empty.batch == 1
        cap = PackedCapacity(
            tokens=N + 4, rows=8, segments=S + 1, seg_len=Tm, input_frames=ext.input_frames
        )
        k = -(-cap.tokens // Tm)  # segments the padding takes
        assert k <= cap.segments and cap.holds(empty)
        lay = layout_from_extent(empty, torch.device("cpu"), cap)
        bounds = [min(i * Tm, cap.tokens) for i in range(k + 1)]
        assert lay.cu_seqlens.tolist() == bounds + [cap.tokens] * (cap.segments - k)
        assert lay.positions.tolist() == [i % Tm for i in range(cap.tokens)]
        assert lay.unpack_index.numel() == 0 and lay.out_lengths.tolist() == [0]
        assert not dataclasses.replace(cap, segments=k - 1).holds(empty)

    @pytest.mark.parametrize("stem", STEMS, ids=lambda c: c.__name__)
    def test_the_input_row_bound_holds_every_batch(self, stem):
        """``packed_capacity`` sizes the stem's input row from the tokens and
        the rows: any batch of at most that many of each fits it."""
        sub = stem(80, 64)
        rate = sub.subsampling_rate
        gen = torch.Generator().manual_seed(0)
        for _ in range(200):
            lengths = torch.randint(
                0, 400, (int(torch.randint(1, 9, (1,), generator=gen)),), generator=gen
            ).tolist()
            ext = packed_extent(lengths, 400, rate, sub.output_frames)
            if not ext.num_tokens:
                continue
            cap = packed_capacity(
                ext.num_tokens, ext.batch, ext.max_seg_len, rate, sub.output_frames
            )
            assert ext.input_frames <= cap.input_frames
            assert cap.holds(ext)

    def test_into_a_buffer(self, device):
        """``into`` receives the indices, and the layout's tensors view it."""
        sub, ext = self._extent()
        cap = packed_capacity(64, 8, 40, 4, sub.output_frames)
        buf = torch.full((cap.layout_words + 5,), -1, dtype=torch.int64, device=device)
        lay = layout_from_extent(ext, torch.device(device), cap, into=buf)
        ref = layout_from_extent(ext, torch.device("cpu"), cap)
        lo, hi = buf.data_ptr(), buf.data_ptr() + buf.numel() * 8
        for name in LAYOUT_TENSORS:
            t = getattr(lay, name)
            assert lo <= t.data_ptr() < hi, name
            assert torch.equal(t.cpu(), getattr(ref, name)), name
        assert buf[cap.layout_words :].tolist() == [-1] * 5
        with pytest.raises(ValueError, match="int64 words"):
            layout_from_extent(ext, torch.device(device), cap, into=buf[:10])


@pytest.mark.requires_assets("OASR_C")  # test-cpu.yml builds no extension
class TestNativePlanner:
    """``_C.packing`` plans what the numpy reference plans, exactly: the extent,
    and every index of the layout, at a batch's own extents and at capacities --
    padding in one segment or several, rows too short for a frame, and a batch
    with no tokens at all."""

    @staticmethod
    def _reference(monkeypatch):
        from oasr.models.conformer import packing

        assert packing._NATIVE is not None, "_C was built without the packing planner"
        monkeypatch.setattr(packing, "_NATIVE", None)

    @pytest.mark.parametrize("stem", STEMS, ids=lambda c: c.__name__)
    def test_it_plans_what_the_reference_plans(self, stem, monkeypatch):
        import random

        sub = stem(80, 32)
        rate, of, specs = sub.subsampling_rate, sub.output_frames, sub._conv_specs
        gen = random.Random(stem.__name__)
        cases = []
        for _ in range(300):
            width = gen.randint(1, 700)
            lengths = [gen.randint(-2, width + 3) for _ in range(gen.randint(0, 10))]
            ext = packed_extent(lengths, width, rate, of, specs)
            seg_len = max(ext.max_seg_len, 1) + gen.choice([0, 2, 40])
            extra = gen.choice([0, 1, 5, seg_len, 3 * seg_len + 1])
            cap = packed_capacity(ext.num_tokens + extra or 4, 12, seg_len, rate, of)
            plans = [layout_from_extent(ext, torch.device("cpu"), cap)] if cap.holds(ext) else []
            if ext.num_tokens:
                plans.append(layout_from_extent(ext, torch.device("cpu")))
            cases.append((lengths, width, cap if plans and cap.holds(ext) else None, ext, plans))

        self._reference(monkeypatch)
        for lengths, width, cap, ext, plans in cases:
            ref = packed_extent(lengths, width, rate, of, specs)
            for name in ("lengths", "out_frames", "rows"):
                assert torch.equal(
                    torch.from_numpy(getattr(ext, name)), torch.from_numpy(getattr(ref, name))
                ), name
            assert dataclasses.astuple(ext)[3:] == dataclasses.astuple(ref)[3:]
            refs = [layout_from_extent(ref, torch.device("cpu"), cap)] if cap is not None else []
            if ref.num_tokens:
                refs.append(layout_from_extent(ref, torch.device("cpu")))
            assert len(refs) == len(plans)
            for got, want in zip(plans, refs):
                for name in LAYOUT_TENSORS:
                    assert torch.equal(getattr(got, name), getattr(want, name)), (name, lengths)
                for name in ("batch", "out_width", "num_segs", "num_tokens", "valid_tokens"):
                    assert getattr(got, name) == getattr(want, name), name

    def test_a_batch_its_dims_do_not_hold_is_refused_not_written(self):
        """The binding checks every extent it writes through: a caller's mistake
        is an error, not a heap overrun."""
        from oasr.models.conformer import packing

        sub = Conv2dSubsampling4(80, 32)
        ext = packed_extent([400, 300], 400, 4, sub.output_frames, sub._conv_specs)
        words = torch.zeros(1 << 16, dtype=torch.int64)
        args = (ext.lengths, ext.out_frames, ext.rows, 400, 4, ext.out_width)
        dims = (ext.num_tokens, ext.num_segs, ext.batch, ext.input_frames, ext.max_seg_len)
        packing._NATIVE.fill_layout(*args, *dims, words)
        too_small = [
            (ext.num_tokens - 1, *dims[1:]),
            (dims[0], ext.num_segs - 1, *dims[2:]),
            (*dims[:2], ext.batch - 1, *dims[3:]),
            (*dims[:3], ext.input_frames - 1, dims[4]),
        ]
        for bad in too_small:
            with pytest.raises(RuntimeError, match="does not fit"):
                packing._NATIVE.fill_layout(*args, *bad, words)
        with pytest.raises(RuntimeError, match="int64 words"):
            packing._NATIVE.fill_layout(*args, *dims, words[:10])
        # Padding with no segment length to cut it into, and a row whose
        # encoder frames would unpack past it: refused, not laid out.
        padded = (ext.num_tokens + 5, ext.num_segs + 1, *dims[2:4], 0)
        with pytest.raises(RuntimeError, match="segment length"):
            packing._NATIVE.fill_layout(*args, *padded, words)
        long_row = ext.out_frames.copy()
        long_row[0] = ext.out_width + 1
        with pytest.raises(RuntimeError, match="output width"):
            packing._NATIVE.fill_layout(
                ext.lengths, long_row, ext.rows, 400, 4, ext.out_width, *dims, words
            )


# ---------------------------------------------------------------------------
# The stem: one row of stride-aligned segments
# ---------------------------------------------------------------------------


def _packed_stem(embed, xs: torch.Tensor, layout) -> torch.Tensor:
    B, T, F = xs.shape
    row = xs.reshape(B * T, F).index_select(0, layout.input_index).unsqueeze(0)
    return embed.subsample(row)[0].index_select(0, layout.stem_index)


@pytest.mark.parametrize("stem", STEMS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_the_packed_stem_gives_each_segment_its_rows_outputs(stem, dtype, device):
    """The stem is a valid convolution, so a segment that starts on the
    stride grid gets exactly the outputs its padded row gets."""
    _skip_unsupported(dtype, device)
    torch.manual_seed(0)
    embed = stem(80, 64).eval().to(device=device, dtype=dtype)
    lengths = [37, 80, 52, 11, 61, 3]
    xs = torch.randn(len(lengths), 80, 80, device=device, dtype=dtype)
    lay = build_packed_layout(
        lengths, 80, embed.subsampling_rate, embed.output_frames, torch.device(device)
    )

    with torch.no_grad():
        packed = _packed_stem(embed, xs, lay)
        ref = embed.subsample(xs)
        _, _, mask = embed(xs, make_pad_mask(torch.tensor(lengths, device=device), 80)[:, None])
    assert lay.out_lengths.tolist() == mask.squeeze(1).sum(-1).tolist()
    rows = [b for b, n in enumerate(lay.out_lengths.tolist()) if n > 0]
    for (start, end), b in zip(_segments(lay), rows):
        torch.testing.assert_close(packed[start:end], ref[b, : end - start], **_tol(dtype))


@pytest.mark.parametrize("stem", STEMS, ids=lambda c: c.__name__)
def test_the_packed_stem_never_reads_another_segment(stem, device):
    """Bit for bit: rewriting every frame outside a segment (its neighbours and
    the alignment frames between them) leaves its outputs unchanged."""
    torch.manual_seed(1)
    embed = stem(80, 64).eval().to(device=device)
    lengths = [37, 52, 61]
    xs = torch.randn(3, 64, 80, device=device)
    lay = build_packed_layout(
        lengths, 64, embed.subsampling_rate, embed.output_frames, torch.device(device)
    )
    other = torch.randn_like(xs) * 100
    other[1, : lengths[1]] = xs[1, : lengths[1]]
    with torch.no_grad():
        a, b = _packed_stem(embed, xs, lay), _packed_stem(embed, other, lay)
    start, end = _segments(lay)[1]
    assert torch.equal(a[start:end], b[start:end])
    assert not torch.equal(a[: _segments(lay)[0][1]], b[: _segments(lay)[0][1]])


# ---------------------------------------------------------------------------
# The convolution module
# ---------------------------------------------------------------------------


def _conv_module(causal: bool, dtype, device) -> ConvolutionModule:
    conv = ConvolutionModule(
        32, kernel_size=15, norm="layer_norm" if causal else "batch_norm", causal=causal
    )
    return conv.eval().to(device=device, dtype=dtype)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_the_conv_module_gives_each_segment_a_row_of_its_own(causal, dtype, device):
    _skip_unsupported(dtype, device)
    torch.manual_seed(0)
    conv = _conv_module(causal, dtype, device)
    lengths = [13, 7, 21, 1]
    segs = [torch.randn(1, t, 32, device=device, dtype=dtype) for t in lengths]
    lay = _identity_layout(lengths, device)
    with torch.no_grad():
        packed = conv.forward_packed(torch.cat(segs, dim=1), lay)
        refs = [conv(s)[0] for s in segs]
    for (start, end), ref in zip(_segments(lay), refs):
        torch.testing.assert_close(packed[:, start:end], ref, **_tol(dtype))


def test_a_causal_segment_reads_the_padded_forwards_left_context(device):
    """``forward`` pads the module's *input* with zeros, ahead of the biased
    ``pointwise_conv1`` and the GLU, so what the depthwise convolution reads
    before a segment is ``GLU(b1)``.  A zero there would be off by the bias's
    reach into the first ``lorder`` frames -- and a per-frame oracle would not
    see it, which is why this asserts which context, not only closeness."""
    torch.manual_seed(2)
    conv = _conv_module(True, torch.float32, device)
    with torch.no_grad():
        conv.pointwise_conv1.bias.mul_(0).add_(3.0)  # make the context loud
        x = torch.randn(1, 20, 32, device=device)
        lay = _identity_layout([20], device)
        packed = conv.forward_packed(x, lay)
        ref, _ = conv(x)
        # The same module with a zero left context: the depthwise input padded
        # after the GLU instead of before ``pointwise_conv1``.
        y = conv.glu(conv.pointwise_conv1(x))
        y = conv.depthwise_conv(y, padding=(conv.lorder, 0))
        zero_context = conv.pointwise_conv2(conv.norm_activation(y))
    torch.testing.assert_close(packed, ref, rtol=1e-5, atol=1e-5)
    assert (packed[:, : conv.lorder] - zero_context[:, : conv.lorder]).abs().max() > 1e-2
    torch.testing.assert_close(
        packed[:, conv.lorder :], zero_context[:, conv.lorder :], rtol=1e-5, atol=1e-5
    )


def test_the_left_context_is_built_once_and_follows_the_weights(device):
    conv = _conv_module(True, torch.float32, device)
    x = torch.randn(1, 4, 32, device=device)
    first = conv._left_context(x)
    assert conv._left_context(x) is first
    with torch.no_grad():
        conv.pointwise_conv1.bias.add_(1.0)
    second = conv._left_context(x)
    assert second is not first and not torch.equal(second, first)
    assert len(conv._retired_left_contexts) == 1 and conv._retired_left_contexts[0] is first


@pytest.mark.parametrize("causal", [False, True])
def test_the_conv_module_never_reads_another_segment(causal, device):
    torch.manual_seed(3)
    conv = _conv_module(causal, torch.float32, device)
    lengths = [13, 7, 21]
    lay = _identity_layout(lengths, device)
    x = torch.randn(1, sum(lengths), 32, device=device)
    other = torch.randn_like(x) * 100
    start, end = _segments(lay)[1]
    other[:, start:end] = x[:, start:end]
    with torch.no_grad():
        a, b = conv.forward_packed(x, lay), conv.forward_packed(other, lay)
    assert torch.equal(a[:, start:end], b[:, start:end])


# ---------------------------------------------------------------------------
# The attention
# ---------------------------------------------------------------------------


def _attention(device, dtype) -> tuple:
    torch.manual_seed(4)
    attn = RelPositionMultiHeadedAttention(4, 64, query_bias=True, key_bias=True, value_bias=True)
    attn = attn.eval().to(device=device, dtype=dtype)
    table = torch.randn(1, 128, 64, device=device, dtype=dtype)
    attn.bind_position_table(lambda: table)
    return attn, table


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_packed_attention_is_each_segment_alone(dtype, device):
    """Against the ``matrix_bd`` form per segment: the fold at positions
    within a segment is the same score, rounded differently."""
    _skip_unsupported(dtype, device)
    attn, table = _attention(device, dtype)
    lengths = [37, 5, 64, 20]
    lay = _identity_layout(lengths, device)
    x = torch.randn(1, sum(lengths), 64, device=device, dtype=dtype)
    with torch.no_grad():
        packed, _ = attn(x, pos_emb=table[:, : lay.max_seg_len], layout=lay)
        for start, end in _segments(lay):
            t = end - start
            # No key lengths: the additive mask, so the ``matrix_bd`` path.
            mask = torch.zeros(1, 1, t, device=device, dtype=dtype)
            ref, _ = attn(x[:, start:end], mask, table[:, :t])
            torch.testing.assert_close(packed[:, start:end], ref, **_tol(dtype))


def test_packed_attention_never_reads_another_segment(device):
    attn, table = _attention(device, torch.float32)
    lengths = [37, 5, 64]
    lay = _identity_layout(lengths, device)
    x = torch.randn(1, sum(lengths), 64, device=device)
    other = torch.randn_like(x) * 100
    start, end = _segments(lay)[1]
    other[:, start:end] = x[:, start:end]
    with torch.no_grad():
        a, _ = attn(x, pos_emb=table[:, : lay.max_seg_len], layout=lay)
        b, _ = attn(other, pos_emb=table[:, : lay.max_seg_len], layout=lay)
    assert torch.equal(a[:, start:end], b[:, start:end])


def test_grouped_query_attention_is_not_packed():
    """The fold needs a key head per query head, so such an encoder declares
    no packing and the engine refuses it at construction."""
    common = {"input_size": 80, "output_size": 64, "num_blocks": 1, "linear_units": 64}
    mha = ConformerEncoder(ConformerEncoderConfig(attention_heads=4, **common))
    gqa = ConformerEncoder(
        ConformerEncoderConfig(attention_heads=4, n_kv_head=2, head_dim=16, **common)
    )
    assert mha.supports_packing and not gqa.supports_packing


# ---------------------------------------------------------------------------
# The encoder
# ---------------------------------------------------------------------------


def _make_encoder(
    dtype: torch.dtype, device, *, num_blocks: int = 2, causal: bool = False
) -> ConformerEncoder:
    enc = ConformerEncoder(
        ConformerEncoderConfig(
            input_size=80,
            output_size=64,
            num_blocks=num_blocks,
            attention_heads=2,
            linear_units=128,
            use_cnn_module=True,
            cnn_module_kernel=15,
            causal=causal,
            cnn_module_norm="layer_norm" if causal else "batch_norm",
        )
    )
    return enc.eval().to(device=device, dtype=dtype)


def _batch(lengths: List[int], device, dtype, width: int = 0) -> tuple:
    width = max(width, max(lengths))
    xs = torch.randn(len(lengths), width, 80, device=device, dtype=dtype)
    return xs, torch.tensor(lengths, dtype=torch.long, device=device)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_packed_equals_single_utterance(dtype, causal, device):
    """Each row's valid frames are what the utterance gives alone (B = 1)."""
    _skip_unsupported(dtype, device)
    torch.manual_seed(2)
    enc = _make_encoder(dtype, device, causal=causal)
    lengths = [37, 80, 52, 61]
    xs, lens = _batch(lengths, device, dtype)

    with torch.no_grad():
        packed, packed_mask = enc.forward_packed(xs, lens)
        out_lens = packed_mask.squeeze(1).sum(-1).tolist()
        for i, t in enumerate(lengths):
            ref_i, mask_i = enc(xs[i : i + 1, :t], lens[i : i + 1])
            assert int(mask_i.sum()) == out_lens[i]
            n = out_lens[i]
            torch.testing.assert_close(packed[i : i + 1, :n], ref_i[:, :n], **_tol(dtype))
            # Zero past the row's length, like a padded forward's head input.
            assert not packed[i, n:].any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_packed_equals_the_padded_batch_for_a_causal_encoder(dtype, device):
    """Causal, the padded batch is a row's arithmetic too: nothing reads a
    padded frame, so the two forwards agree row by row."""
    _skip_unsupported(dtype, device)
    torch.manual_seed(5)
    enc = _make_encoder(dtype, device, causal=True)
    xs, lens = _batch([37, 80, 52, 61], device, dtype)
    with torch.no_grad():
        ref, ref_mask = enc(xs, lens)
        packed, packed_mask = enc.forward_packed(xs, lens)
    assert packed.shape == ref.shape
    assert torch.equal(packed_mask, ref_mask)
    valid = ref_mask.squeeze(1).unsqueeze(-1)
    torch.testing.assert_close(packed * valid, ref * valid, **_tol(dtype))


def test_host_lengths_give_the_same_forward(device):
    """With the host's lengths nothing is read back, and nothing changes."""
    torch.manual_seed(6)
    enc = _make_encoder(torch.float32, device, causal=True)
    lengths = [37, 80, 52]
    xs, lens = _batch(lengths, device, torch.float32)
    with torch.no_grad():
        read, read_mask = enc.forward_packed(xs, lens)
        given, given_mask = enc.forward_packed(xs, lens, lengths)
    assert torch.equal(read, given) and torch.equal(read_mask, given_mask)


def test_rows_too_short_for_a_frame(device):
    """A row of fewer frames than the stem's window has no encoder frame: it
    packs to nothing, its output row is zero, and the others are unaffected."""
    torch.manual_seed(7)
    enc = _make_encoder(torch.float32, device)
    xs, lens = _batch([40, 4, 33], device, torch.float32)
    with torch.no_grad():
        out, mask = enc.forward_packed(xs, lens)
        short, short_mask = enc.forward_packed(xs[1:2], lens[1:2])
        alone, _ = enc.forward_packed(xs[2:3, :33], lens[2:3])
    assert mask.squeeze(1).sum(-1).tolist()[1] == 0 and not out[1].any()
    assert not short_mask.any() and not short.any()
    n = int(mask[2].sum())
    torch.testing.assert_close(out[2, :n], alone[0, :n], **_tol(torch.float32))


@pytest.mark.parametrize("causal", [False, True])
def test_the_encoder_never_reads_another_row(causal, device):
    """Bit for bit, through every layer: rewrite the other rows, including the
    padding of this one, and its output does not move."""
    torch.manual_seed(8)
    enc = _make_encoder(torch.float32, device, causal=causal)
    lengths = [37, 52, 61]
    xs, lens = _batch(lengths, device, torch.float32)
    other = torch.randn_like(xs) * 10
    other[1, : lengths[1]] = xs[1, : lengths[1]]
    with torch.no_grad():
        a, mask = enc.forward_packed(xs, lens, lengths)
        b, _ = enc.forward_packed(other, lens, lengths)
    n = int(mask[1].sum())
    assert torch.equal(a[1, :n], b[1, :n])
    assert not torch.equal(a[0], b[0])
