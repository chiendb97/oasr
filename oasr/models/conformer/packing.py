# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Sequence-packing layout for the Conformer encoders (WeNet's and Nemotron's).

Packing runs a micro-batch's utterances as one gapless row ``(1, N, D)``: ``N``
is the sum of their encoder frames and nothing else, so no layer computes a
padded frame.  Every per-frame operator runs on the row unchanged, and the
three that mix frames keep each utterance -- a *segment* -- to itself:

* **Subsampling** runs on one input row holding the segments back to back, each
  starting at a multiple of the subsampling rate.  The stem is a valid
  convolution, so an output frame of a segment reads that segment's input
  frames only, and it lands on the row's output grid at the segment's offset
  over the rate: one gather keeps a segment's outputs and drops the frames
  between them.
  A stem that *pads* its stages (Nemotron's causal one) reads past a segment's
  edges, where a row of its own reads zero.  Its segments are laid out ``gap``
  output slots apart and the layout names the rows of each stage's input to zero
  first (``stem_edges``): two before a segment and one after it.
* **Attention** is ``fmha_varlen`` over ``cu_seqlens``, with the rel-pos term
  folded into the keys at each token's position *within its segment*.
* **The depthwise convolution** is the varlen kernel, a segment's left context
  what the padded forward pads that row with.

:func:`build_packed_layout` computes where every frame goes on the host, from
host lengths, and sends the indices to the device in one copy: nothing in a
packed forward reads the device back.

Fixed extents
-------------
A CUDA graph replays the shapes it was captured with, so a packed forward that
a graph serves runs at a :class:`PackedCapacity` -- a token count, segment
slots, the longest segment the attention launch covers, and the stem's input
frames -- whatever the batch.  :func:`layout_from_extent` lays a batch out at
one: its tokens first, then the tokens that fill the row to capacity, which
form segments of their own -- one, unless they are longer than a segment may
be.  Every row of the forward then belongs to exactly one segment, so the
padding is computed like an utterance -- finite, and kept from every real
segment by the same isolation -- and nothing it holds reaches a real token.
The segment slots past it are empty, which costs the attention launch idle
blocks only; the convolution runs one block per row (``seq_ids``), so it has
none.  A batch with no tokens at all is all padding, which is how a capture
is taken before any batch has arrived.

Planned in C++
--------------
Under a CUDA graph the planning is most of what the host does for a packed
forward, and in numpy it is a few dozen array operations whose cost is their
binding overhead: ~130 us of the step-loop thread per micro-batch at one row.
``_C.packing`` (``csrc/packing/packed_layout.cc``) computes the extent and
writes the layout in one call each.  The numpy code here is the reference and
the fallback for a build without ``_C``; the two agree exactly
(``tests/models/arch/test_conformer_packing.py``).  ``OASR_PACKING_NATIVE=0``
forces the numpy planner, for an A/B or a rollback.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import torch

_INT32_MAX = 2**31 - 1

#: Rows a stage of a gapped stem reads before a segment and past it: its padding,
#: for the kernel 3 and stride 2 such a stem's stages have.
EDGE_LEFT, EDGE_RIGHT = 2, 1
_EDGE_ROWS = EDGE_LEFT + EDGE_RIGHT

#: The C++ planner, when ``_C`` was built; ``None`` plans in numpy (the reference).
_NATIVE = None
if os.environ.get("OASR_PACKING_NATIVE", "1") != "0":
    try:
        from oasr import _C as _oasr_C  # type: ignore[attr-defined]

        _NATIVE = _oasr_C.packing
    except (ImportError, AttributeError):  # pragma: no cover - a build without _C
        _NATIVE = None

#: ``0, 1, 2, ...``, shared and grown on demand: a layout's indices are offsets
#: into it, so planning one allocates no ``arange`` of its own.
_ARANGE = np.arange(1 << 16, dtype=np.int64)


def _arange(n: int) -> np.ndarray:
    global _ARANGE
    if n > _ARANGE.size:
        _ARANGE = np.arange(max(n, 2 * _ARANGE.size), dtype=np.int64)
    return _ARANGE[:n]


@dataclass(frozen=True)
class PackedExtent:
    """A micro-batch's packed shape, from its host lengths alone.

    Cheap to compute, and all a caller needs to choose a capacity
    (:meth:`PackedCapacity.holds`) before laying the batch out.

    Attributes
    ----------
    lengths : ndarray
        ``(B,)`` valid input frames per row, capped at ``input_width``.
    out_frames : ndarray
        ``(B,)`` encoder frames per row.
    rows : ndarray
        The rows with at least one encoder frame -- the segments -- in batch order.
    input_width, rate, out_width : int
        ``T_in`` of the padded features, the stem's stride, and the padded
        output's frames per row.
    num_tokens, max_seg_len, input_frames : int
        The segments' encoder frames together, the longest segment's, and the
        packed input row's frames (each segment's span rounded up to the rate).
    gap : int
        Spare output slots before the first segment and after each, for a stem
        that pads; 0 for one of valid convolutions.
    conv_specs : tuple of (int, int)
        The stem's ``(kernel, stride)`` per stage, as valid convolutions: a padded
        stage's kernel less its padding.  A gapped layout needs them.
    """

    lengths: np.ndarray
    out_frames: np.ndarray
    rows: np.ndarray
    input_width: int
    rate: int
    out_width: int
    num_tokens: int
    max_seg_len: int
    input_frames: int
    gap: int = 0
    conv_specs: Tuple[Tuple[int, int], ...] = ()

    @property
    def batch(self) -> int:
        return int(self.lengths.size)

    @property
    def edge_levels(self) -> int:
        """Stages whose input has rows to zero."""
        return len(self.conv_specs) if self.gap else 0

    @property
    def num_segs(self) -> int:
        return int(self.rows.size)


def packed_extent(
    lengths: Sequence[int],
    input_width: int,
    rate: int,
    out_frames: Callable[[int], int],
    conv_specs: Optional[Sequence[Tuple[int, int]]] = None,
    gap: int = 0,
) -> PackedExtent:
    """The packed shape of a batch of ``lengths`` input frames (see :func:`build_packed_layout`).

    ``conv_specs`` -- the stem's ``(kernel, stride)`` per valid convolution,
    which ``out_frames`` applies -- lets the C++ planner compute it.  ``gap`` is
    the output slots kept free around each segment (:class:`PackedExtent`).
    """
    if gap and not conv_specs:
        raise ValueError("a gapped layout needs its stem's conv_specs")
    specs = tuple((int(k), int(s)) for k, s in conv_specs) if gap and conv_specs else ()
    if _NATIVE is not None and conv_specs is not None:
        lens, outs, rows, n, tm, frames, width = _NATIVE.packed_extent(
            [int(t) for t in lengths], int(input_width), int(rate), conv_specs, int(gap)
        )
        return PackedExtent(
            lengths=lens,
            out_frames=outs,
            rows=rows,
            input_width=int(input_width),
            rate=int(rate),
            out_width=width,
            num_tokens=n,
            max_seg_len=tm,
            input_frames=frames,
            gap=int(gap),
            conv_specs=specs,
        )
    lens = np.clip(np.asarray(lengths, dtype=np.int64), 0, input_width)
    batch = int(lens.size)
    outs = np.fromiter(map(out_frames, lens.tolist()), dtype=np.int64, count=batch)
    rows = np.flatnonzero(outs > 0)
    seg_out = outs[rows]
    span = _segment_spans(lens[rows], seg_out, rate, gap)
    return PackedExtent(
        lengths=lens,
        out_frames=outs,
        rows=rows,
        input_width=int(input_width),
        rate=int(rate),
        out_width=max(int(out_frames(int(input_width))), 0),
        num_tokens=int(seg_out.sum()),
        max_seg_len=int(seg_out.max()) if rows.size else 0,
        input_frames=rate * gap + int(span.sum()),
        gap=int(gap),
        conv_specs=specs,
    )


def _segment_spans(lengths: np.ndarray, outs: np.ndarray, rate: int, gap: int) -> np.ndarray:
    """Input frames each segment takes in the stem's row, whole output slots of them."""
    spans: np.ndarray = rate * (outs + gap) if gap else -(-lengths // rate) * rate
    return spans


def segment_input_slack(rate: int, out_frames: Callable[[int], int]) -> int:
    """Most input frames a segment's span holds past ``rate`` per encoder frame.

    A segment of ``n`` input frames spans ``n`` rounded up to the rate and gives
    ``out_frames(n)`` encoder frames, so the packed input row of ``S`` segments
    and ``N`` encoder frames has at most ``rate * N + S * slack`` frames.  The
    difference is periodic in ``n`` with period ``rate`` once ``out_frames``
    steps by one per ``rate`` frames, so a few periods past the stem's window
    find its maximum.
    """
    slack, first = 0, None
    for n in range(1, 64 * rate + 1):
        k = out_frames(n)
        if k <= 0:
            continue
        first = n if first is None else first
        slack = max(slack, -(-n // rate) * rate - rate * k)
        if n >= first + 8 * rate:
            break
    return slack


@dataclass(frozen=True)
class PackedCapacity:
    """The fixed extents of a packed forward: what a CUDA graph is captured at.

    Attributes
    ----------
    tokens : int
        Rows of the packed row ``N_cap``; a batch's tokens, then padding tokens.
    rows : int
        Batch rows whose lengths the layout carries (``out_lengths``).
    segments : int
        Segment slots: the batch's segments, the padding's, then empty ones.
    seg_len : int
        The longest segment the attention launch covers, padding included.
    input_frames : int
        Frames of the stem's input row.
    edge_levels : int
        Stages of a gapped stem (:attr:`PackedExtent.edge_levels`), else 0.
    """

    tokens: int
    rows: int
    segments: int
    seg_len: int
    input_frames: int
    edge_levels: int = 0

    def holds(self, extent: PackedExtent) -> bool:
        """Whether ``extent`` lays out at this capacity (:func:`layout_from_extent`)."""
        pad = self.tokens - extent.num_tokens
        return (
            pad >= 0
            and extent.batch <= self.rows
            and extent.num_segs + _pad_segments(pad, self.seg_len) <= self.segments
            and extent.max_seg_len <= self.seg_len
            and extent.input_frames <= self.input_frames
            and extent.edge_levels == self.edge_levels
        )

    @property
    def layout_words(self) -> int:
        """int64 words of a layout at this capacity (:func:`layout_from_extent`'s ``into``)."""
        return _layout_words(
            self.tokens, self.segments, self.rows, self.input_frames, self.edge_levels
        )


def packed_capacity(
    tokens: int,
    rows: int,
    seg_len: int,
    rate: int,
    out_frames: Callable[[int], int],
    gap: int = 0,
    edge_levels: int = 0,
) -> PackedCapacity:
    """The capacity for ``tokens`` packed tokens from at most ``rows`` batch rows.

    One segment slot per row a batch can have -- never more than its tokens --
    and one for the padding, or as many as a row of padding alone needs; the
    attention launch covers ``seg_len`` positions, no more than the tokens; the
    stem's input row holds what the most segments' spans can
    (:func:`segment_input_slack`), or, for a stem that keeps ``gap`` slots around
    each, exactly that many more.
    """
    tokens, rows = max(1, int(tokens)), max(1, int(rows))
    seg_len = max(1, min(int(seg_len), tokens))
    segs = min(rows, tokens)
    return PackedCapacity(
        tokens=tokens,
        rows=rows,
        segments=max(segs, _pad_segments(tokens, seg_len)) + 1,
        seg_len=seg_len,
        input_frames=(
            rate * (tokens + gap * (segs + 1))
            if gap
            else rate * tokens + segs * segment_input_slack(rate, out_frames)
        ),
        edge_levels=edge_levels if gap else 0,
    )


def _pad_segments(pad: int, seg_len: int) -> int:
    """Segments ``pad`` padding tokens form, none longer than ``seg_len``."""
    return -(-pad // seg_len) if pad > 0 else 0


def _layout_words(
    tokens: int, segments: int, rows: int, input_frames: int, edge_levels: int = 0
) -> int:
    # ``unpack_index`` and ``stem_edges`` (int64), then the int32 arrays: stem index, positions,
    # segment ids, cu_seqlens, output lengths, input index.
    n32 = 3 * tokens + segments + 1 + rows + input_frames
    return tokens + edge_levels * segments * _EDGE_ROWS + (n32 + 1) // 2


@dataclass(frozen=True)
class PackedLayout:
    """Where every utterance's frames sit in one packed forward.

    A segment is a batch row with at least one encoder frame, in batch order: a
    row too short to give one has none, and its output row is all padding.  At
    a capacity the row continues past the batch's tokens with padding tokens,
    one more segment, and empty segment slots after it.

    Attributes
    ----------
    batch : int
        Rows of the padded batch the segments came from.
    out_width : int
        Encoder frames per row of the padded output: the padded forward's width.
    num_segs : int
        ``S``, the segment slots the forward launches over.
    num_tokens : int
        ``N``, the rows of the packed row, padding tokens included.
    valid_tokens : int
        The batch's own tokens: the first ``valid_tokens`` rows.
    max_seg_len : int
        The longest segment the forward's attention covers.
    input_frames : int
        Frames of the packed input row the stem runs on.
    cu_seqlens : Tensor
        ``(S + 1,)`` int32: segment ``s`` is rows ``[cu_seqlens[s],
        cu_seqlens[s + 1])`` of the packed row.
    positions : Tensor
        ``(N,)`` int32: each token's position within its segment.
    seq_ids : Tensor
        ``(N,)`` int32: each token's segment.
    input_index : Tensor
        ``(input_frames,)`` int32: the flat ``b * T_in + t`` row of the padded
        ``(B, T_in, F)`` features each frame of the packed input row is read
        from.  A frame between two segments, or past the last, reads any row:
        no kept output reads it.
    stem_index : Tensor
        ``(N,)`` int32: the row of the stem's output each token is.
    unpack_index : Tensor
        ``(valid_tokens,)`` int64: the flat ``b * out_width + t`` row of the
        padded output each of the batch's tokens goes to.
    out_lengths : Tensor
        ``(B,)`` int32 encoder frames per batch row.
    token_rows : Tensor
        ``(N,)`` int64: ``b * out_width + t`` for every token, padding tokens
        reading 0 -- :attr:`unpack_index` before it is cut to the batch's.
    stem_edges : Tensor, optional
        ``(stages, segments * 3)`` int64, a gapped stem's: the rows of each
        stage's input that a segment reads outside itself, to be zeroed.  An empty
        slot names row 0, which is in the leading gap.
    """

    batch: int
    out_width: int
    num_segs: int
    num_tokens: int
    valid_tokens: int
    max_seg_len: int
    input_frames: int
    cu_seqlens: torch.Tensor
    positions: torch.Tensor
    seq_ids: torch.Tensor
    input_index: torch.Tensor
    stem_index: torch.Tensor
    unpack_index: torch.Tensor
    out_lengths: torch.Tensor
    token_rows: torch.Tensor
    stem_edges: Optional[torch.Tensor] = None

    def pack(self, features: torch.Tensor) -> torch.Tensor:
        """The stem's input row ``(1, input_frames, F)`` of padded ``(B, T_in, F)`` features."""
        flat = features.reshape(-1, features.size(-1))
        return flat.index_select(0, self.input_index).unsqueeze(0)

    def unpack(self, row: torch.Tensor) -> torch.Tensor:
        """The batch's tokens of ``row (1, N, D)`` as ``(B, out_width, D)``, zero past each length."""
        out = row.new_zeros((self.batch * self.out_width, row.size(-1)))
        if self.valid_tokens:
            out.index_copy_(0, self.unpack_index, row[0, : self.valid_tokens])
        return out.view(self.batch, self.out_width, row.size(-1))

    def per_token(self, values: torch.Tensor) -> torch.Tensor:
        """``values (B, ...)``, one per batch row, as ``(N, ...)``: each token's row's."""
        rows = torch.div(self.token_rows, max(self.out_width, 1), rounding_mode="floor")
        return values.index_select(0, rows)


def build_packed_layout(
    lengths: Sequence[int],
    input_width: int,
    rate: int,
    out_frames: Callable[[int], int],
    device: torch.device,
) -> PackedLayout:
    """The layout of one packed forward, from host lengths, at the batch's own extents.

    Parameters
    ----------
    lengths : sequence of int
        Valid input frames of each batch row, on the host.  Each is capped at
        ``input_width``.
    input_width : int
        ``T_in``, the padded features' frames per row.
    rate : int
        The stem's total stride.  Each segment starts at a multiple of it, so
        its outputs fall on the row's output grid.
    out_frames : callable
        Encoder frames the stem gives for ``n`` valid input frames: the count
        the padded forward's subsampled mask gives a row of ``n``.
    device : torch.device
        Where the indices go.  On CUDA they are copied from page-locked memory,
        asynchronously, in one copy.
    """
    return layout_from_extent(packed_extent(lengths, input_width, rate, out_frames), device)


def _fill_layout_numpy(
    ext: PackedExtent, n_cap: int, s_cap: int, b_cap: int, f_cap: int, tm_cap: int, buf: np.ndarray
) -> None:
    """The reference planner: ``ext`` laid out at the given extents into ``buf``.

    ``buf`` holds ``_layout_words(n_cap, s_cap, b_cap, f_cap, levels)`` int64 words:
    ``unpack`` int64[n_cap], ``edges`` int64[levels * s_cap * 3], then as int32 ``stem | positions | seq_ids``
    [n_cap each], ``cu_seqlens`` [s_cap + 1], ``out_lengths`` [b_cap] and
    ``input_index`` [f_cap].  ``_C.packing.fill_layout`` writes the same.
    """
    N, S, B = ext.num_tokens, ext.num_segs, ext.batch
    unpack = buf[:n_cap]
    n_edges = ext.edge_levels * s_cap * _EDGE_ROWS
    i32 = buf[n_cap + n_edges :].view(np.int32)
    o_cu = 3 * n_cap
    o_olen = o_cu + s_cap + 1
    o_inp = o_olen + b_cap
    stem, pos, sid = i32[:n_cap], i32[n_cap : 2 * n_cap], i32[2 * n_cap : o_cu]
    cu, olen, inp = i32[o_cu:o_olen], i32[o_olen:o_inp], i32[o_inp : o_inp + f_cap]

    # Each index is the token's offset in the row plus a per-segment term, so
    # every one is a single ``repeat`` of that term over the segments' tokens.
    rows = ext.rows
    seg_out = ext.out_frames[rows]
    span = _segment_spans(ext.lengths[rows], seg_out, ext.rate, ext.gap)
    lead = ext.rate * ext.gap
    in_off = lead + np.cumsum(span) - span
    F = ext.input_frames
    ar = _arange(max(N, F, n_cap - N + 1))
    cu[0] = 0
    np.cumsum(seg_out, out=cu[1 : S + 1])
    start = cu[:S].astype(np.int64)
    np.subtract(ar[:N], np.repeat(start, seg_out), out=pos[:N], casting="unsafe")
    sid[:N] = np.repeat(ar[:S], seg_out)
    np.add(ar[:N], np.repeat(in_off // ext.rate - start, seg_out), out=stem[:N], casting="unsafe")
    np.add(ar[:N], np.repeat(rows * ext.out_width - start, seg_out), out=unpack[:N])
    # A frame past its segment's span reads on into the next row, or the last
    # frame of the batch: the value is never used, the read must only be valid.
    flat = np.repeat(rows * ext.input_width - in_off, span)
    np.add(flat, ar[lead:F], out=flat)
    inp[:lead] = 0
    np.minimum(flat, max(B * ext.input_width - 1, 0), out=inp[lead:F], casting="unsafe")
    # The rows of each stage's input a segment reads outside itself.
    edges = buf[n_cap : n_cap + n_edges].reshape(ext.edge_levels, s_cap, _EDGE_ROWS)
    edges[:] = 0
    first, lens = in_off, ext.lengths[rows]
    for level, (kernel, stride) in zip(edges, ext.conv_specs):
        for i in range(EDGE_LEFT):
            level[:S, i] = first - EDGE_LEFT + i
        for i in range(EDGE_RIGHT):
            level[:S, EDGE_LEFT + i] = first + lens + i
        first, lens = first // stride, (lens - kernel) // stride + 1
    olen[:B] = ext.out_frames
    # The capacity's padding: tokens in segments of their own, at most
    # ``tm_cap`` long; empty slots after them; input frames that read row 0;
    # and rows of no length.
    pad = n_cap - N
    k = _pad_segments(pad, tm_cap)
    if pad:
        stem[N:] = 0
        unpack[N:] = 0
        if k == 1:
            pos[N:] = ar[:pad]
            sid[N:] = S
            cu[S + 1] = n_cap
        else:
            np.remainder(ar[:pad], tm_cap, out=pos[N:], casting="unsafe")
            np.add(ar[:pad] // tm_cap, S, out=sid[N:], casting="unsafe")
            cu[S + 1 : S + k + 1] = N + np.minimum(ar[1 : k + 1] * tm_cap, pad)
    cu[S + k + 1 :] = n_cap
    olen[B:] = 0
    inp[F:] = 0


def layout_from_extent(
    extent: PackedExtent,
    device: torch.device,
    capacity: Optional[PackedCapacity] = None,
    into: Optional[torch.Tensor] = None,
) -> PackedLayout:
    """Lay ``extent``'s batch out, at its own extents or at ``capacity``.

    At a capacity the batch's tokens are followed by padding tokens up to
    ``capacity.tokens``: more segments -- one, unless the padding is longer
    than ``capacity.seg_len`` -- with positions from 0 and the stem's first row
    for every token, so they compute like short utterances that nothing reads.
    The segment slots after them are empty, and the input frames past the
    batch's read row 0.  The forward then launches at the capacity whatever the
    batch.

    ``into`` is a device buffer of at least ``capacity.layout_words`` int64
    words -- a captured graph's static input -- that the indices are copied
    into, and that the returned tensors view.  Without it they get a buffer of
    their own.  Either way the copy is one, from page-locked memory on CUDA.
    """
    ext = extent
    N, S, B = ext.num_tokens, ext.num_segs, ext.batch
    if capacity is None:
        n_cap, s_cap, b_cap, f_cap, tm_cap = N, S, B, ext.input_frames, ext.max_seg_len
    else:
        if not capacity.holds(ext):
            raise ValueError(f"a batch of {N} tokens in {S} segments does not fit {capacity}")
        n_cap, s_cap, b_cap = capacity.tokens, capacity.segments, capacity.rows
        f_cap, tm_cap = capacity.input_frames, capacity.seg_len
    if max(B * ext.input_width, B * ext.out_width, f_cap) > _INT32_MAX:
        raise ValueError("a packed layout indexes its rows in int32")

    levels = ext.edge_levels
    words = _layout_words(n_cap, s_cap, b_cap, f_cap, levels)
    pinned = device.type == "cuda"
    host = torch.empty(words, dtype=torch.int64, pin_memory=pinned)
    if _NATIVE is not None:
        _NATIVE.fill_layout(
            ext.lengths,
            ext.out_frames,
            ext.rows,
            ext.input_width,
            ext.rate,
            ext.out_width,
            n_cap,
            s_cap,
            b_cap,
            f_cap,
            tm_cap,
            host,
            ext.gap,
            ext.conv_specs,
        )
    else:
        _fill_layout_numpy(ext, n_cap, s_cap, b_cap, f_cap, tm_cap, host.numpy())
    o_cu = 3 * n_cap
    o_olen = o_cu + s_cap + 1
    o_inp = o_olen + b_cap

    if into is not None:
        if into.dtype != torch.int64 or into.numel() < words:
            raise ValueError(
                f"a layout needs {words} int64 words, `into` is {into.shape} {into.dtype}"
            )
        dev = into[:words]
        dev.copy_(host, non_blocking=pinned)
    else:
        dev = host.to(device, non_blocking=True) if pinned else host
    o32 = n_cap + levels * s_cap * _EDGE_ROWS
    dev32 = dev[o32:].view(torch.int32)
    stem_t, pos_t, sid_t = dev32[:n_cap], dev32[n_cap : 2 * n_cap], dev32[2 * n_cap : o_cu]
    cu_t, olen_t, inp_t = (
        dev32[o_cu:o_olen],
        dev32[o_olen : o_olen + B],
        dev32[o_inp : o_inp + f_cap],
    )
    return PackedLayout(
        batch=B,
        out_width=ext.out_width,
        num_segs=s_cap,
        num_tokens=n_cap,
        valid_tokens=N,
        max_seg_len=tm_cap,
        input_frames=f_cap,
        cu_seqlens=cu_t,
        positions=pos_t,
        seq_ids=sid_t,
        input_index=inp_t,
        stem_index=stem_t,
        unpack_index=dev[:N],
        out_lengths=olen_t,
        token_rows=dev[:n_cap],
        stem_edges=dev[n_cap:o32].view(levels, -1) if levels else None,
    )
