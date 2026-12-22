# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Sequence-packing layout for the Conformer encoder.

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
* **Attention** is ``fmha_varlen`` over ``cu_seqlens``, with the rel-pos term
  folded into the keys at each token's position *within its segment*.
* **The depthwise convolution** is the varlen kernel, a segment's left context
  what the padded forward pads that row with.

:func:`build_packed_layout` computes where every frame goes on the host, from
host lengths, and sends the indices to the device in one copy: nothing in a
packed forward reads the device back.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class PackedLayout:
    """Where every utterance's frames sit in one packed forward.

    A segment is a batch row with at least one encoder frame, in batch order: a
    row too short to give one has none, and its output row is all padding.

    Attributes
    ----------
    batch : int
        Rows of the padded batch the segments came from.
    out_width : int
        Encoder frames per row of the padded output: the padded forward's width.
    num_segs : int
        ``S``, the segments.
    num_tokens : int
        ``N``, the encoder frames of all segments together.
    max_seg_len : int
        The longest segment's encoder frames.
    input_frames : int
        Frames of the packed input row the stem runs on.
    cu_seqlens : Tensor
        ``(S + 1,)`` int32: segment ``s`` is rows ``[cu_seqlens[s],
        cu_seqlens[s + 1])`` of the packed row.
    positions : Tensor
        ``(N,)`` int64: each token's position within its segment.
    input_index : Tensor
        ``(input_frames,)`` int64: the flat ``b * T_in + t`` row of the padded
        ``(B, T_in, F)`` features each frame of the packed input row is read
        from.  A frame between two segments reads any row: no kept output
        reads it.
    stem_index : Tensor
        ``(N,)`` int64: the row of the stem's output each token is.
    unpack_index : Tensor
        ``(N,)`` int64: the flat ``b * out_width + t`` row of the padded
        output each token goes to.
    out_lengths : Tensor
        ``(B,)`` int32 encoder frames per batch row.
    """

    batch: int
    out_width: int
    num_segs: int
    num_tokens: int
    max_seg_len: int
    input_frames: int
    cu_seqlens: torch.Tensor
    positions: torch.Tensor
    input_index: torch.Tensor
    stem_index: torch.Tensor
    unpack_index: torch.Tensor
    out_lengths: torch.Tensor


def build_packed_layout(
    lengths: Sequence[int],
    input_width: int,
    rate: int,
    out_frames: Callable[[int], int],
    device: torch.device,
) -> PackedLayout:
    """The layout of one packed forward, from host lengths.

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
    lens = np.minimum(np.maximum(np.asarray(lengths, dtype=np.int64), 0), input_width)
    batch = int(lens.size)
    outs = np.fromiter((out_frames(int(t)) for t in lens), dtype=np.int64, count=batch)
    out_width = max(int(out_frames(int(input_width))), 0)
    rows = np.flatnonzero(outs > 0)
    seg_in, seg_out = lens[rows], outs[rows]
    num_segs = int(rows.size)
    num_tokens = int(seg_out.sum())
    max_seg = int(seg_out.max()) if num_segs else 0

    # Each segment starts at a multiple of the stride, and takes whole strides.
    span = -(-seg_in // rate) * rate
    in_off = np.cumsum(span) - span
    input_frames = int(span.sum())
    cu = np.zeros(num_segs + 1, dtype=np.int64)
    np.cumsum(seg_out, out=cu[1:])

    # One int64 buffer: the four indices, then the int32 cu_seqlens and lengths.
    n32 = num_segs + 1 + batch
    sizes = (input_frames, num_tokens, num_tokens, num_tokens)
    pinned = device.type == "cuda"
    host = torch.empty(sum(sizes) + (n32 + 1) // 2, dtype=torch.int64, pin_memory=pinned)
    buf = host.numpy()
    ends = np.cumsum(sizes)
    in_idx, stem_idx, pos, unpack_idx = np.split(buf[: ends[-1]], ends[:-1])
    i32 = buf[ends[-1] :].view(np.int32)

    # A frame past its segment's span reads on into the next row, or the last
    # frame of the batch: the value is never used, the read must only be valid.
    np.add(
        np.repeat(rows * input_width - in_off, span),
        np.arange(input_frames),
        out=in_idx,
    )
    np.minimum(in_idx, max(batch * input_width - 1, 0), out=in_idx)
    seg_of = np.repeat(np.arange(num_segs), seg_out)
    np.subtract(np.arange(num_tokens), cu[:-1][seg_of], out=pos)
    np.add(pos, (in_off // rate)[seg_of], out=stem_idx)
    np.add(pos, (rows * out_width)[seg_of], out=unpack_idx)
    i32[: num_segs + 1] = cu
    i32[num_segs + 1 : n32] = outs

    dev = host.to(device, non_blocking=True) if pinned else host
    views = torch.split(dev[: int(ends[-1])], list(sizes))
    dev32 = dev[int(ends[-1]) :].view(torch.int32)
    return PackedLayout(
        batch=batch,
        out_width=out_width,
        num_segs=num_segs,
        num_tokens=num_tokens,
        max_seg_len=max_seg,
        input_frames=input_frames,
        cu_seqlens=dev32[: num_segs + 1],
        positions=views[2],
        input_index=views[0],
        stem_index=views[1],
        unpack_index=views[3],
        out_lengths=dev32[num_segs + 1 : n32],
    )
