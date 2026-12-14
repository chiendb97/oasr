# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Functional API for the slot-state gather / scatter.

A slot-cached streaming encoder (:class:`oasr.cache.SlotStateCache`) keeps one
persistent tensor per declared state, the stream's slot on a declared axis.  A
step gathers every state's active slots, runs the chunk forward, and scatters
the new state back.  Per state that is an ``index_select`` and an
``index_copy_``; a Zipformer declares about a hundred states, so the pair was
~200 small copy kernels per step, the largest single cost of the step's graph.
These two functions take the whole list and move it in one launch each.

Each tensor must be ``[outer, rows, inner]`` around its slot axis -- the
dimensions after the axis one dense block, the ones before it collapsible to a
single stride (:func:`rows_dense`).  Every tensor a :class:`SlotStateCache`
owns or allocates is; an encoder's new state usually is too (a slice of a
wider tensor along its slot or outer axes), and the cache copies any other one
with ``index_copy_`` itself.
"""

from __future__ import annotations

import functools
from typing import List, Optional, Sequence

import torch

from oasr.api_logging import oasr_api

__all__ = ["rows_dense", "slot_state_gather", "slot_state_scatter"]


@functools.cache
def _get_slot_state_module():
    from oasr.jit.slot_state import gen_slot_state_module

    return gen_slot_state_module().build_and_load()


def rows_dense(t: torch.Tensor, axis: int) -> bool:
    """Whether ``t`` is ``[outer, rows, inner]`` around ``axis``.

    The dimensions after ``axis`` must form one dense block and the ones before
    it must collapse to a single stride; an extent-1 dimension's stride is free.
    Mirrors ``Collapse`` in ``csrc/slot_state.cu``, which refuses what this
    rejects.
    """
    shape, stride = t.shape, t.stride()
    expect = 1
    for d in range(t.dim() - 1, axis, -1):
        if shape[d] != 1 and stride[d] != expect:
            return False
        expect *= shape[d]
    have = False
    for d in range(axis - 1, -1, -1):
        if shape[d] == 1:
            continue
        if not have:
            expect = stride[d] * shape[d]
            have = True
        elif stride[d] != expect:
            return False
        else:
            expect *= shape[d]
    return True


@oasr_api
def slot_state_gather(
    buffers: Sequence[torch.Tensor],
    slot_ids: torch.Tensor,
    slot_axes: Sequence[int],
    out: Optional[Sequence[torch.Tensor]] = None,
) -> List[torch.Tensor]:
    """``buffers[i].index_select(slot_axes[i], slot_ids)`` for every ``i``, in one launch.

    Parameters
    ----------
    buffers : sequence of Tensor
        The persistent tensors, CUDA, each ``[outer, rows, inner]`` around its
        slot axis, all with the same slot-axis extent.
    slot_ids : Tensor
        ``(B,)`` int64 on the buffers' device.  An out-of-range id faults on the
        device, as ``index_select``'s does.
    slot_axes : sequence of int
        Each buffer's slot axis (non-negative).
    out : sequence of Tensor, optional
        Destinations, shaped like their buffer with ``B`` on the slot axis.
        Allocated contiguous when omitted.

    Returns
    -------
    list of Tensor
        ``out``, one per buffer.
    """
    if len(buffers) != len(slot_axes):
        raise ValueError(f"{len(buffers)} buffers but {len(slot_axes)} slot axes")
    batch = int(slot_ids.size(0))
    if out is None:
        outs: List[torch.Tensor] = []
        for buf, axis in zip(buffers, slot_axes):
            shape = list(buf.shape)
            shape[axis] = batch
            outs.append(torch.empty(shape, dtype=buf.dtype, device=buf.device))
    else:
        outs = list(out)
    if outs and batch:
        _get_slot_state_module().slot_state_gather(
            outs, list(buffers), slot_ids, [int(a) for a in slot_axes]
        )
    return outs


@oasr_api
def slot_state_scatter(
    buffers: Sequence[torch.Tensor],
    sources: Sequence[torch.Tensor],
    slot_ids: torch.Tensor,
    slot_axes: Sequence[int],
) -> None:
    """``buffers[i].index_copy_(slot_axes[i], slot_ids, sources[i])`` for every ``i``.

    One launch for the whole list (per 48 states).  ``buffers`` are written in
    place; each ``sources[i]`` is shaped like its buffer with ``B`` on the slot
    axis and must satisfy :func:`rows_dense` -- the caller copies one that does
    not itself.  Repeated ids write the same row from several sources, in no
    defined order, as ``index_copy_`` does.
    """
    if not (len(buffers) == len(sources) == len(slot_axes)):
        raise ValueError(
            f"{len(buffers)} buffers, {len(sources)} sources and {len(slot_axes)} slot axes"
        )
    if buffers and int(slot_ids.size(0)):
        _get_slot_state_module().slot_state_scatter(
            list(buffers), list(sources), slot_ids, [int(a) for a in slot_axes]
        )
