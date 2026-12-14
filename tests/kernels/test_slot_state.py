#!/usr/bin/env python3
# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""The batched slot-state gather / scatter (``oasr/functionals/slot_state.py``).

The oracle is the per-state pair it replaces, ``index_select`` / ``index_copy_``,
and the comparison is ``torch.equal``: a copy has no rounding to forgive.  The
layout table is the kernel's branch table -- the vector width each state gets
(16 down to 1 byte), a row wider than one work chunk, rows packed several to a
chunk, an outer extent on either side of the slot axis -- and one call takes all
of it at once, as a streaming step does.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import pytest
import torch
from helpers import capture_graph

from oasr.functionals.slot_state import rows_dense, slot_state_gather, slot_state_scatter

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

#: Slot extent of every persistent buffer: a cache's ``max_batch_size`` plus the
#: padding lane's scratch slot.
SLOTS = 65

#: ``(per-stream shape, slot axis, dtype)``: the persistent buffer is the shape
#: with ``SLOTS`` inserted at the axis.
LAYOUTS: List[Tuple[Tuple[int, ...], int, torch.dtype]] = [
    ((128, 128), 1, torch.float16),  # attention key: (left, slots, dim), 16-byte rows
    ((1, 128, 144), 1, torch.float16),  # an extent-1 outer dimension
    ((15, 192), 0, torch.float16),  # conv cache: slot axis first
    ((3, 19, 128), 0, torch.bfloat16),
    ((4, 9, 600), 1, torch.float32),  # 21.6 KiB rows: several chunks per row
    ((), 0, torch.int32),  # one 4-byte counter per slot: 4-byte vectors, packed rows
    ((7, 3), 0, torch.float16),  # 42-byte rows: 2-byte vectors
    ((5,), 1, torch.int8),  # 1-byte rows: byte copies
    ((2, 3, 4), 3, torch.float16),  # slot axis last: inner is one element
]


def _buffers(layouts=LAYOUTS) -> Tuple[List[torch.Tensor], List[int]]:
    bufs, axes = [], []
    for shape, axis, dtype in layouts:
        full = (*shape[:axis], SLOTS, *shape[axis:])
        if dtype.is_floating_point:
            bufs.append(torch.randn(full, device="cuda").to(dtype))
        else:
            bufs.append(torch.randint(-100, 100, full, device="cuda", dtype=dtype))
        axes.append(axis)
    return bufs, axes


def _slots(batch: int) -> torch.Tensor:
    return torch.randperm(SLOTS, device="cuda")[:batch]


def _wider(t: torch.Tensor, axis: int, pad: int = 3) -> torch.Tensor:
    """``t``'s values as a slice of a wider tensor along ``axis``: rows-dense, not contiguous."""
    shape = list(t.shape)
    shape[axis] += pad
    wide = torch.zeros(shape, dtype=t.dtype, device=t.device)
    index = [slice(None)] * t.dim()
    index[axis] = slice(1, 1 + t.shape[axis])
    view = wide[tuple(index)]
    view.copy_(t)
    return view


def _bumped(t: torch.Tensor) -> torch.Tensor:
    return t + 1


class TestGather:
    @pytest.mark.parametrize("batch", [1, 37, SLOTS])
    def test_every_layout_in_one_call(self, batch):
        torch.manual_seed(0)
        bufs, axes = _buffers()
        slots = _slots(batch)
        outs = slot_state_gather(bufs, slots, axes)
        for buf, axis, out in zip(bufs, axes, outs):
            assert out.is_contiguous()
            assert torch.equal(out, buf.index_select(axis, slots)), (tuple(buf.shape), axis)

    def test_more_states_than_one_launch_carries(self):
        # The parameter block holds 48 descriptors; 150 states is four launches.
        torch.manual_seed(1)
        bufs = [torch.randn(SLOTS, 33, device="cuda", dtype=torch.float16) for _ in range(150)]
        slots = _slots(40)
        outs = slot_state_gather(bufs, slots, [0] * len(bufs))
        assert all(torch.equal(o, b.index_select(0, slots)) for o, b in zip(outs, bufs))

    def test_writes_into_out(self):
        torch.manual_seed(2)
        bufs, axes = _buffers()
        slots = _slots(9)
        outs = [torch.empty_like(b.index_select(a, slots)) for b, a in zip(bufs, axes)]
        ret = slot_state_gather(bufs, slots, axes, out=outs)
        for r, o, b, a in zip(ret, outs, bufs, axes):
            assert r.data_ptr() == o.data_ptr()
            assert torch.equal(o, b.index_select(a, slots))

    def test_an_empty_list_or_batch_is_a_no_op(self):
        assert slot_state_gather([], _slots(4), []) == []
        bufs, axes = _buffers()
        outs = slot_state_gather(bufs, _slots(0), axes)
        assert all(o.size(a) == 0 for o, a in zip(outs, axes))


class TestScatter:
    @pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "sliced"])
    @pytest.mark.parametrize("batch", [1, 37, SLOTS])
    def test_every_layout_in_one_call(self, batch, strided):
        torch.manual_seed(3)
        bufs, axes = _buffers()
        slots = _slots(batch)
        sources = [_bumped(b.index_select(a, slots)) for b, a in zip(bufs, axes)]
        if strided:
            # What an encoder hands back: slices of wider tensors, along the slot
            # axis or an outer one.
            sources = [_wider(s, a if a else 0) for s, a in zip(sources, axes)]
            assert all(rows_dense(s, a) for s, a in zip(sources, axes))
        expected = [b.clone() for b in bufs]
        for e, a, s in zip(expected, axes, sources):
            e.index_copy_(a, slots, s)
        slot_state_scatter(bufs, sources, slots, axes)
        for b, e in zip(bufs, expected):
            assert torch.equal(b, e)

    def test_more_states_than_one_launch_carries(self):
        torch.manual_seed(4)
        bufs = [torch.randn(SLOTS, 2, 40, device="cuda", dtype=torch.float16) for _ in range(100)]
        slots = _slots(17)
        sources = [torch.randn(17, 2, 40, device="cuda", dtype=torch.float16) for _ in bufs]
        expected = [b.clone().index_copy_(0, slots, s) for b, s in zip(bufs, sources)]
        slot_state_scatter(bufs, sources, slots, [0] * len(bufs))
        assert all(torch.equal(b, e) for b, e in zip(bufs, expected))


class TestTheContract:
    """``rows_dense`` is the launcher's acceptance rule, stated in Python."""

    @staticmethod
    def _views() -> Sequence[Tuple[str, torch.Tensor, int]]:
        base = torch.randn(6, 8, 10, device="cuda", dtype=torch.float16)
        return [
            ("contiguous", base, 1),
            ("slot-axis slice", base[:, 2:7], 1),
            ("outer slice", base[1:5], 1),
            ("padded rows", base[:, :, :6], 1),
            ("inner gap", base[:, :, :6], 0),
            ("inner transposed", base.transpose(1, 2), 0),
            ("inner expanded", base[:, :, :1].expand(6, 8, 10), 1),
            ("outer transposed", base.permute(1, 0, 2), 2),
        ]

    @pytest.mark.parametrize("index", range(8))
    def test_the_launcher_refuses_exactly_what_rows_dense_rejects(self, index):
        name, src, axis = self._views()[index]
        batch = src.size(axis)
        shape = list(src.shape)
        shape[axis] = SLOTS
        buf = torch.zeros(shape, device="cuda", dtype=src.dtype)
        slots = _slots(batch)
        if rows_dense(src, axis):
            slot_state_scatter([buf], [src], slots, [axis])
            assert torch.equal(buf.index_select(axis, slots), src), name
        else:
            with pytest.raises(Exception, match=r"\[outer, rows, inner\]"):
                slot_state_scatter([buf], [src], slots, [axis])

    def test_rows_dense_verdicts(self):
        verdicts = {name: rows_dense(t, axis) for name, t, axis in self._views()}
        assert verdicts == {
            "contiguous": True,
            "slot-axis slice": True,
            "outer slice": True,
            "padded rows": True,
            "inner gap": False,
            "inner transposed": False,
            "inner expanded": False,
            "outer transposed": False,
        }

    def test_mismatched_shapes_and_dtypes_raise(self):
        buf = torch.zeros(SLOTS, 4, 8, device="cuda", dtype=torch.float16)
        slots = _slots(3)
        with pytest.raises(Exception, match="differs on axis"):
            slot_state_scatter([buf], [torch.zeros(3, 5, 8, device="cuda").half()], slots, [0])
        with pytest.raises(Exception, match="two dtypes"):
            slot_state_scatter([buf], [torch.zeros(3, 4, 8, device="cuda")], slots, [0])
        with pytest.raises(Exception, match="rows on its slot axis"):
            slot_state_scatter([buf], [torch.zeros(4, 4, 8, device="cuda").half()], slots, [0])
        other = torch.zeros(SLOTS + 1, 4, device="cuda", dtype=torch.float16)
        with pytest.raises(Exception, match="same slot extent"):
            slot_state_gather([buf, other], slots, [0, 0])

    def test_a_source_inside_its_own_buffer_is_refused(self):
        buf = torch.zeros(SLOTS, 4, 8, device="cuda", dtype=torch.float16)
        with pytest.raises(Exception, match="share storage"):
            slot_state_scatter([buf], [buf[:3]], _slots(3), [0])

    def test_cpu_tensors_are_refused(self):
        with pytest.raises(Exception, match="CUDA"):
            slot_state_gather([torch.zeros(SLOTS, 4)], torch.arange(2), [0])


class TestGraphReplay:
    def test_a_replay_follows_new_slot_ids_and_new_state(self):
        """Descriptors are baked into the graph node; the slot ids and the bytes
        they address are read at replay.  Mutate both and replay."""
        torch.manual_seed(5)
        bufs, axes = _buffers()
        slots = _slots(12)
        sources = [_wider(_bumped(b.index_select(a, slots)), a) for b, a in zip(bufs, axes)]

        def step():
            outs = slot_state_gather(bufs, slots, axes)
            slot_state_scatter(bufs, sources, slots, axes)
            return outs

        graph, outs = capture_graph(step)
        slots.copy_(_slots(12))
        for b in bufs:
            b.copy_(torch.randint_like(b, -50, 50))
        before = [b.clone() for b in bufs]
        for s in sources:
            s.copy_(torch.randint_like(s, -50, 50))
        graph.replay()
        torch.cuda.synchronize()
        for o, b, a in zip(outs, before, axes):
            assert torch.equal(o, b.index_select(a, slots))
        for b, ref, a, s in zip(bufs, before, axes, sources):
            assert torch.equal(b, ref.index_copy_(a, slots, s))
