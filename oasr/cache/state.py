# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Slot-addressed, fixed-extent streaming state.

Each declaration owns a persistent tensor whose stream slot occupies
``StreamStateSpec.slot_axis``.  A chunk gathers active slots and scatters updated
state back in place.  This is distinct from growing attention K/V, which uses a
block table and eviction in :mod:`oasr.cache.attention_cache`.

The declared slot axis preserves each encoder's native state layout and stable
buffer addresses, including addresses captured by execution graphs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from oasr.utils.staging import to_device

__all__ = ["StreamStateSpec", "SlotTensor", "SlotStateCache"]


@dataclass(frozen=True)
class StreamStateSpec:
    """One fixed-extent per-stream tensor an encoder carries across chunks.

    Attributes
    ----------
    name : str
        Key the encoder reads it back under (``"conv"``, ``"subsample.0"``, ...).
        Reserved: ``"conv"`` is the convolutional left-context every paged
        encoder already declares through ``CacheSpec.conv_kernel_size``.
    shape : tuple of int
        Per-stream shape, **excluding** the slot axis.
    slot_axis : int
        Where the slot axis is inserted in the persistent buffer.  ``1`` gives the
        Conformer conv cache's ``(layers, slots, frames, dim)``; ``0`` gives a
        plain ``(slots, ...)``.
    dtype : torch.dtype, optional
        ``None`` uses the cache's dtype (the model's).  Set it for a state that
        must stay fp32 regardless — a counter, or an accumulator whose precision
        is load-bearing.
    persistent : bool
        The state describes the *request*, not the audio heard so far — a
        language prompt id — so it is written once at admission
        (:meth:`SlotStateCache.fill_slot`) and a turn reset
        (:meth:`SlotStateCache.reset_stream`) keeps it.  Zeroing it there would
        rewind the request's conditioning along with the encoder's context, and
        the next turn would decode under whatever slot ``0`` happens to mean.
        A new request (:meth:`SlotStateCache.allocate_stream`) still zeroes it.
    """

    name: str
    shape: Tuple[int, ...]
    slot_axis: int = 0
    dtype: Optional[torch.dtype] = None
    persistent: bool = False

    def buffer_shape(self, max_batch_size: int) -> Tuple[int, ...]:
        """Persistent buffer shape: :attr:`shape` with the slot axis inserted."""
        axis = self.slot_axis
        if not (0 <= axis <= len(self.shape)):
            raise ValueError(
                f"state {self.name!r}: slot_axis {axis} is outside "
                f"[0, {len(self.shape)}] for shape {self.shape}"
            )
        return (*self.shape[:axis], max_batch_size, *self.shape[axis:])


@dataclass
class SlotTensor:
    """Slot-indexed view descriptor: gather the active rows, scatter them back.

    The encoder is handed one of these per declared state and uses it exactly the
    way the paged K/V descriptor is used — read at the top of the chunk, write at
    the bottom — so the persistent buffer is updated in place and no per-chunk
    allocation happens on the streaming path.

    Attributes
    ----------
    buffer : Tensor
        The persistent tensor owned by :class:`SlotStateCache`.  Mutated in place
        at rows ``slot_ids`` by :meth:`scatter`.
    slot_ids : Tensor
        ``(B,)`` int64 slot ids selecting the active rows for this forward.  Must
        live on the same device as ``buffer``.
    slot_axis : int
        Axis of ``buffer`` the slot ids index.  Defaults to ``1``, the historical
        CNN-cache layout.
    """

    buffer: torch.Tensor
    slot_ids: torch.Tensor
    slot_axis: int = 1

    def gather(self) -> torch.Tensor:
        """The active rows — ``buffer`` with the slot axis narrowed to ``B``."""
        return self.buffer.index_select(self.slot_axis, self.slot_ids)

    def scatter(self, new_state: torch.Tensor) -> None:
        """Write the post-chunk state back into the persistent buffer."""
        self.buffer.index_copy_(self.slot_axis, self.slot_ids, new_state)


class SlotStateCache:
    """Owns one persistent tensor per :class:`StreamStateSpec`, addressed by slot.

    Parameters
    ----------
    specs : sequence of StreamStateSpec
        The states to allocate.  Names must be unique.  An empty sequence is
        legal and allocates nothing — an encoder with no fixed-extent state pays
        nothing for this axis existing.
    max_batch_size : int
        Slot capacity (== ``CacheConfig.max_batch_size``).
    device, dtype :
        Defaults for every spec that does not override ``dtype``.

    Examples
    --------
    >>> cache = SlotStateCache(
    ...     [StreamStateSpec("conv", (12, 14, 256), slot_axis=1)],
    ...     max_batch_size=4, device=torch.device("cpu"), dtype=torch.float32)
    >>> cache.allocate_stream(stream_id=7, slot_id=0)
    >>> views = cache.views(torch.tensor([0]))
    >>> views["conv"].gather().shape
    torch.Size([12, 1, 14, 256])
    """

    def __init__(
        self,
        specs: Sequence[StreamStateSpec],
        max_batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if max_batch_size <= 0:
            raise ValueError(f"max_batch_size must be positive, got {max_batch_size}")
        names = [s.name for s in specs]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate stream-state names: {sorted(dupes)}")

        self._specs: Tuple[StreamStateSpec, ...] = tuple(specs)
        self._max_batch_size = max_batch_size
        self._device = torch.device(device)
        self._slots: Dict[int, int] = {}
        self._buffers: Dict[str, torch.Tensor] = {
            spec.name: torch.zeros(
                spec.buffer_shape(max_batch_size),
                dtype=spec.dtype or dtype,
                device=device,
            )
            for spec in specs
        }
        self._order_cache: Dict[Tuple[str, ...], Tuple[StreamStateSpec, ...]] = {}

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def specs(self) -> Tuple[StreamStateSpec, ...]:
        return self._specs

    @property
    def names(self) -> List[str]:
        return [s.name for s in self._specs]

    @property
    def max_batch_size(self) -> int:
        return self._max_batch_size

    def buffer_of(self, name: str) -> torch.Tensor:
        """The persistent tensor for ``name``.

        Its address is stable for the cache's lifetime, which is what lets a CUDA
        graph capture the read/write sites by reference.
        """
        try:
            return self._buffers[name]
        except KeyError:
            raise KeyError(f"no stream state named {name!r}; declared: {self.names}") from None

    def spec_of(self, name: str) -> StreamStateSpec:
        for spec in self._specs:
            if spec.name == name:
                return spec
        raise KeyError(f"no stream state named {name!r}; declared: {self.names}")

    def nbytes_per_stream(self) -> int:
        """Bytes one stream occupies across every declared state."""
        total = 0
        for spec in self._specs:
            buf = self._buffers[spec.name]
            total += buf.element_size() * (buf.numel() // self._max_batch_size)
        return total

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def allocate_stream(self, stream_id: int, slot_id: int) -> None:
        """Bind ``stream_id`` to ``slot_id`` and zero that slot in every state.

        Zeroing is not hygiene — it *is* the initial state.  A convolutional
        left-context of zeros is exactly the padding an offline pass applies, so a
        stream's first chunk sees the same left context it would have seen
        offline.

        Raises
        ------
        ValueError
            If ``stream_id`` is already allocated, or ``slot_id`` is out of range
            or in use.
        """
        if stream_id in self._slots:
            raise ValueError(f"stream state for stream {stream_id} already allocated.")
        if not (0 <= slot_id < self._max_batch_size):
            raise ValueError(f"slot_id {slot_id} out of range [0, {self._max_batch_size})")
        if slot_id in self._slots.values():
            raise ValueError(f"slot_id {slot_id} already in use")
        self._slots[stream_id] = slot_id
        self.reset_slot(slot_id)

    def allocate_streams(self, stream_ids: Sequence[int], slot_ids: Sequence[int]) -> None:
        """:meth:`allocate_stream` for several streams, zeroing their slots together.

        One ``index_fill_`` per state for all the slots instead of one ``zero_``
        per state per stream.  A Zipformer declares about a hundred states, so a
        cohort of 64 streams admitted in one tick was 6,400 launches: 27 % of the
        streaming host time and 1.2 ms of GPU idle per admitted stream.
        """
        if len(stream_ids) != len(slot_ids):
            raise ValueError("stream_ids and slot_ids differ in length")
        if len(set(slot_ids)) != len(slot_ids) or len(set(stream_ids)) != len(stream_ids):
            raise ValueError("duplicate stream or slot id in one allocation")
        used = set(self._slots.values())
        for sid, slot in zip(stream_ids, slot_ids):
            if sid in self._slots:
                raise ValueError(f"stream state for stream {sid} already allocated.")
            if not (0 <= slot < self._max_batch_size):
                raise ValueError(f"slot_id {slot} out of range [0, {self._max_batch_size})")
            if slot in used:
                raise ValueError(f"slot_id {slot} already in use")
        for sid, slot in zip(stream_ids, slot_ids):
            self._slots[sid] = slot
        self.reset_slots(slot_ids)

    def reset_slots(self, slot_ids: Sequence[int]) -> None:
        """Zero several slots in every declared state: one kernel per state."""
        if not slot_ids:
            return
        if len(slot_ids) == 1:
            self.reset_slot(int(slot_ids[0]))
            return
        if self._device.type == "cuda":
            idx = to_device(list(slot_ids), dtype=torch.long, device=self._device)
        else:
            idx = torch.tensor(list(slot_ids), dtype=torch.long)
        for spec in self._specs:
            self._buffers[spec.name].index_fill_(spec.slot_axis, idx, 0)

    def reset_slot(self, slot_id: int) -> None:
        """Zero ``slot_id``'s rows in every declared state, persistent ones included."""
        for spec in self._specs:
            buf = self._buffers[spec.name]
            buf.select(spec.slot_axis, slot_id).zero_()

    def fill_slot(self, slot_id: int, name: str, value: float) -> None:
        """Set every element of ``slot_id``'s row of state ``name`` to ``value``.

        How a request's conditioning reaches a :attr:`StreamStateSpec.persistent`
        state.  ``fill_`` takes the scalar as a kernel argument, so a CUDA buffer
        is written without a host-to-device copy, and the buffer's address — the
        one a captured graph reads — does not move.
        """
        spec = self.spec_of(name)
        self._buffers[name].select(spec.slot_axis, slot_id).fill_(value)

    def reset_stream(self, stream_id: int) -> None:
        """Zero an *allocated* stream's state without releasing its slot.

        The turn-boundary counterpart of :meth:`allocate_stream`: a convolution
        cache of zeros is the initial left context, so re-zeroing is exactly
        "this chunk starts a new stream" — which is what the encoder is being
        told after a skipped silence.  Subclasses carrying per-stream bookkeeping
        beside the buffers (a ring parity, a step counter) override this to reset
        that too; going through ``free_stream`` + ``allocate_stream`` instead
        would hand the stream a different slot and move buffers a captured graph
        addressed by row.

        A :attr:`StreamStateSpec.persistent` state is kept: it was written from
        the request, and the request has not changed.
        """
        slot_id = self.slot_of(stream_id)
        for spec in self._specs:
            if not spec.persistent:
                self._buffers[spec.name].select(spec.slot_axis, slot_id).zero_()

    def free_stream(self, stream_id: int) -> None:
        """Release the slot mapping for a stream."""
        if stream_id not in self._slots:
            raise KeyError(f"stream state for stream {stream_id} not found.")
        del self._slots[stream_id]

    def slot_of(self, stream_id: int) -> int:
        if stream_id not in self._slots:
            raise KeyError(f"stream state for stream {stream_id} not found.")
        return self._slots[stream_id]

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------

    def _ordered(self, names: Optional[Sequence[str]]) -> Tuple[StreamStateSpec, ...]:
        if names is None:
            return self._specs
        key = tuple(names)
        cached = self._order_cache.get(key)
        if cached is None:
            cached = tuple(self.spec_of(n) for n in key)
            self._order_cache[key] = cached
        return cached

    def gather(
        self, slot_ids: torch.Tensor, names: Optional[Sequence[str]] = None
    ) -> List[torch.Tensor]:
        """Every state's active rows, in ``names`` order (declaration order by default).

        What ``views(slot_ids)[n].gather()`` returns for each name, but on CUDA
        one launch for all of them (:func:`oasr.functionals.slot_state.slot_state_gather`)
        rather than one ``index_select`` each -- a Zipformer declares about a
        hundred states.  Bit-identical either way: it is a copy.
        """
        specs = self._ordered(names)
        if self._device.type != "cuda":
            return [self._buffers[s.name].index_select(s.slot_axis, slot_ids) for s in specs]
        from oasr.functionals.slot_state import slot_state_gather

        outs: List[torch.Tensor] = slot_state_gather(
            [self._buffers[s.name] for s in specs], slot_ids, [s.slot_axis for s in specs]
        )
        return outs

    def scatter(
        self,
        slot_ids: torch.Tensor,
        new_states: Sequence[torch.Tensor],
        names: Optional[Sequence[str]] = None,
    ) -> None:
        """Write every state's post-chunk rows back, the inverse of :meth:`gather`.

        On CUDA one launch covers every new state that is ``[outer, rows, inner]``
        around its slot axis (:func:`~oasr.functionals.slot_state.rows_dense` --
        the encoder's slices of wider tensors are); any other one, or one whose
        dtype differs from its buffer's, takes ``index_copy_`` as before.
        """
        specs = self._ordered(names)
        if len(new_states) != len(specs):
            raise ValueError(f"{len(new_states)} new states for {len(specs)} declared ones")
        if self._device.type != "cuda":
            for spec, new in zip(specs, new_states):
                self._buffers[spec.name].index_copy_(spec.slot_axis, slot_ids, new)
            return
        from oasr.functionals.slot_state import rows_dense, slot_state_scatter

        buffers: List[torch.Tensor] = []
        sources: List[torch.Tensor] = []
        axes: List[int] = []
        for spec, new in zip(specs, new_states):
            buf = self._buffers[spec.name]
            if (
                new.dtype == buf.dtype
                and new.device == buf.device
                and rows_dense(new, spec.slot_axis)
            ):
                buffers.append(buf)
                sources.append(new)
                axes.append(spec.slot_axis)
            else:
                buf.index_copy_(spec.slot_axis, slot_ids, new)
        slot_state_scatter(buffers, sources, slot_ids, axes)

    def views(self, slot_ids: torch.Tensor) -> Dict[str, SlotTensor]:
        """One :class:`SlotTensor` per declared state, for the given active slots.

        ``slot_ids`` is an int64 device tensor; the same one drives every state,
        so a chunk forward gathers and scatters all of them with one index each.
        """
        return {
            spec.name: SlotTensor(
                buffer=self._buffers[spec.name],
                slot_ids=slot_ids,
                slot_axis=spec.slot_axis,
            )
            for spec in self._specs
        }

    def view_of(self, name: str, slot_ids: torch.Tensor) -> SlotTensor:
        """A single state's descriptor."""
        spec = self.spec_of(name)
        return SlotTensor(buffer=self._buffers[name], slot_ids=slot_ids, slot_axis=spec.slot_axis)

    def get_state(self, name: str, stream_id: int) -> torch.Tensor:
        """One stream's slice of ``name`` — a zero-copy view, slot axis kept at 1."""
        spec = self.spec_of(name)
        slot = self.slot_of(stream_id)
        return self._buffers[name].narrow(spec.slot_axis, slot, 1)
