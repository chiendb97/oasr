# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Paged attention KV cache manager for streaming conformer inference.

Each active stream owns a **slot id** in ``[0, max_batch_size)``; the manager
holds two persistent batched tensors indexed by slot:

* ``block_table`` — ``(max_batch_size, max_blocks_per_seq)`` int32, logical
  block ids per stream.
* ``cache_seqlens`` — ``(max_batch_size,)`` int32, committed encoder frames
  per stream.

The persistent layout lets the batched paged forward fetch all B_active
streams' paging metadata via two ``index_select`` calls — no per-stream
Python loop, no per-chunk ``torch.cat``. Per-stream descriptors are still
exposed (``get_paged_caches``, ``get_paged_state_views``) as zero-copy
views into the persistent tensors.

Streaming is paged-only; dense ``forward_chunk`` and its accompanying
``commit`` / ``get_stacked_cache`` API were removed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import torch

from oasr.cache.block_pool import BlockPool
from oasr.cache.paged_kv import PagedKVCache
from oasr.cache.types import CacheConfig
from oasr.utils.staging import to_device


@dataclass
class _StreamKVState:
    """Internal per-stream paging state.

    Attributes
    ----------
    slot_id : int
        Row index in the persistent batched block_table / cache_seqlens.
    logical_blocks : list[int]
        Ordered list of physical block IDs (oldest → newest).
    num_committed_frames : int
        Total encoder-output frames written into this stream's K/V pool.
    """

    slot_id: int
    logical_blocks: List[int] = field(default_factory=list)
    num_committed_frames: int = 0


class AttentionCacheManager:
    """Manages paged attention KV cache for all active streams.

    Holds one persistent ``(max_batch_size, max_blocks_per_seq)`` int32
    ``block_table`` and ``(max_batch_size,)`` int32 ``cache_seqlens``
    on the cache device. Each admitted stream is bound to a slot id; the
    persistent rows for that slot store its paging metadata. Per-stream
    views are zero-copy slices of the global tensors.

    Parameters
    ----------
    block_pool : BlockPool
        Shared physical block pool.
    config : CacheConfig
        Cache configuration (must define ``max_batch_size``,
        ``max_blocks_per_seq``).
    """

    def __init__(self, block_pool: BlockPool, config: CacheConfig, pad_lanes: int = 0) -> None:
        """``pad_lanes`` extra slot rows past ``max_batch_size``, for padding.

        A padding lane is a row of the persistent tensors no stream is ever bound
        to: its block table points only at the pool's scratch blocks, and its
        length is the one every stream starts with, so a padding row of a batched
        forward reads and writes nothing a stream owns.  See
        ``PagedStreamingBackend``.
        """
        self._pool = block_pool
        self._config = config
        self._streams: Dict[int, _StreamKVState] = {}

        # Persistent batched paging tensors. Allocated once at construction
        # so the batched paged forward only needs two ``index_select`` calls
        # to pull active-batch metadata, not a Python loop over B streams.
        rows = config.max_batch_size + int(pad_lanes)
        self._block_table = torch.zeros(
            rows,
            config.max_blocks_per_seq,
            dtype=torch.int32,
            device=config.device,
        )
        self._cache_seqlens = torch.zeros(
            rows,
            dtype=torch.int32,
            device=config.device,
        )
        self._pad_slots: List[int] = []
        if pad_lanes:
            scratch = block_pool.scratch_block_ids
            if not scratch:
                raise ValueError("padding lanes need a BlockPool built with scratch_blocks >= 1")
            # Every column at scratch: the lane's own chunk writes land there, and
            # so does any read past its length, whatever the kernel's key extent.
            # The length is what an admitted stream starts with — a prefilled
            # window when the encoder trains one, else zero — so a cohort padded
            # with the lane still reports one uniform cache length.
            start = (
                config.max_logical_blocks * config.block_size_frames
                if (config.prefill_kv_window and config.max_logical_blocks)
                else 0
            )
            for i in range(int(pad_lanes)):
                slot = config.max_batch_size + i
                self._block_table[slot].fill_(scratch[i % len(scratch)])
                self._cache_seqlens[slot : slot + 1].fill_(start)
                self._pad_slots.append(slot)
            self._pad_start = int(start)
        else:
            self._pad_start = 0

        # The value eviction writes into a vacated column, held on the device.
        # ``t[idx] = 0`` with a Python ``0`` — basic *or* advanced indexing —
        # lowers to a pageable 4-byte H2D copy, and a pageable copy waits for
        # everything already queued on the stream: measured 41.6 ms of host
        # blocked behind queued GEMMs, against 0.04 ms with a device value.  So
        # every per-admission and per-step write below goes through a device
        # scalar, ``fill_`` (a kernel parameter) or a pinned staged index.
        self._zero = torch.zeros((), dtype=torch.int32, device=config.device)

        # Pre-built per-layer PagedKVCache descriptors pointing at the FULL
        # persistent block_table / cache_seqlens. The batched paged forward
        # builds B_active-row views from these on each chunk.
        self._persistent_caches: List[PagedKVCache] = [
            PagedKVCache(
                k_cache=self._pool.get_kv_view(layer)[0],
                v_cache=self._pool.get_kv_view(layer)[1],
                block_table=self._block_table,
                cache_seqlens=self._cache_seqlens,
                block_size=config.block_size_frames,
                host_seqlen_max=0,
            )
            for layer in range(config.num_layers)
        ]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def block_table(self) -> torch.Tensor:
        """The persistent ``(max_batch_size, max_blocks_per_seq)`` block_table."""
        return self._block_table

    @property
    def cache_seqlens(self) -> torch.Tensor:
        """The persistent ``(max_batch_size,)`` cache_seqlens."""
        return self._cache_seqlens

    @property
    def num_layers(self) -> int:
        return self._config.num_layers

    @property
    def pad_slots(self) -> List[int]:
        """Slot rows reserved for padding (empty without padding lanes)."""
        return list(self._pad_slots)

    @property
    def pad_start(self) -> int:
        """The cache length a padding lane reports (its row's ``cache_seqlens``)."""
        return self._pad_start

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def allocate_stream(self, stream_id: int, slot_id: int) -> None:
        """Register a new stream at a given slot id.

        Parameters
        ----------
        stream_id : int
            Unique stream identifier.
        slot_id : int
            Row index in the persistent batched block_table / cache_seqlens.
            Must be in ``[0, max_batch_size)`` and not already in use.

        Raises
        ------
        ValueError
            If ``stream_id`` is already allocated or ``slot_id`` is out of
            range / in use.
        """
        if stream_id in self._streams:
            raise ValueError(f"Attention cache for stream {stream_id} already allocated.")
        if not (0 <= slot_id < self._config.max_batch_size):
            raise ValueError(f"slot_id {slot_id} out of range [0, {self._config.max_batch_size})")
        for s in self._streams.values():
            if s.slot_id == slot_id:
                raise ValueError(f"slot_id {slot_id} already in use")
        state = _StreamKVState(slot_id=slot_id)
        self._streams[stream_id] = state
        self._arm_slot(state)

    def reset_stream(self, stream_id: int) -> None:
        """Return a stream to the state :meth:`allocate_stream` leaves it in.

        The stream keeps its ``stream_id`` and its **slot**; only the paging
        state goes back to zero.  That is the difference from ``free_stream`` +
        ``allocate_stream``, and it is the point: the slot is what the persistent
        ``block_table`` / ``cache_seqlens`` rows are addressed by and what a
        captured graph baked in, so a turn boundary that churned it would move
        the stream to a different row of tensors a CUDA graph captured by
        address.  Physical blocks *do* go back to the pool, which is why a long
        silence in ``vad.mode="segment"`` costs nothing while it lasts.

        Pairs with resetting the request's encoder-frame position: together they
        are what makes advancing past frames the encoder never saw sound rather
        than a splice (AGENTS.md rule 13).
        """
        state = self._get_state(stream_id)
        if state.logical_blocks:
            self._pool.free(state.logical_blocks)
            state.logical_blocks = []
        state.num_committed_frames = 0
        self._arm_slot(state)

    def _arm_slot(self, state: _StreamKVState) -> None:
        """Zero this slot's persistent rows and re-take the prefill window.

        Shared by :meth:`allocate_stream` and :meth:`reset_stream` so the two
        cannot drift: a reset that skipped the prefill would leave the stream
        reporting a shorter ``cache_seqlens`` than its cohort, which is exactly
        the relative-position mismatch ``_prefill_window`` exists to avoid.
        """
        slot = state.slot_id
        self._block_table[slot].zero_()
        self._cache_seqlens[slot : slot + 1].zero_()
        if self._config.prefill_kv_window:
            self._prefill_window_state(state)

    def _prefill_window(self, stream_id: int) -> None:
        """Give a new stream its whole retained window up front, zero-filled.

        For an encoder whose attention span is a trained constant
        (``CacheConfig.prefill_kv_window``).  Without this a young stream reports a
        shorter ``cache_seqlens`` than its peers, and a Transformer-XL
        relative-position table's distances are ``cache_seqlens + i - j`` — so the
        cohort would need one table per distinct cache length, which at ``B = 32``
        costs more than the encoder layer it feeds.  Prefilling makes the length
        uniform from chunk one, at the price of attending over zeros the encoder's
        own bias masks out.

        The blocks are **zeroed**, not merely reserved: ``oasr.fmha`` gives a
        past-the-length column zero softmax weight but still multiplies it into
        ``P @ V``, so a ``NaN`` there would propagate where no mask can intercept
        it.  Finite stale data is inert; uninitialised memory is not.
        """
        self._prefill_window_state(self._get_state(stream_id))

    def _prefill_window_state(self, state: _StreamKVState) -> None:
        """:meth:`_prefill_window`, given the state rather than the stream id."""
        blocks = self._config.max_logical_blocks
        assert blocks is not None  # guaranteed by CacheConfig.__post_init__
        block_ids = self._pool.allocate(blocks)
        state.logical_blocks.extend(block_ids)
        # One staged copy for the row rather than a scalar store per block: each
        # of those was a blocking H2D (see ``_zero``), five per admission here.
        slot = state.slot_id
        row = self._block_table[slot, : len(block_ids)]
        row.copy_(to_device(block_ids, dtype=row.dtype, device=row.device))
        self._pool.zero_blocks(block_ids)
        state.num_committed_frames = blocks * self._config.block_size_frames
        self._cache_seqlens[slot : slot + 1].fill_(state.num_committed_frames)

    def free_stream(self, stream_id: int) -> None:
        """Release all physical blocks for a stream and remove it.

        The slot is left tied to the freed state until the caller (engine)
        releases it back to the StreamSlotPool.
        """
        state = self._get_state(stream_id)
        if state.logical_blocks:
            self._pool.free(state.logical_blocks)
        del self._streams[stream_id]

    def committed_frames(self, stream_ids: Sequence[int]) -> List[int]:
        """Each stream's held history in frames (its ``cache_seqlens``), host-side."""
        return [self._streams[sid].num_committed_frames for sid in stream_ids]

    def cached_frames(self, stream_ids: Sequence[int]) -> int:
        """The most history any of ``stream_ids`` holds, read host-side.

        The ``cache_t1`` a forward over these streams needs: the host mirror of
        the largest ``cache_seqlens`` among their rows, so no D2H sync.  Read it
        after :meth:`prepare_chunks_batched`, which evicts first.  Unlike a
        stream's encoder offset this stays bounded once history is evicted.
        """
        return max((self._streams[sid].num_committed_frames for sid in stream_ids), default=0)

    def slot_of(self, stream_id: int) -> int:
        """Return the slot id bound to ``stream_id``."""
        return self._get_state(stream_id).slot_id

    # ------------------------------------------------------------------
    # Capacity
    # ------------------------------------------------------------------

    def at_capacity(self, stream_id: int) -> bool:
        """Whether ``stream_id`` cannot accept another chunk's worth of cache.

        With eviction enabled a stream is never at capacity — the oldest block
        is recycled instead.  With unlimited history (``num_left_chunks < 0``,
        the default) growth is bounded by
        :attr:`~oasr.cache.CacheConfig.blocks_per_stream`, and additionally by
        the pool actually having a free block.  The streaming backend consults
        this **before** dispatching a chunk so an exhausted stream is finalized
        cleanly instead of raising ``BlockPool exhausted`` (or indexing past the
        block table) from inside the forward.
        """
        if self._config.max_logical_blocks is not None:
            return False  # eviction recycles a block; growth is bounded already
        state = self._get_state(stream_id)
        held = len(state.logical_blocks)
        if held + 1 > self._config.blocks_per_stream:
            return True
        if held + 1 > self._block_table.size(1):
            return True
        return self._pool.num_free_blocks < 1

    # ------------------------------------------------------------------
    # Paged-mode access and mutation
    # ------------------------------------------------------------------

    def prepare_chunk(self, stream_id: int) -> None:
        """Allocate the next physical block and update the block table.

        Must be called **before** ``get_paged_caches`` and
        ``forward_chunk_paged`` so the block table contains a valid entry
        for the frames about to be written.
        """
        state = self._get_state(stream_id)
        (block_id,) = self._pool.allocate(1)
        state.logical_blocks.append(block_id)
        logical_idx = len(state.logical_blocks) - 1
        self._block_table[state.slot_id, logical_idx : logical_idx + 1].fill_(block_id)

    def prepare_chunks_batched(self, stream_ids: List[int]) -> None:
        """Allocate one new physical block for each of ``stream_ids``.

        Issues a single ``BlockPool.allocate(B)`` plus a batched scatter
        into the persistent block_table — replacing the per-stream scalar
        stores that the old per-stream-tensor layout required.

        Evicts **first** when history is capped.  Eviction used to run only at
        commit time, i.e. *after* this allocation, so a stream already holding
        its full ``max_logical_blocks`` had to be handed a block before the one
        it was about to give back — meaning the pool silently needed
        ``max_batch_size`` blocks of headroom beyond the invariant the config
        documents, and a pool sized exactly to
        ``max_batch_size * max_logical_blocks`` raised ``BlockPool exhausted``
        the moment the cap was reached.  Reclaiming before allocating makes the
        documented sizing correct and is the natural order anyway.

        Steady state is unchanged: evicting to ``max_logical_blocks - 1`` and
        then appending leaves exactly ``max_logical_blocks``, and the block
        evicted is the same oldest one commit-time eviction would have taken.
        """
        if not stream_ids:
            return

        # Make room before asking for a block (see above).
        self.evict_oldest_batched(stream_ids, headroom=1)

        # One allocator call for all B blocks.
        block_ids = self._pool.allocate(len(stream_ids))

        # Gather the per-stream (slot, logical_idx) targets host-side; one
        # batched scatter onto the persistent block_table replaces B scalar
        # writes.
        slots: List[int] = []
        logical_indices: List[int] = []
        for sid, block_id in zip(stream_ids, block_ids):
            state = self._streams[sid]
            state.logical_blocks.append(block_id)
            logical_indices.append(len(state.logical_blocks) - 1)
            slots.append(state.slot_id)

        device = self._block_table.device
        slots_t = to_device(slots, dtype=torch.long, device=device)
        logical_t = to_device(logical_indices, dtype=torch.long, device=device)
        block_ids_t = to_device(block_ids, dtype=torch.int32, device=device)
        self._block_table[slots_t, logical_t] = block_ids_t

    def get_paged_caches(self, stream_id: int) -> List[PagedKVCache]:
        """Return one :class:`PagedKVCache` per encoder layer for the stream.

        Used by per-stream fallback paths (e.g. partial/final windows). The
        returned descriptors are ``(1, max_blocks_per_seq)`` / ``(1,)``
        zero-copy slices of the persistent batched tensors.

        Raises
        ------
        RuntimeError
            If ``stream_id`` has not been admitted.
        """
        state = self._get_state(stream_id)
        cfg = self._config
        slot = state.slot_id
        block_table_view = self._block_table[slot : slot + 1]
        cache_seqlens_view = self._cache_seqlens[slot : slot + 1]
        host_seqlen = state.num_committed_frames
        caches: List[PagedKVCache] = []
        for layer in range(cfg.num_layers):
            k_view, v_view = self._pool.get_kv_view(layer)
            caches.append(
                PagedKVCache(
                    k_cache=k_view,
                    v_cache=v_view,
                    block_table=block_table_view,
                    cache_seqlens=cache_seqlens_view,
                    block_size=cfg.block_size_frames,
                    host_seqlen_max=host_seqlen,
                )
            )
        return caches

    def get_paged_state_views(
        self,
        stream_id: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(block_table_row, cache_seqlens_row)`` views for the stream.

        Both views are zero-copy slices of the persistent batched tensors.
        """
        state = self._get_state(stream_id)
        slot = state.slot_id
        return (
            self._block_table[slot : slot + 1],
            self._cache_seqlens[slot : slot + 1],
        )

    def get_batched_paged_caches(
        self,
        slot_ids_gpu: torch.Tensor,
    ) -> Tuple[List[PagedKVCache], torch.Tensor, torch.Tensor]:
        """Return per-layer paged caches indexed by an active-batch slot tensor.

        Parameters
        ----------
        slot_ids_gpu : Tensor
            ``(B_active,)`` int64 / int32 tensor on the cache device. Picks
            the rows of the persistent batched ``block_table`` /
            ``cache_seqlens`` to expose to the kernel.

        Returns
        -------
        caches : list[PagedKVCache]
            One :class:`PagedKVCache` per encoder layer. ``block_table`` and
            ``cache_seqlens`` are shared across layers; only ``k_cache`` /
            ``v_cache`` differ.
        batched_block_table : Tensor
            The ``(B_active, max_blocks_per_seq)`` gather; returned so the
            caller can reuse it for kernel-size trimming / debugging.
        batched_cache_seqlens : Tensor
            The ``(B_active,)`` gather.
        """
        cfg = self._config
        # Single index_select call replaces the old per-stream ``torch.cat``
        # of B ``(1, max_blocks_per_seq)`` rows.
        batched_bt = self._block_table.index_select(0, slot_ids_gpu)
        batched_cs = self._cache_seqlens.index_select(0, slot_ids_gpu)
        caches: List[PagedKVCache] = []
        for layer in range(cfg.num_layers):
            base = self._persistent_caches[layer]
            caches.append(
                PagedKVCache(
                    k_cache=base.k_cache,
                    v_cache=base.v_cache,
                    block_table=batched_bt,
                    cache_seqlens=batched_cs,
                    block_size=cfg.block_size_frames,
                    host_seqlen_max=0,  # the caller passes cache_t1 host-side
                )
            )
        return caches, batched_bt, batched_cs

    def commit_chunk_paged(self, stream_id: int, chunk_frames: int) -> None:
        """Advance ``cache_seqlens`` after a paged forward pass and evict if needed.

        The attention layer wrote K/V directly into the pool via
        :meth:`PagedKVCache.write_kv_chunk`; this method only updates the
        host-side counter, the persistent ``cache_seqlens`` row, and runs
        per-stream eviction.
        """
        state = self._get_state(stream_id)
        state.num_committed_frames += chunk_frames
        slot = state.slot_id
        self._cache_seqlens[slot : slot + 1].fill_(state.num_committed_frames)
        self._evict_oldest(stream_id)

    def commit_chunks_paged_batched(
        self,
        stream_ids: List[int],
        chunk_frames: int,
    ) -> None:
        """Batched ``commit_chunk_paged`` for a group of streams.

        Advances ``cache_seqlens`` for ``B`` streams via a single scatter,
        then runs per-stream eviction host-side.
        """
        if not stream_ids:
            return
        slots: List[int] = []
        for sid in stream_ids:
            state = self._streams[sid]
            state.num_committed_frames += chunk_frames
            slots.append(state.slot_id)
        # Pinned staging avoids synchronizing the preceding encoder forward.
        slots_t = to_device(slots, dtype=torch.long, device=self._block_table.device)
        # In-place batched advance — one kernel for all B updates.
        self._cache_seqlens[slots_t] += chunk_frames
        self.evict_oldest_batched(stream_ids)

    # ------------------------------------------------------------------
    # Eviction
    # ------------------------------------------------------------------

    def evict_oldest_batched(self, stream_ids: List[int], headroom: int = 0) -> None:
        """Evict over-cap blocks for a group with batched device updates.

        ``headroom`` reserves slots below the cap so allocation can evict before
        requesting another block. Decisions use host metadata and do not sync.
        """
        max_blocks = self._config.max_logical_blocks
        if max_blocks is None or not stream_ids:
            return  # unlimited history

        block_size = self._config.block_size_frames
        device = self._block_table.device
        limit = max(0, max_blocks - int(headroom))
        while True:
            # -- host-side round: who is over cap, and by how much --------
            freed: List[int] = []
            slots: List[int] = []
            kept: List[int] = []
            for sid in stream_ids:
                state = self._streams[sid]
                if len(state.logical_blocks) <= limit:
                    continue
                freed.append(state.logical_blocks.pop(0))
                state.num_committed_frames = len(state.logical_blocks) * block_size
                slots.append(state.slot_id)
                kept.append(len(state.logical_blocks))
            if not slots:
                return

            self._pool.free(freed)
            slots_t = to_device(slots, dtype=torch.long, device=device)
            kept_t = to_device(kept, dtype=torch.long, device=device)
            width = self._block_table.size(1)
            # Shift every affected row left by one.  Advanced indexing on the
            # right builds a copy, so source and destination cannot alias.
            self._block_table[slots_t, : width - 1] = self._block_table[slots_t, 1:width]
            # Blank the column each row just vacated (its new logical end).  A
            # device value: ``= 0`` here drained the stream once per step for
            # every capped-history stream (see ``_zero``).
            self._block_table.index_put_((slots_t, kept_t), self._zero)
            self._cache_seqlens[slots_t] = (kept_t * block_size).to(self._cache_seqlens.dtype)

    def _evict_oldest(self, stream_id: int) -> None:
        """Single-stream eviction — kept for the single-stream commit path."""
        self.evict_oldest_batched([stream_id])

    def _get_state(self, stream_id: int) -> _StreamKVState:
        try:
            return self._streams[stream_id]
        except KeyError:
            raise KeyError(f"Attention cache for stream {stream_id} not allocated.") from None
