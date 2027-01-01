# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Paged-KV streaming backend (Conformer-style encoders).

Owns the shared paged KV-cache pool + slot-CNN cache and runs the chunk forward
the active decode strategy asked for — fused ``forward_chunk_paged``
(encoder + CTC head) or encoder-only ``encode_chunk_paged`` — with CUDA-graph
capture either way.  This is the engine's original streaming runtime, extracted
behind the :class:`~oasr.engine.streaming_backend.base.StreamingEncoderBackend`
seam so other encoder streaming models can plug in alongside it.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Optional, Sequence, Set, Tuple, cast

import torch

from oasr.cache import (
    AttentionCacheManager,
    BlockPool,
    SlotStateCache,
    StreamContext,
    StreamSlotPool,
)
from oasr.cache.cnn_cache import CONV_STATE, conv_state_spec
from oasr.cache.state import SlotTensor
from oasr.utils.nvtx import nvtx_pop, nvtx_push
from oasr.utils.staging import to_device

from ..graph_cache import (
    GraphedEncoderForward,
    cache_bucket_ladder,
    pick_cache_bucket,
    round_up_bucket,
)
from ..request import Request
from .base import StreamingEncoderBackend, register_streaming_backend

if TYPE_CHECKING:
    from oasr.cache.paged_kv import PagedKVCache
    from oasr.cache.types import CacheConfig
    from oasr.models.base import BaseAsrModel

    from ..config import EngineConfig

logger = logging.getLogger(__name__)


def _no_conditioning(options: object) -> Dict[str, float]:
    """A model without the hook conditions nothing (test doubles, plain encoders)."""
    del options
    return {}


def resolve_batch_widths(ladder: Optional[Sequence[int]], pad: bool, cap: int) -> List[int]:
    """The cohort widths a paged forward runs at, ascending, ``cap`` always last.

    An explicit ``ladder`` wins; with the padding lane a cohort runs at the
    smallest power of two that holds it; without it every width ``1..cap`` is a
    width.  One definition, because the engine prices the pre-warm's graph
    memory from these widths before the backend exists.
    """
    if ladder:
        return sorted({int(b) for b in ladder if 1 <= int(b) <= cap} | {cap})
    if not pad:
        return list(range(1, cap + 1))
    widths, b = [], 1
    while b < cap:
        widths.append(b)
        b *= 2
    return widths + [cap]


@register_streaming_backend("paged")
class PagedStreamingBackend(StreamingEncoderBackend):
    """Paged-KV + slot-CNN streaming runtime with CUDA-graph capture.

    Streams with full ready windows are batched together by
    :meth:`_forward_batched_paged`; partial/final windows fall back to
    :meth:`_forward_single`.  The cache managers track all streams concurrently
    and the scheduler amortises overhead across requests.
    """

    streaming_kind: ClassVar[str] = "paged"
    #: Owns the shared :class:`BlockPool`, so its size is the engine's to derive.
    allocates_paged_pool: ClassVar[bool] = True
    carries_encoder_conditioning: ClassVar[bool] = True

    def __init__(
        self,
        model: "BaseAsrModel",
        config: "EngineConfig",
        cache_config: "CacheConfig",
        *,
        graph_pool: Optional[Tuple[int, int]] = None,
        consumes: str = "log_probs",
    ) -> None:
        self._model = model
        self._config = config
        self._cache_config = cache_config
        self._graph_pool = graph_pool
        # What the active decode strategy consumes.  "log_probs" runs the fused
        # encoder+head ``forward_chunk_paged``; "hidden" runs the encoder-only
        # ``encode_chunk_paged`` (transducer & friends, which own their own
        # joint network).  Both are CUDA-graph captured — the capture machinery
        # takes the callable and never inspects its output shape.
        self._consumes = consumes
        self._chunk_forward = (
            model.encode_chunk_paged if consumes == "hidden" else model.forward_chunk_paged
        )
        self._stream_conditioning = getattr(model, "stream_conditioning", _no_conditioning)

        # Window geometry derived from the *encoder* (not hardcoded): a chunk of
        # ``chunk_size`` encoder frames needs ``(chunk_size-1)*sub + right_context
        # + 1`` input frames, advancing ``sub*chunk_size`` per step.
        # An encoder whose front-end the generic formula does not describe declares
        # its own (and validates the chunk size while it is there — the backend
        # calls this once, at construction, which is where an unserviceable chunk
        # size should fail).
        enc = model.encoder
        cs = int(config.chunk_size)
        geometry = enc.streaming_geometry(cs)
        #: Whether the encoder *declared* its geometry, which is what decides
        #: whether a sub-window tail can be forwarded.  Kept as its own flag rather
        #: than inferred from ``_context == _window``: that comparison is also true
        #: for a *generic* geometry at ``chunk_size = 1``, where a partial tail is
        #: perfectly forwardable.
        self._exact_geometry = geometry is not None
        if geometry is None:
            sub = int(enc.subsampling_rate)
            rc = int(enc.right_context)
            self._window = (cs - 1) * sub + rc + 1
            self._stride = sub * cs
            self._context = rc + 1
        else:
            self._window, self._stride = (int(v) for v in geometry)
            # A declared geometry is exact: a short tail cannot be forwarded at all
            # (its length would fall off the subsampling stride grid), so the
            # minimum forwardable chunk is a whole window.  The finalize silence
            # pad makes the last real-audio window full, so nothing is dropped.
            self._context = self._window

        # Build shared cache infrastructure.  The fixed-extent stream state is one
        # slot-addressed cache over the convolutional left-context plus whatever
        # else the encoder declared (``CacheSpec.stream_states``) — one buffer per
        # declaration, one ``slot_ids`` index for all of them.
        # The padding lane (see ``_forward_batched_paged``): one slot row and one
        # scratch block no stream is ever given, so a cohort can be padded up to
        # a captured width without a padding row touching a stream's state.
        self._use_cuda_graphs = (
            config.use_cuda_graphs and torch.device(config.device).type == "cuda"
        )
        pad = getattr(config, "streaming_graph_pad_batch", None)
        if pad is None:
            # Auto: only where it buys graph coverage.  A prefilled window has one
            # cache length, so its shapes are only the widths themselves; see
            # ``EngineConfig.streaming_graph_pad_batch``.
            pad = self._use_cuda_graphs and not cache_config.prefill_kv_window
        self._pad_batch = bool(pad)
        lanes = 1 if self._pad_batch else 0
        self._block_pool = BlockPool(cache_config, scratch_blocks=lanes)
        self._att_mgr = AttentionCacheManager(self._block_pool, cache_config, pad_lanes=lanes)
        self._state_mgr = SlotStateCache(
            [conv_state_spec(cache_config), *cache_config.stream_states],
            max_batch_size=cache_config.max_batch_size + lanes,
            device=cache_config.device,
            dtype=cache_config.dtype,
        )
        self._batch_widths: List[int] = self._resolve_batch_widths(
            config, int(cache_config.max_batch_size)
        )
        # Names beyond ``"conv"``: passed to the chunk forward as ``states=`` only
        # when non-empty, preserving the narrower call signature for encoders
        # that need no additional state, including during graph capture.
        self._extra_states = [s.name for s in cache_config.stream_states]
        self._slot_pool = StreamSlotPool(cache_config.max_batch_size)

        # A trained fixed attention window is prefilled at admission, so
        # ``cache_seqlens`` — and therefore the host-side ``cache_t1`` the encoder
        # sizes its relative-position table from — is a constant.  Using the real
        # per-stream offset there would size the table for the wrong key length.
        self._fixed_cache_t1: Optional[int] = (
            cache_config.prefilled_cache_frames if cache_config.prefill_kv_window else None
        )

        # Every ``cache_t1`` rung a stream can reach, built once from the block
        # table's own capacity.  Flat 64-frame rounding makes this axis unbounded
        # under the default ``num_left_chunks=-1``, so a long stream captures a
        # new graph every 64 encoder frames for as long as it runs; the geometric
        # tail turns that into a finite ladder the pre-warm can cover completely.
        # See :func:`~oasr.engine.graph_cache.cache_bucket_ladder`.
        # A stream's positions start at ``offset - cache_seqlens``, which is zero
        # until its history is evicted -- so without eviction they stay below
        # ``max_stream_frames + chunk``, and with it (bounded or recycled history)
        # they grow without limit.  Say which, before anything is captured: the
        # unbounded case has to compute the rows past the table, at several times
        # a gather's cost, and a bound past the table extends the table to it.
        pos_enc = getattr(getattr(enc, "embed", None), "pos_enc", None)
        capacity = int(cache_config.max_stream_frames)
        max_blocks = cache_config.max_logical_blocks
        evicts = max_blocks is not None
        bound_offsets = getattr(pos_enc, "bound_offsets", None)
        if bound_offsets is not None:
            bound_offsets(None if evicts else capacity + cs)
        if max_blocks is not None and self._fixed_cache_t1 is None:
            # ``cache_t1`` is the cached length (see ``_cache_t1``), and with
            # eviction a forward sees at most ``max_logical_blocks - 1`` blocks of
            # it: ``prepare_chunks_batched`` evicts to that before allocating the
            # chunk's own.  Build the ladder to the bucket that length is handed,
            # not to ``max_stream_frames``: that is a block more than any forward
            # sees, and when it is not a tile multiple its floored top rung falls
            # *below* reachable lengths, which then round up to a bucket the
            # pre-warm never captured (``num_left_chunks=2`` at chunk 16 had the
            # ladder ``[0]`` and asked for 64 from its second chunk on).
            visible = (max_blocks - 1) * cache_config.block_size_frames
            capacity = round_up_bucket(max(0, visible))
        # Two ceilings, and the ladder honours the lower.  The block table caps
        # how many frames a stream can cache (``max_stream_frames``); the
        # encoder's relative-position table caps the *attention key size*
        # ``cache_t1 + chunk_size`` it can serve as a plain gather.  Read the
        # table's size after the bound above, which may have grown it.  With
        # eviction declared there is no gather to protect -- every row past the
        # table is computed -- so only an encoder that cannot compute them is held
        # to its table.
        pos_limit = getattr(pos_enc, "max_len", None)
        gathers = not (evicts and bound_offsets is not None)
        if pos_limit and gathers:
            capacity = min(capacity, max(0, int(pos_limit) - cs))
        self._cache_ladder: List[int] = cache_bucket_ladder(
            capacity,
            growth=float(getattr(config, "streaming_graph_cache_growth", 1.5)),
        )

        # CUDA Graph cache for the steady-state batched paged forward.
        # Captures lazily on first encounter of each (B_active, cache_t1
        # bucket) shape.  Eager fallback is used for non-CUDA devices, when
        # graphs are disabled, and for partial/final windows.  Whichever
        # ``_chunk_forward`` the strategy routed to is what gets captured, so
        # hidden-mode families (transducer) get the same ~200-kernel-to-one
        # collapse the fused CTC path has always had.
        # One position table for the whole batch (``paged_shared_positions``)
        # wherever a row's keys provably start at position 0.  A stream's first
        # key sits at ``offset - cache_seqlens``: zero while it holds its whole
        # history, so only an encoder that may evict, or one that prefills a
        # window it never wrote, is left on the per-stream tables.  Static, so
        # pre-warm captures the mode the live ticks run; each forward still
        # checks its rows on the host (``_positions_shared``).
        self._shared_positions = bool(
            getattr(enc, "paged_shared_positions", False)
            and not evicts
            and self._fixed_cache_t1 is None
        )
        if self._use_cuda_graphs:
            self._graph_cache: Optional[GraphedEncoderForward] = GraphedEncoderForward(
                self._chunk_forward,
                self._att_mgr,
                self._state_mgr,
                device=torch.device(config.device),
                pool=self._graph_pool,
                extra_states=self._extra_states,
                max_captures=int(getattr(config, "streaming_graph_max_shapes", 512)),
            )
        else:
            self._graph_cache = None

    # ------------------------------------------------------------------
    # Batch widths (the padding lane)
    # ------------------------------------------------------------------

    def _resolve_batch_widths(self, config: "EngineConfig", cap: int) -> List[int]:
        """The cohort widths a forward runs at, ascending, ``cap`` always last.

        With the padding lane a cohort runs at the smallest of these that holds
        it, so these are exactly the widths the graph cache needs.  Without it,
        every width ``1..cap`` is a width.
        """
        return resolve_batch_widths(
            getattr(config, "streaming_graph_batch_ladder", None), self._pad_batch, cap
        )

    @property
    def graph_batch_widths(self) -> Sequence[int]:
        """Every width a batched forward can run at — what the pre-warm covers."""
        return tuple(self._batch_widths)

    def _run_width(self, active: int) -> int:
        """The width ``active`` streams are forwarded at."""
        if not self._pad_batch:
            return active
        for w in self._batch_widths:
            if w >= active:
                return w
        return active

    # ------------------------------------------------------------------
    # Window geometry / introspection
    # ------------------------------------------------------------------

    @property
    def decoding_window(self) -> int:
        return self._window

    @property
    def stride(self) -> int:
        return self._stride

    @property
    def finalize_align_frames(self) -> int:
        """``stride`` when a partial final window cannot be forwarded, else ``0``.

        The declared-geometry case (see ``streaming_geometry``) skips its sub-window
        tail, so the closing silence has to be measured from a *rounded* stream
        length or the decoder's flush budget varies with the utterance.
        """
        return self._stride if self._exact_geometry else 0

    @property
    def max_stream_chunks(self) -> Optional[int]:
        """A stream's share of the pool, one block to a chunk, unless old ones are evicted."""
        cfg = self._cache_config
        return cfg.blocks_per_stream if cfg.max_logical_blocks is None else None

    @property
    def block_pool(self) -> BlockPool:
        """The shared paged-KV block pool (used by memory-cleanup tests)."""
        return self._block_pool

    @property
    def state_cache(self) -> SlotStateCache:
        """Slot-addressed fixed-extent stream state (conv + declared extras)."""
        return self._state_mgr

    def _cache_t1(self, stream_ids: Sequence[int]) -> int:
        """The host-side ``cache_t1`` for a forward over ``stream_ids``.

        It is the encoder's attention key extent (``cache_t1 + chunk``) and the
        graph key's cache axis, so it must be the history the streams *hold*:
        constant under a prefilled window, otherwise the most any of them has
        cached, read after ``prepare_chunks_batched`` has evicted.  It used to be
        the largest encoder *offset*, which equals the cached length only until
        history is evicted (``num_left_chunks >= 0``, or recycled history) and
        then grows for the life of the stream: a fresh graph bucket every 64
        frames, captured on a live tick, until the cache saturated into eager --
        and a relative-position bias as wide as the stream is old, every chunk.
        Positions are unaffected: they start at ``offset - cache_seqlens`` per row.
        """
        if self._fixed_cache_t1 is not None:
            return self._fixed_cache_t1
        return self._att_mgr.cached_frames(stream_ids)

    def _key_width(self, cache_t1: int) -> int:
        """The ``cache_t1`` a forward runs at: the ladder rung that holds ``cache_t1``.

        Chosen before the graph/eager branch and used by both.  The width sizes
        the positional projection and the bias matmul, whose kernels may round
        differently at another size: the eager fallback (a saturated cache, a
        failed capture) used to run at the exact length while the graph ran at
        the rung, and in fp32 909 of 991 chunks of a 2.5-minute U2++ stream came
        out different.  The keys past a stream's own length are masked either way.
        """
        if self._fixed_cache_t1 is not None:
            return cache_t1
        return pick_cache_bucket(cache_t1, self._cache_ladder)

    def _positions_shared(self, group: Sequence["Request"]) -> bool:
        """Whether every row of a forward over ``group`` starts its keys at position 0.

        The host's own bookkeeping, read after ``prepare_chunks_batched`` (which
        evicts): each stream's encoder offset against the frames it holds.  A
        padding lane sits at ``pad_start`` with that many frames, so it agrees
        by construction.  Never consults the capture state (rule 11).
        """
        if not self._shared_positions:
            return False
        held = self._att_mgr.committed_frames([cast(int, req.stream_id) for req in group])
        return all(req.offset == n for req, n in zip(group, held))

    def _call_chunk_forward(
        self,
        xs: torch.Tensor,
        offsets: torch.Tensor,
        att_caches: List["PagedKVCache"],
        cnn_cache: SlotTensor,
        cache_t1: int,
        states: Dict[str, SlotTensor],
        shared_positions: bool = False,
    ) -> torch.Tensor:
        """Invoke the routed chunk forward, passing ``states`` only when declared.

        Conformer's chunk forward is then called with exactly the arguments it has
        always been called with, which keeps its CUDA-graph capture and its
        signature untouched by this axis existing.  ``shared_positions`` likewise
        reaches only an encoder that declared it, and only when set.
        """
        extra: Dict[str, Any] = {"states": states} if self._extra_states else {}
        if shared_positions:
            extra["shared_positions"] = True
        out: torch.Tensor = self._chunk_forward(
            xs, offsets, att_caches, cnn_cache, cache_t1=cache_t1, **extra
        )
        return out

    # ------------------------------------------------------------------
    # Encoder graph pre-warm
    # ------------------------------------------------------------------

    @property
    def cache_bucket_ladder(self) -> Sequence[int]:
        """Every ``cache_t1`` rung a stream on this backend can reach."""
        if self._fixed_cache_t1 is not None:
            return (self._fixed_cache_t1,)
        return tuple(self._cache_ladder)

    @torch.no_grad()
    def recover_capture_state(self) -> None:
        if self._graph_cache is not None:
            self._graph_cache.recover_after_failed_capture()

    def release_graphs(self) -> None:
        if self._graph_cache is not None:
            self._graph_cache.release()

    def set_capture_floor(self, nbytes: int) -> None:
        if self._graph_cache is not None:
            self._graph_cache.min_free_bytes = max(0, int(nbytes))

    def prewarm(
        self,
        batch_sizes: Sequence[int],
        cache_t1_buckets: Optional[Sequence[int]] = None,
    ) -> None:
        """Pre-capture ``GraphedEncoderForward`` over a (B, cache_t1) ladder.

        Triggers the lazy capture path with dummy zero-filled inputs so the
        first real chunk at each ``(B, cache_t1_bucket)`` shape **replays**
        instead of paying the ~capture latency on the request path.  This is
        an interactive-latency win: without it a live stream pays a blocking
        ``cudaGraphInstantiate`` the first time each new ``cache_t1`` bucket
        appears mid-request (every ~64 encoder frames as the stream grows),
        producing a bimodal step-latency tail.

        ``cache_t1_buckets`` is the list of host-side cache_t1 values to
        capture (each rounded up to the kernel ``N_BLOCK`` multiple).  ``None``
        keeps the legacy behaviour of capturing only ``cache_t1_bucket=0``
        (empty cache) — the rest of the ladder then captures lazily.

        No-op when CUDA graphs are disabled, ``_graph_cache`` is ``None``,
        or ``batch_sizes`` is empty.  Must be called **before** any stream
        is allocated so the dummy ``slot_ids = arange(B)`` rows are
        guaranteed unused — the persistent ``block_table`` and CNN buffer
        rows default to zero, which is also what the warmup forward will
        read.  ``GraphedEncoderForward._capture`` snapshots and restores the
        CNN buffer rows it touches, so pre-warm is non-destructive.  The
        captured graph reads ``offset`` from a buffer at replay, so one
        capture per bucket serves every real offset within that bucket.
        """
        if self._graph_cache is None or not batch_sizes:
            return
        seen: List[int] = sorted({int(b) for b in batch_sizes if int(b) >= 1})
        if not seen:
            return
        cap = self._cache_config.max_batch_size
        if seen[-1] > cap:
            raise ValueError(f"prewarm batch size {seen[-1]} exceeds max_batch_size {cap}")

        if self._fixed_cache_t1 is not None:
            # A prefilled window has exactly one cache length, ever, so the whole
            # ladder collapses to one capture per batch size.
            buckets: List[int] = [self._fixed_cache_t1]
        elif cache_t1_buckets is None:
            # The whole reachable ladder, so no rung is left to capture on a
            # live tick.  This used to default to ``[0]`` and leave the rest
            # lazy, which is the tail this pre-warm exists to remove.
            buckets = list(self._cache_ladder) or [0]
        else:
            buckets = sorted(
                {
                    pick_cache_bucket(int(c), self._cache_ladder)
                    for c in cache_t1_buckets
                    if int(c) >= 0
                }
            ) or [0]

        device = self._att_mgr.block_table.device
        window = self._window
        feat_dim = self._config.feature_config.output_dim
        dtype = self._cache_config.dtype

        # Widest and longest first.  The captures share one pool, and a capture
        # carves its intermediates out of what earlier ones freed: narrow-first,
        # every wider capture found only smaller blocks and grew the pool by its
        # whole transient, so the pool held the *sum* of the intermediates
        # instead of their maximum.
        for B in reversed(seen):
            slot_ids = torch.arange(B, dtype=torch.long, device=device)
            xs = torch.zeros(B, window, feat_dim, dtype=dtype, device=device)
            for bucket in reversed(buckets):
                # Zero, not ``bucket``.  These dummy slots report
                # ``cache_seqlens = 0``, and the encoder derives its positional
                # index from ``offset - cache_seqlens``; passing ``bucket`` there
                # asks for row ``2 * bucket + chunk_size`` of a table sized for
                # ``max_len``, which silently overran it once the ladder reached
                # far enough.  A real aged stream has ``offset == cache_seqlens``,
                # so zero is also the *faithful* warm-up.  Only the shape is
                # captured; the real offsets arrive in the input buffer at replay.
                offsets = torch.zeros(B, dtype=torch.int32, device=device)
                self._graph_cache.replay(
                    B,
                    window,
                    bucket,
                    xs=xs,
                    slot_ids=slot_ids,
                    offsets=offsets,
                    # The mode live ticks run in; these rows start at 0 either way.
                    shared_positions=self._shared_positions,
                )

    # ------------------------------------------------------------------
    # Streaming cache lifecycle
    # ------------------------------------------------------------------

    def allocate(self, request: Request) -> StreamContext:
        """Allocate the encoder KV + CNN cache buffers for a streaming request.

        Assigns an encoder-only :class:`~oasr.cache.StreamContext` to
        ``request.stream_context``.  The CTC beam state is allocated separately
        by the decode strategy (``OutputProcessor.create_session``).
        """
        sid = request.stream_id
        assert sid is not None, "stream_id must be assigned before allocate"

        slot_id = self._slot_pool.allocate()
        request.slot_id = slot_id
        try:
            self._att_mgr.allocate_stream(sid, slot_id=slot_id)
            self._state_mgr.allocate_stream(sid, slot_id=slot_id)
            # The request's encoder conditioning (Nemotron's language prompt) goes
            # into its persistent slot states, where the chunk forward -- captured
            # or not -- reads it per row.  ``reset`` keeps it across turns.
            for name, value in self._stream_conditioning(request.decoding).items():
                self._state_mgr.fill_slot(slot_id, name, value)
        except Exception:
            # All or nothing.  ``free`` releases through the stream context,
            # which does not exist yet, so a manager that had taken the stream
            # kept it, and the slot with it: each stream that failed to open
            # left the pool one slot narrower for the life of the process.
            for manager in (self._att_mgr, self._state_mgr):
                try:
                    manager.free_stream(sid)
                except Exception:  # noqa: BLE001 — it may never have had it
                    pass
            self._slot_pool.free(slot_id)
            request.slot_id = None
            raise

        ctx = StreamContext(sid, self._att_mgr, self._state_mgr)
        request.stream_context = ctx
        return ctx

    def reset(self, request: Request) -> None:
        """Rewind the stream in place, keeping its slot.

        The base class would ``free`` + ``allocate``, which works but hands the
        stream a *different* slot: the KV block table, the CNN cache and the
        feature staging are all persistent tensors addressed by slot row, and the
        encoder-forward graphs were captured against those addresses.  Churning
        the row at every turn boundary would also return and re-take a slot from
        a pool sized exactly to ``max_batch_size``, so a reset could transiently
        race an admission for it.

        Blocks *are* returned to the pool, which is the reason to reset at the
        start of a silence rather than at the end of it: a stream waiting out a
        pause holds no KV.
        """
        sid = request.stream_id
        assert sid is not None, "reset requires an admitted stream"
        self._att_mgr.reset_stream(sid)
        self._state_mgr.reset_stream(sid)
        # The position half of rule 13.  The encoder's positions are derived from
        # this, so leaving it would tell the encoder the new turn continues the
        # old one.
        request.offset = 0

    def free(self, request: Request) -> None:
        """Release all encoder cache resources for a finished streaming request."""
        # ``try/finally``: the slot must come back even if cache teardown
        # raises.  ``CnnCacheManager.free_stream`` raises ``KeyError`` for an
        # unknown stream, and the KV blocks are released before it — so the
        # pre-``finally`` order returned the blocks but leaked the slot, and
        # slots are capped at ``max_batch_size``.  Each leak permanently reduced
        # the pool's capacity, with nothing to reclaim it.
        try:
            if request.stream_context is not None:
                request.stream_context.free()
                request.stream_context = None
        finally:
            if request.slot_id is not None:
                self._slot_pool.free(request.slot_id)
                request.slot_id = None

    # ------------------------------------------------------------------
    # Streaming forward step
    # ------------------------------------------------------------------

    @torch.no_grad()
    def forward_step(
        self,
        requests: List[Request],
    ) -> Dict[str, torch.Tensor]:
        """Process at most one encoder chunk per request.

        Slices ``window`` frames out of ``request.feature_buffer`` starting
        at ``request.feature_cursor``, runs ``forward_chunk_paged``, commits
        the updated caches, and advances ``feature_cursor`` by ``stride``
        frames.  Requests whose buffer doesn't yet hold a full window are
        skipped (revisited next step once more audio has been extracted).

        Requests that share the same ``(offset, chunk_window_size)`` are
        **batched into a single paged forward**; streams with mismatched
        offsets or partial/final windows fall back to per-stream
        ``forward_chunk_paged``.

        Returns ``{request_id: (1, chunk_size, C)}`` — log-probs (``C = V``) for
        ``consumes="log_probs"`` strategies, encoder hidden (``C = D``) for
        ``consumes="hidden"`` ones; requests with no remaining chunks are
        omitted.
        """
        window = self._window
        stride = self._stride
        context = self._context

        results: Dict[str, torch.Tensor] = {}

        # Partition into batchable (full-window paged) and the sub-window
        # fallback. Every full window goes through the batched paged forward —
        # a stream's *final* one included — and only a final window shorter
        # than ``window`` runs one-at-a-time through ``_forward_single``.
        #
        # The final full window used to be a fallback too, and for an encoder
        # with a declared geometry that is every stream's last chunk: the
        # finalize pad aligns the stream to the stride, so its last window is
        # exactly ``window`` frames.  On Nemotron that sent one B=1 forward per
        # stream down the serial path — 64 of them in a 64-stream backlog,
        # ~400 ms of a 664 ms run — each waiting out the one before it.
        batchable: List[Request] = []
        fallback: List[Request] = []
        #: Batched streams whose window is their last: consumed whole, the way
        #: ``_forward_single`` consumes a final window, rather than by a stride.
        final_ids: Set[str] = set()

        for req in requests:
            if not req.has_ready_encoder_chunk(window):
                continue
            if req.feature_buffer is None:
                continue
            # Capacity gate: with unlimited history a long-running stream
            # eventually exhausts its share of the paged pool (or its
            # block_table row).  Detect it here and let the executor finalize
            # the stream — the allocator would otherwise raise inside the
            # forward, which the dispatcher fans out to every in-flight
            # request.
            if req.stream_id is not None and self._att_mgr.at_capacity(req.stream_id):
                if not req.cache_exhausted:
                    req.cache_exhausted = True
                    logger.warning(
                        "stream %s reached its encoder-cache capacity (%d frames); "
                        "finalizing with the transcript decoded so far",
                        req.request_id,
                        self._cache_config.max_stream_frames,
                    )
                continue

            available = req.feature_frames - req.feature_cursor
            is_final_window = (
                req.audio_final
                and not req.audio_chunks
                and (req.audio_tail is None or req.audio_tail.numel() == 0)
                and available <= window
            )
            if available >= window:
                batchable.append(req)
                if is_final_window:
                    final_ids.add(req.request_id)
            else:
                fallback.append(req)

        if batchable:
            # Batch full-window streams regardless of offset; masks and positions
            # are per stream. Detach before fallbacks because graph replay or
            # capture may reuse the shared pool storage holding this output.
            self._forward_batched_paged(
                batchable,
                window,
                stride,
                context,
                results,
                detach=bool(fallback),
                final_ids=final_ids,
            )

        for i, req in enumerate(fallback):
            # Replay outputs alias their shape-key buffer; detach before reuse.
            self._forward_single(
                req, window, stride, context, results, detach=i < len(fallback) - 1
            )

        return results

    # ------------------------------------------------------------------
    # Batched paged forward
    # ------------------------------------------------------------------

    def _forward_batched_paged(
        self,
        group: List[Request],
        window: int,
        stride: int,
        context: int,
        results: Dict[str, torch.Tensor],
        detach: bool = False,
        final_ids: Optional[Set[str]] = None,
    ) -> None:
        """Run one paged forward on ``B = len(group)`` stacked streams.

        Streams may have **different** offsets (cohort-relaxed admission).
        FlexAttention enforces per-stream cache lengths via a block-mask
        derived from ``cache.cache_seqlens``; the encoder builds per-stream
        position embeddings when offsets differ.

        Pre-condition: every request in ``group`` has a full ``window``
        frames ready in its feature buffer and is using paged attention.
        Single-stream cohorts (B=1) also flow through this path so they
        can hit the CUDA graph cache instead of paying ~17 ms of eager
        launch overhead in :meth:`_forward_single`.
        """
        nvtx_push(f"batched_paged[B={len(group)}]")
        B_active = len(group)
        # Padded up to a captured width with the padding lane: a row bound to a
        # slot and a scratch block no stream owns, fed zeros from the lane's own
        # (constant) position.  Every op in the encoder is row-local, so the
        # padding rows compute garbage only for themselves, and the lane's writes
        # land in its own conv row and scratch block.  Padding happens *before*
        # the graph/eager branch, so a shape that falls back decodes exactly as
        # one that replays.  Collapses the graph key's width axis from every
        # width to the ladder: 576 -> 63 shapes at max_batch_size 64.
        B_run = self._run_width(B_active)
        n_pad = B_run - B_active
        stream_ids = [req.stream_id for req in group]
        slot_ids_host: List[int] = []
        for req in group:
            assert req.slot_id is not None, "all batched streams must have an allocated slot_id"
            slot_ids_host.append(req.slot_id)
        if n_pad:
            slot_ids_host.extend([self._att_mgr.pad_slots[0]] * n_pad)
        device = self._att_mgr.block_table.device
        slot_ids_device = to_device(slot_ids_host, dtype=torch.long, device=device)

        # 1. Prepare per-stream write blocks — one allocator call + one
        #    scatter onto the persistent block_table.
        nvtx_push("prepare_chunk")
        self._att_mgr.prepare_chunks_batched(stream_ids)  # type: ignore[arg-type]
        nvtx_pop()

        # 2. Gather feature-chunk slices. CNN left-context is now read by
        #    the encoder itself via the SlotCnnCache descriptor (mirroring
        #    how K/V are written through PagedKVCache).
        cache_t1 = self._cache_t1(stream_ids)  # type: ignore[arg-type]
        feature_chunks = [
            req.feature_buffer[req.feature_cursor : req.feature_cursor + window] for req in group
        ]
        if n_pad:
            feature_chunks.extend([feature_chunks[0].new_zeros(feature_chunks[0].shape)] * n_pad)
        xs = torch.stack(feature_chunks, dim=0)  # (B_run, window, F)
        states = self._state_mgr.views(slot_ids_device)
        cnn_cache = states[CONV_STATE]

        # 3. Per-stream encoder-frame offsets (always a tensor for the
        #    graphed path; the eager fallback accepts the same tensor).  The lane
        #    sits at its own cache length, as an aged stream sits at its own.
        offsets_host = [req.offset for req in group] + [self._att_mgr.pad_start] * n_pad
        offsets_device = to_device(offsets_host, dtype=torch.int32, device=device)

        # 4. Encoder forward — graph replay for any captured (B, bucket)
        #    shape; eager fallback when the graph cache is saturated or
        #    disabled. Captures are lazy and per-(B, cache_t1_bucket); a
        #    typical workload sees a small set of (B, bucket) combos
        #    because the scheduler keeps streams in lockstep cohorts and
        #    cache_t1 grows in N_BLOCK-sized steps.  Both branches run at the
        #    rung (``_key_width``), so whether this shape was captured cannot
        #    change what the stream decodes.
        nvtx_push("encoder_call")
        cache_t1_bucket = self._key_width(cache_t1)
        shared = self._positions_shared(group)
        out = None
        if self._use_cuda_graphs and self._graph_cache is not None:
            out = self._graph_cache.replay(
                B_run,
                xs.size(1),
                cache_t1_bucket,
                xs=xs,
                slot_ids=slot_ids_device,
                offsets=offsets_device,
                shared_positions=shared,
            )
            # The replay buffer is owned by the capture and is reused by the
            # next replay at this same shape key.  A later ``_forward_single``
            # in this very step can land on that key, which would silently
            # rewrite the rows we are about to hand out; ``detach`` says the
            # caller saw that risk.  See ``forward_step`` for when it applies.
            if out is not None and detach:
                out = out[:B_active].clone()
        if out is None:
            batched_att_caches, _, _ = self._att_mgr.get_batched_paged_caches(slot_ids_device)
            for c in batched_att_caches:
                c.host_seqlen_max = cache_t1_bucket
            out = self._call_chunk_forward(
                xs, offsets_device, batched_att_caches, cnn_cache, cache_t1_bucket, states, shared
            )
        out = out[:B_active]  # the padding rows are the lane's own; drop them
        actual_frames = out.size(1)
        nvtx_pop()

        # 5. Commit: KV cache_seqlens scatter + host-side cursor / result
        #    updates. CNN cache was already scattered in place by the
        #    encoder through ``cnn_cache.scatter()``.
        nvtx_push("commit")
        self._att_mgr.commit_chunks_paged_batched(stream_ids, actual_frames)  # type: ignore[arg-type]
        finals = final_ids or ()
        for b, req in enumerate(group):
            req.offset += actual_frames
            if req.request_id in finals:
                # What ``_forward_single`` does with a final window: nothing of
                # this stream is left to forward, so the drained check can
                # finalize it this tick rather than after one more.
                req.feature_cursor = req.feature_frames
            else:
                req.feature_cursor += stride
            results[req.request_id] = out[b : b + 1]
        nvtx_pop()
        nvtx_pop()  # batched_paged

    # ------------------------------------------------------------------
    # Per-stream fallback forward
    # ------------------------------------------------------------------

    def _forward_single(
        self,
        req: Request,
        window: int,
        stride: int,
        context: int,
        results: Dict[str, torch.Tensor],
        detach: bool = False,
    ) -> None:
        """Run one paged forward for a single request.

        Used for partial/final windows that the batched paged forward
        cannot accommodate.
        """
        if req.feature_buffer is None:
            return

        available = req.feature_frames - req.feature_cursor
        end = req.feature_cursor + min(window, available)
        chunk = req.feature_buffer[req.feature_cursor : end].unsqueeze(0)
        is_final_window = (
            req.audio_final
            and not req.audio_chunks
            and (req.audio_tail is None or req.audio_tail.numel() == 0)
            and available <= window
        )
        # Skip the all-silence trailing partial.  With finalize silence-padding
        # (``EngineConfig.finalize_silence_pad``) the last real-audio window is
        # a FULL window (decoded on the encoder CUDA-graph fast path), so any
        # sub-window final chunk lies entirely within the appended silence —
        # forwarding it would only emit blanks while taking the slow eager
        # sub-window path (which the streaming graph also mis-encodes at B>1).
        # Skipping it recovers full streaming throughput with no transcript
        # change.  When padding is disabled the sub-window tail carries real
        # audio, so it must still be forwarded (eager, via the guard below).
        if (
            getattr(self._config, "finalize_silence_pad", True)
            and is_final_window
            and chunk.size(1) < window
        ):
            req.feature_cursor = req.feature_frames
            return
        if chunk.size(1) < context:
            if is_final_window:
                req.feature_cursor = req.feature_frames
            return

        ctx = req.stream_context
        assert ctx is not None
        assert req.slot_id is not None

        nvtx_push(f"single[off={req.offset},T_q={chunk.size(1)}]")
        # Allocate the next physical block for this stream and refresh the
        # persistent block_table row before we hand the slot into either
        # the graph-cached or eager forward.
        self._att_mgr.prepare_chunks_batched([req.stream_id])  # type: ignore[arg-type]

        device = self._att_mgr.block_table.device
        slot_ids_device = to_device([req.slot_id], dtype=torch.long, device=device)
        offsets_device = to_device([req.offset], dtype=torch.int32, device=device)
        states = self._state_mgr.views(slot_ids_device)
        cnn_cache = states[CONV_STATE]

        # The ladder, as in the batched path: it is what the pre-warm covered, and
        # a flat 64-frame round is off the ladder past its knee, so a long stream
        # reaching here would have captured a graph on a live tick.
        cache_t1_bucket = self._key_width(self._cache_t1([req.stream_id]))  # type: ignore[list-item]
        shared = self._positions_shared([req])
        nvtx_push("single.encoder_call")
        out = None
        # Only graph **full-window** chunks. Sub-window (partial/final-tail)
        # chunks must run eager: the cute attention reads the relative-position
        # bias tile unpredicated along T_q (padded to the kernel's M_BLOCK), and
        # for a short T_q the over-read past the real bias rows is benign in
        # eager mode (adjacent allocations are mapped) but reads stale data once
        # the captured graph carves its own memory pool — corrupting the last
        # chunk's attention (observed: a ~33-magnitude log-prob error on the
        # final sub-window chunk that flips borderline decodes vs eager). These
        # chunks are at most one per stream, so eager costs nothing.
        if self._use_cuda_graphs and self._graph_cache is not None and chunk.size(1) == window:
            out = self._graph_cache.replay(
                1,
                chunk.size(1),
                cache_t1_bucket,
                xs=chunk,
                slot_ids=slot_ids_device,
                offsets=offsets_device,
                shared_positions=shared,
            )
            if out is not None and detach:
                out = out.clone()
        if out is None:
            batched_att_caches, _, _ = self._att_mgr.get_batched_paged_caches(slot_ids_device)
            for c in batched_att_caches:
                c.host_seqlen_max = cache_t1_bucket
            out = self._call_chunk_forward(
                chunk,
                offsets_device,
                batched_att_caches,
                cnn_cache,
                cache_t1_bucket,
                states,
                shared,
            )
        nvtx_pop()
        actual_frames = out.size(1)

        # Commit cache state — KV cache_seqlens scatter only; CNN cache
        # was scattered in place by the encoder.
        self._att_mgr.commit_chunks_paged_batched([req.stream_id], actual_frames)  # type: ignore[arg-type]
        nvtx_pop()  # single

        req.offset += actual_frames
        if is_final_window:
            req.feature_cursor = req.feature_frames
        else:
            req.feature_cursor += stride
        results[req.request_id] = out
