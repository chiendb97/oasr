# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""CUDA-graph cache for the **sequence-packed** offline forward.

A packed micro-batch runs as one gapless row of its utterances' encoder frames
(``forward_offline_packed``; :mod:`oasr.models.conformer.packing`), so no layer
computes a padded frame.  Run eagerly it pays what the padded forward paid
before :mod:`~oasr.engine.offline_graph`: one launch per kernel, issued by
Python.  This cache captures it.

The key is a token count
------------------------
A packed batch's shape is not ``(B, T)``.  It is a token count ``N``, a segment
count, the longest segment, and the stem's input frames, and only ``N`` sizes
the work: every layer but attention is per token, and attention is per segment.
So a graph is captured at a :class:`~oasr.models.conformer.packing.PackedCapacity`
derived from one **token bucket** alone:

* ``N_cap``, the bucket, from a ladder of eight steps per octave
  (:func:`token_buckets`): a batch pads at most an eighth, ~6 % on average;
* a segment slot for every row a batch can have (``max_batch_size``) plus the
  padding's, whatever the batch: an empty slot costs attention an idle block,
  under 0.1 % of a forward;
* the longest segment the attention launch covers, the frames
  ``offline_graph_max_frames`` gives, whatever the batch;
* the stem's input row, the most frames ``N_cap`` tokens in that many rows can
  span.

Keyed on the segment axes too, the cache would hold one graph per
``(N, S, T_max)`` and miss most of them; keyed on ``N`` alone, it holds a few
dozen.  What that costs was measured before the cache was written, on U2++ /
H100 batches recorded under load: a fixed segment count and longest segment
added 0.4 %, 0.1 % and 2.6 % to the exact packed forward's GPU time at 16, 64
and 256 clients -- once the depthwise convolution launched one block per token
(``seq_ids``) rather than one per ``(position, segment)`` slot, which at a fixed
extent had cost 22 ms of a 350 ms sample by itself.

The padding computes, and reaches nothing
-----------------------------------------
The tokens from ``N`` to ``N_cap`` are segments of their own
(:func:`~oasr.models.conformer.packing.layout_from_extent`): positions from 0,
the stem's first output row as input.  So every row of the replayed forward is
a token of some segment, computes like an utterance -- finite -- and is kept
from every real segment by the isolation that keeps the real ones apart.

Both paths run the capacity
---------------------------
A batch that fits a bucket runs at its capacity whether its graph replays or
not: a bucket not captured yet, deferred under a backlog, refused for memory,
evicted, or a cache turned off after an out-of-memory capture all run the same
layout eagerly, and count the miss.  The kernels a forward takes depend on the
row count -- a GEMM's tile, a split -- so an utterance would otherwise decode
differently depending on whether its batch's graph happened to exist; this is
:meth:`~oasr.engine.offline_graph.GraphedOfflineForward.pad_time`'s rule for the
packed forward.  Only a batch no bucket holds -- more tokens than the ladder's
top (one utterance past ``max_packed_frames``), or a segment longer than a
capacity covers -- runs the exact packed forward, counted ``fallback_oversized``.

What a replay returns
---------------------
The graph writes every token's log-probs into a static ``(1, N_cap, V)`` buffer
(or, ``encoder_only``, its hidden state, for a family that decodes from those).
The batch's own are scattered from it into a fresh ``(B, T_out, V)`` tensor,
zero past each row's length, and the lengths are copied out of the static
layout: the decoder reads both on a side stream after the next forward has
rewritten the static buffers.

Memory, deferral, failure
-------------------------
As :class:`~oasr.engine.offline_graph.GraphedOfflineForward`, and for the same
reasons: one pool shared by every bucket; static inputs and outputs that every
capture views (:class:`~oasr.engine.offline_graph._SharedBuffer`); a capture
kept only if the eager forwards keep
:data:`~oasr.engine.memory.ACTIVATION_SAFETY` times the largest forward free;
an out-of-memory capture turning the cache off and releasing its pool; one
capture that cannot be taken at all -- probed at the smallest bucket in a pool
of its own -- turning it off before a large one can strand memory; captures
deferred while a full batch waits; least recently replayed captures evicted
when the cache is full.  ``capture_mode="startup"`` captures every bucket at
construction, the largest first, so the pool is sized once and the shared
buffers allocated once, and :meth:`PackedOfflineGraphs.run` never captures.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import torch
import tvm_ffi

from oasr.utils.capture_guard import capture_guard

from .capture_recovery import recover_from_failed_capture
from .memory import ACTIVATION_SAFETY, MIN_ACTIVATION_RESERVE_BYTES, read_device_memory
from .offline_graph import BUDGET_RETRY_S, CAPTURE_MODES, _SharedBuffer

if TYPE_CHECKING:
    from oasr.models.base import BaseAsrModel

logger = logging.getLogger(__name__)

#: The ladder's smallest bucket and smallest step.
MIN_TOKEN_BUCKET = 4
#: Buckets per octave of the token ladder: a batch pads by at most ``1 / 8``.
BUCKETS_PER_OCTAVE = 8


def token_buckets(max_tokens: int, per_octave: int = BUCKETS_PER_OCTAVE) -> List[int]:
    """The token ladder to ``max_tokens``: ``per_octave`` even steps per octave.

    4, 8, ... 32 in steps of 4, then 36, 40, ... -- every octave ``[2^k,
    2^(k+1))`` in steps of ``2^k / per_octave`` -- and ``max_tokens`` last.
    """
    top = max(MIN_TOKEN_BUCKET, int(max_tokens))
    shift = max(0, int(per_octave).bit_length() - 1)
    out: List[int] = []
    n = MIN_TOKEN_BUCKET
    while n < top:
        out.append(n)
        n += max(MIN_TOKEN_BUCKET, 1 << max(0, n.bit_length() - 1 - shift))
    out.append(top)
    return out


@dataclass
class _Captured:
    """One captured packed forward and the static views its addresses are baked to."""

    graph: "torch.cuda.CUDAGraph"
    row: torch.Tensor  # (1, input_frames, F)
    layout_words: torch.Tensor  # the layout's int64 words (``PackedCapacity.layout_words``)
    out: torch.Tensor  # (1, N_cap, V), or (1, N_cap, D) of an encoder-only cache
    #: What this capture added to the pool, as measured; returned on eviction.
    nbytes: int = 0
    #: ``(buffer, generation)`` of each view, for the byte accounting.
    io_keys: Tuple[Tuple[str, int], ...] = ()


class PackedOfflineGraphs:
    """CUDA graphs of the packed offline forward (encoder + head), keyed by token bucket.

    Parameters
    ----------
    model : BaseAsrModel
        The model, whose encoder declares ``supports_packing``: it plans the
        layout (``packed_extent`` / ``packed_capacity`` / ``packed_layout``) and
        :meth:`~oasr.models.base.BaseAsrModel.forward_packed_row` is what is
        captured.
    device : torch.device
        Device the model lives on.  A non-CUDA device disables the cache.
    max_tokens : int
        The ladder's top: the packed tokens a micro-batch can hold
        (``EngineConfig.max_packed_frames``).
    max_rows : int
        Rows a micro-batch can have (``EngineConfig.max_batch_size``).
    max_frames : int
        Feature frames of the longest utterance a capacity covers
        (``EngineConfig.offline_graph_max_frames``); a longer one runs the exact
        packed forward.
    capture_mode, max_captures, evict_lru, max_capture_failures, eager_reserve_factor
        As :class:`~oasr.engine.offline_graph.GraphedOfflineForward`'s.
    pool : tuple of int, optional
        Graph memory-pool handle, shared across buckets; never with another
        capture family.
    encoder_only : bool
        Capture :meth:`~oasr.models.base.BaseAsrModel.encode_packed_row` -- the
        hidden states, for a decode family that consumes those -- rather than the
        encoder and the head.
    """

    def __init__(
        self,
        *,
        model: "BaseAsrModel",
        device: torch.device,
        max_tokens: int,
        max_rows: int,
        max_frames: int,
        capture_mode: str = "lazy",
        max_captures: int = 1024,
        capture_after: int = 1,
        evict_lru: bool = True,
        max_capture_failures: int = 1,
        eager_reserve_factor: float = ACTIVATION_SAFETY,
        pool: Optional[Tuple[int, int]] = None,
        encoder_only: bool = False,
    ) -> None:
        if capture_mode not in CAPTURE_MODES:
            raise ValueError(f"capture_mode must be one of {CAPTURE_MODES}, got {capture_mode!r}")
        self._model = model
        self._encoder = model.encoder
        self._encoder_only = bool(encoder_only)
        self._device = device
        self._buckets = token_buckets(max_tokens)
        self._max_rows = max(1, int(max_rows))
        frames = max(1, int(max_frames))
        #: Tokens of the longest segment a capacity covers: what ``max_frames``
        #: feature frames give.
        self._seg_tokens = max(1, int(self._encoder.packed_extent([frames], frames).max_seg_len))
        self._capacities: Dict[int, Any] = {}
        self._startup = capture_mode == "startup"
        self._not_captured: Dict[int, str] = {}
        self.planned = 0
        self.startup_capture_s = 0.0
        self._keep_free_bytes = 0
        self._max_captures = int(max_captures)
        #: Sightings a bucket needs before it captures (lazy mode); the earlier
        #: ones run eager, counted ``fallback_cold``.
        self._capture_after = max(1, int(capture_after))
        self._seen: Dict[int, int] = {}
        self._evict_lru = bool(evict_lru)
        self._max_capture_failures = max(1, int(max_capture_failures))
        self._eager_reserve_factor = float(eager_reserve_factor)
        self._largest_forward_bytes = 0
        #: Buckets refused for memory, with when: a bucket at least as large
        #: needs at least as much.
        self._over_budget: List[Tuple[int, float]] = []
        self._logged_budget = False
        self._enabled = device.type == "cuda"
        self._pool: Optional[Tuple[int, int]] = pool
        if self._enabled and self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        self._captured: "OrderedDict[int, _Captured]" = OrderedDict()
        self._failed: Set[int] = set()
        self._probed: Optional[bool] = None
        self._disabled = False
        self._refused = False
        self._defer = False
        self.capture_failures = 0

        self.hits = 0
        self.captures = 0
        self.fallback_oversized = 0  # no bucket holds the batch: the exact forward ran
        self.fallback_cold = 0  # seen fewer than ``capture_after`` times so far
        self.fallback_saturated = 0
        self.fallback_failed = 0
        self.fallback_disabled = 0
        self.fallback_budget = 0
        self.fallback_deferred = 0
        self.fallback_unplanned = 0
        self.evictions = 0
        self.pool_bytes = 0
        self._buffers: Dict[str, _SharedBuffer] = {}
        self._io_sizes: Dict[Tuple[str, int], int] = {}
        self.io_bytes = 0
        self._useful_tokens = 0
        self._padded_tokens = 0

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._enabled and not self._disabled

    @property
    def capture_mode(self) -> str:
        return "startup" if self._startup else "lazy"

    @property
    def token_buckets(self) -> List[int]:
        return list(self._buckets)

    @property
    def num_captured(self) -> int:
        return len(self._captured)

    @property
    def pad_overhead(self) -> float:
        """Tokens the capacities ran per token of the batches', or ``0.0`` if unused."""
        if self._useful_tokens == 0:
            return 0.0
        return self._padded_tokens / self._useful_tokens

    def token_bucket(self, tokens: int) -> Optional[int]:
        """The smallest bucket holding ``tokens``, or ``None`` past the ladder."""
        for n in self._buckets:
            if n >= tokens:
                return n
        return None

    def capacity(self, bucket: int) -> Any:
        """The fixed extents bucket ``bucket`` runs at.

        Its longest segment covers ``max_frames``' tokens, and at least the
        step below the bucket, so that the padding a batch adds fits one
        segment of it.
        """
        cap = self._capacities.get(bucket)
        if cap is None:
            i = self._buckets.index(bucket)
            step = bucket - (self._buckets[i - 1] if i else 0)
            seg_len = min(bucket, max(self._seg_tokens, step))
            cap = self._encoder.packed_capacity(bucket, self._max_rows, seg_len)
            self._capacities[bucket] = cap
        return cap

    def stats(self) -> Dict[str, float]:
        """Counters for the engine's metrics, as the padded cache names them."""
        return {
            "captured_shapes": float(len(self._captured)),
            "captures": float(self.captures),
            "hits": float(self.hits),
            "fallback_oversized": float(self.fallback_oversized),
            "fallback_cold": float(self.fallback_cold),
            "fallback_saturated": float(self.fallback_saturated),
            "fallback_failed": float(self.fallback_failed),
            "fallback_disabled": float(self.fallback_disabled),
            "fallback_budget": float(self.fallback_budget),
            "fallback_deferred": float(self.fallback_deferred),
            "fallback_unplanned": float(self.fallback_unplanned),
            "evictions": float(self.evictions),
            "capture_failures": float(self.capture_failures),
            "pool_gib": self.pool_bytes / float(1024**3),
            "pool_bytes": float(self.pool_bytes),
            "io_gib": self.io_bytes / float(1024**3),
            "io_bytes": float(self.io_bytes),
            "largest_forward_gib": self._largest_forward_bytes / float(1024**3),
            "pad_overhead": self.pad_overhead,
            "planned_shapes": float(self.planned),
            "startup_capture_s": self.startup_capture_s,
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def deferring(self, defer: bool = True) -> Iterator[None]:
        """Within, a bucket not captured yet runs eagerly at its capacity."""
        prev, self._defer = self._defer, bool(defer) or self._defer
        try:
            yield
        finally:
            self._defer = prev

    def recover_after_failed_capture(self) -> None:
        """Undo an aborted capture's process-global damage, from outside ``_capture``."""
        recover_from_failed_capture(self._device, self._pool)
        self._retire_poisoned_pool()

    def _retire_poisoned_pool(self) -> None:
        """Take a fresh graph pool: an aborted capture leaves the old one recording."""
        if not self._enabled:
            return
        try:
            self._pool = torch.cuda.graph_pool_handle()
        except Exception:  # pragma: no cover - defensive
            logger.debug("could not take a fresh graph pool", exc_info=True)

    def release(self) -> None:
        """Return the graph pool's VRAM (``CUDAGraph.reset``).  Idempotent."""
        self._release_captures()
        self._failed.clear()
        self._over_budget.clear()
        self._seen.clear()
        self._not_captured.clear()

    def _release_captures(self) -> int:
        n = len(self._captured)
        for state in self._captured.values():
            try:
                state.graph.reset()
            except Exception:  # pragma: no cover - teardown must not raise
                logger.debug("packed graph reset failed", exc_info=True)
        self._captured.clear()
        self.pool_bytes = 0
        self._buffers.clear()
        self._io_sizes.clear()
        self.io_bytes = 0
        self._renew_pool()
        return n

    def _renew_pool(self) -> None:
        """A fresh pool handle once no graph uses the current one.

        A pool whose last graph was reset stays registered, with no user,
        while any block of it is alive, and a capture into it then fails
        torch's ``use_count > 0`` assert; so the next capture, after a release
        or after the last capture was evicted, starts a pool of its own.
        """
        if self._pool is not None and not self._captured:
            self._retire_poisoned_pool()

    # ------------------------------------------------------------------
    # Serving
    # ------------------------------------------------------------------

    @torch.no_grad()
    def run(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
        host_lengths: Optional[Sequence[int]] = None,
        conditioning: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """The packed forward of a padded ``(B, T_in, F)`` batch, at its bucket's capacity.

        Replays the bucket's graph, captures it first (lazy mode, no backlog,
        memory permitting), or runs the capacity eagerly -- every miss counted.
        Returns ``(log_probs (B, T_out, V), out_lengths (B,))``, both fresh, the
        log-probs zero past each row's length; or ``None`` when no bucket holds
        the batch, for the caller to run the exact packed forward
        (``fallback_oversized``).

        ``host_lengths`` are ``lengths`` on the host; without them they are
        read back, which waits for the work queued before.

        ``conditioning`` (per batch row) runs the capacity eagerly, as the padded
        cache runs a conditioned batch: a graph replays the values it was captured
        with.
        """
        if not self._enabled:
            return None
        batch, width = int(features.size(0)), int(features.size(1))
        if host_lengths is None:
            host_lengths = [int(t) for t in lengths.tolist()]
        extent = self._encoder.packed_extent(host_lengths, width)
        bucket = self.token_bucket(extent.num_tokens)
        cap = None if bucket is None else self.capacity(bucket)
        if bucket is None or cap is None or not cap.holds(extent):
            self.fallback_oversized += 1
            return None
        self._useful_tokens += extent.num_tokens
        self._padded_tokens += bucket
        flat = features.reshape(batch * width, features.size(2))

        state = None if conditioning else self._serve(bucket, cap, extent, flat)
        if state is None:
            layout = self._encoder.packed_layout(extent, self._device, cap)
            row = layout.pack(features)
            out = self._forward(row, layout, conditioning=conditioning)
        else:
            layout = self._fill(state.row, state.layout_words, cap, extent, flat)
            state.graph.replay()
            self.hits += 1
            out = state.out
        return layout.unpack(out), layout.out_lengths.clone()

    def _forward(
        self,
        row: torch.Tensor,
        layout: Any,
        out: Optional[torch.Tensor] = None,
        conditioning: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """The packed forward this cache serves; ``out`` is where a head may write it."""
        if self._encoder_only:
            extra = {k: layout.per_token(v) for k, v in (conditioning or {}).items()}
            hidden: torch.Tensor = self._model.encode_packed_row(row, layout, **extra)
            return hidden
        if conditioning:
            raise ValueError("a packed forward with its head takes no encoder conditioning")
        return self._model.forward_packed_row(row, layout, out=out)

    def _serve(self, bucket: int, cap: Any, extent: Any, flat: torch.Tensor) -> Optional[_Captured]:
        """The capture that serves ``bucket``, taking it if it may; ``None`` to run eagerly."""
        if not self.enabled:
            self.fallback_disabled += 1
            return None
        state = self._captured.get(bucket)
        if state is not None:
            self._captured.move_to_end(bucket)
            return state
        if self._startup:
            self._count_startup_miss(bucket)
            return None
        if bucket in self._failed:
            self.fallback_failed += 1
            return None
        if self._is_over_budget(bucket):
            self.fallback_budget += 1
            return None
        seen = self._seen.get(bucket, 0) + 1
        if seen < self._capture_after:
            self._seen[bucket] = seen
            self.fallback_cold += 1
            return None
        if self._defer:
            # Not a sighting: the bucket captures the first time it is seen
            # with no backlog, however often it was deferred.
            self.fallback_deferred += 1
            return None
        if len(self._captured) >= self._max_captures and not self._evict_one():
            self.fallback_saturated += 1
            if not self._refused:
                self._refused = True
                logger.info(
                    "packed offline graph cache full (%d buckets); further buckets run eager",
                    self._max_captures,
                )
            return None
        self._seen.pop(bucket, None)
        if not self._capturable(int(flat.size(1)), flat.dtype):
            self.fallback_failed += 1
            return None
        state = self._capture(bucket, cap, extent, flat)
        if state is None:
            if self._is_over_budget(bucket):
                self.fallback_budget += 1
            elif self.enabled:
                self.fallback_failed += 1
            else:
                self.fallback_disabled += 1
            return None
        self._captured[bucket] = state
        return state

    def _count_startup_miss(self, bucket: int) -> None:
        reason = self._not_captured.get(bucket)
        if reason == "budget":
            self.fallback_budget += 1
        elif reason == "failed" or bucket in self._failed:
            self.fallback_failed += 1
        elif reason == "saturated":
            self.fallback_saturated += 1
        elif reason == "disabled":
            self.fallback_disabled += 1
        else:
            self.fallback_unplanned += 1

    def _fill(
        self,
        row: torch.Tensor,
        words: torch.Tensor,
        cap: Any,
        extent: Any,
        flat: Optional[torch.Tensor],
    ) -> Any:
        """Write the batch's input row and layout into a capture's static views.

        ``flat`` is the batch's features, ``(B * T_in, F)``, and ``extent`` its
        packed shape; ``flat=None`` with an empty extent writes a zero row and
        an all-padding layout, which is what a capture taken before any batch
        has arrived records.
        """
        layout = self._encoder.packed_layout(extent, self._device, cap, into=words)
        if flat is None:
            row.zero_()
        else:
            torch.index_select(flat, 0, layout.input_index, out=row[0])
        return layout

    # ------------------------------------------------------------------
    # Capture
    # ------------------------------------------------------------------

    def _empty_extent(self) -> Any:
        return self._encoder.packed_extent([], 1)

    @torch.no_grad()
    def _capturable(self, feat_dim: int, dtype: torch.dtype) -> bool:
        """Is the packed forward capturable at all?  Answered once, at the smallest bucket.

        In a pool of its own, after an eager warm-up -- which builds what the
        forward caches on first use (the rel-pos fold tables, a causal
        convolution's left context) and must not build under capture.
        """
        if self._probed is not None:
            return self._probed
        bucket = self._buckets[0]
        cap = self.capacity(bucket)
        words = torch.empty(cap.layout_words, dtype=torch.int64, device=self._device)
        layout = self._encoder.packed_layout(self._empty_extent(), self._device, cap, into=words)
        row = torch.zeros(1, cap.input_frames, feat_dim, dtype=dtype, device=self._device)
        try:
            self._forward(row, layout)
        except Exception as exc:
            # It does not even run eagerly: not a capture verdict, so leave the
            # cache on and let the eager path raise where the caller sees it.
            logger.warning("packed forward warm-up failed (%s); not capturing", exc)
            return False
        ok = True
        graph = None
        pool = None
        try:
            torch.cuda.synchronize(self._device)
            graph = torch.cuda.CUDAGraph()
            pool = torch.cuda.graph_pool_handle()
            ctx = torch.cuda.graph(graph, pool=pool)  # type: ignore[arg-type]
            with capture_guard(), tvm_ffi.use_torch_stream(ctx):
                self._forward(row, layout)
            torch.cuda.synchronize(self._device)
        except Exception as exc:
            ok = False
            torch.cuda.synchronize(self._device)
            recover_from_failed_capture(self._device, pool)
            self._disabled = True
            logger.warning(
                "the packed offline forward is not capturable (%s); packed graphs are off "
                "for this engine and packed forwards run eager",
                exc,
            )
        finally:
            if graph is not None and ok:
                try:
                    graph.reset()
                except Exception:  # pragma: no cover - teardown must not raise
                    pass
        self._probed = ok
        return ok

    def _io_view(
        self, role: str, shape: Sequence[int], dtype: torch.dtype
    ) -> Tuple[torch.Tensor, Tuple[str, int]]:
        buf = self._buffers.get(role)
        if buf is None:
            buf = self._buffers[role] = _SharedBuffer(self._device)
        numel = math.prod(shape)
        if not buf.fits(numel, dtype):
            buf.grow(numel, dtype)
            assert buf.buf is not None
            self._io_sizes[(role, buf.generation)] = int(buf.buf.nbytes)
            self._refresh_io_bytes()
        return buf.view(shape, dtype), (role, buf.generation)

    def _io_growth(self, role: str, shape: Sequence[int], dtype: torch.dtype) -> int:
        buf = self._buffers.get(role) or _SharedBuffer(self._device)
        numel = math.prod(shape)
        if buf.fits(numel, dtype):
            return 0
        return buf.grown_numel(numel, dtype) * dtype.itemsize

    def _refresh_io_bytes(self) -> None:
        live = {k for state in self._captured.values() for k in state.io_keys}
        live.update((role, b.generation) for role, b in self._buffers.items() if b.buf is not None)
        self._io_sizes = {k: v for k, v in self._io_sizes.items() if k in live}
        self.io_bytes = sum(self._io_sizes.values())

    def _capture(
        self,
        bucket: int,
        cap: Any,
        extent: Any,
        flat: Optional[torch.Tensor],
        feat_dim: int = 0,
        dtype: Optional[torch.dtype] = None,
    ) -> Optional[_Captured]:
        """Capture the forward at ``bucket``'s capacity; ``None`` when it was not captured.

        The static views are filled with ``extent``'s batch (``flat`` its
        features), or with all padding when ``flat`` is ``None`` (``feat_dim``
        and ``dtype`` then say what a row is).
        """
        if flat is not None:
            feat_dim, dtype = int(flat.size(1)), flat.dtype
        assert dtype is not None
        row, row_key = self._io_view("row", (1, cap.input_frames, feat_dim), dtype)
        words, words_key = self._io_view("layout", (cap.layout_words,), torch.int64)
        layout = self._fill(row, words, cap, extent, flat)

        oom: Optional[str] = None
        try:
            need, (out_shape, out_dtype) = self._forward_bytes(row, layout)
            if not self._fits(bucket, need, self._io_growth("out", out_shape, out_dtype)):
                return None
            out, out_key = self._io_view("out", out_shape, out_dtype)
            reserved = torch.cuda.memory_reserved(self._device)
            graph = self._record(row, layout, out)
            grown = max(0, int(torch.cuda.memory_reserved(self._device)) - int(reserved))
        except torch.cuda.OutOfMemoryError as exc:
            oom = str(exc)
        except Exception as exc:  # pragma: no cover - capture is best-effort
            self._failed.add(bucket)
            torch.cuda.synchronize(self._device)
            recover_from_failed_capture(self._device, self._pool)
            self._retire_poisoned_pool()
            logger.warning(
                "packed offline graph capture failed at N=%d (%s); this bucket runs eager",
                bucket,
                exc,
            )
            self.capture_failures += 1
            if self.capture_failures >= self._max_capture_failures and not self._captured:
                self._disabled = True
                logger.warning(
                    "packed offline graph capture failed %d times with nothing captured; "
                    "packed graphs are off for this engine",
                    self.capture_failures,
                )
            return None
        if oom is not None:
            self._disable_after_oom(bucket, oom)
            return None

        self.captures += 1
        self.pool_bytes += grown
        logger.info(
            "captured packed offline forward: N=%d (+%.2f GiB; %d buckets live, %.2f GiB pool, "
            "%.2f GiB static I/O)",
            bucket,
            grown / float(1024**3),
            len(self._captured) + 1,
            self.pool_bytes / float(1024**3),
            self.io_bytes / float(1024**3),
        )
        return _Captured(
            graph=graph,
            row=row,
            layout_words=words,
            out=out,
            nbytes=grown,
            io_keys=(row_key, words_key, out_key),
        )

    def _record(self, row: torch.Tensor, layout: Any, out: torch.Tensor) -> "torch.cuda.CUDAGraph":
        """Capture one packed forward into the pool, its log-probs written into ``out``."""
        graph = torch.cuda.CUDAGraph()
        ctx = torch.cuda.graph(graph, pool=self._pool)  # type: ignore[arg-type]
        with capture_guard(), tvm_ffi.use_torch_stream(ctx):
            got = self._forward(row, layout, out=out)
            if got.shape != out.shape or got.dtype != out.dtype:
                raise RuntimeError(
                    f"packed forward returned {tuple(got.shape)} {got.dtype} under capture, "
                    f"{tuple(out.shape)} {out.dtype} in its warm-up"
                )
            if got.data_ptr() != out.data_ptr() or got.stride() != out.stride():
                out.copy_(got)
            del got
        torch.cuda.synchronize(self._device)
        return graph

    def _evict_one(self) -> bool:
        if not self._evict_lru or not self._captured:
            return False
        bucket, state = self._captured.popitem(last=False)
        try:
            state.graph.reset()
        except Exception:  # pragma: no cover - teardown must not raise
            logger.debug("packed graph reset failed during eviction", exc_info=True)
        self.pool_bytes = max(0, self.pool_bytes - int(state.nbytes))
        del state
        self._refresh_io_bytes()
        self._renew_pool()
        self.evictions += 1
        logger.debug("evicted packed offline graph N=%d", bucket)
        return True

    def _disable_after_oom(self, bucket: int, reason: str) -> None:
        """Turn the cache off after a capture ran out of memory, and free its pool."""
        self._disabled = True
        recover_from_failed_capture(self._device, self._pool)
        self._pool = None
        held_gib = self.pool_bytes / float(1024**3)
        released = self._release_captures()
        gc.collect()
        torch.cuda.empty_cache()
        logger.warning(
            "packed offline graph capture ran out of memory at N=%d (%s); packed graphs are "
            "off for this engine, packed forwards run eager at their capacity, and the %d "
            "bucket(s) already captured (%.2f GiB) are released",
            bucket,
            reason,
            released,
            held_gib,
        )

    # ------------------------------------------------------------------
    # Memory bound
    # ------------------------------------------------------------------

    def _forward_bytes(
        self, row: torch.Tensor, layout: Any
    ) -> Tuple[int, Tuple[Tuple[int, ...], torch.dtype]]:
        """Run the forward once eagerly from an emptied cache; the bytes it took, and
        its output's shape and dtype (see ``GraphedOfflineForward._forward_bytes``)."""
        torch.cuda.synchronize(self._device)
        torch.cuda.empty_cache()
        before = int(torch.cuda.memory_reserved(self._device))
        out = self._forward(row, layout)
        torch.cuda.synchronize(self._device)
        need = max(0, int(torch.cuda.memory_reserved(self._device)) - before)
        return need, (tuple(out.shape), out.dtype)

    def _fits(self, bucket: int, need: int, io_growth: int = 0) -> bool:
        """Keep a capture only if the eager forwards keep room to run."""
        self._largest_forward_bytes = max(self._largest_forward_bytes, int(need))
        reserve = max(
            MIN_ACTIVATION_RESERVE_BYTES,
            int(self._eager_reserve_factor * self._largest_forward_bytes),
        )
        reserve += self._keep_free_bytes
        free, _ = read_device_memory(self._device)
        need += int(io_growth)
        if free - need >= reserve:
            return True
        self._over_budget.append((bucket, time.monotonic()))
        log = logger.debug if self._logged_budget else logger.info
        self._logged_budget = True
        gib = float(1024**3)
        log(
            "packed offline graph at N=%d would add %.2f GiB to a %.2f GiB pool and leave "
            "%.2f GiB free, below the %.2f GiB reserved for eager forwards; it and every "
            "larger bucket run eager",
            bucket,
            need / gib,
            self.pool_bytes / gib,
            (free - need) / gib,
            reserve / gib,
        )
        return False

    def _is_over_budget(self, bucket: int) -> bool:
        """Whether a bucket at most this large was refused for memory, recently."""
        if not self._over_budget:
            return False
        now = time.monotonic()
        live = [r for r in self._over_budget if now - r[1] < BUDGET_RETRY_S]
        if len(live) != len(self._over_budget):
            self._over_budget = live
        return any(bucket >= n for n, _ in live)

    # ------------------------------------------------------------------
    # Pre-warm
    # ------------------------------------------------------------------

    @torch.no_grad()
    def prewarm(
        self,
        feat_dim: int,
        dtype: torch.dtype,
        up_to: Optional[int] = None,
        keep_free_bytes: int = 0,
    ) -> int:
        """Capture every bucket up to ``up_to`` tokens (all of them by default); the count.

        The largest first: it sizes the pool and the shared buffers once, and
        every smaller capture reuses them; when memory runs out, it is the
        largest buckets -- the forwards a graph gains least on -- that run
        eager.  In startup mode this is the only place the cache captures, and
        a bucket it does not capture is recorded with its reason, which
        :meth:`run` counts each miss under.  ``keep_free_bytes`` is left free on
        top of the eager reserve.
        """
        if not self.enabled:
            return 0
        t_start = time.perf_counter()
        top = self._buckets[-1] if up_to is None else self.token_bucket(int(up_to))
        top = self._buckets[-1] if top is None else top
        keys = [n for n in reversed(self._buckets) if n <= top]
        self._keep_free_bytes = max(0, int(keep_free_bytes))
        taken = 0
        try:
            if keys:
                self._capturable(int(feat_dim), dtype)
            for bucket in keys:
                if bucket in self._captured:
                    continue
                if not self.enabled:
                    self._not_captured[bucket] = "disabled"
                    continue
                if bucket in self._failed:
                    self._not_captured[bucket] = "failed"
                    continue
                if self._is_over_budget(bucket):
                    self._not_captured[bucket] = "budget"
                    continue
                if len(self._captured) >= self._max_captures:
                    self._not_captured[bucket] = "saturated"
                    continue
                state = self._capture(
                    bucket,
                    self.capacity(bucket),
                    self._empty_extent(),
                    None,
                    feat_dim=int(feat_dim),
                    dtype=dtype,
                )
                if state is None:
                    if not self.enabled:
                        self._not_captured[bucket] = "disabled"
                    elif self._is_over_budget(bucket):
                        self._not_captured[bucket] = "budget"
                    else:
                        self._not_captured[bucket] = "failed"
                    continue
                self._not_captured.pop(bucket, None)
                self._captured[bucket] = state
                taken += 1
        finally:
            self._keep_free_bytes = 0
        elapsed = time.perf_counter() - t_start
        self.planned += len(keys)
        self.startup_capture_s += elapsed
        self._log_plan(keys, taken, elapsed)
        return taken

    def _log_plan(self, keys: Sequence[int], taken: int, elapsed: float) -> None:
        if not keys:
            return
        summary = (
            f"packed offline graphs ({self.capture_mode}): captured {taken} of {len(keys)} "
            f"token buckets ({min(keys)}-{max(keys)} tokens, {self._max_rows} rows, segments "
            f"to {self._seg_tokens} tokens) in {elapsed:.1f} s; pool "
            f"{self.pool_bytes / float(1024**3):.2f} GiB, static I/O "
            f"{self.io_bytes / float(1024**3):.2f} GiB"
        )
        missing: Dict[str, List[int]] = {}
        for bucket in keys:
            if bucket not in self._captured:
                missing.setdefault(self._not_captured.get(bucket, "failed"), []).append(bucket)
        if not missing:
            logger.info(summary)
            return
        parts = [f"{len(v)} {k} (smallest N={min(v)})" for k, v in sorted(missing.items())]
        after = (
            "run eager at their capacity" if self._startup else "capture on first use if they can"
        )
        logger.warning("%s; not captured, and will %s: %s", summary, after, ", ".join(parts))


__all__ = ["BUCKETS_PER_OCTAVE", "MIN_TOKEN_BUCKET", "PackedOfflineGraphs", "token_buckets"]
