# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""CUDA Graph capture of one autoregressive decoder step.

A decode step is a fixed sequence of small kernels over fixed shapes — the same
launch-bound shape the streaming encoder's graph cache (:mod:`graph_cache`)
exists for, one layer of the engine up.  Replaying it collapses a 28-layer LM's
~200 launches into one.

What makes it capturable at all is **paged** decoder KV.  A graph records the
addresses it reads, so every tensor the step touches has to live at a stable one
across replays; a capacity buffer is allocated per decode group and moves with
every prefill, while a block pool is allocated once for the process and never
moves.  Everything that *does* change per step — the tokens, each row's length
and left-pad, the block table — is small, and is copied into pre-allocated
buffers the graph was captured reading.

Shape key
---------
``(rows, block-table width bucket, cross block-table width bucket)``.  Rows are
exact: a decoder step is weight-read bound so padding a batch up to a bucket
would cost nearly a full step, and the reachable row counts are bounded by
``max_decode_slots`` anyway.  The width is bucketed because it grows by one page
every ``block_size`` tokens and would otherwise key a capture per page; the real
table is copied into the bucket's buffer and the surplus columns point at page 0,
which the kernel loads and then gives zero softmax weight — every column past
``cache_seqlens`` is masked, and a pool page is finite, which is the one thing
masked columns must be.  The third member is ``0`` for a decoder-only LM.

How many shapes, and what one costs
-----------------------------------
A server can reach ``max_decode_slots`` row counts times the width buckets its
prompts and transcripts span: Qwen2-Audio-7B at 64 slots was measured at 197
shapes after 2,000 requests, every row count among them, seven buckets wide.
The cache has to hold the ones in use, because a shape it does not hold steps
eager at about twice a replay's cost — at 64 shapes it was full inside the
first minute, and from then on 9-55 % of the steps ran eager for the life of
the process.

So a captured shape has to be cheap, and what made it expensive was its output:
each kept its own ``(rows, V)`` logits, 0.30 MiB a row at a 156k vocabulary,
which was all of the tensor memory a shape held.  The logits are now **one
buffer every shape writes into** (:class:`~oasr.engine.offline_graph._SharedBuffer`,
as the offline forward's captures share theirs): the step's own logits are an
ordinary block of the graph pool, copied into the shared buffer inside the graph
and reused by the next capture.  What a shape still holds is its small static
inputs and the driver's copy of the graph.

At ``max_captures`` a new shape takes the place of the least recently replayed
one (:meth:`DecoderStepGraphCache._earned`), but only once it has been asked for
:data:`REPLACE_AFTER_MISSES` times while that one sat unused.  Until then it
steps eager.  Replacing on the first miss would make a cache smaller than the
set of live shapes capture on every step, and a capture costs several eager
steps.

The cross-attention side cache
------------------------------
An AED also reads the encoder output's K/V every step.  Dense, that is a
per-group tensor — allocated per prefill, far too large to copy into a static
buffer per step — and a state carrying one is refused (:meth:`capturable`).
Paged (``state["cross"]``, a fixed-extent region of the *same* pool), it is only
a block table and a key-length vector, copied into static buffers like the
self-attention's, so the step captures whole.

What is *not* captured
----------------------
* **Prefill, by the step cache.** Its shapes follow the prompt, so it would key
  a capture per prompt length, and it runs once per batch against a step's many.
  A decoder that splits its prompt forward off (``supports_prefill_graphs``) has
  that half replayed by :class:`DecoderPrefillGraphCache`.
* **Any state with a component outside the pool** (a dense ``cross_k`` list).
  Declared by :attr:`~oasr.models.decoders.base.BaseDecoder.supports_step_graphs`
  and checked per state rather than discovered — a decoder that quietly
  captured a stale pointer would return a plausible transcript of the previous
  batch's audio.
* **Beam search**, which does not page its KV in the first place.

Correctness notes
-----------------
* Page mapping is host work and cannot be inside the graph, so :meth:`step`
  calls ``kv.reserve(1)`` first — the page a row is about to cross into must
  exist before the recorded write lands.
* The graph writes its logits into a buffer **every shape of the cache
  shares**, live only until the next replay of any of them.  :meth:`step`
  clones, because a tick steps several decode groups and the caller keeps
  ``last_logits`` across ticks (the same aliasing rule the encoder cache
  documents).  Replays run one at a time on one stream, so the clone is queued
  ahead of whatever overwrites the buffer next.
* The captured path and the eager path must pick the same kernels, per the
  repo's rule against branching dispatch on capture state.  Nothing here
  branches: the routing in :class:`oasr.layers.Attention` is a function of
  shapes and dtypes, which are identical by construction.
"""

from __future__ import annotations

import logging
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, TypeVar, cast

import torch
import tvm_ffi

from oasr.cache import PagedDecoderKv
from oasr.utils.capture_guard import capture_guard

from .capture_recovery import recover_from_failed_capture
from .offline_graph import _SharedBuffer

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_MAX_CAPTURES",
    "REPLACE_AFTER_MISSES",
    "DecoderLoopGraphCache",
    "DecoderPrefillGraphCache",
    "DecoderStepGraphCache",
]

#: Shapes a cache keeps unless told otherwise.  A server can reach its decode
#: slots times the block-table width buckets its rows span (448 for Qwen2-Audio-7B
#: at 64 slots and seven buckets, 197 of them met in 2,000 requests), and a shape
#: the cache does not hold steps eager.
DEFAULT_MAX_CAPTURES = 1024

#: Times a shape must be asked for, while the least recently replayed capture
#: sits unused, before it takes that capture's place in a full cache.  Just past
#: the break-even: a capture costs four to six times what a replay saves over an
#: eager step (Qwen2-Audio-7B: 41 ms to capture at the median and 59 ms at the
#: 90th percentile, 16-23 ms eager, 7-11 ms replayed).  Lower is not safer.  On
#: recorded shape sequences priced at those costs, 6 to 16 came out alike, 4
#: replaced twice as many shapes for the same share of replayed steps, and 1
#: (plain LRU) doubled the decode time of a 64-client sequence against a cache
#: that never replaces.
REPLACE_AFTER_MISSES = 8

#: Shapes a full cache keeps a count for at once: well above what a server
#: reaches, so the counts are bounded without one being dropped in practice.
_TRACKED_MISSES = 4096

_T = TypeVar("_T")


class _GraphKv(PagedDecoderKv):
    """A paged KV view whose row vectors are the graph's static buffers.

    Two overrides, both saying "the host half already happened": page mapping is
    done by :meth:`DecoderStepGraphCache.step` before the replay, and the row
    advance by the caller after it.  Without them the captured ``step`` would try
    to allocate pages during capture and would rebind ``lens`` away from the
    buffer the graph reads.
    """

    def __init__(
        self,
        manager: Any,
        lens: torch.Tensor,
        starts: Optional[torch.Tensor],
        table: torch.Tensor,
        lens_host: List[int],
    ) -> None:
        super().__init__(manager, [], lens, list(lens_host), starts)
        self._table = table

    def block_table(self) -> torch.Tensor:
        return self._table  # type: ignore[return-value]

    def _grow_to(self, target) -> None:  # noqa: ANN001 - matches the base signature
        del target

    def commit(self, t_new: int) -> None:
        del t_new
        self._widx = None

    def free(self) -> None:
        return  # owns no slots; the real state does

    def __del__(self) -> None:
        return


@dataclass
class _Captured:
    """One captured graph plus the buffers it was captured reading/writing."""

    graph: "torch.cuda.CUDAGraph"
    tokens: torch.Tensor
    lens: torch.Tensor
    table: torch.Tensor
    logits: torch.Tensor
    starts: Optional[torch.Tensor] = None
    #: The cross-attention side cache's key lengths and block table, when the
    #: decoder pages one (an AED); ``None`` for a decoder-only LM.
    cross_lens: Optional[torch.Tensor] = None
    cross_table: Optional[torch.Tensor] = None
    #: What each buffer was last filled from, as ``(tensor, _version)``.  The
    #: tables are rebuilt only when a page is added (``block_table`` memoises
    #: them) and the cross side not at all within a group, so most steps refilled
    #: them with what they already held: two to six launches a step for nothing.
    filled: Dict[str, Tuple[torch.Tensor, int]] = field(default_factory=dict)
    #: The cache's lookup count when this capture last replayed.
    used: int = 0


def _refill(captured: Any, name: str, dst: torch.Tensor, src: torch.Tensor, fill) -> None:
    """``fill(dst, src)`` unless ``dst`` already holds this ``src`` unchanged.

    The source is held by reference, so its identity cannot be reused by a later
    tensor, and its ``_version`` catches an in-place write.
    """
    seen = captured.filled.get(name)
    if seen is not None and seen[0] is src and seen[1] == src._version:
        return
    fill(dst, src)
    captured.filled[name] = (src, src._version)


def _copy(dst: torch.Tensor, src: torch.Tensor) -> None:
    dst.copy_(src)


_Key = Tuple[int, int, int]


class DecoderStepGraphCache:
    """Lazily captured decoder steps, keyed by ``(rows, width bucket, cross bucket)``.

    Parameters
    ----------
    decoder :
        The AR decoder surface; must declare ``supports_step_graphs``.
    manager :
        The paged decoder-KV pool the captured step reads.  A state on any other
        pool is not capturable here, because the pool's addresses are what the
        graph baked in.
    width_pages :
        Block-table bucket granularity, in pages.  Larger buckets mean fewer
        captures and more masked columns per step.
    max_captures :
        Shapes kept at once.  A full cache does not stop at the shapes it met
        first: a new shape replaces the least recently replayed one once it has
        been asked for :data:`REPLACE_AFTER_MISSES` times while that one sat
        unused, and steps eager until then (:meth:`_earned`).
    rows_hint :
        The most rows a decode group can hold, when the caller knows it.  The
        shared logits buffer is then allocated once at that width instead of
        doubling its way there.

    Capture is best-effort and each attempt costs a warm-up forward, so a failure
    is remembered rather than retried: a shape that raised is never attempted
    again, and an *out-of-memory* stops capture for the whole cache, because that
    is a fact about the process rather than about the shape.  A cache that is off
    never replays, so it also hands back the graphs it already held.

    Every step the cache does not serve is counted under one cause
    (:meth:`stats`), so a cache that has stopped serving shows up as fallbacks
    rather than as a slowdown nobody can attribute.
    """

    #: What one capture is, for the log.
    _what = "decoder-step"

    def __init__(
        self,
        decoder: Any,
        manager: Any,
        *,
        width_pages: int = 8,
        max_captures: int = DEFAULT_MAX_CAPTURES,
        pool: Any = None,
        rows_hint: int = 0,
    ) -> None:
        self._decoder = decoder
        self._mgr = manager
        self._width_pages = max(1, int(width_pages))
        self._max_captures = int(max_captures)
        self._rows_hint = max(0, int(rows_hint))
        self._pool: Optional[Tuple[int, int]] = (
            pool if pool is not None else torch.cuda.graph_pool_handle()
        )
        #: Least recently replayed first.
        self._captured: "OrderedDict[_Key, _Captured]" = OrderedDict()
        self._refused = False
        #: The logits buffer every capture of this cache views, allocated with
        #: the first of them.
        self._logits: Optional[_SharedBuffer] = None
        #: Lookups so far: the clock ``used`` and ``_misses`` are read against.
        self._clock = 0
        #: ``key -> (misses, since)`` for shapes a full cache turned away: how
        #: often each was asked for, counted from lookup ``since``.
        self._misses: Dict[Any, Tuple[int, int]] = {}
        # Totals for the life of the cache; ``release`` does not zero them.
        self.hits = 0  # steps served by a replay
        self.captures = 0
        self.capture_attempts = 0  # captures tried, whether or not they took
        self.capture_failures = 0
        self.evictions = 0
        self.fallback_uncapturable = 0  # a state the cache cannot read (dense K/V)
        self.fallback_saturated = 0  # the cache was full and the shape had not earned a place
        self.fallback_failed = 0  # the shape's capture raised, now or earlier
        self.fallback_disabled = 0  # a capture ran out of memory; the cache is off
        #: Shapes whose capture failed.  A capture costs a warm-up forward, so
        #: retrying one that already failed would pay that on *every* step of
        #: that shape and still run eager — the slowest possible outcome.
        self._failed: Set[_Key] = set()
        #: Set when a capture ran out of memory.  That is a property of the
        #: process, not of the shape: the next shape is no more likely to fit,
        #: and each attempt burns a forward.  Stop trying and run eager.
        self._disabled = False

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def num_captured(self) -> int:
        return len(self._live())

    def _live(self) -> "OrderedDict[Any, Any]":
        """This cache's captures, least recently replayed first."""
        return self._captured

    def stats(self) -> Dict[str, float]:
        """Counters for tests, benchmarks and the log.

        ``hits`` are the calls a replay served, and each ``fallback_*`` the calls
        one cause sent back to the eager path.  ``io_bytes`` is what the captures'
        output buffers hold on the device, each buffer counted once.
        """
        return {
            "captured_shapes": float(self.num_captured),
            "captures": float(self.captures),
            "capture_failures": float(self.capture_failures),
            "hits": float(self.hits),
            "evictions": float(self.evictions),
            "fallback_uncapturable": float(self.fallback_uncapturable),
            "fallback_saturated": float(self.fallback_saturated),
            "fallback_failed": float(self.fallback_failed),
            "fallback_disabled": float(self.fallback_disabled),
            "io_bytes": float(self._io_bytes()),
        }

    def _io_bytes(self) -> int:
        """Device bytes behind the captures' output buffers, each storage once."""
        storages: Dict[int, int] = {}
        outputs = [getattr(c, "logits", getattr(c, "hidden", None)) for c in self._live().values()]
        if self._logits is not None:
            outputs.append(self._logits.buf)
        for out in outputs:
            if out is not None:
                storage = out.untyped_storage()
                storages[storage.data_ptr()] = int(storage.nbytes())
        return sum(storages.values())

    def capturable(self, state: Any) -> bool:
        """Whether this decode state's storage is one a captured step can read.

        ``state`` is the decoder's state dict (a bare :class:`PagedDecoderKv` is
        accepted as ``{"kv": it}``).  Every component a step reads must be paged
        on this cache's pool — the self-attention KV and, for an AED, the
        cross-attention side cache; anything else in the state holds per-group
        addresses a graph would bake in.
        """
        return self._parts(state) is not None

    def _parts(self, state: Any) -> Optional[Tuple[PagedDecoderKv, Optional[PagedDecoderKv]]]:
        """``(kv, cross)`` for a capturable state, else ``None``."""
        if not bool(getattr(self._decoder, "supports_step_graphs", False)):
            return None
        if isinstance(state, PagedDecoderKv):
            state = {"kv": state}
        if not isinstance(state, dict) or set(state) - {"kv", "cross"}:
            return None
        kv, cross = state.get("kv"), state.get("cross")
        for part in (kv, cross):
            if part is None:
                continue
            if not isinstance(part, PagedDecoderKv) or part.manager is not self._mgr:
                return None
            if part.consumed:
                return None
        if kv is None:
            return None
        return kv, cross

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self, tokens: torch.Tensor, state: Any) -> Optional[torch.Tensor]:
        """One decoder step through a captured graph.

        Returns the ``(B, V)`` logits, or ``None`` when this state or shape is
        not capturable and the caller should step eagerly.  On return the
        self-attention KV has **not** advanced — the caller commits, the same as
        it would after an eager step.  ``state`` is the decoder's state dict, or
        a bare self-attention :class:`PagedDecoderKv`.
        """
        parts = self._readable(state)
        if parts is None:
            return None
        kv, cross = parts
        kv.reserve(1)  # host-side page mapping; the graph runs no Python
        table = kv.block_table()
        cross_table = cross.block_table() if cross is not None else None
        key = (
            kv.batch,
            self._bucket(table.size(1)),
            0 if cross_table is None else self._bucket(cross_table.size(1)),
        )
        captured = self._obtain(
            self._captured, self._failed, key, lambda: self._capture(key, tokens, kv, cross)
        )
        if captured is None:
            return None

        captured.tokens.copy_(tokens)
        captured.lens.copy_(kv.lens)
        if captured.starts is not None and kv.starts is not None:
            captured.starts.copy_(kv.starts)
        _refill(captured, "table", captured.table, table, self._fill_table)
        if cross is not None and cross_table is not None:
            assert captured.cross_lens is not None and captured.cross_table is not None
            _refill(captured, "cross_lens", captured.cross_lens, cross.lens, _copy)
            _refill(captured, "cross_table", captured.cross_table, cross_table, self._fill_table)
        captured.graph.replay()
        self.hits += 1
        # Every shape writes this buffer: it is live only until the next replay.
        return captured.logits.clone()

    # ------------------------------------------------------------------
    # Which shapes are held
    # ------------------------------------------------------------------

    def _readable(self, state: Any) -> Optional[Tuple[PagedDecoderKv, Optional[PagedDecoderKv]]]:
        """:meth:`_parts`, with a call this cache will not serve counted by cause."""
        if self._disabled:
            self.fallback_disabled += 1
            return None
        parts = self._parts(state)
        if parts is None:
            self.fallback_uncapturable += 1
        return parts

    def _obtain(
        self,
        live: "OrderedDict[Any, _T]",
        failed: Set[Any],
        key: Any,
        capture: Callable[[], Optional[_T]],
    ) -> Optional[_T]:
        """The capture to replay for ``key``, taken now if it must be; ``None`` to run eager."""
        self._clock += 1
        captured = live.get(key)
        if captured is not None:
            live.move_to_end(key)
        else:
            if key in failed:
                self.fallback_failed += 1
                return None
            if len(live) >= self._max_captures:
                if not self._earned(live, key):
                    self.fallback_saturated += 1
                    if not self._refused:
                        self._refused = True
                        logger.info(
                            "%s graph cache full (%d shapes); a new shape runs eager until "
                            "it has been asked for %d times while the least recently "
                            "replayed one sat unused, then takes its place",
                            self._what,
                            self._max_captures,
                            REPLACE_AFTER_MISSES,
                        )
                    return None
                self._evict(live)
            self.capture_attempts += 1
            captured = capture()
            if captured is None:
                # Counted by cause where the capture gave up.
                return None
            live[key] = captured
            self.captures += 1
        cast(Any, captured).used = self._clock
        return captured

    def _earned(self, live: "OrderedDict[Any, Any]", key: Any) -> bool:
        """Whether ``key`` has earned the place of the least recently replayed capture.

        It has once it was asked for :data:`REPLACE_AFTER_MISSES` times and that
        capture did not replay in between: in that stretch the new shape was the
        more useful of the two, by more steps than a capture costs.  The count
        starts again once every capture has replayed since it began, which is
        when the least recently replayed one has.

        That is what keeps a cache smaller than the set of live shapes from
        thrashing.  When more shapes take turns than the cache holds, each
        capture replays between two misses of any other shape, so no count gets
        past one and the cache keeps what it has -- as a cache that only refuses
        does.  Replacing on the first miss instead captures on every one of
        those steps, at several times an eager step's cost; and counting the
        asks without regard to the captures' use replaces shapes that are in
        use with ones no more useful (on a recorded 64-client sequence and a
        cache of 16 shapes, 12 % more decode time than never replacing, where
        this rule saved 5 %).
        """
        if not live:
            return False
        coldest = next(iter(live.values()))
        count, since = self._misses.get(key, (0, self._clock))
        if since <= coldest.used:
            count, since = 0, self._clock
        count += 1
        if count < REPLACE_AFTER_MISSES:
            if key not in self._misses and len(self._misses) >= _TRACKED_MISSES:
                # Mostly counts for shapes that stopped coming.  Starting them
                # all again only delays a replacement by a few eager steps.
                self._misses.clear()
            self._misses[key] = (count, since)
            return False
        self._misses.pop(key, None)
        return True

    def _evict(self, live: "OrderedDict[Any, Any]") -> None:
        """Release the least recently replayed capture of ``live``.

        ``CUDAGraph.reset`` frees the driver's copy of the graph; the blocks the
        capture used in the shared pool were handed back when it ended, and the
        next capture reuses them.
        """
        key, state = live.popitem(last=False)
        try:
            # Its last replay may still be running, and nothing says a graph may
            # be destroyed under its own launch.
            if state.lens.is_cuda:
                torch.cuda.synchronize(state.lens.device)
            state.graph.reset()
        except Exception:  # pragma: no cover - eviction must not raise
            logger.debug("%s graph reset failed during eviction", self._what, exc_info=True)
        self.evictions += 1
        logger.debug("evicted %s graph %s", self._what, key)

    def _logits_view(self, shape: Sequence[int], dtype: torch.dtype, device: Any) -> torch.Tensor:
        """A view of the logits buffer every capture of this cache shares.

        ``shape`` is ``(rows, ..., V)``.  The first view sizes the buffer for
        ``rows_hint`` rows when the caller gave one; a wider shape than the
        buffer holds starts a new generation of at least twice the size, which
        the captures viewing the old one keep alive until they are evicted.
        """
        if self._logits is None:
            self._logits = _SharedBuffer(torch.device(device))
        numel = math.prod(shape)
        if not self._logits.fits(numel, dtype):
            rows = max(1, int(shape[0]))
            self._logits.grow(numel, dtype, hint=numel // rows * self._rows_hint)
        return self._logits.view(shape, dtype)

    def _disable_after_oom(self, device: Any) -> None:
        """Turn the cache off after a capture ran out of memory, and free its graphs.

        Capture OOM is a fact about the process, not about the shape: the next
        shape is no more likely to fit, and each attempt burns a forward.  And a
        cache that is off never replays, so the graphs it holds would only take
        memory from the eager steps that now serve every shape.
        """
        self._disabled = True
        self.fallback_disabled += 1
        recover_from_failed_capture(device, self._pool)
        self._pool = None
        try:
            torch.cuda.synchronize(device)  # a replay may still be running
        except Exception:  # pragma: no cover - the release below is best-effort
            logger.debug("synchronize failed after a capture OOM", exc_info=True)
        self.release()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Capture
    # ------------------------------------------------------------------

    def _bucket(self, width: int) -> int:
        return -(-max(1, width) // self._width_pages) * self._width_pages

    @staticmethod
    def _fill_table(dst: torch.Tensor, src: torch.Tensor) -> None:
        """Copy the live table in and point the surplus columns at page 0.

        Those columns sit past every row's ``cache_seqlens``, so the kernel loads
        them and then gives them zero softmax weight; page 0 is a real pool page
        and therefore finite, which is what stops a masked column poisoning the
        row through ``P @ V``.
        """
        dst.zero_()
        dst[:, : src.size(1)].copy_(src)

    def release(self) -> None:
        """Return the graph pool's VRAM.  Idempotent.

        ``CUDAGraph.reset()`` is the only thing that frees a capture's private
        memory pool; dropping the object and calling ``empty_cache()`` leaves it
        held for the life of the process.  See
        :meth:`oasr.engine.offline_graph.GraphedOfflineForward.release`.
        """
        for state in self._captured.values():
            try:
                state.graph.reset()
            except Exception:  # pragma: no cover - teardown must not raise
                pass
        self._captured.clear()
        self._failed.clear()
        self._misses.clear()
        # The captures' views are gone with them; this drops the buffer itself.
        self._logits = None

    def _record(self, body: Callable[[], Any]) -> "torch.cuda.CUDAGraph":
        """Capture ``body`` into this cache's pool.

        Its own frame, so that when the capture raises, the graph and its
        context are referenced only by the traceback and die with it.
        """
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad():
            # torch types the pool handle as an opaque ``_POOL_HANDLE``; the
            # engine passes the ``(int, int)`` tuple it actually is.
            ctx = torch.cuda.graph(graph, pool=self._pool)  # type: ignore[arg-type]
            # ``tvm_ffi.use_torch_stream`` is what gets a TVM-FFI kernel launch
            # recorded into the graph instead of escaping to the default stream.
            with capture_guard(), tvm_ffi.use_torch_stream(ctx):
                body()
        return graph

    def _capture(
        self,
        key: _Key,
        tokens: torch.Tensor,
        kv: PagedDecoderKv,
        cross: Optional[PagedDecoderKv] = None,
    ) -> Optional[_Captured]:
        rows, width, cross_width = key
        device = kv.lens.device
        tokens_buf = torch.empty_like(tokens)
        tokens_buf.copy_(tokens)
        lens_buf = torch.empty(rows, dtype=torch.int32, device=device)
        lens_buf.copy_(kv.lens)
        starts_buf: Optional[torch.Tensor] = None
        if kv.starts is not None:
            starts_buf = torch.empty(rows, dtype=torch.int32, device=device)
            starts_buf.copy_(kv.starts)
        table_buf = torch.zeros(rows, width, dtype=torch.int32, device=device)
        self._fill_table(table_buf, kv.block_table())

        graph_state: Dict[str, Any] = {
            "kv": _GraphKv(self._mgr, lens_buf, starts_buf, table_buf, kv.lens_host)
        }
        cross_lens_buf: Optional[torch.Tensor] = None
        cross_table_buf: Optional[torch.Tensor] = None
        if cross is not None:
            # The side cache is only read by a step, so its twin needs nothing
            # but the two vectors the paged read takes, at static addresses.
            cross_lens_buf = torch.empty(rows, dtype=torch.int32, device=device)
            cross_lens_buf.copy_(cross.lens)
            cross_table_buf = torch.zeros(rows, cross_width, dtype=torch.int32, device=device)
            self._fill_table(cross_table_buf, cross.block_table())
            graph_state["cross"] = _GraphKv(
                self._mgr, cross_lens_buf, None, cross_table_buf, cross.lens_host
            )

        def _run() -> torch.Tensor:
            logits, _ = self._decoder.step(tokens_buf, graph_state)
            return cast(torch.Tensor, logits)

        oom: Optional[str] = None
        try:
            # Warm up before capture so libraries allocate workspaces. The first
            # replay overwrites the temporary next-position KV writes.
            with torch.no_grad():
                warm = _run()
            torch.cuda.synchronize(device)
            # The warm-up says what the step returns; the graph writes it into a
            # view of the buffer every shape shares, allocated outside the pool.
            logits_buf = self._logits_view(tuple(warm.shape), warm.dtype, device)
            del warm

            def _write() -> None:
                got = _run()
                # ``copy_`` broadcasts and casts without a word, so a step whose
                # output differs from its warm-up's must fail here, not replay.
                if got.shape != logits_buf.shape or got.dtype != logits_buf.dtype:
                    raise RuntimeError(
                        f"decoder step returned {tuple(got.shape)} {got.dtype} under "
                        f"capture, {tuple(logits_buf.shape)} {logits_buf.dtype} in its warm-up"
                    )
                # The step's own logits are a pool block the next capture
                # reuses.  Kept as each shape's output they were all of the
                # tensor memory a shape held: 1.5 GiB over Qwen2-Audio's 197.
                logits_buf.copy_(got)

            graph = self._record(_write)
        except torch.cuda.OutOfMemoryError as exc:
            # Kept as text only: the traceback holds the failed graph and every
            # tensor the capture allocated.
            oom = str(exc)
        except Exception as exc:  # pragma: no cover - capture is best-effort
            self._failed.add(key)
            self.capture_failures += 1
            self.fallback_failed += 1
            recover_from_failed_capture(device, self._pool)
            self._pool = torch.cuda.graph_pool_handle()
            logger.warning(
                "decoder-step graph capture failed for rows=%d width=%d (%s); "
                "this shape runs eager",
                rows,
                width,
                exc,
            )
            return None
        if oom is not None:
            # Treat capture OOM as process-wide and stop retrying costly warmups.
            held = len(self._captured)
            self._disable_after_oom(device)
            logger.warning(
                "decoder-step graph capture ran out of memory at rows=%d width=%d "
                "(%s); step graphs are off for this engine, steps run eager, and the "
                "%d shape(s) already captured are released",
                rows,
                width,
                oom,
                held,
            )
            return None
        logger.info(
            "captured decoder step: rows=%d block-table width=%d cross width=%d",
            rows,
            width,
            cross_width,
        )
        return _Captured(
            graph=graph,
            tokens=tokens_buf,
            lens=lens_buf,
            table=table_buf,
            logits=logits_buf,
            starts=starts_buf,
            cross_lens=cross_lens_buf,
            cross_table=cross_table_buf,
        )


# ---------------------------------------------------------------------------
# Several greedy steps per replay
# ---------------------------------------------------------------------------


class _LoopGraphKv(_GraphKv):
    """A :class:`_GraphKv` whose commit advances the static lengths in place.

    A single captured step leaves the advance to the host, after the replay. A
    loop chains steps inside one graph, so each step's commit has to move the
    lengths the next step reads, and in place, because the graph reads the
    buffer's address.  Both decoders commit at the end of their forward.
    """

    def commit(self, t_new: int) -> None:
        self.lens.add_(t_new)
        self._widx = None


@dataclass
class _Loop:
    """One captured greedy loop plus the buffers it reads and writes."""

    graph: "torch.cuda.CUDAGraph"
    #: ``(B, V)``: the logits the first selection reads; after a replay, the
    #: logits of the last step, which the next selection reads.  A view of the
    #: buffer every loop of the cache shares.
    logits: torch.Tensor
    #: ``(B,)`` bool: rows choosing their first token, which some families
    #: filter differently (Whisper's ``begin_suppress_tokens``).
    fresh: torch.Tensor
    #: ``(B, steps)`` int64: the token each step chose, row by row.
    tokens: torch.Tensor
    lens: torch.Tensor
    table: torch.Tensor
    starts: Optional[torch.Tensor] = None
    cross_lens: Optional[torch.Tensor] = None
    cross_table: Optional[torch.Tensor] = None
    filled: Dict[str, Tuple[torch.Tensor, int]] = field(default_factory=dict)
    used: int = 0


#: ``(logits (B, V), fresh (B,) bool or None) -> filtered logits``, out of place
#: and in the logits' dtype.  ``fresh`` is ``None`` past a loop's first step,
#: where no row is fresh.
LogitsFilter = Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor]

_LoopKey = Tuple[int, int, int, int]


class DecoderLoopGraphCache(DecoderStepGraphCache):
    """Greedy decoding with the selection on the device, several steps per replay.

    A captured step (:class:`DecoderStepGraphCache`) still leaves the host a
    round trip per token: filter the logits, ``argmax``, read the token back,
    decide which rows finished, copy the next step's inputs in.  Profiled on
    Whisper-tiny at ``B=64`` the GPU then waited on the host for about two
    thirds of every step.  Here one replay runs ``steps`` iterations of *filter,
    argmax, record the token, step the decoder*, feeding each token back on the
    device, so the host does its share once per ``steps`` tokens.

    A row that emits EOS inside a loop keeps stepping to the loop's end.  Its
    later tokens are discarded and its extra K/V lands in pages it owns, freed
    when the strategy drops the row.  The strategy keeps every row inside its
    position budget by never asking for more steps than the row with the least
    room left has: the generation cap is a step count, known before the replay.

    Keyed ``(rows, width bucket, cross width bucket, steps)``.  The pages for all
    ``steps`` are mapped before the replay, so the block table is fixed for its
    duration.  On return the self-attention KV has **not** advanced on the host:
    the caller commits ``steps``, as it commits one after a single step.

    A loop both reads and writes ``(rows, V)`` logits, and every key views the
    same buffer for them, as the single steps do: the caller's logits are copied
    in before each replay and the last step's copied out by the caller after it.
    The step count is a key, but a loop runs fewer than the configured steps only
    for a row within that many tokens of its cap, so the keys in use are about
    those of the single steps and ``max_captures`` means the same here.
    """

    _what = "decoder loop"

    def __init__(
        self,
        decoder: Any,
        manager: Any,
        *,
        logits_filter: LogitsFilter,
        width_pages: int = 8,
        max_captures: int = DEFAULT_MAX_CAPTURES,
        pool: Any = None,
        rows_hint: int = 0,
    ) -> None:
        super().__init__(
            decoder,
            manager,
            width_pages=width_pages,
            max_captures=max_captures,
            pool=pool,
            rows_hint=rows_hint,
        )
        self._filter = logits_filter
        self._loops: "OrderedDict[_LoopKey, _Loop]" = OrderedDict()
        self._loop_failed: Set[_LoopKey] = set()

    def _live(self) -> "OrderedDict[Any, Any]":
        return self._loops

    def loop(
        self,
        state: Any,
        logits: torch.Tensor,
        fresh: torch.Tensor,
        steps: int,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Run ``steps`` greedy steps from ``logits``; ``(tokens, logits)`` or ``None``.

        ``tokens`` is ``(B, steps)`` and ``logits`` the last step's ``(B, V)``.
        Both are replay buffers: the tokens are valid until the next replay of
        this key, and the logits, which every key shares, until the next replay
        of any.  Read the tokens and clone the logits before that.  ``None``
        when the state or the shape is not capturable, and the caller steps
        eagerly.
        """
        parts = self._readable(state)
        if parts is None:
            return None
        kv, cross = parts
        kv.reserve(steps)  # every page the loop writes, mapped before it runs
        table = kv.block_table()
        cross_table = cross.block_table() if cross is not None else None
        key = (
            kv.batch,
            self._bucket(table.size(1)),
            0 if cross_table is None else self._bucket(cross_table.size(1)),
            int(steps),
        )
        captured = self._obtain(
            self._loops,
            self._loop_failed,
            key,
            lambda: self._capture_loop(key, logits, fresh, kv, cross),
        )
        if captured is None:
            return None

        captured.logits.copy_(logits)
        captured.fresh.copy_(fresh)
        captured.lens.copy_(kv.lens)
        if captured.starts is not None and kv.starts is not None:
            captured.starts.copy_(kv.starts)
        _refill(captured, "table", captured.table, table, self._fill_table)
        if cross is not None and cross_table is not None:
            assert captured.cross_lens is not None and captured.cross_table is not None
            _refill(captured, "cross_lens", captured.cross_lens, cross.lens, _copy)
            _refill(captured, "cross_table", captured.cross_table, cross_table, self._fill_table)
        captured.graph.replay()
        self.hits += 1
        return captured.tokens, captured.logits

    def release(self) -> None:
        """Return the graph pool's VRAM.  Idempotent."""
        for state in self._loops.values():
            try:
                state.graph.reset()
            except Exception:  # pragma: no cover - teardown must not raise
                pass
        self._loops.clear()
        self._loop_failed.clear()
        super().release()

    def _capture_loop(
        self,
        key: _LoopKey,
        logits: torch.Tensor,
        fresh: torch.Tensor,
        kv: PagedDecoderKv,
        cross: Optional[PagedDecoderKv],
    ) -> Optional[_Loop]:
        rows, width, cross_width, steps = key
        device = kv.lens.device
        fresh_buf = torch.empty(rows, dtype=torch.bool, device=device)
        fresh_buf.copy_(fresh)
        tokens_buf = torch.zeros(rows, steps, dtype=torch.long, device=device)
        lens_buf = torch.empty(rows, dtype=torch.int32, device=device)
        lens_buf.copy_(kv.lens)
        starts_buf: Optional[torch.Tensor] = None
        if kv.starts is not None:
            starts_buf = torch.empty(rows, dtype=torch.int32, device=device)
            starts_buf.copy_(kv.starts)
        table_buf = torch.zeros(rows, width, dtype=torch.int32, device=device)
        self._fill_table(table_buf, kv.block_table())

        graph_state: Dict[str, Any] = {
            "kv": _LoopGraphKv(self._mgr, lens_buf, starts_buf, table_buf, kv.lens_host)
        }
        cross_lens_buf: Optional[torch.Tensor] = None
        cross_table_buf: Optional[torch.Tensor] = None
        if cross is not None:
            cross_lens_buf = torch.empty(rows, dtype=torch.int32, device=device)
            cross_lens_buf.copy_(cross.lens)
            cross_table_buf = torch.zeros(rows, cross_width, dtype=torch.int32, device=device)
            self._fill_table(cross_table_buf, cross.block_table())
            graph_state["cross"] = _GraphKv(
                self._mgr, cross_lens_buf, None, cross_table_buf, cross.lens_host
            )

        logits_buf: Optional[torch.Tensor] = None

        def _run() -> None:
            assert logits_buf is not None
            pending = logits_buf
            for i in range(steps):
                # The first step alone can hold a row's first token: every row
                # chooses one there.  Filtered and picked in the logits' own
                # dtype: widening is exact and order-preserving and -inf exists
                # in fp16, so the eager path's fp32 pick is the same index,
                # without writing and re-reading a (B, V) fp32 copy every step.
                filtered = self._filter(pending, fresh_buf if i == 0 else None)
                token = filtered.argmax(dim=-1)
                tokens_buf[:, i].copy_(token)
                pending, _ = self._decoder.step(token, graph_state)
            logits_buf.copy_(pending)

        oom: Optional[str] = None
        try:
            # The logits a loop starts from and ends on, in the buffer every key
            # shares; the caller's are copied in again before each replay.
            logits_buf = self._logits_view(tuple(logits.shape), logits.dtype, device)
            logits_buf.copy_(logits)
            # The warm-up runs the loop for real: it writes the K/V the replay
            # then rewrites with the same values, from inputs copied in again.
            with torch.no_grad():
                _run()
            torch.cuda.synchronize(device)
            graph = self._record(_run)
        except torch.cuda.OutOfMemoryError as exc:
            oom = str(exc)
        except Exception as exc:  # pragma: no cover - capture is best-effort
            self._loop_failed.add(key)
            self.capture_failures += 1
            self.fallback_failed += 1
            recover_from_failed_capture(device, self._pool)
            self._pool = torch.cuda.graph_pool_handle()
            logger.warning(
                "decoder loop graph capture failed for rows=%d width=%d steps=%d (%s); "
                "this shape steps one at a time",
                rows,
                width,
                steps,
                exc,
            )
            return None
        if oom is not None:
            held = len(self._loops)
            self._disable_after_oom(device)
            logger.warning(
                "decoder loop graph capture ran out of memory at rows=%d steps=%d (%s); "
                "loop graphs are off for this engine, steps run one at a time, and the "
                "%d loop(s) already captured are released",
                rows,
                steps,
                oom,
                held,
            )
            return None
        assert logits_buf is not None
        logger.info(
            "captured decoder loop: rows=%d steps=%d block-table width=%d cross width=%d",
            rows,
            steps,
            width,
            cross_width,
        )
        return _Loop(
            graph=graph,
            logits=logits_buf,
            fresh=fresh_buf,
            tokens=tokens_buf,
            lens=lens_buf,
            table=table_buf,
            starts=starts_buf,
            cross_lens=cross_lens_buf,
            cross_table=cross_table_buf,
        )


# ---------------------------------------------------------------------------
# The prompt forward of a paged prefill
# ---------------------------------------------------------------------------


@dataclass
class _Prefill:
    """One captured prompt forward plus the buffers it reads and writes."""

    graph: "torch.cuda.CUDAGraph"
    ids: torch.Tensor
    lens: torch.Tensor
    table: torch.Tensor
    #: ``(B, P, D)`` final-norm hidden, projected to logits by the caller.
    hidden: torch.Tensor
    starts: Optional[torch.Tensor] = None
    cross_lens: Optional[torch.Tensor] = None
    cross_table: Optional[torch.Tensor] = None
    filled: Dict[str, Tuple[torch.Tensor, int]] = field(default_factory=dict)
    used: int = 0


_PrefillKey = Tuple[int, int, int, int]


class DecoderPrefillGraphCache(DecoderStepGraphCache):
    """A paged prefill's prompt forward, captured per ``(rows, prompt, widths)``.

    Profiled on Whisper-tiny, single requests spent ~45 % of their host time in
    the prefill, ~80 % of that in the prompt forward: four prompt tokens, but
    every layer's self- and cross-attention, norms and FFN, launched one by one.
    The decoder splits its prefill (``supports_prefill_graphs``): the state is
    allocated and the cross-attention K/V written eagerly, then the prompt
    forward replays here, reading the pool through the state's block tables.

    The graph outputs the final-norm **hidden**, not logits: a ``(B, P, V)``
    buffer per batch width would hold hundreds of MiB across widths for a large
    vocabulary, where the projection is one GEMM the caller runs eagerly, as the
    eager prefill does.  On return the self-attention KV has **not** advanced
    on the host: the caller commits the prompt.
    """

    _what = "decoder prefill"

    def __init__(self, decoder: Any, manager: Any, *, width_pages: int = 8, **kw: Any) -> None:
        super().__init__(decoder, manager, width_pages=width_pages, **kw)
        self._prefills: "OrderedDict[_PrefillKey, _Prefill]" = OrderedDict()
        self._prefill_failed: Set[_PrefillKey] = set()

    def _live(self) -> "OrderedDict[Any, Any]":
        return self._prefills

    def prefill(self, prompt_ids: torch.Tensor, state: Any) -> Optional[torch.Tensor]:
        """Replay the prompt forward; the ``(B, P, D)`` hidden, or ``None``.

        A replay buffer, valid until the next replay of this key.  ``None`` when
        the state or the shape is not capturable, and the caller runs
        ``prefill_hidden`` eagerly.
        """
        parts = self._readable(state)
        if parts is None:
            return None
        kv, cross = parts
        table = kv.block_table()
        cross_table = cross.block_table() if cross is not None else None
        key = (
            kv.batch,
            int(prompt_ids.size(1)),
            self._bucket(table.size(1)),
            0 if cross_table is None else self._bucket(cross_table.size(1)),
        )
        captured = self._obtain(
            self._prefills,
            self._prefill_failed,
            key,
            lambda: self._capture_prefill(key, prompt_ids, kv, cross),
        )
        if captured is None:
            return None
        captured.ids.copy_(prompt_ids)
        captured.lens.copy_(kv.lens)
        if captured.starts is not None and kv.starts is not None:
            captured.starts.copy_(kv.starts)
        _refill(captured, "table", captured.table, table, self._fill_table)
        if cross is not None and cross_table is not None:
            assert captured.cross_lens is not None and captured.cross_table is not None
            _refill(captured, "cross_lens", captured.cross_lens, cross.lens, _copy)
            _refill(captured, "cross_table", captured.cross_table, cross_table, self._fill_table)
        captured.graph.replay()
        self.hits += 1
        return captured.hidden

    def release(self) -> None:
        """Return the graph pool's VRAM.  Idempotent."""
        for state in self._prefills.values():
            try:
                state.graph.reset()
            except Exception:  # pragma: no cover - teardown must not raise
                pass
        self._prefills.clear()
        self._prefill_failed.clear()
        super().release()

    def _capture_prefill(
        self,
        key: _PrefillKey,
        prompt_ids: torch.Tensor,
        kv: PagedDecoderKv,
        cross: Optional[PagedDecoderKv],
    ) -> Optional[_Prefill]:
        rows, prompt, width, cross_width = key
        device = kv.lens.device
        ids_buf = torch.empty_like(prompt_ids)
        ids_buf.copy_(prompt_ids)
        lens_buf = torch.empty(rows, dtype=torch.int32, device=device)
        lens_buf.copy_(kv.lens)
        starts_buf: Optional[torch.Tensor] = None
        if kv.starts is not None:
            starts_buf = torch.empty(rows, dtype=torch.int32, device=device)
            starts_buf.copy_(kv.starts)
        table_buf = torch.zeros(rows, width, dtype=torch.int32, device=device)
        self._fill_table(table_buf, kv.block_table())
        # The prompt forward commits its own tokens, so the twin advances in place.
        graph_state: Dict[str, Any] = {
            "kv": _LoopGraphKv(self._mgr, lens_buf, starts_buf, table_buf, kv.lens_host)
        }
        cross_lens_buf: Optional[torch.Tensor] = None
        cross_table_buf: Optional[torch.Tensor] = None
        if cross is not None:
            cross_lens_buf = torch.empty(rows, dtype=torch.int32, device=device)
            cross_lens_buf.copy_(cross.lens)
            cross_table_buf = torch.zeros(rows, cross_width, dtype=torch.int32, device=device)
            self._fill_table(cross_table_buf, cross.block_table())
            graph_state["cross"] = _GraphKv(
                self._mgr, cross_lens_buf, None, cross_table_buf, cross.lens_host
            )

        def _run() -> torch.Tensor:
            hidden: torch.Tensor = self._decoder.prefill_hidden(ids_buf, graph_state)
            return hidden

        oom: Optional[str] = None
        # The hidden is small -- ``(B, P, D)`` against the logits' ``(B, V)`` --
        # so each key keeps its own, as the pool block the capture wrote.
        hidden: List[torch.Tensor] = []
        try:
            # The warm-up writes the prompt's K/V into its pages; the replay
            # rewrites the same values from the same inputs.
            with torch.no_grad():
                _run()
            torch.cuda.synchronize(device)
            graph = self._record(lambda: hidden.append(_run()))
        except torch.cuda.OutOfMemoryError as exc:
            oom = str(exc)
        except Exception as exc:  # pragma: no cover - capture is best-effort
            self._prefill_failed.add(key)
            self.capture_failures += 1
            self.fallback_failed += 1
            recover_from_failed_capture(device, self._pool)
            self._pool = torch.cuda.graph_pool_handle()
            logger.warning(
                "decoder prefill graph capture failed for rows=%d prompt=%d (%s); "
                "this shape prefills eagerly",
                rows,
                prompt,
                exc,
            )
            return None
        if oom is not None:
            held = len(self._prefills)
            self._disable_after_oom(device)
            logger.warning(
                "decoder prefill graph capture ran out of memory at rows=%d (%s); "
                "prefill graphs are off for this engine and the %d prefill(s) already "
                "captured are released",
                rows,
                oom,
                held,
            )
            return None
        logger.info("captured decoder prefill: rows=%d prompt=%d", rows, prompt)
        return _Prefill(
            graph=graph,
            ids=ids_buf,
            lens=lens_buf,
            table=table_buf,
            hidden=hidden[0],
            starts=starts_buf,
            cross_lens=cross_lens_buf,
            cross_table=cross_table_buf,
        )
