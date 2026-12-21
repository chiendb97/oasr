# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""CUDA-Graph cache for the **offline** encoder forward.

The streaming encoder has been graph-captured since ``graph_cache.py``; the
offline one never was.  Profiling put a number on the gap: at ``B=1`` one
offline forward issues ~437 kernel launches and ~36 ``cudaMemcpyAsync`` for
**0.99 ms** of GPU work, and takes 9.69 ms of wall time.  Roughly 2.4 ms of that
is the driver's per-launch cost and ~7.3 ms is Python plus torch dispatch, so
the encoder is host-issue-bound: eager wall time stays flat at ~9-10 ms from
``B=1`` to ``B=32`` because the host, not the GPU, sets the pace.  Replacing the
launch storm with one ``cudaGraphLaunch`` removes both halves at once.

Why this and not a native runtime
---------------------------------
Rewriting the orchestration in C++/Rust removes the ~7.3 ms of Python but still
pays the ~2.4 ms of launch API, one call at a time -- a **4.0x** ceiling.
Capture removes both and measured **5.40x** (Conformer) / **7.35x** (Zipformer)
end-to-end at ``B=1``, with byte-identical transcripts.  That is why this file
exists instead of a rewrite.

The shape problem, and what it actually turned out to be
--------------------------------------------------------
A streaming graph is keyed on ``(B_active, cache_t1_bucket)`` and both axes are
naturally small -- the chunk width is fixed by config and the cache length grows
in known steps.  Offline has neither property, so the naive key ``(B, T)`` looks
unbounded on both axes.  Measured on 200 mixed-length utterances at
``max_batch_size=32``, it is not: **3 captured shapes, 2 distinct B and 2
distinct T.**  The scheduler length-sorts and bucket-fills before the forward
ever sees a batch, so a micro-batch's maximum length is highly repetitive.  That
holds for one backlog, not for a server: single requests, a backlog and closed-loop
clients at 1/4/16 on LibriSpeech test-clean together touched 63 keys of the 448
the default ladder allows, and a cap of 64 then sent every later small batch eager
(U2++ at 4 clients: 323 req/s at cap 64, 1,026 at 512).  The engine therefore caps
at 1024 -- above the start-up plan's 660 shapes -- and evicts the least recently
replayed capture when full.

That reframes the three levers, two of them against expectation:

``preferred_batch_size`` (the B axis) -- **not the lever it looks like.**
    The scheduler does already snap every offline micro-batch to one of these
    widths (:class:`~oasr.engine.batching.partition.CountPartition`), so
    :func:`resolve_batch_buckets` prefers it and B-padding is then zero by
    construction.  But it does not *reduce* anything: the captured key set is
    identical with it and without it, because the B axis was already 2 wide.
    And a single preferred value is a trap unrelated to graphs --
    ``preferred_batch_size=[32]`` measured **3.4x slower end-to-end**, because
    the sub-32 tail batch is held until ``max_wait_time`` expires on every queue
    drain.  Lowering ``max_wait_time`` recovers it with the same key set.  Set
    this for admission shaping; do not reach for it to control capture.

Frame bucketing (the T axis) -- **the only real lever, and nearly free.**
    ``T`` is rounded up to ``frame_granularity`` (default 64, the FMHA
    ``N_BLOCK`` tile, matching :func:`~oasr.engine.graph_cache.round_up_bucket`).
    Coarser means fewer captures and more padded compute -- but sweeping the
    granularity over a 32x range at ``B=1`` moved throughput by less than
    run-to-run noise (7.21-7.35x) while the shape count fell 50 -> 4.  Padding is
    close to free exactly where capture pays, because the graphed path at small
    ``B`` is *still* not GPU-bound.  It stops being free at wide batches, which
    is also where capture stops paying at all.
    :attr:`GraphedOfflineForward.pad_overhead` reports what it cost rather than
    leaving it assumed.

Sequence packing -- **enlarges the space, and is capturable but not wired.**
    The intuition is that packing concatenates utterances into one gapless row,
    pinning ``B`` at 1 and bounding ``T`` by ``max_packed_frames``: one graph for
    the whole service.  Measured, that is backwards.  A packed key is
    ``(S, T_total, max_seg, bias_size)``, and ``T_total`` is a *sum* of segment
    lengths while ``bias_size`` is a sum of *squares*, so both scatter -- the same
    200 utterances that need **3** keys unpacked need **6** packed, with every
    packed row a unique length.

    It is, however, capturable: see
    :func:`~oasr.models.conformer.packing.build_packed_layout_device`, which
    rebuilds the layout with no host round-trip and no data-dependent shape and is
    verified field-identical to the host builder.  Fully captured on realistic
    batches it beats this cache's non-packed path by **13-15% at B=32** and
    **7-13% at B=64** -- exactly the widths where capture alone does least (1.33x
    and 0.977x) -- while *losing* ~10% at B=8.  Wiring it needs a packed-specific
    4-axis key here plus bucket padding of the packed row, and that padding is not
    numerically free: past a kernel-selection threshold it moves the real segments
    by ~1.9e-1 in bf16, so a bucketed packed forward is bit-exact to itself rather
    than to ``B=1``.  Until that is wired, packed batches run eager here and are
    counted under ``fallback_failed``.

So the shipped answer is: the space was small to begin with, frame granularity
is what bounds it, packing would make it larger rather than smaller, and
everything that misses falls back to eager and is counted -- never silently.

Capture constraints
-------------------
* Static inputs and outputs never move -- a graph replays the addresses it
  was captured with -- but they are not per shape: every capture views one
  shared buffer per role (:class:`_SharedBuffer`).  The caller's features are
  copied in.  The forward's outputs are written to the shared output buffer
  inside the graph -- directly by a forward that takes ``out=``, as the CTC
  head does, else by a copy -- so the pool keeps none of them.
* The region outside ``[:B_active, :T]`` is zeroed on every replay.  Stale
  activations there are not merely discarded output: a NaN parked in a padded
  row's ``V`` can reach a *valid* row through the attention epilogue.
* Outputs are **cloned** before returning.  Every capture writes the same
  output buffer, so a returned view would be overwritten by the next replay at
  *any* key -- and an AR family holds the encoder hidden as cross-attention
  memory for the whole decode, many ticks later.
* A capture that fails is remembered and never retried.  Retrying costs a
  warm-up forward every call and then runs eager anyway, which is strictly worse
  than never having tried (the ``DecoderStepGraphCache`` lesson).

Memory bound
------------
``max_captures`` bounds the *count* of captures, which says nothing about their
bytes.  An eager forward cannot use a byte of a capture pool, and every shape the
cache does not serve runs eager, so the pool must never take the memory an eager
forward needs.  Nemotron at ``max_batch_size=64`` on LibriSpeech test-clean
showed what happens otherwise.  The construction prewarm and three lazy
captures grew the pool to 24.3 GiB (2.0 + 6.2 + 7.2 + 9.1 GiB).  Each shape
arrived longer than the last, so the shared pool reused nothing.  The fifth
capture ran out of memory, and every eager micro-batch after it was rejected for
OOM: 2,229 of 2,620 transcripts came back empty.

So each capture first measures what its warm-up forward takes from the driver,
starting from an emptied cache.  At the sizes that matter, that is what the
capture then adds to the pool, to 0.01 GiB (Nemotron, B=64, T=2048 / 2368 /
3008: warm-up 6.21 / 7.17 / 9.11 GiB, capture 6.21 / 7.17 / 9.10 GiB).  The capture is kept only if the
device would still have :data:`~oasr.engine.memory.ACTIVATION_SAFETY` times the
largest forward measured so far free afterwards.  Otherwise the shape runs eager
and is counted under ``fallback_budget``, as is every shape at least as wide and
as long, without another warm-up.

A capture that *does* run out of memory turns the cache off.  A cache that is
off never replays, so it also releases what it had already captured instead of
holding the memory for nothing.

Nothing a capture returns stays in the pool.  Its static inputs and outputs
are views of buffers every capture shares (:class:`_SharedBuffer`), and the graph
writes the forward's outputs into them -- the CTC head in place, any other
forward by a copy -- so the blocks the forward allocated are free again when the
capture ends and the next capture reuses them.  While each capture kept its own
outputs, those were nearly all of the pool: U2++'s start-up plan (330 shapes)
held a 14.6 GiB pool and 0.9 GiB of per-shape inputs, for a largest forward of
1.6 GiB.  Shared, the same plan holds a 1.6 GiB pool and 0.3 GiB of buffers --
about one forward, whatever the number of shapes -- with the same transcripts.
The buffers are sized once at start-up, for the plan's widest batch at its
longest length, and a lazy cache at least doubles them when a longer shape
arrives; what they grow by counts against the reserve along with the capture's
own bytes.

The bound reads free VRAM when it captures.  Memory that another budget has
promised but not yet allocated therefore looks free to it.  The one such budget
today is an AR family's decoder KV (``decode_kv_budget_gib``), whose pool is
built on first use.  A capture taken at construction (:meth:`prewarm`) leaves
that budget free on top of the reserve; a lazy capture at run time does not.

Not while a backlog waits
-------------------------
A capture holds the step it lands on for its warm-up forward and the capture
itself: ~100 ms on U2++ (20-218 ms by shape, H100), against 1-27 ms for the
forward it replaces.  When requests are waiting behind that step, every one of
them waits that long too, and the engine is then throughput-bound, where a
graph's saving -- host issue time -- is the least of what limits it.  Measured
on ``oasr-server`` from cold: a burst of 1000 requests spent most of its span
capturing, and 256 closed-loop clients still spent 10-45 % of each 10 s window
on captures a minute in, running at 16-19k RTFx against 22.5k with the offline
graphs off.

So a caller that knows its queue can defer: inside :meth:`deferring`, a shape
with no capture yet runs eager and is counted under ``fallback_deferred``,
and is captured when it is next seen with no backlog.  Captures already taken
keep replaying either way.  The offline executor defers while a full batch
(``max_batch_size`` requests) waits behind the one it is running.

Startup-only capture
--------------------
``capture_mode="startup"`` (``EngineConfig.offline_graph_capture``) takes the
other route: the engine captures the whole plan -- every batch bucket times
every frame bucket -- at construction, and :meth:`run` never captures.  A batch
pads up to the nearest captured shape and replays it; one outside the plan, or
whose planned shape could not be captured, runs eager and is counted.  Nothing
is left to defer, no live request ever waits on a capture, and the graph pool is
a fixed size from the first request on.

Unless configured, the plan is powers of two and the widths half-way between
them (1, 2, 3, 4, 6, 8, ... 48, 64), up to ``STARTUP_WIDEST_BUCKET``, by the
frame ladder up to ``offline_graph_prewarm_seconds`` of audio (660 shapes at
``max_batch_size`` 64).  A
width costs start-up time here, not a capture on live traffic, so the ladder is
dense: a batch of 33 pads to 48 rather than 64.  It is
``oasr-server``'s default in offline mode; in process the default stays lazy, where a
one-file transcription would pay for the whole plan.

Measured on U2++ / H100 under ``oasr-server`` against the lazy cache, with
widths 1-32 and frame buckets to 35 s (330 shapes, 9.5 s at start-up): equal or
better at every load, +26 % at 64 clients with p99 cut from 127 to 46 ms, and
the same transcripts.  The plan's pool was 14.6 GiB then; it is 1.6 GiB, plus
0.3 GiB of shared buffers, since the captures share their inputs and outputs.

The capture order is narrowest width first, and longest first within a width,
so that when memory runs out it is the wide batches -- which gain least from a
graph -- that go without, while each width's shorter shapes still reuse the
pool its longest one grew.
"""

from __future__ import annotations

import bisect
import contextlib
import gc
import inspect
import logging
import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    cast,
)

import torch
import tvm_ffi

from oasr.utils.capture_guard import capture_guard

from .capture_recovery import recover_from_failed_capture
from .memory import ACTIVATION_SAFETY, MIN_ACTIVATION_RESERVE_BYTES, read_device_memory

if TYPE_CHECKING:
    from .config import EngineConfig

logger = logging.getLogger(__name__)

#: Seconds after which a shape refused for memory is measured again.
BUDGET_RETRY_S = 60.0

#: Time-axis bucket granularity, matching the FMHA ``N_BLOCK`` tile that the
#: streaming cache already rounds its cache length to.
DEFAULT_FRAME_GRANULARITY = 64

#: Forward entry points this cache can capture, by the name callers key on.
FUSED = "fused"  # encoder + CTC head  -> (B, T, V) log-probs
ENCODE = "encode"  # encoder only        -> (B, T, D) hidden

#: ``EngineConfig.offline_graph_capture`` values.  ``lazy`` captures a shape the
#: first time traffic brings it; ``startup`` captures the whole plan at
#: construction and never at run time.
CAPTURE_MODES = ("lazy", "startup")

ForwardFn = Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]


#: Widest batch the startup plan captures when no width is configured.  Width
#: 64 once lost 13 % at 64 clients, where batches of ~40 rows padded up to it;
#: the dense ladder now pads them to 48.  Under the backlogged padding guard
#: (``EngineConfig.max_offline_pad_ratio_backlogged``) 256 closed-loop clients
#: form batches of ~41 rows, which past width 32 ran eager: on U2++ / H100 the
#: guard gained 4 % there with widths to 32 and 40 % with widths to 64.  It
#: costs the plan 1.6 GiB of pool and ~11 s of start-up.
STARTUP_WIDEST_BUCKET = 64


def resolve_batch_buckets(
    config: "EngineConfig", widest: Optional[int] = None, dense: bool = False
) -> List[int]:
    """Batch widths to capture at, in ascending order.

    Precedence, and the reason for it:

    1. ``offline_graph_batch_buckets`` -- an explicit deployment override.
    2. ``preferred_batch_size`` -- the widths the partitioner already emits, so
       capturing here costs **no** B-padding at all.  This is why a deployment
       that wants a small, predictable capture set should set
       ``preferred_batch_size`` rather than tuning this cache directly: it
       constrains the scheduler and the graph cache with one number, and keeps
       them in agreement by construction.
    3. Powers of two up to ``max_batch_size`` -- the fallback when admission is
       unconstrained, mirroring :class:`GraphedFeatureExtraction`.  Padding a
       partial batch up to the next power of two is nearly free at small ``B``
       (the encoder is host-bound there, so the extra rows ride along in launches
       that were already being paid for) and is why the ladder is acceptable at
       all.  ``widest`` caps this ladder, not the two settings above it, and
       ``dense`` adds the half-way widths (3, 6, 12, 24, 48, ...) -- the
       start-up plan's ladder, where a width costs start-up time rather than a
       capture on live traffic.
    """
    explicit = getattr(config, "offline_graph_batch_buckets", None)
    if explicit:
        return sorted({int(b) for b in explicit if int(b) >= 1})
    preferred = getattr(config, "preferred_batch_size", None)
    if preferred:
        return sorted({int(b) for b in preferred if int(b) >= 1})
    cap = max(1, int(config.max_batch_size))
    if widest is not None:
        cap = min(cap, max(1, int(widest)))
    buckets: List[int] = []
    b = 1
    while b < cap:
        buckets.append(b)
        if dense and b >= 2 and b * 3 // 2 < cap:
            buckets.append(b * 3 // 2)
        b *= 2
    buckets.append(cap)
    return sorted(set(buckets))


#: A tensor's shape and dtype, as a warm-up forward produced it.
_Meta = Tuple[Tuple[int, ...], torch.dtype]


@dataclass
class _Captured:
    """One captured graph plus the static buffers its addresses are baked to.

    The four tensors are views of the cache's shared buffers
    (:class:`_SharedBuffer`), at offset 0 of the generation of each that was
    current at capture.
    """

    graph: "torch.cuda.CUDAGraph"
    features: torch.Tensor  # (B_bucket, T_bucket, F)
    lengths: torch.Tensor  # (B_bucket,)
    out: torch.Tensor  # (B_bucket, T_out, V|D)
    out_lengths: torch.Tensor  # (B_bucket,)
    #: What this capture added to the pool, as measured; returned on eviction.
    nbytes: int = 0
    #: ``(buffer, generation)`` of each view, for the byte accounting.
    io_keys: Tuple[Tuple[str, int], ...] = ()


class _SharedBuffer:
    """One flat device buffer that every capture views from offset 0.

    A graph replays the addresses it was captured with, so a capture's static
    inputs and outputs cannot move.  They need not be its own, though: replays
    run one at a time on one stream, :meth:`GraphedOfflineForward.run` rewrites
    a capture's whole input view before it replays, and copies the output out
    right after.  So every capture can view the same bytes, and the cache holds
    its largest shape's buffers rather than the sum of every shape's.

    A view at offset 0 is as aligned as a buffer of its own would be, which is
    what keeps a replay bit-identical to one that had its own.

    Growing allocates a new buffer, a new *generation*.  The captures taken
    against the old one keep it alive through their views, and it is freed
    with the last of them.
    """

    __slots__ = ("_device", "buf", "generation")

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self.buf: Optional[torch.Tensor] = None
        self.generation = 0

    def fits(self, numel: int, dtype: torch.dtype) -> bool:
        return self.buf is not None and self.buf.dtype == dtype and self.buf.numel() >= numel

    def grown_numel(self, numel: int, dtype: torch.dtype, hint: int = 0) -> int:
        """Elements a new generation would hold for a view of ``numel``.

        ``hint`` (the plan's widest batch at this shape) sizes it for every
        capture to come; without one it at least doubles, so a cache whose
        shapes keep growing allocates a geometric series rather than one
        generation per shape.
        """
        old = self.buf.numel() if self.buf is not None and self.buf.dtype == dtype else 0
        return max(int(numel), int(hint), 2 * old)

    def grow(self, numel: int, dtype: torch.dtype, hint: int = 0) -> None:
        """Start a new generation that holds a view of ``numel``."""
        size = self.grown_numel(numel, dtype, hint)
        # The captures viewing the old generation keep it; this need not.
        self.buf = None
        if self._device.type == "cuda":
            # A segment of its own.  Carved out of a block a warm-up forward left
            # cached, it would pin that block's whole segment for as long as any
            # capture views it, and the next warm-up would then fit into the
            # rest and under-read what its capture adds to the pool.
            torch.cuda.empty_cache()
        self.buf = torch.empty(size, dtype=dtype, device=self._device)
        self.generation += 1

    def view(self, shape: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
        numel = math.prod(shape)
        assert self.buf is not None and self.fits(numel, dtype)
        return self.buf[:numel].view(tuple(shape))


def _takes_out(fn: ForwardFn) -> bool:
    """Does ``fn`` take ``out=``, a tensor to write its first output into?

    ``BaseAsrModel.forward_offline`` does (the CTC head's fused GEMM +
    log-softmax writes straight into it); a forward that does not is copied.
    """
    try:
        return "out" in inspect.signature(fn).parameters
    except (TypeError, ValueError):  # a builtin or C callable: no signature to read
        return False


class GraphedOfflineForward:
    """Lazy, shape-bucketed CUDA-Graph cache for the offline encoder forward.

    One instance serves both offline entry points -- the fused encoder+head
    (``FUSED``, what CTC families consume) and the encoder-only forward
    (``ENCODE``, what transducer / AED / LLM families consume) -- keyed apart by
    name, because a checkpoint served under a rescoring family runs both.

    Parameters
    ----------
    device : torch.device
        Device the model lives on.  A non-CUDA device disables the cache.
    batch_buckets : sequence of int
        Widths to capture at; see :func:`resolve_batch_buckets`.
    frame_granularity : int
        Time-axis rounding.  Larger means fewer captures and more padded compute.
    max_frames : int
        Refuse to capture above this padded width.  Long-form outliers are both
        rare (so a capture rarely pays for itself) and the regime where the GPU
        is genuinely busy (so there is little host overhead left to remove).
    frame_buckets : sequence of int, optional
        Explicit time-axis buckets, in feature frames, replacing the
        ``frame_granularity`` ladder: a batch pads up to the smallest bucket
        that holds it, and one longer than the largest runs eager unpadded.
        ``max_frames`` is then the largest bucket.
    capture_mode : str
        ``"lazy"`` (default) captures a shape when traffic first brings it.
        ``"startup"`` captures only through :meth:`prewarm`, at construction,
        and :meth:`run` replays or falls back but never captures.
    max_captures : int
        Cap on the *number* of live captures.  Once saturated, new shapes run
        eager and are counted, unless ``evict_lru`` is on.  Bytes are bounded
        separately (see ``eager_reserve_factor``).
    capture_after : int
        Capture a key only on its ``capture_after``-th occurrence; earlier ones
        run eager and are counted under ``fallback_cold``.  ``1`` captures on
        first sight, and is what the engine uses: deferring measured worse,
        because a key that recurs is captured anyway, one live request later.
    evict_lru : bool
        When the cache is full, release the least recently replayed capture
        instead of refusing the new key for the life of the process.  A cache
        that only refuses ends up holding whatever shapes the first minutes of
        traffic brought (a benchmark's backlog phase, a burst of wide batches)
        and serves every later small batch eager, 4-7x slower.
    eager_reserve_factor : float
        A capture is kept only if the device still has this many times the
        largest measured forward free afterwards.  Below that, the shape runs
        eager.  See the module's "Memory bound".
    pool : tuple of int, optional
        Shared graph memory-pool handle.  Shared *within* this cache across shape
        buckets -- that is where the fragmentation win is -- but never with the
        streaming or feature caches, which cost silent output aliasing once.
    """

    def __init__(
        self,
        *,
        device: torch.device,
        batch_buckets: Sequence[int],
        frame_granularity: int = DEFAULT_FRAME_GRANULARITY,
        max_frames: int = 4096,
        max_captures: int = 64,
        capture_after: int = 1,
        evict_lru: bool = False,
        max_capture_failures: int = 1,
        eager_reserve_factor: float = ACTIVATION_SAFETY,
        pool: Optional[Tuple[int, int]] = None,
        frame_buckets: Optional[Sequence[int]] = None,
        capture_mode: str = "lazy",
        max_padded_frames: Optional[int] = None,
    ) -> None:
        if capture_mode not in CAPTURE_MODES:
            raise ValueError(f"capture_mode must be one of {CAPTURE_MODES}, got {capture_mode!r}")
        self._device = device
        self._buckets = sorted({int(b) for b in batch_buckets if int(b) >= 1})
        self._granularity = max(1, int(frame_granularity))
        self._frame_buckets = sorted({int(t) for t in frame_buckets or () if int(t) >= 1})
        self._max_frames = self._frame_buckets[-1] if self._frame_buckets else int(max_frames)
        self._startup = capture_mode == "startup"
        #: A batch narrower than its bucket replays it only up to this many
        #: padded frames (bucket width x frame bucket); see :meth:`run`.
        self._max_padded_frames = int(max_padded_frames) if max_padded_frames else None
        #: Startup mode: why each planned shape has no capture ("budget",
        #: "failed", "saturated", "disabled"), so a replay miss is counted
        #: under its cause rather than as unplanned.
        self._not_captured: Dict[Tuple[str, int, int], str] = {}
        #: Shapes :meth:`prewarm` was asked for, and the seconds it spent.
        self.planned = 0
        self.startup_capture_s = 0.0
        #: Bytes :meth:`prewarm` must leave free besides the eager reserve: a
        #: budget another consumer was promised but has not allocated yet.
        self._keep_free_bytes = 0
        self._max_captures = int(max_captures)
        self._capture_after = max(1, int(capture_after))
        self._evict_lru = bool(evict_lru)
        #: Occurrences of keys not (yet) captured, for ``capture_after``.
        self._seen: Dict[Tuple[str, int, int], int] = {}
        self._max_capture_failures = max(1, int(max_capture_failures))
        self._eager_reserve_factor = float(eager_reserve_factor)
        #: Largest number of bytes any measured warm-up forward took from the
        #: driver.  Shapes the cache refuses run eager at about this size.
        self._largest_forward_bytes = 0
        #: Per forward name, the ``(B, T)`` shapes refused for memory.  A shape at
        #: least as wide and as long as one of these needs at least as much.
        self._over_budget: Dict[str, List[Tuple[int, int, float]]] = {}
        self._logged_budget = False
        self._enabled = device.type == "cuda" and bool(self._buckets)
        # One pool for this cache, shared across its shape buckets -- that is
        # where the fragmentation win is -- and never with the streaming or
        # feature caches, which once put two families' buffers at one address.
        self._pool: Optional[Tuple[int, int]] = pool
        if self._enabled and self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        #: Live captures in least-recently-replayed-first order (``evict_lru``).
        self._captured: "OrderedDict[Tuple[str, int, int], _Captured]" = OrderedDict()
        self._failed: Set[Tuple[str, int, int]] = set()
        #: Per forward name: has a cheap B=1 capture of it ever succeeded?
        self._probed: Dict[str, bool] = {}
        self._disabled = False
        self._refused = False
        #: Inside :meth:`deferring`: run a shape with no capture yet eager.
        self._defer = False
        #: Captures that aborted.  Distinct from ``fallback_failed``, which
        #: counts every *request* that hit an already-known-bad shape.
        self.capture_failures = 0

        # Accounting.  A cache whose fallbacks are invisible is a cache that
        # silently stops working; every miss below has a named counter.
        self.hits = 0
        self.captures = 0
        self.fallback_oversized = 0  # B or T past the captured envelope
        self.fallback_saturated = 0  # capture budget spent
        self.fallback_failed = 0  # this shape is not capturable
        self.fallback_disabled = 0  # capture is off for this engine (OOM / uncapturable)
        self.fallback_budget = 0  # capturing this shape would starve the eager forwards
        self.fallback_cold = 0  # seen fewer than ``capture_after`` times so far
        self.fallback_deferred = 0  # not captured yet, and a backlog was waiting
        self.fallback_unplanned = 0  # startup mode: a shape outside the captured plan
        self.fallback_padding = 0  # padding its bucket would cost more than eager saves
        self.evictions = 0  # captures released to make room (``evict_lru``)
        #: Bytes the live captures added to the graph pool, as measured.
        self.pool_bytes = 0
        #: The static inputs and outputs every capture views (see
        #: :class:`_SharedBuffer`), by role: ``features`` and ``lengths``, and
        #: ``<name>.out`` / ``<name>.out_lengths`` per forward name.
        self._buffers: Dict[str, _SharedBuffer] = {}
        #: Bytes of each buffer generation still held, current or viewed.
        self._io_sizes: Dict[Tuple[str, int], int] = {}
        #: Bytes of those buffers, which live outside the pool.
        self.io_bytes = 0
        self._useful_frames = 0
        self._padded_frames = 0

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._enabled and not self._disabled

    @property
    def batch_buckets(self) -> List[int]:
        return list(self._buckets)

    @property
    def capture_mode(self) -> str:
        return "startup" if self._startup else "lazy"

    @property
    def max_frames(self) -> int:
        """Longest padded width the cache serves; longer batches run eager."""
        return self._max_frames

    def frame_buckets(self, up_to: Optional[int] = None) -> List[int]:
        """Every time-axis bucket, ascending, up to the one that holds ``up_to`` frames.

        The explicit ``frame_buckets`` when given, else the ``frame_granularity``
        ladder to ``max_frames``.  ``up_to=None`` means all of them.
        """
        top = self._max_frames if up_to is None else min(self.frame_bucket(up_to), self._max_frames)
        if self._frame_buckets:
            return [t for t in self._frame_buckets if t <= top]
        g = self._granularity
        return list(range(g, top + 1, g))

    def plan(
        self,
        batch_sizes: Optional[Sequence[int]] = None,
        up_to: Optional[int] = None,
        lengths: Optional[Sequence[int]] = None,
    ) -> List[Tuple[int, int]]:
        """The ``(B, T)`` buckets :meth:`prewarm` should capture, in capture order.

        ``batch_sizes`` defaults to every batch bucket (each size maps to the
        bucket that would serve it).  The lengths are ``lengths`` when given (a
        fixed-window frontend has exactly one), else every frame bucket up to
        the one holding ``up_to`` frames.

        Narrowest width first: a graph gains most where the forward is
        host-bound, which is the narrow batches, so when memory runs out
        partway it is the wide ones that run eager.  Longest first within a
        width: the pool is shared, so each shorter capture reuses blocks the
        longest one left.  The first capture, the narrowest width's longest,
        also sizes the static buffers every capture shares for the whole plan.
        The pool then holds about one forward's working memory per width -- a
        geometric sum over power-of-two widths, under twice the widest one's --
        and no outputs: the graphs write those to the shared buffers.
        """
        sizes = self._buckets if batch_sizes is None else batch_sizes
        widths = sorted({b for b in (self.pick_batch_bucket(int(s)) for s in sizes) if b})
        if lengths is None:
            ts = self.frame_buckets(up_to)
        else:
            ts = sorted({self.frame_bucket(int(t)) for t in lengths})
        ts = [t for t in ts if t <= self._max_frames][::-1]
        return [(b, t) for b in widths for t in ts]

    @property
    def num_captured(self) -> int:
        return len(self._captured)

    @property
    def pad_overhead(self) -> float:
        """Padded frame-rows issued per useful frame-row, or ``0.0`` if unused.

        ``1.0`` means the buckets fit the traffic exactly.  ``1.2`` means 20% of
        the encoder's work went into padding introduced *by bucketing* -- the
        number that decides whether the frame granularity is set too coarse, and
        the reason the trade-off above is reported rather than assumed.
        """
        if self._useful_frames == 0:
            return 0.0
        return self._padded_frames / self._useful_frames

    def replayed_frames(self, rows: int, frames: int) -> int:
        """Frame-rows a replay of a ``(rows, frames)`` batch runs: its captured shape.

        Only meaningful for a batch :meth:`run` served; the caller counts the
        eager fallback off the tensor :meth:`pad_time` hands it.
        """
        return int(self.pick_batch_bucket(rows) or rows) * self.frame_bucket(frames)

    def recover_after_failed_capture(self) -> None:
        """Undo an aborted capture's process-global damage, from outside ``_capture``.

        The prewarm path captures through :meth:`run`, so a failure there is
        already handled; this is for a caller that saw the exception itself.
        """
        recover_from_failed_capture(self._device, self._pool)
        self._retire_poisoned_pool()

    def _retire_poisoned_pool(self) -> None:
        """Take a fresh graph pool; the old one cannot be used or reclaimed again.

        An aborted capture leaves the caching allocator still diverting
        allocations into that capture's private mempool: ``endAllocateToPool``
        never ran, so the pool stays *recording*.  Two things follow, both
        measured rather than inferred.  Every later capture on the same pool dies
        with ``beginAllocateToPool: already recording to mempool_id`` -- so one
        bad shape silently ends capture for the whole process, which is how
        Nemotron reached ``captures=0`` with the feature nominally on.  And the
        bytes the aborted attempt allocated are unreachable: ``CUDAGraph.reset``
        has no graph to reset, and ``torch.cuda.empty_cache()`` will not touch a
        private pool.  A fresh handle at least restores the first property.
        """
        if not self._enabled:
            return
        try:
            self._pool = torch.cuda.graph_pool_handle()
        except Exception:  # pragma: no cover - defensive
            logger.debug("could not take a fresh graph pool", exc_info=True)

    def release(self) -> None:
        """Return the graph pool's VRAM.  Idempotent; safe to call twice.

        Dropping the ``CUDAGraph`` objects is **not** enough: the private memory
        pool a capture allocates out of survives collection, and
        ``torch.cuda.empty_cache()`` cannot reclaim it -- only
        ``CUDAGraph.reset()`` releases it.  Measured on a Nemotron offline engine:
        3.24 GiB stranded per engine lifecycle with the pool left alone, 0.12 GiB
        with this called.  One long-lived engine never notices; a process that
        builds several (a benchmark sweep, the accuracy suite, a model swap)
        bleeds GiB per engine until the largest model can no longer size its KV
        pool -- which is how this was found, as a 42% WER on a 7B checkpoint that
        scored 5.6% on its own.
        """
        self._release_captures()
        self._failed.clear()
        self._over_budget.clear()
        self._seen.clear()
        self._not_captured.clear()

    def _release_captures(self) -> int:
        """Reset every live capture, drop the buffers they share; return how many.

        The buffers go with the graphs: nothing else reads them, and the next
        capture, if there is one, allocates its own.
        """
        n = len(self._captured)
        for state in self._captured.values():
            try:
                state.graph.reset()
            except Exception:  # pragma: no cover - teardown must not raise
                logger.debug("offline graph reset failed", exc_info=True)
        self._captured.clear()
        self.pool_bytes = 0
        self._buffers.clear()
        self._io_sizes.clear()
        self.io_bytes = 0
        return n

    def _io_view(
        self, role: str, shape: Sequence[int], dtype: torch.dtype, hint: int = 0
    ) -> Tuple[torch.Tensor, Tuple[str, int]]:
        """A view of the ``role`` buffer, growing it if it must; and its generation."""
        buf = self._buffers.get(role)
        if buf is None:
            buf = self._buffers[role] = _SharedBuffer(self._device)
        numel = math.prod(shape)
        if not buf.fits(numel, dtype):
            buf.grow(numel, dtype, hint)
            assert buf.buf is not None
            self._io_sizes[(role, buf.generation)] = int(buf.buf.nbytes)
            self._refresh_io_bytes()
        return buf.view(shape, dtype), (role, buf.generation)

    def _io_growth(self, role: str, meta: _Meta, hint: int) -> int:
        """Bytes :meth:`_io_view` would allocate for ``meta``; ``0`` if it fits."""
        shape, dtype = meta
        numel = math.prod(shape)
        buf = self._buffers.get(role) or _SharedBuffer(self._device)
        if buf.fits(numel, dtype):
            return 0
        return buf.grown_numel(numel, dtype, hint) * dtype.itemsize

    def _refresh_io_bytes(self) -> None:
        """Forget generations no capture views any more, and total the rest.

        Run when one can have died: a buffer grew past it, or the last capture
        viewing it was evicted.  Python frees the memory itself, with the last
        view; this only keeps the count honest.
        """
        live = {k for state in self._captured.values() for k in state.io_keys}
        live.update((role, b.generation) for role, b in self._buffers.items() if b.buf is not None)
        self._io_sizes = {k: v for k, v in self._io_sizes.items() if k in live}
        self.io_bytes = sum(self._io_sizes.values())

    def stats(self) -> Dict[str, float]:
        """Counters for the engine's debug log and the benchmark harness."""
        return {
            "captured_shapes": float(len(self._captured)),
            "captures": float(self.captures),
            "hits": float(self.hits),
            "fallback_oversized": float(self.fallback_oversized),
            "fallback_saturated": float(self.fallback_saturated),
            "fallback_padding": float(self.fallback_padding),
            "fallback_failed": float(self.fallback_failed),
            "fallback_disabled": float(self.fallback_disabled),
            "fallback_budget": float(self.fallback_budget),
            "fallback_cold": float(self.fallback_cold),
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
    # Shape resolution
    # ------------------------------------------------------------------

    def pick_batch_bucket(self, batch: int) -> Optional[int]:
        """Smallest captured width ``>= batch``, or ``None`` when oversized."""
        if batch < 1:
            return None
        for b in self._buckets:
            if b >= batch:
                return b
        return None

    def frame_bucket(self, frames: int) -> int:
        """The padded width ``frames`` runs at: past :attr:`max_frames` when oversized."""
        frames = max(1, int(frames))
        if self._frame_buckets:
            i = bisect.bisect_left(self._frame_buckets, frames)
            if i < len(self._frame_buckets):
                return self._frame_buckets[i]
        g = self._granularity
        return -(-frames // g) * g

    @torch.no_grad()
    def pad_time(
        self, features: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-pad the time axis out to its bucket, for **both** execution paths.

        This is not an optimisation, it is the correctness half of bucketing.

        An encoder is not obliged to be invariant to how much padding trails its
        valid frames, and the two shipped ones are not: Zipformer's
        ``SimpleDownsample`` fills its last window by *replicating the final
        frame*, so the padded width reaches the valid outputs, and a Conformer
        forward moves too once the padding crosses an attention tile.  Measured
        on real weights in bf16, the leak is ~2.5e-1 -- three orders above
        rounding.

        The consequence, if only the captured path padded to a bucket: an
        utterance's transcript would depend on whether *its shape happened to be
        captured*, and a fallback to eager -- a saturated cache, an oversized
        batch -- would silently decode it differently.  That is the same family
        of defect as rules 10/11/13: plausible output, no error, no test failure.

        Applying the same padding on both paths makes them bit-identical, and is
        strictly more reproducible than the status quo it replaces: the eager
        width was ``max(lengths)`` over whatever micro-batch the scheduler
        happened to assemble, so it already moved with batch composition under
        load.  After this it is ``ceil(max_len / granularity) * granularity`` --
        a function of the utterance alone, up to one bucket.

        ``lengths`` is returned unchanged; the valid extent is unaffected.

        Gated on the cache's *configuration* (``_enabled``), not on
        :attr:`enabled`: a run-time disable -- a capture OOM, an uncapturable
        forward -- turns capture off for the rest of the engine's life, and if it
        also stopped the padding, every utterance after that event would be
        decoded at ``max(lengths)`` instead of its bucket, i.e. differently from
        the same utterance before it.
        """
        if not self._enabled:
            return features, lengths
        t_active = int(features.size(1))
        t_bucket = self.frame_bucket(t_active)
        if t_bucket == t_active or t_bucket > self._max_frames:
            return features, lengths
        padded = features.new_zeros((features.size(0), t_bucket, features.size(2)))
        padded[:, :t_active].copy_(features)
        return padded, lengths

    @contextlib.contextmanager
    def deferring(self, defer: bool = True) -> Iterator[None]:
        """Within, a shape not captured yet runs eager instead of being captured.

        For a caller with requests waiting behind this forward; see the module's
        "Not while a backlog waits".  Replays are unaffected.  ``defer=False``
        is a no-op, so a caller can pass its condition straight in.
        """
        prev, self._defer = self._defer, bool(defer) or self._defer
        try:
            yield
        finally:
            self._defer = prev

    # ------------------------------------------------------------------
    # Replay
    # ------------------------------------------------------------------

    @torch.no_grad()
    def run(
        self,
        name: str,
        fn: ForwardFn,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Replay (or, lazily, first-capture) ``fn`` at this batch's bucketed shape.

        In startup mode a shape with no capture is never captured here.

        Returns ``None`` when the shape is not served by the cache, in which case
        the caller runs ``fn`` eagerly -- every such return is counted under one
        of the ``fallback_*`` attributes, never silent.

        The returned tensors are **clones**, safe to hold across later replays
        and captures.
        """
        if not self.enabled:
            # Counted, not silent: an engine whose captures were turned off after
            # the fact still has to say how much work took the eager path.
            if self._enabled:
                self.fallback_disabled += 1
            return None

        b_active, t_active = int(features.size(0)), int(features.size(1))
        b_bucket = self.pick_batch_bucket(b_active)
        t_bucket = self.frame_bucket(t_active)
        if b_bucket is None or t_bucket > self._max_frames:
            self.fallback_oversized += 1
            return None
        cap = self._max_padded_frames
        if cap is not None and b_bucket > b_active and b_bucket * t_bucket > cap:
            # Past ``cap`` the forward is GPU-bound: a padded row costs its full
            # share, while eager at the batch's own width costs no more than the
            # graph saves it.  Measured on U2++ / H100: replaying 49 rows at 64
            # (3520 frames) took 1.26x eager at 49, where at the bucket's own
            # width a replay is never slower.  The time axis is padded either
            # way (``pad_time``), so only the batch axis is weighed here.
            self.fallback_padding += 1
            return None

        key = (name, b_bucket, t_bucket)
        state = self._captured.get(key)
        if state is None and self._startup:
            self._count_startup_miss(key)
            return None
        if state is None:
            if key in self._failed:
                self.fallback_failed += 1
                return None
            if self._is_over_budget(key):
                self.fallback_budget += 1
                return None
            seen = self._seen.get(key, 0) + 1
            if seen < self._capture_after:
                self._seen[key] = seen
                self.fallback_cold += 1
                return None
            if self._defer:
                # Not counted as a sighting: the shape captures the first time it
                # is seen with no backlog, however often it was deferred.
                self.fallback_deferred += 1
                return None
            if len(self._captured) >= self._max_captures and not self._evict_one():
                self.fallback_saturated += 1
                if not self._refused:
                    self._refused = True
                    logger.info(
                        "offline forward graph cache full (%d shapes); further " "shapes run eager",
                        self._max_captures,
                    )
                return None
            self._seen.pop(key, None)
            if not self._capturable(name, fn, features, lengths, t_bucket):
                self.fallback_failed += 1
                return None
            state = self._capture(key, fn, features, lengths)
            if state is None:
                if self._is_over_budget(key):
                    self.fallback_budget += 1
                else:
                    self.fallback_failed += 1
                return None
            self._captured[key] = state
        else:
            self._captured.move_to_end(key)

        # Refill the static inputs.  Everything outside the live window is
        # zeroed: a padded row is not merely discarded output, because a stale
        # NaN in its ``V`` reaches valid rows through the attention epilogue.
        state.features[:b_active, :t_active].copy_(features)
        if t_active < t_bucket:
            state.features[:b_active, t_active:].zero_()
        if b_active < b_bucket:
            state.features[b_active:].zero_()
        state.lengths[:b_active].copy_(lengths)
        if b_active < b_bucket:
            # One frame, not zero: a length-0 row divides by its own frame count
            # in any mean-over-valid-frames op, and masks its every K position.
            state.lengths[b_active:].fill_(1)

        state.graph.replay()
        self.hits += 1
        self._useful_frames += b_active * t_active
        self._padded_frames += b_bucket * t_bucket
        return state.out[:b_active].clone(), state.out_lengths[:b_active].clone()

    def _count_startup_miss(self, key: Tuple[str, int, int]) -> None:
        """Count a startup-mode replay miss under the reason its shape has no graph."""
        reason = self._not_captured.get(key)
        if reason == "budget":
            self.fallback_budget += 1
        elif reason == "failed" or key in self._failed:
            self.fallback_failed += 1
        elif reason == "saturated":
            self.fallback_saturated += 1
        else:
            self.fallback_unplanned += 1

    # ------------------------------------------------------------------
    # Capture
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _capturable(
        self,
        name: str,
        fn: ForwardFn,
        features: torch.Tensor,
        lengths: torch.Tensor,
        t_bucket: int,
    ) -> bool:
        """Is ``fn`` capturable at all?  Answered once per forward, at ``B=1``.

        An aborted capture is not free and it is not recoverable: the bytes it
        allocated inside the capture's private pool stay unreachable for the life
        of the process (see :meth:`_retire_poisoned_pool`).  So the expensive
        question -- "can this forward be captured" -- must not be asked at the
        production batch width.  ``B=1`` at the same ``T`` answers it for the same
        cost per frame and 1/B the stranded memory, because what makes a forward
        uncapturable is a host read in its code, not its batch size.

        Measured on Nemotron offline (FastConformer, which reads a device value
        host-side): probing at ``B=1`` strands ~0.25 GiB and disables the cache,
        against 4.04 GiB for two aborted ``B=16`` attempts that captured nothing
        either way.

        The probe runs in a throwaway pool so a failure cannot poison the pool
        the real captures allocate from.
        """
        known = self._probed.get(name)
        if known is not None:
            return known
        b_probe = self._buckets[0]
        feat_dim = int(features.size(2))

        def _buffers(t: int):
            return (
                torch.zeros(b_probe, t, feat_dim, dtype=features.dtype, device=self._device),
                torch.full((b_probe,), t, dtype=lengths.dtype, device=self._device),
            )

        # Warm up *outside* the capture, so an encoder that refuses the tiny
        # shape (a subsampling minimum) raises here, for free, and we retry at
        # the caller's width rather than mistaking "too short" for "uncapturable".
        feats = lens = None
        for t_try in (min(self._granularity, t_bucket), t_bucket):
            feats, lens = _buffers(t_try)
            try:
                fn(feats, lens)
                break
            except Exception:
                feats = lens = None
        if feats is None or lens is None:
            # Neither width even runs eagerly; that is the caller's problem, not
            # a capture verdict, so leave the cache enabled and decline this shape.
            return False
        ok = True
        graph = None
        try:
            torch.cuda.synchronize(self._device)
            graph = torch.cuda.CUDAGraph()
            pool = torch.cuda.graph_pool_handle()
            ctx = torch.cuda.graph(graph, pool=pool)  # type: ignore[arg-type]
            with capture_guard(), tvm_ffi.use_torch_stream(ctx):
                fn(feats, lens)
            torch.cuda.synchronize(self._device)
        except Exception as exc:
            ok = False
            torch.cuda.synchronize(self._device)
            recover_from_failed_capture(self._device, pool)
            self._disabled = True
            logger.warning(
                "offline forward %s is not capturable (%s); offline graphs are "
                "off for this engine and forwards run eager",
                name,
                exc,
            )
        finally:
            if graph is not None and ok:
                try:
                    graph.reset()
                except Exception:  # pragma: no cover - teardown must not raise
                    pass
        self._probed[name] = ok
        return ok

    def _capture(
        self,
        key: Tuple[str, int, int],
        fn: ForwardFn,
        features: torch.Tensor,
        lengths: torch.Tensor,
        widest: int = 0,
    ) -> Optional[_Captured]:
        """Capture ``fn`` at ``key``'s shape; ``None`` when it was not captured.

        ``widest`` is the widest batch the caller will capture.  The buffers a
        capture grows are sized for it at this length, so a plan that starts at
        its longest length, as :meth:`plan` orders one, sizes them once.
        """
        name, b_bucket, t_bucket = key
        feat_dim = int(features.size(2))
        rows = max(b_bucket, int(widest))
        feats_buf, feats_key = self._io_view(
            "features",
            (b_bucket, t_bucket, feat_dim),
            features.dtype,
            hint=rows * t_bucket * feat_dim,
        )
        lens_buf, lens_key = self._io_view("lengths", (b_bucket,), lengths.dtype, hint=rows)
        # What a buffer of its own would start from: zeros, and every row at
        # the full bucket width, so the warm-up hits the same kernel tiles the
        # replays will.  Real lengths arrive with the first replay.
        feats_buf.zero_()
        feats_buf[: features.size(0), : features.size(1)].copy_(features)
        lens_buf.fill_(t_bucket)

        oom: Optional[str] = None
        try:
            # Warms up workspaces outside the capture, measures the bytes the
            # capture is about to add to the pool, and says what it returns.
            need, (out_meta, len_meta) = self._forward_bytes(fn, feats_buf, lens_buf)
            out_role, len_role = f"{name}.out", f"{name}.out_lengths"
            out_hint = math.prod(out_meta[0]) * rows // b_bucket
            len_hint = math.prod(len_meta[0]) * rows // b_bucket
            growth = self._io_growth(out_role, out_meta, out_hint) + self._io_growth(
                len_role, len_meta, len_hint
            )
            if not self._fits(key, need, growth):
                return None
            out_buf, out_key = self._io_view(out_role, *out_meta, hint=out_hint)
            out_len_buf, out_len_key = self._io_view(len_role, *len_meta, hint=len_hint)
            reserved = torch.cuda.memory_reserved(self._device)
            graph = self._record(fn, feats_buf, lens_buf, out_buf, out_len_buf)
            grown = max(0, int(torch.cuda.memory_reserved(self._device)) - int(reserved))
        except torch.cuda.OutOfMemoryError as exc:
            # Kept as text only: the traceback holds the failed graph and every
            # tensor the capture allocated, and the pool cannot be handed back
            # while anything does.
            oom = str(exc)
        except Exception as exc:  # pragma: no cover - capture is best-effort
            # Most often a host read inside the forward (``.item()`` /
            # ``.tolist()``) invalidating the capture stream: a data-dependent
            # output extent is not capturable at a fixed shape, and the honest
            # response is to run it eagerly and say so.
            self._failed.add(key)
            torch.cuda.synchronize(self._device)
            recover_from_failed_capture(self._device, self._pool)
            self._retire_poisoned_pool()
            logger.warning(
                "offline forward graph capture failed for %s B=%d T=%d (%s); "
                "this shape runs eager",
                name,
                b_bucket,
                t_bucket,
                exc,
            )
            self.capture_failures += 1
            if self.capture_failures >= self._max_capture_failures and not self._captured:
                # Nothing has ever captured, so the forward itself is not
                # capturable (a host read, a data-dependent extent) and every
                # further shape would abort the same way -- each stranding its
                # warm-up allocation.  Measured on Nemotron offline: two aborted
                # shapes, zero captures, 3.24 GiB gone.
                self._disabled = True
                logger.warning(
                    "offline forward graph capture failed %d times with nothing "
                    "captured; offline graphs are off for this engine",
                    self.capture_failures,
                )
            return None
        if oom is not None:
            # Past the ``except`` block, so the traceback -- and with it the
            # failed graph, which only ``_record``'s frame held -- is gone.
            self._disable_after_oom(key, oom)
            return None

        self.captures += 1
        self.pool_bytes += grown
        logger.info(
            "captured offline forward: %s B=%d T=%d (+%.2f GiB; %d shapes live, %.2f GiB "
            "pool, %.2f GiB static I/O)",
            name,
            b_bucket,
            t_bucket,
            grown / float(1024**3),
            len(self._captured) + 1,
            self.pool_bytes / float(1024**3),
            self.io_bytes / float(1024**3),
        )
        return _Captured(
            graph=graph,
            features=feats_buf,
            lengths=lens_buf,
            out=out_buf,
            out_lengths=out_len_buf,
            nbytes=grown,
            io_keys=(feats_key, lens_key, out_key, out_len_key),
        )

    def _evict_one(self) -> bool:
        """Release the least recently replayed capture; ``False`` if eviction is off.

        ``CUDAGraph.reset`` hands the capture's blocks back to the shared pool,
        where the next capture can reuse them; the pool itself is not returned to
        the driver, so ``pool_bytes`` is an upper bound on what the pool holds
        rather than what a new capture will add.
        """
        if not self._evict_lru or not self._captured:
            return False
        key, state = self._captured.popitem(last=False)
        try:
            state.graph.reset()
        except Exception:  # pragma: no cover - teardown must not raise
            logger.debug("offline graph reset failed during eviction", exc_info=True)
        self.pool_bytes = max(0, self.pool_bytes - int(state.nbytes))
        del state
        self._refresh_io_bytes()
        self.evictions += 1
        logger.debug("evicted offline forward graph %s B=%d T=%d", *key)
        return True

    def _record(
        self,
        fn: ForwardFn,
        features: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
        out_lengths: torch.Tensor,
    ) -> "torch.cuda.CUDAGraph":
        """Capture one forward into the cache's pool, writing into ``out`` / ``out_lengths``.

        The outputs land in the shared buffers inside the graph: written there
        by a forward that takes ``out=``, copied there otherwise.  Either way
        the forward's own outputs are ordinary pool blocks, which the next
        capture reuses once this one ends; held instead, they were 98 % of the
        pool (U2++: 7.34 of 7.47 GiB at B=32 over 55 lengths).  The copy costs
        what it moves -- 0.22 ms of a 14.7 ms U2++ forward at B=32, 35 s --
        which is why the CTC head writes its log-probs in place instead.

        Its own frame, so that when the capture raises, the graph and its
        context are referenced only by the traceback and die with it.
        """
        graph = torch.cuda.CUDAGraph()
        # ``tvm_ffi.use_torch_stream`` is what records a TVM-FFI kernel launch
        # into the graph rather than letting it escape to the default stream.
        # torch types the pool handle as an opaque ``_POOL_HANDLE``; the engine
        # passes the ``(int, int)`` tuple it actually is.
        ctx = torch.cuda.graph(graph, pool=self._pool)  # type: ignore[arg-type]
        with capture_guard(), tvm_ffi.use_torch_stream(ctx):
            if _takes_out(fn):
                got, got_lengths = cast(Callable[..., Any], fn)(features, lengths, out=out)
            else:
                got, got_lengths = fn(features, lengths)
            # ``copy_`` broadcasts and casts without a word, so a forward whose
            # output differs from its warm-up's must fail here, not replay.
            for src, dst in ((got, out), (got_lengths, out_lengths)):
                if src.shape != dst.shape or src.dtype != dst.dtype:
                    raise RuntimeError(
                        f"offline forward returned {tuple(src.shape)} {src.dtype} under "
                        f"capture, {tuple(dst.shape)} {dst.dtype} in its warm-up"
                    )
            if got.data_ptr() != out.data_ptr() or got.stride() != out.stride():
                out.copy_(got)  # it did not take ``out=``, or did not honour it
            out_lengths.copy_(got_lengths)
            del got, got_lengths
        torch.cuda.synchronize(self._device)
        return graph

    def _disable_after_oom(self, key: Tuple[str, int, int], reason: str) -> None:
        """Turn the cache off after a capture ran out of memory, and free its pool.

        Capture OOM is a fact about the process, not about this shape.  A cache
        that is off never replays, so the captures it already holds would only
        take memory from the eager forwards that now serve every shape.  They
        used to stay resident: 24.3 GiB on a Nemotron engine, while every
        ``B=64`` eager micro-batch after it was rejected for OOM.
        """
        name, b_bucket, t_bucket = key
        self._disabled = True
        recover_from_failed_capture(self._device, self._pool)
        self._pool = None
        held_gib = self.pool_bytes / float(1024**3)
        released = self._release_captures()
        gc.collect()
        torch.cuda.empty_cache()
        logger.warning(
            "offline forward graph capture ran out of memory at %s B=%d T=%d (%s); "
            "offline graphs are off for this engine, forwards run eager, and the %d "
            "shape(s) already captured (%.2f GiB) are released",
            name,
            b_bucket,
            t_bucket,
            reason,
            released,
            held_gib,
        )

    # ------------------------------------------------------------------
    # Memory bound
    # ------------------------------------------------------------------

    def _forward_bytes(
        self, fn: ForwardFn, features: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[int, Tuple[_Meta, _Meta]]:
        """Run ``fn`` once eagerly; return the bytes it took from the driver, and
        the shape and dtype of each of its two outputs.

        The cache is emptied first, so the forward cannot reuse blocks an earlier
        one left cached and has to reserve all of its working memory.  A capture
        into a private pool starts from nothing in the same way.  On Nemotron at
        B=64 the two agree to 0.01 GiB at every length measured.  At small sizes
        they differ by tens of MiB, in either direction.  A small forward fits
        part of itself into segments that still hold live tensors, so the figure
        reads low.  A forward that is the first user of a library workspace (say,
        cuBLAS on a stream) pays for it here, and the capture then reuses it, so
        the figure reads high.  So does a forward that writes its output in
        place under capture (``out=``): the warm-up allocates that output, the
        capture does not.  :data:`MIN_ACTIVATION_RESERVE_BYTES` covers the low
        side, and reading high only refuses a capture early.
        """
        torch.cuda.synchronize(self._device)
        torch.cuda.empty_cache()
        before = int(torch.cuda.memory_reserved(self._device))
        out, out_lengths = fn(features, lengths)
        torch.cuda.synchronize(self._device)
        need = max(0, int(torch.cuda.memory_reserved(self._device)) - before)
        return need, ((tuple(out.shape), out.dtype), (tuple(out_lengths.shape), out_lengths.dtype))

    def _fits(self, key: Tuple[str, int, int], need: int, io_growth: int = 0) -> bool:
        """Keep a capture only if the eager forwards keep room to run.

        ``need`` is what the capture adds to the pool (see
        :meth:`_forward_bytes`), and ``io_growth`` what the shared output
        buffers must grow by to hold it -- counted once, when they grow, not per
        capture.  Any shape the cache does not serve runs eager at up to the size
        of the largest forward measured so far.  That includes this one, and
        every shape refused before it.  The reserve is that size times
        ``eager_reserve_factor``, the same margin
        :class:`~oasr.engine.memory.MemoryProfile` keeps above its probe.
        """
        name, b_bucket, t_bucket = key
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
        self._over_budget.setdefault(name, []).append((b_bucket, t_bucket, time.monotonic()))
        log = logger.debug if self._logged_budget else logger.info
        self._logged_budget = True
        gib = float(1024**3)
        log(
            "offline forward graph at %s B=%d T=%d would add %.2f GiB to a %.2f GiB "
            "pool and leave %.2f GiB free, below the %.2f GiB reserved for eager "
            "forwards; it and every shape at least as wide and as long run eager",
            name,
            b_bucket,
            t_bucket,
            need / gib,
            self.pool_bytes / gib,
            (free - need) / gib,
            reserve / gib,
        )
        return False

    def _is_over_budget(self, key: Tuple[str, int, int]) -> bool:
        """Whether a refused shape at most as wide and as long as ``key`` exists.

        Memory a forward needs does not shrink as the batch widens or the
        utterances get longer.  Once a shape is refused, any shape that dominates
        it would be refused too.  Answering that here skips the warm-up forward
        that would otherwise be spent finding out.
        """
        name, b_bucket, t_bucket = key
        refused = self._over_budget.get(name)
        if not refused:
            return False
        # Memory changes: another tenant leaves, a burst's allocations are
        # freed.  A refusal is a fact about that moment, so it expires and the
        # shape is measured again rather than running eager for good -- an
        # engine that started next to a full GPU otherwise never captured.
        now = time.monotonic()
        live = [r for r in refused if now - r[2] < BUDGET_RETRY_S]
        if len(live) != len(refused):
            self._over_budget[name] = live
        return any(b_bucket >= b and t_bucket >= t for b, t, _ in live)

    # ------------------------------------------------------------------
    # Pre-warm
    # ------------------------------------------------------------------

    @torch.no_grad()
    def prewarm(
        self,
        name: str,
        fn: ForwardFn,
        feat_dim: int,
        dtype: torch.dtype,
        shapes: Sequence[Tuple[int, int]],
        keep_free_bytes: int = 0,
    ) -> int:
        """Capture ``(B, T)`` shapes ahead of traffic, in the order given; returns the count.

        Each shape is mapped to its bucket first.  :meth:`plan` gives the order
        that degrades best when memory runs out.

        Inline capture costs a warm-up forward plus the capture itself, which
        lands on whichever request happens to arrive first -- in streaming that
        is measurable as a p99 tail well above p50.  Offline absorbs it into one
        slow batch instead, but a latency-sensitive deployment can pay it at
        construction.  In startup mode this is the only place the cache
        captures, and every planned shape it does not capture is recorded with
        its reason, which :meth:`run` counts each miss under.

        ``keep_free_bytes`` is left free on top of the eager reserve: memory
        another budget was promised but has not allocated yet, such as an AR
        decoder's KV ceiling.  Capturing into it would succeed now and run that
        consumer out of memory later.
        """
        if not self.enabled:
            return 0
        t_start = time.perf_counter()
        self._keep_free_bytes = max(0, int(keep_free_bytes))
        keys: List[Tuple[str, int, int]] = []
        for b, t in shapes:
            b_bucket = self.pick_batch_bucket(int(b))
            t_bucket = self.frame_bucket(int(t))
            if b_bucket is None or t_bucket > self._max_frames:
                continue
            key = (name, b_bucket, t_bucket)
            if key not in keys:
                keys.append(key)
        taken = 0
        # The plan's widest batch sizes the shared buffers.  Its longest shape
        # comes first, so they are allocated once, for every capture to come.
        widest = max((k[1] for k in keys), default=0)
        try:
            # Ask "can this forward be captured at all" once, at the narrowest
            # width, before any production-width attempt can strand its warm-up.
            if keys:
                t_probe = min(k[2] for k in keys)
                self._capturable(
                    name,
                    fn,
                    torch.zeros(1, 1, int(feat_dim), dtype=dtype, device=self._device),
                    torch.ones(1, dtype=torch.int32, device=self._device),
                    t_probe,
                )
            for key in keys:
                if key in self._captured:
                    continue
                _, b_bucket, t_bucket = key
                if not self.enabled:
                    self._not_captured[key] = "disabled"
                    continue
                if key in self._failed:
                    self._not_captured[key] = "failed"
                    continue
                if self._is_over_budget(key):
                    self._not_captured[key] = "budget"
                    continue
                if len(self._captured) >= self._max_captures:
                    self._not_captured[key] = "saturated"
                    continue
                probe = torch.zeros(
                    b_bucket, t_bucket, int(feat_dim), dtype=dtype, device=self._device
                )
                lens = torch.full((b_bucket,), t_bucket, dtype=torch.int32, device=self._device)
                state = self._capture(key, fn, probe, lens, widest=widest)
                del probe, lens
                if state is None:
                    if not self.enabled:
                        self._not_captured[key] = "disabled"
                    elif self._is_over_budget(key):
                        self._not_captured[key] = "budget"
                    else:
                        self._not_captured[key] = "failed"
                    continue
                self._not_captured.pop(key, None)
                self._captured[key] = state
                taken += 1
        finally:
            self._keep_free_bytes = 0
        elapsed = time.perf_counter() - t_start
        self.planned += len(keys)
        self.startup_capture_s += elapsed
        self._log_plan(name, keys, taken, elapsed)
        return taken

    def _log_plan(
        self, name: str, keys: Sequence[Tuple[str, int, int]], taken: int, elapsed: float
    ) -> None:
        """One line for the plan: what was captured, and what was not and why.

        A warning when anything planned went without, because in startup mode
        that shape runs eager for the life of the process.
        """
        if not keys:
            return
        missing: Dict[str, List[Tuple[int, int]]] = {}
        for key in keys:
            if key not in self._captured:
                reason = self._not_captured.get(key, "failed")
                missing.setdefault(reason, []).append((key[1], key[2]))
        widths = sorted({k[1] for k in keys})
        lengths = sorted({k[2] for k in keys})
        summary = (
            f"offline graphs ({self.capture_mode}, {name}): captured {taken} of {len(keys)} "
            f"planned shapes (B {widths}, T {lengths[0]}-{lengths[-1]} frames) in "
            f"{elapsed:.1f} s; pool {self.pool_bytes / float(1024**3):.2f} GiB, "
            f"static I/O {self.io_bytes / float(1024**3):.2f} GiB"
        )
        if not missing:
            logger.info(summary)
            return
        parts = []
        for reason, shapes in sorted(missing.items()):
            smallest = min(shapes, key=lambda s: (s[0] * s[1], s))
            parts.append(f"{len(shapes)} {reason} (smallest B={smallest[0]} T={smallest[1]})")
        after = "run eager" if self._startup else "capture on first use if they can"
        logger.warning("%s; not captured, and will %s: %s", summary, after, ", ".join(parts))


__all__ = [
    "CAPTURE_MODES",
    "DEFAULT_FRAME_GRANULARITY",
    "ENCODE",
    "FUSED",
    "GraphedOfflineForward",
    "STARTUP_WIDEST_BUCKET",
    "resolve_batch_buckets",
]
