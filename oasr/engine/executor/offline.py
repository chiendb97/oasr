# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Executor for offline batch inference.

Runs a scheduled offline batch to completion: the scheduler partitions the
batch into encoder micro-batches (:meth:`Scheduler.split_offline_batch` — plain
length-bucketed chunks, padded-frame chunks, or gapless sequence-packed rows),
and this executor runs each one on the default stream — batched GPU fbank
(:func:`oasr.features.batched.batched_fbank` / ``mfcc``) → encoder forward → CTC
decode → finalise.

Pipelining *within* a tick buys nothing: a tick never has more than one
micro-batch, because the frame and count budgets are applied by
``schedule_offline`` when it selects the batch, so ``split_offline_batch``
returns it whole.  Built and measured at **0.999x**, with ``offline.finalize``
instrumented to show why — the host tail it would have hidden is ~20 us.

The GPU-idle stretch a profile shows at the "micro-batch boundary" is really the
*tick* boundary: batch selection and collation, ahead of the forward, with
nothing queued for the GPU.  ``offline_collate_prefetch`` is what addresses it —
the next micro-batch is selected and collated on a side stream *after* this
one's forward is issued, so both land in the window where the GPU is busy
(:meth:`OfflineExecutor._step_prefetched`).

Batch *selection* and *partitioning* both live in the scheduler; this class owns
only execution.  Sequence packing flips the forward call from the padded
``forward_offline`` to the gapless varlen ``forward_offline_packed`` — the
decode + finalise tail is identical for both.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    ClassVar,
    ContextManager,
    Deque,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
)

import numpy as np
import torch

from oasr.cache import DecoderKvExhausted
from oasr.utils.nvtx import nvtx_pop, nvtx_push

from .. import health, metrics as m
from ..decode.base import EncodeOutput
from ..request import Request, RequestOutput, RequestState
from ..scheduler import Scheduler
from .base import Executor

logger = logging.getLogger(__name__)

#: Clean micro-batches at a reduced width before it doubles back (``_note_width``).
OOM_RECOVERY_BATCHES = 100

#: Consecutive ticks that may skip admission because the decode budget was spent.
#: Bounds how long a saturated decode pool can defer new prefills; past this the
#: next tick admits regardless, so admission cannot starve indefinitely.
_MAX_SKIPPED_ADMITS = 8

#: The narrowest batch :meth:`OfflineExecutor._pipeline_share` splits a packed
#: load into.  Below it a split costs more per-tick host work than the overlap
#: it buys, and the selection takes the whole queue instead: measured on U2++,
#: 16 closed-loop clients ran 1.07x faster as one batch than as two of 8, and
#: 32 ran 1.30x faster as three of 11 than taking the queue whole.
_PIPELINE_MIN_ROWS = 8


@dataclass
class _StagedBatch:
    """One micro-batch whose features are built but whose forward has not run.

    ``ready`` is recorded on the collate stream after the fbank; the main stream
    waits on it before the forward, and ``features`` / ``lengths`` are
    ``record_stream``-ed onto the main stream so the caching allocator cannot
    recycle them out from under a copy the collate stream has not finished.
    ``None`` on CPU and whenever the prefetch is off, where the collate ran on
    the main stream and needs no hand-off.
    """

    chunk: List[Request]
    features: torch.Tensor
    lengths: torch.Tensor
    order: Optional[List[int]] = None
    ready: Optional["torch.cuda.Event"] = None


@dataclass
class _InflightDecode:
    """One micro-batch forwarded and decoded on the device, read-back pending.

    ``collect`` waits for the read-back and returns the decode outputs; the
    staged batch rides along because failure isolation re-runs rows against its
    features, and it holds them until the collect is done.
    """

    staged: _StagedBatch
    collect: Callable[[], List[RequestOutput]]


class OfflineExecutor(Executor):
    """Execute scheduled offline batches as sequential micro-batches.

    See :class:`oasr.engine.executor.base.Executor` for the per-tick
    protocol.  Each ``step()`` pulls a batch from the scheduler, asks it to
    partition the batch into micro-batches, and runs them back-to-back
    (fbank → forward → decode → finalise), returning one final output per
    request.

    With ``offline_collate_prefetch`` (one-shot families, CUDA) the tick is
    pipelined instead: it forwards the micro-batch collated during the previous
    tick and collates the next one on a side stream while that forward runs, so
    batch selection and the fbank stop sitting in front of an idle GPU.  One
    micro-batch of *features* is then in flight between ticks — ``_staged``,
    with ``_queued`` holding any further chunks of the same scheduled batch.

    With ``enable_packing=True`` the scheduler partitions by a packed frame
    budget and the forward runs each micro-batch as one gapless row
    (``forward_offline_packed``): no layer computes a padded frame, and no
    utterance reads another's.  It plans its row from :meth:`_host_lengths`;
    with offline graphs on, a CUDA graph per token bucket serves it
    (:class:`~oasr.engine.packed_graph.PackedOfflineGraphs`).  A decode family or
    an encoder that packing does not serve
    (:func:`~oasr.engine.model_runner.packs_offline`) keeps the padded forward.
    """

    streaming: ClassVar[bool] = False

    #: Class-level defaults, not only ``__init__`` assignments, for the reason
    #: ``StreamingExecutor._vad`` is one: the tests build executors minimally,
    #: and an attribute that exists only after a full construction would turn
    #: "overlap is off" into an ``AttributeError`` on the paths they exercise.
    _decode_overlap: bool = False
    _inflight: Optional[_InflightDecode] = None
    #: Requests aborted after their micro-batch was collated (staged or in
    #: flight), keyed by identity: the batch runs as formed and their outputs
    #: are withheld (:meth:`_drop_abandoned`).  Created on first use.
    _abandoned: Optional[Dict[int, Request]] = None
    #: Width backoff after an out-of-memory micro-batch; ``None`` until one.
    #: The next batches are formed at most this many rows wide, and the cap
    #: doubles back after :data:`OOM_RECOVERY_BATCHES` clean ones at it
    #: (:meth:`_note_width`).  The streaming executor has had the same for its
    #: forward; offline formed the next batch at the width that had just failed.
    _oom_cap: Optional[int] = None
    _oom_clean: int = 0

    def __init__(
        self,
        *,
        scheduler: Scheduler,
        input_processor,
        model_runner,
        output_processor,
        device: torch.device,
        enable_packing: bool = False,
        decode_steps_per_tick: int = 32,
        max_decode_slots: Optional[int] = None,
        decode_kv_budget_gib: Optional[float] = None,
        max_tick_ms: float = 0.0,
        decode_admit_window_ms: float = 0.0,
        max_batch_size: int = 32,
        collate_prefetch: bool = True,
        decode_overlap: bool = True,
        defer_captures_when_backlogged: bool = True,
        metrics: Optional[m.EngineMetrics] = None,
    ) -> None:
        if metrics is not None:
            self._metrics = metrics
        self._scheduler = scheduler
        self._inp = input_processor
        self._mr = model_runner
        self._op = output_processor
        self._device = device
        # Selects the forward variant in :meth:`_run_stage`; the scheduler's
        # partitioner reads the same flag off ``EngineConfig`` to emit packed
        # rows, so the two stay consistent for the engine's lifetime.
        self._enable_packing = bool(enable_packing)
        # Incremental requests remain pending across ticks. Step and time budgets
        # bound each tick; the slot cap gates admission. One-shot strategies ignore
        # these controls.
        self._decode_steps_per_tick = int(decode_steps_per_tick)
        self._max_decode_slots = max_decode_slots
        self._decode_kv_budget_gib = decode_kv_budget_gib
        self._max_tick_ms = float(max_tick_ms)
        # AR admission coalescing: hold a thin waiting queue briefly so
        # near-simultaneous arrivals prefill as one decode batch (see
        # :meth:`_batch_wide_enough`).  ``0`` disables.
        self._decode_admit_window_ms = float(decode_admit_window_ms)
        self._max_batch_size = int(max_batch_size)
        self._defer_captures = bool(defer_captures_when_backlogged)
        self._pending: Dict[str, Request] = {}
        # Avoid prefill after a fully spent decode budget, but force admission
        # after a bounded number of skips to prevent starvation.
        self._skipped_admits = 0
        # One-shot collate prefetch uses a side stream so main-stream decode
        # readback cannot serialize it.
        self._prefetch = bool(collate_prefetch) and device.type == "cuda"
        self._collate_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=device) if self._prefetch else None
        )
        #: Micro-batches selected and partitioned but not yet collated.
        self._queued: Deque[Tuple[List[Request], Optional[List[int]]]] = deque()
        #: The one micro-batch collated ahead and waiting for its forward.
        self._staged: Optional[_StagedBatch] = None
        #: Completion of the most recent collate, gating reuse of its staging.
        self._collate_done: Optional[torch.cuda.Event] = None
        #: Queue a family's decode read-back and collect it next tick, once that
        #: tick's forward is queued (see :meth:`_step_prefetched`).  Rides on the
        #: prefetch pipeline, which is what stages that next forward's features.
        self._decode_overlap = bool(decode_overlap) and self._prefetch
        #: The micro-batch whose decode read-back is queued but not yet read.
        self._inflight: Optional[_InflightDecode] = None
        #: Rows of the batch whose read-back waits on the forward being issued:
        #: :meth:`_step_prefetched` has taken it off ``_inflight`` by then.
        self._rows_behind = 0
        #: Rows of that forward itself, which is off ``_staged`` by the time
        #: :meth:`_stage_next` selects the batch after it.
        self._rows_forwarding = 0

    # ------------------------------------------------------------------
    # Executor ABC
    # ------------------------------------------------------------------

    def admit(self, request: Request) -> None:
        """Prepare an offline request and enqueue it for batching."""
        self._inp.prepare_offline(request)
        self.admit_prepared(request)

    def admit_prepared(self, request: Request) -> None:
        """Enqueue a request whose ``prepare_offline`` has already run.

        The ``overlap_admit`` prep thread runs the prep.  It must still come
        through here rather than straight into the scheduler, or the audio it
        carries is never counted.
        """
        if request.audio is not None and request.sample_rate:
            # After ``prepare_offline`` this is a 1-D float32 CPU waveform, so
            # the duration is exact rather than derived from a frame estimate.
            # ``.shape[-1]`` rather than ``.numel()``: the field is declared as
            # tensor-or-ndarray and only one of the two has ``numel``.
            n = int(request.audio.shape[-1])
            self._metrics.incr(m.AUDIO_SECONDS, n / request.sample_rate)
        self._scheduler.add_request(request)

    def feed_chunk(
        self,
        request_id: str,
        chunk: Union[torch.Tensor, "np.ndarray"],
        is_last: bool = False,
    ) -> None:
        raise NotImplementedError(
            "OfflineExecutor does not accept streaming audio chunks. "
            "Set service_mode='streaming' if you need feed_chunk."
        )

    def abort(self, request_id: str) -> None:
        """Drop a request wherever the executor holds it.

        From the in-flight pending pool (incremental strategies), releasing its
        decoder state via ``free_session``; from the prefetch pipeline
        (:meth:`_abort_in_pipeline`); else from the scheduler's waiting queue.
        One-shot offline requests don't allocate a per-stream cache, so there
        is nothing else to free.
        """
        req = self._pending.pop(request_id, None)
        if req is not None:
            self._op.strategy.free_session(req)
            req.state = RequestState.FINISHED
            return
        if self._abort_in_pipeline(request_id):
            return
        self._scheduler.abort_request(request_id)

    def _abort_in_pipeline(self, request_id: str) -> bool:
        """Abort a request the prefetch pipeline carries; ``False`` if it carries none.

        The pipeline holds rows across ticks that have already left the
        scheduler -- selected (``_queued``), collated (``_staged``) or decoding
        (``_inflight``) -- so an abort that asked only the scheduler missed them,
        and the cancelled request was forwarded, decoded and returned anyway.  A
        row not yet collated is removed from its micro-batch, which then never
        spends the GPU on it.  One already collated runs with its batch (its
        features are part of a padded tensor), and its output is withheld.
        """
        for i, (chunk, order) in enumerate(self._queued):
            for j, req in enumerate(chunk):
                if req.request_id != request_id:
                    continue
                req.state = RequestState.FINISHED
                rest = chunk[:j] + chunk[j + 1 :]
                if rest:
                    self._queued[i] = (rest, None if order is None else order[:j] + order[j + 1 :])
                else:
                    del self._queued[i]
                return True
        carried = []
        if self._staged is not None:
            carried.append(self._staged.chunk)
        if self._inflight is not None:
            carried.append(self._inflight.staged.chunk)
        abandoned = self._abandoned if self._abandoned is not None else {}
        for chunk in carried:
            for req in chunk:
                if req.request_id == request_id and id(req) not in abandoned:
                    abandoned[id(req)] = req
                    self._abandoned = abandoned
                    return True
        return False

    def _drop_abandoned(self, outputs: List[RequestOutput]) -> List[RequestOutput]:
        """Withhold this tick's outputs of requests aborted after their collate.

        By identity, not request id: an id can be reused, and a new request
        under an aborted one's id must still get its output.  A request's batch
        is finalised (or rejected) and returned in one tick, so an abandoned
        request whose ``output`` is set has it among *outputs*.
        """
        if not self._abandoned:
            return outputs
        withheld = set()
        for key, req in list(self._abandoned.items()):
            if req.output is not None:
                withheld.add(id(req.output))
                del self._abandoned[key]
        if not withheld:
            return outputs
        return [out for out in outputs if id(out) not in withheld]

    def shutdown(self) -> None:
        """Release in-flight incremental decode state.

        Requests parked by an ``incremental`` strategy hold decoder-KV buffers
        (dense, capacity-preallocated for the speech-LLM path), so dropping the
        pool without telling the strategy leaks them until the next GC pass.
        One-shot strategies never park and this is a no-op for them.
        """
        strategy = self._op.strategy
        for req in list(self._pending.values()):
            try:
                strategy.free_session(req)
            except Exception:  # pragma: no cover - defensive
                pass
            req.state = RequestState.FINISHED
        self._pending.clear()
        # Rows the prefetch pipeline is carrying have left the scheduler queue
        # and are referenced only here; dropping the executor without clearing
        # them strands both the requests and the staged feature tensor.
        self._queued.clear()
        self._staged = None
        self._inflight = None
        self._abandoned = None

    def step(self) -> List[RequestOutput]:
        """One engine tick, always bounded work.

        One-shot strategies (CTC / WFST / transducer / rescoring): pull a
        batch and run it to completion — unchanged.  Incremental strategies
        (AED / LLM): first advance every pending request within the tick budget
        (``decode_steps_per_tick`` steps *and* ``max_tick_ms`` of wall clock),
        then — if the budget wasn't spent and decode slots remain — admit +
        encode + prefill one new batch.
        """
        outputs: List[RequestOutput] = []
        strategy = self._op.strategy
        budget_spent = False
        if strategy.incremental and strategy.has_pending():
            outputs, budget_spent = self._advance_pending()
        if self._prefetch and not strategy.incremental:
            # One-shot families run the pipelined tick: forward the micro-batch
            # collated last tick, then collate the next one while the GPU is
            # busy with it.  Incremental families keep the serial path — their
            # admission is gated on decode slots the in-flight batch has not
            # released yet, so prefetching would size the next batch against a
            # slot count that is about to change.
            outputs.extend(self._step_prefetched())
            return outputs
        if self._may_admit(budget_spent) and self._batch_wide_enough() and self._admission_open():
            # Cap the batch at the decode slots actually free.  ``_admission_open``
            # only answers "is there *a* slot"; without this limit a tick with one
            # free slot would still pull a full ``max_batch_size`` batch and
            # prefill all of it, overshooting ``max_decode_slots`` by up to
            # ``max_batch_size - 1`` requests' worth of decoder KV — an OOM path,
            # not a slowdown, since prefill preallocates per row.
            batch = self._scheduler.schedule_offline(
                limit=self._admission_limit(), backlog=self._offline_backlog()
            )
            outputs.extend(self.run(batch))
        return outputs

    def reject_prep(
        self, request: Request, exc: BaseException, *, stage: str = "offline_prep"
    ) -> RequestOutput:
        """Terminal output for a request whose admission-thread prep raised.

        ``overlap_admit``'s prep (``stage="offline_prep"``) or the offline
        detector of ``vad.mode="segment"`` (``"vad"``).  Done on the admitting
        thread, the same exception would reach the caller; on a prep thread the
        caller already holds the id, so this output is the only way to tell them.
        """
        health.raise_if_device_died(
            exc, "a request's preparation failed", getattr(self, "_device", None)
        )
        return self._reject(request, f"{type(exc).__name__}: {exc}", stage=stage)

    def _reject(self, request: Request, reason: str, stage: str = "unknown") -> RequestOutput:
        """Terminal output for a request the executor could not run.

        Marked ``finished`` with ``finish_reason="error"`` so the caller sees a
        result instead of waiting on a request that will never run; the serving
        layer maps the empty transcript + reason onto its error envelope, and
        ``stage`` becomes the label on ``oasr_requests_failed_total``.
        """
        request.state = RequestState.FINISHED
        out = RequestOutput(
            request_id=request.request_id,
            text="",
            tokens=[[]],
            finished=True,
            finish_reason="error",
            error_stage=stage,
        )
        request.output = out
        logger.debug("rejected request %s at %s: %s", request.request_id, stage, reason)
        return out

    def _admission_limit(self) -> Optional[int]:
        """Rows the next batch may have, or ``None`` for no limit but the scheduler's.

        The decode slots free right now, for an incremental family.  One-shot
        families finalise within the tick that admits them, so they hold no
        slots and are bounded by ``max_batch_size`` alone -- and, like every
        family, by the width backoff after an out-of-memory batch.
        """
        strategy = self._op.strategy
        limits = []
        if self._oom_cap is not None:
            # Narrower after an out-of-memory batch, whatever the family.
            limits.append(self._oom_cap)
        if not strategy.incremental:
            return min(limits) if limits else None
        if self._max_decode_slots is not None:
            limits.append(max(0, int(self._max_decode_slots) - len(self._pending)))
        rows_by_bytes = self._rows_within_kv_budget(strategy)
        if rows_by_bytes is not None:
            limits.append(rows_by_bytes)
        return min(limits) if limits else None

    def _rows_within_kv_budget(self, strategy) -> Optional[int]:
        """Rows still affordable under ``decode_kv_budget_gib``, or ``None``.

        Budgeting by request count does not bound decoder-KV memory: the
        footprint of a row is its position budget times the model's per-token
        rate, and prefill preallocates all of it up front.  Returns ``None``
        when either the budget or the model's per-row footprint is unknown, so
        an unmeasurable model keeps today's slot-only behaviour rather than
        being throttled by a guess.

        A strategy that counts its own rows (``kv_admissible_rows``: the AR
        families admitting by expected length, which swap rows out when they
        outgrow it) answers for the rows in flight.  One prefill is still held
        to the rows the budget fits at their ceilings, because that is how many
        rows' prefill memory the budget reserved (``derive_decode_kv_budget``).
        """
        budget_gib = self._decode_kv_budget_gib
        per_row = strategy.kv_bytes_per_row() if budget_gib else None
        total = int(budget_gib * (1024**3)) if budget_gib else 0
        own = getattr(strategy, "kv_admissible_rows", None)
        rows = own() if callable(own) else None
        if rows is not None:
            return min(int(rows), total // int(per_row)) if per_row else int(rows)
        if not per_row:
            return None
        in_flight = len(self._pending) * int(per_row)
        return max(0, (total - in_flight) // int(per_row))

    def _batch_wide_enough(self) -> bool:
        """Whether the waiting queue should be prefilled now, or held to widen.

        Only for incremental strategies, and only when
        ``EngineConfig.decode_admit_window_ms`` is set.  An AR decoder step is
        weight-read bound, so two decode groups cost roughly twice one group of
        the same total rows — total forwards is the sum over groups of each
        group's step count.  The strategy now merges groups after the fact
        (``IncrementalArStrategy._absorb``), so this window is no longer what
        saves those forwards; what it still saves is the merge's copy and one
        encoder + prefill pass per extra arrival.

        Holds until either the queue reaches ``max_batch_size`` or the oldest
        waiting request has waited out the window.
        """
        window_ms = self._decode_admit_window_ms
        if window_ms <= 0 or not self._op.strategy.incremental:
            return True
        n_waiting = self._scheduler.num_waiting_offline
        if n_waiting == 0:
            return True  # nothing to hold
        if n_waiting >= self._max_batch_size:
            return True  # as wide as the engine will ever forward
        oldest = self._scheduler.oldest_offline_wait()
        return oldest is None or (oldest * 1000.0) >= window_ms

    def _may_admit(self, budget_spent: bool) -> bool:
        """Whether this tick should also prefill a new batch.

        Prefill is unbudgeted and the largest single blob in a tick, so a tick
        that already spent its decode budget skips it — otherwise the tick bound
        is ``budget + prefill`` and the deadline buys nothing.  Bounded skipping:
        after ``_MAX_SKIPPED_ADMITS`` consecutive skips a batch is admitted
        regardless, so a steady stream of long generations cannot starve
        admission indefinitely.
        """
        if not budget_spent:
            self._skipped_admits = 0
            return True
        if self._skipped_admits >= _MAX_SKIPPED_ADMITS:
            self._skipped_admits = 0
            return True
        self._skipped_admits += 1
        return False

    def has_pending(self) -> bool:
        # ``_staged`` / ``_queued`` are rows the scheduler has already handed
        # over: invisible to ``num_waiting_offline`` and not parked in
        # ``_pending``, so without them a drain loop would exit one tick before
        # the pipeline it filled had run.
        return (
            self._scheduler.num_waiting_offline > 0
            or bool(self._pending)
            or self._staged is not None
            or bool(self._queued)
            or self._inflight is not None
        )

    def num_running(self) -> int:
        """Requests the executor is carrying between ticks.

        Incremental requests park in the pending pool until their strategy
        finishes them.  One-shot requests park only when the collate prefetch is
        on, and then for at most one tick — collated and awaiting their forward
        (``_staged``), or selected and awaiting their collate (``_queued``).
        """
        return len(self._pending) + self._num_in_flight()

    def _num_in_flight(self) -> int:
        """Rows held by the prefetch pipeline — staged, queued, and decoding."""
        n = len(self._staged.chunk) if self._staged is not None else 0
        if self._inflight is not None:
            n += len(self._inflight.staged.chunk)
        return n + sum(len(chunk) for chunk, _ in self._queued)

    def num_waiting(self) -> int:
        return self._scheduler.num_waiting_offline

    def record_gauges(self, metrics) -> None:
        """Report decode-slot occupancy and the offline graph cache's counters.

        A capacity of ``0`` means "no ceiling applies" — either the family is
        one-shot and parks nothing, or no ceiling was configured.  Reported as
        zero rather than omitted so the series exists from startup: a missing
        series and a scrape failure look identical on a dashboard, and a flat
        zero does not.

        The graph cache counts for itself, so its totals are read here, at
        drain time, rather than recorded per forward.
        """
        capacity = 0.0
        if self._op.strategy.incremental and self._max_decode_slots is not None:
            capacity = float(self._max_decode_slots)
        metrics.set_gauge(m.DECODE_SLOTS_IN_USE, float(len(self._pending)))
        metrics.set_gauge(m.DECODE_SLOTS_CAPACITY, capacity)
        graphs = getattr(self._mr, "offline_graphs", None)
        if graphs is not None:
            metrics.record_offline_graphs(graphs.stats())

    def find_request(self, request_id: str) -> Optional[Request]:
        req = self._pending.get(request_id)
        if req is not None:
            return req
        return self._scheduler.find_request(request_id)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, batch: List[Request]) -> List[RequestOutput]:
        """Process ``batch`` and return outputs in the original input order.

        The scheduler partitions ``batch`` into micro-batches (and length-sorts
        them); this restores the original arrival order before returning.
        For incremental strategies this encodes + prefills only — the batch
        parks in the pending pool and outputs arrive from later ``step()``
        ticks, so the return is empty.
        """
        if not batch:
            return []

        # Queue wait is stamped here, at the one moment a request stops
        # waiting: the scheduler has just selected this batch, and nothing
        # between here and the forward can send a row back to the queue.
        self._metrics.observe_queue_wait(m.MODE_OFFLINE, batch)

        chunks, orig_indices = self._scheduler.split_offline_batch(batch)

        outputs: List[RequestOutput] = []
        for c in chunks:
            nvtx_push(f"offline.micro_batch[B={len(c)}]")
            outputs.extend(self._run_micro_batch(c))
            nvtx_pop()  # offline.micro_batch

        # Restore original arrival order (the length sort changed positions).
        # Incremental prefill produces no outputs — nothing to restore.
        if orig_indices is None or len(outputs) != len(orig_indices):
            # Nothing to restore, or not one output per request: an incremental
            # family's rows park and answer later, and only the rejected ones
            # are here.  Each output names its request.
            return outputs
        restored: List[Optional[RequestOutput]] = [None] * len(outputs)
        for pos, orig in enumerate(orig_indices):
            restored[orig] = outputs[pos]
        return [r for r in restored if r is not None]

    # ------------------------------------------------------------------
    # Pipelined tick (one-shot families)
    # ------------------------------------------------------------------

    def _step_prefetched(self) -> List[RequestOutput]:
        """One tick with the next micro-batch's collate hidden behind this one's
        forward.

        The serial tick is ``schedule -> collate -> forward -> decode ->
        finalise``, and everything before the forward runs with an idle GPU:
        batch selection is pure host work, and the collate's own GPU work cannot
        start until the host has finished choosing the batch.  Profiled at
        ``max_batch_size=256`` that is ~2.2 ms of scheduling and ~2 ms of collate
        per ~23.5 ms step.

        Here the order is ``forward(N) -> schedule+collate(N+1) -> decode(N)``,
        so the host chooses and collates the next batch while the GPU runs this
        one's encoder.  Two things contribute, and a three-way A/B separates
        them (1024 utterances, ``max_batch_size`` 64, 4 interleaved rounds):

        * **The reordering**, on its own, is worth **1.060x** — batch selection
          is pure host work, so moving it behind the forward helps even with the
          collate left on the main stream.
        * **The side stream** adds a further **1.027x** (1.088x total).  It is
          what lets the collate's *GPU* work overlap too: ``decode`` ends in a
          device->host readback that synchronises the main stream, so a collate
          issued there is drained by it and only its host half overlaps.

        Issuing the collate *before* the forward recovers neither: it would be
        the thing the GPU is idle for, which is the state this replaces.

        What stays in front of the GPU is the decode's own host tail (~1.5 ms):
        hiding that needs the *next* forward in flight during it, which is a
        second batch of encoder activations rather than a second batch of
        features, and a different trade.

        Not measurable under Nsight Systems, and the direction inverts there.
        The win *is* host work fitting inside the forward window, and CUPTI
        inflates exactly that: un-profiled 1.100x, ``-t cuda`` 1.035x,
        ``-t cuda,nvtx`` 0.954x.  Use wall clock for this one.
        """
        outputs: List[RequestOutput] = []
        if self._staged is None:
            # Priming, and only here: an empty pipeline has nothing for the GPU
            # to chew on, so this one collate is unavoidably in front of it.
            outputs.extend(self._stage_next())
        staged, self._staged = self._staged, None
        inflight, self._inflight = self._inflight, None
        if staged is not None:
            # Read back only after this forward is issued, so it waits on it.
            self._rows_behind = len(inflight.staged.chunk) if inflight is not None else 0
            self._rows_forwarding = len(staged.chunk)
            try:
                outputs.extend(self._run_staged(staged))
            finally:
                self._rows_behind = 0
                self._rows_forwarding = 0
        if inflight is not None:
            # After this tick's forward and decode are queued, never before: the
            # previous batch's host tail then runs while the GPU works on this one.
            outputs.extend(self._collect_inflight(inflight))
        if self._inflight is not None and self._staged is None and not self._queued:
            # Nothing is staged behind the batch just issued, so no forward can
            # hide its tail: read it now rather than a tick later.  That keeps a
            # lone request's latency what it was, and keeps an issue-only tick
            # from reading as idle to the serving dispatcher, which backs off
            # for up to 2 ms after a tick that returned nothing.
            last, self._inflight = self._inflight, None
            outputs.extend(self._collect_inflight(last))
        return self._drop_abandoned(outputs)

    def _run_staged(self, staged: _StagedBatch) -> List[RequestOutput]:
        """Forward + decode + finalise one staged micro-batch, staging the next
        one in the window where the GPU is busy with the forward.

        Failure isolation is the same contract as :meth:`_run_micro_batch`, one
        stage later: the features already exist, so the isolation pass re-runs
        each row against *them* rather than from waveforms that ``collate``
        released.  :meth:`_stage_next` swallows its own failures, so an
        exception reaching here always belongs to ``staged``.
        """
        prefetched: List[RequestOutput] = []
        try:
            enc_out, output_lengths = self._encode_staged(staged)
            collect = self._decode_queued(staged.chunk, enc_out, output_lengths)
            prefetched = self._stage_next()
            if collect is not None:
                # Read next tick, behind that tick's forward; see _step_prefetched.
                self._inflight = _InflightDecode(staged=staged, collect=collect)
                return prefetched
            outputs = self._finalise_decoded(
                staged.chunk, self._decode_encoded(staged.chunk, enc_out, output_lengths)
            )
        except Exception as exc:  # noqa: BLE001 — one bad batch must not take the tick
            return self._isolate_failure(staged.chunk, exc, staged.features, staged.lengths) + (
                prefetched
            )
        return self._restore_order(outputs, staged.order) + prefetched

    def _decode_queued(
        self,
        chunk: List[Request],
        enc_out,
        output_lengths: torch.Tensor,
    ) -> Optional[Callable[[], List[RequestOutput]]]:
        """Issue this batch's decode with its read-back queued, if the family can.

        ``None`` — overlap off, or a family (or a batch asking for word timings)
        that decodes synchronously — and the caller decodes inline, as before.
        """
        if not self._decode_overlap:
            return None
        nvtx_push("offline.decode_issue")
        try:
            collect: Optional[Callable[[], List[RequestOutput]]] = self._op.decode_offline_async(
                enc_out, output_lengths, chunk
            )
            return collect
        finally:
            nvtx_pop()

    def _collect_inflight(self, inflight: _InflightDecode) -> List[RequestOutput]:
        """Read back and finalise the batch the previous tick decoded.

        The same failure contract as :meth:`_run_staged`: the features still
        exist, so an error here is isolated by re-running each row against them.
        """
        staged = inflight.staged
        nvtx_push("offline.decode")
        t_decode = time.perf_counter()
        try:
            try:
                outputs = inflight.collect()
            finally:
                nvtx_pop()
            self._metrics.observe_stage("offline.decode", time.perf_counter() - t_decode)
            outputs = self._finalise_decoded(staged.chunk, outputs)
        except Exception as exc:  # noqa: BLE001 — one bad batch must not take the tick
            return self._isolate_failure(staged.chunk, exc, staged.features, staged.lengths)
        return self._restore_order(outputs, staged.order)

    def _encode_staged(self, staged: _StagedBatch) -> Tuple[Any, torch.Tensor]:
        """Hand the staged features to the main stream and issue the forward.

        ``wait_event`` orders the forward behind the collate that produced the
        features; ``record_stream`` tells the caching allocator the main stream
        is now a consumer, so the blocks cannot be handed to a later collate
        while the forward still reads them.  Both are no-ops when the collate
        ran inline on the main stream.
        """
        if staged.ready is not None:
            main = torch.cuda.current_stream(self._device)
            main.wait_event(staged.ready)
            staged.features.record_stream(main)
            staged.lengths.record_stream(main)
        return self._encode_stage(staged.chunk, staged.features, staged.lengths)

    def _stage_next(self) -> List[RequestOutput]:
        """Select (when the queue is dry) and collate the next micro-batch.

        Returns error outputs, which is the whole reason it does not raise: it
        runs *inside* :meth:`_run_staged`'s try block, where an escaping
        exception would be attributed to the batch being forwarded rather than
        to the batch being collated.
        """
        if self._staged is not None:
            return []
        if not self._queued:
            if not (self._may_admit(False) and self._batch_wide_enough()):
                return []
            limit = self._admission_limit()
            share = self._pipeline_share()
            if share is not None:
                limit = share if limit is None else min(limit, share)
            batch = self._scheduler.schedule_offline(limit=limit, backlog=self._offline_backlog())
            if not batch:
                return []
            # Stamped where the request stops waiting — the scheduler has just
            # selected it and nothing between here and the forward sends a row
            # back to the queue.  One tick earlier than the serial path stamps
            # it, and one tick earlier is when it actually happens now.
            self._metrics.observe_queue_wait(m.MODE_OFFLINE, batch)
            chunks, orig_indices = self._scheduler.split_offline_batch(batch)
            pos = 0
            for chunk in chunks:
                # ``orig_indices`` is flat over the concatenated chunks; each
                # chunk carries its own slice so its outputs can be restored
                # even though chunks now finish in different ticks.
                order = None if orig_indices is None else orig_indices[pos : pos + len(chunk)]
                self._queued.append((chunk, order))
                pos += len(chunk)
        if not self._queued:
            return []

        chunk, order = self._queued.popleft()
        nvtx_push("offline.collate")
        t0 = time.perf_counter()
        try:
            self._record_batch_shape(chunk)
            stream = self._collate_stream
            if stream is None:
                features, lengths = self._collate(chunk)
                ready: Optional[torch.cuda.Event] = None
            else:
                # The pinned staging ``collate`` packs into is reused across
                # calls and read by an async H2D, so the previous collate's
                # completion is what makes the refill safe.  A full tick of
                # forward + decode has run since it was issued, so in steady
                # state this has already fired — it is the priming tick that
                # actually waits, once per drain.
                if self._collate_done is not None:
                    self._collate_done.synchronize()
                with torch.cuda.stream(stream):
                    features, lengths = self._collate(chunk)
                    ready = torch.cuda.Event()
                    ready.record(stream)
                self._collate_done = ready
        except Exception as exc:  # noqa: BLE001 — see _run_micro_batch
            health.raise_if_device_died(
                exc, "an offline collate failed", getattr(self, "_device", None)
            )
            nvtx_pop()
            if self._collate_stream is not None:
                # The retry collates again, on this stream, into the same reused
                # staging -- the padded device batch and the pinned host pack --
                # that the failed collate may still have work queued against on
                # the side stream.  The host waits, not the stream: the pack is
                # a host write.  Failure path only.
                try:
                    self._collate_stream.synchronize()
                except Exception:  # noqa: BLE001 — a broken device fails the retry, by name
                    logger.debug("collate stream did not drain", exc_info=True)
            # Nothing was collated, so the isolation pass starts from the
            # waveforms: ``collate`` only releases them once the features exist.
            return self._isolate_failure(chunk, exc, None, None)
        nvtx_pop()
        self._metrics.observe_stage("offline.collate", time.perf_counter() - t0)
        self._staged = _StagedBatch(
            chunk=chunk, features=features, lengths=lengths, order=order, ready=ready
        )
        return []

    @staticmethod
    def _restore_order(
        outputs: List[RequestOutput], order: Optional[List[int]]
    ) -> List[RequestOutput]:
        """Undo the partitioner's length sort within one micro-batch.

        Ordering is per micro-batch rather than per scheduled batch, because a
        batch's chunks no longer finish in the same tick.  Callers that care
        about arrival order index by ``request_id``; this keeps the common
        one-chunk case exact.
        """
        if order is None or len(order) != len(outputs):
            return outputs
        # Rank, not index: the partitioner length-sorts the whole batch before
        # chunking it, so a chunk's original indices are scattered over the
        # batch rather than a contiguous run.  Sorting by them restores relative
        # arrival order, which for the single-chunk case ``split_offline_batch``
        # actually returns is the exact permutation the serial path applied.
        return [outputs[pos] for pos in sorted(range(len(outputs)), key=order.__getitem__)]

    # ------------------------------------------------------------------
    # Incremental decode (label-synchronous AR strategies)
    # ------------------------------------------------------------------

    def _admission_open(self) -> bool:
        """Whether this tick may admit a new offline batch.

        Always true for one-shot strategies.  For incremental strategies the
        pending pool gates admission: a full pool means the tick spends its
        budget advancing in-flight requests instead of prefilling new ones.

        The decoder-KV byte budget closes it as well, while it affords no further
        row and something is in flight to free one.  A slot check alone was not
        enough, because ``schedule_offline`` floors any limit at one row.  With
        the budget spent, a tick with a free slot still admitted one request.
        The pool refused its prefill, and the request was rejected, although one
        finished row later it would have fit.  Measured on Qwen2-Audio with
        ``long_form`` at ``max_batch_size=32``: 15 windows of a 900 s recording
        filled the pool, and the 16th to 18th were each rejected, failing the
        recording.  With nothing in flight the gate stays open, and the pool
        decides.  Otherwise a budget below one row would hold the queue forever.
        """
        if not self._op.strategy.incremental:
            return True
        if self._max_decode_slots is None:
            return not self._pending
        if len(self._pending) >= int(self._max_decode_slots):
            return False
        return not self._pending or self._rows_within_kv_budget(self._op.strategy) != 0

    def _advance_pending(self) -> Tuple[List[RequestOutput], bool]:
        """Run one budgeted ``strategy.advance`` pass and finalise what it finished.

        Returns ``(outputs, budget_spent)``; ``budget_spent`` tells :meth:`step`
        whether this tick still has room to prefill a new batch.
        """
        from ..generation import StepBudget

        budget = StepBudget.for_tick(self._decode_steps_per_tick, self._max_tick_ms)
        t0 = time.perf_counter()
        outputs = self._op.strategy.advance(budget)
        self._metrics.observe_stage("offline.advance", time.perf_counter() - t0)
        for out in outputs:
            if not out.finished:
                continue
            req = self._pending.pop(out.request_id, None)
            if req is not None:
                # Same finalisation the one-shot path does.  ``fill_nbest_texts``
                # was missing here: it only mattered once an AR family could emit
                # more than one hypothesis, which beam search is exactly when —
                # before that every incremental final carried a single row and the
                # call would have been a no-op.
                self._op.fill_nbest_texts(req, out)
                req.output = out
                req.state = RequestState.FINISHED
        return outputs, budget.exhausted()

    # ------------------------------------------------------------------
    # Stage helpers
    # ------------------------------------------------------------------

    def _collate(
        self,
        chunk: List[Request],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build device-side (features, lengths) for one micro-batch.

        Runs the batched GPU fbank/mfcc over the whole micro-batch in one
        shot (see :meth:`InputProcessor.collate`).
        """
        return self._inp.collate(chunk)

    def _run_micro_batch(self, chunk: List[Request], halved: bool = False) -> List[RequestOutput]:
        """Collate + run one micro-batch, isolating a failure to its cause.

        Without this, any exception in feature collation, the encoder forward,
        or CTC decode escapes ``step()`` — and the serving dispatcher turns a
        failed step into an INTERNAL error for *every* in-flight request.  One
        pathological input (a zero-length waveform, a NaN, an out-of-range
        vocab id) was a multi-tenant outage.

        On failure with more than one member the batch is re-run one request at
        a time, so the peers that were only guilty of sharing a tick still get
        their transcripts and the bad one is named.  That costs an extra pass
        over a batch that already failed, and only over that batch.  OOM is the
        exception: retrying a row at a time under memory pressure is how a single
        over-large request turns into a cascade, so an out-of-memory batch is
        run again as two halves, once (``halved`` says this is one of them), and
        a half that still does not fit is rejected (:meth:`_retry_narrower`).

        **Where** the failure happened decides how the retry runs.  ``collate``
        releases ``request.audio`` once the GPU feature tensor owns the batch, so
        a failure *after* it cannot re-run from the top — the re-collate dies on
        ``NoneType.size`` and that, not the real cause, is what every request in
        the batch is told.  It is not hypothetical: a conv kernel that failed on
        an over-wide batch reported an ``AttributeError`` about waveforms, and
        the shape that actually broke never reached a log line.  Past collate the
        isolation pass therefore re-runs each row against the features already
        built, which needs no waveform.
        """
        features: Optional[torch.Tensor] = None
        lengths: Optional[torch.Tensor] = None
        try:
            self._record_batch_shape(chunk)
            nvtx_push("offline.collate")
            t0 = time.perf_counter()
            try:
                features, lengths = self._collate(chunk)
            finally:
                # Balanced even when _collate raises: an unpaired push
                # mis-nests every range for the rest of a profiling session.
                nvtx_pop()
            self._metrics.observe_stage("offline.collate", time.perf_counter() - t0)
            return self._run_stage(chunk, features, lengths)
        except Exception as exc:  # noqa: BLE001 — one bad request must not take the tick
            return self._isolate_failure(chunk, exc, features, lengths, halved=halved)

    def _isolate_failure(
        self,
        chunk: List[Request],
        exc: BaseException,
        features: Optional[torch.Tensor],
        lengths: Optional[torch.Tensor],
        halved: bool = False,
    ) -> List[RequestOutput]:
        """Turn one micro-batch's failure into per-request terminal outputs.

        ``features`` is what the failing micro-batch had already collated, or
        ``None`` if collation is where it died — which is what decides whether
        the isolation pass can start from the waveforms or has to start from the
        features (see :meth:`_run_micro_batch`).

        Raises :class:`~oasr.engine.health.EngineDeadError` instead when the
        device can no longer run a kernel: before anything here is released,
        and before a batch is re-run one row at a time against it.
        """
        health.raise_if_device_died(
            exc, "an offline micro-batch failed", getattr(self, "_device", None)
        )
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return self._retry_narrower(chunk, exc, features, lengths, halved)
        if len(chunk) == 1:
            logger.warning(
                "offline request %s failed: %s: %s",
                chunk[0].request_id,
                type(exc).__name__,
                exc,
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )
            return [self._reject(chunk[0], f"{type(exc).__name__}: {exc}", stage="offline_forward")]
        outputs: List[RequestOutput] = []
        if features is None or lengths is None:
            # Collation itself failed, so the waveforms are still there and
            # the whole pipeline can be re-run per request.
            logger.warning(
                "offline micro-batch of %d failed collating (%s: %s); re-running one "
                "at a time to isolate the request responsible",
                len(chunk),
                type(exc).__name__,
                exc,
            )
            for req in chunk:
                outputs.extend(self._run_micro_batch([req]))
            return outputs
        # A packed forward takes the padded features too, one row per request,
        # and packs them itself: a row re-runs alone either way.
        logger.warning(
            "offline micro-batch of %d failed after collation (%s: %s); re-running "
            "one row at a time over the features already built",
            len(chunk),
            type(exc).__name__,
            exc,
            exc_info=logger.isEnabledFor(logging.DEBUG),
        )
        for i, req in enumerate(chunk):
            outputs.extend(self._run_collated_single(req, features[i : i + 1], lengths[i : i + 1]))
        return outputs

    def _retry_narrower(
        self,
        chunk: List[Request],
        exc: BaseException,
        features: Optional[torch.Tensor],
        lengths: Optional[torch.Tensor],
        halved: bool,
    ) -> List[RequestOutput]:
        """An out-of-memory micro-batch: its two halves, once, and narrower batches after.

        The batch used to be rejected whole and the next one formed at the same
        width, so a server at the edge of its memory answered batch after batch
        with "out of memory" while half of each would have fitted.  Now the
        batch is run again as two halves, and the batches behind it are formed
        at half its width until enough of them have run clean
        (:meth:`_note_width`).

        Once, not until it fits: a half that is itself out of memory is
        rejected.  Halving all the way down is the row-at-a-time retry under
        memory pressure that turns one over-large request into a cascade.
        """
        self._note_width(len(chunk), exc)
        if halved or len(chunk) == 1:
            logger.warning(
                "offline micro-batch of %d ran out of memory%s; rejecting it "
                "(lower max_batch_size or set max_batch_frames): %s",
                len(chunk),
                " again at half the width" if halved and len(chunk) > 1 else "",
                exc,
            )
            return [self._reject(req, "out of memory", stage="offline_oom") for req in chunk]
        middle = (len(chunk) + 1) // 2
        outputs: List[RequestOutput] = []
        for lo, hi in ((0, middle), (middle, len(chunk))):
            half = chunk[lo:hi]
            if features is None or lengths is None:
                # Collation is where it ran out: the waveforms are still there.
                outputs.extend(self._run_micro_batch(half, halved=True))
                continue
            try:
                outputs.extend(self._run_stage(half, features[lo:hi], lengths[lo:hi]))
            except Exception as again:  # noqa: BLE001 — this half's own failure
                outputs.extend(
                    self._isolate_failure(half, again, features[lo:hi], lengths[lo:hi], halved=True)
                )
        return outputs

    def _note_width(self, width: int, exc: Optional[BaseException]) -> None:
        """Move the width backoff: halve on an out-of-memory batch, double back after clean ones."""
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            cap = max(1, width // 2)
            self._oom_cap = cap if self._oom_cap is None else min(self._oom_cap, cap)
            self._oom_clean = 0
            # The failed forward's transients are garbage now; hand their blocks
            # back so the narrower batch that follows is not short of them.
            torch.cuda.empty_cache()
            logger.warning(
                "offline micro-batch ran out of memory at %d rows; forming batches of at "
                "most %d until %d run clean",
                width,
                self._oom_cap,
                OOM_RECOVERY_BATCHES,
            )
            return
        if exc is not None or self._oom_cap is None:
            return
        self._oom_clean += 1
        if self._oom_clean >= OOM_RECOVERY_BATCHES:
            self._oom_clean = 0
            self._oom_cap *= 2
            limit = getattr(getattr(self, "_config", None), "max_batch_size", None)
            if limit is not None and self._oom_cap >= int(limit):
                self._oom_cap = None

    def _run_collated_single(
        self,
        request: Request,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> List[RequestOutput]:
        """Re-run one already-collated row, isolating its failure to itself."""
        try:
            return self._run_stage([request], features, lengths)
        except torch.cuda.OutOfMemoryError as exc:
            logger.warning(
                "offline request %s ran out of memory on its own: %s", request.request_id, exc
            )
            return [self._reject(request, "out of memory", stage="offline_oom")]
        except Exception as exc:  # noqa: BLE001 — the whole point is to name this one
            health.raise_if_device_died(
                exc, "an offline request failed", getattr(self, "_device", None)
            )
            logger.warning(
                "offline request %s failed: %s: %s",
                request.request_id,
                type(exc).__name__,
                exc,
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )
            return [self._reject(request, f"{type(exc).__name__}: {exc}", stage="offline_forward")]

    def _record_batch_shape(self, chunk: List[Request]) -> None:
        """Record this micro-batch's width and how much of it is padding.

        Read off the **host-side** waveform lengths, before :meth:`_collate`
        releases them, for two reasons.  The device ``lengths`` tensor would
        need a ``.item()`` to sum, putting a device-to-host synchronisation on
        the collate path — a metric that slows down what it measures.  And the
        waveforms are gone afterwards: ``collate`` clears ``request.audio``
        once the GPU feature tensor owns the batch, which is also why the
        single-request retry path (where a peer's audio is already released)
        reports width but not padding rather than reporting a wrong ratio.
        """
        if not self._metrics.enabled:
            return
        self._metrics.observe_batch(m.MODE_OFFLINE, len(chunk))
        lengths = [int(r.audio.shape[-1]) for r in chunk if r.audio is not None]
        if len(lengths) == len(chunk):
            self._metrics.observe_padding(lengths)

    def _run_stage(
        self,
        chunk: List[Request],
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> List[RequestOutput]:
        """Forward + CTC decode + finalise on the default stream.

        Packing mode runs the packed forward the family consumes, the micro-batch
        as one gapless row; otherwise the padded one.  Decode and
        finalisation are identical for both.
        """
        enc_out, output_lengths = self._encode_stage(chunk, features, lengths)
        if self._op.strategy.incremental:
            return self._prefill_stage(chunk, enc_out, output_lengths)
        return self._finalise_decoded(chunk, self._decode_encoded(chunk, enc_out, output_lengths))

    def _encode_stage(
        self,
        chunk: List[Request],
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Tuple[Any, torch.Tensor]:
        """Encoder forward for one micro-batch — enqueued, never synchronised.

        Kept separate from the decode so :meth:`_run_micro_batches_pipelined` can
        issue the next micro-batch's GPU work while the host is still finishing
        the previous one.
        """
        nvtx_push("offline.forward")
        t0 = time.perf_counter()
        consumes = self._op.strategy.consumes
        # Per-row encoder conditioning (Nemotron's language prompt).  ``None``
        # when every row takes the model's default, and the forward is then
        # called exactly as an unconditioned model's is.
        hook = getattr(self._mr, "encoder_conditioning", None)
        conditioning = None if hook is None else hook(chunk, features.device)
        extra = () if conditioning is None else (conditioning,)
        encoded_before = getattr(self._mr, "offline_encoded_frames", 0)
        host_lengths = self._host_lengths(chunk, features, consumes)
        with self._capture_deferral():
            enc_out, output_lengths = self._forward_for(
                consumes, features, lengths, extra, host_lengths
            )
        nvtx_pop()
        self._metrics.observe_stage("offline.encode", time.perf_counter() - t0)
        self._count_frames(chunk, features, consumes, encoded_before)
        self._note_width(len(chunk), None)
        return enc_out, output_lengths

    def _count_frames(
        self,
        chunk: List[Request],
        features: torch.Tensor,
        consumes: str,
        encoded_before: int,
    ) -> None:
        """Count this forward's valid, batched and encoded frames.

        Host integers only: ``num_frames`` is stamped at admission and the rest
        are tensor shapes, so this adds no device read.  A row's valid frames
        are capped at the batch width, which they can only pass when
        ``num_frames`` is an estimate (``snip_edges=False``) that ran one long.
        """
        if not self._metrics.enabled:
            return
        rows, frames = int(features.size(0)), int(features.size(1))
        valid = sum(min(int(r.num_frames), frames) for r in chunk)
        if self._packed(consumes):
            # Gapless: the packed row holds the valid frames, and at the stem
            # fewer than ``subsampling_rate`` more per utterance, to align them.
            encoded = valid
        else:
            encoded = getattr(self._mr, "offline_encoded_frames", 0) - encoded_before
        self._metrics.observe_offline_frames(valid, rows * frames, encoded)

    def _packed(self, consumes: str) -> bool:
        """Whether :meth:`_forward_for` takes the packed forward for ``consumes``."""
        if not self._enable_packing or consumes == "both":
            return False
        return consumes == "log_probs" or bool(getattr(self._mr, "packs_offline", False))

    def _host_lengths(
        self, chunk: List[Request], features: torch.Tensor, consumes: str
    ) -> Optional[List[int]]:
        """The rows' feature frames on the host, for a packed forward to plan from.

        ``num_frames`` was stamped at admission, and is the count extraction
        gives wherever the frontend declares that count
        (:attr:`~oasr.engine.input_processor.InputProcessor.frame_counts_exact`);
        with it the packed forward lays out its row without reading ``lengths``
        back, which would wait for the forward queued ahead of this one.
        ``None`` elsewhere, and for a padded forward, which has no use for it.
        """
        if not self._packed(consumes) or not self._inp.frame_counts_exact:
            return None
        frames = int(features.size(1))
        return [min(int(r.num_frames), frames) for r in chunk]

    def _capture_deferral(self) -> ContextManager[None]:
        """Defer new offline-graph captures while a full batch waits behind this one.

        A capture holds this step for ~100 ms, and every request waiting behind
        it with it; see ``oasr/engine/offline_graph.py``, "Not while a backlog
        waits".  What waits is the scheduler's queue, the rows already selected
        but not yet collated, and the previous batch, whose read-back is issued
        behind this forward.  Not counting that last one, 256 closed-loop clients
        reached a full batch at a third of the forwards: the pipeline holds the
        rest.

        So do the requests a front-end has accepted and not yet submitted
        (:attr:`upstream_waiting`).  The first request of a burst reaches an idle
        engine on its own, while the other 999 are still uploading.  Its shape
        captured, and the capture held the GIL that their intake needs.
        """
        defer = getattr(self._mr, "deferring_offline_captures", None)
        if defer is None or not self._defer_captures:
            return contextlib.nullcontext()
        backlogged: ContextManager[None] = defer(self._waiting_behind() >= self._max_batch_size)
        return backlogged

    def _waiting_behind(self) -> int:
        """Offline requests waiting behind the forward being issued.

        The scheduler's queue, the rows selected but not yet collated, the batch
        whose read-back is issued behind this forward, and a front-end's intake
        (:attr:`upstream_waiting`).
        """
        return (
            self._scheduler.num_waiting_offline
            + sum(len(c) for c, _ in self._queued)
            + self._rows_behind
            + self.upstream_waiting
        )

    def _pipeline_share(self) -> Optional[int]:
        """Rows one packed selection may take: the load's share of a pipeline stage.

        The pipelined tick forwards the batch staged last tick, stages the next
        one, and collects the one before, so a closed loop's requests sit in
        three groups -- queued, staged, forwarding or decoding -- that move up a
        stage each tick, and the queue a tick stages from is what the tick
        before returned.  A selection that takes the whole queue keeps the
        groups as they were split; once one is empty the pipeline drains:
        nothing is staged behind a forward, so its read-back is collected at
        once, every request returns together, and the next tick collates with
        the GPU idle.  A padded selection rarely gets there -- its guards narrow
        a batch by its length mix and leave requests queued -- but a packed one
        has no padding to guard, and the token budget splits a drained queue
        unevenly (64 requests into 46 + 18 at ``max_packed_frames`` 8192),
        which empties a group again.  U2++ at 64 closed-loop clients drained 17
        times in 112 ticks this way, and took 1.21x as long as with this share.

        So a packed selection takes at most ``ceil(load / stages)`` rows -- three
        stages with the decode read-back overlapped, two without -- which keeps
        every group non-empty, and the token budget then rarely splits one.
        Below :data:`_PIPELINE_MIN_ROWS` rows a share is not worth its ticks:
        ``None``, and the selection takes the queue whole, as it does for a
        padded forward.
        """
        if not self._packed(self._op.strategy.consumes):
            return None
        stages = 3 if self._decode_overlap else 2
        share = -(-self._offline_backlog() // stages)
        return share if share >= _PIPELINE_MIN_ROWS else None

    def _offline_backlog(self) -> int:
        """Offline requests the engine holds, for the scheduler's padding guard.

        :meth:`_waiting_behind`, plus the batch in its forward: the guard asks
        how loaded the engine is, not whether a full batch waits, and in a
        closed loop this count is the number of requests in flight whichever
        batch the pipeline holds them in.
        """
        return self._waiting_behind() + self._rows_forwarding

    def _forward_for(
        self,
        consumes: str,
        features: torch.Tensor,
        lengths: torch.Tensor,
        extra: Tuple[Any, ...],
        host_lengths: Optional[List[int]] = None,
    ) -> Tuple[Any, torch.Tensor]:
        """The forward ``consumes`` names, without the stage's timing around it.

        ``host_lengths`` (:meth:`_host_lengths`) reach the packed forward only.
        """
        if consumes == "hidden" and self._packed(consumes):
            enc_out, output_lengths = self._mr.encode_offline_packed(
                features, lengths, host_lengths, *extra
            )
        elif consumes == "hidden":
            # Autoregressive families (transducer/AED/LLM) consume raw encoder
            # hidden states and own their decoder; CTC consumes the fused-head
            # log-probs (the CUDA-graph fast path).
            enc_out, output_lengths = self._mr.encode_offline(features, lengths, *extra)
        elif consumes == "both":
            # CTC+AED rescoring: one encoder pass, then the head applied on the
            # side — the strategy needs the CTC log-probs (n-best) *and* the
            # hidden states (decoder cross-attention memory).
            hidden, output_lengths = self._mr.encode_offline(features, lengths, *extra)
            enc_out = EncodeOutput(hidden=hidden, log_probs=self._mr.apply_head(hidden))
        elif self._packed(consumes):
            # The engine refuses packing for a model that conditions its encoder.
            enc_out, output_lengths = self._mr.forward_offline_packed(
                features, lengths, host_lengths
            )
        else:
            enc_out, output_lengths = self._mr.forward_offline(features, lengths, *extra)
        return enc_out, output_lengths

    def _prefill_stage(
        self,
        chunk: List[Request],
        enc_out,
        output_lengths: torch.Tensor,
    ) -> List[RequestOutput]:
        """Label-synchronous AR (AED/LLM) prefill: park the batch, emit nothing.

        The requests sit in the pending pool in state RUNNING; ``step()`` drives
        them via budgeted ``advance`` calls until the strategy finishes each one.
        """
        strategy = self._op.strategy
        nvtx_push("offline.prefill")
        t_prefill = time.perf_counter()
        try:
            strategy.begin_offline(chunk, enc_out, output_lengths)
        except (torch.cuda.OutOfMemoryError, DecoderKvExhausted) as exc:
            # Prefill reserves this micro-batch's decoder KV — a capacity buffer
            # per group, or one paged slot per row — so it is where an
            # over-committed pool actually fails.  Reject *this batch* with an
            # attributable error rather than letting the exception escape
            # ``step()`` — the serving dispatcher turns a failed step into an
            # INTERNAL error for every in-flight request, so one over-large batch
            # would take down its peers.
            nvtx_pop()
            logger.warning(
                "decoder-KV prefill could not reserve memory for %d request(s); "
                "rejecting the batch (lower max_decode_slots / "
                "max_new_tokens, or raise the memory budget): %s",
                len(chunk),
                exc,
            )
            return [
                self._reject(req, "prefill out of memory", stage="prefill_oom") for req in chunk
            ]
        for req in chunk:
            req.state = RequestState.RUNNING
            self._pending[req.request_id] = req
        nvtx_pop()
        self._metrics.observe_stage("offline.prefill", time.perf_counter() - t_prefill)
        return []

    def _decode_encoded(
        self,
        chunk: List[Request],
        enc_out,
        output_lengths: torch.Tensor,
    ) -> List[RequestOutput]:
        """Decode one micro-batch's encoder output — the device→host boundary."""
        nvtx_push("offline.decode")
        t_decode = time.perf_counter()
        # The micro-batch rides along in row order: a family that can time its
        # own output needs to know, before it decodes, which rows asked.
        outputs = self._op.decode_offline(enc_out, output_lengths, chunk)
        nvtx_pop()
        self._metrics.observe_stage("offline.decode", time.perf_counter() - t_decode)
        return outputs

    def _finalise_decoded(
        self,
        chunk: List[Request],
        outputs: List[RequestOutput],
    ) -> List[RequestOutput]:
        """Attach ids, render the n-best texts, mark the requests finished.

        Pure host work, and the largest single piece of it in an offline tick:
        detokenising a micro-batch measured ~3 ms with **no** GPU operation
        issued for its whole duration.  :meth:`_run_micro_batches_pipelined` runs
        it against the next micro-batch's forward for exactly that reason.
        """
        nvtx_push("offline.finalize")
        t0 = time.perf_counter()
        for req, out in zip(chunk, outputs):
            out.request_id = req.request_id
            out.finished = True
            self._op.fill_nbest_texts(req, out)
            req.output = out
            req.state = RequestState.FINISHED
        nvtx_pop()
        self._metrics.observe_stage("offline.finalize", time.perf_counter() - t0)
        return outputs
