# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""``oasr/engine/scheduler.py`` -- admission, batching and partition.

One module, one file. It was three (plus a fourth copy inside
``test_engine.py``), all importing exactly ``EngineConfig``, ``Request`` and
``Scheduler``, and two of them carried byte-identical ``_make_requests`` /
``_make_offline`` helpers. ``split_offline_batch`` was exercised from all
three, so a change to it broke tests in files that did not mention each other.

Three sections, matching the three decisions the scheduler makes:

* **the frame budget** -- ``EngineConfig.max_batch_frames`` bounds
  ``max_len * batch_size`` per offline forward, enforced both when building a
  batch and when re-splitting one;
* **the preferred-batch ladder** -- how long admission waits for a fuller
  batch before shipping what it has;
* **partition** -- splitting an admitted cohort into micro-batches.

All pure Python: no GPU, no model.
"""

from __future__ import annotations

import time
from collections import deque
from typing import List, Optional, Sequence

import pytest
import torch

import oasr.engine.scheduler as scheduler_module
from oasr.engine.config import EngineConfig
from oasr.engine.request import Request
from oasr.engine.scheduler import Scheduler


def _make_config(
    *,
    max_batch_size: int = 16,
    schedule_policy: str = "bucket",
    max_batch_frames: Optional[int] = None,
    max_offline_pad_ratio: float = 0.0,
    length_bucket_ratio: float = 0.0,
) -> EngineConfig:
    return EngineConfig(
        ckpt_dir="/tmp/fake",
        max_batch_size=max_batch_size,
        schedule_policy=schedule_policy,
        max_batch_frames=max_batch_frames,
        # Disable the pad-ratio / bucket-ratio guards so the frame cap is the
        # only thing under test (otherwise they'd confound batch composition).
        max_offline_pad_ratio=max_offline_pad_ratio,
        length_bucket_ratio=length_bucket_ratio,
    )


def _make_offline(num_frames: int = 200) -> Request:
    req = Request("audio.wav", streaming=False)
    req.num_frames = num_frames
    return req


def _make_scheduler(*, max_batch_frames: Optional[int], mb: int = 64) -> Scheduler:
    """Build a scheduler whose ``split_offline_batch`` (frame path) is exercised."""
    return Scheduler(_make_config(max_batch_frames=max_batch_frames, max_batch_size=mb))


def _make_requests(num_frames_list: List[int]) -> List[Request]:
    out = []
    for n in num_frames_list:
        req = Request("audio.wav", streaming=False)
        req.num_frames = n
        out.append(req)
    return out


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Scheduler frame cap
# ---------------------------------------------------------------------------


class TestSchedulerFrameCap:
    def test_padded_width_respected(self):
        # L=200, budget=800 → at most 4 equal-length peers per batch.
        sched = Scheduler(_make_config(max_batch_frames=800))
        for _ in range(10):
            sched.add_request(_make_offline(num_frames=200))
        batch = sched.schedule_offline()
        assert len(batch) == 4
        max_len = max(r.num_frames for r in batch)
        assert max_len * len(batch) <= 800
        assert sched.num_waiting_offline == 6

    def test_lone_oversized_anchor_ships_alone(self):
        # An utterance larger than the whole budget still ships (can't split).
        sched = Scheduler(_make_config(max_batch_frames=800))
        sched.add_request(_make_offline(num_frames=1000))  # anchor, oversized
        sched.add_request(_make_offline(num_frames=100))
        sched.add_request(_make_offline(num_frames=100))
        batch = sched.schedule_offline()
        assert len(batch) == 1
        assert batch[0].num_frames == 1000
        # The two short ones remain for the next batch.
        assert sched.num_waiting_offline == 2

    def test_none_keeps_count_behaviour(self):
        # Without a frame cap, batch fills to the count cap (max_batch_size = 16).
        sched = Scheduler(_make_config(max_batch_frames=None))
        for _ in range(60):
            sched.add_request(_make_offline(num_frames=200))
        batch = sched.schedule_offline()
        assert len(batch) == 16

    def test_short_utts_pack_more_than_long(self):
        sched = Scheduler(_make_config(max_batch_frames=1000))
        for _ in range(20):
            sched.add_request(_make_offline(num_frames=100))  # 1000//100 = 10
        batch = sched.schedule_offline()
        assert len(batch) == 10


# ---------------------------------------------------------------------------
# Scheduler frame-budget split (split_offline_batch, frame path)
# ---------------------------------------------------------------------------


class TestSplitByFrames:
    def test_budget_respected_per_chunk(self):
        sched = _make_scheduler(max_batch_frames=800)
        reqs = _make_requests([200] * 10)
        chunks, _ = sched.split_offline_batch(reqs)
        # 200 * 4 = 800 fits; 200 * 5 = 1000 does not → chunks of 4.
        assert [len(c) for c in chunks] == [4, 4, 2]
        for c in chunks:
            assert max(r.num_frames for r in c) * len(c) <= 800

    def test_length_sorted_chunks(self):
        sched = _make_scheduler(max_batch_frames=600)
        reqs = _make_requests([100, 300, 50, 300, 100, 50])
        chunks, orig = sched.split_offline_batch(reqs)
        assert orig is not None
        flat = [r.num_frames for c in chunks for r in c]
        assert flat == sorted(flat)
        for c in chunks:
            assert max(r.num_frames for r in c) * len(c) <= 600

    def test_lone_oversized_ships_alone(self):
        sched = _make_scheduler(max_batch_frames=500)
        reqs = _make_requests([100, 100, 900, 100])
        chunks, _ = sched.split_offline_batch(reqs)
        # The 900-frame utt must be in a singleton chunk.
        singletons = [c for c in chunks if len(c) == 1]
        assert any(c[0].num_frames == 900 for c in singletons)

    def test_micro_batch_count_cap(self):
        # Budget is generous, but mb=3 caps each chunk at 3.
        sched = _make_scheduler(max_batch_frames=10_000, mb=3)
        reqs = _make_requests([10] * 9)
        chunks, _ = sched.split_offline_batch(reqs)
        assert [len(c) for c in chunks] == [3, 3, 3]


# ---------------------------------------------------------------------------
# Fixed-window frontends have constant cost per row
# ---------------------------------------------------------------------------


class TestFixedWindowCostModel:
    """A ``whisper_logmel`` frontend pads *and trims* every utterance to 30 s, so
    every row costs the same and the encoder throws the real lengths away.  The
    length-aware knobs must not split batches to avoid padding waste that does not
    exist, and ``max_batch_frames`` must count the real padded width.
    """

    @staticmethod
    def _cfg(**kw):
        from oasr.features import FeatureConfig

        return EngineConfig(
            device="cpu",
            service_mode="offline",
            feature_config=FeatureConfig(
                feature_type="whisper_logmel", num_mel_bins=128, dither=0.0
            ),
            **kw,
        )

    @staticmethod
    def _reqs(frames):
        out = []
        for i, n in enumerate(frames):
            r = Request(audio=None, request_id=f"r{i}", streaming=False)
            r.num_frames = n
            out.append(r)
        return out

    def test_cost_is_the_window_not_the_utterance(self):
        from oasr.engine.batching.base import request_cost_frames

        cfg = self._cfg()
        assert cfg.feature_config.fixed_window_frames == 3000
        short, long = self._reqs([98, 2900])
        assert request_cost_frames(short, cfg) == 3000
        assert request_cost_frames(long, cfg) == 3000

    def test_kaldi_frontend_still_costs_its_own_length(self):
        from oasr.engine.batching.base import request_cost_frames

        cfg = EngineConfig(device="cpu", service_mode="offline")
        assert cfg.feature_config.fixed_window_frames is None
        (r,) = self._reqs([137])
        assert request_cost_frames(r, cfg) == 137

    def test_mixed_lengths_batch_together(self):
        """The pad-ratio guard used to split a 1 s + 30 s pair for nothing."""
        cfg = self._cfg(max_batch_size=8, max_offline_pad_ratio=1.5, length_bucket_ratio=0.8)
        sched = Scheduler(cfg)
        for r in self._reqs([98, 2900, 300, 1500]):
            sched.add_request(r)
        batch = sched.schedule_offline()
        assert len(batch) == 4, "equal-cost rows must not be split by padding heuristics"

    def test_frame_budget_counts_the_real_window(self):
        """``max_batch_frames`` bounds padded frames; under a fixed window it must
        use 3000/row, not the ~98 a 1 s clip reports."""
        cfg = self._cfg(max_batch_size=8, max_batch_frames=6000)
        sched = Scheduler(cfg)
        for r in self._reqs([98] * 4):
            sched.add_request(r)
        batch = sched.schedule_offline()
        chunks, _ = sched.split_offline_batch(batch)
        assert all(len(c) <= 2 for c in chunks), (
            f"6000-frame budget at 3000/row allows 2 rows per micro-batch, got "
            f"{[len(c) for c in chunks]}"
        )


# ---------------------------------------------------------------------------
# The preferred-batch-size ladder
# ---------------------------------------------------------------------------


def _preferred_config(
    *,
    max_batch_size: int = 16,
    preferred_batch_size=None,
    max_wait_time: float = 0.2,
    schedule_policy: str = "bucket",
) -> EngineConfig:
    return EngineConfig(
        ckpt_dir="/tmp/fake",
        max_batch_size=max_batch_size,
        preferred_batch_size=preferred_batch_size,
        max_wait_time=max_wait_time,
        schedule_policy=schedule_policy,
    )


def _preferred_streaming(n_chunks: int = 3) -> Request:
    req = Request("audio.wav", streaming=True)
    req.audio_chunks = deque([torch.zeros(16000) for _ in range(n_chunks)])
    req.audio_tail = torch.zeros(0)
    req.audio_final = True
    return req


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Streaming admission
# ---------------------------------------------------------------------------


class TestStreamingAdmission:
    def test_snap_admits_largest_preferred(self):
        sched = Scheduler(_preferred_config(preferred_batch_size=[4, 8]))
        for _ in range(5):
            sched.add_request(_preferred_streaming())

        out = sched.schedule()
        assert len(out.newly_admitted) == 4
        assert sched.num_running == 4
        assert sched.num_waiting == 1

    def test_holds_when_below_min_preferred(self):
        # 3 waiting, smallest preferred is 4 — admit none, wait.
        sched = Scheduler(_preferred_config(preferred_batch_size=[4, 8]))
        for _ in range(3):
            sched.add_request(_preferred_streaming())

        out = sched.schedule()
        assert len(out.newly_admitted) == 0
        assert sched.num_waiting == 3

    def test_force_flush_on_wait_deadline(self):
        # Below min preferred, but oldest has waited past max_wait_time.
        sched = Scheduler(_preferred_config(preferred_batch_size=[4, 8], max_wait_time=0.05))
        for _ in range(3):
            req = _preferred_streaming()
            req.arrival_time = time.monotonic() - 1.0  # 1 s ago
            sched.add_request(req)

        out = sched.schedule()
        assert len(out.newly_admitted) == 3
        assert sched.num_running == 3

    def test_grows_existing_pool_to_next_preferred(self):
        # Admit 4, then more arrive — running grows to 8 (next preferred).
        sched = Scheduler(_preferred_config(preferred_batch_size=[4, 8]))
        for _ in range(4):
            sched.add_request(_preferred_streaming())
        sched.schedule()  # admits 4

        for _ in range(5):
            sched.add_request(_preferred_streaming())
        out = sched.schedule()
        assert len(out.newly_admitted) == 4  # 4 + 4 = 8
        assert sched.num_running == 8
        assert sched.num_waiting == 1

    def test_no_admission_when_running_already_preferred(self):
        # Running = 8 (preferred). Adding 3 more would land at 11 — not
        # preferred and below the next jump (16). Hold.
        sched = Scheduler(_preferred_config(preferred_batch_size=[4, 8, 16]))
        for _ in range(8):
            sched.add_request(_preferred_streaming())
        sched.schedule()  # admits 8
        assert sched.num_running == 8

        for _ in range(3):
            sched.add_request(_preferred_streaming())
        out = sched.schedule()
        assert len(out.newly_admitted) == 0
        assert sched.num_running == 8

    def test_pbs_none_keeps_greedy_admission(self):
        sched = Scheduler(_preferred_config(max_batch_size=4, preferred_batch_size=None))
        for _ in range(5):
            sched.add_request(_preferred_streaming())
        out = sched.schedule()
        assert len(out.newly_admitted) == 4
        assert sched.num_waiting == 1


class _Clock:
    """A ``time.monotonic`` the test advances by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class TestStreamingAdmissionIsNotLifo:
    """Under load the stream that has waited longest is admitted first.

    The default (``streaming_cohort_admit=True``) sorts waiting streams by
    ``num_frames`` -- and a waiting stream's ``num_frames`` is the audio it has
    buffered, which grows the whole time it waits.  So the oldest stream sorted
    *last*: with more arrivals than free slots it was passed over on every tick,
    and its backlog grew for as long as the load lasted.  The bound is the same
    ``max_wait_time`` the offline policies apply.
    """

    FRAMES_PER_TICK = 10  # audio a waiting stream buffers per tick
    TICK_S = 0.1

    def _run(self, monkeypatch, ticks: int, arrivals: int, slots: int, **cfg):
        """Admission order, by arrival index, with ``slots`` streams finishing a tick."""
        clock = _Clock()
        monkeypatch.setattr(time, "monotonic", clock)
        sched = Scheduler(EngineConfig(ckpt_dir="/tmp/fake", max_batch_size=slots, **cfg))
        arrived: List[Request] = []
        admitted: List[int] = []
        for _ in range(ticks):
            clock.now += self.TICK_S
            for _ in range(arrivals):
                req = _preferred_streaming()
                arrived.append(req)
                sched.add_request(req)
            for req in sched._streaming_waiting:  # noqa: SLF001
                req.num_frames += self.FRAMES_PER_TICK
            new, running = sched.schedule_streaming()
            admitted.extend(arrived.index(r) for r in new)
            for req in running:  # every admitted stream finishes within the tick
                sched.finish_request(req.request_id)
        return admitted

    def test_a_stream_left_waiting_is_admitted_once_overdue(self, monkeypatch):
        # Three arrivals a tick against two free slots.  Stream 2 is the one the
        # first tick leaves behind; by the next tick it has buffered more audio
        # than any new arrival, so a pure length sort never reaches it.
        order = self._run(monkeypatch, ticks=40, arrivals=3, slots=2)
        assert 2 in order[:8], "the stream left waiting on the first tick was never admitted"

    def test_under_overload_the_earliest_arrivals_are_the_ones_served(self, monkeypatch):
        order = self._run(monkeypatch, ticks=40, arrivals=3, slots=2)
        # 80 slots for 120 arrivals: whatever is still waiting at the end, it
        # must be the newest 40, not one in three of every tick's arrivals.
        assert sorted(order) == list(range(len(order)))

    def test_below_the_wait_bound_streams_are_still_length_sorted(self, monkeypatch):
        """The bound only reorders overdue streams; fresh ones keep the length sort."""
        clock = _Clock()
        monkeypatch.setattr(time, "monotonic", clock)
        sched = Scheduler(EngineConfig(ckpt_dir="/tmp/fake", max_batch_size=1))
        long, short = _preferred_streaming(), _preferred_streaming()
        long.num_frames, short.num_frames = 500, 100
        sched.add_request(long)
        sched.add_request(short)
        new, _ = sched.schedule_streaming()
        assert new == [short]

    def test_the_wait_bound_is_read_off_the_oldest_stream(self, monkeypatch):
        """``preferred_batch_size`` holds for a fuller batch until the oldest is overdue.

        Whatever its class: the stream that has waited past the bound here is a
        deferred one, behind a default-priority stream that has just arrived.
        """
        clock = _Clock()
        monkeypatch.setattr(time, "monotonic", clock)
        sched = Scheduler(
            EngineConfig(ckpt_dir="/tmp/fake", max_batch_size=8, preferred_batch_size=[4, 8])
        )
        old = _preferred_streaming()
        old.priority = 1
        sched.add_request(old)
        clock.now += 1.0
        urgent = _preferred_streaming()
        sched.add_request(urgent)
        new, _ = sched.schedule_streaming()
        assert set(new) == {old, urgent}


# ---------------------------------------------------------------------------
# Offline batch construction
# ---------------------------------------------------------------------------


class TestOfflineBatch:
    def test_trims_built_batch_to_preferred(self):
        # max_batch_size=16 → cap=16. 10 requests, PBS=[4, 8] →
        # built batch sized 10, trimmed down to 8. Remaining 2 stay queued.
        sched = Scheduler(
            _preferred_config(
                max_batch_size=16,
                preferred_batch_size=[4, 8],
            )
        )
        for _ in range(10):
            sched.add_request(_make_offline(num_frames=200))

        out = sched.schedule()
        assert len(out.offline_batch) == 8
        assert sched.num_waiting_offline == 2

    def test_holds_when_below_min_preferred(self):
        sched = Scheduler(_preferred_config(preferred_batch_size=[4, 8]))
        for _ in range(3):
            sched.add_request(_make_offline())
        out = sched.schedule()
        assert out.offline_batch == []
        assert sched.num_waiting_offline == 3

    def test_force_flush_ships_sub_preferred(self):
        sched = Scheduler(_preferred_config(preferred_batch_size=[4, 8], max_wait_time=0.05))
        for _ in range(3):
            req = _make_offline()
            req.arrival_time = time.monotonic() - 1.0
            sched.add_request(req)

        out = sched.schedule()
        assert len(out.offline_batch) == 3

    def test_pbs_none_caps_at_max_batch_size(self):
        # With no preferred sizes the offline batch is capped at max_batch_size.
        # 10 requests, max_batch_size=4 → batch of 4.
        sched = Scheduler(
            _preferred_config(
                max_batch_size=4,
                preferred_batch_size=None,
            )
        )
        for _ in range(10):
            sched.add_request(_make_offline())
        out = sched.schedule()
        assert len(out.offline_batch) == 4

    def test_overflow_returned_to_head_in_order(self):
        # Tag requests with their arrival order; after trim, the overflow
        # should remain at the head of the queue in arrival order.
        sched = Scheduler(_preferred_config(preferred_batch_size=[4]))
        for i in range(6):
            req = _make_offline(num_frames=100 + i)
            req.request_id = f"req-{i:02d}"
            sched.add_request(req)

        out = sched.schedule()
        assert len(out.offline_batch) == 4
        remaining_ids = [r.request_id for r in sched._offline_waiting]
        # The two trailing requests should still be present; the exact pair
        # depends on bucket selection but their relative order must be FIFO.
        assert len(remaining_ids) == 2
        idx0 = int(remaining_ids[0].split("-")[1])
        idx1 = int(remaining_ids[1].split("-")[1])
        assert idx0 < idx1


# ---------------------------------------------------------------------------
# The id index: waiting and running requests only
# ---------------------------------------------------------------------------


class TestRequestIndex:
    """``find_request``'s index must not outlive the requests it finds.

    No ``finish_request`` follows an offline request, so the index used to keep
    every one the server had ever seen -- its output, and the waveform of one
    rejected before collate -- for the life of the process.
    """

    def test_scheduled_offline_requests_leave_the_index(self):
        sched = Scheduler(_preferred_config(max_batch_size=4))
        reqs = [_make_offline() for _ in range(10)]
        for req in reqs:
            sched.add_request(req)
        assert all(sched.find_request(r.request_id) is r for r in reqs)

        while sched.num_waiting_offline:
            assert sched.schedule_offline(), "a waiting queue must ship"
        assert sched._index == {}
        assert all(sched.find_request(r.request_id) is None for r in reqs)

    def test_a_running_stream_stays_findable_until_it_finishes(self):
        """``feed_chunk`` finds a running stream through the index."""
        sched = Scheduler(_preferred_config(max_batch_size=4))
        req = _preferred_streaming()
        sched.add_request(req)
        admitted, _ = sched.schedule_streaming()
        assert admitted == [req]
        assert sched.find_request(req.request_id) is req

        sched.finish_request(req.request_id)
        assert sched.find_request(req.request_id) is None


# ---------------------------------------------------------------------------
# Partition: splitting an admitted cohort into micro-batches
# ---------------------------------------------------------------------------


def _split_scheduler(
    preferred_sizes: Optional[Sequence[int]],
    mb: int = 8,
    *,
    enable_packing: bool = False,
    max_packed_frames: int = 8192,
) -> Scheduler:
    """Build a scheduler whose ``split_offline_batch`` is exercised in isolation."""
    cfg = EngineConfig(
        ckpt_dir="/tmp/fake",
        service_mode="offline",
        max_batch_size=mb,
        preferred_batch_size=list(preferred_sizes) if preferred_sizes else None,
        enable_sequence_packing=enable_packing,
        max_packed_frames=max_packed_frames,
    )
    return Scheduler(cfg)


def _chunk_sizes(chunks):
    return [len(c) for c in chunks]


class TestSplitChunksPreferred:
    def test_greedy_peel_to_largest_preferred(self):
        # 11 requests, preferred [4, 8], mb=8 → [8, 3] (tail < min preferred)
        sched = _split_scheduler(preferred_sizes=[4, 8], mb=8)
        reqs = _make_requests([i * 10 for i in range(11)])
        chunks, _ = sched.split_offline_batch(reqs)
        assert _chunk_sizes(chunks) == [8, 3]

    def test_exact_multiple_no_tail(self):
        sched = _split_scheduler(preferred_sizes=[4, 8], mb=8)
        reqs = _make_requests([i * 10 for i in range(16)])
        chunks, _ = sched.split_offline_batch(reqs)
        assert _chunk_sizes(chunks) == [8, 8]

    def test_smaller_than_max_preferred_picks_lower(self):
        # 7 requests, preferred [4, 8] — first chunk snaps to 4, tail = 3
        sched = _split_scheduler(preferred_sizes=[4, 8], mb=8)
        reqs = _make_requests([i * 10 for i in range(7)])
        chunks, _ = sched.split_offline_batch(reqs)
        assert _chunk_sizes(chunks) == [4, 3]

    def test_micro_batch_caps_chunk_size(self):
        # preferred [4] with mb=4 caps each chunk at 4 (preferred <= mb always
        # holds — config rejects preferred values above max_batch_size).
        sched = _split_scheduler(preferred_sizes=[4], mb=4)
        reqs = _make_requests([i * 10 for i in range(12)])
        chunks, _ = sched.split_offline_batch(reqs)
        assert _chunk_sizes(chunks) == [4, 4, 4]


class TestSplitChunksLegacy:
    def test_balanced_split_when_pbs_none(self):
        # 11 requests, mb=8 — legacy balance picks 2 chunks ≈ [6, 5].
        sched = _split_scheduler(preferred_sizes=None, mb=8)
        reqs = _make_requests([i * 10 for i in range(11)])
        chunks, _ = sched.split_offline_batch(reqs)
        sizes = _chunk_sizes(chunks)
        assert sum(sizes) == 11
        # Balance keeps chunks within 1 of each other.
        assert max(sizes) - min(sizes) <= 1

    def test_single_chunk_when_n_le_mb(self):
        sched = _split_scheduler(preferred_sizes=None, mb=8)
        reqs = _make_requests([10] * 5)
        chunks, orig = sched.split_offline_batch(reqs)
        assert _chunk_sizes(chunks) == [5]
        assert orig is None


class TestSortByLength:
    def test_chunks_are_length_sorted(self):
        # Mixed lengths; chunks should land in ascending num_frames order.
        sched = _split_scheduler(preferred_sizes=[4], mb=8)
        reqs = _make_requests([100, 10, 50, 200, 80, 30, 60, 20])
        chunks, orig = sched.split_offline_batch(reqs)
        # 8 requests, preferred=[4] → [4, 4].
        assert _chunk_sizes(chunks) == [4, 4]
        # Within each chunk, num_frames is non-decreasing; across chunks
        # the first chunk holds the smallest 4.
        first_lens = sorted(r.num_frames for r in chunks[0])
        second_lens = sorted(r.num_frames for r in chunks[1])
        assert first_lens == [10, 20, 30, 50]
        assert second_lens == [60, 80, 100, 200]
        assert orig is not None


class TestSplitPacks:
    def test_packs_bounded_by_token_budget(self):
        # subsampling_rate=4 → each 200-frame utt is 50 post-subsampling tokens.
        # budget=120 → two utts (100) fit, a third (150) overflows → [2, 1].
        sched = _split_scheduler(preferred_sizes=None, enable_packing=True, max_packed_frames=120)
        reqs = _make_requests([200, 200, 200])
        chunks, orig = sched.split_offline_batch(reqs)
        assert _chunk_sizes(chunks) == [2, 1]
        assert orig is not None

    def test_packing_takes_precedence_over_frames(self):
        # enable_packing wins even when max_batch_frames is also set.
        cfg = EngineConfig(
            ckpt_dir="/tmp/fake",
            service_mode="offline",
            max_batch_size=64,
            enable_sequence_packing=True,
            max_packed_frames=120,
            max_batch_frames=800,
        )
        sched = Scheduler(cfg)
        chunks, _ = sched.split_offline_batch(_make_requests([200, 200, 200]))
        assert _chunk_sizes(chunks) == [2, 1]

    def test_oversized_utt_ships_as_own_pack(self):
        sched = _split_scheduler(preferred_sizes=None, enable_packing=True, max_packed_frames=60)
        # 200//4 = 50 ≤ 60 each, but two would be 100 > 60 → one per pack.
        chunks, _ = sched.split_offline_batch(_make_requests([200, 200]))
        assert _chunk_sizes(chunks) == [1, 1]


def test_empty_batch_returns_empty():
    sched = _split_scheduler(preferred_sizes=None)
    chunks, orig = sched.split_offline_batch([])
    assert chunks == []
    assert orig is None


# ---------------------------------------------------------------------------
# Admission bookkeeping
#
# This class lived in ``test_engine.py``, which is how the scheduler ended up
# with a fourth request builder and a fourth config builder.
# ---------------------------------------------------------------------------


class TestScheduler:
    """Admission bookkeeping: what ``schedule()`` returns and what it counts.

    ``_make_config`` / ``_make_request`` are gone: this file's
    ``_config`` and ``_preferred_streaming`` build the same objects, and three
    near-identical request builders were the reason the scheduler's tests
    could disagree with each other about what a streaming request looks like.
    """

    def _make_config(self, max_batch_size=4):
        return _preferred_config(max_batch_size=max_batch_size)

    def _make_request(self, n_chunks=3):
        return _preferred_streaming(n_chunks=n_chunks)

    def test_add_and_schedule(self):
        from oasr.engine.scheduler import Scheduler

        sched = Scheduler(self._make_config())
        req = self._make_request()
        sched.add_request(req)

        output = sched.schedule()
        assert len(output.newly_admitted) == 1
        assert req in output.running_streams
        assert sched.num_running == 1
        assert sched.num_waiting == 0

    def test_max_batch_size_respected(self):
        from oasr.engine.scheduler import Scheduler

        sched = Scheduler(self._make_config(max_batch_size=2))
        reqs = [self._make_request() for _ in range(5)]
        for r in reqs:
            sched.add_request(r)

        output = sched.schedule()
        assert len(output.newly_admitted) == 2
        assert sched.num_running == 2
        assert sched.num_waiting == 3

    def test_finish_request(self):
        from oasr.engine.scheduler import Scheduler

        sched = Scheduler(self._make_config())
        req = self._make_request()
        sched.add_request(req)
        sched.schedule()
        finished = sched.finish_request(req.request_id)
        assert finished is req
        assert sched.num_running == 0

    def test_running_streams_surfaces_all_admitted(self):
        from oasr.engine.scheduler import Scheduler

        sched = Scheduler(self._make_config())
        r1 = self._make_request()
        r2 = self._make_request(n_chunks=0)  # no audio — still admitted
        sched.add_request(r1)
        sched.add_request(r2)
        output = sched.schedule()
        assert r1 in output.running_streams
        assert r2 in output.running_streams

    def test_has_pending(self):
        from oasr.engine.scheduler import Scheduler

        sched = Scheduler(self._make_config())
        assert not sched.has_pending()
        req = self._make_request()
        sched.add_request(req)
        assert sched.has_pending()
        sched.schedule()
        sched.finish_request(req.request_id)
        assert not sched.has_pending()

    def test_abort_waiting(self):
        from oasr.engine.scheduler import Scheduler

        sched = Scheduler(self._make_config())
        req = self._make_request()
        sched.add_request(req)
        aborted = sched.abort_request(req.request_id)
        assert aborted is req
        assert not sched.has_pending()

    def test_fcfs_ordering(self):
        from oasr.engine.scheduler import Scheduler

        sched = Scheduler(self._make_config(max_batch_size=2))
        r1 = self._make_request()
        r2 = self._make_request()
        r3 = self._make_request()
        sched.add_request(r1)
        sched.add_request(r2)
        sched.add_request(r3)

        output = sched.schedule()
        admitted_ids = [r.request_id for r in output.newly_admitted]
        assert admitted_ids == [r1.request_id, r2.request_id]


# ---------------------------------------------------------------------------
# Window policy: length-sorted batches from a bounded window of the oldest
# ---------------------------------------------------------------------------


def _window_scheduler(mb: int = 4, factor: int = 4, **kw) -> Scheduler:
    cfg = _make_config(max_batch_size=mb, schedule_policy="window", **kw)
    cfg.length_window_factor = factor
    return Scheduler(cfg)


def _padded(batch: List[Request]) -> int:
    return max(r.num_frames for r in batch) * len(batch) - sum(r.num_frames for r in batch)


class TestWindowPolicy:
    """Batches are length-sorted, but only within the oldest ``cap * factor``
    requests, and the oldest is always in the batch — so nothing starves and no
    ``max_wait_time`` flush is needed to guarantee progress."""

    def test_below_capacity_it_is_fifo(self):
        sched = _window_scheduler(mb=4)
        reqs = _make_requests([900, 100, 500])
        for r in reqs:
            sched.add_request(r)
        assert sched.schedule_offline() == reqs

    def test_the_oldest_request_always_ships(self):
        sched = _window_scheduler(mb=2, factor=4)
        # The anchor is an outlier; the least-padded pair overall is (100, 100),
        # but the pair must contain the anchor.
        reqs = _make_requests([1000, 100, 100, 900, 120])
        for r in reqs:
            sched.add_request(r)
        batch = sched.schedule_offline()
        assert reqs[0] in batch
        assert [r.num_frames for r in batch] == [1000, 900]

    def test_it_takes_the_least_padded_run_and_keeps_arrival_order(self):
        sched = _window_scheduler(mb=3, factor=4)
        reqs = _make_requests([500, 100, 510, 110, 490, 105, 900])
        for r in reqs:
            sched.add_request(r)
        batch = sched.schedule_offline()
        assert [r.num_frames for r in batch] == [500, 510, 490]
        # The passed-over requests keep their arrival order in the queue.
        rest = [r.num_frames for r in sched._offline_waiting]  # noqa: SLF001
        assert rest == [100, 110, 105, 900]

    def test_it_pads_no_more_than_fifo(self):
        import random

        rng = random.Random(0)
        frames = [rng.randint(150, 1000) for _ in range(256)]
        fifo_waste = sum(
            _padded(_make_requests(frames[i : i + 16])) for i in range(0, len(frames), 16)
        )
        sched = _window_scheduler(mb=16, factor=4)
        for r in _make_requests(frames):
            sched.add_request(r)
        waste, served = 0, 0
        while True:
            batch = sched.schedule_offline()
            if not batch:
                break
            waste += _padded(batch)
            served += len(batch)
        assert served == len(frames)
        assert waste < 0.5 * fifo_waste

    def test_reordering_is_bounded_by_the_window(self):
        """A request is only ever passed over while it is among the oldest
        ``cap * factor``, so it ships within ``factor`` batches of reaching the
        head of the queue."""
        mb, factor = 4, 2
        sched = _window_scheduler(mb=mb, factor=factor)
        reqs = _make_requests([100 + (i * 37) % 900 for i in range(40)])
        for r in reqs:
            sched.add_request(r)
        shipped_at = {}
        tick = 0
        while True:
            batch = sched.schedule_offline()
            if not batch:
                break
            for r in batch:
                shipped_at[r.request_id] = tick
            tick += 1
        for i, r in enumerate(reqs):
            fifo_tick = i // mb
            assert shipped_at[r.request_id] <= fifo_tick + factor * mb, (
                i,
                shipped_at[r.request_id],
            )

    def test_only_the_best_waiting_priority_class_is_mixed(self):
        sched = _window_scheduler(mb=2, factor=4)
        urgent = _make_requests([900, 890])
        deferred = _make_requests([895, 100])
        for r in deferred:
            r.priority = 1
        for r in deferred + urgent:
            sched.add_request(r)
        assert sched.schedule_offline() == urgent

    def test_the_frame_budget_narrows_the_batch(self):
        sched = _window_scheduler(mb=4, factor=2, max_batch_frames=1000)
        for r in _make_requests([400, 300, 300, 300, 300]):
            sched.add_request(r)
        batch = sched.schedule_offline()
        assert max(r.num_frames for r in batch) * len(batch) <= 1000
        assert batch[0].num_frames == 400

    def test_the_pad_ratio_guard_narrows_the_batch(self):
        """``max_offline_pad_ratio`` means here what it means under ``bucket``: a
        run padding more than that is not a candidate.  It used to be dropped
        silently, which went unnoticed only because the default policy was not
        this one."""
        frames = [1000, 100, 100, 100, 950]
        unguarded = _window_scheduler(mb=4, factor=2)
        for r in _make_requests(frames):
            unguarded.add_request(r)
        assert len(unguarded.schedule_offline()) == 4  # 4000 padded for 2150 useful

        sched = _window_scheduler(mb=4, factor=2, max_offline_pad_ratio=1.3)
        for r in _make_requests(frames):
            sched.add_request(r)
        # Four pad 1.86x and three 1.46x; the pair (1000, 950) pads 1.03x.
        assert [r.num_frames for r in sched.schedule_offline()] == [1000, 950]
        rest = [r.num_frames for r in sched._offline_waiting]  # noqa: SLF001
        assert rest == [100, 100, 100]

    def test_the_length_ratio_guard_narrows_the_batch(self):
        sched = _window_scheduler(mb=3, factor=2, length_bucket_ratio=0.88)
        for r in _make_requests([500, 300, 450, 420]):
            sched.add_request(r)
        # (420, 450, 500) is the least-padded triple, but 420 / 500 < 0.88.
        assert [r.num_frames for r in sched.schedule_offline()] == [500, 450]

    def test_the_anchor_ships_alone_when_no_run_passes_a_guard(self):
        sched = _window_scheduler(mb=4, factor=2, max_offline_pad_ratio=1.2)
        for r in _make_requests([1000, 100, 120]):
            sched.add_request(r)
        assert [r.num_frames for r in sched.schedule_offline()] == [1000]

    def test_a_decode_slot_limit_caps_the_batch(self):
        sched = _window_scheduler(mb=8)
        for r in _make_requests([200] * 8):
            sched.add_request(r)
        assert len(sched.schedule_offline(limit=3)) == 3


# ---------------------------------------------------------------------------
# The padding guard under a backlog
# ---------------------------------------------------------------------------


def _guarded(policy: str, frames: Sequence[int], **kw) -> Scheduler:
    """A scheduler at ``max_offline_pad_ratio`` 4 that tightens to 1.25 from 8
    waiting, whatever the batch's padded width unless ``kw`` says otherwise."""
    cfg = _make_config(max_batch_size=4, schedule_policy=policy, max_offline_pad_ratio=4.0)
    cfg.max_offline_pad_ratio_backlogged = 1.25
    cfg.offline_backlog_requests = 8
    cfg.offline_backlog_pad_free_frames = None
    for k, v in kw.items():
        setattr(cfg, k, v)
    sched = Scheduler(cfg)
    for r in _make_requests(list(frames)):
        sched.add_request(r)
    return sched


def _pad_ratio(batch: List[Request]) -> float:
    return max(r.num_frames for r in batch) * len(batch) / sum(r.num_frames for r in batch)


class TestBackloggedPadGuard:
    """Padding is free while the host is the bottleneck and costs throughput once
    the GPU is, so ``max_offline_pad_ratio_backlogged`` applies only from
    ``offline_backlog_requests`` held -- a count the executor passes in."""

    # Together they pad 1.33x: inside 4, outside 1.25.
    FRAMES = [1000, 500, 1000, 500]

    @pytest.mark.parametrize("policy", ["bucket", "sjf", "window"])
    def test_a_backlog_tightens_the_guard(self, policy):
        light = _guarded(policy, self.FRAMES).schedule_offline(backlog=7)
        assert len(light) == 4, "below the threshold the configured ratio holds"

        loaded = _guarded(policy, self.FRAMES).schedule_offline(backlog=8)
        assert len(loaded) < 4
        assert _pad_ratio(loaded) <= 1.25

    def test_none_keeps_one_ratio_at_every_load(self):
        sched = _guarded("bucket", self.FRAMES, max_offline_pad_ratio_backlogged=None)
        assert len(sched.schedule_offline(backlog=10_000)) == 4

    def test_a_tighter_configured_ratio_is_kept(self):
        """The backlog tightens the guard; it never loosens one set tighter."""
        sched = _guarded("bucket", [1000, 850, 820], max_offline_pad_ratio=1.1)
        # Under 1.25 all three fit (1.12x); under 1.1 the third does not.
        assert [r.num_frames for r in sched.schedule_offline(backlog=8)] == [1000, 850]

    def test_a_disabled_configured_ratio_is_still_tightened(self):
        sched = _guarded("bucket", self.FRAMES, max_offline_pad_ratio=0.0)
        assert _pad_ratio(sched.schedule_offline(backlog=8)) <= 1.25

    @pytest.mark.parametrize("policy", ["bucket", "sjf", "window"])
    def test_a_batch_within_the_free_frames_keeps_the_configured_ratio(self, policy):
        """A forward that small is host-bound: its padding costs no GPU time, so
        narrowing it would only add steps.  The line is the padded width of
        the batch the configured ratio forms."""
        # 4 rows x 1000 frames: 4000 padded.
        at = _guarded(policy, self.FRAMES, offline_backlog_pad_free_frames=4000)
        assert len(at.schedule_offline(backlog=8)) == 4

        past = _guarded(policy, self.FRAMES, offline_backlog_pad_free_frames=3999)
        loaded = past.schedule_offline(backlog=8)
        assert len(loaded) < 4
        assert _pad_ratio(loaded) <= 1.25

    @pytest.mark.parametrize("policy", ["bucket", "sjf", "window"])
    def test_past_the_line_the_batch_narrows_all_the_way(self, policy):
        """Not merely until it fits under the line: a mid-width batch is still
        padded, and under a saturated GPU that padding costs."""
        sched = _guarded(policy, self.FRAMES, offline_backlog_pad_free_frames=3000)
        loaded = sched.schedule_offline(backlog=8)
        # 500, 500, 1000 pads 1.5x in 3000 frames, under the line: refused.
        assert _pad_ratio(loaded) <= 1.25

    def test_the_guard_s_limit_follows_the_padded_width(self):
        from oasr.engine.batching import PadGuard

        guard = PadGuard(ratio=1.25, base=4.0, free_frames=1000)
        assert guard.ratio_for(1000) == 4.0
        assert guard.ratio_for(1001) == 1.25
        assert PadGuard(ratio=1.25, base=4.0).ratio_for(1) == 1.25, "None: every batch"

    def test_a_policy_without_the_argument_keeps_working(self, monkeypatch):
        """A policy registered before ``pad_guard`` existed does not declare
        ``takes_pad_guard``, so the scheduler never passes it one."""
        from oasr.engine.batching import base as batching_base
        from oasr.engine.batching.base import BatchingPolicy

        seen = []

        class Plain(BatchingPolicy):
            name = "plain"

            def select_offline_batch(self, queue, config, limit=None):
                seen.append(config.max_offline_pad_ratio)
                return [queue.popleft()]

        monkeypatch.setitem(batching_base._BATCHING, "plain", Plain)  # noqa: SLF001
        sched = _guarded("plain", self.FRAMES)
        assert len(sched.schedule_offline(backlog=10_000)) == 1
        assert seen == [4.0]


class TestPaddingFreeSelection:
    """A sequence-packed forward computes no padded frame, so neither padding
    guard has anything to save it: the engine turns both off for it."""

    @pytest.mark.parametrize("policy", ["bucket", "sjf", "window"])
    def test_neither_guard_narrows_a_padding_free_batch(self, policy):
        sched = _guarded(policy, TestBackloggedPadGuard.FRAMES, max_offline_pad_ratio=1.1)
        sched.set_offline_padding_free(True)
        assert len(sched.schedule_offline(backlog=10_000)) == 4

    def test_switched_back_the_guards_return(self):
        sched = _guarded("bucket", TestBackloggedPadGuard.FRAMES)
        sched.set_offline_padding_free(True)
        sched.set_offline_padding_free(False)
        assert _pad_ratio(sched.schedule_offline(backlog=8)) <= 1.25

    def test_the_guards_that_are_never_defaulted_still_apply(self):
        """``max_batch_frames`` is a memory bound someone set, not a padding
        default: it still narrows the batch."""
        sched = _window_scheduler(mb=4, factor=2, max_batch_frames=1000)
        sched.set_offline_padding_free(True)
        for r in _make_requests([400, 300, 300, 300, 300]):
            sched.add_request(r)
        batch = sched.schedule_offline()
        assert max(r.num_frames for r in batch) * len(batch) <= 1000

    def test_the_policy_reads_the_config_live(self):
        """A view, not a copy: a field set on the config after the switch is the
        one the policy reads."""
        cfg = _make_config(max_batch_size=4, schedule_policy="window", max_offline_pad_ratio=4.0)
        sched = Scheduler(cfg)
        sched.set_offline_padding_free(True)
        cfg.max_batch_size = 2
        for r in _make_requests([100] * 4):
            sched.add_request(r)
        assert len(sched.schedule_offline()) == 2


# ---------------------------------------------------------------------------
# Priority: lower is sooner, clamped at the default, and bounded by the wait
# ---------------------------------------------------------------------------

_POLICIES = ["fcfs", "bucket", "sjf", "window"]


def _offline(priority: int = 0, num_frames: int = 200) -> Request:
    req = Request("audio.wav", streaming=False, priority=priority)
    req.num_frames = num_frames
    return req


def _streaming(priority: int = 0) -> Request:
    req = _preferred_streaming()
    req.priority = priority
    return req


class TestPriority:
    """``priority`` is a queue order: lower is sooner, and 0 is the default.

    Three defects made it the opposite of that.  ``_insert_ordered`` appended any
    priority-0 request without looking, so the default class queued behind every
    deferred one.  The wait bound read only the head of the queue, which is the
    best class's oldest, so a deferred request that had waited past
    ``max_wait_time`` was never flushed while better work kept arriving -- and
    the streaming sort applied the bound within each class only.  And a client
    could send any ``i32``, so a negative value put one client ahead of everyone.
    """

    TICK_S = 0.1
    MAX_WAIT_S = 0.15  # overdue on the second tick, clear of the boundary

    @pytest.mark.parametrize("policy", _POLICIES)
    def test_the_default_class_is_served_before_deferred_requests(self, monkeypatch, policy):
        monkeypatch.setattr(time, "monotonic", _Clock())
        sched = Scheduler(_make_config(max_batch_size=1, schedule_policy=policy))
        deferred = [_offline(priority=5) for _ in range(3)]
        urgent = _offline()
        for r in deferred + [urgent]:
            sched.add_request(r)
        assert sched.schedule_offline() == [urgent]

    @pytest.mark.parametrize("cohort", [True, False], ids=["cohort", "fifo"])
    def test_the_default_class_is_admitted_before_deferred_streams(self, monkeypatch, cohort):
        monkeypatch.setattr(time, "monotonic", _Clock())
        sched = Scheduler(
            EngineConfig(ckpt_dir="/tmp/fake", max_batch_size=1, streaming_cohort_admit=cohort)
        )
        deferred = [_streaming(priority=5) for _ in range(3)]
        urgent = _streaming()
        for r in deferred + [urgent]:
            sched.add_request(r)
        new, _ = sched.schedule_streaming()
        assert new == [urgent]

    def test_classes_stay_in_order_behind_an_overdue_head(self, monkeypatch):
        """An insert must not land inside the overdue requests at the head.

        Those are in arrival order, not by priority, so a scan from the front
        for the first worse class finds one there and files the new request
        ahead of better ones waiting behind them.
        """
        clock = _Clock()
        monkeypatch.setattr(time, "monotonic", clock)
        sched = Scheduler(_make_config(max_batch_size=1, schedule_policy="fcfs"))
        sched._config.max_wait_time = self.MAX_WAIT_S  # noqa: SLF001
        old_a = _offline(priority=5)
        sched.add_request(old_a)
        clock.now += 0.01
        sched.add_request(_offline(priority=6))
        clock.now += 1.0
        sched.add_request(_offline(priority=0))
        sched.add_request(_offline(priority=3))
        assert sched.schedule_offline() == [old_a]
        # The queue is now [old_b (overdue), 0, 3].
        sched.add_request(_offline(priority=1))
        served = [sched.schedule_offline()[0].priority for _ in range(4)]
        assert served == [6, 0, 1, 3]

    def test_a_request_filed_ahead_of_an_overdue_one_does_not_jump_it(self, monkeypatch):
        """The bound runs only when it can have work, and a request filed at the
        front -- here ahead of an overdue deferred one -- is such a moment even
        though nothing new has turned overdue."""
        clock = _Clock()
        monkeypatch.setattr(time, "monotonic", clock)
        sched = Scheduler(_make_config(max_batch_size=1, schedule_policy="fcfs"))
        sched._config.max_wait_time = self.MAX_WAIT_S  # noqa: SLF001
        sched.add_request(_offline(priority=5))
        clock.now += 0.01
        old_b = _offline(priority=5)
        sched.add_request(old_b)
        clock.now += 1.0
        sched.schedule_offline()
        urgent = _offline()
        sched.add_request(urgent)  # no priority <= 0 is waiting: filed at the front
        assert sched.schedule_offline() == [old_b]
        assert sched.schedule_offline() == [urgent]

    def test_the_bound_reads_the_queue_only_when_it_can_have_work(self, monkeypatch):
        """Re-reading every arrival time on every selection was most of a
        selection's cost on a deep queue.  Nothing turns overdue before the
        oldest request does, and once all are overdue nothing more can."""
        clock = _Clock()
        monkeypatch.setattr(time, "monotonic", clock)
        calls = []
        real = scheduler_module.promote_overdue
        monkeypatch.setattr(
            scheduler_module, "promote_overdue", lambda q, w: calls.append(len(q)) or real(q, w)
        )
        sched = Scheduler(_make_config(max_batch_size=2, schedule_policy="window"))
        sched._config.max_wait_time = self.MAX_WAIT_S  # noqa: SLF001
        for _ in range(12):
            sched.add_request(_offline())
        shipped = len(sched.schedule_offline()) + len(sched.schedule_offline())
        assert calls == []
        clock.now += 1.0
        while sched.num_waiting_offline:
            shipped += len(sched.schedule_offline())
        assert shipped == 12
        assert calls == [8]

    @pytest.mark.parametrize("better", [0, 1])
    @pytest.mark.parametrize("policy", _POLICIES)
    def test_a_deferred_request_ships_once_overdue_under_load(self, monkeypatch, policy, better):
        """A full batch of better work arrives every tick, and one deferred
        request waits.  It must wait while it is within the bound -- that is
        what priority is for -- and ship on the first tick it is past it."""
        clock = _Clock()
        monkeypatch.setattr(time, "monotonic", clock)
        cap = 4
        sched = Scheduler(_make_config(max_batch_size=cap, schedule_policy=policy))
        sched._config.max_wait_time = self.MAX_WAIT_S  # noqa: SLF001
        deferred = _offline(priority=5, num_frames=900)
        sched.add_request(deferred)
        shipped_at = None
        for tick in range(1, 8):
            clock.now += self.TICK_S
            for _ in range(cap):
                sched.add_request(_offline(priority=better))
            if deferred in sched.schedule_offline():
                shipped_at = tick
                break
        assert shipped_at == 2

    @pytest.mark.parametrize("better", [0, 1])
    @pytest.mark.parametrize("cohort", [True, False], ids=["cohort", "fifo"])
    def test_a_deferred_stream_is_admitted_once_overdue_under_load(
        self, monkeypatch, cohort, better
    ):
        clock = _Clock()
        monkeypatch.setattr(time, "monotonic", clock)
        slots = 2
        sched = Scheduler(
            EngineConfig(
                ckpt_dir="/tmp/fake",
                max_batch_size=slots,
                streaming_cohort_admit=cohort,
                max_wait_time=self.MAX_WAIT_S,
            )
        )
        deferred = _streaming(priority=5)
        sched.add_request(deferred)
        admitted_at = None
        for tick in range(1, 8):
            clock.now += self.TICK_S
            for _ in range(slots):
                sched.add_request(_streaming(priority=better))
            new, running = sched.schedule_streaming()
            if deferred in new:
                admitted_at = tick
                break
            for req in running:
                sched.finish_request(req.request_id)
        assert admitted_at == 2

    def test_an_sjf_flush_ships_the_oldest_not_the_sorted_head(self, monkeypatch):
        """``sjf`` sorts the queue in place, so its head is the shortest request
        left by the last sort, and a flush anchored there skips the long request
        that has waited longest."""
        clock = _Clock()
        monkeypatch.setattr(time, "monotonic", clock)
        sched = Scheduler(_make_config(max_batch_size=1, schedule_policy="sjf"))
        long = _offline(num_frames=900)
        sched.add_request(long)
        clock.now += 0.01
        for _ in range(3):
            sched.add_request(_offline(num_frames=100))
        assert sched.schedule_offline()[0].num_frames == 100
        clock.now += 1.0
        assert sched.schedule_offline() == [long]

    def test_a_window_flush_mixes_overdue_requests_of_any_class(self, monkeypatch):
        """Once overdue, a request has outrun its class: the window takes the
        overdue requests, then the best class waiting -- never a fresh request
        of a worse class."""
        clock = _Clock()
        monkeypatch.setattr(time, "monotonic", clock)
        sched = _window_scheduler(mb=3, factor=4)
        sched._config.max_wait_time = self.MAX_WAIT_S  # noqa: SLF001
        old_a = _offline(priority=5, num_frames=500)
        sched.add_request(old_a)
        clock.now += 0.01
        old_b = _offline(num_frames=510)
        sched.add_request(old_b)
        clock.now += 1.0
        fresh_worse = _offline(priority=7, num_frames=505)
        fresh_best = _offline(priority=1, num_frames=490)
        sched.add_request(fresh_worse)
        sched.add_request(fresh_best)
        assert sched.schedule_offline() == [old_a, old_b, fresh_best]

    def test_a_negative_priority_is_clamped_to_the_default(self):
        assert Request("audio.wav", priority=-7).priority == 0
        assert Request("audio.wav", priority=3).priority == 3

    def test_a_negative_priority_does_not_overtake_the_default(self, monkeypatch):
        monkeypatch.setattr(time, "monotonic", _Clock())
        sched = Scheduler(_make_config(max_batch_size=1, schedule_policy="fcfs"))
        first = _offline()
        sched.add_request(first)
        sched.add_request(_offline(priority=-(2**31)))
        assert sched.schedule_offline() == [first]
