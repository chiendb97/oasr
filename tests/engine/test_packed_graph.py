# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""The packed offline forward's CUDA graphs (``oasr/engine/packed_graph.py``).

On a small randomly-initialised Conformer, in fp16 on CUDA -- the dtype the
engine serves, so every launcher's preconditions are reached:

* **the ladder** -- token buckets, and the capacity each one runs at;
* **bit-exactness** -- a replay is the eager forward at the same capacity, bit
  for bit, whichever batch the graph was captured with, so an utterance never
  decodes differently for having had a graph;
* **isolation** -- one utterance's log-probs do not move when another in its
  batch changes, nor with the padding that fills the bucket;
* **startup** -- the whole ladder captured at construction, largest first, and
  never a capture at run time;
* **every miss counted** -- deferral, saturation, eviction, memory, an
  uncapturable forward, an out-of-memory capture, and a batch no bucket holds.

The engine's use of it, on a real checkpoint, is in ``test_engine.py``.
"""

from __future__ import annotations

from typing import List, Sequence

import pytest
import torch
from helpers import tiny_conformer

from oasr.engine import packed_graph as packed_graph_module
from oasr.engine.packed_graph import PackedOfflineGraphs, token_buckets

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DTYPE = torch.float16


@pytest.fixture(scope="module")
def model():
    return tiny_conformer().to("cuda", DTYPE)


def _cache(model, **kw) -> PackedOfflineGraphs:
    kw.setdefault("max_tokens", 512)
    kw.setdefault("max_rows", 6)
    kw.setdefault("max_frames", 600)
    return PackedOfflineGraphs(model=model, device=torch.device("cuda"), **kw)


def _batch(lengths: Sequence[int], seed: int = 0, width: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    width = max(width, max(lengths))
    feats = torch.randn(len(lengths), width, 80, device="cuda", dtype=DTYPE, generator=g)
    return feats, torch.tensor(list(lengths), device="cuda", dtype=torch.int32)


@torch.no_grad()
def _run(cache, lengths: Sequence[int], seed: int = 0, defer: bool = False):
    feats, lens = _batch(lengths, seed)
    with cache.deferring(defer):
        return cache.run(feats, lens, list(lengths))


@torch.no_grad()
def _eager_at_capacity(cache, model, lengths: Sequence[int], seed: int = 0):
    """The forward a replay must equal: the batch laid out at its bucket's capacity."""
    feats, _ = _batch(lengths, seed)
    enc = model.encoder
    extent = enc.packed_extent(list(lengths), feats.size(1))
    cap = cache.capacity(cache.token_bucket(extent.num_tokens))
    layout = enc.packed_layout(extent, feats.device, cap)
    row = feats.reshape(-1, feats.size(2)).index_select(0, layout.input_index).unsqueeze(0)
    return cache._unpack(model.forward_packed_row(row, layout), layout, len(lengths))


def _equal(a, b) -> bool:
    return torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


# ---------------------------------------------------------------------------
# The ladder
# ---------------------------------------------------------------------------


class TestTokenBuckets:
    def test_the_ladder_pads_a_batch_by_at_most_an_eighth(self):
        ladder = token_buckets(8192)
        assert ladder[0] == 4 and ladder[-1] == 8192
        assert ladder == sorted(set(ladder))
        assert all(n % 4 == 0 for n in ladder)
        for lo, hi in zip(ladder, ladder[1:]):
            # A batch of ``lo + 1`` tokens runs at ``hi``.
            assert hi - lo <= max(4, lo // 8), (lo, hi)

    def test_the_top_is_the_budget_whatever_it_is(self):
        assert token_buckets(1000)[-1] == 1000
        assert token_buckets(1)[-1] == 4

    def test_a_count_runs_at_the_smallest_bucket_that_holds_it(self, model):
        cache = _cache(model)
        assert cache.token_bucket(1) == 4 and cache.token_bucket(33) == 36
        assert cache.token_bucket(512) == 512 and cache.token_bucket(513) is None

    def test_a_bucket_holds_every_batch_within_its_envelope(self, model):
        """Any batch of at most ``max_rows`` rows, ``max_frames`` frames a row and
        the ladder's tokens fits its bucket: the only oversized batch is one past
        those three."""
        cache = _cache(model, max_tokens=4096, max_rows=6, max_frames=600)
        enc = model.encoder
        gen = torch.Generator().manual_seed(0)
        for _ in range(300):
            rows = int(torch.randint(1, 7, (1,), generator=gen))
            lengths = torch.randint(0, 601, (rows,), generator=gen).tolist()
            extent = enc.packed_extent(lengths, 600)
            bucket = cache.token_bucket(extent.num_tokens)
            assert bucket is not None
            assert cache.capacity(bucket).holds(extent), (lengths, bucket)

    def test_the_padding_fits_one_segment_of_every_bucket(self, model):
        cache = _cache(model, max_tokens=8192, max_frames=100)
        ladder = cache.token_buckets
        for prev, bucket in zip([0] + ladder, ladder):
            assert cache.capacity(bucket).seg_len >= min(bucket, bucket - prev)


# ---------------------------------------------------------------------------
# Bit-exactness and isolation
# ---------------------------------------------------------------------------

BATCHES: List[List[int]] = [[120], [120, 77, 50], [300, 41, 200, 9, 133, 260], [7, 300]]


class TestReplayIsTheCapacityForward:
    @pytest.mark.parametrize("lengths", BATCHES, ids=str)
    def test_a_replay_equals_the_eager_forward_at_its_capacity(self, model, lengths):
        cache = _cache(model)
        deferred = _run(cache, lengths, defer=True)  # eager, at the capacity
        assert cache.fallback_deferred == 1 and cache.hits == 0
        captured = _run(cache, lengths)  # captured, then replayed
        replayed = _run(cache, lengths)
        assert cache.captures == 1 and cache.hits == 2
        assert _equal(deferred, captured) and _equal(captured, replayed)
        assert _equal(replayed, _eager_at_capacity(cache, model, lengths))

    def test_a_miss_runs_the_extents_a_replay_runs(self, model, monkeypatch):
        """On a tiny model the batch's own extents and its bucket's happen to
        round alike; on a real one they do not (``TestOnARealCheckpoint``).  So
        the contract is checked where it is made: whatever serves the batch is
        handed the capacity's row and layout."""
        cache = _cache(model)
        seen = []
        real = model.forward_packed_row

        def spy(row, layout, out=None):
            seen.append((tuple(row.shape), layout.num_tokens, layout.num_segs, layout.max_seg_len))
            return real(row, layout, out=out)

        monkeypatch.setattr(model, "forward_packed_row", spy)
        lengths = [300, 41, 200]
        _run(cache, lengths, defer=True)
        deferred = seen[-1]
        _run(cache, lengths)  # the capture's warm-up and its recording
        cap = cache.capacity(cache.token_bucket(sum(_tokens(model, lengths))))
        assert deferred == seen[-1] == seen[-2]
        assert deferred == ((1, cap.input_frames, 80), cap.tokens, cap.segments, cap.seg_len)

    def test_a_graph_serves_any_batch_its_bucket_holds(self, model):
        """Captured with one batch, replayed with another of a different shape:
        the layout is rewritten whole, so nothing of the first survives."""
        cache = _cache(model)
        first, second = [120, 77, 50], [40, 160, 30, 20]  # 58 tokens each
        _run(cache, first, seed=1)
        assert cache.token_bucket(sum(_tokens(model, second))) == cache.token_bucket(
            sum(_tokens(model, first))
        )
        got = _run(cache, second, seed=2)
        assert cache.captures == 1 and cache.hits == 2
        assert _equal(got, _eager_at_capacity(cache, model, second, seed=2))

    def test_frames_past_a_rows_length_are_zero(self, model):
        cache = _cache(model)
        lengths = [300, 41, 200]
        log_probs, out_lengths = _run(cache, lengths)
        assert out_lengths.tolist() == _tokens(model, lengths)
        for b, n in enumerate(out_lengths.tolist()):
            assert not log_probs[b, n:].any()
        assert log_probs[:, :1].ne(0).all()

    def test_it_matches_the_exact_packed_forward_to_rounding(self, model):
        cache = _cache(model)
        lengths = [300, 41, 200, 133]
        feats, lens = _batch(lengths)
        log_probs, out_lengths = _run(cache, lengths)
        with torch.no_grad():
            ref, ref_lengths = model.forward_offline_packed(feats, lens, lengths)
        assert torch.equal(out_lengths, ref_lengths.to(out_lengths.dtype))
        for b, n in enumerate(out_lengths.tolist()):
            torch.testing.assert_close(log_probs[b, :n], ref[b, :n], atol=3e-2, rtol=1e-2)

    def test_an_utterance_never_reads_another(self, model):
        """Bit for bit: rewrite another utterance of the batch, and this one's
        log-probs, replayed at the same bucket, do not move."""
        cache = _cache(model)
        lengths = [200, 150, 90]
        feats, lens = _batch(lengths, seed=3)
        other = feats.clone()
        other[1:] = torch.randn_like(other[1:]) * 10
        with torch.no_grad():
            a, a_len = cache.run(feats, lens, lengths)
            b, _ = cache.run(other, lens, lengths)
        assert cache.hits == 2
        n = int(a_len[0])
        assert torch.equal(a[0, :n], b[0, :n])
        assert not torch.equal(a[1], b[1])

    def test_the_padding_computes_and_stays_finite(self, model):
        """The tokens that fill a bucket are segments of their own, so every row
        of the replayed forward is a token of some segment and finite."""
        cache = _cache(model)
        _run(cache, [41])  # 9 tokens in the 12-token bucket
        (state,) = cache._captured.values()
        assert state.out.shape[1] == 12
        assert torch.isfinite(state.out).all()


def _tokens(model, lengths: Sequence[int]) -> List[int]:
    extent = model.encoder.packed_extent(list(lengths), max(lengths))
    return extent.out_frames.tolist()


# ---------------------------------------------------------------------------
# Startup capture
# ---------------------------------------------------------------------------


class TestStartupPlan:
    def test_every_bucket_is_captured_largest_first(self, model):
        cache = _cache(model, max_tokens=256, capture_mode="startup")
        taken = cache.prewarm(80, DTYPE)
        assert taken == cache.planned == cache.captures == len(cache.token_buckets)
        assert list(cache._captured) == cache.token_buckets[::-1]
        # The largest sized the shared buffers once: no capture grew them.
        assert all(b.generation == 1 for b in cache._buffers.values())

    def test_a_run_replays_and_never_captures(self, model):
        cache = _cache(model, max_tokens=256, capture_mode="startup")
        cache.prewarm(80, DTYPE)
        captures = cache.captures
        for lengths in ([120], [120, 77, 50], [300, 200, 133]):
            got = _run(cache, lengths)
            assert _equal(got, _eager_at_capacity(cache, model, lengths))
        assert cache.captures == captures and cache.hits == 3

    def test_up_to_captures_the_buckets_below_it(self, model):
        cache = _cache(model, max_tokens=256, capture_mode="startup")
        cache.prewarm(80, DTYPE, up_to=40)
        assert sorted(cache._captured) == [n for n in cache.token_buckets if n <= 40]
        _run(cache, [300])  # 74 tokens: a bucket the plan left out
        assert cache.fallback_unplanned == 1 and cache.captures == len(cache._captured)

    def test_a_planned_bucket_cut_by_the_cap_runs_eager_and_counts(self, model):
        cache = _cache(model, max_tokens=256, capture_mode="startup", max_captures=3)
        cache.prewarm(80, DTYPE)
        assert sorted(cache._captured) == cache.token_buckets[-3:]
        got = _run(cache, [41])
        assert cache.fallback_saturated == 1 and cache.hits == 0
        assert _equal(got, _eager_at_capacity(cache, model, [41]))


# ---------------------------------------------------------------------------
# Every miss counted
# ---------------------------------------------------------------------------


class TestFallbacks:
    def test_a_batch_no_bucket_holds_is_left_to_the_exact_forward(self, model):
        cache = _cache(model, max_tokens=64)
        assert _run(cache, [300]) is None  # 74 tokens, past the ladder
        assert cache.fallback_oversized == 1 and cache.captures == 0

    def test_a_segment_longer_than_a_capacity_covers_is_oversized(self, model):
        cache = _cache(model, max_tokens=512, max_frames=200)
        assert _run(cache, [300]) is None
        assert cache.fallback_oversized == 1

    def test_a_deferred_bucket_captures_once_the_backlog_clears(self, model):
        cache = _cache(model)
        _run(cache, [120], defer=True)
        _run(cache, [120], defer=True)
        assert cache.fallback_deferred == 2 and cache.captures == 0
        _run(cache, [120])
        assert cache.captures == 1 and cache.hits == 1
        _run(cache, [120], defer=True)  # a capture keeps replaying under a backlog
        assert cache.hits == 2 and cache.fallback_deferred == 2

    def test_a_bucket_captures_on_its_nth_sighting(self, model):
        """As the padded cache counts it: a sighting under a backlog still
        counts while the bucket is cold; once it is due, a backlog defers it
        without using the sighting up."""
        cache = _cache(model, capture_after=3)
        _run(cache, [120])
        _run(cache, [120], defer=True)
        assert cache.fallback_cold == 2 and cache.captures == 0
        _run(cache, [120], defer=True)
        _run(cache, [120], defer=True)
        assert cache.fallback_deferred == 2 and cache.captures == 0
        got = _run(cache, [120])
        assert cache.captures == 1 and cache.hits == 1
        assert _equal(got, _eager_at_capacity(cache, model, [120]))

    def test_a_full_cache_evicts_the_least_recently_replayed(self, model):
        cache = _cache(model, max_captures=2, evict_lru=True)
        for lengths in ([41], [120], [41], [300]):
            _run(cache, lengths)
        assert cache.evictions == 1
        assert sorted(cache._captured) == sorted(
            cache.token_bucket(sum(_tokens(model, x))) for x in ([41], [300])
        )

    def test_evicting_the_last_capture_leaves_the_cache_capturing(self, model):
        """With every graph of the pool reset, the next capture takes a pool of
        its own: one with no user left in it trips torch's ``use_count`` assert."""
        cache = _cache(model, max_captures=1, evict_lru=True)
        for lengths in ([41], [120], [300], [41]):
            _run(cache, lengths)
        assert cache.captures == 4 and cache.evictions == 3 and cache.capture_failures == 0
        cache.release()
        _run(cache, [120])
        assert cache.captures == 5 and cache.enabled

    def test_a_full_cache_without_eviction_runs_eager(self, model):
        cache = _cache(model, max_captures=1, evict_lru=False)
        _run(cache, [41])
        got = _run(cache, [120])
        assert cache.fallback_saturated == 1 and cache.captures == 1
        assert _equal(got, _eager_at_capacity(cache, model, [120]))

    def test_a_bucket_refused_for_memory_and_every_larger_one_skip_the_warm_up(
        self, model, monkeypatch
    ):
        cache = _cache(model)
        monkeypatch.setattr(packed_graph_module, "read_device_memory", lambda device: (0, 1))
        got = _run(cache, [120])
        assert cache.fallback_budget == 1 and cache.captures == 0
        assert _equal(got, _eager_at_capacity(cache, model, [120]))
        warmups = []
        monkeypatch.setattr(cache, "_forward_bytes", lambda *a: warmups.append(a))
        _run(cache, [300])
        assert cache.fallback_budget == 2 and not warmups

    def test_an_uncapturable_forward_turns_the_cache_off_and_still_pads(self, model, monkeypatch):
        """A host read under capture: found by the probe, at the smallest bucket
        in a pool of its own, and every batch after runs its capacity eagerly."""
        cache = _cache(model)
        real = model.forward_packed_row

        def host_read(row, layout, out=None):
            if torch.cuda.is_current_stream_capturing():
                layout.cu_seqlens.tolist()
            return real(row, layout, out=out)

        monkeypatch.setattr(model, "forward_packed_row", host_read)
        got = _run(cache, [120, 77])
        assert not cache.enabled and cache.fallback_failed == 1 and cache.captures == 0
        again = _run(cache, [120, 77])
        assert cache.fallback_disabled == 1
        monkeypatch.undo()
        assert _equal(got, again)
        assert _equal(got, _eager_at_capacity(cache, model, [120, 77]))

    def test_an_out_of_memory_capture_releases_the_others(self, model, monkeypatch):
        cache = _cache(model)
        _run(cache, [41])
        assert cache.captures == 1 and cache.pool_bytes >= 0

        def oom(*args, **kwargs):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")

        monkeypatch.setattr(cache, "_record", oom)
        got = _run(cache, [300])
        assert not cache.enabled and cache.num_captured == 0 and cache.pool_bytes == 0
        assert cache.fallback_disabled == 1
        monkeypatch.undo()
        assert _equal(got, _eager_at_capacity(cache, model, [300]))

    def test_the_stats_name_what_the_metrics_export(self, model):
        from oasr.engine.metrics import OFFLINE_GRAPH_FALLBACK_REASONS

        cache = _cache(model)
        _run(cache, [41])
        stats = cache.stats()
        assert stats["captures"] == 1 and stats["hits"] == 1
        assert {"pool_bytes", "io_bytes", "planned_shapes", "startup_capture_s"} <= set(stats)
        assert all(
            f"fallback_{r}" in stats
            for r in OFFLINE_GRAPH_FALLBACK_REASONS
            if r != "padding"  # the padded cache's alone: a bucket pads no rows
        )
        assert stats["pad_overhead"] == pytest.approx(12 / 9)

    def test_release_is_idempotent(self, model):
        cache = _cache(model)
        _run(cache, [41])
        cache.release()
        cache.release()
        assert cache.num_captured == 0 and cache.io_bytes == 0
        _run(cache, [41])  # and the cache captures again
        assert cache.num_captured == 1


# ---------------------------------------------------------------------------
# On a real checkpoint
# ---------------------------------------------------------------------------


class TestOnARealCheckpoint:
    """A small batch is where the capacity matters: U2++ rounds one or three
    rows' own extents and their bucket's differently (a GEMM's configuration
    follows its row count), so a miss that ran the batch's own extents would
    decode differently from the replay it stood in for.  From about five rows
    the two agree bit for bit -- which is not the contract, and not asserted."""

    def test_a_miss_and_a_replay_give_the_same_log_probs(self, ckpt_dir: str, wav_dir: str):
        import assets
        from helpers.audio import waveforms
        from helpers.engine import make_engine

        from oasr.engine.request import Request

        assets.require_wavs(8)  # before an engine is built
        engine = make_engine(
            ckpt_dir,
            decoder_type="ctc_cuda",
            enable_sequence_packing=True,
            offline_graph_capture="lazy",
        )
        runner = engine._model_runner
        cache = runner.offline_graphs
        assert isinstance(cache, PackedOfflineGraphs)
        waves = waveforms(wav_dir, 8)
        # Whether one shape's two extents round alike depends on the GEMM
        # heuristic; across these, some do not.
        shapes = [[w] for w in waves[:6]] + [waves[:3], waves[5:8]]
        for batch in shapes:
            reqs = [Request(audio=w, streaming=False, sample_rate=16000) for w in batch]
            feats, lens = engine._input_processor.collate(reqs)
            host = [int(t) for t in lens.tolist()]
            cache.release()  # the engine's warm-up may have captured the bucket
            with torch.no_grad():
                with cache.deferring(True):
                    missed = runner.forward_offline_packed(feats, lens, host)
                replayed = runner.forward_offline_packed(feats, lens, host)
            assert cache.num_captured == 1, cache.stats()
            assert _equal(missed, replayed), host
