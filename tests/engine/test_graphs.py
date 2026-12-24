# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""CUDA-graph capture across the engine: four caches, one failure mode.

``oasr/engine/{offline_graph,graph_cache,predictor_graph,capture_recovery}.py``
each capture a different forward, and they share what makes capture hazardous:
it is *best-effort*, so a forward that reads a device value host-side
invalidates the capture stream and the cache answers by falling back to eager.
The swallowed failure is the bug -- an aborted ``torch.cuda.graph`` capture
strands every later allocation in the process and breaks CUDA RNG, so "the
transcript is still fine" is not evidence that the recovery worked.

They were four files because they were four commits. They are one file
because ``_SyncingEncoder`` -- the deliberate capture-breaker -- was copied
verbatim into two of them, three of them declared their own alias for the same
CUDA marker, and a change to the recovery path touches all four.

The shape/bucketing arithmetic runs anywhere; everything that captures is
gated by the module-level ``cuda`` marker.
"""

from __future__ import annotations

import gc
import weakref

import pytest
import torch

from oasr.engine.capture_recovery import (
    recover_from_failed_capture,
    restore_rng_after_failed_capture,
)
from oasr.engine.decoder_graph import (
    DEFAULT_MAX_CAPTURES,
    REPLACE_AFTER_MISSES,
    DecoderLoopGraphCache,
    DecoderPrefillGraphCache,
    DecoderStepGraphCache,
)
from oasr.engine.graph_cache import (
    CACHE_BUCKET_KNEE,
    cache_bucket_ladder,
    pick_cache_bucket,
    plan_prewarm_widths,
    round_up_bucket,
)
from oasr.engine.offline_graph import (
    FUSED,
    STARTUP_WIDEST_BUCKET,
    GraphedOfflineForward,
    resolve_batch_buckets,
)
from oasr.engine.predictor_graph import PredictorStepGraphCache as Cache
from oasr.engine.streaming_backend.paged import resolve_batch_widths

# ---------------------------------------------------------------------------
# The offline forward: shape buckets, bit-exact replay, and fallback accounting
# ---------------------------------------------------------------------------


class _StubConfig:
    def __init__(self, max_batch_size=32, preferred=None, explicit=None):
        self.max_batch_size = max_batch_size
        self.preferred_batch_size = preferred
        self.offline_graph_batch_buckets = explicit


def _cache(**kw):
    kw.setdefault("device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    kw.setdefault("batch_buckets", [1, 2, 4, 8])
    return GraphedOfflineForward(**kw)


class _Encoder(torch.nn.Module):
    """Small capturable stand-in with the engine's offline forward signature."""

    def __init__(self, feat_dim=16, hidden=32, sub=2):
        super().__init__()
        self.proj = torch.nn.Linear(feat_dim, hidden)
        self.out = torch.nn.Linear(hidden, hidden)
        self.sub = sub

    def forward_offline(self, features, lengths):
        x = torch.tanh(self.proj(features))[:, :: self.sub]
        return self.out(x), (lengths // self.sub).to(torch.int32)


class _PaddingSensitiveEncoder(_Encoder):
    """Trailing padding reaches the valid outputs, the way Zipformer's does.

    ``SimpleDownsample`` fills its last window by replicating the final frame,
    so how many frames follow the valid ones changes what that window averages.
    Measured on real weights the leak is ~2.5e-1 in bf16.  A padding-invariant
    stub cannot fail the consistency test below, so it would not be a test.
    """

    def forward_offline(self, features, lengths):
        t = features.size(1)
        pad = (-t) % 4
        if pad:
            features = torch.cat([features, features[:, -1:].expand(-1, pad, -1)], dim=1)
        x = torch.tanh(self.proj(features))
        x = x.reshape(x.size(0), -1, 4, x.size(2)).mean(dim=2)
        return self.out(x), (lengths // 4).to(torch.int32)


class _SyncingEncoder(_Encoder):
    """Reads a device value host-side, the way the Zipformer asserts used to.

    A ``.item()`` inside a capture region raises
    ``cudaErrorStreamCaptureInvalidated``; this is the shape of every forward the
    cache must refuse rather than keep re-attempting.
    """

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.calls = 0

    def forward_offline(self, features, lengths):
        self.calls += 1
        out, out_lengths = super().forward_offline(features, lengths)
        assert out.size(1) >= int(lengths.max().item()) // self.sub
        return out, out_lengths


# ---------------------------------------------------------------------------
# Bucketing / configuration (no CUDA)
# ---------------------------------------------------------------------------


class TestShapeBuckets:
    def test_frame_bucket_rounds_up_to_granularity(self):
        c = _cache(frame_granularity=64)
        assert c.frame_bucket(1) == 64
        assert c.frame_bucket(64) == 64
        assert c.frame_bucket(65) == 128
        assert c.frame_bucket(960) == 960

    def test_granularity_one_is_an_exact_key(self):
        """What a fixed-window frontend gets: no rounding, so no padding."""
        c = _cache(frame_granularity=1)
        for t in (1, 3000, 3001):
            assert c.frame_bucket(t) == t

    def test_pick_batch_bucket_is_the_smallest_fit(self):
        c = _cache(batch_buckets=[1, 4, 16])
        assert c.pick_batch_bucket(1) == 1
        assert c.pick_batch_bucket(2) == 4
        assert c.pick_batch_bucket(16) == 16
        assert c.pick_batch_bucket(17) is None  # oversized -> eager
        assert c.pick_batch_bucket(0) is None


class TestExplicitFrameBuckets:
    """``offline_graph_frame_buckets``: the configured lengths, not a ladder."""

    def test_a_length_pads_to_the_smallest_bucket_that_holds_it(self):
        c = _cache(frame_buckets=[300, 100, 1000, 100])
        assert c.max_frames == 1000, "the largest bucket is the envelope"
        assert c.frame_bucket(1) == 100
        assert c.frame_bucket(100) == 100
        assert c.frame_bucket(101) == 300
        assert c.frame_bucket(1000) == 1000

    def test_longer_than_the_largest_is_past_the_envelope(self):
        """So ``run`` counts it oversized and ``pad_time`` leaves it unpadded."""
        c = _cache(frame_buckets=[100, 300], frame_granularity=64)
        assert c.frame_bucket(301) > c.max_frames
        f = torch.zeros(1, 301, 4)
        assert c.pad_time(f, torch.tensor([301]))[0] is f

    def test_the_ladder_and_the_explicit_list_enumerate_the_same_way(self):
        ladder = _cache(frame_granularity=64, max_frames=256)
        assert ladder.frame_buckets() == [64, 128, 192, 256]
        assert ladder.frame_buckets(up_to=130) == [64, 128, 192]
        explicit = _cache(frame_buckets=[100, 300, 1000])
        assert explicit.frame_buckets() == [100, 300, 1000]
        assert explicit.frame_buckets(up_to=301) == [100, 300, 1000]
        assert explicit.frame_buckets(up_to=300) == [100, 300]

    def test_an_unknown_capture_mode_is_refused(self):
        with pytest.raises(ValueError, match="capture_mode"):
            _cache(capture_mode="eager")


class TestCapturePlan:
    def test_narrowest_width_first_and_longest_first_within_it(self):
        """When memory runs out partway, the wide batches -- which gain least
        from a graph -- are the ones left eager, and each width's shorter
        shapes reuse what its longest one grew in the shared pool."""
        c = _cache(batch_buckets=[1, 4], frame_buckets=[100, 300])
        assert c.plan() == [(1, 300), (1, 100), (4, 300), (4, 100)]

    def test_sizes_map_to_the_bucket_that_would_serve_them(self):
        c = _cache(batch_buckets=[1, 4, 16], frame_granularity=64, max_frames=128)
        assert c.plan(batch_sizes=[3, 4, 2, 99]) == [(4, 128), (4, 64)]

    def test_up_to_and_explicit_lengths(self):
        c = _cache(batch_buckets=[2], frame_granularity=64, max_frames=512)
        assert c.plan(up_to=100) == [(2, 128), (2, 64)]
        # A fixed-window frontend has one width; past the envelope is dropped.
        assert c.plan(lengths=[300]) == [(2, 320)]
        assert c.plan(lengths=[600]) == []


class TestResolveBatchBuckets:
    def test_explicit_wins(self):
        cfg = _StubConfig(preferred=[4, 8], explicit=[3, 5])
        assert resolve_batch_buckets(cfg) == [3, 5]

    def test_preferred_is_used_when_no_explicit(self):
        """The widths the partitioner already emits, so B-padding is zero."""
        assert resolve_batch_buckets(_StubConfig(preferred=[8, 16, 32])) == [8, 16, 32]

    def test_falls_back_to_powers_of_two(self):
        assert resolve_batch_buckets(_StubConfig(max_batch_size=16)) == [1, 2, 4, 8, 16]

    def test_non_power_of_two_cap_is_included(self):
        assert resolve_batch_buckets(_StubConfig(max_batch_size=24)) == [1, 2, 4, 8, 16, 24]

    def test_the_startup_ladder_stops_at_its_widest_bucket(self):
        """The startup plan's default: wider batches run eager."""
        cfg = _StubConfig(max_batch_size=128)
        assert resolve_batch_buckets(cfg, widest=STARTUP_WIDEST_BUCKET, dense=True)[-1] == 64
        assert resolve_batch_buckets(cfg, widest=32) == [1, 2, 4, 8, 16, 32]
        assert resolve_batch_buckets(_StubConfig(max_batch_size=16), widest=32) == [
            1,
            2,
            4,
            8,
            16,
        ]

    def test_the_dense_ladder_adds_the_half_way_widths(self):
        """The start-up plan's ladder: a batch of 33 pads to 48, not 64."""
        cfg = _StubConfig(max_batch_size=64)
        assert resolve_batch_buckets(cfg, widest=64, dense=True) == [
            1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64,
        ]  # fmt: skip
        # A cap off the ladder is still the widest width, with no step above it.
        assert resolve_batch_buckets(_StubConfig(max_batch_size=40), dense=True) == [
            1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40,
        ]  # fmt: skip

    def test_the_dense_ladder_leaves_configured_widths_alone(self):
        cfg = _StubConfig(max_batch_size=64, explicit=[16, 64])
        assert resolve_batch_buckets(cfg, dense=True) == [16, 64]

    def test_configured_widths_are_not_capped(self):
        """``widest`` bounds the default ladder, never a width someone asked for."""
        cfg = _StubConfig(max_batch_size=64, explicit=[16, 64])
        assert resolve_batch_buckets(cfg, widest=32) == [16, 64]
        cfg = _StubConfig(max_batch_size=64, preferred=[48])
        assert resolve_batch_buckets(cfg, widest=32) == [48]


class TestDisabledCache:
    def test_cpu_device_disables(self):
        c = GraphedOfflineForward(device=torch.device("cpu"), batch_buckets=[1])
        assert not c.enabled
        f = torch.zeros(1, 10, 4)
        assert c.run(FUSED, lambda a, b: (a, b), f, torch.tensor([10])) is None
        assert c.pad_time(f, torch.tensor([10]))[0] is f  # unchanged, not padded


# ---------------------------------------------------------------------------
# Capture (CUDA)
# ---------------------------------------------------------------------------


@pytest.mark.cuda
class TestCaptureIsBitExact:
    def test_replay_matches_eager_on_the_same_padded_input(self):
        """The core guarantee: capture changes launch count, never numerics."""
        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _Encoder().to(dev).eval()
        c = _cache(frame_granularity=64, batch_buckets=[4])
        feats = torch.randn(4, 100, 16, device=dev)
        lens = torch.tensor([100, 90, 75, 60], device=dev, dtype=torch.int32)

        with torch.no_grad():
            padded, plens = c.pad_time(feats, lens)
            want, want_len = enc.forward_offline(padded, plens)
            got = c.run(FUSED, enc.forward_offline, feats, lens)

        assert got is not None
        assert torch.equal(got[0], want)
        assert torch.equal(got[1], want_len)

    def test_batch_padding_does_not_disturb_valid_rows(self):
        """B is padded up to a bucket; rows past B_active must stay inert.

        The oracle is eager at the **same** padded width, not at B=3: widening a
        GEMM's M changes which cuBLAS kernel runs, and that alone moves the valid
        rows by an ulp (measured 2.4e-7 in fp32 here) with no contamination at
        all.  Comparing against B=3 would fold that unavoidable kernel-selection
        difference into a test whose subject is the padding rows, so it would
        fail for a reason it does not name.  ``test_eager_fallback_matches_a_graph_hit``
        below is what pins the property that actually matters end to end.
        """
        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _Encoder().to(dev).eval()
        c = _cache(frame_granularity=64, batch_buckets=[8])  # B=3 -> bucket 8
        feats = torch.randn(3, 128, 16, device=dev)
        lens = torch.tensor([128, 100, 64], device=dev, dtype=torch.int32)

        padded = torch.zeros(8, 128, 16, device=dev)
        padded[:3] = feats
        plens = torch.full((8,), 128, device=dev, dtype=torch.int32)
        plens[:3] = lens

        with torch.no_grad():
            want, want_len = enc.forward_offline(padded, plens)
            unpadded, _ = enc.forward_offline(feats, lens)
            got = c.run(FUSED, enc.forward_offline, feats, lens)

        assert got is not None
        assert got[0].size(0) == 3
        assert torch.equal(got[0], want[:3])
        assert torch.equal(got[1], want_len[:3])
        # And the B-bucketing tax is rounding, not contamination: if this ever
        # grows past an ulp, padding is reaching the valid rows for real.
        assert (want[:3] - unpadded).abs().max() < 1e-5

    def test_replays_are_stable_across_shapes(self):
        """A later capture must not corrupt an earlier replay's returned tensor."""
        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _Encoder().to(dev).eval()
        c = _cache(frame_granularity=64, batch_buckets=[2, 4])
        a_feats = torch.randn(2, 64, 16, device=dev)
        a_lens = torch.tensor([64, 50], device=dev, dtype=torch.int32)

        with torch.no_grad():
            first = c.run(FUSED, enc.forward_offline, a_feats, a_lens)
            assert first is not None
            held = first[0].clone()
            # Force a *different* capture, which is what invalidates a
            # pool-backed view -- not just another replay at the same key.
            c.run(
                FUSED,
                enc.forward_offline,
                torch.randn(4, 192, 16, device=dev),
                torch.tensor([192, 150, 120, 100], device=dev, dtype=torch.int32),
            )

        assert torch.equal(first[0], held)


@pytest.mark.cuda
class TestPaddingConsistency:
    def test_eager_fallback_matches_a_graph_hit(self):
        """A saturated cache must not change the answer, only the speed.

        Without ``pad_time`` on the fallback the two paths see different padded
        widths, and an encoder that is not padding-invariant then decodes an
        utterance differently depending on whether its shape happened to be
        captured.
        """
        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _PaddingSensitiveEncoder().to(dev).eval()
        # 98 is deliberately *not* a multiple of the stub's window: that is the
        # only case where the replicated tail differs from the bucket's zeros,
        # which is exactly Zipformer's mechanism.
        feats = torch.randn(2, 98, 16, device=dev)
        lens = torch.tensor([98, 80], device=dev, dtype=torch.int32)

        served = _cache(frame_granularity=64, batch_buckets=[2])
        starved = _cache(frame_granularity=64, batch_buckets=[1])
        with torch.no_grad():
            hit = served.run(FUSED, enc.forward_offline, feats, lens)
            # The fallback path, exactly as ModelRunner._offline runs it.
            miss = enc.forward_offline(*starved.pad_time(feats, lens))
            # ...and what it would have been without pad_time, which must differ
            # or this test could not fail.
            unpadded = enc.forward_offline(feats, lens)

        assert hit is not None
        assert starved.pick_batch_bucket(2) is None  # this shape is not served
        assert torch.equal(hit[0], miss[0])
        n = min(hit[0].size(1), unpadded[0].size(1))
        assert not torch.equal(
            hit[0][:, :n], unpadded[0][:, :n]
        ), "stub is padding-invariant, so the test cannot fail"

    def test_a_cache_switched_off_at_run_time_still_pads(self):
        """A run-time disable turns capture off, never the bucketing.

        An uncapturable forward or a capture OOM switches the cache off for the
        life of the engine.  If that also stopped ``pad_time``, every request
        after the event would be decoded at ``max(lengths)`` instead of its
        bucket, and a padding-sensitive encoder would transcribe an utterance
        differently from the same utterance a minute earlier -- with one
        warning in the log as the only trace.
        """
        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _PaddingSensitiveEncoder().to(dev).eval()
        feats = torch.randn(2, 98, 16, device=dev)
        lens = torch.tensor([98, 80], device=dev, dtype=torch.int32)
        c = _cache(frame_granularity=64, batch_buckets=[2])
        with torch.no_grad():
            before = enc.forward_offline(*c.pad_time(feats, lens))
            # Switch the cache off the way production does: a forward that
            # cannot be captured.
            syncing = _SyncingEncoder().to(dev).eval()
            assert c.run(FUSED, syncing.forward_offline, feats, lens) is None
            assert not c.enabled, "the uncapturable forward did not switch the cache off"
            padded, _ = c.pad_time(feats, lens)
            after = enc.forward_offline(padded, lens)
            unpadded = enc.forward_offline(feats, lens)

        assert padded.size(1) == 128, "a disabled cache stopped bucketing the time axis"
        assert torch.equal(before[0], after[0])
        n = min(before[0].size(1), unpadded[0].size(1))
        assert not torch.equal(
            before[0][:, :n], unpadded[0][:, :n]
        ), "stub is padding-invariant, so the test cannot fail"

    def test_pad_time_is_a_noop_at_an_exact_bucket(self):
        dev = torch.device("cuda")
        c = _cache(frame_granularity=64)
        f = torch.zeros(1, 128, 16, device=dev)
        lens = torch.tensor([128], device=dev, dtype=torch.int32)
        assert c.pad_time(f, lens)[0] is f

    def test_pad_time_zero_fills_the_tail(self):
        dev = torch.device("cuda")
        c = _cache(frame_granularity=64)
        f = torch.ones(2, 100, 16, device=dev)
        padded, _ = c.pad_time(f, torch.tensor([100, 100], device=dev, dtype=torch.int32))
        assert padded.shape == (2, 128, 16)
        assert torch.equal(padded[:, :100], f)
        assert not padded[:, 100:].any()


@pytest.mark.cuda
class TestStartupCapture:
    """``capture_mode="startup"``: the plan at construction, never a capture after."""

    def _startup(self, **kw):
        kw.setdefault("batch_buckets", [1, 4])
        kw.setdefault("frame_buckets", [64, 128])
        return _cache(capture_mode="startup", **kw)

    def test_the_plan_is_captured_and_replayed_bit_exactly(self):
        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _Encoder().to(dev).eval()
        c = self._startup()
        with torch.no_grad():
            taken = c.prewarm(FUSED, enc.forward_offline, 16, torch.float32, c.plan())
        assert taken == 4 and c.num_captured == 4 and c.planned == 4

        feats = torch.randn(3, 100, 16, device=dev)  # B 3 -> 4, T 100 -> 128
        lens = torch.tensor([100, 80, 64], device=dev, dtype=torch.int32)
        padded = torch.zeros(4, 128, 16, device=dev)
        padded[:3, :100] = feats
        plens = torch.ones(4, device=dev, dtype=torch.int32)
        plens[:3] = lens
        calls_before = c.captures
        with torch.no_grad():
            want, want_len = enc.forward_offline(padded, plens)
            got = c.run(FUSED, enc.forward_offline, feats, lens)

        assert got is not None
        assert torch.equal(got[0], want[:3])
        assert torch.equal(got[1], want_len[:3])
        assert c.hits == 1 and c.captures == calls_before

    def test_a_shape_outside_the_plan_runs_eager_and_is_never_captured(self):
        """The lazy cache would capture it here, holding this batch ~100 ms."""
        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _Encoder().to(dev).eval()
        calls = []
        inner = enc.forward_offline

        def spy(features, lengths):
            calls.append(tuple(features.shape))
            return inner(features, lengths)

        c = self._startup()
        with torch.no_grad():
            c.prewarm(FUSED, spy, 16, torch.float32, c.plan(batch_sizes=[1]))
            calls.clear()
            for _ in range(3):
                assert c.run(FUSED, spy, *_batch(4, 64, dev)) is None

        assert calls == [], "a run-time miss called the forward: it tried to capture"
        assert c.fallback_unplanned == 3
        assert c.captures == 2 and c.num_captured == 2

    def test_a_planned_shape_cut_by_the_capture_cap_counts_as_saturated(self):
        dev = torch.device("cuda")
        enc = _Encoder().to(dev).eval()
        c = self._startup(max_captures=2)
        with torch.no_grad():
            assert c.prewarm(FUSED, enc.forward_offline, 16, torch.float32, c.plan()) == 2
            # Plan order: (1, 128), (1, 64) captured; both B=4 shapes cut.
            assert c.run(FUSED, enc.forward_offline, *_batch(1, 64, dev)) is not None
            assert c.run(FUSED, enc.forward_offline, *_batch(4, 64, dev)) is None
        assert c.fallback_saturated == 1 and c.fallback_unplanned == 0
        assert c.stats()["planned_shapes"] == 4.0

    def test_memory_promised_elsewhere_is_left_free_and_the_refusal_is_final(self):
        """``keep_free_bytes`` (an AR decoder's KV ceiling) refuses captures that
        would take it, and a refused shape is not retried at run time, even
        after the budget's 60 s retry window has passed."""
        dev = torch.device("cuda")
        enc = _Encoder().to(dev).eval()
        c = self._startup()
        free, _ = torch.cuda.mem_get_info(dev)
        with torch.no_grad():
            taken = c.prewarm(
                FUSED, enc.forward_offline, 16, torch.float32, c.plan(), keep_free_bytes=free
            )
            assert taken == 0
            assert c._keep_free_bytes == 0, "the reserve outlived the capture plan"
            c._over_budget.clear()  # as if BUDGET_RETRY_S had passed
            assert c.run(FUSED, enc.forward_offline, *_batch(1, 64, dev)) is None
        assert c.fallback_budget == 1 and c.captures == 0

    def test_an_uncapturable_forward_is_found_at_the_narrowest_width(self):
        """The plan starts with a B=1 probe, so an uncapturable forward never
        aborts a production-width capture (which strands what it allocated)."""
        dev = torch.device("cuda")
        enc = _SyncingEncoder().to(dev).eval()
        seen = []
        inner = enc.forward_offline

        def spy(features, lengths):
            seen.append(int(features.size(0)))
            return inner(features, lengths)

        c = self._startup(batch_buckets=[1, 16])
        with torch.no_grad():
            assert c.prewarm(FUSED, spy, 16, torch.float32, c.plan()) == 0
            assert c.run(FUSED, spy, *_batch(16, 64, dev)) is None
        assert not c.enabled
        assert set(seen) == {1}, f"probed past B=1: {sorted(set(seen))}"
        assert c.fallback_disabled == 1
        # Padding is a configuration fact, not a capture one: it must not stop.
        f = torch.zeros(1, 50, 16, device=dev)
        assert c.pad_time(f, torch.tensor([50], device=dev))[0].size(1) == 64


@pytest.mark.cuda
class TestPaddedWorkLimit:
    """``max_padded_frames``: past it a padded replay costs more than eager saves.

    Once the forward is GPU-bound a padded row costs its full share, while eager
    at the batch's own width costs no more than the graph saves; on U2++ / H100
    a replay of 49 rows at 64 took 1.26x eager at 49.  Only the batch axis is
    weighed: the time axis is padded on both paths.
    """

    def _startup(self, **kw):
        kw.setdefault("batch_buckets", [2, 4])
        kw.setdefault("frame_buckets", [64, 128])
        kw.setdefault("max_padded_frames", 4 * 64)
        return _cache(capture_mode="startup", **kw)

    def _spied(self):
        enc = _Encoder().to(torch.device("cuda")).eval()
        calls = []
        inner = enc.forward_offline

        def spy(features, lengths):
            calls.append(tuple(features.shape))
            return inner(features, lengths)

        return spy, calls

    def test_a_padded_bucket_past_the_limit_runs_eager(self):
        dev = torch.device("cuda")
        spy, calls = self._spied()
        c = self._startup()
        with torch.no_grad():
            c.prewarm(FUSED, spy, 16, torch.float32, c.plan())
            calls.clear()
            # 3 rows pad to 4: at 64 frames that is 256, inside the limit.
            assert c.run(FUSED, spy, *_batch(3, 64, dev)) is not None
            # At 128 frames it is 512: eager, at the batch's own width.
            assert c.run(FUSED, spy, *_batch(3, 100, dev)) is None
        assert calls == [], "the cache ran a forward of its own"
        assert c.hits == 1 and c.fallback_padding == 1
        assert c.stats()["fallback_padding"] == 1.0

    def test_a_batch_exactly_its_bucket_wide_always_replays(self):
        """No row is padding, so nothing is wasted, and the graph saves the issue."""
        dev = torch.device("cuda")
        spy, _ = self._spied()
        c = self._startup()
        with torch.no_grad():
            c.prewarm(FUSED, spy, 16, torch.float32, c.plan())
            assert c.run(FUSED, spy, *_batch(4, 128, dev)) is not None
        assert c.fallback_padding == 0 and c.hits == 1

    def test_none_replays_any_padding(self):
        dev = torch.device("cuda")
        spy, _ = self._spied()
        c = self._startup(max_padded_frames=None)
        with torch.no_grad():
            c.prewarm(FUSED, spy, 16, torch.float32, c.plan())
            assert c.run(FUSED, spy, *_batch(3, 128, dev)) is not None
        assert c.fallback_padding == 0

    def test_lazily_it_captures_nothing_for_a_batch_it_would_not_replay(self):
        dev = torch.device("cuda")
        spy, calls = self._spied()
        c = _cache(batch_buckets=[2, 4], frame_buckets=[64, 128], max_padded_frames=256)
        with torch.no_grad():
            assert c.run(FUSED, spy, *_batch(3, 128, dev)) is None
        assert calls == [] and c.captures == 0 and c.fallback_padding == 1


@pytest.mark.cuda
class TestFallbackAccounting:
    def test_a_failed_capture_is_never_retried(self):
        """Retrying costs a warm-up forward per call and then runs eager anyway.

        The counter proves it: the second ``run`` must add **no** forward call of
        its own beyond the one the caller would make eagerly.

        An abort is also not a per-shape verdict.  What makes a forward
        uncapturable is a host read in its *code*, so the first abort turns the
        whole cache off rather than letting every later shape abort in turn --
        each stranding the memory its attempt allocated inside a pool nothing can
        reclaim.  The second call is therefore counted under ``fallback_disabled``
        rather than ``fallback_failed``; what must not change is that it costs no
        forward of its own.
        """
        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _SyncingEncoder().to(dev).eval()
        c = _cache(frame_granularity=64, batch_buckets=[2])
        feats = torch.randn(2, 64, 16, device=dev)
        lens = torch.tensor([64, 50], device=dev, dtype=torch.int32)

        with torch.no_grad():
            assert c.run(FUSED, enc.forward_offline, feats, lens) is None
        after_first = enc.calls
        assert c.fallback_failed == 1
        assert not c.enabled, "an uncapturable forward must switch the cache off"

        with torch.no_grad():
            assert c.run(FUSED, enc.forward_offline, feats, lens) is None
        assert enc.calls == after_first, "second attempt re-ran the capture warm-up"
        assert c.fallback_disabled == 1
        assert c.captures == 0

    def test_the_capturability_probe_runs_at_the_narrowest_shape(self):
        """The expensive question is asked at B=1, not at the production width.

        An aborted capture strands whatever it allocated inside its private pool
        -- unreachable afterwards by ``reset``, ``gc`` or ``empty_cache`` -- so
        asking "is this capturable" at B=16 costs 16x the memory of asking at
        B=1, for the same answer.
        """
        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _SyncingEncoder().to(dev).eval()
        seen = []
        inner = enc.forward_offline

        def spy(features, lengths):
            seen.append(tuple(features.shape))
            return inner(features, lengths)

        c = _cache(frame_granularity=64, batch_buckets=[1, 16])
        with torch.no_grad():
            assert (
                c.run(
                    FUSED,
                    spy,
                    torch.randn(9, 128, 16, device=dev),
                    torch.full((9,), 128, device=dev, dtype=torch.int32),
                )
                is None
            )

        assert seen, "the probe never called the forward"
        assert all(s[0] == 1 for s in seen), f"probe widened past B=1: {seen}"
        assert all(s[1] <= 128 for s in seen), f"probe used more frames than asked: {seen}"

    def test_oversized_batch_is_counted_not_silent(self):
        dev = torch.device("cuda")
        enc = _Encoder().to(dev).eval()
        c = _cache(frame_granularity=64, batch_buckets=[2])
        with torch.no_grad():
            out = c.run(
                FUSED,
                enc.forward_offline,
                torch.randn(9, 64, 16, device=dev),
                torch.full((9,), 64, device=dev, dtype=torch.int32),
            )
        assert out is None
        assert c.fallback_oversized == 1

    def test_saturated_cache_falls_back_and_counts(self):
        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _Encoder().to(dev).eval()
        c = _cache(frame_granularity=64, batch_buckets=[2], max_captures=1)
        lens = torch.tensor([64, 50], device=dev, dtype=torch.int32)
        with torch.no_grad():
            assert (
                c.run(FUSED, enc.forward_offline, torch.randn(2, 64, 16, device=dev), lens)
                is not None
            )
            assert (
                c.run(FUSED, enc.forward_offline, torch.randn(2, 192, 16, device=dev), lens) is None
            )
        assert c.num_captured == 1
        assert c.fallback_saturated == 1

    def test_capture_after_runs_the_first_sightings_eager(self):
        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _Encoder().to(dev).eval()
        c = _cache(frame_granularity=64, batch_buckets=[2], capture_after=2)
        lens = torch.tensor([64, 50], device=dev, dtype=torch.int32)
        x = torch.randn(2, 64, 16, device=dev)
        with torch.no_grad():
            assert c.run(FUSED, enc.forward_offline, x, lens) is None
            assert c.num_captured == 0 and c.fallback_cold == 1
            # The second sighting captures, and replays the same answer as eager.
            out, out_lens = c.run(FUSED, enc.forward_offline, x, lens)
            ref, ref_lens = enc.forward_offline(x, lens)
        assert c.num_captured == 1 and c.captures == 1
        assert torch.equal(out_lens, ref_lens)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)

    def test_a_key_seen_once_never_captures(self):
        dev = torch.device("cuda")
        enc = _Encoder().to(dev).eval()
        c = _cache(frame_granularity=64, batch_buckets=[2], capture_after=2)
        lens = torch.tensor([64, 50], device=dev, dtype=torch.int32)
        with torch.no_grad():
            for t in (64, 128, 192, 256):
                assert (
                    c.run(FUSED, enc.forward_offline, torch.randn(2, t, 16, device=dev), lens)
                    is None
                )
        assert c.num_captured == 0 and c.fallback_cold == 4

    def test_a_full_cache_evicts_the_least_recently_replayed(self):
        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _Encoder().to(dev).eval()
        c = _cache(frame_granularity=64, batch_buckets=[2], max_captures=2, evict_lru=True)
        lens = torch.tensor([64, 50], device=dev, dtype=torch.int32)

        def run(t):
            x = torch.randn(2, t, 16, device=dev)
            got = c.run(FUSED, enc.forward_offline, x, lens)
            assert got is not None
            ref = enc.forward_offline(x, lens)
            torch.testing.assert_close(got[0], ref[0], rtol=0, atol=0)

        with torch.no_grad():
            run(64)
            run(128)
            run(64)  # 64 is now the most recently replayed; 128 is the LRU
            run(192)  # full: evicts 128, not 64
            keys = {k[2] for k in c._captured}
            assert keys == {64, 192}
            run(64)  # still a replay, not a recapture
        assert c.evictions == 1
        assert c.captures == 3
        assert c.fallback_saturated == 0

    def test_a_memory_refusal_expires(self, monkeypatch):
        import oasr.engine.offline_graph as og

        c = GraphedOfflineForward(device=torch.device("cpu"), batch_buckets=[4])
        now = [1000.0]
        monkeypatch.setattr(og.time, "monotonic", lambda: now[0])
        c._over_budget[FUSED] = [(4, 256, now[0])]
        assert c._is_over_budget((FUSED, 4, 512))  # dominates the refused shape
        assert not c._is_over_budget((FUSED, 2, 512))  # narrower: not implied
        now[0] += og.BUDGET_RETRY_S + 1
        assert not c._is_over_budget((FUSED, 4, 512))
        assert c._over_budget[FUSED] == []

    def test_engine_config_turns_the_live_traffic_settings_on(self):
        from oasr.engine.config import EngineConfig

        cfg = EngineConfig(ckpt_dir="unused")
        assert cfg.offline_graph_max_captures == 1024
        # The start-up plan's default ladder fits under it, or its widest
        # shapes would be cut as ``saturated``: 12 widths x 55 frame buckets.
        cfg64 = _StubConfig(max_batch_size=64)
        widths = resolve_batch_buckets(cfg64, widest=STARTUP_WIDEST_BUCKET, dense=True)
        frames = -(-int(cfg.offline_graph_prewarm_seconds * 100) // 64)
        assert len(widths) * frames <= cfg.offline_graph_max_captures
        assert cfg.offline_graph_capture_after == 1
        assert cfg.offline_graph_evict is True
        assert cfg.offline_graph_defer_when_backlogged is True

    def test_a_deferred_shape_runs_eager_until_the_backlog_clears(self):
        """Under a backlog a new shape must not hold every waiting request ~100 ms.

        Replays are not captures: a shape already captured keeps replaying.
        """
        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _Encoder().to(dev).eval()
        c = _cache(frame_granularity=64, batch_buckets=[2])
        lens = torch.tensor([64, 50], device=dev, dtype=torch.int32)

        def run(t):
            return c.run(FUSED, enc.forward_offline, torch.randn(2, t, 16, device=dev), lens)

        with torch.no_grad():
            assert run(64) is not None
            with c.deferring():
                assert run(128) is None and run(128) is None
                assert run(64) is not None, "a backlog stopped a replay"
                with c.deferring(False):  # an inner caller cannot lift it
                    assert run(128) is None
            assert c.captures == 1 and c.fallback_deferred == 3
            assert run(128) is not None, "the shape did not capture once the backlog cleared"
            with c.deferring(False):
                assert run(192) is not None
        assert c.captures == 3 and c.hits == 4
        assert c.stats()["fallback_deferred"] == 3.0

    def test_pad_overhead_reports_the_bucketing_tax(self):
        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _Encoder().to(dev).eval()
        c = _cache(frame_granularity=64, batch_buckets=[4])
        with torch.no_grad():  # B 2 -> 4, T 100 -> 128
            c.run(
                FUSED,
                enc.forward_offline,
                torch.randn(2, 100, 16, device=dev),
                torch.tensor([100, 90], device=dev, dtype=torch.int32),
            )
        assert c.pad_overhead == pytest.approx((4 * 128) / (2 * 100))


_MIB = 1024**2


class _HungryEncoder(_Encoder):
    """Takes ``bytes_per_frame_row`` of working memory per (row, frame).

    Big enough for the cache to measure, which the plain stub is not: a forward
    that small fits into segments the process already holds.  Nemotron's
    subsampling takes ~6 GiB at B=64 x 2048 frames, the same linear shape.
    ``oom_in_capture`` raises the allocator's error inside a capture after
    allocating there, the way a capture that outgrows the card does.
    """

    def __init__(self, *a, bytes_per_frame_row=256 * 1024, **kw):
        super().__init__(*a, **kw)
        self.bytes_per_frame_row = bytes_per_frame_row
        self.oom_in_capture = False
        self.calls = 0

    def forward_offline(self, features, lengths):
        self.calls += 1
        rows, frames = int(features.size(0)), int(features.size(1))
        scratch = torch.ones(
            rows * frames * self.bytes_per_frame_row // 4,
            dtype=torch.float32,
            device=features.device,
        )
        if self.oom_in_capture and torch.cuda.is_current_stream_capturing():
            raise torch.cuda.OutOfMemoryError("simulated: the capture outgrew the card")
        out, out_lengths = super().forward_offline(features, lengths)
        return out * scratch[:1], out_lengths


def _batch(rows, frames, dev):
    return (
        torch.randn(rows, frames, 16, device=dev),
        torch.full((rows,), frames, device=dev, dtype=torch.int32),
    )


@pytest.mark.cuda
class TestTheGraphPoolLeavesRoomForEager:
    """A capture must not take the memory the eager forwards need.

    An eager forward cannot use a byte of a capture pool, and every shape the
    cache does not serve runs eager.  Nemotron at ``max_batch_size=64`` showed
    the failure on LibriSpeech test-clean.  Four captures held 24.3 GiB, the
    fifth ran out of memory, and the cache switched itself off but kept those
    graphs resident.  The eager micro-batches left with ~2 GiB were
    rejected for OOM, and 2,229 of 2,620 transcripts came back empty.
    """

    def test_the_warm_up_measures_what_the_capture_adds(self):
        """The bound relies on this: the warm-up's bytes predict the capture's."""
        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _HungryEncoder().to(dev).eval()
        c = _cache(frame_granularity=64, batch_buckets=[4])
        with torch.no_grad():
            assert c.run(FUSED, enc.forward_offline, *_batch(4, 128, dev)) is not None
        scratch = 4 * 128 * enc.bytes_per_frame_row
        need = int(c.stats()["largest_forward_gib"] * 1024**3)
        assert need >= scratch and c.pool_bytes >= scratch
        # The two differ by a fixed amount, not a proportional one, in either
        # direction.  A fresh pool opens its own small and mid-size segments,
        # which the warm-up fit into segments the process already held.  A
        # warm-up can also be the first user of a library workspace, which the
        # capture then reuses.  The 256 MiB floor on the reserve covers the low
        # side; reading high only refuses a capture early.
        assert abs(c.pool_bytes - need) <= 64 * _MIB
        c.release()

    def test_a_capture_that_would_starve_eager_forwards_runs_eager(self, monkeypatch):
        import oasr.engine.offline_graph as offline_graph

        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _HungryEncoder().to(dev).eval()
        c = _cache(frame_granularity=64, batch_buckets=[2, 4])
        # The capture needs 128 MiB.  Leaving 256 - 128 MiB is less than the
        # 256 MiB floor on the reserve.
        monkeypatch.setattr(offline_graph, "read_device_memory", lambda device: (256 * _MIB, 0))
        with torch.no_grad():
            assert c.run(FUSED, enc.forward_offline, *_batch(4, 128, dev)) is None
        assert c.fallback_budget == 1 and c.fallback_failed == 0
        assert c.captures == 0 and c.num_captured == 0
        assert c.enabled, "a refusal is per shape, not the end of capture"

    def test_a_shape_that_dominates_a_refused_one_skips_the_warm_up(self, monkeypatch):
        """At least as wide and as long needs at least as much: no forward to learn it."""
        import oasr.engine.offline_graph as offline_graph

        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _HungryEncoder().to(dev).eval()
        c = _cache(frame_granularity=64, batch_buckets=[2, 4])
        real = offline_graph.read_device_memory
        monkeypatch.setattr(offline_graph, "read_device_memory", lambda device: (256 * _MIB, 0))
        with torch.no_grad():
            assert c.run(FUSED, enc.forward_offline, *_batch(4, 128, dev)) is None
            calls = enc.calls
            assert c.run(FUSED, enc.forward_offline, *_batch(4, 128, dev)) is None
            assert c.run(FUSED, enc.forward_offline, *_batch(3, 192, dev)) is None
            assert enc.calls == calls, "a dominated shape ran a warm-up forward"
            assert c.fallback_budget == 3

            # Narrower is a different question, asked and answered on its own.
            monkeypatch.setattr(offline_graph, "read_device_memory", real)
            assert c.run(FUSED, enc.forward_offline, *_batch(2, 128, dev)) is not None
        assert c.captures == 1
        c.release()

    def test_a_capture_that_runs_out_of_memory_releases_the_others(self):
        """A cache that is off never replays, so holding its graphs only costs memory."""
        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _HungryEncoder().to(dev).eval()
        assert recover_from_failed_capture(dev, None)
        with torch.no_grad():  # one-time library workspaces are not the cache's
            enc.forward_offline(*_batch(4, 256, dev))
        torch.cuda.empty_cache()
        before = _free_gib(dev)
        c = _cache(frame_granularity=64, batch_buckets=[4])
        with torch.no_grad():
            assert c.run(FUSED, enc.forward_offline, *_batch(4, 128, dev)) is not None
            assert before - _free_gib(dev) > 0.1, "the capture should hold its pool"

            enc.oom_in_capture = True
            assert c.run(FUSED, enc.forward_offline, *_batch(4, 256, dev)) is None
        assert not c.enabled
        assert c.num_captured == 0 and c.pool_bytes == 0
        gc.collect()
        torch.cuda.empty_cache()
        assert before - _free_gib(dev) < 0.05, "the released captures kept their pool"


class _WideHead(_Encoder):
    """A vocabulary-wide output, so outputs dominate a capture the way log-probs do.

    U2++'s are 98 % of a pool whose captures each hold their own: 7.34 of
    7.47 GiB over 55 lengths at B=32.
    """

    def __init__(self, vocab=4096, **kw):
        super().__init__(**kw)
        self.head = torch.nn.Linear(self.out.out_features, vocab)

    def forward_offline(self, features, lengths):
        x, out_lengths = super().forward_offline(features, lengths)
        return torch.log_softmax(self.head(x), dim=-1), out_lengths


class _InPlaceHead(_WideHead):
    """Takes ``out=`` and builds its log-probs there, as ``BaseAsrModel.forward_offline`` does.

    ``outs`` records the address each call was handed (``None`` when eager).
    """

    def __init__(self, **kw):
        super().__init__(**kw)
        self.outs = []

    def forward_offline(self, features, lengths, out=None):
        x, out_lengths = _Encoder.forward_offline(self, features, lengths)
        self.outs.append(None if out is None else out.data_ptr())
        rows = x.reshape(-1, x.size(-1))
        flat = None if out is None else out.view(-1, out.size(-1))
        logits = torch.addmm(self.head.bias, rows, self.head.weight.t(), out=flat)
        logits.sub_(logits.logsumexp(dim=-1, keepdim=True))
        return logits.view(x.size(0), x.size(1), -1), out_lengths


class _IgnoresOut(_WideHead):
    """Takes ``out=`` and returns a tensor of its own anyway."""

    def forward_offline(self, features, lengths, out=None):
        return super().forward_offline(features, lengths)


def _padded_oracle(enc, feats, lens, b_bucket, t_bucket):
    """Eager at the captured shape: the replay's exact input, rows past ``B`` at length 1."""
    b, t, f = feats.shape
    padded = torch.zeros(b_bucket, t_bucket, f, device=feats.device, dtype=feats.dtype)
    padded[:b, :t] = feats
    plens = torch.ones(b_bucket, device=feats.device, dtype=lens.dtype)
    plens[:b] = lens
    out, out_lens = enc.forward_offline(padded, plens)
    return out[:b], out_lens[:b]


def _pool_live_bytes(pool) -> int:
    """Bytes allocated -- live, not merely cached -- in one private graph pool."""
    return sum(
        block["size"]
        for segment in torch.cuda.memory_snapshot()
        if tuple(segment["segment_pool_id"]) == tuple(pool)
        for block in segment["blocks"]
        if block["state"] == "active_allocated"
    )


def _poison(cache: GraphedOfflineForward) -> None:
    """Fill every byte of every shared buffer with what a stale replay could leave."""
    for buf in cache._buffers.values():
        if buf.buf is not None:
            buf.buf.fill_(float("nan") if buf.buf.is_floating_point() else 7919)


@pytest.mark.cuda
class TestSharedStaticBuffers:
    """Every capture views one buffer per role, and the pool keeps no outputs.

    Per-shape buffers made the pool the sum of every capture's outputs: U2++'s
    330-shape start-up plan held 14.6 GiB of pool and 0.9 GiB of inputs, against
    a largest forward of 1.6 GiB.  Sharing is only sound because :meth:`run`
    rewrites a capture's whole input view before each replay and the graph
    writes its whole output view, so these tests check both against eager, with
    shapes interleaved and with the buffers poisoned between replays.
    """

    _SHAPES = [(1, 100), (3, 64), (4, 200), (2, 128), (4, 70)]

    def _startup(self, enc, **kw):
        kw.setdefault("batch_buckets", [1, 2, 4])
        kw.setdefault("frame_buckets", [64, 128, 192, 256])
        c = _cache(capture_mode="startup", **kw)
        with torch.no_grad():
            taken = c.prewarm(FUSED, enc.forward_offline, 16, torch.float32, c.plan())
        assert taken == c.planned == len(c.plan())
        return c

    def test_every_shape_views_one_buffer_per_role(self):
        dev = torch.device("cuda")
        c = self._startup(_WideHead().to(dev).eval())
        states = list(c._captured.values())
        for field in ("features", "lengths", "out", "out_lengths"):
            views = [getattr(s, field) for s in states]
            ptrs = {v.untyped_storage().data_ptr() for v in views}
            assert len(ptrs) == 1, f"{field}: {len(ptrs)} buffers for {len(states)} captures"
            # At offset 0, so as aligned as a buffer of its own would have been.
            assert all(v.data_ptr() == v.untyped_storage().data_ptr() for v in views), field
        # The plan's widest batch sized each buffer once: one generation apiece.
        assert {b.generation for b in c._buffers.values()} == {1}
        assert c.io_bytes == sum(int(b.buf.nbytes) for b in c._buffers.values())
        assert c.stats()["io_bytes"] == float(c.io_bytes)

    def test_shapes_replayed_alternately_match_eager(self):
        """Interleaved, so every replay follows a *different* shape's use of the buffers."""
        torch.manual_seed(0)
        dev = torch.device("cuda")
        enc = _WideHead().to(dev).eval()
        c = self._startup(enc)
        hits = c.hits
        with torch.no_grad():
            for _ in range(2):
                for b, t in self._SHAPES:
                    feats = torch.randn(b, t, 16, device=dev)
                    lens = torch.randint(1, t + 1, (b,), device=dev, dtype=torch.int32)
                    got = c.run(FUSED, enc.forward_offline, feats, lens)
                    assert got is not None, (b, t)
                    want = _padded_oracle(
                        enc, feats, lens, c.pick_batch_bucket(b), c.frame_bucket(t)
                    )
                    assert torch.equal(got[0], want[0]), (b, t)
                    assert torch.equal(got[1], want[1]), (b, t)
        assert c.hits - hits == 2 * len(self._SHAPES)

    def test_poisoned_buffers_never_reach_a_replay(self):
        """NaN everywhere in the shared buffers between replays changes nothing.

        A replay that read one stale element -- a padded row, a tail frame, a
        length -- would turn it into NaN or a different number here.
        """
        torch.manual_seed(1)
        dev = torch.device("cuda")
        enc = _WideHead().to(dev).eval()
        c = self._startup(enc)
        with torch.no_grad():
            for b, t in self._SHAPES:
                feats = torch.randn(b, t, 16, device=dev)
                lens = torch.full((b,), t, device=dev, dtype=torch.int32)
                _poison(c)
                got = c.run(FUSED, enc.forward_offline, feats, lens)
                assert got is not None
                want = _padded_oracle(enc, feats, lens, c.pick_batch_bucket(b), c.frame_bucket(t))
                assert torch.isfinite(got[0]).all(), (b, t)
                assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1]), (b, t)

    def test_a_forward_that_takes_out_writes_the_shared_buffer_itself(self):
        """The CTC head's route: the graph holds no copy, and the numbers are the same."""
        torch.manual_seed(4)
        dev = torch.device("cuda")
        enc = _InPlaceHead().to(dev).eval()
        c = self._startup(enc)
        handed = c._buffers[f"{FUSED}.out"].buf.data_ptr()
        # Every capture was handed the shared buffer; every warm-up, nothing.
        assert set(enc.outs) == {None, handed}
        assert enc.outs.count(handed) == c.num_captured == 12
        with torch.no_grad():
            for b, t in self._SHAPES:
                feats = torch.randn(b, t, 16, device=dev)
                lens = torch.full((b,), t, device=dev, dtype=torch.int32)
                got = c.run(FUSED, enc.forward_offline, feats, lens)
                want = _padded_oracle(enc, feats, lens, c.pick_batch_bucket(b), c.frame_bucket(t))
                assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1]), (b, t)

    def test_a_forward_that_ignores_out_is_still_copied(self):
        """Taking ``out=`` is a promise the cache checks, not one it trusts.

        Poisoned between replays, an output buffer nothing wrote would come
        back as NaN.
        """
        torch.manual_seed(5)
        dev = torch.device("cuda")
        enc = _IgnoresOut().to(dev).eval()
        c = self._startup(enc)
        with torch.no_grad():
            for b, t in self._SHAPES:
                feats = torch.randn(b, t, 16, device=dev)
                lens = torch.full((b,), t, device=dev, dtype=torch.int32)
                _poison(c)
                got = c.run(FUSED, enc.forward_offline, feats, lens)
                want = _padded_oracle(enc, feats, lens, c.pick_batch_bucket(b), c.frame_bucket(t))
                assert torch.equal(got[0], want[0]), (b, t)

    def test_a_returned_output_survives_the_next_replay(self):
        """The shared output buffer is rewritten by every replay; what ``run``
        returned must not be a view of it."""
        torch.manual_seed(2)
        dev = torch.device("cuda")
        enc = _WideHead().to(dev).eval()
        c = self._startup(enc)
        with torch.no_grad():
            first = c.run(FUSED, enc.forward_offline, *_batch(2, 128, dev))
            held = first[0].clone()
            c.run(FUSED, enc.forward_offline, *_batch(4, 256, dev))
        assert torch.equal(first[0], held)

    def test_the_pool_keeps_one_forward_not_every_output(self):
        """Longest first, every later capture fits in what the first one left.

        Holding its own output, each would add that output's bytes: here
        4 x T/2 x 8192 fp32, 32 MiB at T=512 and 112 MiB over the seven
        shorter lengths.
        """
        dev = torch.device("cuda")
        enc = _WideHead(vocab=8192).to(dev).eval()
        torch.cuda.empty_cache()
        c = self._startup(enc, batch_buckets=[4], frame_buckets=list(range(64, 513, 64)))
        states = [c._captured[(FUSED, 4, t)] for t in range(512, 63, -64)]
        outputs = [s.out.nbytes for s in states]
        assert sum(outputs[1:]) > 100 * _MIB, "the outputs are too small to tell anything"
        later = sum(s.nbytes for s in states[1:])
        assert later <= 8 * _MIB, f"later captures added {later / _MIB:.0f} MiB to the pool"
        largest = int(c.stats()["largest_forward_gib"] * 1024**3)
        assert c.pool_bytes <= largest + 64 * _MIB
        # One output buffer, sized for the largest output, not their sum.
        assert c.io_bytes < outputs[0] + 4 * _MIB
        c.release()

    def test_a_longer_shape_grows_a_new_generation_the_old_captures_keep(self):
        """A lazy cache cannot size for shapes it has not seen.  A capture that
        does not fit takes a new buffer; the captures viewing the old one keep it
        alive and still replay correctly, and it is dropped with the last of them."""
        torch.manual_seed(3)
        dev = torch.device("cuda")
        enc = _WideHead().to(dev).eval()
        c = _cache(frame_granularity=64, batch_buckets=[2], max_captures=2, evict_lru=True)
        with torch.no_grad():
            short = _batch(2, 64, dev)
            assert c.run(FUSED, enc.forward_offline, *short) is not None
            first = weakref.ref(c._buffers[f"{FUSED}.out"].buf)
            long_ = _batch(2, 320, dev)
            assert c.run(FUSED, enc.forward_offline, *long_) is not None
            assert c._buffers[f"{FUSED}.out"].generation == 2
            assert first() is not None, "the short capture's view should hold its buffer"
            # The short capture's buffer is still held, and still counted.
            assert (f"{FUSED}.out", 1) in c._io_sizes and (f"{FUSED}.out", 2) in c._io_sizes
            assert c.io_bytes == sum(c._io_sizes.values())
            # The old generation still serves its capture, bit-exactly.
            for feats, lens in (short, long_, short):
                got = c.run(FUSED, enc.forward_offline, feats, lens)
                want = _padded_oracle(enc, feats, lens, 2, c.frame_bucket(feats.size(1)))
                assert torch.equal(got[0], want[0])
            # Evicting the short capture's slot drops its generation from the count.
            assert c.run(FUSED, enc.forward_offline, *_batch(2, 192, dev)) is not None
            assert c.run(FUSED, enc.forward_offline, *_batch(2, 128, dev)) is not None
        assert c.evictions == 2
        gc.collect()
        assert first() is None, "the last capture viewing it is gone, so must it be"
        assert (f"{FUSED}.out", 1) not in c._io_sizes, "a dead generation is still counted"
        live = {k for s in c._captured.values() for k in s.io_keys}
        assert all(gen == c._buffers[role].generation for role, gen in live)
        assert c.io_bytes == sum(int(b.buf.nbytes) for b in c._buffers.values())

    def test_no_capture_keeps_a_block_of_the_pool_live(self):
        """Live bytes, not reserved ones: what a capture returns is outside the pool.

        Twelve captures leave as much allocated in the pool as one does -- the
        cuBLASLt workspace the capture stream took there, 32 MiB on sm_90 --
        and nothing per capture.  Holding their own outputs, these twelve kept
        another 37 MiB live in it.
        """
        dev = torch.device("cuda")
        enc = _WideHead().to(dev).eval()
        one = _cache(capture_mode="startup", batch_buckets=[4], frame_buckets=[256])
        with torch.no_grad():
            assert one.prewarm(FUSED, enc.forward_offline, 16, torch.float32, one.plan()) == 1
        floor = _pool_live_bytes(one._pool)
        one.release()
        c = self._startup(enc)
        assert c.num_captured == 12
        assert _pool_live_bytes(c._pool) == floor
        c.release()

    def test_release_drops_the_buffers(self):
        """Weakly referenced, so nothing else -- a view a capture leaked -- can hold one."""
        dev = torch.device("cuda")
        enc = _WideHead().to(dev).eval()
        c = self._startup(enc)
        refs = [weakref.ref(b.buf) for b in c._buffers.values()]
        assert len(refs) == 4 and c.io_bytes > 0
        c.release()
        gc.collect()
        assert c.io_bytes == 0 and c._buffers == {}
        assert all(r() is None for r in refs), "a shared buffer outlived release"

    def test_what_the_output_buffer_grows_by_counts_against_the_reserve(self, monkeypatch):
        """Once, when it grows: a capture that fits the buffer as it is pays nothing."""
        import oasr.engine.offline_graph as offline_graph

        dev = torch.device("cuda")
        enc = _WideHead(vocab=16384).to(dev).eval()
        out_bytes = 4 * 256 * 16384 * 4  # (4, 512 // 2, V) fp32: 64 MiB

        def leaves_half_the_growth(c):
            # Free enough for the forward, the reserve, and half of the growth.
            def read(device):
                largest = c._largest_forward_bytes
                floor = max(
                    offline_graph.MIN_ACTIVATION_RESERVE_BYTES,
                    int(c._eager_reserve_factor * largest),
                )
                return floor + largest + out_bytes // 2, 0

            return read

        c = _cache(frame_granularity=64, batch_buckets=[4])
        monkeypatch.setattr(offline_graph, "read_device_memory", leaves_half_the_growth(c))
        with torch.no_grad():
            assert c.run(FUSED, enc.forward_offline, *_batch(4, 512, dev)) is None
        assert c.fallback_budget == 1 and c.captures == 0
        assert f"{FUSED}.out" not in c._buffers, "a refused capture grew the output buffer"

        c = _cache(frame_granularity=64, batch_buckets=[4])
        monkeypatch.undo()
        with torch.no_grad():
            assert c.run(FUSED, enc.forward_offline, *_batch(4, 512, dev)) is not None
            monkeypatch.setattr(offline_graph, "read_device_memory", leaves_half_the_growth(c))
            assert c.run(FUSED, enc.forward_offline, *_batch(4, 448, dev)) is not None
        assert c.captures == 2 and c.fallback_budget == 0
        assert c._buffers[f"{FUSED}.out"].generation == 1
        c.release()


# --------------------------------------------------------------------------
# Recovery from a capture that failed halfway through
# --------------------------------------------------------------------------


def _abort_a_capture(device: torch.device, pool=None) -> None:
    """Fail a capture the way a host read inside a forward does.

    Raises if the capture did *not* fail: every test built on this helper checks
    what an abort leaves behind, and one that never aborted checks nothing.
    """
    x = torch.ones(4, 4, device=device)
    graph = torch.cuda.CUDAGraph()
    try:
        ctx = torch.cuda.graph(graph) if pool is None else torch.cuda.graph(graph, pool=pool)
        with ctx:
            _ = int((x * 2).sum().item())
    except Exception:
        pass
    else:
        raise AssertionError(f"a host read no longer aborts a capture on torch {torch.__version__}")
    torch.cuda.synchronize(device)


def _free_gib(device: torch.device) -> float:
    torch.cuda.synchronize(device)
    return torch.cuda.mem_get_info(device)[0] / 2**30


def _cuda_rng_works(device: torch.device) -> bool:
    try:
        torch.randn(4, 4, device=device)
        return True
    except RuntimeError:
        return False


class TestStrategyGraphRelease:
    """Every decode graph cache is released by a tuning reload and by shutdown.

    ``DecodeStrategy.release_graphs`` walks ``_GRAPH_CACHE_ATTRS``, so a cache
    stored under a name that list does not carry is invisible to both callers:
    ``ASREngine.reload_tuning`` leaves it replaying the kernels it captured
    while eager runs the new selections (rule 11), and ``shutdown`` leaves its
    private pool held for the life of the process.  The transducer's beam loop
    (``_beam_graphs``) was that cache, and ``shutdown`` released nothing at all.
    CPU-only: the bookkeeping, not a capture.  The captures themselves are
    released in ``test_transducer.py::...test_both_release_paths_drop_the_beam_graphs``.
    """

    @staticmethod
    def _strategy_modules():
        import importlib
        import pkgutil

        import oasr.engine.decode as pkg

        for info in pkgutil.iter_modules(pkg.__path__):
            yield importlib.import_module(f"{pkg.__name__}.{info.name}")

    def test_every_cache_a_family_builds_is_one_release_walks(self):
        import inspect
        import re

        from oasr.engine.decode.base import DecodeStrategy

        assigned = set()
        for module in self._strategy_modules():
            source = inspect.getsource(module)
            assigned |= set(re.findall(r"self\.(_\w+)\s*=\s*\w*GraphCache\(", source))
        assert assigned, "found no graph cache at all; the pattern is out of date"
        missing = assigned - set(DecodeStrategy._GRAPH_CACHE_ATTRS)
        assert not missing, f"graph caches release_graphs never reaches: {sorted(missing)}"

    def test_shutdown_releases_every_listed_cache(self):
        from types import SimpleNamespace

        from oasr.engine.decode.base import DecodeStrategy

        class _Cache:
            released = 0

            def release(self):
                self.released += 1

        caches = {name: _Cache() for name in DecodeStrategy._GRAPH_CACHE_ATTRS}
        strategy = SimpleNamespace(_GRAPH_CACHE_ATTRS=DecodeStrategy._GRAPH_CACHE_ATTRS, **caches)
        strategy.release_graphs = lambda: DecodeStrategy.release_graphs(strategy)
        DecodeStrategy.shutdown(strategy)
        assert {name: c.released for name, c in caches.items()} == dict.fromkeys(caches, 1)

    def test_a_family_that_overrides_shutdown_still_releases_its_graphs(self):
        import inspect

        from oasr.engine.decode.base import _REGISTRY

        list(self._strategy_modules())  # every family registered
        overriding = [cls for cls in set(_REGISTRY.values()) if "shutdown" in vars(cls)]
        for cls in overriding:
            source = inspect.getsource(cls.shutdown)
            assert (
                "super().shutdown()" in source or "self.release_graphs()" in source
            ), f"{cls.__name__}.shutdown releases nothing DecodeStrategy.shutdown would"
        assert overriding, "no family overrides shutdown, so this checked nothing"


class _CountedGraph:
    """Stands in for a captured graph: all the bookkeeping ever asks of one."""

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1


class TestADecodeGraphCacheKeepsTheShapesInUse:
    """Which decoder shapes a full cache holds, and what it does with the rest.

    A decode step's shape is ``(rows, block-table width bucket)`` with rows
    exact, so a server reaches hundreds of them, and a shape the cache does not
    hold steps eager at about twice a replay's cost.  The cache used to stop at
    the first 64 it met and refuse every other for the life of the process:
    measured on Qwen2-Audio-7B, 9-55 % of the steps ran eager from the first
    minute on, and nothing but one INFO line said so.

    Two things can go wrong with the obvious fix, and these pin both.  A cache
    that never lets go serves whatever the first minutes of traffic brought.
    One that lets go on every miss captures on every step as soon as more shapes
    are live than it holds, and a capture costs several eager steps.  So a new
    shape replaces the least recently replayed one only once it has been asked
    for ``REPLACE_AFTER_MISSES`` times while that one sat unused.

    CPU-only: the bookkeeping, with stand-ins for the captures.  The graphs
    themselves are replayed against the eager step in
    ``test_speech_llm.py::TestStepGraphs``.
    """

    @staticmethod
    def _cache(max_captures, cls=DecoderStepGraphCache, **kw):
        # A pool handle of its own, so that nothing here needs a device.
        return cls(object(), object(), max_captures=max_captures, pool=(0, 0), **kw)

    @staticmethod
    def _ask(cache, key, *, failed=(), takes=True):
        """Look ``key`` up once; whether a replay would have served the step."""
        captured = []

        def capture():
            if not takes:
                return None
            from types import SimpleNamespace

            captured.append(SimpleNamespace(graph=_CountedGraph(), lens=torch.zeros(1), used=0))
            return captured[0]

        return cache._obtain(cache._live(), set(failed), key, capture) is not None

    def test_below_the_limit_a_shape_is_captured_the_first_time_it_is_asked_for(self):
        cache = self._cache(3)
        assert [self._ask(cache, key) for key in "abca"] == [True] * 4
        assert cache.captures == 3 and cache.num_captured == 3
        assert cache.evictions == 0 and cache.fallback_saturated == 0

    def test_a_shape_asked_for_often_enough_replaces_the_least_recently_replayed(self):
        cache = self._cache(2)
        for key in "aba":  # ``b`` is now the one replayed longest ago
            assert self._ask(cache, key)
        coldest = cache._live()["b"].graph
        refused = [self._ask(cache, "c") for _ in range(REPLACE_AFTER_MISSES - 1)]
        assert refused == [False] * (REPLACE_AFTER_MISSES - 1)
        assert cache.num_captured == 2 and coldest.resets == 0
        assert self._ask(cache, "c"), "a shape that kept being asked for never got a place"
        assert list(cache._live()) == ["a", "c"]
        assert coldest.resets == 1, "the replaced graph kept the driver's memory"
        assert cache.evictions == 1 and cache.captures == 3
        assert cache.fallback_saturated == REPLACE_AFTER_MISSES - 1
        assert self._ask(cache, "c") and self._ask(cache, "a")

    @pytest.mark.parametrize("live_shapes", [3, 5, 17])
    def test_shapes_that_take_turns_never_replace_each_other(self, live_shapes):
        """More shapes in use than the cache holds, each as often as the others.

        Every capture replays between two misses of any other shape, so no shape
        is asked for twice while a capture sat unused, and the cache keeps what
        it has.  Replacing on the first miss would capture on every step here.
        """
        cache = self._cache(2)
        keys = list(range(live_shapes))
        rounds = 4 * REPLACE_AFTER_MISSES
        served = [[self._ask(cache, key) for key in keys] for _ in range(rounds)]
        assert all(row == [True, True] + [False] * (live_shapes - 2) for row in served)
        assert cache.captures == 2 and cache.evictions == 0
        assert cache.fallback_saturated == rounds * (live_shapes - 2)
        assert cache.hits == 0  # counted where the graph replays, which nothing here does

    def test_a_replay_of_the_coldest_capture_starts_the_count_again(self):
        cache = self._cache(1)
        assert self._ask(cache, "a")
        for _ in range(2):
            for _ in range(REPLACE_AFTER_MISSES - 1):
                assert not self._ask(cache, "b")
            assert self._ask(cache, "a")  # in use again: ``b`` has not earned its place
        assert cache.evictions == 0
        for _ in range(REPLACE_AFTER_MISSES - 1):
            assert not self._ask(cache, "b")
        assert self._ask(cache, "b") and cache.evictions == 1

    def test_the_count_is_per_shape(self):
        """Two new shapes share the misses between them; neither borrows the other's."""
        cache = self._cache(1)
        assert self._ask(cache, "a")
        asked = []
        for _ in range(REPLACE_AFTER_MISSES - 1):
            asked += [self._ask(cache, "b"), self._ask(cache, "c")]
        assert asked == [False] * len(asked) and cache.evictions == 0
        assert self._ask(cache, "b") and list(cache._live()) == ["b"]
        # ``c`` was asked for while ``a`` sat unused, not while ``b`` has: its
        # count starts again against the capture that is now the coldest.
        assert not self._ask(cache, "c")

    def test_the_counts_are_bounded_and_dropping_them_only_delays_a_replacement(self, monkeypatch):
        """A full cache counts the asks of every shape it turns away, and the
        shapes a server can ask for are not bounded by the cache's size."""
        from oasr.engine import decoder_graph

        monkeypatch.setattr(decoder_graph, "_TRACKED_MISSES", 3)
        cache = self._cache(1)
        assert self._ask(cache, "a")
        for key in range(50):
            assert not self._ask(cache, key)
            assert len(cache._misses) <= 3
        for _ in range(REPLACE_AFTER_MISSES - 1):
            assert not self._ask(cache, "b")
        assert self._ask(cache, "b") and cache.evictions == 1

    def test_a_shape_whose_capture_failed_is_not_tried_again(self):
        cache = self._cache(2)
        assert not self._ask(cache, "a", failed={"a"})
        assert cache.capture_attempts == 0 and cache.fallback_failed == 1

    def test_a_capture_that_gives_up_holds_no_place(self):
        cache = self._cache(1)
        assert not self._ask(cache, "a", takes=False)
        assert cache.capture_attempts == 1 and cache.captures == 0 and cache.num_captured == 0
        assert self._ask(cache, "b") and cache.num_captured == 1

    def test_every_call_not_served_is_counted_under_one_cause(self):
        cache = self._cache(1)
        assert cache.step(torch.zeros(1), {"kv": object()}) is None  # not a paged state
        assert self._ask(cache, "a") and not self._ask(cache, "b")
        assert not self._ask(cache, "c", failed={"c"})
        cache._disabled = True
        assert cache.step(torch.zeros(1), {"kv": object()}) is None
        stats = cache.stats()
        assert {k: v for k, v in stats.items() if k.startswith("fallback_")} == {
            "fallback_uncapturable": 1.0,
            "fallback_saturated": 1.0,
            "fallback_failed": 1.0,
            "fallback_disabled": 1.0,
        }
        assert stats["captured_shapes"] == 1.0 and stats["captures"] == 1.0

    @pytest.mark.parametrize(
        "cls,kw",
        [
            (DecoderStepGraphCache, {}),
            (DecoderLoopGraphCache, {"logits_filter": lambda logits, fresh: logits}),
            (DecoderPrefillGraphCache, {}),
        ],
    )
    def test_the_three_caches_follow_the_one_rule(self, cls, kw):
        """Steps, loops and prefills each keep their own shapes, by the same rule."""
        cache = self._cache(1, cls=cls, **kw)
        assert self._ask(cache, "a") and cache.num_captured == 1
        for _ in range(REPLACE_AFTER_MISSES - 1):
            assert not self._ask(cache, "b")
        assert self._ask(cache, "b") and list(cache._live()) == ["b"]
        assert cache.evictions == 1 and cache.stats()["captured_shapes"] == 1.0
        cache.release()
        assert cache.num_captured == 0 and cache.captures == 2  # totals outlive a release

    def test_the_option_ships_the_limit_the_caches_default_to(self):
        """One number: a strategy built without the option and a cache built
        without the argument must not disagree about how many shapes fit."""
        from oasr.engine.decode.incremental import ArOptions

        assert ArOptions().step_graph_max_captures == DEFAULT_MAX_CAPTURES
        # Wide enough for a server's shapes: its decode slots times the width
        # buckets its rows span (64 x 7 measured on Qwen2-Audio-7B).
        assert DEFAULT_MAX_CAPTURES >= 64 * 8


@pytest.mark.cuda
class TestTheGeneratorHalf:
    """An aborted capture must not leave CUDA RNG broken for the process.

    Whether it does depends on the torch build, so these tests assert the
    contract on whichever build runs them, not the torch bug.  Torch 2.11 leaks:
    ``capture_end`` raises on the invalidated capture before its generator
    epilogue, the default generator stays in capture mode, and every later CUDA
    RNG call fails.  Torch 2.12 does not leak this half, though it still leaks
    the allocator half (:class:`TestTheAllocatorHalf`).  The GPU CI image pins
    2.11 and the dev image runs 2.12, so ``restore_rng_after_failed_capture``
    stays.  Once every supported build is >= 2.12, it and this class can go.
    """

    def test_rng_works_after_an_abort_and_the_reset(self):
        dev = torch.device("cuda")
        _abort_a_capture(dev)
        assert restore_rng_after_failed_capture(dev)
        assert _cuda_rng_works(dev)

    @pytest.mark.parametrize("fix", [torch.cuda.manual_seed, None])
    def test_the_obvious_resets_do_not_clear_a_leak(self, fix):
        """Why the recovery is a throwaway capture and not a seed call."""
        dev = torch.device("cuda")
        _abort_a_capture(dev)
        if _cuda_rng_works(dev):
            pytest.skip(f"torch {torch.__version__} does not leak the generator's capture state")
        gen = torch.cuda.default_generators[dev.index or 0]
        try:
            fix(0) if fix is not None else gen.set_state(gen.get_state())
        except RuntimeError:
            pass  # set_state itself asserts "not capturing" on some builds
        assert not _cuda_rng_works(dev)
        assert restore_rng_after_failed_capture(dev)
        assert _cuda_rng_works(dev)


@pytest.mark.cuda
class TestTheCachesRepairWhatTheySwallow:
    def test_a_failed_offline_capture_leaves_rng_usable(self):
        """``GraphedOfflineForward`` returns ``None`` and the process is intact."""
        dev = torch.device("cuda")
        assert restore_rng_after_failed_capture(dev)  # start from a clean slate
        enc = _SyncingEncoder().to(dev).eval()
        cache = GraphedOfflineForward(device=dev, frame_granularity=64, batch_buckets=[2])
        feats = torch.randn(2, 64, 16, device=dev)
        lens = torch.tensor([64, 50], device=dev, dtype=torch.int32)

        with torch.no_grad():
            assert cache.run(FUSED, enc.forward_offline, feats, lens) is None
        assert cache.fallback_failed == 1

        assert _cuda_rng_works(dev), "the swallowed capture left the generator capturing"

    def test_sampled_decoding_still_works_after_a_failed_capture(self):
        """The concrete consequence: ``select_next_tokens`` draws on the GPU."""
        from oasr.engine.generation.sampling import select_next_tokens
        from oasr.engine.request import DecodingOptions

        dev = torch.device("cuda")
        assert restore_rng_after_failed_capture(dev)
        enc = _SyncingEncoder().to(dev).eval()
        cache = GraphedOfflineForward(device=dev, frame_granularity=64, batch_buckets=[2])
        with torch.no_grad():
            cache.run(
                FUSED,
                enc.forward_offline,
                torch.randn(2, 64, 16, device=dev),
                torch.tensor([64, 50], device=dev, dtype=torch.int32),
            )

        opts = DecodingOptions(temperature=1.0, top_p=0.9)
        assert opts.sampling, "this row must take the multinomial path or nothing is tested"
        tokens = select_next_tokens(torch.randn(1, 32, device=dev), [opts])
        assert tokens.shape == (1,) and 0 <= int(tokens[0]) < 32


@pytest.mark.cuda
class TestTheAllocatorHalf:
    """The half a throwaway capture cannot fix, and the one that costs GiB.

    ``__enter__`` called ``beginAllocateToPool``; when the body raises, the
    matching ``endAllocateToPool`` never runs and the allocator keeps serving
    *every* later allocation in the process out of that private pool.  Nothing
    gives those blocks back -- not ``del``, not ``gc``, not ``empty_cache`` --
    which is how an uncapturable encoder stranded 3.2 GiB per engine.
    """

    def test_allocations_after_an_abort_are_stranded(self):
        dev = torch.device("cuda")
        pool = torch.cuda.graph_pool_handle()
        _abort_a_capture(dev, pool)

        before = _free_gib(dev)
        block = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev)
        del block
        gc.collect()
        torch.cuda.empty_cache()
        stranded = before - _free_gib(dev)
        assert stranded > 0.2, (
            "torch no longer strands post-abort allocations "
            f"(only {stranded:.3f} GiB); capture_recovery can be simplified"
        )

        assert recover_from_failed_capture(dev, pool)
        before = _free_gib(dev)
        block = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev)
        del block
        gc.collect()
        torch.cuda.empty_cache()
        assert before - _free_gib(dev) < 0.05, "the allocator is still bound to the pool"

    def test_the_rng_reset_is_not_a_substitute_for_releasing_the_pool(self):
        """Why ``recover_from_failed_capture`` releases *first*, then resets RNG.

        The throwaway capture ends the diversion as a side effect of its own
        ``__exit__``, so allocations made *after* it behave normally.  What it
        cannot do is hand back what the process already put in the stuck pool —
        and by then the ordering is fixed: releasing afterwards no longer
        recovers those blocks.  An engine allocates its KV pool right after the
        abort, so this is the difference between 0.0 and 3.2 GiB.
        """
        dev = torch.device("cuda")
        pool = torch.cuda.graph_pool_handle()
        before = _free_gib(dev)
        _abort_a_capture(dev, pool)
        block = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device=dev)

        assert restore_rng_after_failed_capture(dev)
        del block
        gc.collect()
        torch.cuda.empty_cache()
        assert before - _free_gib(dev) > 0.2, (
            "the throwaway capture returned blocks already in the pool; "
            "the explicit release may be redundant"
        )

    def test_releasing_first_keeps_the_bytes(self):
        """The shipped order, against the same abort."""
        dev = torch.device("cuda")
        pool = torch.cuda.graph_pool_handle()
        before = _free_gib(dev)
        _abort_a_capture(dev, pool)
        assert recover_from_failed_capture(dev, pool)

        block = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device=dev)
        del block
        gc.collect()
        torch.cuda.empty_cache()
        assert before - _free_gib(dev) < 0.05, "recovery did not restore normal allocation"


@pytest.mark.cuda
class TestAnUncapturableForwardCostsNothingLasting:
    """End to end: the cache declines, and the engine's VRAM comes back.

    Before the recovery this was 3.24 GiB per Nemotron engine, and six engines
    into the accuracy suite the 7B checkpoint could no longer size its decoder
    KV pool.
    """

    def test_the_engine_returns_its_memory(self):
        dev = torch.device("cuda")
        assert recover_from_failed_capture(dev, None)
        enc = _SyncingEncoder().to(dev).eval()
        before = _free_gib(dev)

        cache = GraphedOfflineForward(device=dev, frame_granularity=64, batch_buckets=[1, 8])
        with torch.no_grad():
            assert (
                cache.run(
                    FUSED,
                    enc.forward_offline,
                    torch.randn(8, 256, 16, device=dev),
                    torch.full((8,), 256, device=dev, dtype=torch.int32),
                )
                is None
            )
        assert not cache.enabled, "an uncapturable forward must switch the cache off"
        cache.release()
        del cache, enc
        gc.collect()
        torch.cuda.empty_cache()
        assert before - _free_gib(dev) < 0.05, "the failed capture stranded memory"


# --------------------------------------------------------------------------
# The streaming encoder and feature captures fail the same way, mid-traffic
# --------------------------------------------------------------------------


def _host_read_when_capturing(fn, attempts: list, only=lambda *a, **k: True):
    """``fn``, made uncapturable: a host read whenever a capture is recording it.

    Eager calls are untouched, so the eager fallback computes exactly what the
    graph would have.  ``attempts`` counts the captures that were tried.
    """

    def wrapped(*a, **k):
        if torch.cuda.is_current_stream_capturing() and only(*a, **k):
            attempts.append(1)
            torch.zeros(1, device="cuda").item()
        return fn(*a, **k)

    return wrapped


def _stranded_gib(device: torch.device) -> float:
    """VRAM a 256 MiB allocation keeps after being freed: ~0 unless a pool is stuck."""
    before = _free_gib(device)
    block = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
    del block
    gc.collect()
    torch.cuda.empty_cache()
    return before - _free_gib(device)


def _tiny_paged_backend(graphs: bool, batch: int):
    """A real paged streaming backend over a two-block causal Conformer."""
    from types import SimpleNamespace

    from oasr.cache.types import CacheConfig
    from oasr.engine.streaming_backend.paged import PagedStreamingBackend
    from oasr.models.conformer.config import ConformerEncoderConfig, ConformerModelConfig
    from oasr.models.conformer.model import ConformerModel

    enc = ConformerEncoderConfig(
        input_size=80,
        output_size=64,
        num_blocks=2,
        attention_heads=2,
        linear_units=128,
        cnn_module_kernel=15,
        causal=True,
        embed_layer_norm=False,
    )
    torch.manual_seed(7)
    model = (
        ConformerModel.from_config(ConformerModelConfig(encoder=enc, vocab_size=32))
        .eval()
        .to(device="cuda", dtype=torch.float16)
    )
    spec = model.cache_spec
    cache_cfg = CacheConfig(
        num_layers=spec.num_layers,
        n_kv_head=spec.n_kv_head,
        head_dim=spec.head_dim,
        hidden_dim=spec.hidden_dim,
        kernel_size=spec.conv_kernel_size,
        chunk_size=16,
        num_left_chunks=-1,
        block_size_frames=16,
        max_num_blocks=64 * batch,
        max_blocks_per_seq=64,
        max_batch_size=batch,
        device=torch.device("cuda"),
        dtype=torch.float16,
    )
    cfg = SimpleNamespace(
        device="cuda",
        dtype=torch.float16,
        chunk_size=16,
        use_cuda_graphs=graphs,
        finalize_silence_pad=True,
        feature_config=SimpleNamespace(output_dim=80),
    )
    return PagedStreamingBackend(model, cfg, cache_cfg, consumes="log_probs")


def _drive_streams(backend, batch: int, ticks: int = 3):
    """Per stream, the outputs of ``ticks`` batched steps (every stream every step)."""
    from oasr.engine.request import Request

    torch.manual_seed(21)
    window = backend.decoding_window
    reqs = []
    for sid in range(batch):
        feats = torch.randn(window * (ticks + 1), 80, dtype=torch.float16, device="cuda") * 0.5
        req = Request(None, streaming=True)
        req.stream_id, req.feature_buffer, req.feature_frames = sid, feats, int(feats.size(0))
        req.feature_cursor, req.offset = 0, 0
        backend.allocate(req)
        reqs.append(req)
    outs: dict = {r.stream_id: [] for r in reqs}
    for _ in range(ticks):
        res = backend.forward_step(reqs)
        for r in reqs:
            outs[r.stream_id].append(res[r.request_id].float().cpu().clone())
    for r in reqs:
        backend.free(r)
    return outs


@pytest.mark.cuda
class TestStreamingCapturesRepairWhatTheySwallow:
    """A capture that fails on a live tick costs that shape its graph, nothing else.

    These two caches let the failure escape (audit #22).  The step raised, so
    every stream in it failed; the allocator was left recording into the
    aborted capture's pool, so the retry at the same shape on the next tick
    died with ``beginAllocateToPool: already recording`` -- every stream that
    reached that shape failed for the rest of the process -- and a later
    256 MiB allocation stayed stranded after it was freed.
    """

    def test_a_failed_encoder_capture_runs_that_shape_eager(self):
        dev = torch.device("cuda")
        assert recover_from_failed_capture(dev, None)
        want = _drive_streams(_tiny_paged_backend(graphs=False, batch=2), batch=2)

        backend = _tiny_paged_backend(graphs=True, batch=2)
        cache = backend._graph_cache  # noqa: SLF001
        attempts: list = []
        cache._chunk_forward = _host_read_when_capturing(  # noqa: SLF001
            cache._chunk_forward, attempts  # noqa: SLF001
        )
        got = _drive_streams(backend, batch=2)

        assert len(attempts) == 1, f"the failed shape was re-captured {len(attempts)} times"
        assert cache.capture_failures == 1
        # Bit-exact, which also proves the warm-up's stream-state writes were
        # undone before the eager forward ran.
        for sid in want:
            for w, g in zip(want[sid], got[sid]):
                torch.testing.assert_close(g, w, rtol=0, atol=0)
        assert _stranded_gib(dev) < 0.05, "the aborted capture's pool is still recording"

    def test_one_bad_shape_does_not_end_capture_for_the_others(self):
        """Pre-warm walks every width; the one that cannot capture is skipped, not fatal.

        On ``main`` the failure escaped ``prewarm``, and the engine's guard
        around it left every later width to capture on a live tick.
        """
        dev = torch.device("cuda")
        assert recover_from_failed_capture(dev, None)
        backend = _tiny_paged_backend(graphs=True, batch=4)
        cache = backend._graph_cache  # noqa: SLF001
        attempts: list = []
        cache._chunk_forward = _host_read_when_capturing(  # noqa: SLF001
            cache._chunk_forward,  # noqa: SLF001
            attempts,
            only=lambda xs, *a, **k: xs.size(0) == 2,
        )
        backend.prewarm([1, 2, 4], cache_t1_buckets=[0])
        window = backend.decoding_window
        assert attempts == [1]
        assert cache.have(1, window, 0) and cache.have(4, window, 0)
        assert not cache.have(2, window, 0)
        assert _stranded_gib(dev) < 0.05

    def test_a_capture_short_of_memory_runs_eager_and_is_asked_again_later(self, monkeypatch):
        """A capture never takes the memory the eager path needs.

        At 512 U2++ streams the pre-warm captured until the card was full, and
        the next eager forward failed every stream in its step.  A floor above
        what the device has makes every shape run eager, bit-exact, without a
        capture attempt; once memory is back (here: the floor drops) and the
        retry delay has passed, the shape captures.
        """
        import oasr.engine.graph_cache as graph_cache

        dev = torch.device("cuda")
        assert recover_from_failed_capture(dev, None)
        want = _drive_streams(_tiny_paged_backend(graphs=False, batch=2), batch=2)

        backend = _tiny_paged_backend(graphs=True, batch=2)
        cache = backend._graph_cache  # noqa: SLF001
        free, total = torch.cuda.mem_get_info(dev)
        backend.set_capture_floor(total * 2)
        got = _drive_streams(backend, batch=2)
        assert not cache._captured and cache.capture_failures == 0  # noqa: SLF001
        assert cache.memory_declines >= 1
        for sid in want:
            for w, g in zip(want[sid], got[sid]):
                torch.testing.assert_close(g, w, rtol=0, atol=0)

        backend.set_capture_floor(1)
        # Still inside the retry delay: the verdict stands, no driver call.
        backend.prewarm([2], cache_t1_buckets=[0])
        assert not cache._captured  # noqa: SLF001
        monkeypatch.setattr(graph_cache, "MEMORY_RETRY_S", 0.0)
        cache._short_until.clear()  # noqa: SLF001
        backend.prewarm([2], cache_t1_buckets=[0])
        assert cache.have(2, backend.decoding_window, 0)

    def test_a_failed_feature_capture_runs_that_bucket_eager(self):
        from oasr.engine.config import EngineConfig
        from oasr.engine.input_processor import InputProcessor, _StreamInput
        from oasr.features import FeatureConfig

        dev = torch.device("cuda")
        assert recover_from_failed_capture(dev, None)

        def processor(graphs: bool) -> InputProcessor:
            cfg = EngineConfig(
                ckpt_dir="x",
                device="cuda",
                dtype=torch.float32,
                max_batch_size=8,
                feature_config=FeatureConfig(feature_type="fbank", num_mel_bins=80, dither=0.0),
                use_cuda_graphs=graphs,
                use_feature_cuda_graphs=graphs,
            )
            return InputProcessor(cfg, dev)

        def inputs(waves):
            return [
                _StreamInput(request=None, segments=[w], n_samples=int(w.numel()), flush=False)  # type: ignore[arg-type]
                for w in waves
            ]

        graphed = processor(True)
        fg = graphed._feature_graph  # noqa: SLF001
        assert fg is not None, "the feature graph must be on or nothing is tested"
        torch.manual_seed(7)
        n = graphed.streaming_audio_chunk_samples
        waves = [torch.randn(n).clamp(-1, 1) for _ in range(3)]
        want, _ = processor(False)._run_streaming_features(inputs(waves), None)  # noqa: SLF001

        attempts: list = []
        fg._extractor = _host_read_when_capturing(fg._extractor, attempts)  # noqa: SLF001
        for _ in range(3):
            got, _ = graphed._run_streaming_features(inputs(waves), None)  # noqa: SLF001
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        assert len(attempts) == 1, f"the failed bucket was re-captured {len(attempts)} times"
        assert fg.capture_failures == 1
        assert _stranded_gib(dev) < 0.05, "the aborted capture's pool is still recording"


# --------------------------------------------------------------------------
# The transducer predictor step, and which shapes of state can be carried
# --------------------------------------------------------------------------


class TestCapturable:
    @pytest.mark.cuda
    def test_a_bare_cuda_tensor_is_capturable(self):
        """The regression: icefall's stateless predictor state is exactly this."""
        assert Cache.capturable(torch.zeros(4, 2, device="cuda"))

    @pytest.mark.cuda
    def test_a_sequence_of_cuda_tensors_is_still_capturable(self):
        t = torch.zeros(4, 2, device="cuda")
        assert Cache.capturable((t, t))
        assert Cache.capturable([t, t])

    def test_a_cpu_state_is_not(self):
        assert not Cache.capturable(torch.zeros(4, 2))
        assert not Cache.capturable((torch.zeros(4, 2),))

    def test_non_tensor_states_are_refused(self):
        assert not Cache.capturable(None)
        assert not Cache.capturable(())
        assert not Cache.capturable([])
        assert not Cache.capturable({"h": 1})
        assert not Cache.capturable(((torch.zeros(1),),))  # nested


class TestDetach:
    @pytest.mark.cuda
    def test_a_bare_tensor_is_copied_not_aliased(self):
        """Graph memory must not escape; returning the same object let it."""
        src = torch.zeros(4, 2, device="cuda")
        out = Cache.detach(src)
        assert out is not src, "detach aliased the caller's state"
        out.fill_(1.0)
        assert float(src.abs().sum()) == 0.0, "detach returned a view"

    @pytest.mark.cuda
    def test_a_sequence_is_copied_elementwise(self):
        src = (torch.zeros(4, 2, device="cuda"), torch.zeros(4, device="cuda"))
        out = Cache.detach(src)
        assert all(a is not b for a, b in zip(src, out))
        out[0].fill_(1.0)
        assert float(src[0].abs().sum()) == 0.0


CONTEXT = 3


class _BareStatePredictor:
    """Minimal stand-in for a stateless predictor: the state is one tensor.

    Shaped like icefall's: ``(B, CONTEXT)`` of label ids, projected to ``dim``.
    """

    def __init__(self, dim=4, device="cuda"):
        # Deterministic and RNG-free on purpose.  A *failed* CUDA-graph capture
        # elsewhere in the process wedges the CUDA generator ("Offset increment
        # outside graph capture"), so a `torch.randn` here would make these tests
        # fail for a reason that has nothing to do with them.
        self.w = (
            torch.linspace(-1.0, 1.0, CONTEXT * dim, device=device)
            .reshape(CONTEXT, dim)
            .contiguous()
        )

    def advance(self, state, tok, emit):
        # Shift the label window left and append the emitted token.
        nxt = torch.roll(state, shifts=-1, dims=1)
        nxt[:, -1] = tok
        return torch.where(emit.unsqueeze(1), nxt, state)

    def predict(self, state):
        return state.float() @ self.w  # (B, CONTEXT) @ (CONTEXT, dim) -> (B, dim)


class _Joiner:
    def decoder_proj(self, x):
        return x * 2.0


@pytest.mark.cuda
class TestCapturesAndReplaysABareState:
    def _cache(self):
        return Cache(_BareStatePredictor(), _Joiner(), max_captures=4)

    def test_step_returns_a_replay_not_none(self):
        """What ``0 replays, 304 fallbacks`` looked like before the fix."""
        cache = self._cache()
        state = torch.zeros(4, CONTEXT, dtype=torch.long, device="cuda")
        tok = torch.tensor([1, 2, 3, 4], device="cuda")
        emit = torch.tensor([True, True, False, True], device="cuda")
        out = cache.step(state, tok, emit)
        assert out is not None, "bare-tensor state was refused"
        assert cache.num_captured == 1

    def test_the_returned_state_keeps_the_callers_shape(self):
        """A bare state in must not become a 1-tuple out."""
        cache = self._cache()
        state = torch.zeros(4, CONTEXT, dtype=torch.long, device="cuda")
        tok = torch.tensor([1, 2, 3, 4], device="cuda")
        emit = torch.ones(4, dtype=torch.bool, device="cuda")
        new_state, _proj = cache.step(state, tok, emit)
        assert isinstance(new_state, torch.Tensor), type(new_state)

    def test_replay_matches_the_eager_step(self):
        cache = self._cache()
        pred, join = cache._predictor, cache._joiner
        state = torch.tensor([[0, 1, 2]] * 4, device="cuda")  # (4, CONTEXT)
        tok = torch.tensor([5, 6, 7, 8], device="cuda")
        emit = torch.tensor([True, False, True, False], device="cuda")

        want_state = pred.advance(state, tok, emit)
        want_proj = join.decoder_proj(pred.predict(want_state))
        got_state, got_proj = cache.step(state, tok, emit)

        assert torch.equal(got_state, want_state)
        assert torch.allclose(got_proj, want_proj, atol=0, rtol=0)

    def test_successive_replays_carry_state_forward(self):
        """The graph writes its output back into the buffers it reads."""
        cache = self._cache()
        pred = cache._predictor
        state = torch.zeros(4, CONTEXT, dtype=torch.long, device="cuda")
        emit = torch.ones(4, dtype=torch.bool, device="cuda")
        want = state
        for step in range(5):
            tok = torch.full((4,), step + 1, device="cuda")
            want = pred.advance(want, tok, emit)
            state, _ = cache.step(state, tok, emit)
            assert torch.equal(state, want), f"diverged at step {step}"

    def test_a_second_batch_width_gets_its_own_capture(self):
        cache = self._cache()
        for b in (2, 4):
            cache.step(
                torch.zeros(b, CONTEXT, dtype=torch.long, device="cuda"),
                torch.ones(b, dtype=torch.long, device="cuda"),
                torch.ones(b, dtype=torch.bool, device="cuda"),
            )
        assert cache.num_captured == 2

    def test_a_bare_state_and_a_one_tuple_do_not_share_a_capture(self):
        """They hand the predictor different shapes, so the key must differ."""
        cache = self._cache()
        s = torch.zeros(4, CONTEXT, dtype=torch.long, device="cuda")
        assert cache._key((s,), bare=True) != cache._key((s,), bare=False)


# --------------------------------------------------------------------------
# The streaming encoder's cache-bucket ladder
# --------------------------------------------------------------------------


_N_BLOCK = 64


class TestPrewarmPlan:
    """The widths the pre-warm captures -- also what the pool derivation prices."""

    def test_every_width_when_the_budget_covers_them(self):
        assert plan_prewarm_widths([1, 2, 4, 8], 8, rungs=16, budget=512) == ([1, 2, 4, 8], 0)

    def test_over_budget_keeps_the_low_widths_and_the_cap(self):
        sizes, dropped = plan_prewarm_widths(range(1, 65), 64, rungs=16, budget=512)
        assert sizes == list(range(1, 33)) + [64]
        assert dropped == 32

    def test_the_padding_lane_runs_at_powers_of_two_and_the_cap(self):
        assert resolve_batch_widths(None, True, 48) == [1, 2, 4, 8, 16, 32, 48]
        assert resolve_batch_widths(None, False, 4) == [1, 2, 3, 4]
        assert resolve_batch_widths([3, 9, 99], True, 16) == [3, 9, 16]


class TestLadderShape:
    @pytest.mark.parametrize("capacity", [64, 512, 1024, 4096, 4984, 8192])
    def test_rungs_are_kernel_tile_multiples_within_capacity(self, capacity):
        ladder = cache_bucket_ladder(capacity)
        assert ladder, "ladder must not be empty"
        assert ladder == sorted(set(ladder)), "rungs must be sorted and unique"
        for rung in ladder:
            assert rung % _N_BLOCK == 0, f"{rung} is not an N_BLOCK multiple"
            # A rung *above* capacity is the out-of-bounds read the capacity
            # exists to prevent — the block table cannot address it and the
            # relative-position table cannot index it.
            assert rung <= capacity, f"rung {rung} exceeds capacity {capacity}"

    def test_it_is_finite_and_small(self):
        """The whole point: a flat 64-frame axis is unbounded, this one is not."""
        for capacity in (4096, 65536, 1 << 20):
            ladder = cache_bucket_ladder(capacity)
            assert len(ladder) < 40, f"{capacity} produced {len(ladder)} rungs"
        # ...and it grows logarithmically, not linearly, in the capacity.
        small = len(cache_bucket_ladder(4096))
        big = len(cache_bucket_ladder(4096 * 64))
        assert big - small <= 12, (small, big)

    def test_below_the_knee_it_is_still_flat_64(self):
        """Short streams keep the fine granularity; a coarse rung there would be
        a large *relative* over-read."""
        ladder = cache_bucket_ladder(4096)
        fine = [r for r in ladder if r <= CACHE_BUCKET_KNEE]
        assert fine == list(range(0, CACHE_BUCKET_KNEE + 1, _N_BLOCK))

    def test_growth_one_restores_the_legacy_flat_ladder(self):
        ladder = cache_bucket_ladder(1024, growth=1.0)
        assert ladder == list(range(0, 1025, _N_BLOCK))


class TestPickMatchesLadder:
    """The pre-warm captures the ladder; the runtime picks with this function.

    If the two ever disagree, the pre-warm covers shapes the runtime never asks
    for and misses the ones it does — which is the tail, silently back.
    """

    @pytest.mark.parametrize("capacity", [512, 1024, 4096])
    def test_every_reachable_length_maps_onto_a_prewarmed_rung(self, capacity):
        ladder = cache_bucket_ladder(capacity)
        rungs = set(ladder)
        for cache_t1 in range(0, capacity + 1):
            got = pick_cache_bucket(cache_t1, ladder)
            assert got in rungs, f"cache_t1={cache_t1} -> {got}, off the ladder"

    @pytest.mark.parametrize("capacity", [512, 4096])
    def test_a_bucket_is_never_shorter_than_the_cache(self, capacity):
        """Handing the kernel a ``host_seqlen_max`` below the real
        ``cache_seqlens`` would truncate a stream's attention history."""
        ladder = cache_bucket_ladder(capacity)
        for cache_t1 in range(0, capacity + 1):
            assert pick_cache_bucket(cache_t1, ladder) >= cache_t1

    def test_over_read_is_bounded_by_the_growth_ratio(self):
        """The trade for a finite ladder: rungs above the knee over-read by at
        most ``growth``, which measured ~4% of a replay at 1.5."""
        ladder = cache_bucket_ladder(8192, growth=1.5)
        for cache_t1 in range(CACHE_BUCKET_KNEE, 8192, 37):
            rung = pick_cache_bucket(cache_t1, ladder)
            assert rung <= cache_t1 * 1.5 + _N_BLOCK, (cache_t1, rung)

    def test_off_ladder_falls_back_to_flat_rounding(self):
        ladder = cache_bucket_ladder(512)
        assert pick_cache_bucket(9999, ladder) == round_up_bucket(9999)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestPrewarmCoversTheRuntime:
    """End-to-end: a stream long enough to walk the whole cache ladder must not
    capture a single graph on a live tick."""

    def test_a_long_stream_captures_nothing(self, ckpt_dir):
        from oasr.engine import ASREngine, EngineConfig
        from oasr.engine.graph_cache import GraphedEncoderForward

        seen: list = []
        original = GraphedEncoderForward._capture

        def spy(self, B, T, bucket, *a, **kw):
            seen.append((B, T, bucket))
            return original(self, B, T, bucket, *a, **kw)

        cfg = EngineConfig(
            ckpt_dir=ckpt_dir,
            device="cuda",
            dtype=torch.bfloat16,
            service_mode="streaming",
            max_batch_size=4,
            num_left_chunks=-1,  # the default: an unbounded cache axis
        )
        engine = ASREngine(cfg)
        try:
            GraphedEncoderForward._capture = spy
            seen.clear()
            samples = engine._input_processor.streaming_audio_chunk_samples
            # ~60 s of audio walks well past where the old ladder stopped.
            chunk = torch.zeros(samples, dtype=torch.float32)
            rid = engine.add_streaming_request(sample_rate=16000)
            n = int(60 * 16000 / samples)
            for j in range(n):
                engine.feed_chunk(rid, chunk, is_last=(j == n - 1))
            engine.run()
            torch.cuda.synchronize()
        finally:
            GraphedEncoderForward._capture = original
            engine.shutdown()

        assert not seen, (
            f"{len(seen)} graph(s) captured on a live tick — the pre-warm ladder "
            f"no longer covers what the runtime asks for: {seen[:5]}"
        )
