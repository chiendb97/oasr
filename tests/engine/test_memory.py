# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""VRAM-aware capacity sizing (architecture review H4).

``max_num_blocks`` and ``decode_kv_budget_gib`` were hardcoded numbers with no
VRAM introspection anywhere in the package, so the operator hand-computed the
pool from layers x heads x head_dim x dtype and either wasted memory or hit the
crash path.  This pins the derivation.

The arithmetic half runs on CPU — that is the point of keeping
``oasr/engine/memory.py`` free of side effects: the formula, the block-size
accounting and the failure messages are testable without a GPU.  The GPU half
checks the two things arithmetic cannot: that a *derived* pool actually
allocates, and that deriving it changes capacity and not transcripts.
"""

from __future__ import annotations

import logging

import pytest
import torch
from helpers.audio import waveform

from oasr.cache.block_pool import BlockPool
from oasr.cache.types import CacheConfig
from oasr.engine.config import EngineConfig
from oasr.engine.memory import (
    ACTIVATION_SAFETY,
    GRAPH_TRANSIENT_FACTOR,
    GRAPH_TRANSIENT_FLOOR_BYTES,
    MIN_ACTIVATION_RESERVE_BYTES,
    MIN_BLOCKS_PER_STREAM,
    UNMEASURED_ACTIVATION_FRACTION,
    MemoryProfile,
    bytes_per_kv_block,
    derive_decode_kv_budget,
    derive_pool_blocks,
    streaming_graph_reserve_bytes,
)

GIB = 1024**3


def _profile(
    total_gib: float = 32.0,
    free_gib: float = 28.0,
    activation_gib: float = 2.0,
    utilization: float = 0.90,
    measured: bool = True,
) -> MemoryProfile:
    return MemoryProfile(
        total_bytes=int(total_gib * GIB),
        free_bytes=int(free_gib * GIB),
        activation_bytes=int(activation_gib * GIB),
        utilization=utilization,
        activation_measured=measured,
    )


# ---------------------------------------------------------------------------
# The profile arithmetic
# ---------------------------------------------------------------------------


class TestMemoryProfile:
    def test_resident_is_read_from_the_driver_not_assumed(self):
        """No separate "weights" term: what is resident is total - free.

        That is what makes the derivation correct when *another* process holds
        memory on the same card — the case a weights-only accounting misses.
        """
        p = _profile(total_gib=32.0, free_gib=20.0)
        assert p.resident_bytes == int(12 * GIB)

    def test_utilization_caps_the_whole_card_weights_included(self):
        p = _profile(total_gib=32.0, free_gib=28.0, utilization=0.5)
        assert p.cap_bytes == int(16 * GIB)
        # 16 GiB cap - 4 GiB resident
        assert p.budget_bytes == int(12 * GIB)

    def test_available_subtracts_the_activation_reserve(self):
        p = _profile(total_gib=32.0, free_gib=28.0, activation_gib=2.0)
        # cap 28.8, resident 4.0 -> budget 24.8; reserve 2.0 * 1.5 = 3.0
        assert p.activation_reserve_bytes == int(3 * GIB)
        assert p.available_bytes == p.budget_bytes - p.activation_reserve_bytes

    def test_reserve_has_a_floor(self):
        """A tiny model measures a tiny peak; the fixed costs above it do not
        shrink with the model."""
        p = _profile(activation_gib=0.001)
        assert p.activation_reserve_bytes == MIN_ACTIVATION_RESERVE_BYTES

    def test_unmeasured_probe_reserves_a_fraction_of_the_budget(self):
        p = _profile(activation_gib=0.0, measured=False)
        expected = int(p.budget_bytes * UNMEASURED_ACTIVATION_FRACTION)
        assert p.activation_reserve_bytes == expected

    def test_over_utilized_card_yields_no_budget_rather_than_a_negative_one(self):
        """Another process already past the cap must not produce a negative
        budget that silently wraps into a huge pool."""
        p = _profile(total_gib=32.0, free_gib=1.0, utilization=0.5)
        assert p.budget_bytes == 0
        assert p.available_bytes == 0

    def test_describe_carries_every_term(self):
        text = _profile().describe()
        for fragment in ("total=", "resident=", "cap=", "utilization=", "available="):
            assert fragment in text, f"{fragment!r} missing from {text!r}"


# ---------------------------------------------------------------------------
# Block accounting
# ---------------------------------------------------------------------------


class TestBytesPerBlock:
    """The formula must track :class:`BlockPool`, or every derivation is wrong
    by a constant factor."""

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    def test_matches_a_real_pool_allocation(self, dtype):
        cfg = CacheConfig(
            num_layers=6,
            n_kv_head=4,
            head_dim=32,
            chunk_size=8,
            block_size_frames=8,
            max_num_blocks=16,
            max_batch_size=2,
            device=torch.device("cpu"),
            dtype=dtype,
        )
        pool = BlockPool(cfg)
        # Both pools together, per block.
        actual = (
            sum(t.numel() * t.element_size() for t in (pool._k_pool, pool._v_pool))
            // cfg.max_num_blocks
        )
        assert actual == bytes_per_kv_block(
            num_layers=cfg.num_layers,
            block_size_frames=cfg.block_size_frames,
            n_kv_head=cfg.n_kv_head,
            head_dim=cfg.head_dim,
            dtype=dtype,
        )

    def test_scales_with_every_geometry_term(self):
        base = {
            "num_layers": 12,
            "block_size_frames": 16,
            "n_kv_head": 4,
            "head_dim": 64,
            "dtype": torch.float16,
        }
        one = bytes_per_kv_block(**base)
        for term in ("num_layers", "block_size_frames", "n_kv_head", "head_dim"):
            doubled = dict(base)
            doubled[term] = base[term] * 2
            assert bytes_per_kv_block(**doubled) == 2 * one, term


# ---------------------------------------------------------------------------
# Pool derivation
# ---------------------------------------------------------------------------


class TestDerivePoolBlocks:
    PER_BLOCK = 192 * 1024  # 12 layers x 16 frames x 4 heads x 64 dim x fp16

    def test_fills_the_available_memory(self):
        p = _profile(total_gib=32.0, free_gib=28.0, activation_gib=2.0)
        sizing = derive_pool_blocks(p, self.PER_BLOCK, min_blocks=32, max_blocks=1 << 30)
        assert sizing.limited_by == "vram"
        assert sizing.blocks == p.available_bytes // self.PER_BLOCK
        assert sizing.pool_bytes <= p.available_bytes

    def test_a_bigger_card_derives_a_bigger_pool(self):
        """The whole point: one config across a 24 GB and an 80 GB card."""
        small = derive_pool_blocks(
            _profile(total_gib=24.0, free_gib=20.0),
            self.PER_BLOCK,
            min_blocks=32,
            max_blocks=1 << 30,
        )
        big = derive_pool_blocks(
            _profile(total_gib=80.0, free_gib=76.0),
            self.PER_BLOCK,
            min_blocks=32,
            max_blocks=1 << 30,
        )
        assert big.blocks > small.blocks

    def test_capped_by_what_the_block_table_can_address(self):
        """Blocks past ``max_batch_size * blocks_per_seq`` are allocated and never
        handed out — memory the pool cannot use is worse than memory it does not
        own."""
        p = _profile(total_gib=80.0, free_gib=76.0)
        cap = 4096
        sizing = derive_pool_blocks(p, self.PER_BLOCK, min_blocks=32, max_blocks=cap)
        assert sizing.blocks == cap
        assert sizing.limited_by == "block_table"

    def test_raises_when_the_minimum_does_not_fit(self):
        p = _profile(total_gib=8.0, free_gib=0.5)
        with pytest.raises(ValueError) as exc:
            derive_pool_blocks(p, self.PER_BLOCK, min_blocks=1 << 20, max_blocks=1 << 30)
        msg = str(exc.value)
        # Actionable: the arithmetic, and every lever the operator has.
        for fragment in (
            "max_batch_size",
            "num_left_chunks",
            "gpu_memory_utilization",
            "max_num_blocks",
        ):
            assert fragment in msg, f"{fragment!r} missing from: {msg}"

    def test_rejects_a_floor_above_the_ceiling(self):
        with pytest.raises(ValueError, match="block table"):
            derive_pool_blocks(_profile(), self.PER_BLOCK, min_blocks=100, max_blocks=10)

    def test_a_reserve_is_withheld_from_the_pool(self):
        p = _profile(total_gib=32.0, free_gib=28.0, activation_gib=2.0)
        free = derive_pool_blocks(p, self.PER_BLOCK, min_blocks=32, max_blocks=1 << 30)
        held = derive_pool_blocks(
            p, self.PER_BLOCK, min_blocks=32, max_blocks=1 << 30, reserve_bytes=3 * GIB
        )
        assert held.blocks == (p.available_bytes - 3 * GIB) // self.PER_BLOCK
        assert free.blocks - held.blocks == pytest.approx(3 * GIB / self.PER_BLOCK, abs=1)

    def test_a_reserve_that_leaves_too_little_says_so(self):
        p = _profile(total_gib=32.0, free_gib=28.0, activation_gib=2.0)
        with pytest.raises(ValueError, match="CUDA-graph reserve"):
            derive_pool_blocks(
                p,
                self.PER_BLOCK,
                min_blocks=32,
                max_blocks=1 << 30,
                reserve_bytes=p.available_bytes,
            )


class TestStreamingGraphReserve:
    """The pre-warm's pool, priced before the paged pool takes the card.

    Measured on U2++ (fp16, padding lane): the pool grew by 0.16 MiB per captured
    row -- its ``(B, 16, 5008)`` log-probs and its input window -- plus about two
    activation peaks.  At 512 slots it needed 2.3 GiB while the derivation left
    0.6, and a capture failed with the card full.
    """

    def test_retained_io_scales_with_the_captured_rows(self):
        one = streaming_graph_reserve_bytes(
            io_bytes_per_row=170_000, capture_rows=1000, activation_bytes=GIB
        )
        two = streaming_graph_reserve_bytes(
            io_bytes_per_row=170_000, capture_rows=2000, activation_bytes=GIB
        )
        assert two - one == 170_000 * 1000

    def test_transients_are_activation_peaks_with_a_floor(self):
        big = streaming_graph_reserve_bytes(
            io_bytes_per_row=0, capture_rows=0, activation_bytes=GIB
        )
        assert big == int(GRAPH_TRANSIENT_FACTOR * GIB)
        tiny = streaming_graph_reserve_bytes(io_bytes_per_row=0, capture_rows=0, activation_bytes=1)
        assert tiny == GRAPH_TRANSIENT_FLOOR_BYTES

    def test_the_measured_u2pp_pools_are_covered(self):
        """The three measured pools against the estimate the engine computes.

        ``rows`` is what the engine plans: powers of two plus the cap, over the
        16 rungs of a stream at its block-table ceiling (an upper bound -- the
        real ladders had 16, 13 and 9 rungs).
        """
        per_row = 171_000
        peak_512 = int(0.42 * GIB)
        for slots, rows, peak, measured_gib in (
            (32, 63 * 16, peak_512 // 16, 0.33),
            (128, 255 * 16, peak_512 // 4, 1.17),
            (512, 1023 * 16, peak_512, 2.27),
        ):
            reserve = streaming_graph_reserve_bytes(
                io_bytes_per_row=per_row, capture_rows=rows, activation_bytes=peak
            )
            assert reserve >= measured_gib * GIB, slots


# ---------------------------------------------------------------------------
# Decoder-KV budget derivation
# ---------------------------------------------------------------------------


class TestDeriveDecodeKvBudget:
    def test_budget_is_the_available_memory(self):
        p = _profile(total_gib=32.0, free_gib=20.0, activation_gib=2.0)
        budget = derive_decode_kv_budget(p)
        assert budget.gib == pytest.approx(p.available_bytes / GIB)
        assert budget.rows is None
        assert not budget.clamped_to_one_row

    def test_reports_the_rows_it_affords(self):
        p = _profile(total_gib=32.0, free_gib=20.0, activation_gib=2.0)
        per_row = 78 * 1024**2  # a Qwen2-Audio-7B row at its position budget
        budget = derive_decode_kv_budget(p, bytes_per_row=per_row)
        assert budget.rows == p.available_bytes // per_row

    def test_clamps_up_so_a_tight_card_still_admits_one_row(self):
        """A budget below one row rejects every request — worse than admitting
        one and letting the allocator be the judge."""
        p = _profile(total_gib=8.0, free_gib=0.5, activation_gib=0.1)
        per_row = 4 * GIB
        budget = derive_decode_kv_budget(p, bytes_per_row=per_row)
        assert budget.clamped_to_one_row
        assert budget.rows == 1
        assert budget.gib == pytest.approx(4.0)

    def _qwen_int8(self):
        """Qwen2-Audio-7B with int8 weights on a 32 GB card, as measured.

        Resident 9.84 GiB, encoder probe 1.57 GiB, a paged row of 78 x 16
        positions at 512 KiB each, and a prefill transient of 113 MiB per row.
        """
        p = _profile(total_gib=31.36, free_gib=31.36 - 9.84, activation_gib=1.57)
        return p, 78 * 16 * 512 * 1024, 113 * 1024**2

    def test_the_prefill_of_every_admitted_row_fits_beside_their_kv(self):
        """26 rows by the encoder reserve alone, and their prefill did not fit.

        At 113 MiB per row, 26 rows prefilled together need 2.9 GiB more than
        the encoder pass the reserve was measured on.  On LibriSpeech that ran
        out of memory 90 times.
        """
        p, k, per = self._qwen_int8()
        assert derive_decode_kv_budget(p, bytes_per_row=k).rows == 26
        budget = derive_decode_kv_budget(p, bytes_per_row=k, prefill_bytes_per_row=per)
        assert budget.limited_by_prefill and budget.rows == 23
        kv = int(budget.gib * GIB)
        assert kv + ACTIVATION_SAFETY * budget.rows * per <= p.budget_bytes
        assert kv + ACTIVATION_SAFETY * p.activation_bytes <= p.budget_bytes
        # Tight, not merely safe: one more row would not have fitted.
        assert (budget.rows + 1) * (k + ACTIVATION_SAFETY * per) > p.budget_bytes
        assert "113MiB/row" in budget.describe()

    def test_a_prefill_inside_the_encoder_reserve_changes_nothing(self):
        p, k, _ = self._qwen_int8()
        tiny = 1024**2
        budget = derive_decode_kv_budget(p, bytes_per_row=k, prefill_bytes_per_row=tiny)
        assert not budget.limited_by_prefill
        assert budget.gib == pytest.approx(p.available_bytes / GIB)

    def test_an_unmeasured_prefill_reserves_nothing(self):
        p, k, _ = self._qwen_int8()
        budget = derive_decode_kv_budget(p, bytes_per_row=k, prefill_bytes_per_row=None)
        assert budget.gib == pytest.approx(p.available_bytes / GIB)
        assert budget.prefill_bytes_per_row is None


# ---------------------------------------------------------------------------
# Who owns a pool at all
# ---------------------------------------------------------------------------


class TestPoolOwnershipIsDeclared:
    """The derivation must only run for a runtime that actually builds a pool.

    A recurrent-state backend (Zipformer) has a ``cache_spec`` and streams
    happily, but allocates its caches per request — deriving a pool size for it
    would mean a probe forward, and possibly a startup failure on a small card,
    over memory nothing will allocate.  Declared on the backend class rather than
    name-checked in the engine, so a new pool-owning runtime opts in by
    declaration.
    """

    def test_only_the_paged_backend_claims_the_pool(self):
        from oasr.engine.streaming_backend import get_streaming_backend_class

        assert get_streaming_backend_class("paged").allocates_paged_pool is True
        assert get_streaming_backend_class("stateful").allocates_paged_pool is False
        assert get_streaming_backend_class("none").allocates_paged_pool is False

    def test_unknown_kind_raises_the_registry_error(self):
        from oasr.engine.streaming_backend import get_streaming_backend_class

        with pytest.raises(NotImplementedError, match="No streaming backend"):
            get_streaming_backend_class("does-not-exist")


# ---------------------------------------------------------------------------
# Config surface
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# On a real device, with a real checkpoint
# ---------------------------------------------------------------------------


@pytest.mark.cuda
@pytest.mark.slow
class TestDerivedPoolOnDevice:
    """What the CPU tests structurally cannot check: a pool that really allocates."""

    def _engine(self, ckpt_dir: str, **overrides):
        from oasr.engine import ASREngine, EngineConfig

        kwargs = {
            "ckpt_dir": ckpt_dir,
            "device": "cuda",
            "dtype": torch.float16,
            "chunk_size": 16,
            "num_left_chunks": -1,
            "max_batch_size": 8,
        }
        kwargs.update(overrides)
        return ASREngine(EngineConfig(**kwargs))

    def test_derived_pool_allocates_and_is_recorded(self, ckpt_dir, device):
        engine = self._engine(ckpt_dir, max_num_blocks=None)
        try:
            cfg = engine._config
            assert isinstance(cfg.max_num_blocks, int) and cfg.max_num_blocks > 0
            # The derivation ran and left an auditable profile behind.
            profile = engine._memory_profile
            assert profile is not None
            assert profile.total_bytes > 0
            assert profile.activation_measured
            assert profile.activation_bytes > 0
            # The pool it sized is the pool that got built.
            pool = engine._model_runner._block_pool
            assert pool is not None and pool.num_total_blocks == cfg.max_num_blocks
            # And it fits: allocation already happened, so the card still has
            # room under the utilization cap.
            free, total = torch.cuda.mem_get_info(device)
            assert total - free <= profile.cap_bytes
            # Every stream keeps at least the documented minimum context.
            assert cfg.max_num_blocks >= cfg.max_batch_size * MIN_BLOCKS_PER_STREAM
        finally:
            engine.shutdown()

    def test_deriving_changes_capacity_not_transcripts(self, ckpt_dir, wav_dir, device):
        """A derived pool is bigger, so streams live longer — but a clip that fit
        the old pool must decode to exactly the same text."""
        wave = waveform(wav_dir)
        explicit = self._engine(ckpt_dir, max_num_blocks=2048)
        try:
            baseline = explicit.transcribe(wave)
            baseline_blocks = explicit._config.max_num_blocks
        finally:
            explicit.shutdown()
        del explicit
        torch.cuda.empty_cache()

        derived = self._engine(ckpt_dir, max_num_blocks=None)
        try:
            assert derived._config.max_num_blocks >= baseline_blocks
            assert derived.transcribe(wave) == baseline
        finally:
            derived.shutdown()

    def test_with_eviction_the_derivation_is_an_exactness_check(self, ckpt_dir, wav_dir, device):
        """Bounded history is an exact requirement, not a preference.

        With `num_left_chunks >= 0` the pool has no capacity gate — the oldest
        block is recycled — so safety rests entirely on it holding every
        concurrent stream's retained history.  The floor and the ceiling coincide
        there, and the derivation reduces to "check that it fits" and fill in the
        number the operator used to hand-compute.
        """
        left, chunk, block, batch = 16, 16, 16, 8
        engine = self._engine(
            ckpt_dir, max_num_blocks=None, num_left_chunks=left, max_batch_size=batch
        )
        try:
            # A page per chunk, `left` past chunks plus the one being written:
            # eviction runs before the current chunk's page is allocated.
            assert chunk == block
            per_stream = left + 1
            assert engine._config.max_num_blocks == batch * per_stream
            # And the invariant CacheConfig checks is satisfied by construction.
            pool_cfg = engine._model_runner._block_pool.config
            assert pool_cfg.max_num_blocks >= batch * pool_cfg.blocks_per_stream
            assert engine.transcribe(waveform(wav_dir)).strip()
        finally:
            engine.shutdown()

    def test_explicit_pool_skips_the_probe_entirely(self, ckpt_dir, device):
        """Nothing is measured — and no probe forward runs — unless a capacity
        was left to derive.  An explicit pool must pay nothing for H4."""
        engine = self._engine(ckpt_dir, max_num_blocks=1024)
        try:
            assert engine._memory_profile is None
            assert engine._config.max_num_blocks == 1024
        finally:
            engine.shutdown()

    def test_the_default_engine_streams_past_41_seconds(self, ckpt_dir, wav_dir, device):
        """At the default ``max_batch_size=32`` a stream is not cut at ~41 s.

        The default pool was a flat 2048 blocks, and with unlimited history a
        stream's share is ``max_num_blocks // max_batch_size``: 64 blocks of 16
        frames, 1024 encoder frames, ~41 s.  Every longer stream ended there with
        ``finish_reason="length"`` and the rest of its audio was dropped.
        """
        wave = torch.cat([waveform(wav_dir, i) for i in range(8)])
        assert wave.numel() / 16000 > 45
        engine = self._engine(ckpt_dir, max_batch_size=32)  # max_num_blocks left default
        try:
            assert engine._config.max_num_blocks >= 32 * 512
            (out,) = engine.transcribe_outputs([wave])
            assert out.finish_reason != "length"
            last_words = engine.transcribe(waveform(wav_dir, 7)).split()[-3:]
            assert out.text.split()[-3:] == last_words
        finally:
            engine.shutdown()

    @pytest.mark.parametrize(
        "overrides, seconds",
        [
            ({}, 12.8),  # 160 blocks / 8 streams, each a chunk of 16 frames of 40 ms
            ({"chunk_size": 8}, 6.4),
            ({"num_left_chunks": 4}, None),
        ],
        ids=["full chunks", "half chunks", "bounded history"],
    )
    def test_a_stream_ends_where_the_engine_said_it_would(
        self, ckpt_dir, wav_dir, device, overrides, seconds
    ):
        """``max_stream_seconds`` is what ``/v1/realtime`` goes by to keep the audio
        that the rest of a recording is transcribed from."""
        wave = torch.cat([waveform(wav_dir, i) for i in range(4)])
        whole = wave.numel() / 16000
        assert whole > 20
        engine = self._engine(ckpt_dir, max_num_blocks=160, **overrides)
        try:
            assert engine.max_stream_seconds == pytest.approx(seconds)
            (out,) = engine.transcribe_outputs([wave])
            assert out.audio_read == pytest.approx(seconds or whole)
            assert (out.finish_reason == "length") == (seconds is not None)
        finally:
            engine.shutdown()


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.requires_assets("WHISPER_CKPT")
class TestDerivedDecodeKvBudget:
    """The AR half: ``decode_kv_budget_gib=None`` derives instead of disabling."""

    def _engine(self, ckpt_dir: str, **overrides):
        from oasr.engine import ASREngine, EngineConfig

        cfg = EngineConfig(
            ckpt_dir=ckpt_dir,
            device="cuda",
            dtype=torch.float16,
            service_mode="offline",
            max_batch_size=4,
            **overrides,
        )
        return ASREngine(cfg)

    def test_budget_is_derived_and_admits_work(self, wav_dir, device):
        import assets

        ckpt = assets.require("WHISPER_CKPT")
        engine = self._engine(ckpt)
        try:
            budget = engine._config.decode_kv_budget_gib
            assert isinstance(budget, float) and budget > 0
            assert engine._memory_profile is not None
            # A derived ceiling must not throttle a batch the card can hold.
            texts = engine.transcribe_offline([waveform(wav_dir)])
            assert texts and isinstance(texts[0], str) and texts[0].strip()
        finally:
            engine.shutdown()

    def test_zero_keeps_the_byte_budget_off(self, device):
        import assets

        ckpt = assets.require("WHISPER_CKPT")
        engine = self._engine(ckpt, decode_kv_budget_gib=0)
        try:
            assert engine._config.decode_kv_budget_gib == 0
            assert engine._memory_profile is None  # nothing left to derive
        finally:
            engine.shutdown()


class TestExplicitPoolFloor:
    """An explicit ``max_num_blocks`` too small for ``max_batch_size`` must say so.

    :func:`derive_pool_blocks` refuses a pool below
    ``max_batch_size * MIN_BLOCKS_PER_STREAM`` — that floor is where every stream
    starts running out of encoder cache.  The *explicit* path had no equivalent,
    and a fixed block count (the default was a flat 2048) stays fixed whatever
    ``max_batch_size`` is, so widening the pool silently narrows each stream's
    history to ``max_num_blocks * block_size_frames / max_batch_size`` frames.

    The failure is not an error: streams hit the capacity gate, finalize with
    ``finish_reason="length"`` and a truncated transcript, and the engine gets
    *faster* because it decodes less.  A throughput benchmark reads that as a
    win — which is exactly how it went unnoticed while it corrupted a whole
    scale-out study (2048 blocks at ``max_batch_size=1024`` is 32 frames per
    stream, and every one of 1024 streams was cut short).
    """

    def _engine(self):
        from oasr.engine.engine import ASREngine

        return ASREngine.__new__(ASREngine)

    def _config(self, **over):

        kw = {"ckpt_dir": "x", "device": "cpu", "max_batch_size": 64, "max_num_blocks": 2048}
        kw.update(over)
        return EngineConfig(**kw)

    def test_a_pool_below_the_floor_warns_with_the_arithmetic(self, caplog):
        cfg = self._config(max_batch_size=1024, max_num_blocks=2048)
        with caplog.at_level(logging.WARNING, logger="oasr.engine.engine"):
            self._engine()._check_explicit_kv_pool(cfg)
        assert caplog.records, "an unusable pool must not be silent"
        msg = caplog.records[0].getMessage()
        # The numbers an operator needs to act: what they have, what it buys per
        # stream, and what it should be.
        assert "2048" in msg and "1024" in msg
        assert "32 encoder frames" in msg, msg
        assert "finish_reason='length'" in msg, msg

    def test_a_sufficient_pool_is_silent(self, caplog):
        cfg = self._config(max_batch_size=64, max_num_blocks=2048)  # 32 blocks/stream
        with caplog.at_level(logging.WARNING, logger="oasr.engine.engine"):
            self._engine()._check_explicit_kv_pool(cfg)
        assert not caplog.records

    def test_a_bounded_history_is_not_a_defect(self, caplog):
        """``num_left_chunks >= 0`` caps the retained history by design, so a
        small pool is the correct configuration rather than a starved one."""
        cfg = self._config(max_batch_size=1024, max_num_blocks=2048, num_left_chunks=4)
        with caplog.at_level(logging.WARNING, logger="oasr.engine.engine"):
            self._engine()._check_explicit_kv_pool(cfg)
        assert not caplog.records

    def test_the_floor_matches_the_one_the_derived_path_enforces(self, caplog):
        """Both paths must agree on what "too small" means, or an operator who
        switches between them gets a different answer for the same card."""
        batch = 128
        floor = batch * MIN_BLOCKS_PER_STREAM
        for blocks, expect_warning in ((floor - 1, True), (floor, False)):
            caplog.clear()
            cfg = self._config(max_batch_size=batch, max_num_blocks=blocks)
            with caplog.at_level(logging.WARNING, logger="oasr.engine.engine"):
                self._engine()._check_explicit_kv_pool(cfg)
            assert bool(caplog.records) is expect_warning, (blocks, caplog.records)


class TestTheDefaultPool:
    """``max_num_blocks`` defaults to ``None``: sized from VRAM, capped by the block table.

    It was a flat 2048, which at the default ``max_batch_size=32`` gives each
    stream 64 blocks — ~41 s of audio before it is cut off with
    ``finish_reason="length"``.
    """

    def test_the_default_is_derived(self):
        assert EngineConfig().max_num_blocks is None

    @pytest.mark.parametrize("left, per_stream", [(-1, 512), (4, 5)])
    def test_a_cpu_engine_sizes_the_pool_to_the_block_table(self, left, per_stream):
        """No VRAM to measure, so the pool is what ``max_batch_size`` streams can address.

        With eviction a stream holds ``left`` past chunks' pages plus the one
        being written, so the pool built in the config's geometry must hold that.
        """
        from oasr.engine.engine import ASREngine

        engine = ASREngine.__new__(ASREngine)
        engine._device = torch.device("cpu")
        cfg = EngineConfig(ckpt_dir="x", device="cpu", max_batch_size=4, num_left_chunks=left)
        engine._autosize_kv_pool(cfg, cache_spec=None, consumes="log_probs")
        assert cfg.max_num_blocks == 4 * per_stream
        block, logical = cfg.streaming_cache_geometry(None)
        cache = CacheConfig(
            num_left_chunks=logical,
            chunk_size=cfg.chunk_size,
            block_size_frames=block,
            max_batch_size=4,
            max_num_blocks=cfg.max_num_blocks,
        )
        assert cache.blocks_per_stream == per_stream


class TestAWindowedPool:
    """The pool is sized in the geometry it is built with (audit M1).

    An encoder with a trained attention window (Nemotron) retains
    ``ceil(window / chunk) + 1`` pages of ``chunk_size`` frames per stream, and
    ``build_cache_config`` builds the pool that way.  Both sizing paths read the
    config's own ``block_size_frames`` and ``num_left_chunks`` instead.  At 32
    streams Nemotron derived 16384 pages (24 GiB) for the 160 it retains, and at
    ``chunk_size=28`` it priced each page at 16 frames and ran out of memory
    allocating 1.75x the budget it had measured.
    """

    WINDOW = 56  # Nemotron's: sliding_window 57, less the current frame

    @staticmethod
    def _spec(window=WINDOW):
        from oasr.models.base import CacheSpec

        return CacheSpec(
            num_layers=2, n_kv_head=4, head_dim=32, hidden_dim=128, fixed_attention_window=window
        )

    @staticmethod
    def _engine(device):
        from oasr.engine.engine import ASREngine

        engine = ASREngine.__new__(ASREngine)
        engine._device = torch.device(device)
        return engine

    def test_a_cpu_engine_sizes_it_to_the_window(self):
        cfg = EngineConfig(ckpt_dir="x", device="cpu", max_batch_size=4, chunk_size=16)
        self._engine("cpu")._autosize_kv_pool(cfg, cache_spec=self._spec(), consumes="log_probs")
        per_stream = -(-self.WINDOW // 16) + 1
        assert cfg.max_num_blocks == 4 * per_stream
        built = cfg.build_cache_config(self._spec())
        assert built.max_num_blocks == built.max_batch_size * built.blocks_per_stream

    @pytest.mark.parametrize("chunk", [16, 28], ids=["chunk16", "chunk28"])
    @pytest.mark.parametrize("pages", [400, 100_000], ids=["tight", "roomy"])
    def test_the_pool_it_builds_fits_the_memory_it_measured(self, chunk, pages):
        """The CUDA branch on a stub: the derived pool, built, fits ``available``."""
        from oasr.engine.memory import MemoryProfile, bytes_per_kv_block

        spec = self._spec()
        page = bytes_per_kv_block(
            num_layers=spec.num_layers,
            block_size_frames=chunk,
            n_kv_head=spec.n_kv_head,
            head_dim=spec.head_dim,
            dtype=torch.float16,
        )
        # ``pages`` of the real page size left over once the activation reserve
        # (which has a floor) is taken.
        reserve = MemoryProfile(1 << 40, 1 << 40, 0, 1.0).activation_reserve_bytes
        room = pages * page + reserve
        profile = MemoryProfile(
            total_bytes=room, free_bytes=room, activation_bytes=0, utilization=1.0
        )
        assert profile.available_bytes == pages * page
        engine = self._engine("cuda")
        engine._profile_device_memory = lambda config, consumes: profile
        cfg = EngineConfig(
            ckpt_dir="x", device="cpu", dtype=torch.float16, max_batch_size=32, chunk_size=chunk
        )
        engine._autosize_kv_pool(cfg, cache_spec=spec, consumes="log_probs")
        built = cfg.build_cache_config(spec)
        assert built.block_size_frames == chunk
        assert built.max_num_blocks * page <= profile.available_bytes
        assert built.max_num_blocks == built.max_batch_size * built.blocks_per_stream

    def test_an_explicit_pool_the_window_fits_is_not_called_starved(self, caplog):
        """The explicit check read ``num_left_chunks=-1`` and warned that every
        stream would be cut short, for a pool that holds the whole window."""
        spec = self._spec()
        cfg = EngineConfig(
            ckpt_dir="x", device="cpu", max_batch_size=300, max_num_blocks=2048, chunk_size=16
        )
        with caplog.at_level(logging.WARNING, logger="oasr.engine.engine"):
            self._engine("cpu")._check_explicit_kv_pool(cfg, spec)
        assert not caplog.records
        cfg.build_cache_config(spec)  # and the pool really does hold it

    def test_without_a_window_the_geometry_follows_the_config(self):
        """A page per chunk (``block_size_frames`` caps it), and the cap counts
        the current chunk on top of the ``num_left_chunks`` past ones."""
        cfg = EngineConfig(ckpt_dir="x", block_size_frames=32, num_left_chunks=3)  # chunk 16
        assert cfg.streaming_cache_geometry(None) == (16, 4)
        assert cfg.streaming_cache_geometry(self._spec(window=None)) == (16, 4)
        cfg = EngineConfig(ckpt_dir="x", block_size_frames=16, chunk_size=16, num_left_chunks=-1)
        assert cfg.streaming_cache_geometry(None) == (16, -1)


class TestUnwindowedHistory:
    """What a forward actually attends to, with eviction and no trained window.

    Driven exactly as ``PagedStreamingBackend`` drives the cache each tick --
    ``prepare_chunks_batched``, a write at the stream's committed offset,
    ``commit_chunks_paged_batched`` -- on a cache built through
    ``EngineConfig.build_cache_config``, with chunk ``c`` written as the value
    ``c + 1``.  Each forward's view is read back through the block table:
    logical frames ``[0, cache_seqlens)`` before the chunk's own write.

    Two defects lived here.  A page wider than the chunk (``chunk_size=8`` under
    the default ``block_size_frames=16``) was half-written when the next was
    allocated, and once eviction ran the retained length spanned pages nothing
    wrote: the stream attended to stale pool memory in place of its history.
    And the cap counted the current chunk, so ``num_left_chunks=N`` showed a
    forward ``N - 1`` past chunks.
    """

    @staticmethod
    def _views(chunk, block, left, chunks=10):
        from oasr.cache import AttentionCacheManager
        from oasr.models.base import CacheSpec

        cfg = EngineConfig(
            ckpt_dir="x",
            device="cpu",
            dtype=torch.float32,
            chunk_size=chunk,
            block_size_frames=block,
            num_left_chunks=left,
            max_batch_size=1,
            max_num_blocks=64,
        )
        spec = CacheSpec(num_layers=1, n_kv_head=1, head_dim=1, hidden_dim=8)
        cache_cfg = cfg.build_cache_config(spec)
        mgr = AttentionCacheManager(BlockPool(cache_cfg), cache_cfg)
        mgr.allocate_stream(0, slot_id=0)
        page = cache_cfg.block_size_frames
        views = []
        for c in range(chunks):
            mgr.prepare_chunks_batched([0])
            caches, _bt, _cs = mgr.get_batched_paged_caches(torch.tensor([0]))
            table, n = mgr.block_table[0], int(mgr.cache_seqlens[0])
            pool = caches[0].k_cache
            views.append([int(pool[int(table[i // page]), i % page, 0, 0]) for i in range(n)])
            k = torch.full((1, 1, chunk, 1), float(c + 1))
            offset = mgr._streams[0].num_committed_frames  # noqa: SLF001 -- what the backend passes
            caches[0].write_kv_chunk(k, k.clone(), offset=offset)
            mgr.commit_chunks_paged_batched([0], chunk)
        return views

    @pytest.mark.parametrize("chunk,block", [(16, 16), (8, 16), (4, 16), (8, 32)])
    @pytest.mark.parametrize("left", [1, 2, 4])
    def test_a_forward_sees_exactly_its_last_num_left_chunks(self, chunk, block, left):
        for c, seen in enumerate(self._views(chunk, block, left)):
            want = [p + 1 for p in range(max(0, c - left), c) for _ in range(chunk)]
            assert seen == want, (
                f"chunk {c}: attends to {seen}, but its history is the last {left} "
                f"chunk(s): {want}"
            )

    def test_unlimited_history_keeps_everything(self):
        for c, seen in enumerate(self._views(8, 16, -1)):
            assert seen == [p + 1 for p in range(c) for _ in range(8)]


# ---------------------------------------------------------------------------
# The pool invariant, checked at construction
#
# Two shipped fixtures were latently wrong before this existed: a pool too
# small for ``max_batch_size`` streams does not fail until a request arrives,
# and then it fails as a mid-stream exhaustion rather than as a config error.
# ---------------------------------------------------------------------------


class TestPoolInvariant:
    def test_undersized_pool_raises_at_construction(self):
        with pytest.raises(ValueError, match="cannot hold"):
            CacheConfig(
                num_left_chunks=16,
                chunk_size=16,
                block_size_frames=16,
                max_batch_size=32,
                max_num_blocks=64,
            )

    def test_the_message_carries_the_arithmetic(self):
        """A capacity error nobody can act on is a crash with extra steps."""
        with pytest.raises(ValueError) as exc:
            CacheConfig(
                num_left_chunks=16,
                chunk_size=16,
                block_size_frames=16,
                max_batch_size=32,
                max_num_blocks=64,
            )
        msg = str(exc.value)
        for fragment in ("64", "32", "16 blocks each", "512", "max_num_blocks"):
            assert fragment in msg, f"{fragment!r} missing from: {msg}"

    def test_sufficient_pool_is_accepted(self):
        cfg = CacheConfig(
            num_left_chunks=16,
            chunk_size=16,
            block_size_frames=16,
            max_batch_size=32,
            max_num_blocks=512,
        )
        assert cfg.max_num_blocks >= cfg.max_batch_size * cfg.blocks_per_stream

    def test_unlimited_history_is_bounded_by_construction(self):
        """``num_left_chunks < 0`` derives blocks_per_stream from the pool.

        The check must not fire there: the fair share *is* ``max_num_blocks //
        max_batch_size``, so the invariant is an identity rather than a
        constraint, and rejecting a small pool would break the default config.
        """
        cfg = CacheConfig(num_left_chunks=-1, max_batch_size=32, max_num_blocks=8)
        assert cfg.max_num_blocks <= cfg.max_batch_size * cfg.blocks_per_stream
