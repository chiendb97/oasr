# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""``ASREngine``: construction, the seams it dispatches through, and offline decode.

``test_engine_seams.py`` used to be separate, but the seams *are* the engine:
which decode strategy and batching policy a config resolves to, and how bulk
admission behaves, are the first things ``ASREngine.__init__`` does. Two files
also meant two ``OutputProcessor`` detokenize tests over the same fixture
data.

Batching and partition moved out to ``test_scheduler.py``, which is the module
that owns them; ``EngineConfig`` field validation moved to ``test_config.py``,
where five files used to assert it.
"""

from __future__ import annotations

import gc
import shutil
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import assets
import pytest
import torch
from helpers.audio import waveform, waveforms

from oasr.engine import metrics as m
from oasr.engine.decode import Detokenizer, build_decode_strategy
from oasr.engine.decode.base import _REGISTRY as DECODE_REGISTRY
from oasr.tokenizers import TokenizerSpec

# ---------------------------------------------------------------------------
# Helpers (paths from conftest: --ckpt-dir / CKPT_DIR, --wav-dir / WAV_DIR)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Unit tests — EngineConfig
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Unit tests — Request
# ---------------------------------------------------------------------------


class TestRequest:
    def test_defaults(self):
        from oasr.engine.request import Request, RequestState

        req = Request(torch.zeros(16000))
        assert req.state == RequestState.WAITING
        assert req.streaming is False
        assert req.request_id  # non-empty

    def test_has_pending_audio_false_initially(self):
        from oasr.engine.request import Request

        req = Request(torch.zeros(16000))
        assert not req.has_pending_audio

    def test_has_pending_audio_true_after_enqueue(self):

        from oasr.engine.request import Request

        req = Request(torch.zeros(16000), streaming=True)
        req.audio_chunks = deque([torch.zeros(16000)])
        req.audio_tail = torch.zeros(0)
        req.audio_final = True
        assert req.has_pending_audio

    def test_custom_request_id(self):
        from oasr.engine.request import Request

        req = Request(torch.zeros(16000), request_id="my-id")
        assert req.request_id == "my-id"


# ---------------------------------------------------------------------------
# Unit tests — Scheduler
# ---------------------------------------------------------------------------


class TestOutputProcessorDetokenize:
    """Detokenization off a real checkpoint's ``units.txt``.

    ``OutputProcessor`` builds a decode strategy, and since the capability table
    landed (H2) a strategy with **no model** is rejected — "no surface means
    rejected", deliberately, because the old duck-typed checks disagreed with
    each other about ``model=None``.  These tests only exercise the detokenizer,
    so they supply the minimal CTC surface rather than asking the facade to
    accept a model-less construction.  (They had been failing since H2 and went
    unnoticed because every verification run had ``CKPT_DIR`` unset, which
    skipped them.)
    """

    @staticmethod
    def _ctc_model():
        """Smallest object satisfying ``CAPABILITIES["ctc"]``.

        The bodies raise: these tests must never reach a forward, and a stub that
        silently returned something would hide it if they did.
        """

        def _unreachable(*_a, **_k):
            raise AssertionError("detokenization must not run a forward")

        return SimpleNamespace(head=_unreachable, forward_offline=_unreachable)

    def _proc(self, ckpt_dir: str):
        from oasr.engine.config import EngineConfig
        from oasr.engine.output_processor import OutputProcessor

        cfg = EngineConfig(ckpt_dir=ckpt_dir)
        # The engine stamps ``_model_config`` after loading the checkpoint; the
        # CTC strategy needs its ``vocab_size`` to size the beam state and now
        # *raises* rather than falling back to a magic token ID.  Read the real
        # value off the checkpoint so the stub is not a fiction.
        with open(Path(ckpt_dir) / "units.txt", encoding="utf-8") as f:
            vocab = sum(1 for line in f if line.strip())
        cfg._model_config = SimpleNamespace(vocab_size=vocab)
        return OutputProcessor(cfg, model=self._ctc_model())

    def test_detokenize_sentencepiece(self, ckpt_dir: str):
        # Blank and sos/eos tokens should be stripped
        assert self._proc(ckpt_dir).detokenize([0, 2]) == ""

    def test_detokenize_nonempty(self, ckpt_dir: str):
        # Try a known token id > 2 (should produce something)
        text = self._proc(ckpt_dir).detokenize([16])  # token 16 = '▁ABOUT'
        assert isinstance(text, str) and text


# ---------------------------------------------------------------------------
# Integration tests — ASREngine offline path (former OfflineEngine surface)
# ---------------------------------------------------------------------------


class TestOfflineTranscribe:
    """Cover the offline batched path via ``ASREngine.transcribe_offline`` /
    ``transcribe(..., streaming=False)``."""

    def _make_engine(self, ckpt_dir: str, device: torch.device):
        from oasr.engine import ASREngine, EngineConfig

        cfg = EngineConfig(
            ckpt_dir=ckpt_dir,
            device=str(device),
            dtype=torch.float16,
            service_mode="offline",
            decoder_type="ctc_cuda",
        )
        return ASREngine(cfg)

    def test_transcribe_single(self, device, ckpt_dir: str, wav_dir: str):
        engine = self._make_engine(ckpt_dir, device)
        text = engine.transcribe_offline(waveform(wav_dir, 0))
        assert isinstance(text, str)
        assert len(text) > 0

    def test_transcribe_batch(self, device, ckpt_dir: str, wav_dir: str):
        assets.require_wavs(4)  # before an engine is built
        engine = self._make_engine(ckpt_dir, device)
        waves = waveforms(wav_dir, 4)
        texts = engine.transcribe_offline(waves)
        assert isinstance(texts, list)
        assert len(texts) == 4
        assert all(isinstance(t, str) and len(t) > 0 for t in texts)

    def test_finished_requests_leave_the_scheduler(self, device, ckpt_dir: str, wav_dir: str):
        """An offline server's request index must not grow with its traffic."""
        engine = self._make_engine(ckpt_dir, device)
        for _ in range(2):
            engine.transcribe_offline(waveforms(wav_dir, 3))
        assert engine._scheduler._index == {}

    def test_startup_capture_never_captures_under_traffic(
        self, device, ckpt_dir: str, wav_dir: str
    ):
        """``offline_graph_capture="startup"`` captures its whole plan at
        construction; requests replay it, pad up to it, or run eager -- and the
        transcripts are the lazy cache's, which pads to the same buckets."""
        from oasr.engine import ASREngine, EngineConfig

        assets.require_wavs(6)  # before an engine is built
        waves = waveforms(wav_dir, 6)
        shapes = {
            "offline_graph_batch_buckets": [1, 2, 4],
            "offline_graph_frame_buckets": [512, 1024, 2048],
        }

        def build(mode):
            return ASREngine(
                EngineConfig(
                    ckpt_dir=ckpt_dir,
                    device=str(device),
                    dtype=torch.float16,
                    service_mode="offline",
                    decoder_type="ctc_cuda",
                    max_batch_size=8,
                    offline_graph_capture=mode,
                    **shapes,
                )
            )

        engine = build("startup")
        cache = engine._model_runner.offline_graphs
        assert cache is not None and cache.capture_mode == "startup"
        assert cache.planned == 9 and cache.captures == 9, cache.stats()
        captured = cache.captures
        hits = cache.hits

        startup = [engine.transcribe_offline(w) for w in waves[:2]]
        startup.append(engine.transcribe_offline(waves[2:5]))  # B=3 pads to 4
        startup.append(engine.transcribe_offline(waves))  # B=6: wider than any bucket

        assert cache.captures == captured, "a startup-mode cache captured under traffic"
        assert cache.hits > hits
        assert cache.fallback_unplanned == 0
        assert cache.fallback_oversized >= 1

        # What the exporter is handed is what the cache did.  Every forward is a
        # replay or a fallback under its reason, and the only reason here is the
        # batch wider than any bucket: a planned shape that quietly ran eager
        # would add another and fail this, the way SGLang's tests catch a silent
        # fallback off its graph-pass counter.
        snap = engine.metrics_snapshot()
        fallbacks = snap["keyed_counters"][m.OFFLINE_GRAPH_FALLBACKS]
        assert snap["counters"][m.OFFLINE_GRAPH_REPLAYS] == cache.hits
        assert {r: n for r, n in fallbacks.items() if n} == {"oversized": cache.fallback_oversized}
        assert snap["gauges"][m.OFFLINE_GRAPH_SHAPES] == 9
        assert snap["gauges"][m.OFFLINE_GRAPH_PLANNED_SHAPES] == 9
        assert snap["gauges"][m.OFFLINE_GRAPH_POOL_BYTES] == cache.pool_bytes > 0
        valid, batched, encoded = (
            snap["counters"][k]
            for k in (m.OFFLINE_VALID_FRAMES, m.OFFLINE_BATCHED_FRAMES, m.OFFLINE_ENCODED_FRAMES)
        )
        # Bucketing only ever pads, and so does putting rows of mixed length
        # in one batch; the B=3 batch padded to 4 rows makes the last strict.
        assert 0 < valid <= batched < encoded
        del engine, cache
        gc.collect()

        lazy = build("lazy")
        expected = [lazy.transcribe_offline(w) for w in waves[:2]]
        expected.append(lazy.transcribe_offline(waves[2:5]))
        expected.append(lazy.transcribe_offline(waves))
        assert startup == expected

    def test_sequence_packing_captures_its_token_buckets_at_startup(
        self, device, ckpt_dir: str, wav_dir: str
    ):
        """A packing engine captures the packed forward, keyed by token bucket,
        rather than a ``(B, T)`` plan it would never replay: at construction in
        startup mode, never under traffic, and with the transcripts of the lazy
        cache -- both run every batch at its bucket's capacity."""
        from helpers.engine import make_engine

        from oasr.engine.packed_graph import PackedOfflineGraphs

        assets.require_wavs(6)  # before an engine is built
        waves = waveforms(wav_dir, 6)

        def build(mode):
            return make_engine(
                ckpt_dir,
                device=str(device),
                decoder_type="ctc_cuda",
                enable_sequence_packing=True,
                max_packed_frames=1024,
                offline_graph_capture=mode,
            )

        engine = build("startup")
        cache = engine._model_runner.offline_graphs
        assert isinstance(cache, PackedOfflineGraphs) and cache.capture_mode == "startup"
        assert engine._model_runner.packs_offline and engine._scheduler._padding_free
        assert cache.planned == cache.captures == len(cache.token_buckets), cache.stats()
        captured, hits = cache.captures, cache.hits
        startup = [engine.transcribe_offline(w) for w in waves[:2]]
        startup.append(engine.transcribe_offline(waves))
        assert cache.captures == captured and cache.hits > hits, cache.stats()
        assert cache.fallback_unplanned == cache.fallback_oversized == 0, cache.stats()
        del engine, cache
        gc.collect()

        lazy = build("lazy")
        expected = [lazy.transcribe_offline(w) for w in waves[:2]]
        expected.append(lazy.transcribe_offline(waves))
        assert startup == expected
        assert lazy._model_runner.offline_graphs.captures > 0

    def test_sequence_packing_with_graphs_off_runs_the_exact_forward(
        self, device, ckpt_dir: str, wav_dir: str
    ):
        """No graph cache, no capacity: the packed forward at the batch's own
        extents, which decodes these utterances as the graphed engine does."""
        from helpers.engine import make_engine

        assets.require_wavs(6)  # before an engine is built
        waves = waveforms(wav_dir, 6)
        texts = {}
        for graphs in (False, True):
            engine = make_engine(
                ckpt_dir,
                device=str(device),
                decoder_type="ctc_cuda",
                enable_sequence_packing=True,
                use_offline_cuda_graphs=graphs,
            )
            assert (engine._model_runner.offline_graphs is not None) == graphs
            texts[graphs] = engine.transcribe_offline(waves)
            del engine
            gc.collect()
        assert texts[False] == texts[True]

    @pytest.mark.parametrize("decode_method, packing", [(None, False), ("ctc_aed_rescoring", True)])
    def test_padding_guards_stay_on_where_packing_does_not_apply(
        self, device, ckpt_dir: str, decode_method, packing: bool
    ):
        """The scheduler drops its padding guards only when the packed forward
        serves the decode family: a padded engine, or a packing one whose family
        reads the hidden states, still pays for padding."""
        from helpers.engine import make_engine

        from oasr.engine.offline_graph import GraphedOfflineForward

        engine = make_engine(
            ckpt_dir,
            device=str(device),
            decoder_type="ctc_cuda",
            decode_method=decode_method,
            enable_sequence_packing=packing,
        )
        assert not engine._scheduler._padding_free
        assert not engine._model_runner.packs_offline
        assert isinstance(engine._model_runner.offline_graphs, GraphedOfflineForward)

    def test_sequence_packing_plans_from_the_hosts_frame_counts(
        self, device, ckpt_dir: str, wav_dir: str
    ):
        """The packed forward gets each row's feature frames from the host --
        the counts admission computed, which the frontend declares exact -- so it
        lays its row out without reading the lengths back.  They must be the
        lengths extraction produced, or every later segment of the row moves."""
        from helpers.engine import make_engine

        assets.require_wavs(6)  # before an engine is built
        engine = make_engine(
            ckpt_dir,
            device=str(device),
            decoder_type="ctc_cuda",
            enable_sequence_packing=True,
        )
        assert engine._input_processor.frame_counts_exact
        runner = engine._model_runner
        seen = []
        packed = runner.forward_offline_packed

        def spy(features, lengths, host_lengths=None):
            seen.append((lengths.tolist(), host_lengths))
            return packed(features, lengths, host_lengths)

        runner.forward_offline_packed = spy
        texts = engine.transcribe_offline(waveforms(wav_dir, 6))
        assert seen and all(host == device_lengths for device_lengths, host in seen), seen
        assert all(isinstance(t, str) and t for t in texts)

    def test_nemotron_packs_and_transcribes_as_its_padded_forward(
        self, device, wav_dir: str, monkeypatch, caplog
    ):
        """A family that decodes the hidden states: the packed encoder, replayed
        from the token-bucket graphs, planned from the host's frame counts, with
        a request's language reaching its own row.  Without the attention kernel's
        window the same configuration serves the padded forward, and says so."""
        from helpers.engine import make_engine

        from oasr.engine.packed_graph import PackedOfflineGraphs
        from oasr.engine.request import DecodingOptions

        ckpt = assets.require("NEMOTRON_CKPT")
        assets.require_wavs(6)  # before an engine is built
        waves = waveforms(wav_dir, 6)
        options = [None, DecodingOptions(language="en"), DecodingOptions(language="de")] * 2

        def build(packing):
            return make_engine(ckpt, device=str(device), enable_sequence_packing=packing)

        def run(engine):
            texts = [engine.transcribe_offline(waves) for _ in range(2)]
            ids = [
                engine.add_request(w, streaming=False, decoding=o) for w, o in zip(waves, options)
            ]
            done = {}
            while len(done) < len(ids):
                done.update({o.request_id: o.text for o in engine.step() if o.finished})
            return texts, [done[i] for i in ids]

        padded = build(False)
        want = run(padded)
        del padded
        gc.collect()

        engine = build(True)
        runner = engine._model_runner
        if not runner.packs_offline:
            pytest.skip("this GPU has no kernel for the packed forward")
        assert engine._scheduler._padding_free
        assert isinstance(runner.offline_graphs, PackedOfflineGraphs)
        seen, packed = [], runner.encode_offline_packed

        def spy(features, lengths, host_lengths=None, conditioning=None):
            seen.append((lengths.tolist(), host_lengths, conditioning))
            return packed(features, lengths, host_lengths, conditioning)

        runner.encode_offline_packed = spy
        assert run(engine) == want
        assert runner.offline_graphs.hits > 0
        assert any(c for _, _, c in seen) and not all(c for _, _, c in seen)
        exact = engine._input_processor.frame_counts_exact
        assert all(h == (n if exact else None) for n, h, _ in seen), seen
        engine = runner = packed = None  # the spy holds ``packed``: rebind, do not delete
        gc.collect()

        monkeypatch.setattr("oasr.layers.attention.core._KERNEL_WINDOW", False)
        with caplog.at_level("WARNING"):
            engine = build(True)
        assert "enable_sequence_packing is ignored" in caplog.text
        assert not engine._model_runner.packs_offline and not engine._scheduler._padding_free
        assert all(engine.transcribe_offline(waves[:2]))

    @pytest.mark.parametrize(
        "consumes, incremental, packs",
        [
            ("log_probs", False, True),
            ("hidden", False, True),
            ("hidden", True, False),
            ("both", False, False),
        ],
    )
    def test_which_families_pack(self, consumes, incremental, packs):
        from oasr.engine.model_runner import packs_offline

        on = SimpleNamespace(enable_sequence_packing=True)
        off = SimpleNamespace(enable_sequence_packing=False)
        can, cannot = (SimpleNamespace(supports_packing=v) for v in (True, False))
        assert packs_offline(on, can, consumes, incremental) == packs
        assert not packs_offline(on, cannot, consumes, incremental)
        assert not packs_offline(off, can, consumes, incremental)

    def test_sequence_packing_refuses_an_encoder_with_no_packed_forward(self, device):
        """Refused at construction, naming the encoder, rather than by the
        first request's forward."""
        from helpers.engine import make_engine

        zipformer = assets.require("ZIPFORMER_CKPT")
        with pytest.raises(ValueError, match="declares no packed forward"):
            make_engine(zipformer, device=str(device), enable_sequence_packing=True)

    def test_audio_in_a_pinned_buffer_transcribes_identically(
        self, device, ckpt_dir: str, wav_dir: str
    ):
        """The contract the Rust front-end relies on: fill
        ``engine.new_audio_buffer(n)``, submit the tensor, get the same
        transcript as the heap path — which is what lets ``collate`` skip the
        pack and DMA each row straight into the padded batch."""
        assets.require_wavs(3)  # before an engine is built
        waves = waveforms(wav_dir, 3)

        engine = self._make_engine(ckpt_dir, device)
        heap_texts = engine.transcribe_offline(waves)

        staged = []
        for wav in waves:
            buf = engine.new_audio_buffer(int(wav.numel()))
            assert buf is not None, "a CUDA engine should offer pinned audio buffers"
            assert buf.is_pinned()
            # Written through a numpy view, exactly as the front-end does; the
            # *tensor* is what gets submitted, so the async H2D can still be
            # event-tracked against the caching host allocator's block.
            buf.numpy()[:] = wav.numpy()
            staged.append(buf)
        pinned_texts = engine.transcribe_offline(staged)

        assert pinned_texts == heap_texts


class TestPackedWarmupBudget:
    """The start-up warm-up's silent batch, cut to one packed micro-batch.

    It runs the decode at the batch's full width, so rows past
    ``max_packed_frames`` tokens are shortened, not dropped.  A stand-in
    encoder with a 4x stem's frame count: ``(frames - 7) // 4`` a row.
    """

    @staticmethod
    def _engine(budget: int):
        from oasr.engine.engine import ASREngine

        def packed_extent(lengths, width):
            return SimpleNamespace(num_tokens=sum(max(0, (n - 7) // 4) for n in lengths))

        engine = ASREngine.__new__(ASREngine)
        engine._config = SimpleNamespace(max_packed_frames=budget)
        engine._model = SimpleNamespace(encoder=SimpleNamespace(packed_extent=packed_extent))
        return engine

    @staticmethod
    def _batch(rows: int, frames: int):
        return torch.randn(rows, frames, 3), torch.full((rows,), frames, dtype=torch.int32)

    def test_a_batch_that_fits_is_kept(self):
        feats, lengths = self._batch(16, 600)
        got, got_lengths = self._engine(8192)._fit_packed_budget(feats, lengths)
        assert got is feats and got_lengths is lengths

    def test_rows_are_shortened_to_the_budget_not_dropped(self):
        feats, lengths = self._batch(64, 600)  # 64 x 148 = 9472 tokens
        got, got_lengths = self._engine(8192)._fit_packed_budget(feats, lengths)
        # 64 x 128 = 8192 tokens: the longest rows that fit, 7 + 4 * 128 + 3.
        assert got.shape == (64, 522, 3) and got.is_contiguous()
        assert torch.equal(got, feats[:, :522])
        assert got_lengths.tolist() == [522] * 64

    def test_a_budget_under_a_token_a_row_drops_rows(self):
        feats, lengths = self._batch(64, 600)
        got, got_lengths = self._engine(10)._fit_packed_budget(feats, lengths)
        # Ten rows of one token: 14 frames, the longest that make one.
        assert got.shape == (10, 14, 3) and got_lengths.tolist() == [14] * 10


# ---------------------------------------------------------------------------
# Integration tests — ASREngine (streaming)
# ---------------------------------------------------------------------------


class TestASREngine:
    def _make_engine(self, ckpt_dir: str, device: torch.device):
        from oasr.engine import ASREngine, EngineConfig

        cfg = EngineConfig(
            ckpt_dir=ckpt_dir,
            device=str(device),
            dtype=torch.float16,
            decoder_type="ctc_cuda",
            chunk_size=16,
            num_left_chunks=-1,
        )
        return ASREngine(cfg)

    def test_transcribe_single(self, device, ckpt_dir: str, wav_dir: str):
        engine = self._make_engine(ckpt_dir, device)
        text = engine.transcribe(waveform(wav_dir, 0))
        assert isinstance(text, str)
        assert len(text) > 0

    def test_transcribe_batch(self, device, ckpt_dir: str, wav_dir: str):
        assets.require_wavs(3)  # before an engine is built
        engine = self._make_engine(ckpt_dir, device)
        waves = waveforms(wav_dir, 3)
        texts = engine.transcribe(waves)
        assert isinstance(texts, list)
        assert len(texts) == 3
        assert all(isinstance(t, str) and len(t) > 0 for t in texts)

    def test_run_returns_only_finished(self, device, ckpt_dir: str, wav_dir: str):
        engine = self._make_engine(ckpt_dir, device)
        rid = engine.add_request(waveform(wav_dir, 0))
        results = engine.run()
        assert all(r.finished for r in results)
        assert any(r.request_id == rid for r in results)

    def test_streaming_matches_offline_single_stream(
        self,
        device,
        ckpt_dir: str,
        wav_dir: str,
    ):
        """With ``max_batch_size=1`` streaming must reproduce offline exactly.

        Running streams one at a time through the paged forward bypasses the
        batched path, so we get a strict bitwise check on the core audio-chunk
        refactor: per-step fbank + forward_chunk_paged at B=1 has to agree
        frame-for-frame with the offline batched forward.

        This was briefly ``xfail`` while GPU-DEC-1 (``.artifacts/known_issues.md``)
        was open: the ``ctc_cuda`` decoder's blank-frame-skip mislabelled a
        freshly emitted non-blank token as "ends in blank", so the next
        identical frame extended (CTC repeat) instead of collapsing and
        duplicated the token (e.g. ``EXHIBITION`` → ``EXHIBIT EXHIBITIONION``).
        With that kernel fix the skip path is bit-exact with the no-skip /
        CPU ``prefix_beam`` decode again, so streaming(B=1) == offline holds.
        """
        from oasr.engine import ASREngine, EngineConfig

        assets.require_wavs(3)  # before an engine is built

        waves = waveforms(wav_dir, 3)

        off_cfg = EngineConfig(
            ckpt_dir=ckpt_dir,
            device=str(device),
            dtype=torch.float16,
            service_mode="offline",
            decoder_type="ctc_cuda",
        )
        off = ASREngine(off_cfg)
        off_texts = off.transcribe_offline(waves)

        cfg = EngineConfig(
            ckpt_dir=ckpt_dir,
            device=str(device),
            dtype=torch.float16,
            decoder_type="ctc_cuda",
            chunk_size=16,
            num_left_chunks=-1,
            max_batch_size=1,
        )
        on = ASREngine(cfg)
        on_texts = on.transcribe(waves)
        for off_t, on_t in zip(off_texts, on_texts):
            assert (
                on_t == off_t
            ), f"streaming(B=1) != offline\n  offline: {off_t!r}\n  stream : {on_t!r}"

    def test_streaming_batched_matches_offline_wer(
        self,
        device,
        ckpt_dir: str,
        wav_dir: str,
    ):
        """Batched streaming is numerically close to offline (fp16 ULP-level).

        Batched paged forward reorders fp16 reductions across B streams, so
        one-char differences at CTC decision boundaries are expected.  We
        check WER stays below a loose threshold rather than demanding a
        bit-exact match.
        """
        from oasr.engine import ASREngine, EngineConfig

        assets.require_wavs(4)  # before an engine is built

        waves = waveforms(wav_dir, 4)

        off_cfg = EngineConfig(
            ckpt_dir=ckpt_dir,
            device=str(device),
            dtype=torch.float16,
            service_mode="offline",
            decoder_type="ctc_cuda",
        )
        off = ASREngine(off_cfg)
        off_texts = off.transcribe_offline(waves)

        on = self._make_engine(ckpt_dir, device)  # max_batch_size=32 by default
        on_texts = on.transcribe(waves)

        def _wer(ref: str, hyp: str) -> float:
            r, h = ref.split(), hyp.split()
            # Levenshtein at word level
            dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
            for i in range(len(r) + 1):
                dp[i][0] = i
            for j in range(len(h) + 1):
                dp[0][j] = j
            for i in range(1, len(r) + 1):
                for j in range(1, len(h) + 1):
                    if r[i - 1] == h[j - 1]:
                        dp[i][j] = dp[i - 1][j - 1]
                    else:
                        dp[i][j] = 1 + min(dp[i - 1][j - 1], dp[i - 1][j], dp[i][j - 1])
            return dp[len(r)][len(h)] / max(1, len(r))

        total = sum(_wer(ref, hyp) for ref, hyp in zip(off_texts, on_texts))
        # Over the utterances decoded. It was divided by every .wav in the
        # directory (13,100 for LJSpeech), so the 5 % bound was a bound of about
        # 655 on the summed WER of four utterances, and the test could not fail.
        avg_wer = total / len(waves)
        # Loose threshold: batched-fp16 vs offline-batched-fp16 typically
        # diverge by <5% WER on a handful of utterances; the drift comes
        # from reordered fp16 reductions in the per-layer matmuls and
        # paged attention, *not* from wrong streaming logic.
        assert avg_wer < 0.05, f"Batched streaming diverged too far from offline: WER={avg_wer:.3f}"

    def test_engine_idle_after_run(self, device, ckpt_dir: str, wav_dir: str):
        engine = self._make_engine(ckpt_dir, device)
        engine.add_request(waveform(wav_dir, 0))
        engine.run()
        assert engine.num_running == 0
        assert engine.num_waiting == 0

    @pytest.mark.parametrize("overlap", [False, True])
    def test_partial_readback_modes_agree(self, device, ckpt_dir: str, wav_dir: str, overlap: bool):
        """``overlap_partial_readback`` changes *when* a partial is emitted, not what.

        The overlapped read-back is off by default and was therefore never
        exercised: it had kept an 11-argument call into a launcher that grew a
        twelfth (the word-timing buffer), so every stream failed its forward and
        finalised with ``finish_reason="error"`` and an empty transcript.
        Nothing noticed, because the only configuration that selects the path is
        one no test set.  Both modes are checked here, together, so the pair
        cannot drift again.
        """
        from oasr.engine import ASREngine, EngineConfig

        assets.require_wavs(2)  # before an engine is built
        waves = waveforms(wav_dir, 2)

        cfg = EngineConfig(
            ckpt_dir=ckpt_dir,
            device=str(device),
            dtype=torch.float16,
            decoder_type="ctc_cuda",
            chunk_size=16,
            num_left_chunks=-1,
            max_batch_size=2,
            overlap_partial_readback=overlap,
        )
        engine = ASREngine(cfg)
        chunk_samples = engine._input_processor.streaming_audio_chunk_samples

        rids = []
        for wav in waves:
            rid = engine.add_streaming_request(sample_rate=16000)
            rids.append(rid)
            starts = list(range(0, int(wav.numel()), chunk_samples))
            for s in starts:
                engine.feed_chunk(rid, wav[s : s + chunk_samples], is_last=(s == starts[-1]))

        partials: list[str] = []
        finals: dict[str, str] = {}
        while engine.num_running or engine.num_waiting:
            for out in engine.step():
                if out.finished:
                    assert out.finish_reason != "error", f"stream failed: {out}"
                    finals[out.request_id] = out.text
                elif out.text:
                    partials.append(out.text)

        assert set(finals) == set(rids)
        assert all(t for t in finals.values()), f"empty final transcript: {finals}"
        # The whole point of the interim path: a partial has to actually arrive.
        assert partials, "no interim partial was emitted"

    @pytest.mark.slow
    def test_memory_cleanup_after_streaming(self, device, ckpt_dir: str, wav_dir: str):
        from oasr.engine import ASREngine, EngineConfig

        assets.require_wavs(2)  # before an engine is built

        cfg = EngineConfig(
            ckpt_dir=ckpt_dir,
            device=str(device),
            dtype=torch.float16,
            decoder_type="ctc_cuda",
            chunk_size=16,
            max_num_blocks=512,
        )
        engine = ASREngine(cfg)
        # Record initial free block count
        initial_free = engine._model_runner._block_pool.num_free_blocks

        engine.add_request(waveform(wav_dir, 0))
        engine.add_request(waveform(wav_dir, 1))
        engine.run()

        # All blocks should be returned to the pool
        final_free = engine._model_runner._block_pool.num_free_blocks
        assert final_free == initial_free


# ---------------------------------------------------------------------------
# The pluggable seams: decode-strategy and batching registries, bulk admission
#
# Exercised without CUDA or a checkpoint -- the point is the dispatch and the
# autoregressive extension-point contract, not what the kernels compute.
# ---------------------------------------------------------------------------


def _stub_config(decoder_type="ctc_cuda"):
    return SimpleNamespace(
        decoder_type=decoder_type,
        device="cpu",
        dtype=None,
        use_cuda_graphs=False,
        use_ctc_cuda_graphs=False,
        _model_config=SimpleNamespace(vocab_size=32),
        ctc_decoder_config=None,
        wfst_decoder_config=None,
        fst_path=None,
    )


def _stub_model(capability):
    """Smallest object satisfying ``capability``'s declared surface.

    Built from :data:`oasr.models.interfaces.CAPABILITIES` so it cannot drift from
    the contract it is standing in for: add a required member to a spec and every
    stub grows it automatically.
    """
    from oasr.models.interfaces import CAPABILITIES

    root = SimpleNamespace()
    for path in CAPABILITIES[capability].requires:
        cur = root
        parts = path.split(".")
        for part in parts[:-1]:
            if not hasattr(cur, part):
                setattr(cur, part, SimpleNamespace())
            cur = getattr(cur, part)
        setattr(cur, parts[-1], lambda *a, **k: None)
    return root


def test_construction_refuses_a_device_of_another_architecture_before_loading(monkeypatch):
    """A process compiles its kernels for one architecture, the current device's.
    An engine on a device of another family would load its weights and then fail
    at the first kernel, so construction refuses it before the load."""
    import oasr.engine.engine as engine_mod
    import oasr.jit.core as jit_core
    from oasr.engine.config import EngineConfig

    def _no_load(*args, **kwargs):
        raise AssertionError("the checkpoint was loaded before the device was checked")

    caps = {0: (12, 0), 1: (9, 0)}
    monkeypatch.setattr(engine_mod, "load_pretrained", _no_load)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=None: caps[index])
    monkeypatch.setattr(jit_core, "_detect_cuda_arch", lambda: caps[0])
    monkeypatch.setattr(jit_core, "_arch_from_env", lambda: None)
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        engine_mod.ASREngine(EngineConfig(ckpt_dir="/nonexistent", device="cuda:1"))


# --------------------------------------------------------------------------- #
# Decode-strategy registry / dispatch
# --------------------------------------------------------------------------- #


def test_decode_registry_has_builtins():
    assert set(DECODE_REGISTRY) == {
        "ctc_cuda",
        "ctc_wfst",
        "ctc_aed_rescoring",
        "transducer",
        "aed",
        "llm",
        "paraformer",
    }


def test_build_ctc_strategies_by_decoder_type():
    detok = Detokenizer(None, None)
    model = _stub_model("ctc")
    gpu = build_decode_strategy("ctc", _stub_config("ctc_cuda"), detok, model)
    wfst = build_decode_strategy("ctc", _stub_config("ctc_wfst"), detok, model)
    assert type(gpu).__name__ == "CtcGpuDecodeStrategy"
    assert type(wfst).__name__ == "CtcWfstDecodeStrategy"
    assert gpu.consumes == "log_probs" and gpu.decode_type == "ctc"


@pytest.mark.parametrize("dt", ["transducer"])
def test_ar_strategies_resolve_and_consume_hidden(dt):
    s = build_decode_strategy(dt, _stub_config(), Detokenizer(None, None), _stub_model(dt))
    assert s.decode_type == dt
    assert s.consumes == "hidden"


def test_aed_is_incremental_and_needs_a_capable_model():
    """``aed`` is a real strategy now: it declares the incremental protocol
    and refuses models without the batched prefill/step decoder surface."""
    from oasr.engine.decode import get_decode_strategy_class

    cls = get_decode_strategy_class("aed", _stub_config())
    assert cls.__name__ == "AedDecodeStrategy"
    assert cls.consumes == "hidden" and cls.incremental is True
    with pytest.raises(ValueError, match="prefill"):
        build_decode_strategy("aed", _stub_config(), Detokenizer(None, None))


def test_llm_is_incremental_and_needs_a_capable_model():
    """``llm`` is a real strategy now: it declares the incremental protocol
    and refuses models without the speech-LLM prompt/decoder surface."""
    from oasr.engine.decode import get_decode_strategy_class

    cls = get_decode_strategy_class("llm", _stub_config())
    assert cls.__name__ == "LlmDecodeStrategy"
    assert cls.consumes == "hidden" and cls.incremental is True
    with pytest.raises(ValueError, match="prefill"):
        build_decode_strategy("llm", _stub_config(), Detokenizer(None, None))


def test_transducer_offline_and_streaming_implemented():
    # transducer is a full strategy: decode_offline + streaming sessions (both
    # tested in test_transducer.py).  finalize on a request with no session
    # yields an empty final transcript rather than raising.
    s = build_decode_strategy(
        "transducer", _stub_config(), Detokenizer(None, None), _stub_model("transducer")
    )
    assert type(s).__name__ == "TransducerDecodeStrategy"
    out = s.finalize(SimpleNamespace(request_id="never-decoded"))
    assert out.finished and out.tokens == [[]] and out.text == ""


def test_build_unknown_decode_type_raises():
    with pytest.raises(NotImplementedError, match="No decode strategy"):
        build_decode_strategy("paraformer-aed", _stub_config(), Detokenizer(None, None))


# --------------------------------------------------------------------------- #
# Detokenizer
# --------------------------------------------------------------------------- #


def test_detokenize_strips_specials_and_word_boundary(tmp_path):
    units = tmp_path / "units.txt"
    units.write_text("<blank> 0\n<unk> 1\n▁ABOUT 16\nS 17\n▁THE 18\n", encoding="utf-8")
    detok = Detokenizer(None, str(units))
    assert detok.detokenize([0, 1, 2]) == ""  # all special
    assert detok.detokenize([16, 17]) == "ABOUTS"  # 'S' is a sub-word continuation
    assert detok.detokenize([16, 18]) == "ABOUT THE"  # ▁ -> word boundary, leading strip


# --------------------------------------------------------------------------- #
# Batching + partition policy registries
# --------------------------------------------------------------------------- #


def test_batching_registries_and_builders():
    from oasr.engine.batching import build_batching_policy, build_partition_policy
    from oasr.engine.batching.base import _BATCHING, _PARTITION

    assert set(_BATCHING) == {"fcfs", "bucket", "sjf", "window"}
    assert set(_PARTITION) == {"count", "frames", "packing"}

    cfg = SimpleNamespace(
        schedule_policy="bucket",
        enable_sequence_packing=False,
        max_batch_frames=None,
    )
    assert type(build_batching_policy(cfg)).__name__ == "BucketPolicy"
    cfg.schedule_policy = "window"
    assert type(build_batching_policy(cfg)).__name__ == "WindowPolicy"
    assert type(build_partition_policy(cfg)).__name__ == "CountPartition"

    cfg.enable_sequence_packing = True
    assert type(build_partition_policy(cfg)).__name__ == "PackingPartition"
    cfg.enable_sequence_packing = False
    cfg.max_batch_frames = 8000
    assert type(build_partition_policy(cfg)).__name__ == "FramePartition"


def test_build_unknown_batching_policy_raises():
    from oasr.engine.batching import build_batching_policy

    cfg = SimpleNamespace(schedule_policy="round-robin")
    with pytest.raises(NotImplementedError, match="No batching policy"):
        build_batching_policy(cfg)


# --------------------------------------------------------------------------- #
# Bulk admission fault isolation
# --------------------------------------------------------------------------- #


class _FakeExecutor:
    """Minimal Executor surface for the admission path."""

    streaming = False

    def __init__(self):
        self.admitted = []
        self.requests = []
        #: Pretend work in flight, so admission sees a busy engine.
        self.busy = 0

    def admit(self, request):
        self.admitted.append(request.request_id)
        self.requests.append(request)

    def num_running(self):
        return self.busy

    def num_waiting(self):
        return 0


class _FakeStrategy:
    """A decode family with no task / language control.

    ``validate_options`` is the **real** base implementation rather than a stub:
    admission's job here is to route a family's rejection into that spec's
    result dict, and a stub that never rejects would test nothing.
    """

    from oasr.engine.decode.base import DecodeStrategy as _Base

    decode_type = "ctc"
    selective_options = ()
    #: No alignment either — so a spec asking for word timestamps is rejected by
    #: the same real code path, not by a stub.
    word_timing_modes = ()
    _clock = None
    _SELECTIVE_UNSET = _Base._SELECTIVE_UNSET
    validate_options = _Base.validate_options
    _require_word_timings = _Base._require_word_timings


class _FakeOutputProcessor:
    """Just the ``strategy`` property admission reads."""

    strategy = _FakeStrategy()


def _admission_engine(*, overlap=False):
    """An ``ASREngine`` with only the attributes the admission path touches.

    ``ASREngine.__init__`` loads a checkpoint, which these tests deliberately
    avoid: bulk admission is pure request-construction + validation.
    """
    import threading

    from oasr.engine.admission_prep import AdmissionPrep
    from oasr.engine.engine import ASREngine
    from oasr.engine.input_processor import InputProcessor
    from oasr.features import FeatureConfig

    eng = ASREngine.__new__(ASREngine)
    eng._lock = threading.RLock()
    eng._config = SimpleNamespace(
        service_mode="offline",
        # Admission resolves/validates the request rate against this.
        feature_config=FeatureConfig(sample_rate=16000),
    )
    eng._executor = _FakeExecutor()
    eng._output_processor = _FakeOutputProcessor()
    eng._overlap_admit = overlap
    eng._longform = None
    eng._input_processor = InputProcessor.__new__(InputProcessor)
    eng._input_processor._feature_config = eng._config.feature_config
    eng._input_processor.check_audio_duration = lambda audio: None
    # Not started: these tests read what was queued for the prep thread.
    eng._prep = AdmissionPrep(eng._input_processor.prepare_offline) if overlap else None
    return eng


def test_bulk_admission_isolates_a_bad_spec():
    """One malformed spec must not fail its batch-mates.

    Regression: the dispatcher coalesces up to ``admit_threshold`` envelopes into
    one ``add_requests_batch`` call, so a batch-wide raise turned one client's
    out-of-range ``top_p`` into an INTERNAL error for dozens of unrelated
    requests.
    """
    eng = _admission_engine()
    specs = [
        {"request_id": "good-1", "streaming": False},
        {"request_id": "bad", "streaming": False, "decoding": {"top_p": 1.5}},
        {"request_id": "good-2", "streaming": False},
    ]
    results = eng.add_requests_batch_checked(specs)

    assert [r["request_id"] for r in results] == ["good-1", "bad", "good-2"]
    assert "error" not in results[0] and "error" not in results[2]
    assert "top_p" in results[1]["error"]
    # The rejected spec never reached the executor; the others did.
    assert eng._executor.admitted == ["good-1", "good-2"]


def test_bulk_admission_reports_mode_mismatch_per_spec():
    eng = _admission_engine()
    results = eng.add_requests_batch_checked(
        [{"request_id": "a", "streaming": False}, {"request_id": "b", "streaming": True}]
    )
    assert "error" not in results[0]
    assert "service_mode" in results[1]["error"]
    assert eng._executor.admitted == ["a"]


def test_overlap_admission_isolates_a_bad_spec():
    eng = _admission_engine(overlap=True)
    results = eng.add_requests_batch_checked(
        [
            {"request_id": "a", "streaming": False},
            {"request_id": "bad", "streaming": False, "decoding": {"temperature": 1e-30}},
        ]
    )
    assert "error" not in results[0]
    assert "temperature" in results[1]["error"]
    # Only the valid request was queued for prep and counted as in-flight.
    assert eng._prep.in_flight == 1
    assert eng._prep._todo.qsize() == 1


@pytest.mark.parametrize("overlap", [False, True], ids=["direct", "overlap"])
def test_bulk_admission_clamps_a_negative_priority(overlap):
    """The dispatcher hands the wire's ``priority`` (an unchecked ``i32``) to this
    entry point.  Lower is sooner, so a negative value put that client's requests
    ahead of every other client's; it now lands in the default class."""
    eng = _admission_engine(overlap=overlap)
    specs = [
        {"request_id": "a", "streaming": False, "priority": -(2**31)},
        {"request_id": "b", "streaming": False, "priority": 4},
    ]
    results = eng.add_requests_batch_checked(specs)
    assert all("error" not in r for r in results)
    admitted = _queued_requests(eng._prep) if overlap else eng._executor.requests
    assert [r.priority for r in admitted] == [0, 4]


def test_add_requests_batch_still_raises_for_python_callers():
    eng = _admission_engine()
    with pytest.raises(ValueError, match="top_p"):
        eng.add_requests_batch(
            [{"request_id": "bad", "streaming": False, "decoding": {"top_p": 2.0}}]
        )
    # And returns plain ids on the happy path.
    assert eng.add_requests_batch([{"request_id": "ok", "streaming": False}]) == ["ok"]


# --------------------------------------------------------------------------- #
# Sample-rate admission
# --------------------------------------------------------------------------- #


def test_admission_defaults_the_sample_rate_to_the_models():
    """An omitted rate means the model's, not a hardcoded 16 kHz.

    ``Request.sample_rate`` used to default to 16000 independently of the
    checkpoint, which is only harmless because every in-tree checkpoint happens
    to run at 16 kHz.
    """
    import torch

    eng = _admission_engine()
    object.__setattr__(eng._config.feature_config, "sample_rate", 8000)
    eng.add_request(torch.zeros(800), request_id="r", streaming=False)
    assert eng._executor.admitted == ["r"]
    assert eng._resolve_sample_rate(None) == 8000


def test_admission_rejects_a_mismatched_sample_rate():
    """The engine does not resample, so a mismatch must fail, not transcribe.

    This is the only silent wrong-answer path a default configuration had: the
    rate rode all the way to ``Request.sample_rate`` and was then used for
    nothing, while features came out of a filterbank built for another rate.
    """
    import torch

    eng = _admission_engine()
    with pytest.raises(ValueError, match="8000 Hz.*requires 16000 Hz"):
        eng.add_request(torch.zeros(8000), request_id="r", sample_rate=8000, streaming=False)
    assert eng._executor.admitted == []


def test_bulk_admission_isolates_a_mismatched_sample_rate():
    """Per-spec, like every other admission rejection — one client's 44.1 kHz
    upload must not fail the coalesced batch it landed in."""
    import torch

    eng = _admission_engine()
    results = eng.add_requests_batch_checked(
        [
            {"request_id": "ok", "audio": torch.zeros(160), "streaming": False},
            {
                "request_id": "bad",
                "audio": torch.zeros(441),
                "sample_rate": 44100,
                "streaming": False,
            },
        ]
    )
    assert "error" not in results[0]
    assert "44100 Hz" in results[1]["error"]
    assert eng._executor.admitted == ["ok"]


def test_an_engine_fault_at_admission_is_reported_as_the_engines():
    """A request the engine failed to admit is not a bad request.

    Every admission exception used to come back as a plain rejection, which the
    serving front-ends turn into 400 / INVALID_ARGUMENT: a client does not retry
    a request it is told it got wrong, and a CUDA fault at admission was filed
    under client errors, where no alert looks for one.
    """
    import torch

    class _FaultingExecutor(_FakeExecutor):
        def admit(self, request):
            raise RuntimeError("CUDA error: an illegal memory access was encountered")

    eng = _admission_engine()
    eng._executor = _FaultingExecutor()
    results = eng.add_requests_batch_checked(
        [
            {"request_id": "fault", "audio": torch.zeros(160), "streaming": False},
            {"request_id": "bad", "streaming": False, "decoding": {"top_p": 1.5}},
        ]
    )
    assert results[0].get("kind") == "internal"
    assert "illegal memory access" in results[0]["error"]
    assert "kind" not in results[1], "a bad option is the request's fault"
    with pytest.raises(RuntimeError, match="illegal memory access"):
        eng.add_requests_batch([{"request_id": "again", "streaming": False}])


def test_overlap_admission_rejects_on_the_callers_thread():
    """Under ``overlap_admit`` the same check inside ``prepare_offline`` runs on
    the prep thread, where a raise is only logged and the client waits forever
    for an output that never comes."""
    import torch

    eng = _admission_engine(overlap=True)
    with pytest.raises(ValueError, match="requires 16000 Hz"):
        eng.add_request(torch.zeros(8000), request_id="r", sample_rate=8000, streaming=False)
    assert eng._prep.in_flight == 0
    assert eng._prep._todo.qsize() == 0


# --------------------------------------------------------------------------- #
# Long-form and VAD fan-out on every admission path
# --------------------------------------------------------------------------- #


class _AbortingExecutor(_FakeExecutor):
    """Admits ``fail_at`` windows, then refuses; records what was aborted."""

    def __init__(self, fail_at=None):
        super().__init__()
        self.fail_at = fail_at
        self.aborted = []

    def admit(self, request):
        if self.fail_at is not None and len(self.admitted) == self.fail_at:
            raise RuntimeError("executor refused")
        super().admit(request)

    def abort(self, request_id):
        self.aborted.append(request_id)


def _grid(window):
    """A stand-in ``long_form`` splitter: touching pieces of ``window`` samples.

    Where the real one cuts (in pauses) is ``OfflineVadSegmenter.pieces``'s to
    test; these tests are about what the fan-out does with the pieces.
    """
    return SimpleNamespace(
        pieces=lambda wave: [
            (s, min(s + window, int(wave.numel()))) for s in range(0, int(wave.numel()), window)
        ]
    )


def _fan_out_engine(*, overlap=False, window_s=1.0, spans=None, pieces=None):
    """:func:`_admission_engine` with a long-form tracker and splitter, and
    optionally a VAD splitter that returns ``spans``."""
    from oasr.engine.longform import LongFormTracker

    eng = _admission_engine(overlap=overlap)
    eng._executor = _AbortingExecutor()
    eng._longform = LongFormTracker()
    eng._longform_window_samples = int(16000 * window_s)
    eng._longform_splitter = (
        _grid(eng._longform_window_samples)
        if pieces is None
        else SimpleNamespace(pieces=lambda wave: pieces)
    )
    eng._vad_splitter = None
    if spans is not None:
        from oasr.engine.admission_prep import AdmissionPrep

        eng._vad_splitter = SimpleNamespace(spans_many=lambda waves: [spans for _ in waves])
        # Not started: ``_classify`` runs its pass in the test's thread.
        eng._vad_worker = AdmissionPrep.batched(eng._vad_prepare, max_batch=8, name="test-vad")
    eng._vad_resplit_samples = 0
    eng._metrics = SimpleNamespace(incr=lambda *a: None, observe_stage=lambda *a: None)
    return eng


def _queued_requests(prep):
    """The requests queued for a prep thread, in order."""
    reqs = []
    while not prep._todo.empty():
        reqs.extend(prep._todo.get_nowait())
    return reqs


def _queued(eng):
    """The ids queued for the prep thread, in order."""
    return [req.request_id for req in _queued_requests(eng._prep)]


def _classify(eng):
    """One pass of the VAD thread, run here, then the step's fan-out of what it found.

    An idle engine classified at admission, so the thread may have nothing queued.
    """
    worker = eng._vad_worker
    if not worker._todo.empty():
        worker._run_batch(worker._next_batch())
    with eng._lock:
        return eng._drain_vad()


@pytest.mark.parametrize("overlap", [False, True], ids=["admit", "overlap_admit"])
def test_bulk_admission_fans_out_long_audio(overlap):
    """The serving dispatcher's entry point splits over-window audio too.

    Regression: only ``add_request`` reached the fan-out, and the dispatcher
    admits through ``add_requests_batch_checked``, so ``oasr-server --long-form``
    decoded nothing past one window: Whisper refused every request over 30 s.
    """
    eng = _fan_out_engine(overlap=overlap)
    results = eng.add_requests_batch_checked(
        [
            {"request_id": "long", "audio": torch.zeros(40000), "streaming": False},
            {"request_id": "short", "audio": torch.zeros(8000), "streaming": False},
        ]
    )
    assert results == [{"request_id": "long"}, {"request_id": "short"}]
    children = [eng._longform.child_id("long", i) for i in range(3)]
    admitted = _queued(eng) if overlap else eng._executor.admitted
    assert admitted == children + ["short"]
    assert all(eng._longform.owns(c) for c in children)
    if overlap:
        assert eng._prep.in_flight == 4


@pytest.mark.parametrize("overlap", [False, True], ids=["admit", "overlap_admit"])
def test_bulk_admission_segments_at_the_vad_spans(overlap):
    """Same for ``--vad-mode segment``, which reuses the fan-out."""
    eng = _fan_out_engine(overlap=overlap, spans=[(0, 8000), (24000, 40000)])
    results = eng.add_requests_batch_checked(
        [{"request_id": "file", "audio": torch.zeros(48000), "streaming": False}]
    )
    assert results == [{"request_id": "file"}]
    # Held by the detector's thread until a step fans it out.
    assert eng._executor.admitted == [] and eng._num_admit_inflight() == 1
    assert _classify(eng) == []
    admitted = _queued(eng) if overlap else eng._executor.admitted
    assert admitted == [eng._longform.child_id("file", i) for i in range(2)]


@pytest.mark.parametrize(
    "pieces,spans,expected",
    [
        # ``long_form`` pieces cut in short pauses: each ends where the next starts.
        (None, None, [(0, 16000), (16000, 32000), (32000, 40000)]),
        # One cut in a long pause, whose middle is left out.
        ([(0, 14000), (18000, 32000), (32000, 40000)], None, None),
        # VAD spans, cut in silence: a gap between them.
        (None, [(0, 8000), (24000, 40000)], [(0, 8000), (24000, 40000)]),
    ],
    ids=["touching", "long_pause", "vad_gap"],
)
def test_the_fan_out_registers_where_each_window_ends(pieces, spans, expected):
    """The merge drops a repeat only where windows share audio, so it is told
    where each one ends -- from sample counts, so windows that only touch
    compare equal rather than overlapping by a rounding error."""
    expected = expected or pieces
    eng = _fan_out_engine(spans=spans, pieces=pieces)
    eng.add_requests_batch_checked(
        [{"request_id": "long", "audio": torch.zeros(40000), "streaming": False}]
    )
    if spans is not None:
        _classify(eng)
    entry = eng._longform._pending["long"]
    assert entry.window_starts_s == [s / 16000 for s, _ in expected]
    assert entry.window_ends_s == [e / 16000 for _, e in expected]


def test_one_admission_batch_is_one_detector_call():
    """Offline ``segment`` mode classifies a whole admission batch at once.

    Regression (review F11): the detector ran once per request on the admitting
    thread -- the server's dispatcher, under the engine lock for a batch -- at
    batch 1, which capped the fast models at about 1,300 RTFx.
    """
    eng = _fan_out_engine(spans=[(0, 8000), (24000, 40000)])
    eng._executor.busy = 1  # a busy engine: the detector's thread takes them
    calls = []
    eng._vad_splitter = SimpleNamespace(
        spans_many=lambda waves: calls.append(len(waves)) or [[(0, 8000)] for _ in waves]
    )
    results = eng.add_requests_batch_checked(
        [{"request_id": f"r{i}", "audio": torch.zeros(40000), "streaming": False} for i in range(3)]
    )
    assert [r["request_id"] for r in results] == ["r0", "r1", "r2"]
    assert calls == [] and eng._vad_worker.in_flight == 3, "held, not yet classified"
    _classify(eng)
    assert calls == [3]
    assert eng._executor.admitted == [eng._longform.child_id(f"r{i}", 0) for i in range(3)]
    assert eng._num_admit_inflight() == 0


def test_an_idle_engine_classifies_on_the_admitting_thread():
    """With nothing else to step, the hand-off to the detector's thread is pure
    latency: the dispatcher polls an engine with no work every 2 ms.  The
    request is still held until a step fans it out, as from the thread."""
    eng = _fan_out_engine(spans=[(0, 8000)])
    calls = []
    eng._vad_splitter = SimpleNamespace(
        spans_many=lambda waves: calls.append(len(waves)) or [[(0, 8000)] for _ in waves]
    )
    eng.add_requests_batch_checked(
        [{"request_id": f"r{i}", "audio": torch.zeros(40000), "streaming": False} for i in (0, 1)]
    )
    assert calls == [2], "classified at admission, as one call"
    assert eng._vad_worker._todo.empty() and eng._num_admit_inflight() == 2
    with eng._lock:
        assert eng._drain_vad() == []
    assert eng._executor.admitted == [eng._longform.child_id(f"r{i}", 0) for i in (0, 1)]
    eng._executor.busy = 1  # now busy: the next one goes to the thread
    eng.add_request(torch.zeros(40000), request_id="r2", streaming=False)
    assert calls == [2] and eng._vad_worker.in_flight == 1


def test_an_abort_reaches_a_request_the_detector_holds():
    """Withdrawn from the VAD thread, so it is neither classified nor decoded."""
    eng = _fan_out_engine(spans=[(0, 8000)])
    eng._executor.busy = 1
    eng.add_request(torch.zeros(40000), request_id="gone", streaming=False)
    eng.add_request(torch.zeros(40000), request_id="kept", streaming=False)
    assert eng._num_admit_inflight() == 2
    eng.abort_request("gone")
    assert eng._num_admit_inflight() == 1
    _classify(eng)
    assert eng._executor.admitted == [eng._longform.child_id("kept", 0)]


def test_a_detector_failure_is_answered_with_an_error():
    """The caller already holds the id, so the failure comes back as an output."""
    eng = _fan_out_engine(spans=[(0, 8000)])

    def broken(waves):
        raise RuntimeError("detector down")

    eng._vad_splitter = SimpleNamespace(spans_many=broken)
    eng._executor = _PreppedExecutor()
    eng._executor.busy = 1
    eng.add_request(torch.zeros(40000), request_id="file", streaming=False)
    outs = _classify(eng)
    assert [(o.request_id, o.finish_reason, o.error_stage) for o in outs] == [
        ("file", "error", "vad")
    ]
    assert eng._num_admit_inflight() == 0 and not eng._longform


def test_a_rejected_long_request_registers_no_windows():
    """Options are validated before the fan-out, not by each window.

    Regression: the windows were registered first and then each rejected, so the
    caller got its error and the tracker kept a parent that could never finish.
    """
    eng = _fan_out_engine()
    with pytest.raises(ValueError, match="top_p"):
        eng.add_request(torch.zeros(40000), streaming=False, decoding={"top_p": 1.5})
    results = eng.add_requests_batch_checked(
        [
            {
                "request_id": "bad",
                "audio": torch.zeros(40000),
                "streaming": False,
                "decoding": {"top_p": 1.5},
            }
        ]
    )
    assert "top_p" in results[0]["error"]
    assert not eng._longform
    assert eng._executor.admitted == []


def test_a_window_the_executor_refuses_aborts_its_siblings():
    eng = _fan_out_engine()
    eng._executor.fail_at = 1
    results = eng.add_requests_batch_checked(
        [{"request_id": "long", "audio": torch.zeros(40000), "streaming": False}]
    )
    assert "executor refused" in results[0]["error"]
    assert not eng._longform
    assert eng._executor.aborted == [eng._longform.child_id("long", i) for i in range(3)]


# --------------------------------------------------------------------------- #
# Overlapped admission: failures, aborts and the audio count (audit L8)
# --------------------------------------------------------------------------- #


class _PreppedExecutor(_AbortingExecutor):
    """Finishes every request admitted to it on the next step.

    ``reject_prep`` is the real executor's, so the error output under test is the
    one a served engine returns.
    """

    def __init__(self):
        super().__init__()
        self.prepared = []
        self._ready = []

    def admit(self, request):  # pragma: no cover - overlap admits through admit_prepared
        raise AssertionError("an overlapped admission must not prepare a request twice")

    def admit_prepared(self, request):
        self.prepared.append(request.request_id)
        self._ready.append(request)

    def reject_prep(self, request, exc, **kw):
        from oasr.engine.executor.offline import OfflineExecutor

        return OfflineExecutor.reject_prep(self, request, exc, **kw)

    def _reject(self, request, reason, stage="unknown"):
        from oasr.engine.executor.offline import OfflineExecutor

        return OfflineExecutor._reject(self, request, reason, stage)

    def abort(self, request_id):
        super().abort(request_id)
        self._ready = [r for r in self._ready if r.request_id != request_id]

    def step(self):
        from oasr.engine.request import RequestOutput

        done, self._ready = self._ready, []
        return [
            RequestOutput(request_id=r.request_id, text="ok", tokens=[[1]], finished=True)
            for r in done
        ]

    def num_waiting(self):
        return 0

    def has_pending(self):
        return bool(self._ready)


def _overlap_engine(prepare, *, window_s=None):
    """An overlapped-admission engine whose prep thread runs ``prepare``.

    ``window_s`` adds a long-form splitter, so a request fans out into windows.
    """
    from oasr.engine.admission_prep import AdmissionPrep
    from oasr.engine.longform import LongFormTracker
    from oasr.engine.metrics import EngineMetrics

    eng = _admission_engine(overlap=True)
    eng._executor = _PreppedExecutor()
    eng._metrics = EngineMetrics()
    eng._input_processor = SimpleNamespace(
        check_audio_duration=lambda audio: None, wants_pinned_trim=False
    )
    eng._prep = AdmissionPrep(prepare)
    if window_s is not None:
        eng._longform = LongFormTracker()
        eng._longform_window_samples = int(16000 * window_s)
        eng._longform_splitter = _grid(eng._longform_window_samples)
        eng._vad_splitter = None
        eng._vad_resplit_samples = 0
    eng._prep.start()
    return eng


def _wait_prepared(eng, n, timeout=5.0):
    """Block until the prep thread has finished with ``n`` requests."""
    import time

    deadline = time.monotonic() + timeout
    while eng._prep._done.qsize() < n:
        assert time.monotonic() < deadline, "the prep thread did not finish"
        time.sleep(0.001)


def _drain(eng, max_steps=50):
    """``eng.run()``, bounded: a request the engine never lets go fails the test.

    ``run()`` loops until nothing is waiting, so the regressions these tests pin
    (a count that is never released) would hang it rather than fail.
    """
    import time

    outs = []
    for _ in range(max_steps):
        outs += [o for o in eng.step() if o.finished]
        if not eng._executor.has_pending() and eng._prep.in_flight == 0:
            return outs
        time.sleep(0.01)  # the prep thread may still be preparing
    raise AssertionError(f"still waiting after {max_steps} steps: {eng._prep.in_flight} in prep")


def _refuse(names):
    """A ``prepare`` that raises for the request ids in ``names``."""

    def prepare(req):
        if req.request_id in names:
            raise TypeError(f"cannot read the audio of {req.request_id}")

    return prepare


def test_overlapped_admission_answers_a_failed_prep_with_an_error():
    """The caller already holds the id, so the failure has to come back as an output.

    Regression: the prep thread logged the exception and dropped the request,
    so the client waited for its timeout. The request now counts as waiting
    until a step has delivered its error, or the dispatcher could stop stepping
    an engine with an answer still to give.
    """
    eng = _overlap_engine(_refuse({"bad"}))
    try:
        eng.add_request(torch.zeros(160), request_id="bad", streaming=False)
        eng.add_request(torch.zeros(160), request_id="good", streaming=False)
        _wait_prepared(eng, 2)
        assert eng.num_waiting == 2
        outs = {o.request_id: o for o in eng.step()}
    finally:
        eng._prep.stop()
    assert outs["bad"].finished and outs["bad"].finish_reason == "error"
    assert outs["bad"].error_stage == "offline_prep"
    assert outs["good"].finish_reason is None and outs["good"].text == "ok"
    assert eng._executor.prepared == ["good"]
    assert eng._prep.in_flight == 0


def test_a_window_whose_prep_fails_fails_its_file():
    """A window's error output is stitched into its parent, like a forward failure."""
    refused = set()
    eng = _overlap_engine(_refuse(refused), window_s=1.0)
    refused.add(eng._longform.child_id("long", 1))
    try:
        eng.add_request(torch.zeros(40000), request_id="long", streaming=False)
        _wait_prepared(eng, 3)
        outs = eng.step()
    finally:
        eng._prep.stop()
    assert [(o.request_id, o.finish_reason, o.error_stage) for o in outs] == [
        ("long", "error", "offline_prep")
    ]


@pytest.mark.parametrize("stage", ["queued", "prepared"])
def test_an_abort_during_overlapped_admission_is_not_decoded(stage):
    """An abort reaches a request the scheduler has not seen yet.

    Regression: only the scheduler was searched, so a request still queued for
    prep, or prepared and waiting for the next step, was admitted afterwards
    and decoded for a client that had gone.
    """
    eng = _overlap_engine(lambda req: None)
    if stage == "queued":
        eng._prep.stop()  # nothing prepares it, so it stays queued
    try:
        eng.add_request(torch.zeros(160), request_id="gone", streaming=False)
        eng.add_request(torch.zeros(160), request_id="kept", streaming=False)
        if stage == "prepared":
            _wait_prepared(eng, 2)
        eng.abort_request("gone")
        if stage == "queued":
            eng._prep.start()
            _wait_prepared(eng, 1)
        outs = _drain(eng)
    finally:
        eng._prep.stop()
    assert [o.request_id for o in outs] == ["kept"]
    assert eng._executor.prepared == ["kept"]
    assert eng._prep.in_flight == 0


def test_aborting_a_long_file_withdraws_its_windows_from_prep():
    """The windows were queued for prep, not admitted; the abort has to find them there.

    On the old path each window was decoded anyway and, its parent gone, came
    back under a child id the client never saw.
    """
    eng = _overlap_engine(lambda req: None, window_s=1.0)
    try:
        eng.add_request(torch.zeros(40000), request_id="long", streaming=False)
        _wait_prepared(eng, 3)
        eng.abort_request("long")
        outs = _drain(eng)
    finally:
        eng._prep.stop()
    assert outs == []
    assert eng._executor.prepared == []
    assert eng._prep.in_flight == 0


def test_an_abort_spares_a_later_request_reusing_the_id():
    """Withdrawal is by request, not by id: nothing makes ids unique."""
    import threading

    entered, gate = threading.Event(), threading.Event()

    def prepare(req):
        entered.set()
        gate.wait(5.0)

    eng = _overlap_engine(prepare)
    try:
        eng.add_request(torch.zeros(160), request_id="r", streaming=False)
        assert entered.wait(5.0)  # the first one is being prepared
        eng.abort_request("r")
        eng.add_request(torch.zeros(160), request_id="r", streaming=False)
        gate.set()
        _wait_prepared(eng, 2)
        outs = _drain(eng)
    finally:
        eng._prep.stop()
    assert [o.request_id for o in outs] == ["r"]
    assert eng._executor.prepared == ["r"]


def test_an_overlapped_admission_counts_its_audio():
    """The drain admits through the executor, which is where the audio is counted.

    Regression: it went straight into the scheduler, so
    ``oasr_engine_audio_seconds_total`` stayed at zero under ``--overlap-admit``.
    """
    from oasr.engine import metrics as m
    from oasr.engine.executor.offline import OfflineExecutor

    added = []
    ex = OfflineExecutor.__new__(OfflineExecutor)
    ex._metrics = m.EngineMetrics()
    ex._scheduler = SimpleNamespace(add_request=added.append)
    req = SimpleNamespace(audio=torch.zeros(24000), sample_rate=16000)
    ex.admit_prepared(req)
    assert added == [req]
    assert ex._metrics.snapshot()["counters"][m.AUDIO_SECONDS] == 1.5


@pytest.fixture(scope="class", params=[False, True], ids=["direct", "overlap_admit"])
def admission_engine(request, device, ckpt_dir):
    """A real offline engine, with and without ``overlap_admit``, one at a time."""
    from helpers import make_engine

    eng = make_engine(ckpt_dir, device=str(device), overlap_admit=request.param)
    yield eng, request.param
    eng.shutdown()


class TestOverlappedAdmissionOnARealEngine:
    """What a caller sees must not depend on ``overlap_admit`` (audit L8).

    Public API only, so the same tests run unchanged against the old code.
    """

    def test_audio_that_cannot_be_read_is_reported(self, admission_engine):
        """Direct admission raises to the caller. Overlapped admission has already
        returned the id, so it answers with an error output."""
        import numpy as np

        eng, overlap = admission_engine
        try:
            eng.add_request(np.array(["not", "audio"]), request_id="bad", streaming=False)
        except TypeError:
            assert not overlap, "overlapped admission defers the read to its prep thread"
            return
        outs = eng.run()
        assert [(o.request_id, o.finish_reason, o.error_stage) for o in outs] == [
            ("bad", "error", "offline_prep")
        ]

    def test_an_aborted_request_is_not_decoded(self, admission_engine, wav_dir):
        eng, _ = admission_engine
        first, second = waveforms(wav_dir, 2)
        eng.add_request(first, request_id="gone", streaming=False)
        eng.abort_request("gone")
        eng.add_request(second, request_id="kept", streaming=False)
        outs = eng.run()
        assert [o.request_id for o in outs] == ["kept"]
        assert outs[0].text

    def test_the_audio_is_counted(self, admission_engine, wav_dir):
        from oasr.engine import metrics as m

        eng, _ = admission_engine
        waves = waveforms(wav_dir, 4)

        def counted():
            return eng.metrics_snapshot()["counters"].get(m.AUDIO_SECONDS, 0.0)

        before = counted()
        for i, w in enumerate(waves):
            eng.add_request(w, request_id=f"count-{i}", streaming=False)
        assert len(eng.run()) == len(waves)
        expected = sum(int(w.numel()) for w in waves) / 16000.0
        assert counted() - before == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Results the search could not complete (audit #13)
# ---------------------------------------------------------------------------


def test_step_counts_and_logs_results_the_search_could_not_complete(caplog):
    """A WFST lane that hit a capacity limit was returned as if it were complete.

    It is still returned — it is the best the decoder found — but the engine now
    counts every *finished* one and logs it.  Partials are not counted: a stream
    reports its overflow on every partial after it, so counting them would count
    one result once per tick.
    """
    import logging
    import threading

    from oasr.engine import metrics as m
    from oasr.engine.engine import ASREngine
    from oasr.engine.request import RequestOutput

    outs = [
        RequestOutput(request_id="clean", text="a", tokens=[[1]], finished=True),
        RequestOutput(
            request_id="short", text="a", tokens=[[1]], finished=True, search_overflow=16
        ),
        RequestOutput(
            request_id="partial", text="a", tokens=[[1]], finished=False, search_overflow=4
        ),
    ]
    eng = ASREngine.__new__(ASREngine)
    eng._lock = threading.RLock()
    eng._overlap_admit = False
    eng._longform = None
    eng._executor = SimpleNamespace(step=lambda: list(outs))
    eng._metrics = m.EngineMetrics()
    eng._input_processor = SimpleNamespace(wants_pinned_trim=False)  # no pinned audio

    with caplog.at_level(logging.WARNING, logger="oasr.engine.engine"):
        assert eng.step() == outs
    assert eng._metrics.snapshot()["counters"][m.SEARCH_OVERFLOW] == 1.0
    logged = [r.getMessage() for r in caplog.records if "overflowed" in r.getMessage()]
    assert len(logged) == 1 and "short" in logged[0]


def test_long_form_keeps_a_window_that_overflowed():
    """A stitched transcript is only as complete as its worst window."""
    from oasr.engine.longform import LongFormTracker
    from oasr.engine.request import RequestOutput

    tracker = LongFormTracker()
    tracker.register("file", ["file#0", "file#1"], [0.0, 30.0], [30.0, 60.0])
    parent = tracker.absorb(
        [
            RequestOutput(request_id="file#0", text="a b", tokens=[[1, 2]], finished=True),
            RequestOutput(
                request_id="file#1",
                text="c",
                tokens=[[3]],
                finished=True,
                search_overflow=16,
            ),
        ]
    )
    assert [p.request_id for p in parent] == ["file"]
    assert parent[0].search_overflow == 16

    tracker.register("clean", ["clean#0"], [0.0], [30.0])
    (out,) = tracker.absorb(
        [RequestOutput(request_id="clean#0", text="a", tokens=[[1]], finished=True)]
    )
    assert out.search_overflow is None


# ---------------------------------------------------------------------------
# Construction must fail, not degrade
# ---------------------------------------------------------------------------


class TestConstructionFailsRatherThanDegrades:
    """Two failures used to be logged and survived, and both produced a server
    that reported ready and then answered every request wrongly."""

    def test_a_tokenizer_that_cannot_be_built_stops_construction(self, tmp_path):
        """It used to fall back to joining the token ids: ``"12 7 301"`` as the transcript."""
        from oasr.engine.config import EngineConfig
        from oasr.engine.engine import ASREngine

        loaded = SimpleNamespace(
            feature_spec=None,
            tokenizer_spec=TokenizerSpec(
                kind="symbol_table", files={"table": str(tmp_path / "gone")}
            ),
        )
        with pytest.raises(
            RuntimeError, match="cannot build the checkpoint's 'symbol_table' tokenizer"
        ):
            ASREngine._apply_checkpoint_specs(EngineConfig(ckpt_dir=str(tmp_path)), loaded)

    def test_a_checkpoint_without_a_tokenizer_spec_is_still_served(self, tmp_path):
        from oasr.engine.config import EngineConfig
        from oasr.engine.engine import ASREngine

        loaded = SimpleNamespace(feature_spec=None, tokenizer_spec=None)
        assert (
            ASREngine._apply_checkpoint_specs(EngineConfig(ckpt_dir=str(tmp_path)), loaded) is None
        )

    def test_a_warm_up_that_failed_on_a_kernel_build_is_fatal(self):
        """It used to be "Offline prewarm failed (first request will be slow)"."""
        from oasr.engine.engine import ASREngine
        from oasr.jit.errors import JitBuildError

        failure = JitBuildError("module 'norm' failed to build earlier in this process")
        with pytest.raises(JitBuildError, match="failed to build, so the engine cannot serve it"):
            ASREngine._raise_if_kernel_build_failed(failure)

    def test_any_other_warm_up_failure_is_still_survived(self):
        from oasr.engine.engine import ASREngine

        assert ASREngine._raise_if_kernel_build_failed(RuntimeError("CUDA out of memory")) is None


class TestANamedSentencePieceModel:
    """``EngineConfig.sentencepiece_model`` turns ids into text.

    Nothing read it, and setting it still turned the checkpoint's own tokenizer
    off: the transcript was the ids themselves, ``"59 53 13 291"``.
    """

    @pytest.fixture(scope="class")
    def files(self, tmp_path_factory):
        """A model laid out as icefall trains one, another one, and two tables of its pieces:
        ``tokens.txt`` numbered like the model (icefall), ``units.txt`` on its own (WeNet)."""
        spm = pytest.importorskip("sentencepiece")
        d = tmp_path_factory.mktemp("spm")

        def train(name, lines, size):
            (d / f"{name}.txt").write_text(lines * 20)
            spm.SentencePieceTrainer.Train(
                input=str(d / f"{name}.txt"),
                model_prefix=str(d / name),
                vocab_size=size,
                user_defined_symbols=["<blk>", "<sos/eos>"],
                unk_id=2,
                bos_id=-1,
                eos_id=-1,
            )
            return str(d / f"{name}.model")

        model = train("bpe", "hello world\nhello there\nworld peace\n", 16)
        sp = spm.SentencePieceProcessor()
        sp.Load(model)
        pieces = [sp.IdToPiece(i) for i in range(sp.GetPieceSize())]
        tokens, units = d / "tokens.txt", d / "units.txt"
        tokens.write_text("".join(f"{p} {i}\n" for i, p in enumerate(pieces + ["#0", "#1"])))
        wenet = ["<blank>", "<unk>", "<sos/eos>", *sorted(pieces[3:])]
        units.write_text("".join(f"{p} {i}\n" for i, p in enumerate(wenet)))
        words = sp.EncodeAsPieces("hello world")
        return SimpleNamespace(
            model=model,
            other=train("other", "abc cab\nbca abc\n", 8),
            tokens=str(tokens),
            units=str(units),
            ids=[pieces.index(p) for p in words],
            unit_ids=[wenet.index(p) for p in words],
        )

    @staticmethod
    def _detok(spec=None, **config):
        """What an engine with this configuration renders this checkpoint's ids with."""
        from oasr.engine.config import EngineConfig
        from oasr.engine.engine import ASREngine

        cfg = EngineConfig(**config)
        loaded = SimpleNamespace(feature_spec=None, tokenizer_spec=spec)
        tokenizer = ASREngine._apply_checkpoint_specs(cfg, loaded)
        return Detokenizer(cfg.sentencepiece_model, cfg.unit_table, tokenizer=tokenizer)

    def test_it_decodes_a_checkpoint_without_a_tokenizer(self, files):
        assert self._detok().detokenize(files.ids) != "hello world"  # the ids themselves
        detok = self._detok(sentencepiece_model=files.model)
        assert detok.detokenize(files.ids) == "hello world"

    def test_it_replaces_the_checkpoints_own_and_says_so(self, files, caplog):
        own = TokenizerSpec(kind="sentencepiece", files={"model": files.other})
        assert self._detok(own).detokenize(files.ids) != "hello world"
        detok = self._detok(own, sentencepiece_model=files.model)
        assert detok.detokenize(files.ids) == "hello world"
        (warning,) = [r.getMessage() for r in caplog.records]
        assert files.model in warning and files.other in warning and "wins" in warning

    def test_naming_the_checkpoints_own_file_is_no_override(self, files, caplog):
        own = TokenizerSpec(kind="sentencepiece", files={"model": files.model})
        detok = self._detok(own, sentencepiece_model=files.model)
        assert detok.detokenize(files.ids) == "hello world"
        assert not caplog.records

    def test_it_strips_the_ids_the_checkpoint_declares(self, files):
        options = {"special_ids": [0, files.ids[-1]]}
        spec = TokenizerSpec(kind="sentencepiece", files={"model": files.other}, options=options)
        detok = self._detok(spec, sentencepiece_model=files.model)
        assert detok.detokenize([0, *files.ids]) == "hello worl"

    @pytest.mark.parametrize("named", [False, True])
    def test_it_serves_beside_a_table_numbered_like_it(self, files, named):
        """An icefall ``tokens.txt`` lists the model's own pieces."""
        spec = TokenizerSpec(kind="symbol_table", files={"table": files.tokens})
        config = {"unit_table": files.tokens} if named else {}
        detok = self._detok(spec, sentencepiece_model=files.model, **config)
        assert detok.detokenize(files.ids) == "hello world"
        assert detok.tokenizer.supports_encode  # the model; a table only decodes

    @pytest.mark.parametrize("table", ["the checkpoint's", "named", "found"])
    def test_a_table_numbered_otherwise_goes_on_decoding(self, files, tmp_path, caplog, table):
        """A WeNet checkpoint: its ``units.txt`` is not numbered like the ``.model`` beside it."""
        spec, config, path = None, {}, files.units
        if table == "the checkpoint's":
            spec = TokenizerSpec(kind="symbol_table", files={"table": path})
        elif table == "named":
            spec = TokenizerSpec(kind="sentencepiece", files={"model": files.model})
            config = {"unit_table": path}
        else:
            path = shutil.copy(path, tmp_path)
            config = {"ckpt_dir": str(tmp_path)}
        detok = self._detok(spec, sentencepiece_model=files.model, **config)
        assert detok.detokenize(files.unit_ids) == "hello world"
        (warning,) = [r.getMessage() for r in caplog.records]
        assert files.model in warning and path in warning and "is not used" in warning

    def test_a_word_list_found_in_the_folder_gives_way(self, files, tmp_path, caplog):
        """A WFST graph's ``words.txt`` kept beside the weights is no table of units."""
        words = tmp_path / "words.txt"
        words.write_text("<eps> 0\n!SIL 1\n<UNK> 2\nhello 3\npeace 4\nthere 5\nworld 6\n")
        detok = self._detok(ckpt_dir=str(tmp_path), sentencepiece_model=files.model)
        assert detok.detokenize(files.ids) == "hello world"
        (warning,) = [r.getMessage() for r in caplog.records]
        assert files.model in warning and str(words) in warning and "wins" in warning

    def test_a_vocabulary_of_another_kind_goes_on_decoding(self, files, tmp_path, caplog):
        """Whisper's, a speech LLM's: their ids are no SentencePiece pieces."""
        tokenizers = pytest.importorskip("tokenizers")
        words = tokenizers.models.WordLevel({"[UNK]": 0, "good": 3, "day": 4}, unk_token="[UNK]")
        tokenizers.Tokenizer(words).save(str(tmp_path / "tokenizer.json"))
        spec = TokenizerSpec(
            kind="huggingface", files={"tokenizer": str(tmp_path / "tokenizer.json")}
        )
        detok = self._detok(spec, sentencepiece_model=files.model)
        assert detok.detokenize([3, 4]) == "good day"
        (warning,) = [r.getMessage() for r in caplog.records]
        assert files.model in warning and "is not used" in warning and "huggingface" in warning

    @pytest.mark.parametrize("what", ["missing", "a directory", "not a model"])
    def test_one_that_cannot_be_loaded_stops_construction(self, files, tmp_path, what):
        paths = {"missing": tmp_path / "gone.model", "a directory": tmp_path}
        path = str(paths.get(what, files.units))
        with pytest.raises(RuntimeError, match="cannot load sentencepiece_model") as e:
            self._detok(sentencepiece_model=path)
        assert path in str(e.value)

    @pytest.mark.parametrize("checkpoint", ["CKPT_DIR", "ZIPFORMER_CKPT"])
    def test_a_real_checkpoint_with_its_own_model_named(self, device, wav_dir, checkpoint):
        """WeNet goes on decoding with ``units.txt``; icefall returned the ids."""
        from helpers.engine import make_engine

        ckpt = assets.require(checkpoint)
        models = sorted(Path(ckpt).glob("**/*.model"))
        assets.require_contents(checkpoint, bool(models), f"no .model file under {ckpt}")
        engine = make_engine(ckpt, device=str(device), sentencepiece_model=str(models[0]))
        (text,) = engine.transcribe_offline(waveforms(wav_dir, 2)[1:])
        assert text == "IN BEING COMPARATIVELY MODERN"


class TestServiceModeAuto:
    """The default used to be ``"streaming"``, which refused every offline-only
    architecture at construction; ``"auto"`` asks the checkpoint."""

    @staticmethod
    def _resolve(
        streaming_kind, decode_method=None, capabilities=("ctc", "ctc_aed_rescoring", "aed")
    ):
        from oasr.engine.config import EngineConfig
        from oasr.engine.engine import ASREngine

        model = SimpleNamespace(
            streaming_kind=streaming_kind,
            default_decode_type="ctc",
            capabilities=frozenset(capabilities),
        )
        config = EngineConfig(ckpt_dir="unused", decode_method=decode_method)
        return ASREngine._resolve_service_mode(config, model)

    def test_it_is_the_default(self):
        from oasr.engine.config import EngineConfig

        assert EngineConfig(ckpt_dir="unused").service_mode == "auto"

    @pytest.mark.parametrize("kind", ["paged", "slot", "stateful"])
    def test_an_encoder_that_can_stream_streams(self, kind):
        assert self._resolve(kind) == "streaming"

    def test_an_encoder_with_no_chunk_forward_is_offline(self):
        assert self._resolve("none") == "offline"

    @pytest.mark.parametrize("decode_method", ["ctc_aed_rescoring", "aed"])
    def test_a_family_that_reads_the_whole_utterance_is_offline(self, decode_method):
        """Rescoring consumes hidden states and log-probs; AED is label-synchronous."""
        assert self._resolve("paged", decode_method) == "offline"

    def test_an_unknown_mode_is_still_refused(self):
        from oasr.engine.config import EngineConfig

        with pytest.raises(ValueError, match="'auto', 'streaming' or 'offline'"):
            EngineConfig(ckpt_dir="unused", service_mode="both")

    def test_packing_is_refused_with_streaming_and_deferred_with_auto(self):
        from oasr.engine.config import EngineConfig

        with pytest.raises(ValueError, match="requires service_mode='offline'"):
            EngineConfig(ckpt_dir="unused", service_mode="streaming", enable_sequence_packing=True)
        # Under "auto" the engine checks once the checkpoint has decided.
        assert EngineConfig(ckpt_dir="unused", enable_sequence_packing=True).service_mode == "auto"
