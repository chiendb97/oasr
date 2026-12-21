#!/usr/bin/env python3
"""
Unit tests for GPU CTC prefix beam search decoder.
"""

import os

import pytest
import torch
import torch.nn.functional as F

import oasr
from oasr.functionals.ctc_decode import (
    STREAMING_MAX_SEQ_LEN,
    GpuDecoderConfig,
    GpuDecoderResult,
    GpuStreamingDecoder,
    StreamHandle,
    StreamState,
    ctc_beam_search_decode,
    ctc_beam_search_decode_async,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_logp_gpu(T: int, V: int, best_path: list, device="cuda") -> torch.Tensor:
    """Build a [1, T, V] log-prob tensor with clear winner tokens.

    At each timestep t, best_path[t] gets log-prob 0.0 (prob=1) and
    all others get -1e9 (essentially 0 prob).
    """
    assert len(best_path) == T
    logp = torch.full((1, T, V), -1e9, dtype=torch.float32, device=device)
    for t, tok in enumerate(best_path):
        logp[0, t, tok] = 0.0
    return logp


def _spelling_path(T: int, V: int) -> list:
    """``T`` frames that spell ``T`` tokens: no blank, no two neighbours equal.

    The longest hypothesis ``T`` frames can produce, which is what a token cap
    has to be measured against.
    """
    return [1 + t % (V - 1) for t in range(T)]


def _make_batched_logp_gpu(batch_paths: list, V: int, device="cuda"):
    """Build batched log-prob tensor from multiple paths (padded to max T).

    Returns: (logp [batch, max_T, V], seq_lengths [batch])
    """
    batch = len(batch_paths)
    max_T = max(len(p) for p in batch_paths)
    logp = torch.full((batch, max_T, V), -1e9, dtype=torch.float32, device=device)
    lengths = []
    for b, path in enumerate(batch_paths):
        T = len(path)
        lengths.append(T)
        for t, tok in enumerate(path):
            logp[b, t, tok] = 0.0
        # Fill padding with blank (token 0) as dominant
        for t in range(T, max_T):
            logp[b, t, 0] = 0.0
    seq_lengths = torch.tensor(lengths, dtype=torch.int32, device=device)
    return logp, seq_lengths


# ---------------------------------------------------------------------------
# Offline decode tests
# ---------------------------------------------------------------------------


@pytest.mark.cuda
class TestCtcDecoderGpuOffline:
    """Tests for offline GPU CTC prefix beam search decode."""

    def test_basic_sequence(self, device):
        """Deterministic sequence with blanks decodes correctly."""
        V = 5
        # Path: tok1, blank, tok2, blank, tok3 → [1, 2, 3]
        logp = _make_logp_gpu(5, V, [1, 0, 2, 0, 3], device)
        seq_lengths = torch.tensor([5], dtype=torch.int32, device=device)

        result = ctc_beam_search_decode(
            logp, seq_lengths, beam_size=3, blank_id=0, blank_threshold=1.0, max_seq_len=10
        )

        assert isinstance(result, GpuDecoderResult)
        assert len(result.tokens) == 1  # batch=1
        assert len(result.tokens[0]) == 3  # beam=3
        # Best beam should contain [1, 2, 3]
        assert result.tokens[0][0] == [1, 2, 3]

    def test_all_blank(self, device):
        """All-blank input produces empty output when blank_threshold < 1.

        With blank_threshold=0.99, all frames where P(blank)=1.0 are skipped
        (blank_prob > threshold), so no frames are processed and output is empty.
        """
        V = 4
        logp = _make_logp_gpu(5, V, [0, 0, 0, 0, 0], device)
        seq_lengths = torch.tensor([5], dtype=torch.int32, device=device)

        result = ctc_beam_search_decode(
            logp, seq_lengths, beam_size=3, blank_id=0, blank_threshold=0.99, max_seq_len=10
        )

        # All frames are blank with prob=1.0, exceeding threshold=0.99,
        # so they are all filtered out, resulting in empty output
        assert result.tokens[0][0] == []

    def test_repeated_tokens_with_blank(self, device):
        """Repeated tokens separated by blank produce expected output."""
        V = 4
        # Use stronger signal: tok1, blank, tok1 → [1, 1]
        # Build soft log-probs so blank frames are recognizable
        logp = _make_logp_gpu(3, V, [1, 0, 1], device)
        seq_lengths = torch.tensor([3], dtype=torch.int32, device=device)

        result = ctc_beam_search_decode(
            logp, seq_lengths, beam_size=3, blank_id=0, blank_threshold=1.0, max_seq_len=10
        )

        best = result.tokens[0][0]
        # tok1, blank, tok1 → [1, 1] (blank separates the two 1s)
        assert best == [1, 1]

    def test_repeat_after_skipped_blank_collapses(self, device):
        """Regression for GPU-DEC-1: a repeat *following* a skipped blank
        must still collapse.

        Path ``tok1, blank, tok1, tok1`` with ``blank_threshold < 1`` skips the
        (P=1.0) blank frame, so the step that emits the second ``tok1`` carries
        ``need_add_blank`` (a blank was skipped before it).  The previous kernel
        relabelled that freshly emitted non-blank token as "ends in blank", so
        the third (consecutive) ``tok1`` frame extended instead of collapsing,
        yielding ``[1, 1, 1]``.  CTC ground truth is ``1,blank,1,1 → [1, 1]``
        (the last two 1s collapse, the blank separates the first pair).
        """
        V = 4
        logp = _make_logp_gpu(4, V, [1, 0, 1, 1], device)
        seq_lengths = torch.tensor([4], dtype=torch.int32, device=device)

        result = ctc_beam_search_decode(
            logp, seq_lengths, beam_size=3, blank_id=0, blank_threshold=0.98, max_seq_len=10
        )
        assert result.tokens[0][0] == [1, 1]

        # Paged path goes through the parallel topk_phase2_paged_kernel.
        paged = ctc_beam_search_decode(
            logp,
            seq_lengths,
            beam_size=3,
            blank_id=0,
            blank_threshold=0.98,
            max_seq_len=10,
            use_paged_memory=True,
        )
        assert paged.tokens[0][0] == [1, 1]

    def test_repeat_after_leading_skipped_blank_collapses(self, device):
        """Regression for GPU-DEC-1 (first-step variant): a repeat right after
        leading skipped blanks must collapse.

        Path ``blank, tok1, tok1`` with ``blank_threshold < 1`` skips the
        leading blank, so ``first_step`` initialises the beam at ``first_t=1``.
        The previous kernel put that initial non-blank token in the *blank*
        slot when ``first_t > 0``, so the next (consecutive) ``tok1`` extended
        to ``[1, 1]``.  CTC ground truth is ``blank,1,1 → [1]``.
        """
        V = 4
        logp = _make_logp_gpu(3, V, [0, 1, 1], device)
        seq_lengths = torch.tensor([3], dtype=torch.int32, device=device)

        result = ctc_beam_search_decode(
            logp, seq_lengths, beam_size=3, blank_id=0, blank_threshold=0.98, max_seq_len=10
        )
        assert result.tokens[0][0] == [1]

    def test_batched_decode(self, device):
        """Multiple utterances decoded in parallel."""
        V = 6
        paths = [
            [1, 0, 2, 0, 3],  # → [1, 2, 3]
            [4, 0, 5],  # → [4, 5]
            [1, 0, 1, 0, 1, 0, 2],  # → [1, 1, 1, 2]
        ]
        logp, seq_lengths = _make_batched_logp_gpu(paths, V, device)

        result = ctc_beam_search_decode(
            logp, seq_lengths, beam_size=5, blank_id=0, blank_threshold=1.0, max_seq_len=20
        )

        assert len(result.tokens) == 3
        assert result.tokens[0][0] == [1, 2, 3]
        assert result.tokens[1][0] == [4, 5]
        assert result.tokens[2][0] == [1, 1, 1, 2]

    def test_variable_seq_lengths(self, device):
        """Batch with different sequence lengths handles padding correctly."""
        V = 5
        # Utterance 1: length 3, utterance 2: length 6
        paths = [
            [1, 0, 2],
            [3, 0, 4, 0, 1, 0],
        ]
        logp, seq_lengths = _make_batched_logp_gpu(paths, V, device)

        result = ctc_beam_search_decode(
            logp, seq_lengths, beam_size=3, blank_id=0, blank_threshold=1.0, max_seq_len=10
        )

        assert result.tokens[0][0] == [1, 2]
        assert result.tokens[1][0] == [3, 4, 1]

    def test_output_shapes(self, device):
        """Verify output tensor shapes."""
        V, beam = 10, 5
        logp = _make_logp_gpu(8, V, [1, 0, 2, 0, 3, 0, 4, 0], device)
        seq_lengths = torch.tensor([8], dtype=torch.int32, device=device)

        result = ctc_beam_search_decode(
            logp, seq_lengths, beam_size=beam, blank_id=0, max_seq_len=20
        )

        assert result.lengths.shape == (1, beam)
        assert result.scores.shape == (1, beam)
        # Scores should be sorted descending
        scores = result.scores[0].cpu()
        for i in range(len(scores) - 1):
            if scores[i + 1].item() > -1e20:  # Skip invalid beams
                assert scores[i].item() >= scores[i + 1].item()

    @pytest.mark.parametrize("paged", [False, True], ids=["dense", "paged"])
    @pytest.mark.parametrize("queued", [False, True], ids=["blocking", "async"])
    def test_default_output_is_never_cut_short(self, device, paged, queued):
        """No cap by default: a row comes back as long as its frames can spell.

        The default was a fixed 200 tokens, and every utterance past that -- a
        minute of speech at a 500-unit vocabulary, three at 5000 -- lost its tail
        with nothing to say so.  The beam always kept the tokens; only the output
        it copied them into was narrow.
        """
        V, T = 7, 450
        path = _spelling_path(T, V)
        logp, lens = _make_batched_logp_gpu([path, path[:300]], V, device)
        kwargs = {"beam_size": 4, "blank_id": 0, "use_paged_memory": paged}
        if queued:
            result = ctc_beam_search_decode_async(logp, lens, **kwargs).result()
        else:
            result = ctc_beam_search_decode(logp, lens, **kwargs)
        assert result.tokens[0][0] == path
        assert result.tokens[1][0] == path[:300]

    def test_an_explicit_cap_still_truncates(self, device):
        V, T = 7, 64
        path = _spelling_path(T, V)
        logp = _make_logp_gpu(T, V, path, device)
        lens = torch.tensor([T], dtype=torch.int32, device=device)
        result = ctc_beam_search_decode(logp, lens, beam_size=4, blank_id=0, max_seq_len=20)
        assert result.tokens[0][0] == path[:20]


@pytest.mark.cuda
class TestCtcStrategyDeclaresTheCap:
    """A hypothesis cut at its cap is reported, not passed off as the transcript."""

    @staticmethod
    def _strategy(tmp_path, max_seq_len):
        from types import SimpleNamespace

        from oasr.engine.config import EngineConfig
        from oasr.engine.decode.ctc_gpu import CtcGpuDecodeStrategy
        from oasr.engine.decode.detokenize import Detokenizer

        cfg = EngineConfig(
            ckpt_dir=str(tmp_path),
            service_mode="offline",
            ctc_decoder_config=GpuDecoderConfig(beam_size=4, max_seq_len=max_seq_len),
        )
        cfg._model_config = SimpleNamespace(vocab_size=7)
        # The capability check wants the surface; this test feeds log-probs directly.
        model = SimpleNamespace(head=object(), forward_offline=lambda *a, **k: None)
        return CtcGpuDecodeStrategy(cfg, Detokenizer(None, None), model)

    @pytest.mark.parametrize(
        "max_seq_len,frames,expected",
        [(None, 450, None), (20, 64, "length"), (20, 19, None)],
        ids=["uncapped", "cut", "short-of-the-cap"],
    )
    def test_offline_finish_reason(self, device, tmp_path, max_seq_len, frames, expected):
        path = _spelling_path(frames, 7)
        logp = _make_logp_gpu(frames, 7, path, device)
        lens = torch.tensor([frames], dtype=torch.int32, device=device)
        (out,) = self._strategy(tmp_path, max_seq_len).decode_offline(logp, lens)
        assert out.finish_reason == expected
        assert out.tokens[0] == path[: max_seq_len or frames]


@pytest.mark.cuda
class TestCtcStrategySideStream:
    """The queued offline search on a side stream: the same tokens, in the right order.

    Every row spells a token per frame, so no frame is skipped and the search
    reads the log-probs for its whole run -- a window a wrong ordering lands in.
    """

    V = 7
    FRAMES = (2000, 1500, 1800, 900)

    @staticmethod
    def _strategy(tmp_path, **options):
        from types import SimpleNamespace

        from oasr.engine.config import EngineConfig
        from oasr.engine.decode.ctc_gpu import CtcGpuDecodeStrategy
        from oasr.engine.decode.detokenize import Detokenizer

        cfg = EngineConfig(
            ckpt_dir=str(tmp_path),
            service_mode="offline",
            ctc_decoder_config=GpuDecoderConfig(beam_size=4),
            decode_options=options,
        )
        cfg._model_config = SimpleNamespace(vocab_size=TestCtcStrategySideStream.V)
        model = SimpleNamespace(head=object(), forward_offline=lambda *a, **k: None)
        return CtcGpuDecodeStrategy(cfg, Detokenizer(None, None), model)

    def _paths(self, shift: int):
        return [
            [1 + (t * (r + 1) + shift) % (self.V - 1) for t in range(n)]
            for r, n in enumerate(self.FRAMES)
        ]

    def _batch(self, device, shift: int = 0, dtype=torch.float32):
        logp, lens = _make_batched_logp_gpu(self._paths(shift), self.V, device)
        # The helper's -1e9 is -inf in fp16, which the search cannot rank.
        return logp.clamp_min(-1e4).to(dtype), lens

    def _expected(self, shift: int = 0):
        return [_dedupe(p) for p in self._paths(shift)]

    @staticmethod
    def _tokens(outputs):
        return [o.tokens[0] for o in outputs]

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=["fp32", "fp16"])
    def test_side_stream_equals_main_stream(self, device, tmp_path, dtype):
        logp, lens = self._batch(device, dtype=dtype)
        got = {}
        for side in (True, False):
            strat = self._strategy(tmp_path, side_stream=side)
            got[side] = self._tokens(strat.decode_offline_async(logp, lens)())
            assert (strat._side_stream is not None) == side
        assert got[True] == got[False] == self._expected()

    def test_side_stream_waits_for_the_forward(self, device, tmp_path):
        """The search reads log-probs the main stream has only queued.

        The main stream is held back on purpose: a side stream that did not wait
        for it would decode what the buffer held before -- here another valid
        batch, so the error is a wrong transcript rather than noise.  The same
        shapes are decoded once first: a first call can load a JIT module, which
        synchronizes the device and hides the window.
        """
        strat = self._strategy(tmp_path)
        other, lens = self._batch(device, shift=3)
        strat.decode_offline_async(other, lens)()
        logp, _ = self._batch(device)
        enc = other.clone()
        torch.cuda._sleep(50_000_000)
        enc.copy_(logp)
        assert self._tokens(strat.decode_offline_async(enc, lens)()) == self._expected()

    def test_side_stream_keeps_its_inputs_alive(self, device, tmp_path):
        """The caller's log-probs and lengths die before the search has read them.

        The allocator would hand their blocks to the next main-stream allocation,
        and the main stream -- held back here, so the side search has not run yet
        -- would overwrite them.  ``record_stream`` is what defers the reuse.
        """
        strat = self._strategy(tmp_path)
        other, other_lens = self._batch(device, shift=3)
        strat.decode_offline_async(other, other_lens)()
        logp, lens = self._batch(device)
        enc, enc_lens = logp.clone(), lens.clone()
        torch.cuda._sleep(50_000_000)
        collect = strat.decode_offline_async(enc, enc_lens)
        del enc, enc_lens
        scribbles = [other.clone() for _ in range(8)] + [torch.ones_like(lens) for _ in range(8)]
        got = self._tokens(collect())
        del scribbles
        assert got == self._expected()


def _dedupe(path: list) -> list:
    """The CTC collapse of a blank-free path: drop each token equal to its predecessor."""
    return [tok for i, tok in enumerate(path) if i == 0 or tok != path[i - 1]]


# ---------------------------------------------------------------------------
# Streaming decode tests
# ---------------------------------------------------------------------------


@pytest.mark.cuda
class TestCtcDecoderGpuStreaming:
    """Tests for streaming GPU CTC prefix beam search decode."""

    def test_streaming_basic(self, device):
        """Basic streaming decode produces correct output."""
        V = 5
        config = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=10)
        decoder = GpuStreamingDecoder(config)
        decoder.init_stream(batch=1, vocab_size=V, device=device)

        # Feed frames one at a time: [1, 0, 2, 0, 3]
        path = [1, 0, 2, 0, 3]
        for tok in path:
            frame = torch.full((1, 1, V), -1e9, dtype=torch.float32, device=device)
            frame[0, 0, tok] = 0.0
            decoder.decode_chunk(frame)

        result = decoder.finalize_stream()
        assert result.tokens[0][0] == [1, 2, 3]

    def test_streaming_repeat_after_skipped_blank_collapses(self, device):
        """Regression for GPU-DEC-1 on the streaming path.

        Same scenario as the offline test: ``tok1, blank, tok1, tok1`` with
        ``blank_threshold < 1`` skips the blank frame; the repeat following the
        skip must collapse to ``[1, 1]`` rather than extend to ``[1, 1, 1]``.
        Exercised via ``decode_chunk`` (shared topk_phase2/first_step kernels),
        with CUDA graphs off and on to cover both chunk-launcher paths.
        """
        V = 4
        for use_graphs in (False, True):
            config = GpuDecoderConfig(beam_size=3, blank_id=0, blank_threshold=0.98, max_seq_len=10)
            decoder = GpuStreamingDecoder(config, use_cuda_graphs=use_graphs)
            decoder.init_stream(batch=1, vocab_size=V, device=device)
            decoder.decode_chunk(_make_logp_gpu(4, V, [1, 0, 1, 1], device))
            assert decoder.finalize_stream().tokens[0][0] == [1, 1], f"use_cuda_graphs={use_graphs}"

    def test_streaming_decodes_more_frames_than_output_cap(self, device):
        """Regression for GPU-DEC-2: streaming decodes more *frames* than the
        output-token cap (``max_seq_len``) instead of truncating.

        ``step`` counts decoded frames, not output tokens.  Here many
        blank-dominant (but not skipped, at ``blank_threshold=1.0``) frames push
        ``step`` past ``max_seq_len`` before the two real tokens at the end.  The
        pre-fix chunk loop capped ``step`` at ``max_seq_len`` and dropped the
        trailing tokens; ``select_seqs`` is now a ring of width ``max_seq_len``
        and the frame cap is gone, so the tail is decoded.  Output length stays
        bounded by ``max_seq_len`` via the in-kernel clen cap.
        """
        V, msl, n_pad = 4, 8, 12
        T = n_pad + 2
        logp = torch.full((1, T, V), -1.0, dtype=torch.float32, device=device)
        logp[0, :n_pad, 0] = 5.0  # P(blank) ~ 0.99 < 1.0 → decoded, no token
        logp[0, n_pad, 1] = 5.0  # token 1
        logp[0, n_pad + 1, 2] = 5.0  # token 2
        for use_graphs in (False, True):
            dec = GpuStreamingDecoder(
                GpuDecoderConfig(beam_size=4, blank_id=0, blank_threshold=1.0, max_seq_len=msl),
                use_cuda_graphs=use_graphs,
            )
            dec.init_stream(batch=1, vocab_size=V, device=device)
            dec.decode_chunk(logp)
            assert dec.step > msl, f"step={dec.step} should exceed cap {msl}"
            assert dec.finalize_stream().tokens[0][0] == [1, 2], f"use_cuda_graphs={use_graphs}"

    def test_default_capacity_outlasts_the_old_200_token_cap(self, device):
        """A stream's state is sized before its length is known, so ``None``
        resolves to a fixed capacity -- one far past the 200 tokens it replaced."""
        dec = GpuStreamingDecoder(GpuDecoderConfig(beam_size=4, blank_id=0))
        assert dec.config.max_seq_len == STREAMING_MAX_SEQ_LEN
        V, T = 7, 450
        path = _spelling_path(T, V)
        dec.init_stream(batch=1, vocab_size=V, device=device)
        logp = _make_logp_gpu(T, V, path, device)
        for start in range(0, T, 64):
            dec.decode_chunk(logp[:, start : start + 64])
        assert dec.finalize_stream().tokens[0][0] == path

    def test_streaming_graph_multiframe_chunk_with_skips(self, device):
        """Regression for the captured-graph multi-frame chunk counter race.

        A single multi-frame chunk containing many non-blank frames interleaved
        with skipped (P=1) blanks must decode identically under CUDA graphs and
        eager.  The captured graphs previously pushed ``(step, frame_idx)``
        through one reused pinned host buffer that the launcher overwrote for
        the next frame before the GPU consumed it, so multi-frame graph chunks
        saw stale counters and duplicated tokens.  Counters are now set by a
        by-value kernel on the stream before each launch.
        """
        V = 6
        # 6 groups of ``tok, blank, tok, tok`` (blank separates, then a repeat
        # collapses) → each group contributes ``tok, tok``.
        toks = [1, 2, 3, 4, 5, 1]
        path = []
        for k in toks:
            path += [k, 0, k, k]
        expected = []
        for k in toks:
            expected += [k, k]
        logp = _make_logp_gpu(len(path), V, path, device)

        def run(graphs):
            dec = GpuStreamingDecoder(
                GpuDecoderConfig(beam_size=4, blank_id=0, blank_threshold=0.98, max_seq_len=64),
                use_cuda_graphs=graphs,
            )
            dec.init_stream(batch=1, vocab_size=V, device=device)
            dec.decode_chunk(logp)  # whole sequence in ONE multi-frame chunk
            return dec.finalize_stream().tokens[0][0]

        eager = run(False)
        graph = run(True)
        assert eager == expected, f"eager={eager} expected={expected}"
        assert graph == eager, f"graph={graph} eager={eager}"

    def test_streaming_multi_frame_chunks(self, device):
        """Streaming with multi-frame chunks."""
        V = 5
        config = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=10)
        decoder = GpuStreamingDecoder(config)
        decoder.init_stream(batch=1, vocab_size=V, device=device)

        # Chunk 1: [1, 0]  Chunk 2: [2, 0, 3]
        logp1 = _make_logp_gpu(2, V, [1, 0], device)
        logp2 = _make_logp_gpu(3, V, [2, 0, 3], device)
        decoder.decode_chunk(logp1)
        decoder.decode_chunk(logp2)

        result = decoder.finalize_stream()
        assert result.tokens[0][0] == [1, 2, 3]

    def test_init_stream_resets(self, device):
        """Re-calling init_stream resets all state."""
        V = 5
        config = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=10)
        decoder = GpuStreamingDecoder(config)

        # First decode
        decoder.init_stream(batch=1, vocab_size=V, device=device)
        logp = _make_logp_gpu(3, V, [1, 0, 2], device)
        decoder.decode_chunk(logp)
        result1 = decoder.finalize_stream()

        # Re-init and decode different input
        decoder.init_stream(batch=1, vocab_size=V, device=device)
        logp = _make_logp_gpu(3, V, [3, 0, 4], device)
        decoder.decode_chunk(logp)
        result2 = decoder.finalize_stream()

        assert result1.tokens[0][0] == [1, 2]
        assert result2.tokens[0][0] == [3, 4]

    def test_streaming_step_counter(self, device):
        """Step counter increments correctly (blank-dominant frames are skipped)."""
        V = 5
        config = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=10)
        decoder = GpuStreamingDecoder(config)
        decoder.init_stream(batch=1, vocab_size=V, device=device)

        assert decoder.step == 0

        logp = _make_logp_gpu(3, V, [1, 2, 3], device)
        decoder.decode_chunk(logp)
        assert decoder.step == 3

    def test_reuse_with_varying_batch(self, device):
        """Single decoder reused across requests with different batch sizes."""
        V = 6
        config = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=10)
        decoder = GpuStreamingDecoder(config)

        # Request 1: batch=1
        decoder.init_stream(batch=1, vocab_size=V, device=device)
        decoder.decode_chunk(_make_logp_gpu(3, V, [1, 0, 2], device))
        r1 = decoder.finalize_stream()
        assert r1.tokens[0][0] == [1, 2]

        # Request 2: batch=2 (larger — triggers buffer growth)
        paths = [[3, 0, 4], [1, 0, 1]]
        logp, _ = _make_batched_logp_gpu(paths, V, device)
        decoder.init_stream(batch=2, vocab_size=V, device=device)
        decoder.decode_chunk(logp)
        r2 = decoder.finalize_stream()
        assert r2.tokens[0][0] == [3, 4]
        assert r2.tokens[1][0] == [1, 1]

        # Request 3: batch=1 again (reuses the larger buffer)
        decoder.init_stream(batch=1, vocab_size=V, device=device)
        decoder.decode_chunk(_make_logp_gpu(3, V, [4, 0, 3], device))
        r3 = decoder.finalize_stream()
        assert r3.tokens[0][0] == [4, 3]

    def test_reuse_with_varying_chunk_count(self, device):
        """Single decoder reused with different numbers of chunks."""
        V = 5
        config = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=20)
        decoder = GpuStreamingDecoder(config)

        # Short request: 1 chunk
        decoder.init_stream(batch=1, vocab_size=V, device=device)
        decoder.decode_chunk(_make_logp_gpu(3, V, [1, 0, 2], device))
        assert decoder.finalize_stream().tokens[0][0] == [1, 2]

        # Long request: 3 chunks
        decoder.init_stream(batch=1, vocab_size=V, device=device)
        decoder.decode_chunk(_make_logp_gpu(2, V, [1, 0], device))
        decoder.decode_chunk(_make_logp_gpu(2, V, [2, 0], device))
        decoder.decode_chunk(_make_logp_gpu(1, V, [3], device))
        assert decoder.finalize_stream().tokens[0][0] == [1, 2, 3]

    def test_buffer_reuse_no_realloc(self, device):
        """Verifies that init_stream reuses the same buffer when size matches."""
        V = 5
        config = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=10)
        decoder = GpuStreamingDecoder(config)

        decoder.init_stream(batch=1, vocab_size=V, device=device)
        buf_ptr_1 = decoder._state.buffer.data_ptr()

        decoder.init_stream(batch=1, vocab_size=V, device=device)
        buf_ptr_2 = decoder._state.buffer.data_ptr()

        assert buf_ptr_1 == buf_ptr_2, "Buffer should be reused for identical params"

    def test_empty_chunk(self, device):
        """Zero-length chunk is a no-op."""
        V = 5
        config = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=10)
        decoder = GpuStreamingDecoder(config)
        decoder.init_stream(batch=1, vocab_size=V, device=device)

        empty = torch.empty(1, 0, V, dtype=torch.float32, device=device)
        decoder.decode_chunk(empty)
        assert decoder.step == 0

    def test_finalize_without_init_raises(self, device):
        """Calling finalize without init raises RuntimeError."""
        decoder = GpuStreamingDecoder()
        with pytest.raises(RuntimeError, match="init_stream"):
            decoder.finalize_stream()

    def test_decode_chunk_without_init_raises(self, device):
        """Calling decode_chunk without init raises RuntimeError."""
        V = 5
        decoder = GpuStreamingDecoder()
        logp = _make_logp_gpu(3, V, [1, 0, 2], device)
        with pytest.raises(RuntimeError, match="init_stream"):
            decoder.decode_chunk(logp)


# ---------------------------------------------------------------------------
# Interleaved / explicit StreamState tests
# ---------------------------------------------------------------------------


@pytest.mark.cuda
class TestCtcDecoderInterleaved:
    """Tests for interleaved multi-request decoding via explicit StreamState."""

    def test_create_state(self, device):
        """create_state returns a StreamState with correct attributes."""
        V = 5
        decoder = GpuStreamingDecoder(GpuDecoderConfig(beam_size=3, max_seq_len=10))
        state = decoder.create_state(batch=1, vocab_size=V, device=device)

        assert isinstance(state, StreamState)
        assert state.step == 0
        assert state.batch == 1
        assert state.vocab_size == V
        assert state.buffer.device.type == "cuda"

    def test_interleaved_two_requests(self, device):
        """Two requests interleaved on the same decoder produce correct output."""
        V = 5
        config = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=10)
        decoder = GpuStreamingDecoder(config)

        s1 = decoder.create_state(batch=1, vocab_size=V, device=device)
        s2 = decoder.create_state(batch=1, vocab_size=V, device=device)

        # Interleave: s1 gets [1, 0, 2], s2 gets [3, 0, 4]
        decoder.decode_chunk(_make_logp_gpu(1, V, [1], device), state=s1)
        decoder.decode_chunk(_make_logp_gpu(1, V, [3], device), state=s2)
        decoder.decode_chunk(_make_logp_gpu(1, V, [0], device), state=s1)
        decoder.decode_chunk(_make_logp_gpu(1, V, [0], device), state=s2)
        decoder.decode_chunk(_make_logp_gpu(1, V, [2], device), state=s1)
        decoder.decode_chunk(_make_logp_gpu(1, V, [4], device), state=s2)

        r1 = decoder.finalize_stream(state=s1)
        r2 = decoder.finalize_stream(state=s2)

        assert r1.tokens[0][0] == [1, 2]
        assert r2.tokens[0][0] == [3, 4]

    def test_interleaved_different_lengths(self, device):
        """Interleaved requests with different frame counts."""
        V = 5
        config = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=20)
        decoder = GpuStreamingDecoder(config)

        s_short = decoder.create_state(batch=1, vocab_size=V, device=device)
        s_long = decoder.create_state(batch=1, vocab_size=V, device=device)

        decoder.decode_chunk(_make_logp_gpu(3, V, [1, 0, 2], device), state=s_short)
        decoder.decode_chunk(_make_logp_gpu(2, V, [3, 0], device), state=s_long)

        r_short = decoder.finalize_stream(state=s_short)
        assert r_short.tokens[0][0] == [1, 2]

        decoder.decode_chunk(_make_logp_gpu(3, V, [4, 0, 1], device), state=s_long)
        r_long = decoder.finalize_stream(state=s_long)
        assert r_long.tokens[0][0] == [3, 4, 1]

    def test_reset_state_reuses_buffer(self, device):
        """reset_state reinitializes without reallocating if size fits."""
        V = 5
        config = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=10)
        decoder = GpuStreamingDecoder(config)

        state = decoder.create_state(batch=1, vocab_size=V, device=device)
        buf_ptr = state.buffer.data_ptr()

        decoder.decode_chunk(_make_logp_gpu(3, V, [1, 0, 2], device), state=state)
        # step counts non-blank frames emitted; [1, 0, 2] yields 2 emit steps.
        assert state.step == 2

        decoder.reset_state(state, batch=1, vocab_size=V)
        assert state.step == 0
        assert state.buffer.data_ptr() == buf_ptr, "Buffer should be reused"

        decoder.decode_chunk(_make_logp_gpu(3, V, [3, 0, 4], device), state=state)
        r = decoder.finalize_stream(state=state)
        assert r.tokens[0][0] == [3, 4]

    def test_reset_state_grows_for_larger_batch(self, device):
        """reset_state allocates a larger buffer when batch grows."""
        V = 5
        config = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=10)
        decoder = GpuStreamingDecoder(config)

        state = decoder.create_state(batch=1, vocab_size=V, device=device)
        small_bytes = state._buffer_bytes

        decoder.reset_state(state, batch=4, vocab_size=V)
        assert state._buffer_bytes >= small_bytes
        assert state.batch == 4

    def test_stream_handle(self, device):
        """StreamHandle wraps decoder + state with the standard interface."""
        V = 5
        config = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=10)
        decoder = GpuStreamingDecoder(config)
        state = decoder.create_state(batch=1, vocab_size=V, device=device)

        handle = StreamHandle(decoder, state)
        assert handle.step == 0
        assert handle.config is config

        handle.decode_chunk(_make_logp_gpu(3, V, [1, 0, 2], device))
        # [1, 0, 2] emits two non-blank steps.
        assert handle.step == 2
        r = handle.finalize_stream()
        assert r.tokens[0][0] == [1, 2]

    def test_explicit_state_does_not_affect_internal(self, device):
        """Using explicit state does not touch the internal default state."""
        V = 5
        config = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=10)
        decoder = GpuStreamingDecoder(config)

        decoder.init_stream(batch=1, vocab_size=V, device=device)
        decoder.decode_chunk(_make_logp_gpu(3, V, [1, 0, 2], device))

        state = decoder.create_state(batch=1, vocab_size=V, device=device)
        decoder.decode_chunk(_make_logp_gpu(3, V, [3, 0, 4], device), state=state)

        # Each sequence has one blank in the middle, so 2 emit steps.
        assert decoder.step == 2
        assert state.step == 2

        r_internal = decoder.finalize_stream()
        r_explicit = decoder.finalize_stream(state=state)
        assert r_internal.tokens[0][0] == [1, 2]
        assert r_explicit.tokens[0][0] == [3, 4]


# ---------------------------------------------------------------------------
# Overlapped (non-blocking) interim read-back
# ---------------------------------------------------------------------------


@pytest.mark.cuda
class TestCtcDecoderAsyncPeek:
    """``peek_states_async`` / ``peek_states_collect`` — the read-back behind
    ``EngineConfig.overlap_partial_readback``.

    It is off by default, which is exactly why it needs a test: the launcher
    grew an ``out_times`` argument for word timings and this call site kept its
    old 11-argument shape, so every stream under the overlapped read-back died
    with a ``TypeError`` and finalised with an empty transcript — a
    default-off path failing silently in the one mode that selects it.

    Which read-back an engine runs is a throughput choice, so the two must agree
    on *what a client sees*: both carry the best hypothesis and only that.
    """

    def test_async_peek_matches_the_blocking_interim_read_back(self, device):
        """The overlapped read-back returns the blocking one's hypotheses."""
        V = 5
        config = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=10)
        decoder = GpuStreamingDecoder(config)

        states = [decoder.create_state(batch=1, vocab_size=V, device=device) for _ in range(3)]
        paths = [[1, 0, 2], [3, 0, 4], [2, 2, 0]]
        for state, path in zip(states, paths):
            decoder.decode_chunk(_make_logp_gpu(len(path), V, path, device), state=state)

        blocking = decoder.peek_states_best(states)
        handle = decoder.peek_states_async(states)
        overlapped = decoder.peek_states_collect(handle)

        assert blocking == [[1, 2], [3, 4], [2]]
        assert [r.tokens[0][0] for r in overlapped] == blocking

    def test_both_interim_paths_carry_one_hypothesis(self, device):
        """The runner-up beams exist on the device and must not cross the bus.

        ``fill_nbest_texts`` declares that interim partials carry the best
        hypothesis only; shipping the whole beam contradicted it, gave the gRPC
        front-end alternatives with empty transcripts (``nbest_texts`` is final-
        only), and cost a full beam's worth of marshalling per stream per step
        on the GIL-holding dispatcher thread.
        """
        V = 5
        decoder = GpuStreamingDecoder(GpuDecoderConfig(beam_size=4, blank_id=0, max_seq_len=10))
        states = [decoder.create_state(batch=1, vocab_size=V, device=device) for _ in range(2)]
        for state, path in zip(states, ([1, 0, 2], [3, 0, 4])):
            decoder.decode_chunk(_make_logp_gpu(len(path), V, path, device), state=state)

        # The general snapshot still has every beam — this is a property of the
        # interim path, not of the decoder.
        assert len(decoder.peek_states(states)[0].tokens[0]) == 4

        overlapped = decoder.peek_states_collect(decoder.peek_states_async(states))
        assert [len(r.tokens[0]) for r in overlapped] == [1, 1]

    def test_peek_states_best_matches_the_general_snapshot(self, device):
        """Same hypothesis the full read-back would have selected."""
        V = 7
        decoder = GpuStreamingDecoder(GpuDecoderConfig(beam_size=5, blank_id=0, max_seq_len=16))
        paths = [[1, 0, 2, 3], [3, 0, 4], [2, 2, 0], [5, 0, 6, 0, 1]]
        states = [decoder.create_state(batch=1, vocab_size=V, device=device) for _ in paths]
        for state, path in zip(states, paths):
            decoder.decode_chunk(_make_logp_gpu(len(path), V, path, device), state=state)

        general = [snap.tokens[0][0] for snap in decoder.peek_states(states)]
        assert decoder.peek_states_best(states) == general

    def test_peek_states_best_empty_set(self, device):
        decoder = GpuStreamingDecoder(GpuDecoderConfig(beam_size=3, max_seq_len=10))
        assert decoder.peek_states_best([]) == []

    def test_a_multi_row_state_falls_back_and_is_still_trimmed(self, device):
        """``batch != 1`` takes the per-state path — which must obey the same
        contract, or the shape of a partial would depend on how the state was
        created rather than on what it is."""
        V = 5
        decoder = GpuStreamingDecoder(GpuDecoderConfig(beam_size=4, blank_id=0, max_seq_len=10))
        state = decoder.create_state(batch=2, vocab_size=V, device=device)
        logp = _make_logp_gpu(3, V, [1, 0, 2], device).repeat(2, 1, 1)
        decoder.decode_chunk(logp, state=state)

        general = decoder.peek_state(state=state)
        assert len(general.tokens[0]) == 4, "the fallback still reads every beam"

        assert decoder.peek_states_best([state]) == [general.tokens[0][0]]
        collected = decoder.peek_states_collect(decoder.peek_states_async([state]))
        assert [len(r.tokens[0]) for r in collected] == [1]
        assert collected[0].tokens[0][0] == general.tokens[0][0]

    def test_async_peek_keeps_advancing_across_steps(self, device):
        """Issue at step N, collect at step N+1 — the engine's actual cadence."""
        V = 5
        decoder = GpuStreamingDecoder(GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=10))
        state = decoder.create_state(batch=1, vocab_size=V, device=device)

        decoder.decode_chunk(_make_logp_gpu(2, V, [1, 0], device), state=state)
        handle = decoder.peek_states_async([state])
        # A whole further step runs before the partial is materialised: the
        # collected hypothesis is the *previous* step's, one chunk behind.
        decoder.decode_chunk(_make_logp_gpu(2, V, [2, 0], device), state=state)
        lagged = decoder.peek_states_collect(handle)

        assert lagged[0].tokens[0][0] == [1]
        assert decoder.finalize_stream(state=state).tokens[0][0] == [1, 2]

    def test_async_peek_empty_set_is_none(self, device):
        """No ready streams: no handle, no collected partials."""
        decoder = GpuStreamingDecoder(GpuDecoderConfig(beam_size=3, max_seq_len=10))
        assert decoder.peek_states_async([]) is None
        assert decoder.peek_states_collect(None) == []


# ---------------------------------------------------------------------------
# Batched read-back
# ---------------------------------------------------------------------------


@pytest.mark.cuda
class TestCtcDecoderBatchedReadBack:
    """``ctc_beam_search_read_state_batched`` — one launch for the whole ready set.

    The per-state launcher costs 3-4 ``cudaMemcpy2DAsync`` (flat) or one kernel
    (paged) *each*, which at streaming pool sizes is the largest source of tiny
    GPU operations in the step.  The batched form reaches state ``i`` at a
    constant byte delta off state 0, so what has to hold is that every stream
    still reads *its own* buffers: an off-by-one in the delta arithmetic returns
    a neighbouring stream's transcript, which is plausible output rather than a
    crash.  Hence the comparison against the per-state path rather than against
    expected tokens.
    """

    @staticmethod
    def _decoded_states(decoder, paths, V, device):
        states = [decoder.create_state(batch=1, vocab_size=V, device=device) for _ in paths]
        for state, path in zip(states, paths):
            decoder.decode_chunk(_make_logp_gpu(len(path), V, path, device), state=state)
        return states

    @pytest.mark.parametrize("use_paged", [False, True], ids=["flat", "paged"])
    @pytest.mark.parametrize("want_times", [False, True], ids=["tokens", "tokens+times"])
    # 65 and 130 straddle the 64-stream group the launcher batches in, which is
    # where a per-group base pointer would be reused for the wrong group.
    @pytest.mark.parametrize("n_states", [1, 64, 65, 130])
    def test_matches_per_state_read(self, device, use_paged, want_times, n_states):
        V = 7
        decoder = GpuStreamingDecoder(
            GpuDecoderConfig(
                beam_size=3, blank_id=0, max_seq_len=16, use_paged_memory=use_paged, page_size=16
            )
        )
        # Distinct per stream, so a stream reading a neighbour's state is visible.
        paths = [[1 + (i % (V - 1)), 0, 1 + ((i + 1) % (V - 1))] for i in range(n_states)]
        states = self._decoded_states(decoder, paths, V, device)

        batched = decoder.peek_states(states, want_times=want_times)
        per_state = [decoder.peek_state(state=s, want_times=want_times) for s in states]

        assert len(batched) == n_states
        for i, (got, want) in enumerate(zip(batched, per_state)):
            assert got.tokens[0] == want.tokens[0], f"stream {i} tokens"
            assert torch.equal(got.lengths.cpu(), want.lengths.cpu()), f"stream {i} lengths"
            assert torch.equal(got.scores.cpu(), want.scores.cpu()), f"stream {i} scores"
            if want_times:
                assert list(got.times[0][0]) == list(want.times[0][0]), f"stream {i} times"

    def test_streams_at_different_steps(self, device):
        """Per-state ``step`` picks the parity, so a shared one reads stale beams.

        The beam state is double-buffered and the live half is ``(step - 1) % 2``.
        Streams in one ready set are at different steps — that is the normal
        condition, not an edge case — so the depths below are unequal *and* the
        tokens differ per frame: a path of one repeated token writes the same
        thing into both parities, which would let a shared-step read pass.
        """
        V = 5
        decoder = GpuStreamingDecoder(GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=16))
        states = [decoder.create_state(batch=1, vocab_size=V, device=device) for _ in range(4)]
        # Depths 1..4, and every emitted token distinct from its neighbour so the
        # two parity buffers hold genuinely different sequences.
        for depth, state in enumerate(states, start=1):
            path = [1 + (t % (V - 1)) for t in range(depth)]
            decoder.decode_chunk(_make_logp_gpu(depth, V, path, device), state=state)

        batched = decoder.peek_states(states)
        per_state = [decoder.peek_state(state=s) for s in states]
        assert [s.step for s in states] == [1, 2, 3, 4]
        assert [r.tokens[0][0] for r in batched] == [[1], [1, 2], [1, 2, 3], [1, 2, 3, 4]]
        assert [r.tokens[0][0] for r in batched] == [r.tokens[0][0] for r in per_state]

    @pytest.mark.parametrize("use_paged", [False, True], ids=["flat", "paged"])
    @pytest.mark.parametrize("want_times", [False, True], ids=["tokens", "tokens+times"])
    @pytest.mark.parametrize("n_states", [2, 65])
    def test_read_final_states_matches_finalize_stream(
        self, device, use_paged, want_times, n_states
    ):
        """The batched end-of-stream read returns what ``finalize_stream`` does,
        per stream: every beam, the host scores its caller reads, the frames.

        Depths differ per stream so the per-state ``step`` (which picks the live
        half of the double buffer) is exercised, not only the byte delta.
        """
        V = 7
        decoder = GpuStreamingDecoder(
            GpuDecoderConfig(
                beam_size=3, blank_id=0, max_seq_len=16, use_paged_memory=use_paged, page_size=16
            )
        )
        states = [
            decoder.create_state(batch=1, vocab_size=V, device=device) for _ in range(n_states)
        ]
        for i, state in enumerate(states):
            path = [1 + ((i + t) % (V - 1)) if t % 2 == 0 else 0 for t in range(2 + i % 5)]
            decoder.decode_chunk(_make_logp_gpu(len(path), V, path, device), state=state)

        batched = decoder.read_final_states(states, want_times=want_times)
        assert len(batched) == n_states
        for i, (state, (beams, scores, times)) in enumerate(zip(states, batched)):
            want = decoder.finalize_stream(state=state, want_times=want_times)
            assert beams == want.tokens[0], f"stream {i} beams"
            assert scores == want.scores.cpu().tolist()[0], f"stream {i} scores"
            if want_times:
                assert list(times[0][0]) == list(want.times[0][0]), f"stream {i} times"
            else:
                assert times is None


# ---------------------------------------------------------------------------
# Blank-mask staging
# ---------------------------------------------------------------------------


@pytest.mark.cuda
class TestCtcDecoderBlankMask:
    """The auto-computed blank mask must decode exactly like an explicit one.

    ``decode_chunk_batch`` reads the mask back through reused page-locked
    staging rather than a fresh pageable ``.cpu()``.  The mask decides which
    frames are *decoded at all*, so a stale or mis-strided read is a silent
    transcript change — and the buffers are grow-only and reused across steps,
    which is precisely where a stale read would come from.
    """

    def test_auto_mask_matches_explicit_mask(self, device):
        import math

        V = 6
        thresh = 0.98
        decoder = GpuStreamingDecoder(
            GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=32, blank_threshold=thresh)
        )
        auto = [decoder.create_state(batch=1, vocab_size=V, device=device) for _ in range(5)]
        explicit = [decoder.create_state(batch=1, vocab_size=V, device=device) for _ in range(5)]

        torch.manual_seed(7)
        for _ in range(3):
            log_probs = torch.randn(5, 6, V, device=device).log_softmax(-1)
            decoder.decode_chunk_batch(log_probs, auto)
            mask = log_probs[:, :, 0].lt(math.log(thresh)).to(torch.uint8).cpu().contiguous()
            decoder.decode_chunk_batch(log_probs, explicit, is_speech_mask=mask)

        assert [s.step for s in auto] == [s.step for s in explicit]
        got = decoder.peek_states(auto)
        want = decoder.peek_states(explicit)
        assert [r.tokens[0][0] for r in got] == [r.tokens[0][0] for r in want]

    def test_shrinking_then_growing_ready_set(self, device):
        """Grow-only staging: a narrower step must not read the wider one's rows."""
        V = 6
        decoder = GpuStreamingDecoder(
            GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=32, blank_threshold=0.98)
        )
        pool = [decoder.create_state(batch=1, vocab_size=V, device=device) for _ in range(8)]
        torch.manual_seed(11)
        for n_ready in (8, 2, 5, 8):
            log_probs = torch.randn(n_ready, 4, V, device=device).log_softmax(-1)
            ready = pool[:n_ready]
            before = [s.step for s in ready]
            decoder.decode_chunk_batch(log_probs, ready)
            # Every frame either decoded or skipped as blank — never more.
            assert all(0 <= s.step - b <= 4 for s, b in zip(ready, before))
        assert all(s.step > 0 for s in pool[:2])


# ---------------------------------------------------------------------------
# Workspace size tests
# ---------------------------------------------------------------------------


@pytest.mark.cuda
class TestGpuDecoderWorkspace:
    """Tests for workspace and state buffer sizing."""

    def test_workspace_size_positive(self, device):
        """Workspace size is positive."""
        mod = oasr.functionals.ctc_decode._get_ctc_decoder_module()
        size = mod.ctc_decoder_workspace_size(1, 10, 5000, 200)
        assert size > 0

    def test_state_size_positive(self, device):
        """State buffer size is positive and larger than workspace."""
        mod = oasr.functionals.ctc_decode._get_ctc_decoder_module()
        ws = mod.ctc_decoder_workspace_size(1, 10, 5000, 200)
        state = mod.ctc_decoder_state_size(1, 10, 5000, 200)
        assert state > 0
        assert state > ws  # State includes header + workspace

    def test_workspace_scales_with_batch(self, device):
        """Larger batch produces proportionally larger workspace."""
        mod = oasr.functionals.ctc_decode._get_ctc_decoder_module()
        size1 = mod.ctc_decoder_workspace_size(1, 10, 5000, 200)
        size4 = mod.ctc_decoder_workspace_size(4, 10, 5000, 200)
        assert size4 > size1

    def test_workspace_scales_with_beam(self, device):
        """Larger beam produces larger workspace."""
        mod = oasr.functionals.ctc_decode._get_ctc_decoder_module()
        size5 = mod.ctc_decoder_workspace_size(1, 5, 5000, 200)
        size20 = mod.ctc_decoder_workspace_size(1, 20, 5000, 200)
        assert size20 > size5


# ---------------------------------------------------------------------------
# High-level API integration via oasr namespace
# ---------------------------------------------------------------------------


@pytest.mark.cuda
class TestCtcDecoderApiExport:
    """Test that GPU decoder is accessible via oasr namespace."""

    def test_accessible_from_oasr(self):
        """Functions exported from oasr namespace."""
        assert hasattr(oasr, "ctc_beam_search_decode")
        assert hasattr(oasr, "GpuStreamingDecoder")
        assert hasattr(oasr, "GpuDecoderConfig")
        assert hasattr(oasr, "GpuDecoderResult")


# ---------------------------------------------------------------------------
# Paged memory tests
# ---------------------------------------------------------------------------


@pytest.mark.cuda
class TestPagedMemoryMatchesFlat:
    """The paged workspace must decode identically to the flat one.

    Paged mode is a *storage* choice, so what has to be tested is the
    equivalence, not the decoding: this class used to re-run four flat tests
    with ``use_paged_memory=True`` and assert the expected tokens again, which
    tests the beam search a second time and the paging not at all.  Each test
    below decodes the same input both ways and compares.
    """

    def test_basic_and_batched_agree(self, device):
        V = 5
        logp = _make_logp_gpu(5, V, [1, 0, 2, 0, 3], device)
        seq_lengths = torch.tensor([5], dtype=torch.int32, device=device)
        kw = {"beam_size": 3, "blank_id": 0, "blank_threshold": 1.0, "max_seq_len": 10}
        flat = ctc_beam_search_decode(logp, seq_lengths, **kw)
        paged = ctc_beam_search_decode(logp, seq_lengths, use_paged_memory=True, page_size=4, **kw)
        assert paged.tokens[0][0] == [1, 2, 3]
        assert paged.tokens == flat.tokens

        paths = [[1, 0, 2, 0, 3], [4, 0, 5], [1, 0, 1, 0, 1, 0, 2]]
        logp, seq_lengths = _make_batched_logp_gpu(paths, 6, device)
        kw = {"beam_size": 5, "blank_id": 0, "blank_threshold": 1.0, "max_seq_len": 20}
        flat = ctc_beam_search_decode(logp, seq_lengths, **kw)
        paged = ctc_beam_search_decode(logp, seq_lengths, use_paged_memory=True, page_size=4, **kw)
        assert paged.tokens == flat.tokens

    @pytest.mark.parametrize("page_size", [4, 16])
    def test_a_sequence_spanning_several_pages(self, device, page_size):
        """The page boundary is where a paged walk can lose a prefix."""
        V = 4
        path = [1, 0, 2, 0, 3, 0, 1, 0, 2, 0, 3, 0, 1, 0, 2]
        logp = _make_logp_gpu(len(path), V, path, device)
        seq_lengths = torch.tensor([len(path)], dtype=torch.int32, device=device)
        kw = {"beam_size": 4, "blank_id": 0, "blank_threshold": 1.0, "max_seq_len": 40}
        flat = ctc_beam_search_decode(logp, seq_lengths, **kw)
        paged = ctc_beam_search_decode(
            logp, seq_lengths, use_paged_memory=True, page_size=page_size, **kw
        )
        assert paged.tokens == flat.tokens

    def test_streaming_agrees_with_flat(self, device):
        V = 5
        path = [1, 0, 2, 0, 3]

        def _run(use_paged):
            config = GpuDecoderConfig(
                beam_size=3, blank_id=0, max_seq_len=10, use_paged_memory=use_paged, page_size=4
            )
            decoder = GpuStreamingDecoder(config)
            decoder.init_stream(batch=1, vocab_size=V, device=device)
            for tok in path:
                frame = torch.full((1, 1, V), -1e9, dtype=torch.float32, device=device)
                frame[0, 0, tok] = 0.0
                decoder.decode_chunk(frame)
            return decoder.finalize_stream()

        flat, paged = _run(use_paged=False), _run(use_paged=True)
        assert paged.tokens[0][0] == [1, 2, 3]
        assert paged.tokens == flat.tokens

    def test_reinit_resets_a_paged_stream(self, device):
        """A reused decoder must not carry the previous stream's prefix."""
        V = 5
        decoder = GpuStreamingDecoder(
            GpuDecoderConfig(
                beam_size=3, blank_id=0, max_seq_len=10, use_paged_memory=True, page_size=4
            )
        )
        decoder.init_stream(batch=1, vocab_size=V, device=device)
        decoder.decode_chunk(_make_logp_gpu(3, V, [1, 0, 2], device))
        first = decoder.finalize_stream()

        decoder.init_stream(batch=1, vocab_size=V, device=device)
        decoder.decode_chunk(_make_logp_gpu(3, V, [3, 0, 4], device))
        second = decoder.finalize_stream()

        assert first.tokens[0][0] == [1, 2]
        assert second.tokens[0][0] == [3, 4]

    def test_the_paged_workspace_is_smaller_and_non_empty(self, device):
        """Three separate ``size > 0`` asserts collapsed into the claim that matters:
        paging exists to make the workspace smaller, so *smaller than flat* is
        the property, and it already implies positive."""
        mod = oasr.functionals.ctc_decode._get_ctc_decoder_module()
        batch, beam, vocab, max_seq = 4, 16, 5000, 1024
        flat = mod.ctc_decoder_workspace_size(batch, beam, vocab, max_seq)
        paged = mod.ctc_decoder_paged_workspace_size(batch, beam, vocab, max_seq, 16)
        assert 0 < paged < flat
        assert mod.ctc_decoder_paged_state_size(1, 10, vocab, 200, 16) > 0


class TestCtcStreamingCudaGraphParity:
    """Bit-exact decode parity between the captured-graph and eager paths."""

    def _decode_path(
        self,
        V: int,
        path: list,
        *,
        use_cuda_graphs: bool,
        beam: int = 3,
        max_seq_len: int = 32,
        blank_threshold: float = 0.0,
        device=torch.device("cuda"),
    ):
        """Run a synthetic CTC decode over ``path`` with the given graph mode."""
        cfg = GpuDecoderConfig(
            beam_size=beam, blank_id=0, max_seq_len=max_seq_len, blank_threshold=blank_threshold
        )
        decoder = GpuStreamingDecoder(cfg, use_cuda_graphs=use_cuda_graphs)
        decoder.init_stream(batch=1, vocab_size=V, device=device)
        decoder.decode_chunk(_make_logp_gpu(len(path), V, path, device))
        return decoder.finalize_stream()

    @pytest.mark.parametrize(
        "path",
        [
            [1, 0, 2, 0, 3],
            [0, 0, 1, 0, 0, 2, 3, 0],
            [1, 1, 0, 2, 2, 0, 3],
            [0, 0, 0, 0, 0],  # all-blank chunk
            [1, 2, 3, 4],  # no blanks at all
            [1] * 20,  # repeated non-blank
        ],
    )
    def test_streaming_decode_matches_eager_graph_capture(self, path, device):
        """Decoded tokens / lengths / scores match eager path bit-exactly."""
        V = 6
        r_eager = self._decode_path(
            V, path, use_cuda_graphs=False, blank_threshold=0.0, device=device
        )
        r_graph = self._decode_path(
            V, path, use_cuda_graphs=True, blank_threshold=0.0, device=device
        )
        assert (
            r_eager.tokens == r_graph.tokens
        ), f"path={path}: eager={r_eager.tokens}, graph={r_graph.tokens}"
        torch.testing.assert_close(r_eager.lengths, r_graph.lengths, rtol=0, atol=0)
        torch.testing.assert_close(r_eager.scores, r_graph.scores, rtol=0, atol=0)

    def test_streaming_decode_with_blank_threshold(self, device):
        """Blank-threshold skipping is preserved on the graph path."""
        V = 5
        path = [0, 0, 1, 0, 0, 0, 2, 0, 3, 0, 0]
        r_eager = self._decode_path(
            V, path, use_cuda_graphs=False, blank_threshold=0.5, device=device
        )
        r_graph = self._decode_path(
            V, path, use_cuda_graphs=True, blank_threshold=0.5, device=device
        )
        assert r_eager.tokens == r_graph.tokens

    def test_streaming_decode_multi_chunk_matches_eager(self, device):
        """Decode parity across multiple chunks in one stream."""
        V = 6
        chunks = [
            [1, 0, 2],
            [0, 0, 3, 0],
            [4, 0, 0, 5],
        ]

        def run(use_cuda_graphs: bool):
            cfg = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=32, blank_threshold=0.0)
            decoder = GpuStreamingDecoder(cfg, use_cuda_graphs=use_cuda_graphs)
            decoder.init_stream(batch=1, vocab_size=V, device=device)
            for c in chunks:
                decoder.decode_chunk(_make_logp_gpu(len(c), V, c, device))
            return decoder.finalize_stream()

        r_eager = run(False)
        r_graph = run(True)
        assert r_eager.tokens == r_graph.tokens

    def test_streaming_decode_state_pool_reuse_with_graphs(self, device):
        """Pooled state reuse (same shape) keeps captured graphs valid."""
        V = 5
        cfg = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=32, blank_threshold=0.0)
        decoder = GpuStreamingDecoder(cfg, use_cuda_graphs=True)

        state = decoder.create_state(batch=1, vocab_size=V, device=device)
        decoder.decode_chunk(_make_logp_gpu(4, V, [1, 0, 2, 3], device), state=state)
        r1 = decoder.finalize_stream(state=state)
        assert r1.tokens[0][0] == [1, 2, 3]

        # Reuse the same state — graphs should still be valid.
        decoder.reset_state(state, batch=1, vocab_size=V, device=device)
        decoder.decode_chunk(_make_logp_gpu(4, V, [4, 0, 1, 2], device), state=state)
        r2 = decoder.finalize_stream(state=state)
        assert r2.tokens[0][0] == [4, 1, 2]

    def test_streaming_decode_state_realloc_releases_graphs(self, device):
        """Resetting to a larger shape releases stale graphs and recaptures."""
        cfg = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=32, blank_threshold=0.0)
        decoder = GpuStreamingDecoder(cfg, use_cuda_graphs=True)

        state = decoder.create_state(batch=1, vocab_size=5, device=device)
        decoder.decode_chunk(_make_logp_gpu(3, 5, [1, 0, 2], device), state=state)
        decoder.finalize_stream(state=state)

        # Bigger vocab forces a realloc → graphs released → recaptured.
        decoder.reset_state(state, batch=1, vocab_size=8, device=device)
        decoder.decode_chunk(_make_logp_gpu(4, 8, [3, 0, 5, 7], device), state=state)
        r = decoder.finalize_stream(state=state)
        assert r.tokens[0][0] == [3, 5, 7]


# ---------------------------------------------------------------------------
# Batched streaming decode (decode_chunk_batch) — parity vs per-stream path
# ---------------------------------------------------------------------------


@pytest.mark.cuda
class TestCtcDecoderBatchedChunk:
    """Parity tests for ``GpuStreamingDecoder.decode_chunk_batch``."""

    def _run_per_stream(self, decoder, paths, V, device):
        states = [decoder.create_state(batch=1, vocab_size=V, device=device) for _ in paths]
        for s, path in zip(states, paths):
            decoder.decode_chunk(_make_logp_gpu(len(path), V, path, device), state=s)
        return [decoder.finalize_stream(state=s) for s in states], states

    def _run_batched(self, decoder, paths, V, device):
        # All chunks must share the same T for the batched call; pad with
        # blank where shorter.
        max_T = max(len(p) for p in paths)
        padded = [p + [0] * (max_T - len(p)) for p in paths]
        logp = torch.stack(
            [_make_logp_gpu(max_T, V, p, device).squeeze(0) for p in padded],
            dim=0,
        )  # (N, T, V)
        states = [decoder.create_state(batch=1, vocab_size=V, device=device) for _ in paths]
        decoder.decode_chunk_batch(logp, states)
        return [decoder.finalize_stream(state=s) for s in states], states

    def test_batched_matches_per_stream_no_graphs(self, device):
        V = 6
        cfg = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=20, blank_threshold=0.0)
        paths = [[1, 0, 2, 0, 3], [4, 0, 5, 0, 1], [2, 0, 3, 0, 4]]

        d_per = GpuStreamingDecoder(cfg, use_cuda_graphs=False)
        d_bat = GpuStreamingDecoder(cfg, use_cuda_graphs=False)

        r_per, _ = self._run_per_stream(d_per, paths, V, device)
        r_bat, _ = self._run_batched(d_bat, paths, V, device)

        assert len(r_per) == len(r_bat)
        for a, b in zip(r_per, r_bat):
            assert a.tokens[0][0] == b.tokens[0][0]

    def test_batched_matches_per_stream_with_graphs(self, device):
        V = 6
        cfg = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=20, blank_threshold=0.0)
        paths = [[1, 0, 2], [3, 0, 4], [5, 0, 1], [2, 0, 3]]

        d_per = GpuStreamingDecoder(cfg, use_cuda_graphs=True)
        d_bat = GpuStreamingDecoder(cfg, use_cuda_graphs=True)

        r_per, _ = self._run_per_stream(d_per, paths, V, device)
        r_bat, _ = self._run_batched(d_bat, paths, V, device)

        for a, b in zip(r_per, r_bat):
            assert a.tokens[0][0] == b.tokens[0][0]

    def test_batched_step_counter_advances(self, device):
        V = 5
        # Use the default blank_threshold so the blank frame at t=1 is
        # skipped by the mask path — same behaviour as decode_chunk's
        # eager loop.
        cfg = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=10, blank_threshold=0.98)
        decoder = GpuStreamingDecoder(cfg, use_cuda_graphs=False)
        paths = [[1, 0, 2], [3, 0, 4]]
        _, states = self._run_batched(decoder, paths, V, device)
        # Two non-blank frames per path → step == 2, frame_idx == 3.
        for s in states:
            assert s.step == 2
            assert s.actual_frame_idx == 3

    def test_batched_blank_mask_skips_frames(self, device):
        V = 6
        cfg = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=10, blank_threshold=0.0)
        decoder = GpuStreamingDecoder(cfg, use_cuda_graphs=False)
        paths = [[1, 0, 2, 0, 3], [4, 0, 5, 0, 1]]
        N, T = 2, 5
        # Mask the middle frame for both streams; the path still encodes
        # blank at t=1 and t=3, so the masked-skip mirrors blank behaviour
        # and the final transcript stays the same.
        mask = torch.ones((N, T), dtype=torch.uint8, device="cpu")
        mask[:, 1] = 0
        mask[:, 3] = 0
        logp = torch.stack(
            [_make_logp_gpu(T, V, p, device).squeeze(0) for p in paths],
            dim=0,
        )
        states = [decoder.create_state(batch=1, vocab_size=V, device=device) for _ in paths]
        decoder.decode_chunk_batch(logp, states, is_speech_mask=mask)
        for s, path in zip(states, paths):
            r = decoder.finalize_stream(state=s)
            # Three non-blank frames produce three emit steps.
            assert s.step == 3
            assert r.tokens[0][0] == [path[0], path[2], path[4]]

    def test_batched_single_stream_matches_decode_chunk(self, device):
        V = 5
        cfg = GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=10, blank_threshold=0.0)
        decoder = GpuStreamingDecoder(cfg, use_cuda_graphs=True)
        path = [1, 0, 2, 0, 3]
        # Single-stream batched call should match the well-tested
        # single-state path.
        s_bat = decoder.create_state(batch=1, vocab_size=V, device=device)
        decoder.decode_chunk_batch(_make_logp_gpu(5, V, path, device), [s_bat])
        r_bat = decoder.finalize_stream(state=s_bat)

        s_per = decoder.create_state(batch=1, vocab_size=V, device=device)
        decoder.decode_chunk(_make_logp_gpu(5, V, path, device), state=s_per)
        r_per = decoder.finalize_stream(state=s_per)

        assert r_bat.tokens[0][0] == r_per.tokens[0][0]
        assert s_bat.step == s_per.step


# ---------------------------------------------------------------------------
# Capacity limits and edge rows (audit M18, M19, L2)
# ---------------------------------------------------------------------------


def _peaky_lp(batch: int, frames: int, vocab: int, seed: int) -> torch.Tensor:
    """Random log-probs peaked enough that beams diverge, reorder and shrink --
    which is what hands a paged slot an occupant shorter than its last one."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(batch, frames, vocab, device="cuda", generator=gen)
    return F.log_softmax(logits * 3.0, dim=-1)


def _blank_heavy_lp(batch: int, frames: int, vocab: int, seed: int) -> torch.Tensor:
    """ASR-like log-probs, mostly blank: beams diverge in length, so a slot is
    sometimes handed a hypothesis shorter than the one it held two steps ago."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(batch, frames, vocab, device="cuda", generator=gen)
    logits[:, :, 0] += 2.0
    return F.log_softmax(logits * 2.0, dim=-1)


@pytest.mark.cuda
class TestPagedPageAccounting:
    """A paged slot's previous occupant (two steps back) could hold more pages
    than the prefix that replaced it, and the append installed its new page over
    the first of them without releasing it: the page stayed counted with no table
    entry naming it until the state was reset.  With the default pool a row's
    leaks stayed inside its partition (measured: up to ~400 of 24k pages on 600
    frames), so outputs never showed it -- but the bump allocator had no bound,
    and past the partition is the next row's pages.  What can be checked exactly
    is the accounting: every reference is held by a table entry."""

    @pytest.mark.parametrize("beam", [8, 40], ids=["fused", "legacy"])
    def test_an_offline_decode_holds_no_reference_a_table_does_not(self, device, beam):
        from oasr.functionals.ctc_decode import _get_ctc_decoder_module

        mod = _get_ctc_decoder_module()
        batch, frames, vocab = 3, 600, 60
        lp = _blank_heavy_lp(batch, frames, vocab, seed=beam)
        lens = torch.full((batch,), frames, dtype=torch.int32, device=device)
        ws = torch.empty(
            int(mod.ctc_decoder_paged_workspace_size(batch, beam, vocab, frames, 1)),
            dtype=torch.uint8,
            device=device,
        )
        tokens = torch.empty(batch, beam, frames, dtype=torch.int32, device=device)
        lengths = torch.empty(batch, beam, dtype=torch.int32, device=device)
        scores = torch.empty(batch, beam, dtype=torch.float32, device=device)
        no_times = torch.empty(0, dtype=torch.int32, device=device)
        mod.ctc_beam_search_decode_paged(
            tokens, no_times, lengths, scores, lp, lens, ws, beam, 0, 1.0, 1
        )
        assert mod.ctc_decoder_paged_accounting_error(ws, 0, batch, beam, vocab, frames, 1) == 0

        flat = ctc_beam_search_decode(lp, lens, beam_size=beam, blank_id=0, blank_threshold=1.0)
        paged = ctc_beam_search_decode(
            lp,
            lens,
            beam_size=beam,
            blank_id=0,
            blank_threshold=1.0,
            use_paged_memory=True,
            page_size=1,
        )
        _assert_results_match(flat, paged, f"beam={beam} flat-vs-paged")

    @pytest.mark.parametrize("beam", [8, 40], ids=["fused", "legacy"])
    def test_a_stream_holds_no_reference_a_table_does_not(self, device, beam):
        from oasr.functionals.ctc_decode import _get_ctc_decoder_module

        vocab, cap = 60, 64
        dec = GpuStreamingDecoder(
            GpuDecoderConfig(
                beam_size=beam,
                blank_id=0,
                blank_threshold=1.0,
                max_seq_len=cap,
                use_paged_memory=True,
                page_size=1,
            ),
            use_cuda_graphs=False,
        )
        state = dec.create_state(batch=1, vocab_size=vocab, device=device)
        for c in range(40):
            dec.decode_chunk(_blank_heavy_lp(1, 32, vocab, seed=c), state=state)
        error = _get_ctc_decoder_module().ctc_decoder_paged_accounting_error(
            state.buffer, 1, 1, beam, vocab, cap, 1
        )
        assert error == 0


@pytest.mark.cuda
class TestBeamWidthIsBounded:
    """Beams above 32 take the legacy kernels, whose per-beam state lives in
    shared arrays of 128: 200 overran them and 256 or more never advanced a
    top-K loop, hanging the engine.  Nothing checked the width."""

    @pytest.mark.parametrize("beam", [0, 129, 200, 256])
    def test_the_config_refuses_a_width_the_kernels_cannot_hold(self, beam):
        with pytest.raises(ValueError, match="beam_size"):
            GpuDecoderConfig(beam_size=beam)

    def test_the_launcher_refuses_it_too(self, device):
        lp = _peaky_lp(1, 8, 20, seed=0)
        lens = torch.full((1,), 8, dtype=torch.int32, device=device)
        with pytest.raises(RuntimeError, match=r"outside \[1, 128\]"):
            ctc_beam_search_decode(lp, lens, beam_size=129, blank_id=0)

    @pytest.mark.parametrize("paged", [False, True], ids=["flat", "paged"])
    def test_a_beam_wider_than_the_vocabulary_decodes(self, device, paged):
        """Fewer finite candidates than beam slots: the legacy top-K padded with
        the key a dead beam's candidates carry, so padding won slots and its id
        named a source beam past ``beam`` -- a length read from uninitialised
        shared memory.  Flat returned ``[1]`` for ``[1, 2]``; paged walked a wild
        page index once the workspace had been used before."""
        lp, lens = _make_batched_logp_gpu([[1, 0, 2], [3, 4, 1], [2]], 5, device)
        res = ctc_beam_search_decode(
            lp, lens, beam_size=40, blank_id=0, blank_threshold=0.98, use_paged_memory=paged
        )
        assert [res.tokens[b][0] for b in range(3)] == [[1, 2], [3, 4, 1], [2]]

    def test_the_widest_beam_decodes(self, device):
        lp = _peaky_lp(2, 40, 300, seed=1)
        lens = torch.full((2,), 40, dtype=torch.int32, device=device)
        kw = {"beam_size": 128, "blank_id": 0, "blank_threshold": 1.0, "max_seq_len": 40}
        flat = ctc_beam_search_decode(lp, lens, **kw)
        paged = ctc_beam_search_decode(lp, lens, use_paged_memory=True, **kw)
        _assert_results_match(flat, paged, "beam=128 flat-vs-paged")


def _leave_scores_behind(device, beam, paged):
    """Decode a batch of the same shape first, so the next workspace the caching
    allocator hands out holds real scores: a row that reads before it writes
    then returns them instead of a lucky zero."""
    lp, lens = _make_batched_logp_gpu([[1, 0, 2], [3, 4, 1], [2]], 5, device)
    ctc_beam_search_decode(
        lp, lens, beam_size=beam, blank_id=0, blank_threshold=0.98, use_paged_memory=paged
    )


@pytest.mark.cuda
class TestARowThatDecodesNoFrame:
    """A row whose frames are all blank-skipped, or that has none, never runs the
    first step -- the only writer of its scores -- and returned whatever the
    workspace held.  It now holds the empty hypothesis: log 1 on beam 0."""

    @pytest.mark.parametrize("paged", [False, True], ids=["flat", "paged"])
    @pytest.mark.parametrize("beam", [4, 40], ids=["fused", "legacy"])
    def test_offline(self, device, paged, beam):
        lp, lens = _make_batched_logp_gpu([[1, 0, 2], [0, 0, 0], [3]], 5, device)
        lens[2] = 0
        _leave_scores_behind(device, beam, paged)
        res = ctc_beam_search_decode(
            lp, lens, beam_size=beam, blank_id=0, blank_threshold=0.98, use_paged_memory=paged
        )
        assert res.tokens[0][0] == [1, 2]
        for row in (1, 2):
            assert res.lengths[row].tolist() == [0] * beam
            assert res.scores[row, 0].item() == 0.0
            assert (res.scores[row, 1:] < -1e30).all(), res.scores[row]

    @pytest.mark.parametrize("paged", [False, True], ids=["flat", "paged"])
    def test_a_stream_read_before_its_first_frame(self, device, paged):
        cfg = GpuDecoderConfig(beam_size=4, blank_id=0, max_seq_len=16, use_paged_memory=paged)
        used = GpuStreamingDecoder(cfg)
        used.init_stream(1, 5, device=device)
        used.decode_chunk(_make_logp_gpu(3, 5, [1, 0, 2], device))
        used.finalize_stream()
        del used  # its state buffer, scores written, goes back to the allocator
        dec = GpuStreamingDecoder(
            GpuDecoderConfig(beam_size=4, blank_id=0, max_seq_len=16, use_paged_memory=paged)
        )
        dec.init_stream(1, 5, device=device)
        res = dec.finalize_stream()
        assert res.lengths[0].tolist() == [0, 0, 0, 0]
        assert res.scores[0, 0].item() == 0.0 and (res.scores[0, 1:] < -1e30).all()


@pytest.mark.cuda
class TestBatchedChunksTakeOneRowPerStream:
    """``decode_chunk_batch`` takes one log-prob row per stream, but every path
    read stream ``i``'s rows at ``i .. i + batch - 1``: a batch-2 state read its
    neighbour's row, and the last stream read past the tensor."""

    def test_a_multi_row_state_is_refused(self, device):
        dec = GpuStreamingDecoder(GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=16))
        states = [dec.create_state(batch=2, vocab_size=5, device=device) for _ in range(2)]
        with pytest.raises(ValueError, match="batch-1"):
            dec.decode_chunk_batch(_peaky_lp(2, 4, 5, seed=0), states)

    def test_the_launcher_refuses_it_too(self, device):
        from oasr.functionals.ctc_decode import _get_ctc_decoder_module

        dec = GpuStreamingDecoder(GpuDecoderConfig(beam_size=3, blank_id=0, max_seq_len=16))
        state = dec.create_state(batch=2, vocab_size=5, device=device)
        cpu_i32 = torch.zeros((1,), dtype=torch.int32)
        with pytest.raises(RuntimeError, match="batch-1"):
            _get_ctc_decoder_module().ctc_beam_search_chunk_batched(
                torch.tensor([state.buffer.data_ptr()], dtype=torch.int64),
                _peaky_lp(1, 4, 5, seed=0),
                torch.empty(0, dtype=torch.uint8),
                cpu_i32,
                cpu_i32.clone(),
                3,
                0,
                1.0,
                2,
                5,
                16,
                0,
                16,
                0,
            )


_FAR_ROW_SCRIPT = r"""
import json, sys
import torch, torch.nn.functional as F
from oasr.functionals.ctc_decode import _get_ctc_decoder_module, ctc_beam_search_decode

T, V, beam = 64, 50, int(sys.argv[1])
gen = torch.Generator(device="cuda").manual_seed(0)
row = F.log_softmax(torch.randn(T, V, device="cuda", generator=gen) * 3.0, dim=-1)
# Three rows 2^30 floats apart: row 2 starts at element 2^31, past int32.  The
# launcher takes any strides; the Python wrapper would have packed them.
stride = 1 << 30
storage = torch.empty(2 * stride + T * V, device="cuda")
far = storage.as_strided((3, T, V), (stride, V, 1))
for b in range(3):
    far[b] = row
lens = torch.full((3,), T, dtype=torch.int32, device="cuda")
mod = _get_ctc_decoder_module()
ws = torch.empty(int(mod.ctc_decoder_workspace_size(3, beam, V, T)), dtype=torch.uint8,
                 device="cuda")
tokens = torch.empty(3, beam, T, dtype=torch.int32, device="cuda")
lengths = torch.empty(3, beam, dtype=torch.int32, device="cuda")
scores = torch.empty(3, beam, dtype=torch.float32, device="cuda")
mod.ctc_beam_search_decode(tokens, torch.empty(0, dtype=torch.int32, device="cuda"), lengths,
                           scores, far, lens, ws, beam, 0, 0.98)
got = [tokens[b, 0, : int(lengths[b, 0])].tolist() for b in range(3)]
want = ctc_beam_search_decode(row.unsqueeze(0).contiguous(), lens[:1], beam_size=beam,
                              blank_id=0, blank_threshold=0.98).tokens[0][0]
print(json.dumps([g == want for g in got]))
"""


@pytest.mark.slow
@pytest.mark.cuda
@pytest.mark.parametrize("beam", [4, 40], ids=["fused", "legacy"])
def test_a_row_past_two_to_the_31_elements_reads_its_own_frames(tmp_path, beam):
    """The legacy kernels and the frame selection both of them use computed
    ``bid * batch_stride + t * seq_stride`` in int32: a row starting past 2^31
    elements (~64 x 7000 x 5000 floats) read before the tensor.  8 GiB, in a
    subprocess: a fault there is sticky for the process."""
    import json
    import subprocess
    import sys

    script = tmp_path / "far_row.py"
    script.write_text(_FAR_ROW_SCRIPT)
    proc = subprocess.run(
        [sys.executable, str(script), str(beam)], capture_output=True, text=True, timeout=900
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    assert json.loads(proc.stdout.strip().splitlines()[-1]) == [True, True, True]


# ---------------------------------------------------------------------------
# Fused vs legacy: the same decode through both compiled module variants
#
# The fused single-kernel step replaces the 5-kernel prob-matrix/merge/top-K
# pipeline for ``beam <= 32``.  It is an A/B of one module against another, so
# it lives with the decoder it is an implementation of -- a change to the
# shared beam state breaks both arms and this is where that shows.
# ---------------------------------------------------------------------------


SCORE_FLOOR = -1.0e30  # beams below this are NEG_INF filler


def _make_lp(batch, seq, vocab, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(batch, seq, vocab, device="cuda", generator=gen)
    logits[:, :, 0] += 2.0  # blank-heavy frames, ASR-like
    return F.log_softmax(logits * 2.0, dim=-1)


def _row_repr(tokens_row, scores_row):
    """Order-insensitive representation of one batch row's live beams."""
    live = [
        (tuple(tokens_row[k]), round(scores_row[k].item(), 3))
        for k in range(len(tokens_row))
        if scores_row[k].item() > SCORE_FLOOR
    ]
    return sorted(live)


def _assert_results_match(res_a, res_b, ctx):
    assert res_a.lengths.shape == res_b.lengths.shape, ctx
    batch = res_a.lengths.shape[0]
    for b in range(batch):
        row_a = _row_repr(res_a.tokens[b], res_a.scores[b])
        row_b = _row_repr(res_b.tokens[b], res_b.scores[b])
        assert row_a == row_b, f"{ctx} batch={b}:\n fused={row_a}\nlegacy={row_b}"
        sa = sorted(x.item() for x in res_a.scores[b] if x.item() > SCORE_FLOOR)
        sb = sorted(x.item() for x in res_b.scores[b] if x.item() > SCORE_FLOOR)
        assert sa == pytest.approx(sb, abs=1e-4), f"{ctx} batch={b} scores"


class _ForcedVariant:
    """Context manager that pins the decoder module variant via OASR_CTC_FUSED."""

    def __init__(self, use_fused: bool):
        self._value = "1" if use_fused else "0"
        self._saved = None

    def __enter__(self):
        self._saved = os.environ.get("OASR_CTC_FUSED")
        os.environ["OASR_CTC_FUSED"] = self._value
        return self

    def __exit__(self, *exc):
        if self._saved is None:
            os.environ.pop("OASR_CTC_FUSED", None)
        else:
            os.environ["OASR_CTC_FUSED"] = self._saved
        return False


# Paged cases use short sequences, from when the legacy paged pipeline pushed a
# copy-on-write release while other sub-warps popped (fixed: deferred past the
# last pop) and leaked a page per shrinking slot; the long cases are below.
#: ``(thresh, paged, beam)`` is the axis set: whether the top-K pre-pass runs,
#: which workspace, and whether the beam is under or over the fused cap.  The
#: eleven hand-written rows collapsed to five once the pairs that differed
#: only in ``blank_threshold`` were merged.
OFFLINE_CASES = [
    # (batch, seq, vocab, beam, blank_threshold, paged)
    (2, 80, 1000, 10, 1.0, False),  # no top-K pre-pass, flat
    (4, 200, 5000, 10, 0.95, False),  # pre-pass on, the widest vocab
    (3, 100, 1000, 20, 1.0, False),  # a beam nearer the fused cap
    (2, 48, 1000, 10, 0.95, True),  # pre-pass on, paged
    (1, 64, 5000, 8, 0.95, True),  # paged, wide vocab, single stream
]


@pytest.mark.slow
class TestFusedParityOffline:
    @pytest.mark.parametrize("case", OFFLINE_CASES)
    def test_offline_matches_legacy(self, device, case):
        batch, seq, vocab, beam, thresh, paged = case
        lp = _make_lp(batch, seq, vocab, seed=hash(case) % (2**31))
        seq_lengths = torch.full((batch,), seq, dtype=torch.int32, device=device)
        if batch > 1:
            seq_lengths[1] = max(2, seq // 2)

        kwargs = {
            "beam_size": beam,
            "blank_id": 0,
            "blank_threshold": thresh,
            "max_seq_len": seq,
            "use_paged_memory": paged,
        }
        with _ForcedVariant(use_fused=True):
            res_fused = ctc_beam_search_decode(lp, seq_lengths, **kwargs)
        with _ForcedVariant(use_fused=False):
            res_legacy = ctc_beam_search_decode(lp, seq_lengths, **kwargs)
        _assert_results_match(res_fused, res_legacy, f"offline {case}")


STREAM_CASES = [
    # (vocab, beam, blank_threshold, paged, use_cuda_graphs)
    (1000, 10, 1.0, False, False),
    (1000, 10, 0.95, False, True),
    (5000, 10, 0.95, False, True),
    (512, 16, 1.0, True, False),
    (1000, 8, 0.95, True, True),
]


@pytest.mark.slow
class TestFusedParityStreaming:
    @pytest.mark.parametrize("case", STREAM_CASES)
    def test_streaming_matches_legacy(self, device, case):
        vocab, beam, thresh, paged, graphs = case
        chunk_t, n_chunks = 16, 5
        chunks = [
            _make_lp(1, chunk_t, vocab, seed=(hash(case) + c) % (2**31)) for c in range(n_chunks)
        ]

        results = {}
        for use_fused in (True, False):
            with _ForcedVariant(use_fused=use_fused):
                cfg = GpuDecoderConfig(
                    beam_size=beam,
                    blank_id=0,
                    blank_threshold=thresh,
                    max_seq_len=128,
                    use_paged_memory=paged,
                )
                dec = GpuStreamingDecoder(cfg, use_cuda_graphs=graphs)
                dec.init_stream(1, vocab)
                for chunk in chunks:
                    dec.decode_chunk(chunk)
                results[use_fused] = dec.finalize_stream()
        _assert_results_match(results[True], results[False], f"streaming {case}")


class TestLargeBeamFallback:
    def test_beam_above_fused_cap_uses_legacy_pipeline(self, device):
        """beam > 32 falls back to the legacy kernels inside the default build."""
        lp = _make_lp(2, 40, 500, seed=11)
        seq_lengths = torch.full((2,), 40, dtype=torch.int32, device=device)
        flat = ctc_beam_search_decode(
            lp, seq_lengths, beam_size=40, blank_id=0, blank_threshold=1.0, max_seq_len=40
        )
        paged = ctc_beam_search_decode(
            lp,
            seq_lengths,
            beam_size=40,
            blank_id=0,
            blank_threshold=1.0,
            max_seq_len=40,
            use_paged_memory=True,
        )
        _assert_results_match(flat, paged, "beam=40 flat-vs-paged")


class TestStackRows:
    """Streaming decode stacks each stream's one-row slice back into a batch."""

    def test_consecutive_rows_of_one_tensor_are_a_view(self):
        from oasr.engine.decode.ctc_gpu import stack_rows

        base = torch.randn(5, 3, 7)
        rows = [base[i : i + 1] for i in range(1, 4)]
        got = stack_rows(rows)
        assert torch.equal(got, torch.cat(rows, 0))
        assert got.data_ptr() == base[1].data_ptr()  # no copy

    def test_anything_else_is_concatenated(self):
        from oasr.engine.decode.ctc_gpu import stack_rows

        base = torch.randn(5, 3, 7)
        for rows in (
            [base[2:3], base[1:2]],  # out of order
            [base[0:1], base[2:3]],  # a gap
            [base[0:1], torch.randn(1, 3, 7)],  # another tensor
        ):
            got = stack_rows(rows)
            assert torch.equal(got, torch.cat(rows, 0))
            assert got.data_ptr() not in {r.data_ptr() for r in rows}
