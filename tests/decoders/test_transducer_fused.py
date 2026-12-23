# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""The fused greedy path of ``TransducerDecodeStrategy`` (``oasr/engine/decode/transducer.py``).

What the strategy adds on top of the kernel -- and what these tests hold it to:
every entry point (offline, offline-async, streaming) takes the fused launch when
the model's surface declares the tensors and otherwise runs the op-by-op loop, a
batch that overflows the kernel's emission buffer is re-decoded rather than
truncated, and a weight written after the first decode is not decoded with a
stale copy.  The models come from :mod:`helpers.transducer`: a stateless one whose
exact arithmetic lets "the same transcript as the loop" be literal, and an LSTM one
whose transcript is written into its input.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from helpers.transducer import (
    ScriptedRnnt,
    exact_transducer,
    integer_frames,
    transducer_strategy,
)

import oasr.functionals.transducer as transducer_fn

pytestmark = pytest.mark.cuda

LENGTHS = [24, 17, 0, 1, 24, 9, 13, 2]


def _tokens(outputs):
    return [o.tokens[0] for o in outputs]


def _offline(strat, enc, lengths):
    with torch.no_grad():
        return _tokens(strat.decode_offline(enc, lengths))


def _other_frames(enc):
    """Frames of ``enc``'s shape and dtype, but not its values."""
    return integer_frames(enc.size(0), enc.size(1), enc.dtype, seed=99)


@pytest.fixture(params=[torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def dtype(request):
    return request.param


class TestOffline:
    def test_fused_equals_loop(self, dtype):
        model = exact_transducer(dtype)
        fused, loop = transducer_strategy(model), transducer_strategy(model, fused=False)
        enc = integer_frames(len(LENGTHS), max(LENGTHS), dtype)
        lengths = torch.tensor(LENGTHS, device="cuda")
        assert _offline(fused, enc, lengths) == _offline(loop, enc, lengths)
        assert fused.fused_stats == {"hits": 1, "fallbacks": 0, "overflows": 0}
        assert loop.fused_stats["hits"] == 0

    def test_async_equals_sync(self, dtype):
        model = exact_transducer(dtype, seed=3)
        strat = transducer_strategy(model)
        enc = integer_frames(len(LENGTHS), max(LENGTHS), dtype, seed=4)
        lengths = torch.tensor(LENGTHS, device="cuda")
        with torch.no_grad():
            collect = strat.decode_offline_async(enc, lengths)
            assert collect is not None
            got = _tokens(collect())
        assert got == _offline(transducer_strategy(model, fused=False), enc, lengths)

    def test_async_declines_what_decodes_synchronously(self):
        model = exact_transducer(torch.bfloat16)
        enc = integer_frames(2, 4, torch.bfloat16)
        lengths = torch.tensor([4, 4], device="cuda")
        with torch.no_grad():
            # A batch that asked for word timings reads its emissions after the
            # read-back, so it is not queued; neither is the loop's surface.
            asking = [SimpleNamespace(), SimpleNamespace()]
            assert transducer_strategy(model).decode_offline_async(enc, lengths, asking) is None
            assert (
                transducer_strategy(model, fused=False).decode_offline_async(enc, lengths) is None
            )

    def test_side_stream_equals_main_stream(self, dtype):
        model = exact_transducer(dtype, seed=12)
        enc = integer_frames(len(LENGTHS), max(LENGTHS), dtype, seed=13)
        lengths = torch.tensor(LENGTHS, device="cuda")
        got = {}
        for side in (True, False):
            strat = transducer_strategy(model, side_stream=side)
            with torch.no_grad():
                got[side] = _tokens(strat.decode_offline_async(enc, lengths)())
            assert (strat._side_stream is not None) == side
        assert got[True] == got[False]

    def test_side_stream_waits_for_the_forward(self):
        """The decode reads ``enc_proj``, which the main stream has only queued.

        The main stream is held back on purpose: a side stream that did not wait
        for it would start on a buffer nothing has written yet.  The same shapes
        are decoded once first, from other frames: a first call can load a JIT
        module, which synchronizes the device and hides the window.
        """
        model = exact_transducer(torch.bfloat16, seed=14)
        src = integer_frames(len(LENGTHS), max(LENGTHS), torch.bfloat16, seed=15)
        lengths = torch.tensor(LENGTHS, device="cuda")
        strat = transducer_strategy(model)
        with torch.no_grad():
            strat.decode_offline_async(_other_frames(src), lengths)()
            enc = torch.zeros_like(src)
            torch.cuda._sleep(50_000_000)
            enc.copy_(src)
            got = _tokens(strat.decode_offline_async(enc, lengths)())
        assert got == _offline(transducer_strategy(model, fused=False), src, lengths)

    def test_side_stream_keeps_its_inputs_alive(self):
        """``enc_proj`` dies with the call that made it; its block must not.

        The allocator would hand that block to the next main-stream allocation,
        and the main stream -- held back here, so the side kernel is still
        reading -- would overwrite it.  ``record_stream`` is what defers the reuse.
        """
        model = exact_transducer(torch.bfloat16, seed=16)
        enc = integer_frames(len(LENGTHS), max(LENGTHS), torch.bfloat16, seed=17)
        lengths = torch.tensor(LENGTHS, device="cuda")
        strat = transducer_strategy(model)
        with torch.no_grad():
            strat.decode_offline_async(_other_frames(enc), lengths)()
            torch.cuda._sleep(50_000_000)
            collect = strat.decode_offline_async(enc, lengths)
            scribbles = [torch.full_like(enc, 3) for _ in range(8)]
            got = _tokens(collect())
        del scribbles
        assert got == _offline(transducer_strategy(model, fused=False), enc, lengths)

    def test_overflow_falls_back_to_the_loop(self, monkeypatch):
        # Every step wants to emit: max_sym tokens per frame, past a tiny buffer.
        model = exact_transducer(torch.bfloat16, blank_bias=-64.0)
        strat = transducer_strategy(model)
        enc = integer_frames(3, 10, torch.bfloat16)
        lengths = torch.tensor([10, 4, 7], device="cuda")
        monkeypatch.setattr(transducer_fn, "transducer_greedy_capacity", lambda frames: 5)
        got = _offline(strat, enc, lengths)
        assert got == _offline(transducer_strategy(model, fused=False), enc, lengths)
        assert [len(h) for h in got] == [30, 12, 21]
        assert strat.fused_stats["overflows"] == 1

    def test_weights_written_after_first_decode_are_used(self):
        model = exact_transducer(torch.bfloat16)
        strat = transducer_strategy(model)
        enc = integer_frames(4, 16, torch.bfloat16, seed=6)
        lengths = torch.tensor([16, 16, 9, 12], device="cuda")
        before = _offline(strat, enc, lengths)
        with torch.no_grad():
            model.joiner.output_linear.weight.neg_()  # in place: same tensor, new version
        after = _offline(strat, enc, lengths)
        assert after == _offline(transducer_strategy(model, fused=False), enc, lengths)
        assert after != before


class TestFallsBack:
    def test_fp32_runs_the_loop(self):
        model = exact_transducer(torch.float32)
        strat = transducer_strategy(model)
        enc = integer_frames(2, 6, torch.float32)
        lengths = torch.tensor([6, 3], device="cuda")
        got = _offline(strat, enc, lengths)
        assert got == _offline(transducer_strategy(model, fused=False), enc, lengths)
        assert strat.fused_stats["hits"] == 0 and strat._fused_weights is None

    def test_a_surface_without_the_tensors_is_never_fused(self):
        model = exact_transducer(torch.bfloat16)
        model.joiner.additive_tensors = lambda: None  # e.g. a non-additive joint
        strat = transducer_strategy(model)
        enc = integer_frames(2, 6, torch.bfloat16)
        lengths = torch.tensor([6, 3], device="cuda")
        _offline(strat, enc, lengths)
        assert not strat._fused_enabled and strat.fused_stats["hits"] == 0

    def test_async_declines_an_undeclared_predictor_before_any_work(self):
        """A predictor that declares neither surface has no fused decode.

        The async entry used to project the encoder output and build an initial
        state before the launch rejected that state, every batch, and the loop
        then computed both again.  It asks the surfaces first and latches.
        """
        model = exact_transducer(torch.bfloat16)
        model.decoder.stateless_tensors = lambda: None
        projected = []
        model.joiner.encoder_proj.register_forward_hook(lambda *_: projected.append(1))
        strat = transducer_strategy(model)
        enc = integer_frames(2, 6, torch.bfloat16)
        lengths = torch.tensor([6, 3], device="cuda")
        with torch.no_grad():
            for _ in range(3):
                assert strat.decode_offline_async(enc, lengths) is None
        assert not projected and not strat._fused_enabled and not strat._lstm_enabled
        assert strat.fused_stats == {"hits": 0, "fallbacks": 0, "overflows": 0}


class TestBuiltInInferenceMode:
    """Such a model's tensors keep no version counter, and raise when asked for it."""

    def test_stateless(self, dtype):
        with torch.inference_mode():
            model = exact_transducer(dtype)
        strat = transducer_strategy(model)
        enc = integer_frames(len(LENGTHS), max(LENGTHS), dtype)
        lengths = torch.tensor(LENGTHS, device="cuda")
        got = _offline(strat, enc, lengths)
        assert got == _offline(transducer_strategy(model, fused=False), enc, lengths)
        assert strat.fused_stats["hits"] == 1

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32], ids=["fp16", "fp32"])
    def test_lstm(self, dtype):
        with torch.inference_mode():
            rnnt = ScriptedRnnt(dtype, vocab=512)
        script = rnnt.script(5, 12)
        enc, lengths = rnnt.frames(script), torch.full((5,), 12, device="cuda")
        want = rnnt.transcript(script, [12] * 5)[0]
        strat = transducer_strategy(rnnt.model)
        assert any(want) and [_offline(strat, enc, lengths) for _ in range(2)] == [want] * 2
        assert strat.fused_stats["hits"] == (2 if dtype == torch.float16 else 0)


def _stream(strat, streams, splits):
    """Feed every stream its chunks tick by tick; return the final tokens."""
    reqs = {rid: SimpleNamespace(request_id=rid) for rid in streams}
    for req in reqs.values():
        strat.create_session(req)
    bounds = {rid: [0] + list(splits[rid]) for rid in streams}
    ticks = max(len(b) - 1 for b in bounds.values())
    with torch.no_grad():
        for k in range(ticks):
            ready = {
                rid: streams[rid][:, bounds[rid][k] : bounds[rid][k + 1]]
                for rid in streams
                if k + 1 < len(bounds[rid])
            }
            strat.decode_streaming_batch([reqs[r] for r in ready], ready)
    return {rid: strat.finalize(req).tokens[0] for rid, req in reqs.items()}


class TestStreaming:
    def test_fused_equals_loop_across_mixed_chunk_groups(self, dtype):
        model = exact_transducer(dtype, seed=8)
        enc = integer_frames(3, 24, dtype, seed=9)
        streams = {f"s{i}": enc[i : i + 1] for i in range(3)}
        # Different chunk lengths in one tick land in different groups.
        splits = {"s0": [8, 16, 24], "s1": [5, 16, 24], "s2": [8, 13, 24]}
        fused = _stream(transducer_strategy(model), streams, splits)
        loop = _stream(transducer_strategy(model, fused=False), streams, splits)
        assert fused == loop

    def test_streaming_equals_offline(self, dtype):
        model = exact_transducer(dtype, seed=10)
        enc = integer_frames(1, 24, dtype, seed=11)
        strat = transducer_strategy(model)
        streamed = _stream(strat, {"s": enc}, {"s": [1, 7, 8, 20, 24]})["s"]
        assert streamed == _offline(transducer_strategy(model), enc, torch.tensor([24]).cuda())[0]
        assert strat.fused_stats["hits"] == 5


class TestLstmPredictor:
    """NeMo's RNN-T: the same entry points, one cooperative launch each."""

    B, T = 21, 36

    @pytest.fixture(scope="class")
    def rnnt(self):
        return ScriptedRnnt(torch.float16)

    @pytest.fixture
    def batch(self, rnnt):
        """``(encoder output, lengths, transcript)`` of a ragged batch."""
        script = rnnt.script(self.B, self.T)
        lengths = [self.T - (5 * b) % self.T for b in range(self.B)]
        want, _frames = rnnt.transcript(script, lengths)
        return rnnt.frames(script), torch.tensor(lengths, device="cuda"), want

    def test_offline(self, rnnt, batch):
        enc, lengths, want = batch
        strat = transducer_strategy(rnnt.model)
        assert _offline(strat, enc, lengths) == want
        assert strat.fused_stats == {"hits": 1, "fallbacks": 0, "overflows": 0}
        assert _offline(transducer_strategy(rnnt.model, fused=False), enc, lengths) == want

    def test_the_start_state_does_not_depend_on_the_batch(self, rnnt):
        """Computed at the batch's own width it does, from 16 rows up: a GEMM picks its
        kernel by its rows."""
        strat = transducer_strategy(rnnt.model)
        with torch.no_grad():
            one, one_proj = strat._init_state(1, rnnt.device)
            many, many_proj = strat._init_state(33, rnnt.device)
        rows = [x.movedim(-2, 0) for x in (*many, many_proj)]
        for got, want in zip(rows, (*one, one_proj)):
            assert got.size(0) == 33 and torch.equal(got, want.movedim(-2, 0).expand_as(got))

    def test_the_start_state_is_kept_until_a_weight_changes(self, monkeypatch):
        """Every stream starts from it, so it is computed once -- and again when a
        weight it came from is written in place or replaced."""
        rnnt = ScriptedRnnt(torch.float16, vocab=64, dim=64)
        decoder, runs = rnnt.model.decoder, []
        step = decoder.init_state
        monkeypatch.setattr(decoder, "init_state", lambda n, d: runs.append(n) or step(n, d))
        strat = transducer_strategy(rnnt.model)
        first, first_proj = strat._init_state(1, rnnt.device)
        strat._init_state(5, rnnt.device)
        assert runs == [1]

        def fresh():
            state, proj = strat._init_state(1, rnnt.device)
            want, want_proj = transducer_strategy(rnnt.model)._init_state(1, rnnt.device)
            assert all(torch.equal(a, b) for a, b in zip((*state, proj), (*want, want_proj)))
            return state, proj

        with torch.no_grad():
            decoder.lstm.bias_ih_l0.add_(1.0)
        state, _proj = fresh()
        assert not torch.equal(state[1], first[1])
        projection = rnnt.model.joiner.decoder_proj
        projection.weight = torch.nn.Parameter(projection.weight * 2)
        _state, proj = fresh()
        assert not torch.equal(proj, first_proj)
        assert runs == [1] * 5  # the first, and twice the kept one and the fresh strategy's

    def test_async_is_queued_on_the_main_stream(self, rnnt, batch):
        """The launch takes every SM, so it has no use for the side stream -- and the
        call returns with the main stream still held back, or it would be the host
        waiting for the encoder."""
        enc, lengths, want = batch
        strat = transducer_strategy(rnnt.model)
        with torch.no_grad():
            strat.decode_offline_async(enc.flip(0), lengths)()  # loads what a first call loads
            late = torch.zeros_like(enc)
            torch.cuda._sleep(200_000_000)
            late.copy_(enc)
            collect = strat.decode_offline_async(late, lengths)
            queued = not torch.cuda.current_stream().query()
            got = _tokens(collect())
        assert queued and got == want
        assert strat._side_stream is None
        assert strat.fused_stats == {"hits": 2, "fallbacks": 0, "overflows": 0}

    def test_overflow_falls_back_to_the_loop(self, rnnt, batch, monkeypatch):
        enc, lengths, want = batch
        strat = transducer_strategy(rnnt.model)
        monkeypatch.setattr(transducer_fn, "transducer_greedy_capacity", lambda frames: 2)
        with torch.no_grad():
            got = _tokens(strat.decode_offline_async(enc, lengths)())
        assert got == want
        # The queued decode, and the one the re-decode tried again.
        assert strat.fused_stats["overflows"] == 2

    def test_weights_written_after_first_decode_are_used(self, batch):
        rnnt = ScriptedRnnt(torch.float16)
        enc, lengths, want = batch
        strat = transducer_strategy(rnnt.model)
        assert _offline(strat, enc, lengths) == want
        with torch.no_grad():
            rnnt.model.joiner.head.bias[rnnt.blank] = 100.0  # nothing beats blank now
        assert _offline(strat, enc, lengths) == [[] for _ in range(self.B)]

    def test_a_shape_outside_the_kernels_scope_runs_the_loop(self):
        """A joiner dim that is not a multiple of 16: declined once, then never asked."""
        rnnt = ScriptedRnnt(torch.float16, vocab=512, dim=648)
        script = rnnt.script(5, 12)
        enc, lengths = rnnt.frames(script), torch.full((5,), 12, device="cuda")
        strat = transducer_strategy(rnnt.model)
        with torch.no_grad():
            assert strat.decode_offline_async(enc, lengths) is None
        assert not strat._lstm_enabled
        want = rnnt.transcript(script, [12] * 5)[0]
        assert any(want) and _offline(strat, enc, lengths) == want
        assert strat.fused_stats["hits"] == 0

    def test_streaming_cohorts_of_any_width(self, rnnt):
        """Streams that end at different ticks, so the cohort shrinks from 11 to 1."""
        streams, splits, want = {}, {}, {}
        for i in range(11):
            ticks = 1 + i % 9
            script = rnnt.script(1, 4 * ticks)
            streams[f"s{i}"] = rnnt.frames(script)
            splits[f"s{i}"] = range(4, 4 * ticks + 1, 4)
            want[f"s{i}"] = rnnt.transcript(script, [4 * ticks])[0][0]
        strat = transducer_strategy(rnnt.model)
        assert _stream(strat, streams, splits) == want
        assert strat.fused_stats == {"hits": 9, "fallbacks": 0, "overflows": 0}

    @pytest.mark.parametrize("fused", [True, False], ids=["kernel", "loop"])
    def test_prewarm_captures_only_what_will_replay(self, rnnt, monkeypatch, fused):
        """A graph per cohort width is for the loop; the kernel serves every width
        without one, and its warm-up only has to load it."""
        monkeypatch.setattr(rnnt.model.encoder, "output_size", rnnt.dim, raising=False)
        strat = transducer_strategy(rnnt.model, fused=fused)
        strat._loop_graphs_enabled = True
        strat.prewarm_streaming([1, 2, 6], frames=4)
        if fused:
            assert strat._loop_graphs is None and strat.fused_stats["hits"] == 3
        else:
            assert strat._loop_graphs.num_captured == 3 and strat.fused_stats["hits"] == 0
        strat.release_graphs()
