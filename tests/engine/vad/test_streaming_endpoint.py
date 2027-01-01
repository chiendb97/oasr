# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""A stream ends at its endpoint, however fast its audio arrived.

A waveform detector reads the audio as it arrives and the encoder a stride of it
per tick, so a stream fed faster than it was spoken is judged seconds ahead of
its transcript.  The endpoint used to finish such a stream on the spot, with
whatever had been encoded by then: for a recording sent at once, nothing.  An
endpoint is a place in the audio, and that is what is pinned here:

* the transcript reaches it and stops there, at any pacing and in either order of
  the step;
* nothing past it leaves an event, a segment or an error on the stream;
* the output says where it is, so that the rest can be sent in a new stream.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, List, Optional

import pytest
import torch
from helpers.audio import SR, hiss, speech_corpus, tone

from oasr.engine import metrics as m
from oasr.engine.config import EngineConfig
from oasr.engine.executor.streaming import StreamingExecutor
from oasr.engine.input_processor import InputProcessor
from oasr.engine.request import DecodingOptions, Request, RequestOutput
from oasr.engine.scheduler import Scheduler
from oasr.engine.vad_stage import AUDIO_SLICE_S, StreamingVadStage
from oasr.vad import VadConfig

CPU = torch.device("cpu")

#: Samples per call: all of it, the faster-than-spoken middle, real time at a
#: 100 ms tick, and a size that is no whole number of anything.
PACINGS = {"at once": None, "1 s": SR, "100 ms": SR // 10, "ragged": 3333}
pacings = pytest.mark.parametrize("chunk", PACINGS.values(), ids=PACINGS)


def chunks(wav: torch.Tensor, size: Optional[int]) -> List[torch.Tensor]:
    return list(wav.split(size or int(wav.numel())))


def stage(mode: str = "endpoint", **kw) -> StreamingVadStage:
    cfg = VadConfig(backend="energy", mode=mode, sample_rate=SR, **kw).resolve("streaming")
    return StreamingVadStage(cfg, seconds_per_frame=cfg.hop_ms / 1000.0, device=CPU)


# ---------------------------------------------------------------------------
# The stage: where the endpoint is, and what it leaves behind
# ---------------------------------------------------------------------------


class TestTheEndpointIsAPlaceInTheAudio:
    #: Two utterances.  The default 1 s of silence ends the first at 3 s.
    AUDIO = staticmethod(lambda: torch.cat([tone(2.0), hiss(3.0), tone(1.0), hiss(3.0)]))

    @staticmethod
    def drive(st: StreamingVadStage, wav: torch.Tensor, chunk: Optional[int], **options) -> None:
        st.open("r", **options)
        for piece in chunks(wav, chunk):
            st.feed_audio("r", piece)
            st.advance_audio([SimpleNamespace(request_id="r")])

    @pacings
    def test_it_does_not_move_with_the_pacing(self, chunk):
        st = stage()
        self.drive(st, self.AUDIO(), chunk)
        decision = st.endpointed("r")
        assert decision is not None and decision.reason == "rule2"
        # One analysis frame is 25 ms, 15 of them past its hop.
        assert st.audio_end("r") / SR == pytest.approx(decision.time + 0.015)
        assert decision.time == pytest.approx(3.0, abs=0.03)

    @pacings
    def test_nothing_past_it_is_reported(self, chunk):
        """A burst used to hang the whole recording's events on the first transcript."""
        st = stage()
        self.drive(st, self.AUDIO(), chunk)
        assert [e.kind for e in st.drain_events("r")] == ["speech_started", "speech_stopped"]
        assert "r" not in st._audio and st.state("r").carry is None, "still holds its audio"
        assert st.classified_until("r") == pytest.approx(st.endpointed("r").time)
        events, segments = st.finish("r")
        assert not events and len(segments) == 1

    @pytest.mark.parametrize("mode", ["observe", "segment"])
    def test_a_request_can_ask_for_one_in_any_mode(self, mode):
        st = stage(mode)
        self.drive(st, self.AUDIO(), None, endpoint=True, endpoint_silence_ms=500)
        assert st.audio_end("r") / SR == pytest.approx(2.5, abs=0.05)

    @pacings
    def test_speech_later_in_a_burst_does_not_cancel_a_start_timeout(self, chunk):
        """The timeout had run out before it."""
        st = stage(speech_start_timeout_s=1.0)
        # Opens loud enough to set the detector's reference, too briefly to be speech.
        wav = torch.cat([tone(0.05), hiss(2.0), tone(2.0)])
        self.drive(st, wav, chunk)
        assert st.endpointed("r").reason == "speech_start_timeout"
        assert st.endpointed("r").time == pytest.approx(1.0, abs=0.02)
        assert not any(st.finish("r")), "speech the stream never reached"

    def test_a_length_cap_cuts_where_it_falls(self):
        st = stage()
        self.drive(st, tone(23.0), None)
        assert st.endpointed("r").reason == "rule3"
        assert st.audio_end("r") / SR == pytest.approx(20.0, abs=0.03)
        _events, segments = st.finish("r")
        assert segments[-1].end == pytest.approx(20.0 + st.pad_seconds, abs=0.03)

    def test_a_recording_is_read_in_pieces_and_no_further(self):
        st = stage()
        widths = []
        detect = st.detector.detect_streaming
        st._detector.detect_streaming = lambda wav, *a: widths.append(wav.size(1)) or detect(
            wav, *a
        )
        self.drive(st, torch.cat([tone(7.0), hiss(60.0)]), None)
        assert st.audio_end("r") / SR == pytest.approx(8.0, abs=0.03)
        assert len(widths) == 2 and max(widths) < (AUDIO_SLICE_S + 0.1) * SR

    def test_a_stream_without_one_is_judged_whole(self):
        """Its audio is all its own: the gate reads the verdicts ahead of the encoder."""
        st = stage("segment")
        calls = []
        detect = st.detector.detect_streaming
        st._detector.detect_streaming = lambda *a: calls.append(1) or detect(*a)
        wav = self.AUDIO()
        self.drive(st, wav, None)
        assert len(calls) == 1 and st.audio_end("r") is None
        assert st.classified_until("r") == pytest.approx(wav.numel() / SR, abs=0.03)
        assert len(st.finish("r")[1]) == 2

    def test_a_detector_call_that_fails_costs_no_audio(self):
        st = stage()
        detect, failures = st.detector.detect_streaming, [RuntimeError("once")]

        def flaky(*args):
            if failures:
                raise failures.pop()
            return detect(*args)

        st._detector.detect_streaming = flaky
        st.open("r")
        st.feed_audio("r", self.AUDIO())
        with pytest.raises(RuntimeError, match="once"):
            st.advance_audio([SimpleNamespace(request_id="r")])
        st.advance_audio([SimpleNamespace(request_id="r")])
        assert st.endpointed("r").time == pytest.approx(3.0, abs=0.03)

    def test_one_stream_ending_leaves_the_others_theirs(self):
        st = stage("observe")
        reqs = [SimpleNamespace(request_id=rid) for rid in ("ends", "goes on")]
        st.open("ends", endpoint=True)
        st.open("goes on")
        wav = self.AUDIO()
        for req in reqs:
            st.feed_audio(req.request_id, wav)
        st.advance_audio(reqs)
        assert st.audio_end("ends") is not None and st.audio_end("goes on") is None
        assert len(st.finish("ends")[1]) == 1 and len(st.finish("goes on")[1]) == 2


# ---------------------------------------------------------------------------
# The input processor: ending a stream's audio at a sample
# ---------------------------------------------------------------------------


class TestEndStreamingAudio:
    """What is left is the stream its caller would have made by closing it there."""

    CUT = 20000

    @staticmethod
    def processor(**overrides) -> InputProcessor:
        return InputProcessor(EngineConfig(ckpt_dir="x", device="cpu", **overrides), CPU)

    @staticmethod
    def request(proc: InputProcessor, pieces: List[torch.Tensor], *, close: bool) -> Request:
        req = Request(request_id="r", streaming=True)
        proc.prepare_streaming(req)
        for i, piece in enumerate(pieces):
            proc.append_streaming_chunk(req, piece, is_last=close and i == len(pieces) - 1)
        return req

    @staticmethod
    def queued(req: Request) -> torch.Tensor:
        return torch.cat(list(req.audio_chunks)) if req.audio_chunks else torch.zeros(0)

    def assert_same_stream(self, got: Request, want: Request) -> None:
        assert torch.equal(self.queued(got), self.queued(want))
        for name in ("samples_enqueued", "audio_samples", "num_frames", "audio_final"):
            assert getattr(got, name) == getattr(want, name), name

    @pytest.mark.parametrize("closed", [False, True], ids=["open", "closed by its caller"])
    @pytest.mark.parametrize("pad", [True, False], ids=["closing silence", "none"])
    @pytest.mark.parametrize("size", [None, 1600, 4000, 3333])
    def test_it_is_the_stream_closed_there(self, size, pad, closed):
        proc = self.processor(finalize_silence_pad=pad)
        wav = torch.randn(48000)
        req = self.request(proc, chunks(wav, size), close=closed)
        proc.end_streaming_audio(req, self.CUT)
        assert req.audio_ended and req.audio_samples == self.CUT
        self.assert_same_stream(req, self.request(proc, [wav[: self.CUT]], close=True))

    @pytest.mark.parametrize("at", [CUT, CUT + 1, 10**9])
    def test_a_stream_its_caller_closed_first_is_left_alone(self, at):
        proc = self.processor()
        wav = torch.randn(self.CUT)
        req = self.request(proc, [wav], close=True)
        proc.end_streaming_audio(req, at)
        assert not req.audio_ended, "the caller closed it, not the engine"
        self.assert_same_stream(req, self.request(proc, [wav], close=True))

    def test_audio_already_read_is_not_taken_back(self):
        proc = self.processor()
        req = self.request(proc, chunks(torch.randn(48000), 16000), close=False)
        proc.extract_streaming_batch([req])
        taken = req.samples_taken
        assert 0 < taken < 48000
        proc.end_streaming_audio(req, taken - 100)
        assert req.audio_samples == taken and req.audio_final
        assert not self.queued(req).any(), "only the closing silence is left"


# ---------------------------------------------------------------------------
# The executor: everything but the encoder and the decoder is the real thing
# ---------------------------------------------------------------------------

#: A Conformer-shaped streaming geometry over 10 ms input frames.
WINDOW, STRIDE, SUBSAMPLING = 67, 64, 4
#: Loudest log-mel bin above which an input frame is the tone: 13.8 at the least,
#: where the hiss reaches 12.1.
VOICED = 13.0


class _Encoder:
    """One blank posterior per 40 ms, high where there is no tone."""

    decoding_window, stride = WINDOW, STRIDE

    def __init__(self, cache_windows: Optional[int] = None) -> None:
        self.cache_windows = cache_windows
        self.windows = 0

    def allocate_streams(self, reqs: List[Request]) -> None:
        pass

    def free_stream(self, req: Request) -> None:
        pass

    def reset_stream(self, req: Request) -> None:
        req.offset = 0

    def forward_streaming_step(self, reqs: List[Request]) -> Dict[str, torch.Tensor]:
        out = {}
        for req in reqs:
            left = req.feature_frames - req.feature_cursor
            last = req.audio_final and not req.has_pending_audio and left <= WINDOW
            if self.cache_windows is not None and self.windows >= self.cache_windows:
                req.cache_exhausted = True
                continue
            self.windows += 1
            span = req.feature_buffer[req.feature_cursor :][: left if last else STRIDE]
            voiced = (span.amax(dim=1) > VOICED).float().split(SUBSAMPLING)
            speech = torch.stack([part.mean() for part in voiced]).clamp(0.01, 0.99)
            out[req.request_id] = torch.stack([1.0 - speech, speech], dim=-1).log()[None]
            req.offset += STRIDE // SUBSAMPLING
            req.feature_cursor += left if last else STRIDE
        return out


class _Decoder:
    """A word for every half second of tone the encoder was handed."""

    def __init__(self) -> None:
        self.frames: Dict[str, int] = {}

    def create_session(self, req: Request) -> None:
        self.frames[req.request_id] = 0

    def free_session(self, req: Request) -> None:
        self.frames.pop(req.request_id, None)

    def _output(self, req: Request, finished: bool) -> RequestOutput:
        said = round(self.frames[req.request_id] * 0.04 / 0.5)
        return RequestOutput(
            request_id=req.request_id,
            text=" ".join(["la"] * said),
            tokens=[[1] * said],
            finished=finished,
        )

    def decode_streaming_batch(self, reqs, log_probs) -> List[RequestOutput]:
        forwarded = [r for r in reqs if r.request_id in log_probs]
        for req in forwarded:
            speech = log_probs[req.request_id].exp()[0, :, 1]
            self.frames[req.request_id] += int((speech > 0.5).sum())
        return [self._output(r, False) for r in forwarded]

    def finalize_streaming(self, req: Request) -> RequestOutput:
        return self._output(req, False)

    def finalize_streaming_each(self, reqs) -> List[RequestOutput]:
        return [self._output(r, True) for r in reqs]

    def fill_nbest_texts(self, req: Request, out: RequestOutput) -> None:
        pass


class _Pool:
    """A streaming pool on the CPU, stepped by hand."""

    def __init__(
        self,
        *,
        vad: Optional[StreamingVadStage],
        pipelined: bool = True,
        cache_windows: Optional[int] = None,
    ) -> None:
        config = EngineConfig(ckpt_dir="x", device="cpu", dtype=torch.float32, max_batch_size=4)
        assert (config.decoding_window, config.stride) == (WINDOW, STRIDE)
        self.ex = StreamingExecutor(
            scheduler=Scheduler(config),
            input_processor=InputProcessor(config, CPU),
            model_runner=_Encoder(cache_windows),
            output_processor=_Decoder(),
            config=config,
            device=CPU,
            metrics=m.build_metrics(enabled=True),
            vad_stage=vad,
        )
        self.ex._lookahead = pipelined
        self.outputs: Dict[str, List[RequestOutput]] = {}

    def open(self, rid: str, audio: Optional[torch.Tensor] = None, **decoding) -> None:
        self.outputs[rid] = []
        options = DecodingOptions(**decoding) if decoding else None
        self.ex.admit(Request(request_id=rid, streaming=True, audio=audio, decoding=options))

    def step(self) -> None:
        for out in self.ex.step():
            self.outputs[out.request_id].append(out)

    def final(self, rid: str) -> Optional[RequestOutput]:
        done = [o for o in self.outputs[rid] if o.finished]
        assert len(done) <= 1, "a stream finished twice"
        return done[0] if done else None

    def drain(self, *rids: str) -> List[RequestOutput]:
        for _ in range(500):
            if all(self.final(rid) for rid in rids):
                return [self.final(rid) for rid in rids]
            self.step()
        raise AssertionError("the stream never finished")

    def send(self, rid: str, wav: torch.Tensor, chunk: Optional[int], **decoding) -> RequestOutput:
        """One chunk per step, as its caller would: until it has heard the final."""
        self.open(rid, **decoding)
        pieces = chunks(wav, chunk)
        for i, piece in enumerate(pieces):
            self.ex.feed_chunk(rid, piece, is_last=i == len(pieces) - 1)
            self.step()
            if self.final(rid):
                return self.final(rid)
        return self.drain(rid)[0]

    def counter(self, name: str) -> float:
        return self.ex._metrics.snapshot()["counters"].get(name, 0.0)


orders = pytest.mark.parametrize("pipelined", [True, False], ids=["pipelined", "serial"])


class TestAStreamEndsAtItsEndpoint:
    #: Two utterances, of four words and of two; 1 s of silence ends each.
    AUDIO = staticmethod(lambda: torch.cat([tone(2.0), hiss(3.0), tone(1.0), hiss(3.0)]))

    def assert_first_utterance(self, out: RequestOutput, at: float = 3.0) -> None:
        assert out.text == "la la la la", "the transcript stops short of the endpoint"
        assert (out.endpoint_reason, out.finish_reason) == ("rule2", "stop")
        assert out.audio_read == pytest.approx(at, abs=0.05)

    @orders
    @pacings
    def test_the_transcript_reaches_it_at_any_pacing(self, chunk, pipelined):
        pool = _Pool(vad=stage(), pipelined=pipelined)
        out = pool.send("r", self.AUDIO(), chunk)
        self.assert_first_utterance(out)
        events = [e.kind for o in pool.outputs["r"] for e in o.speech_events or ()]
        assert events == ["speech_started", "speech_stopped"]
        assert len(out.segments) == 1
        assert pool.counter(m.ENDPOINTS) == 1

    @orders
    def test_a_waveform_attached_at_admission_is_no_different(self, pipelined):
        pool = _Pool(vad=stage(), pipelined=pipelined)
        pool.open("r", audio=self.AUDIO())
        self.assert_first_utterance(pool.drain("r")[0])

    @pytest.mark.parametrize("mode", ["endpoint", "observe", "segment"])
    @pacings
    def test_a_single_utterance_request_ends_there_in_any_mode(self, chunk, mode):
        pool = _Pool(vad=stage(mode))
        out = pool.send("r", self.AUDIO(), chunk, single_utterance=True, endpoint_silence_ms=500)
        self.assert_first_utterance(out, at=2.5)

    @orders
    def test_what_is_sent_after_it_is_ignored(self, pipelined):
        """The caller learns of the endpoint from the final output, some steps later."""
        pool = _Pool(vad=stage(), pipelined=pipelined)
        pool.open("r")
        pool.ex.feed_chunk("r", self.AUDIO())
        pool.step()
        assert pool.final("r") is None, "nothing was encoded yet"
        for last in (False, True, True):
            pool.ex.feed_chunk("r", tone(1.0), is_last=last)
            pool.step()
        self.assert_first_utterance(pool.drain("r")[0])
        assert pool.ex._vad._audio == {}
        with pytest.raises(KeyError):
            pool.ex.feed_chunk("r", tone(1.0))

    @pacings
    @pytest.mark.parametrize("backend", ["energy", "ctc_blank"])
    def test_the_rest_is_the_next_stream(self, backend, chunk):
        """``audio_read`` is where the transcript ends, whichever kind of detector ended it."""
        if backend == "energy":
            vad = stage()
        else:
            cfg = VadConfig(backend=backend, mode="endpoint", sample_rate=SR).resolve("streaming")
            vad = StreamingVadStage(
                cfg, seconds_per_frame=0.04, device=CPU, detector_kwargs={"blank_id": 0}
            )
        pool = _Pool(vad=vad)
        wav, outs = self.AUDIO(), []
        while wav.numel() > SR // 2:
            outs.append(pool.send(f"turn {len(outs)}", wav, chunk))
            wav = wav[round(outs[-1].audio_read * SR) :]
        assert [o.text for o in outs if o.text] == ["la la la la", "la la"]
        # Every second of it read once, though most of it was sent twice.
        assert pool.counter(m.AUDIO_SECONDS) == pytest.approx(sum(o.audio_read for o in outs))
        assert sum(o.audio_read for o in outs) == pytest.approx(9.0, abs=0.5)

    def test_a_stream_its_caller_closes_first_has_no_endpoint(self):
        pool = _Pool(vad=stage())
        wav = torch.cat([tone(2.0), hiss(0.6)])
        out = pool.send("r", wav, None)
        assert out.text == "la la la la" and out.audio_read == wav.numel() / SR
        assert out.endpoint_reason is None and pool.counter(m.ENDPOINTS) == 0

    def test_a_cache_that_fills_first_ends_it_there(self):
        """The transcript never reached the endpoint, so the endpoint did not end it."""
        pool = _Pool(vad=stage(), cache_windows=2)
        out = pool.send("r", self.AUDIO(), None)
        assert (out.finish_reason, out.endpoint_reason) == ("length", None)
        assert out.audio_read == pytest.approx(2 * STRIDE / 100)
        assert out.text == "la la la", "1.28 s of the tone"

    def test_a_stream_beside_it_is_not_cut(self):
        pool = _Pool(vad=stage("observe"))
        pool.open("ends", single_utterance=True)
        pool.open("goes on")
        for rid in ("ends", "goes on"):
            pool.ex.feed_chunk(rid, self.AUDIO(), is_last=True)
        ends, goes_on = pool.drain("ends", "goes on")
        self.assert_first_utterance(ends)
        assert goes_on.text == "la la la la la la" and goes_on.audio_read == 9.0
        assert goes_on.endpoint_reason is None and len(goes_on.segments) == 2

    def test_a_detector_that_fails_leaves_the_whole_transcript(self):
        pool = _Pool(vad=stage())

        def broken(*args):
            raise RuntimeError("no verdict")

        pool.ex._vad._detector.detect_streaming = broken
        out = pool.send("r", self.AUDIO(), SR)
        assert out.text == "la la la la la la" and out.endpoint_reason is None


class TestHowFarAStreamHasRead:
    """``audio_read``, and the engine's audio total, which is the sum of it."""

    def test_it_grows_with_the_transcript_to_the_whole_of_it(self):
        pool = _Pool(vad=None)
        pool.send("r", tone(3.0), None)
        read = [o.audio_read for o in pool.outputs["r"]]
        assert read == sorted(read) and read[0] == STRIDE / 100 and read[-1] == 3.0
        assert pool.counter(m.AUDIO_SECONDS) == pytest.approx(3.0)

    def test_an_abandoned_stream_counts_what_it_had_read(self):
        pool = _Pool(vad=None)
        pool.open("r")
        pool.ex.feed_chunk("r", tone(10.0))
        for _ in range(4):
            pool.step()
        read = pool.outputs["r"][-1].audio_read
        pool.ex.abort("r")
        assert 1.0 < read < 10.0
        assert pool.counter(m.AUDIO_SECONDS) == pytest.approx(read)

    def test_silence_the_gate_skipped_is_behind_it(self):
        pool = _Pool(vad=stage("segment"))
        out = pool.send("r", torch.cat([tone(1.0), hiss(8.0), tone(1.0)]), None)
        skipped = pool.counter(m.AUDIO_SECONDS_SKIPPED)
        assert skipped > 1.0 and out.audio_read == 10.0
        assert pool.counter(m.AUDIO_SECONDS) == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# Engine level — the real thing, on a real checkpoint
# ---------------------------------------------------------------------------


@pytest.mark.requires_assets("CKPT_DIR", "WAV_DIR")
@pytest.mark.parametrize("backend", ["energy", "silero", "ctc_blank"])
def test_a_recording_gives_the_same_turns_at_any_pacing(backend, ckpt_dir, wav_dir, request):
    """Three utterances, a turn each, whether they are sent at once or as they are spoken."""
    from oasr.engine import ASREngine

    vad = {"mode": "endpoint", "backend": backend}
    if backend == "silero":
        vad["model_dir"] = request.getfixturevalue("silero_vad_dir")
    wav, _total, spans = speech_corpus(wav_dir, gap_s=3.0)
    engine = ASREngine(
        EngineConfig(
            ckpt_dir=ckpt_dir,
            service_mode="streaming",
            max_batch_size=2,
            max_num_blocks=1024,
            vad=vad,
        )
    )

    def turns(chunk: Optional[int]) -> List[str]:
        rest, texts = wav, []
        while rest.numel() > SR:
            rid = engine.add_streaming_request()
            pieces, final = chunks(rest, chunk), None
            for i in range(10_000):
                if i < len(pieces):
                    engine.feed_chunk(rid, pieces[i], is_last=i == len(pieces) - 1)
                final = next((o for o in engine.step() if o.finished), None)
                if final is not None:
                    break
            texts.append(final.text)
            assert final.audio_read > 0
            rest = rest[round(final.audio_read * SR) :]
        return [t for t in texts if t]

    try:
        live = turns(SR // 10)
        assert len(live) == len(spans)
        assert turns(None) == live
        assert turns(SR) == live
    finally:
        engine.shutdown()
