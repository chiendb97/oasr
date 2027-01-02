# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""The backend contract, and the network clients against in-process fakes."""

from __future__ import annotations

import asyncio
import io
import json
import time
import wave

import numpy as np
import pytest

from benchmarks.asrbench.backends import (
    BACKENDS,
    Capabilities,
    RequestFailed,
    Unsupported,
    backend_class,
    create,
)
from benchmarks.asrbench.backends.base import STREAMING_MODES, Backend
from benchmarks.asrbench.workloads import WorkItem


@pytest.mark.parametrize("name", sorted(BACKENDS))
def test_registry_entries_honour_the_contract(name):
    cls = backend_class(name)
    assert issubclass(cls, Backend) and cls.name == name and cls.description
    assert isinstance(cls.OPTIONS, dict) and cls.OPTIONS
    ok, why = cls.available()
    assert isinstance(ok, bool) and (ok or why)
    for mode in ("offline", "streaming"):
        reason = cls.mode_unsupported(mode, {})
        assert reason is None or isinstance(reason, str)
    with pytest.raises(ValueError, match="unknown option"):
        cls({"definitely_not_an_option": 1})


def test_unknown_backend():
    with pytest.raises(ValueError, match="unknown backend"):
        backend_class("nope")


def test_mock_contract():
    async def go():
        b = create("mock", {"base_ms": 1})
        await b.load()
        try:
            caps = b.capabilities()
            assert isinstance(caps, Capabilities) and caps.streaming in STREAMING_MODES
            item = WorkItem(uid="x", source_id="x", audio_path="", duration_s=1.0, text="a b c")
            p = b.prepare(np.zeros(16000, np.float32), item)
            tr = await b.transcribe(p)
            assert tr.text == "a b c" and tr.t_done >= tr.t_submit
            outs = await b.transcribe_batch([p, p])
            assert len(outs) == 2 and outs[0].t_done == outs[1].t_done
            s = await b.open_stream(word_timestamps=True)
            for k in range(3):
                await s.send(b.prepare_chunk(np.zeros(8000, np.float32)), is_last=k == 2)
            final = await s.wait_final(2.0)
            assert final.kind == "final" and final.words
            assert [e.kind for e in s.events][-1] == "final"
            assert b.info().to_json()["model"]["simulated"] is True
        finally:
            await b.close()

    asyncio.run(go())


def test_mock_without_streaming_refuses():
    async def go():
        b = create("mock", {"streaming": "none"})
        await b.load()
        assert b.capabilities().streaming is None
        with pytest.raises(Unsupported):
            await b.open_stream()
        await b.close()

    asyncio.run(go())


def test_parse_prometheus_sums_series():
    from benchmarks.asrbench.backends.openai_http import parse_prometheus

    text = (
        "# HELP x\n"
        'oasr_engine_queue_wait_seconds_sum{mode="offline",engine="0"} 1.5\n'
        'oasr_engine_queue_wait_seconds_sum{mode="streaming",engine="0"} 0.5\n'
        "oasr_engine_queue_wait_seconds_count 4\n"
        "garbage line\n"
    )
    m = parse_prometheus(text)
    assert m["oasr_engine_queue_wait_seconds_sum"] == 2.0
    assert m["oasr_engine_queue_wait_seconds_count"] == 4.0


def test_a_scraped_window_reports_the_offline_graph_figures(monkeypatch):
    """Two scrapes of an ``oasr-server`` give the window's padding and graph
    coverage; the fallbacks arrive summed over their reasons."""
    import benchmarks.asrbench.backends.openai_http as http

    labels = 'engine="0",model="u2pp",decode_method="ctc_gpu"'

    def scrape(valid, batched, encoded, replays, budget, oversized, pool):
        fallbacks = "oasr_engine_offline_graph_fallbacks_total"
        return (
            f"oasr_engine_offline_valid_frames_total{{{labels}}} {valid}\n"
            f"oasr_engine_offline_batched_frames_total{{{labels}}} {batched}\n"
            f"oasr_engine_offline_encoded_frames_total{{{labels}}} {encoded}\n"
            f"oasr_engine_offline_graph_replays_total{{{labels}}} {replays}\n"
            f'{fallbacks}{{{labels},reason="budget"}} {budget}\n'
            f'{fallbacks}{{{labels},reason="oversized"}} {oversized}\n'
            f"oasr_engine_offline_graph_pool_bytes{{{labels}}} {pool}\n"
        )

    texts = iter([scrape(0, 0, 0, 0, 0, 0, 0), scrape(100, 150, 200, 9, 2, 1, 2**30)])
    backend = http.OpenAIHttpBackend({"metrics_url": "http://127.0.0.1:1/metrics"})
    monkeypatch.setattr(backend, "_scrape", lambda: http.parse_prometheus(next(texts)))
    monkeypatch.setattr(http, "METRICS_SETTLE_S", 0.0)

    backend.server_metrics_begin()
    out = backend.server_metrics_end()
    assert out["offline_pad.length_mix"] == 1.5 and out["offline_pad.total"] == 2.0
    assert out["offline_graph.replays"] == 9 and out["offline_graph.fallbacks"] == 3
    assert out["offline_graph.replay_ratio"] == 0.75
    assert out["offline_graph.pool_mib"] == 1024


def test_openai_http_maps_responses_and_encodes_wav():
    httpx = pytest.importorskip("httpx")
    from benchmarks.asrbench.backends.openai_http import OpenAIHttpBackend

    seen = []

    def handler(request):
        seen.append(request)
        n = len(seen)
        if n == 1:
            return httpx.Response(200, json={"text": "hello there"})
        if n == 2:
            return httpx.Response(503, text="busy")
        return httpx.Response(500, text="kaput")

    async def go():
        b = OpenAIHttpBackend({"base_url": "http://fake", "model": "m1"})
        await b.load()
        await b._client.aclose()
        b._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        item = WorkItem(uid="x", source_id="x", audio_path="", duration_s=0.5)
        body = b.prepare(np.zeros(8000, np.float32), item)
        with wave.open(io.BytesIO(body)) as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()) == (
                16000,
                1,
                2,
                8000,
            )
        tr = await b.transcribe(body)
        assert tr.text == "hello there"
        with pytest.raises(RequestFailed) as rej:
            await b.transcribe(body)
        assert rej.value.kind == "rejected"
        with pytest.raises(RequestFailed) as fail:
            await b.transcribe(body)
        assert fail.value.kind == "failed" and fail.value.status == 500
        await b.close()

    asyncio.run(go())
    assert seen[0].url.path == "/v1/audio/transcriptions"
    assert b'name="model"' in seen[0].content and b"m1" in seen[0].content
    assert backend_class("openai_http").mode_unsupported("streaming", {}) is not None
    assert backend_class("openai_http").mode_unsupported("streaming", {"realtime": True}) is None


def test_connection_slots_hold_one_client_per_request_in_flight():
    """Concurrency is bounded by the limit, an idle client is reused, close closes all.

    The point of :class:`ConnectionSlots` is that no httpx pool ever holds more
    than one connection, so a request's cost does not grow with the connections
    the burst before it left open.  That holds only if clients are reused (else
    a burst opens a connection per request, every time) and only as many exist
    as requests were in flight at once.
    """
    httpx = pytest.importorskip("httpx")
    from benchmarks.asrbench.backends.openai_http import ConnectionSlots, OpenAIHttpBackend

    made = []
    in_flight = peak = 0

    async def handler(request):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return httpx.Response(200, json={"text": "ok"})

    def make():
        made.append(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        return made[-1]

    async def go():
        slots = ConnectionSlots(make, limit=3)
        responses = await asyncio.gather(*(slots.post("http://fake/x") for _ in range(8)))
        assert [r.status_code for r in responses] == [200] * 8
        assert (peak, len(made)) == (3, 3)
        for _ in range(4):
            await slots.post("http://fake/x")
        assert len(made) == 3
        await slots.aclose()
        assert all(c.is_closed for c in made)

        b = OpenAIHttpBackend({"base_url": "http://fake"})
        await b.load()
        assert isinstance(b._client, ConnectionSlots)
        await b.close()

    asyncio.run(go())


def test_realtime_websocket_session():
    websockets = pytest.importorskip("websockets")
    pytest.importorskip("httpx")
    from benchmarks.asrbench.backends.openai_http import OpenAIHttpBackend

    received = {"bytes": 0, "update": None}

    async def server(ws):
        received["update"] = json.loads(await ws.recv())
        async for msg in ws:
            if isinstance(msg, bytes):
                received["bytes"] += len(msg)
                await ws.send(json.dumps({
                    "type": "conversation.item.input_audio_transcription.delta",
                    "delta": "a", "text": "a" * (received["bytes"] // 3200),
                }))  # fmt: skip
            elif json.loads(msg).get("type") == "input_audio_buffer.commit":
                await ws.send(json.dumps({
                    "type": "conversation.item.input_audio_transcription.completed",
                    "transcript": "done",
                }))  # fmt: skip
                return

    async def go():
        async with websockets.serve(server, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            b = OpenAIHttpBackend({"base_url": f"http://127.0.0.1:{port}", "realtime": True})
            await b.load()
            s = await b.open_stream()
            for k in range(3):
                await s.send(b.prepare_chunk(np.zeros(1600, np.float32)), is_last=k == 2)
            final = await s.wait_final(5.0)
            await b.close()
            return s, final

    s, final = asyncio.run(go())
    assert final.text == "done"
    assert received["bytes"] == 3 * 3200  # PCM16 binary frames
    assert received["update"]["type"] == "session.update"
    assert received["update"]["session"]["encoding"] == "LINEAR16"
    kinds = [e.kind for e in s.events]
    assert kinds.count("partial") == 3 and kinds[-1] == "final"
    assert [e.t for e in s.events] == sorted(e.t for e in s.events)


class TestARealtimeSessionOfSeveralUtterances:
    """A server that detects where an utterance ends completes each as it does, and
    the session goes on.  It used to end at the first: a recording with a pause in
    it was recorded as its first utterance, with a final latency of minus the rest."""

    @staticmethod
    def _run(pauses, chunks=5, *, closes_after=None, delay=0.0):
        """Send ``w1`` ... ``w<chunks>``, one a chunk, to a server that ends an
        utterance behind each chunk in *pauses*, and return the session with its
        final event or its failure.  The server pauses for *delay* before it
        answers the commit, and again before it answers the clear; with
        *closes_after* it closes the socket behind that many finals."""
        websockets = pytest.importorskip("websockets")
        pytest.importorskip("httpx")
        from benchmarks.asrbench.backends.openai_http import OpenAIHttpBackend

        transcription = "conversation.item.input_audio_transcription"

        async def server(ws):
            await ws.recv()  # session.update
            heard, finals, n = [], 0, 0

            async def completed():
                nonlocal finals
                finals += 1
                text = " ".join(heard)
                heard.clear()
                event = {"type": f"{transcription}.completed", "transcript": text}
                await ws.send(json.dumps(event))
                return finals == closes_after

            async for msg in ws:
                if isinstance(msg, bytes):
                    n += 1
                    delta = f" w{n}" if heard else f"w{n}"
                    heard.append(f"w{n}")
                    await ws.send(json.dumps({"type": f"{transcription}.delta", "delta": delta}))
                    if n in pauses and await completed():
                        return
                elif json.loads(msg)["type"] == "input_audio_buffer.commit":
                    await asyncio.sleep(delay)
                    if heard:
                        if await completed():
                            return
                    else:
                        err = {"code": "input_audio_buffer_commit_empty", "message": "no audio"}
                        await ws.send(json.dumps({"type": "error", "error": err}))
                elif json.loads(msg)["type"] == "input_audio_buffer.clear":
                    await asyncio.sleep(delay)
                    await ws.send(json.dumps({"type": "input_audio_buffer.cleared"}))

        async def go():
            async with websockets.serve(server, "127.0.0.1", 0) as srv:
                port = srv.sockets[0].getsockname()[1]
                b = OpenAIHttpBackend({"base_url": f"http://127.0.0.1:{port}", "realtime": True})
                await b.load()
                s = await b.open_stream()
                for k in range(chunks):
                    await s.send(
                        b.prepare_chunk(np.zeros(160, np.float32)), is_last=k == chunks - 1
                    )
                    await asyncio.sleep(0.01)
                try:
                    return s, await s.wait_final(5.0), time.perf_counter()
                except RequestFailed as exc:
                    return s, exc, time.perf_counter()
                finally:
                    await b.close()

        return asyncio.run(go())

    def test_it_ends_with_the_last_of_them(self):
        s, final, returned = self._run({2, 3}, delay=0.1)
        # Every event is the session so far, and the only final is the last.
        assert [(e.kind, e.text) for e in s.events] == [
            ("partial", "w1"),
            ("partial", "w1 w2"),
            ("partial", "w1 w2"),  # the first utterance is over
            ("partial", "w1 w2 w3"),
            ("partial", "w1 w2 w3"),  # and the second
            ("partial", "w1 w2 w3 w4"),
            ("partial", "w1 w2 w3 w4 w5"),
            ("final", "w1 w2 w3 w4 w5"),
        ]
        assert final is s.events[-1]
        assert [e.t for e in s.events] == sorted(e.t for e in s.events)
        # Timed at its own transcript, not at the answer to the clear behind it.
        assert returned - final.t > 0.08

    def test_a_commit_with_nothing_left_settles_it(self):
        s, final, _ = self._run({2, 5}, delay=0.1)
        assert final.text == "w1 w2 w3 w4 w5" and s.error is None
        before = s.events[-2]
        assert (before.kind, before.text) == ("partial", final.text)
        assert final.t - before.t > 0.08, "the session was not settled before the commit"

    @pytest.mark.parametrize("closes_after", [1, 2], ids=["at the first", "at the second"])
    def test_a_server_that_closes_early_is_a_failure(self, closes_after):
        s, failure, _ = self._run({2, 3}, closes_after=closes_after)
        assert isinstance(failure, RequestFailed), failure
        assert "closed before all of its audio" in str(failure)
        assert "final" not in [e.kind for e in s.events]

    def test_a_server_of_one_utterance_per_session_may_close_behind_it(self):
        s, final, _ = self._run(set(), closes_after=1)
        assert final.kind == "final" and final.text == "w1 w2 w3 w4 w5"
        assert [e.kind for e in s.events] == ["partial"] * 5 + ["final"]


def _engine_stream(engine, chunks, **options):
    """Send *chunks* through the in-process backend, over *engine*, as one session."""
    from benchmarks.asrbench.backends.oasr_engine import OasrEngineBackend, _Pump

    async def go():
        b = OasrEngineBackend({}, "streaming")
        b.engine, b.pump = engine, _Pump(engine)
        b.pump.start()
        try:
            s = await b.open_stream(**options)
            for k, chunk in enumerate(chunks):
                await s.send(b.prepare_chunk(chunk), is_last=k == len(chunks) - 1)
                await asyncio.sleep(0.002)
            return s, await s.wait_final(5.0)
        finally:
            await b.pump.close()

    return asyncio.run(go())


@pytest.mark.parametrize("chunk", [160, 700, 16000], ids=["paced", "ragged", "at once"])
@pytest.mark.parametrize(
    "pauses", [(), (480, 1000), (480, 1600)], ids=["none", "two", "at the end"]
)
@pytest.mark.parametrize("ended", ["rule2", "length"])
def test_an_engine_stream_goes_on_behind_a_request_that_ends_early(ended, pauses, chunk):
    """The engine ends a request at an endpoint, or with its cache for the stream
    full, and reads no further.  The session failed there, on the next chunk, or
    passed the transcript so far for all of it."""
    pytest.importorskip("torch")
    from oasr.engine.decode.alignment import WordTiming
    from oasr.engine.request import RequestOutput

    class Engine:
        """Ends a request at each of *pauses*, for the reason *ended*; a transcript
        names the samples read."""

        num_running = num_waiting = 0

        def __init__(self):
            self.requests, self.ids = {}, iter("abc")

        def add_streaming_request(self, decoding=None):
            assert decoding == {"word_timestamps": True}
            self.requests[rid := next(self.ids)] = ([], [])
            return rid

        def feed_chunk(self, rid, chunk, is_last=False):
            samples, closed = self.requests[rid]  # a KeyError once it is finished
            samples += chunk.tolist()
            closed += [is_last]

        def step(self):
            return [self._read(rid, *req) for rid, req in [*self.requests.items()] if req[0]]

        def _read(self, rid, samples, closed):
            pause = next((p for p in pauses if samples[0] < p <= samples[-1] + 1), None)
            read = samples if pause is None else samples[: int(pause - samples[0])]
            text, seconds = f"{read[0]:.0f}-{read[-1]:.0f}", len(read) / 16000
            out = RequestOutput(rid, text, [[]], audio_read=seconds)
            if pause is not None or closed[-1]:
                del self.requests[rid]
                out.finished = True
                out.words = [WordTiming(text, 0.0, seconds, 1.0)]
                if pause is not None and ended == "length":
                    out.finish_reason = "length"
                elif pause is not None:
                    out.finish_reason, out.endpoint_reason = "stop", ended
            return out

    recording = np.arange(1600, dtype=np.float32)
    chunks = [recording[i : i + chunk] for i in range(0, 1600, chunk)]
    s, final = _engine_stream(Engine(), chunks, word_timestamps=True)
    starts = [0, *(p for p in pauses if p < 1600)]
    spans = list(zip(starts, [*starts[1:], 1600]))
    # Each request begins at the very sample the one before it stopped at.
    assert final.text == " ".join(f"{a}-{b - 1}" for a, b in spans)
    assert [e.kind for e in s.events].count("final") == 1 and s.events[-1] is final
    assert all(e.text.startswith(f"0-{spans[0][1] - 1}") for e in s.events[-len(spans) :])
    # And its word times count from the start of the recording.
    assert [(w["start"], w["end"]) for w in final.words] == [
        (pytest.approx(a / 16000), pytest.approx(b / 16000)) for a, b in spans
    ]


def test_oasr_server_attach_takes_the_servers_mode_not_the_requested_one(monkeypatch):
    # One running server is one --service-mode, and a run attaches both of its
    # instances to it.  Labelling by the requested mode would call a buffered
    # stream "native", and turn an offline kind into failures, not "unsupported".
    websockets = pytest.importorskip("websockets")
    pytest.importorskip("httpx")
    from benchmarks.asrbench.backends.openai_http import OasrServerBackend

    handshakes = []

    async def server(ws):
        # As the server does: the session on connect, before the client speaks.
        await ws.send(json.dumps({
            "type": "session.created",
            "session": {"model": "m", "mode": "offline"},
        }))  # fmt: skip
        handshakes.append(json.loads(await ws.recv()))
        await ws.wait_closed()

    async def attach(mode, url):
        b = OasrServerBackend({"base_url": url}, mode)
        await b.load()
        await b.close()
        return b

    async def go():
        # /v1/models names the mode: no session is opened.
        served = {"id": "m", "service_mode": "streaming", "dtype": "torch.float16"}
        monkeypatch.setattr(OasrServerBackend, "_served_model", lambda self: dict(served))
        on_streaming = await attach("offline", "http://127.0.0.1:9")
        # It does not: the realtime handshake does.
        monkeypatch.setattr(OasrServerBackend, "_served_model", lambda self: {})
        async with websockets.serve(server, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            on_offline = await attach("streaming", f"http://127.0.0.1:{port}")
        return on_streaming, on_offline

    on_streaming, on_offline = asyncio.run(go())
    caps = on_streaming.capabilities()
    assert not caps.offline and caps.streaming == "native" and caps.partials
    with pytest.raises(Unsupported):
        asyncio.run(on_streaming.transcribe(b""))
    info = on_streaming.info().to_json()
    assert info["config"]["service_mode"] == "streaming" and info["dtype"] == "float16"
    assert info["model"]["id"] == "m" and info["config"]["spawned"] is False
    caps = on_offline.capabilities()
    assert caps.offline and caps.streaming == "buffered" and not caps.partials
    assert len(handshakes) == 1 and handshakes[0]["type"] == "session.update"
    assert on_offline.info().to_json()["config"]["service_mode"] == "offline"


def test_oasr_server_grpc_transport(monkeypatch):
    # Recognize and StreamingRecognize against an in-process Speech servicer:
    # what goes on the wire, how statuses classify, and the stream's events.
    grpc = pytest.importorskip("grpc")
    pytest.importorskip("grpc_tools")
    pytest.importorskip("httpx")
    pytest.importorskip("websockets")
    from benchmarks.asrbench.audio import encode_wav
    from benchmarks.asrbench.backends import grpc_speech
    from benchmarks.asrbench.backends.openai_http import OasrServerBackend

    pb, pb_grpc = grpc_speech.stubs()
    seen = {"unary": [], "stream_cfg": None, "stream_bytes": 0}

    class Speech(pb_grpc.SpeechServicer):
        async def Recognize(self, request, context):
            seen["unary"].append(request)
            n = len(seen["unary"])
            if n == 2:
                await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "busy")
            if n == 3:
                await context.abort(grpc.StatusCode.UNAVAILABLE, "worker lost")
            alt = pb.SpeechRecognitionAlternative(transcript="hello there")
            return pb.RecognizeResponse(results=[pb.SpeechRecognitionResult(alternatives=[alt])])

        async def StreamingRecognize(self, request_iterator, context):
            text = ""
            async for req in request_iterator:
                if req.HasField("streaming_config"):
                    seen["stream_cfg"] = req.streaming_config
                    continue
                seen["stream_bytes"] += len(req.audio_content)
                text += "a"
                alt = pb.SpeechRecognitionAlternative(transcript=text)
                yield pb.StreamingRecognizeResponse(
                    results=[pb.StreamingRecognitionResult(alternatives=[alt])]
                )
            alt = pb.SpeechRecognitionAlternative(transcript="done")
            yield pb.StreamingRecognizeResponse(
                results=[pb.StreamingRecognitionResult(alternatives=[alt], is_final=True)]
            )

    def backend(mode, port, **extra):
        opts = {"base_url": "http://127.0.0.1:9", "transport": "grpc"}
        opts.update(grpc_addr=f"127.0.0.1:{port}", **extra)
        return OasrServerBackend(opts, mode)

    async def go():
        server = grpc.aio.server()
        pb_grpc.add_SpeechServicer_to_server(Speech(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        try:
            monkeypatch.setattr(
                OasrServerBackend, "_served_model", lambda self: {"service_mode": "offline"}
            )
            b = backend("offline", port)
            await b.load()
            audio = np.zeros(8000, np.float32)
            item = WorkItem(uid="x", source_id="x", audio_path="", duration_s=0.5)
            req = b.prepare(audio, item)
            assert (await b.transcribe(req)).text == "hello there"
            with pytest.raises(RequestFailed) as rej:
                await b.transcribe(req)
            assert rej.value.kind == "rejected"
            with pytest.raises(RequestFailed) as fail:
                await b.transcribe(req)
            assert fail.value.kind == "failed" and "UNAVAILABLE" in str(fail.value)
            info = b.info().to_json()["config"]
            await b.close()
            pcm = backend("offline", port, grpc_encoding="linear16")
            await pcm.load()
            pcm_req = pcm.prepare(audio, item)
            await pcm.close()

            monkeypatch.setattr(
                OasrServerBackend, "_served_model", lambda self: {"service_mode": "streaming"}
            )
            s_backend = backend("streaming", port)
            await s_backend.load()
            with pytest.raises(Unsupported):
                await s_backend.transcribe(req)
            s = await s_backend.open_stream()
            for k in range(3):
                await s.send(s_backend.prepare_chunk(np.zeros(1600, np.float32)), is_last=k == 2)
            final = await s.wait_final(5.0)
            await s_backend.close()
            return req, pcm_req, info, s, final
        finally:
            await server.stop(None)

    req, pcm_req, info, s, final = asyncio.run(go())
    # Unary: by default the very bytes the HTTP backend uploads.
    assert req.config.encoding == pb.RecognitionConfig.WAV
    assert req.audio.content == encode_wav(np.zeros(8000, np.float32), 16000)
    assert pcm_req.config.encoding == pb.RecognitionConfig.LINEAR16
    assert len(pcm_req.audio.content) == 2 * 8000
    assert info["transport"] == "grpc" and "Recognize WAV" in info["wire"]
    # Streaming: config first, PCM16 chunks, cumulative partials, then the final.
    assert seen["stream_cfg"].interim_results
    assert seen["stream_cfg"].config.encoding == pb.RecognitionConfig.LINEAR16
    assert seen["stream_bytes"] == 3 * 3200
    assert [e.kind for e in s.events] == ["partial"] * 3 + ["final"]
    assert [e.text for e in s.events] == ["a", "aa", "aaa", "done"] and final.text == "done"


@pytest.mark.parametrize("mode", ["streaming", "offline"])
def test_a_grpc_session_the_server_cut_at_a_pause_fails(mode, monkeypatch):
    """A call holds one utterance.  Ended by the endpointer it says "stop", and the
    rest of the recording was recorded as if it had been transcribed."""
    grpc = pytest.importorskip("grpc")
    pytest.importorskip("grpc_tools")
    pytest.importorskip("httpx")
    pytest.importorskip("websockets")
    from benchmarks.asrbench.backends import grpc_speech
    from benchmarks.asrbench.backends.openai_http import OasrServerBackend

    pb, pb_grpc = grpc_speech.stubs()

    class Speech(pb_grpc.SpeechServicer):
        async def StreamingRecognize(self, request_iterator, context):
            async for _ in request_iterator:
                pass
            alt = pb.SpeechRecognitionAlternative(transcript="the first")
            final = pb.StreamingRecognitionResult(
                alternatives=[alt], is_final=True, finish_reason="stop"
            )
            yield pb.StreamingRecognizeResponse(results=[final])

    monkeypatch.setattr(OasrServerBackend, "_served_model", lambda self: {"service_mode": mode})

    async def go():
        server = grpc.aio.server()
        pb_grpc.add_SpeechServicer_to_server(Speech(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        opts = {"base_url": "http://127.0.0.1:9", "transport": "grpc"}
        b = OasrServerBackend({**opts, "grpc_addr": f"127.0.0.1:{port}"}, "streaming")
        await b.load()
        try:
            s = await b.open_stream()
            await s.send(b.prepare_chunk(np.zeros(160, np.float32)), is_last=True)
            return await s.wait_final(5.0)
        finally:
            await b.close()
            await server.stop(None)

    if mode == "offline":  # decoded at once, by a model that says when it is done
        assert asyncio.run(go()).text == "the first"
    else:
        with pytest.raises(RequestFailed, match="one utterance"):
            asyncio.run(go())


def test_oasr_server_grpc_options_are_validated():
    from benchmarks.asrbench.backends.openai_http import OasrServerBackend

    with pytest.raises(ValueError, match="transport"):
        OasrServerBackend({"transport": "carrier-pigeon"})
    with pytest.raises(ValueError, match="grpc_encoding"):
        OasrServerBackend({"transport": "grpc", "grpc_encoding": "mp3"})
    attached = OasrServerBackend({"transport": "grpc", "base_url": "http://127.0.0.1:9"})
    if backend_class("oasr_server").available()[0]:
        with pytest.raises((ValueError, RuntimeError), match="grpc"):
            asyncio.run(attached.load())


def test_engine_helpers_without_a_gpu(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from benchmarks.asrbench.backends.oasr_engine import OasrEngineBackend, checkpoint_fingerprint

    snap = tmp_path / "models--x" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").write_bytes(b"0" * 10)
    fp = checkpoint_fingerprint(str(snap))
    assert fp["revision"] == "abc123" and fp["bytes"] == 10
    assert fp == checkpoint_fingerprint(str(snap))

    monkeypatch.delenv("CKPT_DIR", raising=False)
    with pytest.raises(ValueError, match="ckpt_dir"):
        OasrEngineBackend({}, "offline")._engine_kwargs()
    with pytest.raises(ValueError, match="dtype"):
        OasrEngineBackend({"ckpt_dir": str(snap), "dtype": "int8"})._engine_kwargs()
    kw = OasrEngineBackend(
        {"ckpt_dir": str(snap), "chunk_size": 32, "engine": {"max_wait_time": 0.01}}, "streaming"
    )._engine_kwargs()
    assert kw["service_mode"] == "streaming" and kw["max_wait_time"] == 0.01
    assert kw["block_size_frames"] >= 32  # one paged block holds one encoder chunk


def test_engine_window_splits_fallbacks_by_reason(monkeypatch):
    """In process, the snapshot keeps the reason a scrape sums away."""
    pytest.importorskip("torch")
    from benchmarks.asrbench.backends.oasr_engine import OasrEngineBackend

    fallbacks = "oasr_engine_offline_graph_fallbacks_total"

    def snap(replays, budget, deferred):
        return {
            "counters": {"oasr_engine_offline_graph_replays_total": replays},
            "keyed_counters": {fallbacks: {"budget": budget, "deferred": deferred}},
            "gauges": {"oasr_engine_offline_graph_io_bytes": 2.0 * 2**20},
            "hist": {},
            "keyed_hist": {},
        }

    snaps = iter([snap(4, 1, 0), snap(10, 1, 2)])
    backend = OasrEngineBackend({}, "offline")
    backend.engine = type("E", (), {"metrics_snapshot": lambda self: next(snaps)})()
    backend.server_metrics_begin()
    out = backend.server_metrics_end()
    assert out["offline_graph.replays"] == 6 and out["offline_graph.fallbacks"] == 2
    assert out["offline_graph.fallbacks.deferred"] == 2
    assert "offline_graph.fallbacks.budget" not in out, "a reason outside the window leaked in"
    assert out["offline_graph.io_mib"] == 2.0


def test_engine_backend_forwards_and_records_quantization(tmp_path):
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from benchmarks.asrbench.backends.oasr_engine import OasrEngineBackend
    from oasr.engine.config import QuantizationConfig

    ckpt = str(tmp_path)
    kw = OasrEngineBackend({"ckpt_dir": ckpt, "quantization": "int8_w8a8"})._engine_kwargs()
    assert kw["quantization"] == "int8_w8a8"
    assert "quantization" not in OasrEngineBackend({"ckpt_dir": ckpt})._engine_kwargs()

    served = {"schemes": ["int8_w8a8"], "layers": 72, "lanes": ["cutlass_sm80_int8"]}
    b = OasrEngineBackend({"ckpt_dir": ckpt, "quantization": "int8_w8a8"})
    b.engine = SimpleNamespace(
        decode_method="ctc", capabilities=["ctc"], _model=None, quantization_info=lambda: served
    )
    b.config = SimpleNamespace(
        ckpt_dir=ckpt,
        architecture="conformer",
        service_mode="offline",
        max_batch_size=8,
        chunk_size=16,
        use_cuda_graphs=None,
        long_form=False,
        schedule_policy="fcfs",
        decode_options={},
        vad=None,
        device="cuda",
        dtype="torch.float16",
        quantization=QuantizationConfig.coerce({"scheme": "int8_w8a8", "ignore": "a.*,b.*"}),
    )
    config = b.info().to_json()["config"]
    assert config["quantization"] == {
        "scheme": "int8_w8a8",
        "ignore": ["a.*", "b.*"],
        "module_types": None,
        "kv_cache": None,
    }
    assert config["quantization_info"] == served
    json.dumps(config)  # what the runner writes into run.json

    # A quantized checkpoint served with no option: asked for nothing, served int8.
    b.config.quantization = None
    config = b.info().to_json()["config"]
    assert config["quantization"] is None and config["quantization_info"] == served


def test_transformers_backend_refuses_streaming_statically():
    cls = backend_class("transformers")
    assert cls.mode_unsupported("streaming", {})
    assert cls.mode_unsupported("offline", {}) is None
