#!/usr/bin/env python3
"""Tests for ``oasr.client`` and the ``oasr`` command line.

Both are exercised against a **stub HTTP server** that speaks the same shapes
``oasr-server`` does.  That is the honest boundary for a client library: what it
sends (multipart field names, the filename the server uses as a container hint)
and what it makes of a response — including the two different error envelopes a
caller can hit, which is exactly the part a hand-rolled client gets wrong.

Nothing here needs a checkpoint, a GPU, or the Rust extension.
"""

import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from oasr.client import (
    AsyncOASRClient,
    OASRClient,
    OASRClientError,
    Transcription,
    _read_audio,
)

httpx = pytest.importorskip("httpx", reason="the OASR client needs httpx")


# --------------------------------------------------------------------------- #
# Stub server
# --------------------------------------------------------------------------- #


class _Stub(BaseHTTPRequestHandler):
    """Answers the routes the client calls; records the last request."""

    #: Filled per request so a test can assert what the client sent.
    last = {}
    #: Set by a test to force an error response.
    fail_with = None
    #: Set by a test: the ``x-request-id`` every response carries.
    request_id = None

    def log_message(self, *args):  # noqa: D102 - silence the default stderr spam
        pass

    def _send(self, status, body, content_type="application/json"):
        payload = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if _Stub.request_id is not None:
            self.send_header("x-request-id", _Stub.request_id)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/readyz":
            return self._send(200, "ready", "text/plain")
        if self.path == "/v1/models":
            return self._send(
                200,
                json.dumps(
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": "/ckpt/u2pp",
                                "object": "model",
                                "info": {"decode_method": "ctc", "sample_rate": 16000},
                            }
                        ],
                    }
                ),
            )
        self._send(404, json.dumps({"error": {"message": "no"}}))

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        _Stub.last = {
            "path": self.path,
            "content_type": self.headers.get("Content-Type", ""),
            "fields": _multipart_fields(raw),
            "authorization": self.headers.get("Authorization"),
            "size": len(raw),
        }
        if _Stub.fail_with is not None:
            status, body = _Stub.fail_with
            return self._send(status, body)
        fmt = _Stub.last["fields"].get("response_format", "json")
        if fmt == "text":
            return self._send(200, "hello world", "text/plain; charset=utf-8")
        if fmt == "verbose_json":
            return self._send(
                200,
                json.dumps(
                    {
                        "task": "transcribe",
                        "duration": 1.5,
                        "text": "hello world",
                        "segments": [{"id": 0, "start": 0.0, "end": 1.5, "text": "hello world"}],
                        "request_id": "rid-1",
                    }
                ),
            )
        self._send(200, json.dumps({"text": "hello world"}))


def _multipart_fields(raw: bytes) -> dict:
    """Pull `name -> value` (and the file's declared filename) out of a body."""
    fields = {}
    for part in re.split(rb"--[-\w]+", raw):
        m = re.search(rb'name="([^"]+)"', part)
        if not m:
            continue
        name = m.group(1).decode()
        fname = re.search(rb'filename="([^"]*)"', part)
        if fname:
            fields["__filename__"] = fname.group(1).decode()
            fields[name] = f"<{len(part)} bytes>"
            continue
        body = part.split(b"\r\n\r\n", 1)
        if len(body) == 2:
            fields[name] = body[1].strip(b"\r\n").decode()
            # Every value of a field sent more than once, in order.
            fields.setdefault("__all__", {}).setdefault(name, []).append(fields[name])
    return fields


@pytest.fixture
def server():
    _Stub.last = {}
    _Stub.fail_with = None
    _Stub.request_id = None
    httpd = HTTPServer(("127.0.0.1", 0), _Stub)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture
def wav(tmp_path):
    """A tiny real WAV file on disk."""
    path = tmp_path / "speech.wav"
    n = 160
    data = b"".join(int(i * 100).to_bytes(2, "little", signed=True) for i in range(n))
    header = (
        b"RIFF"
        + (36 + len(data)).to_bytes(4, "little")
        + b"WAVEfmt "
        + (16).to_bytes(4, "little")
        + (1).to_bytes(2, "little")
        + (1).to_bytes(2, "little")
        + (16000).to_bytes(4, "little")
        + (32000).to_bytes(4, "little")
        + (2).to_bytes(2, "little")
        + (16).to_bytes(2, "little")
        + b"data"
        + len(data).to_bytes(4, "little")
    )
    path.write_bytes(header + data)
    return path


# --------------------------------------------------------------------------- #
# What the client sends
# --------------------------------------------------------------------------- #


class TestRequestShape:
    def test_transcribe_posts_the_openai_form(self, server, wav):
        client = OASRClient(server)
        result = client.transcribe(wav, model="whisper-1", language="fr-FR")
        assert isinstance(result, Transcription)
        assert result.text == "hello world"

        sent = _Stub.last
        assert sent["path"] == "/v1/audio/transcriptions"
        assert sent["content_type"].startswith("multipart/form-data")
        assert sent["fields"]["model"] == "whisper-1"
        # The tag is forwarded as given; the *server* reduces it to a primary
        # subtag, so the client must not silently rewrite the caller's value.
        assert sent["fields"]["language"] == "fr-FR"
        assert sent["fields"]["response_format"] == "json"

    def test_a_repeated_field_is_sent_once_per_value(self, server, wav):
        """``dict(parts)`` kept one value per key, so asking for word *and*
        segment timestamps sent ``segment`` alone."""
        OASRClient(server).transcribe(
            wav, response_format="verbose_json", timestamp_granularities=["word", "segment"]
        )
        sent = _Stub.last["fields"]["__all__"]
        assert sent["timestamp_granularities[]"] == ["word", "segment"]
        assert sent["response_format"] == ["verbose_json"]

    def test_the_filename_is_forwarded_as_a_container_hint(self, server, tmp_path):
        """The server sniffs the body, but falls back to the filename's
        extension — so a client that posts every upload as "audio.wav" makes
        that fallback useless."""
        mp3 = tmp_path / "podcast.mp3"
        mp3.write_bytes(b"ID3\x04\x00rest of a file")
        OASRClient(server).transcribe(mp3)
        assert _Stub.last["fields"]["__filename__"] == "podcast.mp3"

    def test_translate_hits_the_other_route(self, server, wav):
        OASRClient(server).translate(wav, language="fr")
        assert _Stub.last["path"] == "/v1/audio/translations"
        assert "timestamp_granularities[]" not in _Stub.last["fields"]["__all__"]

    def test_translate_sends_the_timestamp_granularities(self, server, wav):
        OASRClient(server).translate(
            wav, response_format="verbose_json", timestamp_granularities=["word", "segment"]
        )
        assert _Stub.last["path"] == "/v1/audio/translations"
        sent = _Stub.last["fields"]["__all__"]
        assert sent["timestamp_granularities[]"] == ["word", "segment"]

    @pytest.mark.parametrize("method", ["transcribe", "translate"])
    @pytest.mark.parametrize("client_cls", [OASRClient, AsyncOASRClient])
    def test_one_granularity_may_be_given_as_a_string(self, server, wav, client_cls, method):
        """A string is iterable: ``"word"`` was sent as ``w``, ``o``, ``r`` and ``d``."""
        import asyncio
        import inspect

        def sent(granularities):
            call = getattr(client_cls(server), method)(
                wav, response_format="verbose_json", timestamp_granularities=granularities
            )
            if inspect.isawaitable(call):
                asyncio.run(call)
            return _Stub.last["fields"]["__all__"].get("timestamp_granularities[]")

        assert sent("word") == ["word"]
        assert sent("segment") == ["segment"]
        assert sent("") is None  # as an empty list, and as an empty `language`

    def test_a_default_model_is_applied_to_every_call(self, server, wav):
        OASRClient(server, model="whisper-1").transcribe(wav)
        assert _Stub.last["fields"]["model"] == "whisper-1"
        # An explicit argument still wins.
        OASRClient(server, model="whisper-1").transcribe(wav, model="other")
        assert _Stub.last["fields"]["model"] == "other"

    def test_an_api_key_is_sent_as_a_bearer_token(self, server, wav):
        OASRClient(server, api_key="sk-test").transcribe(wav)
        assert _Stub.last["authorization"] == "Bearer sk-test"

    def test_bytes_and_file_objects_are_accepted(self, server, wav):
        client = OASRClient(server)
        assert client.transcribe(wav.read_bytes()).text == "hello world"
        with open(wav, "rb") as fh:
            assert client.transcribe(fh).text == "hello world"

    def test_a_text_source_is_refused_with_a_clear_message(self):
        with pytest.raises(OASRClientError, match="binary mode"):
            import io

            _read_audio(io.StringIO("not bytes"))


# --------------------------------------------------------------------------- #
# What the client makes of a response
# --------------------------------------------------------------------------- #


class TestResponseHandling:
    def test_non_json_formats_come_back_as_the_document(self, server, wav):
        result = OASRClient(server).transcribe(wav, response_format="text")
        assert result.text == "hello world"

    def test_verbose_json_populates_the_structured_fields(self, server, wav):
        result = OASRClient(server).transcribe(wav, response_format="verbose_json")
        assert result.duration == 1.5
        assert result.request_id == "rid-1"
        assert len(result.segments) == 1
        # Nothing is dropped: a field this dataclass does not model stays in raw.
        assert result.raw["task"] == "transcribe"

    def test_the_openai_error_envelope_is_surfaced(self, server, wav):
        _Stub.fail_with = (
            400,
            json.dumps({"error": {"message": "word-level timestamps are not available yet"}}),
        )
        with pytest.raises(OASRClientError, match="word-level timestamps") as exc:
            OASRClient(server).transcribe(wav)
        assert exc.value.status == 400

    def test_the_google_error_envelope_is_surfaced_too(self, server, wav):
        """A client should not have to know which route produced the failure."""
        _Stub.fail_with = (
            503,
            json.dumps({"error": {"code": 503, "status": "RESOURCE_EXHAUSTED", "message": "busy"}}),
        )
        with pytest.raises(OASRClientError, match="busy"):
            OASRClient(server).transcribe(wav)

    def test_a_failure_names_its_request(self, server, wav):
        """The id is the one thing the caller and the server's log both hold."""
        _Stub.fail_with = (500, json.dumps({"error": {"message": "the engine failed"}}))
        _Stub.request_id = "5f2c9d0e1a3b4c6d8e7f001122334455"
        with pytest.raises(OASRClientError, match="the engine failed") as exc:
            OASRClient(server).transcribe(wav)
        assert exc.value.request_id == "5f2c9d0e1a3b4c6d8e7f001122334455"
        assert "request id 5f2c9d0e1a3b4c6d8e7f001122334455" in str(exc.value)

    def test_a_transcription_names_its_request(self, server, wav):
        _Stub.request_id = "from-the-header"
        client = OASRClient(server)
        # A document has no field to carry an id in: the header is the only place.
        assert client.transcribe(wav, response_format="text").request_id == "from-the-header"
        assert client.transcribe(wav).request_id == "from-the-header"
        # A body that names the request is the route's own answer.
        assert client.transcribe(wav, response_format="verbose_json").request_id == "rid-1"

    def test_a_server_without_request_ids_changes_nothing(self, server, wav):
        _Stub.fail_with = (400, json.dumps({"error": {"message": "no"}}))
        with pytest.raises(OASRClientError) as exc:
            OASRClient(server).transcribe(wav)
        assert exc.value.request_id is None
        assert "request id" not in str(exc.value)

    def test_an_unreachable_server_says_so_without_a_status(self, wav):
        with pytest.raises(OASRClientError, match="could not reach") as exc:
            # Port 1 is reserved and never listening.
            OASRClient("http://127.0.0.1:1", timeout=1.0).transcribe(wav)
        assert exc.value.status is None, "a transport failure has no HTTP status"

    def test_models_and_readiness(self, server):
        client = OASRClient(server)
        models = client.models()
        assert [m["id"] for m in models] == ["/ckpt/u2pp"]
        assert client.is_ready() is True
        assert OASRClient("http://127.0.0.1:1").is_ready() is False


class TestAsyncClient:
    # Driven with `asyncio.run` rather than a plugin: the suite has no async
    # test framework, and an `async def` test without one is silently *skipped*
    # — which is how a broken async client stays green.
    def test_async_transcribe_matches_the_sync_client(self, server, wav):
        import asyncio

        async def go():
            async with AsyncOASRClient(server) as client:
                return await client.transcribe(wav, language="de")

        result = asyncio.run(go())
        assert result.text == "hello world"
        assert _Stub.last["fields"]["language"] == "de"

    def test_async_translate_hits_the_other_route(self, server, wav):
        import asyncio

        async def go():
            async with AsyncOASRClient(server) as client:
                return await client.translate(wav)

        assert asyncio.run(go()).text == "hello world"
        assert _Stub.last["path"] == "/v1/audio/translations"

    def test_async_translate_sends_the_timestamp_granularities(self, server, wav):
        import asyncio

        async def go():
            async with AsyncOASRClient(server) as client:
                return await client.translate(
                    wav, response_format="verbose_json", timestamp_granularities=["word"]
                )

        asyncio.run(go())
        assert _Stub.last["path"] == "/v1/audio/translations"
        assert _Stub.last["fields"]["__all__"]["timestamp_granularities[]"] == ["word"]


class TestRealtimeStreaming:
    """The ``/v1/realtime`` client, against a stub WebSocket speaking the
    server's protocol.

    Worth a real socket rather than a mocked one: the session handshake, the
    binary audio frames and the commit are three separate things the client has
    to get right, and none of them shows up in a response body.
    """

    @staticmethod
    def _run(chunks, final=None, **kwargs):
        seen = {"session": None, "audio": bytearray(), "committed": False}
        final = final or {
            "type": "conversation.item.input_audio_transcription.completed",
            "transcript": "hello world",
        }

        async def handler(ws):
            async for message in ws:
                if isinstance(message, bytes):
                    seen["audio"].extend(message)
                    continue
                event = json.loads(message)
                if event["type"] == "session.update":
                    seen["session"] = event["session"]
                elif event["type"] == "input_audio_buffer.commit":
                    seen["committed"] = True
                    # Two interim updates, then the final -- the server's own shape:
                    # `delta` is the increment and nothing else.
                    for delta in ("hello", " world"):
                        await ws.send(_delta(delta))
                    await ws.send(json.dumps(final))
                elif event["type"] == "input_audio_buffer.clear":
                    await ws.send(_CLEARED)

        async def consume(client):
            return [e async for e in client.stream(chunks, **kwargs)]

        return TestRealtimeStreaming._session(handler, consume), seen

    def test_chunks_are_sent_as_binary_and_the_final_ends_the_iterator(self):
        chunks = [b"\x01\x02" * 80, b"\x03\x04" * 80]
        events, seen = self._run(chunks, sample_rate=8000, language="fr", task="translate")

        # Binary frames, byte-exact — base64 would have inflated them ~33%.
        assert bytes(seen["audio"]) == b"".join(chunks)
        assert seen["committed"], "the client must commit, or the server never decodes"
        assert seen["session"]["sample_rate"] == 8000
        assert seen["session"]["language"] == "fr"
        assert seen["session"]["task"] == "translate"

        assert [e.is_final for e in events] == [False, False, True]
        assert [e.text for e in events] == ["hello", "hello world", "hello world"]
        assert [e.delta for e in events] == ["hello", " world", ""]
        assert events[-1].finish_reason is None

    def test_a_transcript_cut_at_a_limit_says_so(self):
        """``finish_reason`` was dropped: a truncated transcript read as a whole one."""
        completed = "conversation.item.input_audio_transcription.completed"
        final = {"type": completed, "transcript": "hello", "finish_reason": "length"}
        events, _ = self._run([b"\x00\x00" * 80], final=final)
        assert events[-1].is_final and events[-1].finish_reason == "length"

    def test_an_engine_failure_raises_whichever_way_the_server_says_it(self):
        """As an ``error`` event (this server), or as the empty ``completed``
        transcript with ``finish_reason="error"`` an older one sent."""
        completed = "conversation.item.input_audio_transcription.completed"
        for final in (
            {"type": "error", "error": {"type": "Internal", "message": "the engine failed"}},
            {"type": completed, "transcript": "", "finish_reason": "error"},
        ):
            with pytest.raises(OASRClientError, match="realtime session failed"):
                self._run([b"\x00\x00" * 80], final=final)

    def test_an_async_chunk_source_works_too(self):
        async def mic():
            for _ in range(3):
                yield b"\x00\x01" * 40

        events, seen = self._run(mic())
        assert len(seen["audio"]) == 3 * 80
        assert events[-1].is_final and events[-1].text == "hello world"

    def test_a_server_error_event_raises(self):
        import asyncio

        websockets = pytest.importorskip("websockets")

        async def handler(ws):
            async for message in ws:
                if isinstance(message, str) and "commit" in message:
                    break
            await ws.send(
                json.dumps(
                    {
                        "type": "error",
                        "error": {"type": "invalid_request_error", "message": "no audio received"},
                    }
                )
            )

        async def go():
            async with websockets.serve(handler, "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                client = AsyncOASRClient(f"http://127.0.0.1:{port}")
                return [e async for e in client.stream([b""])]

        with pytest.raises(OASRClientError, match="no audio received"):
            asyncio.run(go())

    @staticmethod
    def _session(handler, consume):
        """Serve ``handler`` on a local socket and run ``consume(client)``."""
        import asyncio

        websockets = pytest.importorskip("websockets")

        async def go():
            async with websockets.serve(handler, "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                return await asyncio.wait_for(
                    consume(AsyncOASRClient(f"http://127.0.0.1:{port}")), 10
                )

        return asyncio.run(go())

    @staticmethod
    def _raw(peer, consume):
        """As ``_session``, for a server that does what ``websockets`` never would:
        ``peer(reader, writer)`` is its end of a plain connection."""
        import asyncio

        async def go():
            async with await asyncio.start_server(peer, "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                return await asyncio.wait_for(
                    consume(AsyncOASRClient(f"http://127.0.0.1:{port}")), 10
                )

        return asyncio.run(go())

    @staticmethod
    async def _one_chunk(client):
        return [e async for e in client.stream([b"\x00\x01"])]

    def test_a_revision_replaces_the_transcript(self):
        """A partial that revises the transcript has no increment: the server
        sends the corrected text as ``text``, including a revision to nothing."""

        async def handler(ws):
            async for message in ws:
                if isinstance(message, str) and "commit" in message:
                    break
            for event in (
                _delta("their"),
                _delta("", text="there are"),
                _delta(" two"),
                _delta("", text=""),
                _delta("two"),
            ):
                await ws.send(event)
            await ws.send(_completed("two"))

        async def consume(client):
            return [(e.text, e.delta) async for e in client.stream([b"\x00\x01"])]

        assert self._session(handler, consume) == [
            ("their", "their"),
            ("there are", ""),
            ("there are two", " two"),
            ("", ""),
            ("two", "two"),
            ("two", ""),
        ]

    def test_events_arrive_while_the_audio_is_still_being_sent(self):
        """Interim results are read as the audio goes out, not after it.

        The source does not produce its second chunk until the caller has seen
        40 events -- more than the 16 that `websockets` queues unread before it
        stops reading the socket, pongs included.  Read only after the commit,
        this waited forever; against a live server, a session longer than ~40 s
        died of its own keepalive timeout.
        """
        import asyncio

        async def handler(ws):
            sent = False
            async for message in ws:
                if isinstance(message, bytes) and not sent:
                    sent = True
                    for i in range(40):
                        await ws.send(_delta(f" w{i}"))
                elif isinstance(message, str) and "commit" in message:
                    break
            await ws.send(_completed("done"))

        async def consume(client):
            seen = asyncio.Event()
            events = []

            async def source():
                yield b"\x00\x01" * 40
                await asyncio.wait_for(seen.wait(), 5)
                yield b"\x00\x01" * 40

            async for e in client.stream(source()):
                events.append(e)
                if len(events) == 40:
                    seen.set()
            return events

        events = self._session(handler, consume)
        assert len(events) == 41 and events[-1].is_final
        assert events[39].text == "".join(f" w{i}" for i in range(40))

    def test_a_sync_source_that_never_suspends_still_lets_events_in(self):
        """A list or a plain generator never yields to the loop, and a send
        that the socket takes at once does not either, so the sender gives the
        reader a turn per chunk.  Without it the first event waited for the
        last chunk, exactly as when nothing read until the commit."""
        seen = {}

        async def handler(ws):
            answered = False
            async for message in ws:
                if isinstance(message, bytes) and not answered:
                    answered = True
                    await ws.send(_delta("hi"))
                elif isinstance(message, str) and "commit" in message:
                    break
            await ws.send(_completed("hi"))

        def source():
            for i in range(5000):
                seen["pending"] = i
                yield b"\x00\x01" * 40

        async def consume(client):
            async for _ in client.stream(source()):
                seen.setdefault("first_event_at_chunk", seen["pending"])
            return seen

        got = self._session(handler, consume)
        assert got["first_event_at_chunk"] < 4999, got

    def test_a_failing_source_raises_its_own_error(self):
        async def handler(ws):
            async for _ in ws:
                pass

        async def consume(client):
            async def source():
                yield b"\x00\x01" * 40
                raise ValueError("microphone unplugged")

            return [e async for e in client.stream(source())]

        with pytest.raises(ValueError, match="microphone unplugged"):
            self._session(handler, consume)

    @pytest.mark.parametrize("gone", [False, True])
    @pytest.mark.parametrize("relayed", [False, True])
    def test_an_error_of_the_source_is_not_a_lost_connection(self, relayed, gone):
        """One from a device, or from another WebSocket that the source relays, is of
        a kind that the client's own socket raises.  That socket is closed because of
        it, and a server that is gone by then does not answer the close."""
        import asyncio

        exceptions = pytest.importorskip("websockets.exceptions")
        error = exceptions.ConnectionClosedError(None, None) if relayed else OSError("unplugged")
        heard, failed = asyncio.Event(), asyncio.Event()

        async def handler(ws):
            async for message in ws:
                if isinstance(message, bytes):
                    heard.set()
                    if gone:
                        await failed.wait()
                        ws.transport.abort()
                        return

        async def consume(client):
            async def source():
                yield b"\x00\x01" * 40
                await asyncio.wait_for(heard.wait(), 5)
                failed.set()
                raise error

            return [e async for e in client.stream(source())]

        with pytest.raises(type(error)) as raised:
            self._session(handler, consume)
        assert raised.value is error

    def test_a_server_that_is_not_there_raises(self):
        """``ConnectionRefusedError`` and the exceptions of ``websockets`` went past
        an ``except OASRClientError``, which is what the other calls raise."""
        import asyncio

        pytest.importorskip("websockets")
        with pytest.raises(OASRClientError, match="could not reach") as exc:
            # Port 1 is reserved and never listening.
            asyncio.run(self._one_chunk(AsyncOASRClient("http://127.0.0.1:1")))
        assert exc.value.status is None, "a transport failure has no HTTP status"

    @pytest.mark.parametrize("answer", [b"", b"220 mail.example ESMTP\r\n\r\n", None])
    def test_a_server_that_opens_no_session_raises(self, monkeypatch, answer):
        """It hangs up, it is no HTTP server, or (``None``) it never says anything."""
        import functools

        websockets = pytest.importorskip("websockets")
        impatient = functools.partial(websockets.connect, open_timeout=0.2)
        monkeypatch.setattr(websockets, "connect", impatient)

        async def peer(reader, writer):
            await reader.readuntil(b"\r\n\r\n")
            if answer is None:
                await reader.read()  # until the client gives up
            else:
                writer.write(answer)
            writer.close()

        with pytest.raises(OASRClientError, match=r"could not reach \S+: \S") as exc:
            self._raw(peer, self._one_chunk)
        assert exc.value.status is None

    def test_a_refused_session_raises_what_the_server_said(self):
        """A wrong key, or no session free: the error an upload gets for the same.
        A proxy on the way may have added a request id of its own."""
        websockets = pytest.importorskip("websockets")
        body = json.dumps({"error": {"message": "Incorrect API key provided."}}).encode()

        async def refuse(reader, writer):
            await reader.readuntil(b"\r\n\r\n")
            writer.write(
                b"HTTP/1.1 401 Unauthorized\r\nx-request-id: one\r\nx-request-id: two\r\n"
                b"content-length: %d\r\n\r\n%s" % (len(body), body)
            )
            writer.close()

        with pytest.raises(OASRClientError, match="server returned 401") as exc:
            self._raw(refuse, self._one_chunk)
        assert exc.value.status == 401
        assert exc.value.request_id == "one, two"
        if "legacy" not in websockets.connect.__module__:  # which drops the body
            assert "Incorrect API key provided." in str(exc.value)

    def test_what_a_server_says_before_it_closes_is_read(self):
        """Even if it all comes with the answer to the handshake.  The client's first
        send then finds the socket closed, and the reason was never looked at."""
        import base64
        import hashlib

        pytest.importorskip("websockets")
        said = json.dumps({"type": "error", "error": {"message": "the engine is gone"}}).encode()
        frames = bytes([0x81, len(said)]) + said + b"\x88\x02" + (1011).to_bytes(2, "big")

        async def peer(reader, writer):
            request = await reader.readuntil(b"\r\n\r\n")
            nonce = re.search(rb"(?i)sec-websocket-key: (\S+)", request)[1]
            digest = hashlib.sha1(nonce + b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11").digest()
            writer.write(
                b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                b"Connection: Upgrade\r\nSec-WebSocket-Accept: %s\r\n\r\n%s"
                % (base64.b64encode(digest), frames)
            )
            writer.close()

        with pytest.raises(OASRClientError, match="the engine is gone"):
            self._raw(peer, self._one_chunk)

    @pytest.mark.parametrize("all_sent", [False, True])
    def test_a_lost_connection_raises(self, all_sent):
        """A server that is killed closes nothing: an utterance came back, and what
        was said after it, or what the commit still had to bring, did not."""
        import asyncio

        heard = asyncio.Event()

        async def handler(ws):
            async for message in ws:
                kind = "audio" if isinstance(message, bytes) else json.loads(message)["type"]
                if kind == ("input_audio_buffer.commit" if all_sent else "audio"):
                    await ws.send(_completed("one"))
                    await asyncio.wait_for(heard.wait(), 5)
                    ws.transport.abort()
                    return

        events = []

        async def consume(client):
            async def audio():
                yield b"\x00\x01" * 40
                while not all_sent:
                    await asyncio.sleep(0.01)
                    yield b"\x00\x01" * 40

            async for e in client.stream(audio()):
                events.append((e.text, e.is_final))
                heard.set()

        with pytest.raises(OASRClientError, match="lost the connection") as exc:
            self._session(handler, consume)
        assert exc.value.status is None
        assert events == [("one", True)]

    def test_a_session_closed_without_a_final_raises(self):
        """The iterator ending normally means the final arrived; a session the
        server dropped must not look like one that finished."""

        async def handler(ws):
            async for message in ws:
                if isinstance(message, str) and "commit" in message:
                    break
            await ws.send(_delta("partial"))

        async def consume(client):
            return [e async for e in client.stream([b"\x00\x01"])]

        with pytest.raises(OASRClientError, match="closed before all the audio"):
            self._session(handler, consume)

    def _utterances(self, during=None, after_commit=(), chunks=6):
        """Stream ``chunks`` chunks to a server that ends turns on a script.

        It sends ``during[n]`` at the n-th chunk and ``after_commit`` at the
        commit, and answers the clear behind that when all of it is out, as the
        real one does.  Returns the ``(text, is_final)`` of every event, and how
        many chunks the server was sent.
        """
        heard = []

        async def handler(ws):
            async for message in ws:
                if isinstance(message, bytes):
                    heard.append(message)
                    script = (during or {}).get(len(heard), ())
                else:
                    kind = json.loads(message)["type"]
                    script = {
                        "input_audio_buffer.commit": after_commit,
                        "input_audio_buffer.clear": (_CLEARED,),
                    }.get(kind, ())
                for event in script:
                    await ws.send(event)

        async def consume(client):
            audio = [b"\x00\x01" * 40] * chunks
            return [(e.text, e.is_final) async for e in client.stream(audio)]

        return self._session(handler, consume), len(heard)

    def test_every_utterance_is_returned(self):
        """A server started with ``--vad-mode endpoint`` ends one at every pause,
        while audio is still going out.  The first final ended the iterator, and
        what was said after it was neither sent nor returned."""
        events, heard = self._utterances(
            during={
                2: [_delta("one"), _delta(" two"), _completed("one two")],
                4: [_delta("three"), _completed("three")],
            },
            after_commit=[_delta("four"), _completed("four five")],
        )
        assert events == [
            ("one", False),
            ("one two", False),
            ("one two", True),
            ("three", False),
            ("three", True),
            ("four", False),
            ("four five", True),
        ]
        assert heard == 6, "the audio stopped going out at a final"

    def test_one_commit_can_be_followed_by_several_finals(self):
        """Audio sent faster than it is spoken holds several utterances by the
        time the commit is read."""
        finals = [_completed("one"), _completed("two"), _completed("three")]
        events, _ = self._utterances(after_commit=finals)
        assert events == [("one", True), ("two", True), ("three", True)]

    def test_a_commit_with_nothing_left_to_transcribe_is_not_a_failure(self):
        """The server had ended the last utterance itself when the audio ended."""
        events, _ = self._utterances(during={6: [_completed("all")]}, after_commit=[_COMMIT_EMPTY])
        assert events == [("all", True)]

    def test_a_stream_of_no_audio_raises(self):
        with pytest.raises(OASRClientError, match="the buffer is empty"):
            self._utterances(after_commit=[_COMMIT_EMPTY], chunks=0)

    def test_silence_is_not_an_utterance(self):
        """An endpointer also ends a turn after some seconds of nothing: a caller
        who began after a pause was handed an empty transcript and no more."""
        events, _ = self._utterances(
            during={
                1: [_completed("", finish_reason="stop")],
                3: [_delta("hi"), _completed("hi", finish_reason="stop")],
                5: [_completed("", finish_reason="stop")],
            },
            after_commit=[_completed("")],
        )
        assert events == [("hi", False), ("hi", True)]

    def test_audio_in_which_nothing_is_said_ends_in_one_empty_final(self):
        events, _ = self._utterances(
            during={2: [_completed("")], 4: [_completed("")]}, after_commit=[_completed("")]
        )
        assert events == [("", True)]

    def test_an_empty_final_that_says_something_is_returned(self):
        """It takes back what was shown, or says that a limit cut the turn short."""
        events, _ = self._utterances(
            during={
                2: [_delta("uh"), _completed("")],
                4: [_completed("", finish_reason="length")],
            },
            after_commit=[_completed("hi")],
        )
        assert events == [("uh", False), ("", True), ("", True), ("hi", True)]

    @pytest.mark.parametrize("busy", [0.0, 0.1])
    def test_a_session_closed_with_audio_still_to_send_raises(self, busy):
        """An utterance came back, and nobody heard what was said after it: whether
        the closed socket is noticed by the reader or, while the caller is busy with
        that utterance, by the sender."""
        import asyncio

        async def handler(ws):
            async for message in ws:
                if isinstance(message, bytes):
                    break
            await ws.send(_completed("short"))

        events = []

        async def consume(client):
            async def endless():
                while True:
                    yield b"\x00\x01" * 40
                    await asyncio.sleep(0.01)

            async for e in client.stream(endless()):
                events.append((e.text, e.is_final))
                await asyncio.sleep(busy)

        with pytest.raises(OASRClientError, match="closed before all the audio"):
            self._session(handler, consume)
        assert events == [("short", True)]

    def test_a_server_that_closes_after_its_one_final_ends_the_stream(self):
        """As one from before a session could hold several turns does."""

        async def handler(ws):
            async for message in ws:
                if isinstance(message, str) and "commit" in message:
                    break
            await ws.send(_completed("all of it"))

        async def consume(client):
            return [(e.text, e.is_final) async for e in client.stream([b"\x00\x01"])]

        assert self._session(handler, consume) == [("all of it", True)]

    def test_the_socket_is_read_while_the_caller_is_busy(self):
        """A caller may take its time over one utterance while the next is being
        spoken.  ``websockets`` stops reading the socket, pings and pongs included,
        once 16 messages wait, so its keepalive ended such a session."""
        import asyncio

        async def handler(ws):
            async for message in ws:
                if isinstance(message, bytes):
                    await ws.send(_completed("one"))
                    for _ in range(100):
                        await ws.send(_delta(" word"))
                    await asyncio.sleep(0.1)  # or the ping is in the same read as those
                    await asyncio.wait_for(await ws.ping(), 3)
                    answered.set()
                elif "commit" in message:
                    await ws.send(_completed("two"))
                elif "clear" in message:
                    await ws.send(_CLEARED)

        async def consume(client):
            finals = []
            async for e in client.stream([b"\x00\x01" * 40]):
                if e.is_final:
                    finals.append(e.text)
                    await asyncio.wait_for(answered.wait(), 5)
            return finals

        answered = asyncio.Event()
        assert self._session(handler, consume) == ["one", "two"]

    def test_the_queue_limit_suits_every_release_of_websockets(self, monkeypatch):
        """All of them take a number.  ``None`` is no limit to the others, and 14.0
        could not open a session with it."""
        websockets = pytest.importorskip("websockets")
        connect, limits = websockets.connect, []

        def spy(*args, max_queue, **kwargs):
            limits.append(max_queue)
            return connect(*args, max_queue=max_queue, **kwargs)

        monkeypatch.setattr(websockets, "connect", spy)
        events, _ = self._run([b"\x00\x01" * 80])
        assert events[-1].text == "hello world"
        assert [type(limit) for limit in limits] == [int]

    def test_a_caller_that_stops_reading_ends_the_session(self):
        import asyncio
        import contextlib

        closed = []

        async def handler(ws):
            try:
                async for message in ws:
                    if isinstance(message, bytes):
                        await ws.send(_delta("x"))
            finally:
                closed.append(True)

        async def consume(client):
            async def endless():
                while True:
                    yield b"\x00\x01" * 40
                    await asyncio.sleep(0.01)

            async with contextlib.aclosing(client.stream(endless())) as events:
                async for _ in events:
                    break
            for _ in range(100):
                if closed:
                    break
                await asyncio.sleep(0.02)
            return list(closed)  # not `closed`: the stub closes what is left when it stops

        assert self._session(handler, consume) == [True], "the socket outlived the caller"


def _delta(delta, **extra):
    return json.dumps(
        {"type": "conversation.item.input_audio_transcription.delta", "delta": delta, **extra}
    )


def _completed(transcript, **extra):
    kind = "conversation.item.input_audio_transcription.completed"
    return json.dumps({"type": kind, "transcript": transcript, **extra})


#: What the server answers a clear with, and a commit with nothing behind it.
_CLEARED = json.dumps({"type": "input_audio_buffer.cleared"})
_COMMIT_EMPTY = json.dumps(
    {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "code": "input_audio_buffer_commit_empty",
            "message": "Error committing input audio buffer: the buffer is empty.",
        },
    }
)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


class TestCli:
    def test_transcribe_prints_the_transcript(self, server, wav, capsys):
        from oasr.cli import main

        assert main(["transcribe", str(wav), "--url", server]) == 0
        assert capsys.readouterr().out.strip() == "hello world"
        # The CLI defaults to `text`, which is what a terminal wants.
        assert _Stub.last["fields"]["response_format"] == "text"

    def test_translate_uses_the_translations_route(self, server, wav, capsys):
        from oasr.cli import main

        assert main(["translate", str(wav), "--url", server]) == 0
        capsys.readouterr()
        assert _Stub.last["path"] == "/v1/audio/translations"

    @pytest.mark.parametrize("command", ["transcribe", "translate"])
    def test_timestamp_granularities_reach_the_server(self, server, wav, capsys, command):
        """``translate`` took ``--timestamp-granularity`` and dropped it, exit 0."""
        from oasr.cli import main

        argv = [command, str(wav), "--url", server, "--response-format", "verbose_json"]
        argv += ["--timestamp-granularity", "word", "--timestamp-granularity", "segment"]
        assert main(argv) == 0
        capsys.readouterr()
        sent = _Stub.last["fields"]["__all__"]
        assert sent["timestamp_granularities[]"] == ["word", "segment"]

    def test_several_files_in_one_invocation(self, server, wav, capsys):
        from oasr.cli import main

        main(["transcribe", str(wav), str(wav), "--url", server])
        assert capsys.readouterr().out.strip().splitlines() == ["hello world", "hello world"]

    def test_output_file(self, server, wav, tmp_path, capsys):
        from oasr.cli import main

        out = tmp_path / "t.txt"
        main(["transcribe", str(wav), "--url", server, "-o", str(out)])
        capsys.readouterr()
        assert out.read_text().strip() == "hello world"

    def test_models_lists_what_the_server_serves(self, server, capsys):
        from oasr.cli import main

        assert main(["models", "--url", server]) == 0
        assert "/ckpt/u2pp" in capsys.readouterr().out

    def test_a_dead_server_exits_nonzero_with_a_hint(self, wav, capsys):
        """The first thing a new user hits is "no server running"; the error has
        to say what to do about it."""
        from oasr.cli import main

        assert main(["transcribe", str(wav), "--url", "http://127.0.0.1:1"]) == 1
        err = capsys.readouterr().err
        assert "error:" in err and "oasr serve" in err

    def test_a_server_error_is_reported(self, server, wav, capsys):
        from oasr.cli import main

        _Stub.fail_with = (400, json.dumps({"error": {"message": "unsupported codec: Opus"}}))
        assert main(["transcribe", str(wav), "--url", server]) == 1
        assert "unsupported codec" in capsys.readouterr().err

    def test_an_in_process_failure_exits_nonzero(self, wav, monkeypatch, capsys):
        """The engine answers a failed request with finish_reason="error" and no
        text; the CLI printed that as an empty transcript and exited 0."""
        import oasr.cli as cli

        ok = Transcription(text="hello", finish_reason="stop")
        failed = Transcription(text="", finish_reason="error")
        monkeypatch.setattr(cli, "_transcribe_locally", lambda args: [ok, failed])
        assert cli.main(["transcribe", str(wav), str(wav), "--ckpt-dir", "/x"]) == 1
        assert "1 of 2 file(s) failed" in capsys.readouterr().err

    @pytest.mark.parametrize("command", ["transcribe", "translate"])
    @pytest.mark.parametrize(
        "options, named",
        [
            ("--response-format verbose_json --timestamp-granularity segment", "segment"),
            (
                "--response-format verbose_json --timestamp-granularity word "
                "--timestamp-granularity segment",
                "segment",
            ),
            ("--response-format srt", "--response-format srt"),
            ("--response-format vtt", "--response-format vtt"),
            ("--timestamp-granularity word", "--response-format verbose_json"),
            ("--timestamp-granularity word --response-format json", "verbose_json"),
            # A server refuses this pair too, so the advice is not to start one.
            ("--timestamp-granularity word --response-format srt", "verbose_json"),
        ],
    )
    def test_what_ckpt_dir_cannot_serve_is_refused(
        self, wav, monkeypatch, capsys, command, options, named
    ):
        """Each was dropped: plain text printed in its place, exit 0."""
        import oasr.cli as cli

        def loaded(args):
            raise AssertionError("the engine was loaded for a request it cannot serve")

        monkeypatch.setattr(cli, "_transcribe_locally", loaded)
        assert cli.main([command, str(wav), "--ckpt-dir", "/x", *options.split()]) == 2
        out, err = capsys.readouterr()
        assert out == ""
        assert err.startswith("error: ") and named in err

    @pytest.mark.parametrize("response_format", ["text", "json", "verbose_json"])
    def test_what_ckpt_dir_can_serve_is_served(self, wav, monkeypatch, capsys, response_format):
        import oasr.cli as cli

        timed = Transcription(text="hello", words=[{"word": "hello", "start": 0.0, "end": 0.5}])
        monkeypatch.setattr(cli, "_transcribe_locally", lambda args: [timed])
        argv = ["transcribe", str(wav), "--ckpt-dir", "/x", "--response-format", response_format]
        if response_format == "verbose_json":
            argv += ["--timestamp-granularity", "word"]
        assert cli.main(argv) == 0
        out = capsys.readouterr().out
        assert "hello" in out
        if response_format == "verbose_json":
            assert json.loads(out)["words"] == timed.words

    def test_in_process_audio_is_resampled_to_the_model_rate(self, tmp_path):
        """With soxr, not torchaudio: torchaudio's last release does not load
        against torch 2.12, which is what PyPI resolves."""
        import torch

        np = pytest.importorskip("numpy")
        sf = pytest.importorskip("soundfile")
        pytest.importorskip("soxr")
        from oasr.cli import _load_audio

        t = np.arange(8000, dtype=np.float32) / 8000.0
        stereo = np.stack([np.sin(2 * np.pi * 440 * t)] * 2, axis=1) * 0.5
        path = tmp_path / "8k.wav"
        sf.write(str(path), stereo, 8000)
        wav = _load_audio(str(path), 16000)
        assert wav.dtype == torch.float32 and wav.dim() == 1
        assert wav.numel() == 16000
        # A 440 Hz tone survives: its peak is still where it was.
        spectrum = np.abs(np.fft.rfft(wav.numpy()))
        assert abs(int(spectrum.argmax()) - 440) <= 1


class TestCliMistakes:
    """A mistake in what the command was given is one line on stderr, exit 1.

    With ``--ckpt-dir`` each of these ended in a Python traceback.
    """

    @staticmethod
    def _error(capsys, argv):
        """The one line *argv* fails with."""
        from oasr.cli import main

        assert main([str(a) for a in argv]) == 1
        out, err = capsys.readouterr()
        assert out == "" and err.startswith("error: ") and err.count("\n") == 1, err
        return err

    @pytest.fixture
    def engine(self, monkeypatch):
        """``oasr.engine.ASREngine``, replaced by one that raises what a test sets."""
        import oasr.engine

        class _Engine:
            on_load: Exception | None = None
            on_request: Exception | None = None

            def __init__(self, config):
                if self.on_load is not None:
                    raise self.on_load

            def transcribe_outputs(self, audio, *, streaming, decoding):
                assert self.on_request is not None
                raise self.on_request

        monkeypatch.setattr(oasr.engine, "ASREngine", _Engine)
        return _Engine

    @pytest.mark.parametrize("command", ["transcribe", "translate"])
    @pytest.mark.parametrize("where", ["--url", "--ckpt-dir"])
    def test_audio_that_cannot_be_opened(self, tmp_path, capsys, command, where):
        """Said before a checkpoint is loaded, and not blamed on a server."""
        missing = tmp_path / "missing.wav"
        for path, reason in [(missing, "No such file or directory"), (tmp_path, "Is a directory")]:
            err = self._error(capsys, [command, path, where, "http://127.0.0.1:1"])
            assert err == f"error: could not read {path}: {reason}\n"

    def test_a_pipe_is_not_opened_to_look_at_it(self, tmp_path):
        """What its writer sends would be lost: a pipe can be read only once."""
        from oasr.cli import _check_audio

        pipe = tmp_path / "pipe"
        os.mkfifo(pipe)
        # Opening it would wait here for a writer.
        check = threading.Thread(target=_check_audio, args=([str(pipe)],), daemon=True)
        check.start()
        check.join(timeout=5)
        assert not check.is_alive()

    def test_audio_that_cannot_be_decoded(self, tmp_path, capsys, engine):
        pytest.importorskip("soundfile")
        pytest.importorskip("soxr")
        path = tmp_path / "notes.wav"
        path.write_text("not audio")
        err = self._error(capsys, ["transcribe", path, "--ckpt-dir", "/x", "--device", "cpu"])
        assert f"could not read {path}: " in err

    def test_a_checkpoint_that_cannot_be_loaded(self, wav, tmp_path, capsys):
        for path in (tmp_path / "missing", tmp_path):  # tmp_path holds no checkpoint
            err = self._error(capsys, ["transcribe", wav, "--ckpt-dir", path, "--device", "cpu"])
            assert err.startswith(f"error: could not load {path}: ")

    @pytest.mark.parametrize("gpus", [0, 1])
    def test_a_device_that_is_not_there(self, wav, monkeypatch, capsys, gpus):
        import torch

        monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus)
        for device in ("cuda:1", "banana", "mps"):
            err = self._error(capsys, ["transcribe", wav, "--ckpt-dir", "/x", "--device", device])
            assert f"--device {device}: " in err

    @pytest.mark.parametrize(
        "options, reason",
        [
            ("--language xx", "unknown language 'xx' for this checkpoint"),
            ("--temperature -1", "temperature must be >= 0, got -1.0"),
            ("--temperature nan", "temperature must be >= 0, got nan"),
        ],
    )
    def test_an_option_that_is_refused(self, wav, capsys, engine, options, reason):
        pytest.importorskip("soundfile")
        pytest.importorskip("soxr")
        engine.on_request = ValueError("unknown language 'xx' for this checkpoint")
        argv = ["transcribe", wav, "--ckpt-dir", "/x", "--device", "cpu", *options.split()]
        assert self._error(capsys, argv) == f"error: {reason}\n"

    def test_an_output_file_that_cannot_be_written(self, server, wav, tmp_path, capsys):
        path = tmp_path / "missing" / "t.txt"
        err = self._error(capsys, ["transcribe", wav, "--url", server, "-o", path])
        assert err == f"error: could not write {path}: No such file or directory\n"

    def test_a_defect_keeps_its_traceback(self, wav, engine):
        """Only what a mistake raises is one line: hiding a defect would leave
        nothing to report it with."""
        pytest.importorskip("soundfile")
        pytest.importorskip("soxr")
        from oasr.cli import main

        argv = ["transcribe", str(wav), "--ckpt-dir", "/x", "--device", "cpu"]
        for when in ("on_request", "on_load"):
            setattr(engine, when, RuntimeError("a defect"))
            with pytest.raises(RuntimeError, match="a defect"):
                main(argv)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
