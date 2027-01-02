# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Sync and async clients for the server's HTTP and realtime APIs.

Transport dependencies are imported lazily and provided by the ``serving``
extra.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, BinaryIO, Dict, Iterable, List, Optional, Tuple, Union

__all__ = [
    "AsyncOASRClient",
    "OASRClient",
    "Transcription",
    "TranscriptEvent",
    "OASRClientError",
]

#: Where a local ``oasr-server`` listens by default.
DEFAULT_BASE_URL = "http://127.0.0.1:8080"

#: Anything acceptable as audio: a path, raw encoded bytes, or an open file.
AudioSource = Union[str, Path, bytes, bytearray, BinaryIO]


#: The header a server names a request in, on a success and a failure alike.
REQUEST_ID_HEADER = "x-request-id"


class OASRClientError(RuntimeError):
    """A request the server rejected, or a transport failure.

    ``status`` is the HTTP status when the server answered; ``None`` when the
    request never got that far.  ``request_id`` is the server's name for the
    request (its ``x-request-id``): the thing to quote to whoever runs the
    server, whose log has every line of that request under it.
    """

    def __init__(
        self,
        message: str,
        *,
        status: Optional[int] = None,
        body: Any = None,
        request_id: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.body = body
        self.request_id = request_id


@dataclass
class Transcription:
    """One completed transcription.

    ``text`` is what nearly every caller wants; the rest is present when the
    server produced it. ``raw`` keeps the full decoded response so a field this
    dataclass does not model is still reachable rather than lost.
    """

    text: str
    #: The server's name for the request: the ``request_id`` in the body when
    #: the route returns one, else the response's ``x-request-id`` header.
    request_id: Optional[str] = None
    duration: Optional[float] = None
    language: Optional[str] = None
    finish_reason: Optional[str] = None
    segments: List[Dict[str, Any]] = field(default_factory=list)
    #: ``[{"word", "start", "end", "confidence"}]`` — present only when the
    #: request asked (``timestamp_granularities=["word"]`` with
    #: ``response_format="verbose_json"``) and the decode family produced them.
    #: Empty is the honest answer for a request that did not ask; a family that
    #: *cannot* align rejects the request instead, so an empty list here never
    #: means "unsupported".
    words: List[Dict[str, Any]] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:  # `print(client.transcribe(...))` should work
        return self.text


@dataclass
class TranscriptEvent:
    """One update from a live session.

    ``text`` is always the transcript of the utterance **so far**, not the
    increment: a caller rendering a caption wants to overwrite, and a caller
    accumulating deltas can do so from ``delta``. Getting this backwards
    duplicates text on screen. Both start afresh after a final event.
    """

    text: str
    delta: str = ""
    #: The utterance is complete.  The next event, if there is one, begins another.
    is_final: bool = False
    #: On a final event, why decoding stopped when that is worth knowing:
    #: ``"length"`` for a transcript cut at a limit.  If that was the server's
    #: cache for the stream, the rest of the audio is the next utterance.
    #: ``"stop"`` or ``None`` for an ordinary end.
    finish_reason: Optional[str] = None


def _read_audio(audio: AudioSource) -> Tuple[str, bytes]:
    """``(filename, bytes)`` for any accepted audio source.

    The filename matters: the server uses it as a container hint when the
    upload's content type says nothing useful (which is what ``curl -F`` and
    most HTTP libraries send).
    """
    if isinstance(audio, (bytes, bytearray)):
        return "audio.wav", bytes(audio)
    if isinstance(audio, (str, Path)):
        path = Path(audio)
        try:
            return path.name, path.read_bytes()
        except OSError as exc:
            raise OASRClientError(f"could not read {path}: {exc}") from exc
    if hasattr(audio, "read"):
        data = audio.read()
        if not isinstance(data, (bytes, bytearray)):
            raise OASRClientError("the file object must be opened in binary mode ('rb')")
        name = getattr(audio, "name", "audio.wav")
        return Path(str(name)).name, bytes(data)
    raise OASRClientError(f"unsupported audio source {type(audio).__name__}")


def _import_httpx():
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - optional dep
        raise OASRClientError(
            "the OASR client needs `httpx`; install it with "
            '`pip install "oasr-server[serving]"` or `pip install httpx`'
        ) from exc
    return httpx


def _form(
    *,
    model: Optional[str],
    language: Optional[str],
    prompt: Optional[str],
    response_format: str,
    temperature: Optional[float],
    timestamp_granularities: Optional[Iterable[str]],
) -> List[Tuple[str, str]]:
    """The multipart text parts, in the shape the server (and OpenAI) expect."""
    parts: List[Tuple[str, str]] = [("response_format", response_format)]
    if model:
        parts.append(("model", model))
    if language:
        parts.append(("language", language))
    if prompt:
        parts.append(("prompt", prompt))
    if temperature is not None:
        parts.append(("temperature", str(temperature)))
    granularities = timestamp_granularities or ()
    if isinstance(granularities, str):  # iterable too: "word" was sent as w, o, r and d
        granularities = (granularities,)
    for g in granularities:
        parts.append(("timestamp_granularities[]", g))
    return parts


def _form_data(parts: List[Tuple[str, str]]) -> Dict[str, Union[str, List[str]]]:
    """*parts* as httpx's ``data=``: a repeated field becomes a list under its name.

    ``data=`` must be a mapping beside ``files=``, and ``dict(parts)`` keeps one
    value per key: asking for ``["word", "segment"]`` sent ``segment`` alone.
    httpx writes a list value as one form field per element.
    """
    data: Dict[str, Union[str, List[str]]] = {}
    for name, value in parts:
        seen = data.get(name)
        if seen is None:
            data[name] = value
        elif isinstance(seen, list):
            seen.append(value)
        else:
            data[name] = [seen, value]
    return data


def _to_transcription(
    status: int, content_type: str, body: bytes, request_id: Optional[str] = None
) -> Transcription:
    """Turn a 2xx response into a [`Transcription`], whatever format it is in."""
    text_body = body.decode("utf-8", errors="replace")
    if "json" not in content_type:
        # text / srt / vtt come back as the document itself.
        return Transcription(text=text_body.strip(), request_id=request_id, raw={"text": text_body})
    try:
        payload = json.loads(text_body)
    except json.JSONDecodeError as exc:
        raise OASRClientError(
            f"server returned {status} with unparseable JSON: {exc}",
            status=status,
            request_id=request_id,
        ) from exc
    return Transcription(
        text=payload.get("text", ""),
        request_id=payload.get("request_id") or request_id,
        duration=payload.get("duration"),
        language=payload.get("language"),
        finish_reason=payload.get("finish_reason"),
        segments=payload.get("segments") or [],
        words=payload.get("words") or [],
        raw=payload,
    )


def _raise_for_status(status: int, body: bytes, request_id: Optional[str] = None) -> None:
    """Turn a non-2xx response into an [`OASRClientError`] carrying the reason.

    Both server envelopes are understood — OpenAI's ``error.message`` and the
    Google-shaped ``error.status`` — because a client should not have to know
    which route produced the failure.  The request's id, when the server sent
    one, ends the message: it is what finds this failure in the server's log.
    """
    if 200 <= status < 300:
        return
    detail: Any = body.decode("utf-8", errors="replace")
    try:
        payload = json.loads(detail)
        err = payload.get("error", payload)
        detail = err.get("message", detail) if isinstance(err, dict) else detail
    except (json.JSONDecodeError, AttributeError):
        payload = None
    named = f" (request id {request_id})" if request_id else ""
    raise OASRClientError(
        f"server returned {status}: {detail}{named}",
        status=status,
        body=payload,
        request_id=request_id,
    )


class _BaseClient:
    """Shared configuration for the sync and async clients."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 300.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        # Accepted for compatibility with OpenAI-shaped tooling that always
        # sends one. `oasr-server` has no auth today, so it is simply forwarded.
        self.api_key = api_key or os.environ.get("OASR_API_KEY")
        self.model = model
        self.timeout = timeout

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _ws_url(self, path: str = "/v1/realtime") -> str:
        scheme = "wss" if self.base_url.startswith("https") else "ws"
        host = self.base_url.split("://", 1)[-1]
        return f"{scheme}://{host}{path}"


class OASRClient(_BaseClient):
    """Blocking client for ``oasr-server``'s OpenAI-compatible endpoints."""

    def transcribe(
        self,
        audio: AudioSource,
        *,
        model: Optional[str] = None,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: Optional[float] = None,
        timestamp_granularities: Optional[Iterable[str]] = None,
        timeout: Optional[float] = None,
    ) -> Transcription:
        """Transcribe one audio file.

        ``audio`` may be a path, raw encoded bytes, or an open binary file. Any
        container the server can decode works — WAV, MP3, FLAC, M4A, OGG, AIFF —
        so callers no longer transcode first.

        ``timestamp_granularities`` is ``"word"``, ``"segment"`` or a list of
        them, and needs ``response_format="verbose_json"``.
        """
        return self._post(
            "/v1/audio/transcriptions",
            audio,
            model=model,
            language=language,
            prompt=prompt,
            response_format=response_format,
            temperature=temperature,
            timestamp_granularities=timestamp_granularities,
            timeout=timeout,
        )

    def translate(
        self,
        audio: AudioSource,
        *,
        model: Optional[str] = None,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: Optional[float] = None,
        timestamp_granularities: Optional[Iterable[str]] = None,
        timeout: Optional[float] = None,
    ) -> Transcription:
        """Translate speech to English.

        Needs a checkpoint whose decode family has a task control (Whisper);
        anything else answers ``400`` naming the limitation rather than
        transcribing and calling it a translation.  ``language`` is the
        **source** language hint; ``timestamp_granularities`` times the English
        words.
        """
        return self._post(
            "/v1/audio/translations",
            audio,
            model=model,
            language=language,
            prompt=prompt,
            response_format=response_format,
            temperature=temperature,
            timestamp_granularities=timestamp_granularities,
            timeout=timeout,
        )

    def models(self) -> List[Dict[str, Any]]:
        """The models this server serves (`GET /v1/models`)."""
        httpx = _import_httpx()
        try:
            resp = httpx.get(self._url("/v1/models"), headers=self._headers(), timeout=self.timeout)
        except httpx.HTTPError as exc:
            raise OASRClientError(f"could not reach {self.base_url}: {exc}") from exc
        _raise_for_status(resp.status_code, resp.content, resp.headers.get(REQUEST_ID_HEADER))
        payload: Dict[str, Any] = resp.json()
        return list(payload.get("data", []))

    def is_ready(self) -> bool:
        """Whether the engine is loaded and serving (`GET /readyz`)."""
        httpx = _import_httpx()
        try:
            return bool(httpx.get(self._url("/readyz"), timeout=5.0).status_code == 200)
        except Exception:
            return False

    def _post(
        self,
        path: str,
        audio: AudioSource,
        *,
        timeout: Optional[float],
        **kwargs: Any,
    ) -> Transcription:
        httpx = _import_httpx()
        filename, blob = _read_audio(audio)
        kwargs["model"] = kwargs.get("model") or self.model
        try:
            resp = httpx.post(
                self._url(path),
                headers=self._headers(),
                files={"file": (filename, blob)},
                data=_form_data(_form(**kwargs)),
                timeout=timeout if timeout is not None else self.timeout,
            )
        except httpx.HTTPError as exc:
            raise OASRClientError(f"could not reach {self.base_url}: {exc}") from exc
        request_id = resp.headers.get(REQUEST_ID_HEADER)
        _raise_for_status(resp.status_code, resp.content, request_id)
        return _to_transcription(
            resp.status_code, resp.headers.get("content-type", ""), resp.content, request_id
        )


class AsyncOASRClient(_BaseClient):
    """Async client, including the live ``/v1/realtime`` session."""

    async def transcribe(
        self,
        audio: AudioSource,
        *,
        model: Optional[str] = None,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: Optional[float] = None,
        timestamp_granularities: Optional[Iterable[str]] = None,
        timeout: Optional[float] = None,
    ) -> Transcription:
        """:meth:`OASRClient.transcribe`, awaited."""
        return await self._post(
            "/v1/audio/transcriptions",
            audio,
            model=model,
            language=language,
            prompt=prompt,
            response_format=response_format,
            temperature=temperature,
            timestamp_granularities=timestamp_granularities,
            timeout=timeout,
        )

    async def translate(
        self,
        audio: AudioSource,
        *,
        model: Optional[str] = None,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        response_format: str = "json",
        temperature: Optional[float] = None,
        timestamp_granularities: Optional[Iterable[str]] = None,
        timeout: Optional[float] = None,
    ) -> Transcription:
        """:meth:`OASRClient.translate`, awaited."""
        return await self._post(
            "/v1/audio/translations",
            audio,
            model=model,
            language=language,
            prompt=prompt,
            response_format=response_format,
            temperature=temperature,
            timestamp_granularities=timestamp_granularities,
            timeout=timeout,
        )

    async def _post(
        self,
        path: str,
        audio: AudioSource,
        *,
        timeout: Optional[float],
        **kwargs: Any,
    ) -> Transcription:
        httpx = _import_httpx()
        filename, blob = _read_audio(audio)
        kwargs["model"] = kwargs.get("model") or self.model
        async with httpx.AsyncClient(
            timeout=timeout if timeout is not None else self.timeout
        ) as http:
            try:
                resp = await http.post(
                    self._url(path),
                    headers=self._headers(),
                    files={"file": (filename, blob)},
                    data=_form_data(_form(**kwargs)),
                )
            except httpx.HTTPError as exc:
                raise OASRClientError(f"could not reach {self.base_url}: {exc}") from exc
        request_id = resp.headers.get(REQUEST_ID_HEADER)
        _raise_for_status(resp.status_code, resp.content, request_id)
        return _to_transcription(
            resp.status_code, resp.headers.get("content-type", ""), resp.content, request_id
        )

    async def stream(
        self,
        chunks: Union[Iterable[bytes], AsyncIterator[bytes]],
        *,
        sample_rate: int = 16000,
        encoding: str = "LINEAR16",
        language: Optional[str] = None,
        task: Optional[str] = None,
        prompt: Optional[str] = None,
        model: Optional[str] = None,
        interim_results: bool = True,
    ) -> AsyncIterator[TranscriptEvent]:
        """Stream audio to ``/v1/realtime`` and yield transcript updates.

        ``chunks`` yields raw PCM in ``encoding`` at ``sample_rate``; they are
        sent as **binary** frames, which skips base64's ~33% inflation.  The
        server takes at most 16 MiB in one: 8.7 minutes of 16-bit audio at 16 kHz.

        Each utterance ends with one event whose ``is_final`` is ``True``.  A
        server started with ``--vad-mode endpoint`` ends one at every pause; any
        other takes all the audio for one, or as much as its cache for a stream
        holds (``finish_reason="length"``) and the rest for the next.  Silence
        between utterances yields nothing, and audio in which nothing is said
        yields a single final event with no text.

        The iterator ends once ``chunks`` has ended and all of it is transcribed.
        For the first utterance alone, leave the loop at its final event.

        Raises :class:`OASRClientError` if the server cannot be reached, if it
        refuses the session (``status`` is then its answer, 401 for a wrong API
        key), and if the session or the connection ends before the transcript
        does.  An exception raised by ``chunks`` comes through as it is.

        The audio is sent from a background task while events are read, so
        interim results arrive as the audio does.  A live source that blocks
        between chunks (a microphone read) should be an async iterator: a
        blocking sync one holds the event loop, and so the reader, while it waits.

        Works against either service mode.  A streaming engine decodes as the
        audio arrives; an offline one buffers it and streams the *text* back, so
        the interim events appear only once the audio is complete.
        """
        try:
            import websockets
        except ImportError as exc:  # pragma: no cover - optional dep
            raise OASRClientError(
                "streaming needs `websockets`; install it with "
                '`pip install "oasr-server[serving]"` or `pip install websockets`'
            ) from exc

        session = {
            "sample_rate": sample_rate,
            "encoding": encoding,
            "interim_results": interim_results,
        }
        for key, value in (
            ("language", language),
            ("task", task),
            ("prompt", prompt),
            ("model", model or self.model),
        ):
            if value:
                session[key] = value

        # `websockets` stops reading the socket once `max_queue` messages wait
        # unread, and what it then does not see includes the server's pongs and
        # its close.  A caller that took its time over one utterance while the
        # next was being spoken lost the session to the keepalive, and one that
        # left the loop early waited out the close timeout.  So no limit, and as a
        # number: with `None`, websockets 14.0 cannot connect.
        try:
            ws = await websockets.connect(
                self._ws_url(), max_queue=sys.maxsize, **_ws_header_kwarg(self._headers())
            )
        except (
            OSError,
            asyncio.TimeoutError,  # an `OSError` only from Python 3.11 on
            EOFError,  # this and the next: websockets 14.1, of an answer it cannot read
            ValueError,
            websockets.WebSocketException,
        ) as exc:
            _raise_if_refused(exc)
            raise OASRClientError(
                f"could not reach {self.base_url}: {str(exc) or type(exc).__name__}"
            ) from exc
        try:
            # Sent while the events are read, not before: read only after the
            # commit, a live session yielded nothing until its audio ended.
            source_failed: List[BaseException] = []
            sender = asyncio.get_running_loop().create_task(
                _send_audio(ws, session, chunks, source_failed)
            )
            try:
                text: Optional[str] = None  # of the utterance under way, once it has any
                final: Optional[TranscriptEvent] = None  # of the last turn the server ended
                spoken = False  # whether any of its turns was an utterance
                complete = False
                while True:
                    try:
                        message = await ws.recv()
                    except websockets.ConnectionClosedOK:
                        break
                    except websockets.ConnectionClosedError as exc:
                        if source_failed:
                            break
                        raise OASRClientError(
                            f"lost the connection to {self.base_url}: {exc}"
                        ) from exc
                    if isinstance(message, bytes):
                        continue
                    event = json.loads(message)
                    kind = event.get("type", "")
                    if kind.endswith("input_audio_transcription.delta"):
                        delta = event.get("delta", "")
                        # A delta extends the transcript.  A partial that
                        # *revises* it (a frame-synchronous family re-ranking its
                        # beam) has no increment, so it arrives with an empty
                        # delta and the corrected transcript as `text`, an OASR
                        # extension.  Test for the key: a revision to "" is one.
                        text = event["text"] if "text" in event else (text or "") + delta
                        yield TranscriptEvent(text=text, delta=delta, is_final=False)
                    elif kind.endswith("input_audio_transcription.completed"):
                        reason = event.get("finish_reason")
                        if reason == "error":
                            # A server that predates the `error` event for this
                            # sent the failure as an empty completed transcript.
                            raise OASRClientError(
                                "realtime session failed: the engine could not decode it"
                            )
                        final = TranscriptEvent(
                            text=event.get("transcript", text) or "",
                            is_final=True,
                            finish_reason=reason,
                        )
                        # A server ends a turn after some seconds of silence too.
                        # That is no utterance, unless part of one was shown or a
                        # limit cut it short.
                        if final.text or text is not None or reason == "length":
                            spoken = True
                            yield final
                        text = None
                    elif kind == "input_audio_buffer.cleared":
                        complete = True
                        break
                    elif kind == "error":
                        detail = event.get("error", {})
                        if final and detail.get("code") == "input_audio_buffer_commit_empty":
                            # The server had ended the last turn by itself, and
                            # the commit found nothing behind it.
                            continue
                        raise OASRClientError(
                            f"realtime session failed: {detail.get('message', detail)}"
                        )
                # If the audio source failed, that is why the socket closed, and
                # its own exception is what the caller gets.
                if source_failed:
                    raise source_failed[0]
                # A server from before a session could hold several turns closes
                # it after its one final, having been sent everything.
                complete = complete or (sender.done() and sender.exception() is None)
                if final is None or not complete:
                    raise OASRClientError(
                        "the realtime session closed before all the audio was transcribed"
                    )
                if not spoken:
                    yield final
            finally:
                # An error or a caller that stopped iterating can arrive while
                # audio is still going out.  `wait` rather than `await sender`:
                # it does not raise the sender's exception, and a cancellation of
                # the caller's own task still propagates.
                sender.cancel()
                await asyncio.wait({sender})
                if not sender.cancelled():
                    sender.exception()  # retrieved: reported above, or moot
        finally:
            await ws.close()

    async def __aenter__(self) -> "AsyncOASRClient":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None


def _ws_header_kwarg(headers: Dict[str, str]) -> Dict[str, Any]:
    """The keyword ``websockets.connect`` takes for extra headers, this version.

    It was renamed ``extra_headers`` → ``additional_headers`` in websockets 14,
    and the ``serving`` extra floors at 12.  Passing the wrong one is a
    ``TypeError`` at connect time — an error that would only ever show up for
    someone using an API key, which is the least-tested path.
    """
    if not headers:
        return {}
    import inspect

    import websockets

    params = inspect.signature(websockets.connect).parameters
    name = "additional_headers" if "additional_headers" in params else "extra_headers"
    return {name: headers}


def _raise_if_refused(exc: Exception) -> None:
    """Raise the HTTP error that a server refused the handshake with, if ``exc`` is that.

    ``websockets`` 14 and later have the response on the exception.  Before, the
    exception itself has the status and the headers, and the body is lost.
    """
    import websockets

    answer: Any = exc.response if isinstance(exc, websockets.InvalidStatus) else exc
    status = getattr(answer, "status_code", None)
    if status is not None:
        body = getattr(answer, "body", None) or str(exc).encode()
        # A proxy may have added an id of its own, and `get` raises at two.
        request_id = ", ".join(answer.headers.get_all(REQUEST_ID_HEADER))
        _raise_for_status(status, body, request_id or None)


async def _send_audio(
    ws: Any,
    session: Dict[str, Any],
    chunks: Union[Iterable[bytes], AsyncIterator[bytes]],
    source_failed: List[BaseException],
) -> None:
    """Send the settings, every chunk as a binary frame, the commit, and a clear behind it.

    A commit is followed by a final for each turn the server still makes of the
    audio: several, or none if it had already ended the last one.  It answers the
    clear when those are out, which is how the reader knows that it has them all.

    If the source raises, its exception goes into ``source_failed`` *before* the
    socket is closed, so the reader, which stops at the close, finds it there.
    A failed send needs nothing here: the reader sees the same closed socket.
    """
    await ws.send(json.dumps({"type": "session.update", "session": session}))
    source = _aiter(chunks)
    while True:
        try:
            chunk = await source.__anext__()
        except StopAsyncIteration:
            break
        except Exception as exc:
            source_failed.append(exc)
            await ws.close()
            return
        if chunk:
            await ws.send(chunk)
        # `send` returns without suspending while the socket takes the bytes,
        # so a source that never suspends either would hold the loop, and the
        # reader would see nothing until the last chunk.
        await asyncio.sleep(0)
    await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
    await ws.send(json.dumps({"type": "input_audio_buffer.clear"}))


async def _aiter(chunks: Union[Iterable[bytes], AsyncIterator[bytes]]) -> AsyncIterator[bytes]:
    """Iterate either a sync or an async source of chunks."""
    if hasattr(chunks, "__aiter__"):
        async for c in chunks:  # type: ignore[union-attr]
            yield c
    else:
        for c in chunks:  # type: ignore[union-attr]
            yield c
