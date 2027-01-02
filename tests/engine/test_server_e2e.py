"""One real server, end to end: the ``oasr-server`` a user starts, on a released checkpoint.

Everything else that tests the front-end drives a scripted fake engine (the Rust
integration tests) or a stub server (``test_client.py``).  That left the join --
the Rust listeners, the dispatcher, the Python engine and a real model in one
process -- to scripts someone had to remember to run, and a server that failed
to start, or answered one transport and not another, passed every suite.

This file is that join.  It starts the server as a subprocess on Whisper tiny,
talks to it over each transport with the same audio, and then asks it to stop.
The transports must agree: it is one engine behind three front doors.
"""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any, Iterator, List, Optional, Tuple

import assets
import pytest
from helpers import REPO_ROOT

# The gRPC tests take their stubs from `benchmarks`, which is not an installed package:
# `python -m pytest` finds it in the working directory, a bare `pytest` does not.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.requires_assets("OASR_CORE", "WHISPER_CKPT", "AUDIO_PATH"),
]

#: A cold kernel cache compiles before the server is ready; a warm one takes seconds.
READY_TIMEOUT_S = 900.0
#: ``--shutdown-grace-secs`` is 10 and the engines get 15 s after it.
EXIT_TIMEOUT_S = 60.0

# localhost must not go through a proxy the environment happens to export.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_GRPC_LOCAL = [("grpc.enable_http_proxy", 0)]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _bearer(key: Optional[str]) -> dict:
    return {"Authorization": f"Bearer {key}"} if key else {}


def _get(url: str, timeout: float = 5.0, *, key: Optional[str] = None) -> Tuple[int, bytes]:
    try:
        with _OPENER.open(urllib.request.Request(url, headers=_bearer(key)), timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _exchange(url: str, *, headers: Optional[dict] = None) -> Tuple[int, dict, bytes]:
    """A GET that also returns the response's headers, lower-cased."""
    request = urllib.request.Request(url, headers=headers or {})
    try:
        with _OPENER.open(request, timeout=10.0) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


def _post_audio(
    url: str, path: str, *, key: Optional[str] = None, **fields: Any
) -> Tuple[int, bytes]:
    return _post_audio_as(url, path, key=key, **fields)[::2]


def _post_audio_as(
    url: str,
    path: str,
    *,
    key: Optional[str] = None,
    request_id: Optional[str] = None,
    **fields: Any,
) -> Tuple[int, dict, bytes]:
    """An upload, returning the response's headers (lower-cased) as well."""
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in {"model": "whisper-1", **fields}.items():
        # A list sends the field once per value, as `timestamp_granularities[]` is sent.
        for item in value if isinstance(value, (list, tuple)) else [value]:
            parts.append(
                (
                    f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"'
                    f"\r\n\r\n{item}\r\n"
                ).encode()
            )
    parts.append(
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            f'filename="{Path(path).name}"\r\nContent-Type: application/octet-stream\r\n\r\n'
        ).encode()
        + Path(path).read_bytes()
        + f"\r\n--{boundary}--\r\n".encode()
    )
    named = {"x-request-id": request_id} if request_id else {}
    request = urllib.request.Request(
        url,
        data=b"".join(parts),
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            **_bearer(key),
            **named,
        },
    )
    try:
        with _OPENER.open(request, timeout=120.0) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


def _quietly(call, *args) -> None:
    """Run ``call``; whatever it raises is not this caller's business."""
    try:
        call(*args)
    except Exception:  # noqa: BLE001
        pass


def _words(text: str) -> list[str]:
    return "".join(c.lower() if c.isalnum() else " " for c in text).split()


class _Server:
    def __init__(self, proc: subprocess.Popen, http_port: int, grpc_port: int, log: Path) -> None:
        self.proc = proc
        self.http = f"http://127.0.0.1:{http_port}"
        self.ws = f"ws://127.0.0.1:{http_port}/v1/realtime"
        self.grpc = f"127.0.0.1:{grpc_port}"
        self.log = log
        self.transcript: Optional[str] = None
        #: Whether the probes answered (alive, not ready) before the engine had loaded.
        self.answered_while_loading = False

    def log_tail(self, lines: int = 40) -> str:
        return "\n".join(self.log.read_text(errors="replace").splitlines()[-lines:])

    def log_text(self) -> str:
        """The log so far, without the terminal colours the front-end writes."""
        return re.sub(r"\x1b\[[0-9;]*m", "", self.log.read_text(errors="replace"))

    def reference(self, audio: str) -> list[str]:
        """The upload route's transcript of *audio*, which every other transport must match."""
        if self.transcript is None:
            status, body = _post_audio(f"{self.http}/v1/audio/transcriptions", audio)
            assert status == 200, body
            self.transcript = json.loads(body)["text"]
        return _words(self.transcript)


#: A server whose engine can be made to fault, for real, from outside.
#:
#: While ``OASR_E2E_FAULT`` names a file that exists, the next call of the
#: method named in it indexes a device tensor out of range first.  That is a
#: device-side assert: the CUDA context is gone for the life of the process,
#: which is the failure these tests are about and one that cannot be faked.
#:
#: The assert is asynchronous: the host goes on, and the first call to check
#: for errors reports it.  ``<method>`` leaves that to the engine, as a fault
#: in one of its own kernels would.  ``<method>:observed`` waits for the device
#: first, so the context is known to be dead before the engine's next call.
#: ``<method>:hang`` does not fault at all: it never returns, and holds the
#: interpreter's lock while it does not, as a native call stuck in the driver.
_FAULTY_SERVER = """
import os
import sys

import torch

from oasr.engine.engine import ASREngine

TRIGGER = os.environ["OASR_E2E_FAULT"]


def _faulting(name):
    real = getattr(ASREngine, name)

    def call(self, *args, **kwargs):
        if os.path.exists(TRIGGER):
            wanted, _, how = open(TRIGGER).read().strip().partition(":")
            if wanted == name:
                os.unlink(TRIGGER)
                if how == "hang":
                    import ctypes

                    ctypes.PyDLL(None).sleep(100000)  # PyDLL keeps the GIL
                table = torch.zeros(4, device=self._device)
                table[torch.tensor([10], device=self._device)]  # asserts on the device
                if how == "observed":
                    try:
                        torch.cuda.synchronize(self._device)
                    except RuntimeError:
                        pass
        return real(self, *args, **kwargs)

    setattr(ASREngine, name, call)


_faulting("step")
_faulting("health_check")

from oasr._server_cli import main  # noqa: E402

sys.argv = ["oasr-server", *sys.argv[1:]]
main()
"""


def _start_server(
    workdir: Path,
    *flags: str,
    program: Optional[Path] = None,
    env: Optional[dict] = None,
    ckpt_asset: str = "WHISPER_CKPT",
    from_environment: bool = False,
) -> _Server:
    """Start a server (on Whisper tiny unless told otherwise) and wait until it is ready.

    With *from_environment* the checkpoint and the two addresses are given as
    ``OASR_*`` variables and the command line carries no flag of its own.
    """
    ckpt = assets.require(ckpt_asset)
    http_port, grpc_port = _free_port(), _free_port()
    log = workdir / "server.log"
    launcher = [str(program)] if program else ["-m", "oasr._server_cli"]
    # No --service-mode and no --long-form: the defaults are what a first-time
    # user runs, and with them Whisper used to exit at start-up (the default
    # mode was streaming, which it cannot do).
    settings = {
        "ckpt-dir": str(ckpt),
        "http-bind": f"127.0.0.1:{http_port}",
        "grpc-bind": f"127.0.0.1:{grpc_port}",
    }
    if from_environment:
        argv: List[str] = []
        named = {
            "OASR_" + name.upper().replace("-", "_"): value for name, value in settings.items()
        }
    else:
        argv = [part for name, value in settings.items() for part in (f"--{name}", value)]
        named = {}
    with open(log, "wb") as sink:
        proc = subprocess.Popen(
            [sys.executable, *launcher, *argv, *flags],
            stdout=sink,
            stderr=subprocess.STDOUT,
            env={**os.environ, **named, **(env or {})},
        )
    srv = _Server(proc, http_port, grpc_port, log)
    deadline = time.monotonic() + READY_TIMEOUT_S
    try:
        while True:
            if proc.poll() is not None:
                pytest.fail(
                    f"oasr-server exited with {proc.returncode} before it was ready:\n{srv.log_tail()}"
                )
            try:
                alive = _get(f"{srv.http}/healthz", timeout=2.0)[0]
                status, body = _get(f"{srv.http}/readyz", timeout=2.0)
                if status == 200:
                    break
                if alive == 200 and status == 503 and b"loading" in body:
                    srv.answered_while_loading = True
            except OSError:
                pass  # not listening yet
            if time.monotonic() > deadline:
                pytest.fail(
                    f"oasr-server was not ready after {READY_TIMEOUT_S:.0f} s:\n{srv.log_tail()}"
                )
            time.sleep(0.05)
    except BaseException:
        _stop(srv)
        raise
    return srv


def _stop(srv: _Server) -> None:
    if srv.proc.poll() is None:
        srv.proc.kill()
        srv.proc.wait(timeout=30)


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Server]:
    srv = _start_server(tmp_path_factory.mktemp("oasr-server"))
    try:
        yield srv
    finally:
        _stop(srv)


def _faulty_server(tmp_path: Path, *flags: str) -> Tuple[_Server, Path]:
    program = tmp_path / "faulty_server.py"
    program.write_text(_FAULTY_SERVER)
    trigger = tmp_path / "fault"
    srv = _start_server(tmp_path, *flags, program=program, env={"OASR_E2E_FAULT": str(trigger)})
    return srv, trigger


@pytest.fixture
def faulty(tmp_path: Path) -> Iterator[Tuple[_Server, Path]]:
    """A server of its own, and the file that makes its engine fault."""
    srv, trigger = _faulty_server(tmp_path, "--health-check-interval-secs", "1")
    try:
        yield srv, trigger
    finally:
        _stop(srv)


@pytest.fixture(scope="module")
def audio() -> str:
    return str(assets.require("AUDIO_PATH"))


@pytest.fixture(scope="module")
def pcm24(pcm: Tuple[bytes, int]) -> bytes:
    """The fixture utterance as OpenAI's clients send audio: 16-bit mono at 24 kHz."""
    np = pytest.importorskip("numpy")
    soxr = pytest.importorskip("soxr")
    samples, rate = pcm
    wave_ = np.frombuffer(samples, dtype=np.int16).astype(np.float32) / 32768.0
    at24 = soxr.resample(wave_, rate, 24000, quality="HQ")
    return (np.clip(at24, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


def _openai_session_update(turn_detection: Optional[dict], language: Optional[str] = "en") -> dict:
    """The ``session.update`` LiveKit's and Pipecat's OpenAI clients send."""
    transcription = {"model": "gpt-4o-mini-transcribe"}
    if language:
        transcription["language"] = language
    audio_input = {
        "format": {"type": "audio/pcm", "rate": 24000},
        "transcription": transcription,
        "turn_detection": turn_detection,
    }
    return {
        "type": "session.update",
        "session": {"type": "transcription", "audio": {"input": audio_input}},
    }


class _Realtime:
    """A realtime session driven the way OpenAI's clients drive one."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.sock = None
        self.event_ids: list = []

    async def __aenter__(self) -> "_Realtime":
        import websockets

        self.sock = await websockets.connect(self.url, proxy=None, max_size=None)
        return self

    async def __aexit__(self, *exc) -> None:
        await self.sock.close()

    async def send(self, event: dict) -> None:
        await self.sock.send(json.dumps(event))

    async def append(self, pcm16: bytes, chunk_ms: int = 50, rate: int = 24000, pace: float = 0.0):
        """Base64 chunks, as both clients send them; ``pace`` seconds between chunks."""
        import asyncio
        import base64

        step = rate * 2 * chunk_ms // 1000
        for start in range(0, len(pcm16), step):
            chunk = base64.b64encode(pcm16[start : start + step]).decode()
            await self.send({"type": "input_audio_buffer.append", "audio": chunk})
            if pace:
                await asyncio.sleep(pace)

    async def event(self, timeout: float = 120.0) -> dict:
        import asyncio

        event = json.loads(await asyncio.wait_for(self.sock.recv(), timeout=timeout))
        assert isinstance(event.get("event_id"), str), f"an event with no id: {event}"
        self.event_ids.append(event["event_id"])
        return event

    async def turn(self) -> dict:
        """Read one turn's events; returns its transcript, ids, deltas and event types."""
        seen = {"deltas": [], "types": [], "previous_item_id": None, "item_id": None}
        while True:
            event = await self.event()
            kind = event["type"]
            seen["types"].append(kind)
            if kind == "error":
                raise AssertionError(event)
            if kind == "input_audio_buffer.committed":
                seen["item_id"] = event["item_id"]
                seen["previous_item_id"] = event["previous_item_id"]
            elif kind.endswith("transcription.delta"):
                assert event["item_id"] == seen["item_id"] or seen["item_id"] is None, event
                seen["deltas"].append(event["delta"])
            elif kind.endswith("transcription.completed"):
                seen["item_id"] = seen["item_id"] or event["item_id"]
                assert event["item_id"] == seen["item_id"], event
                seen["transcript"] = event["transcript"]
                return seen

    async def end(self) -> None:
        """Say the input is over, as LiveKit does: one last commit, and a clear."""
        await self.send({"type": "input_audio_buffer.commit", "event_id": "end"})
        await self.send({"type": "input_audio_buffer.clear"})

    async def turns(self) -> List[dict]:
        """Read every turn, up to the answer to the clear that :meth:`end` sent."""
        turns, current = [], {"types": [], "deltas": []}
        while True:
            event = await self.event()
            kind = event["type"]
            if kind == "input_audio_buffer.cleared":
                return turns
            if kind == "error":
                # Only the empty commit may be answered with one.
                assert event["error"]["code"] == "input_audio_buffer_commit_empty", event
                assert event["error"]["event_id"] == "end", event
                continue
            current["types"].append(kind)
            if kind == "input_audio_buffer.committed":
                current.update(item_id=event["item_id"], previous=event["previous_item_id"])
            elif kind.endswith("transcription.delta"):
                current["deltas"].append(event["delta"])
            elif kind.endswith("transcription.completed"):
                assert event["item_id"] == current.get("item_id"), event
                current.update(
                    transcript=event["transcript"], finish_reason=event.get("finish_reason")
                )
                turns.append(current)
                current = {"types": [], "deltas": []}


def _silence(seconds: float) -> bytes:
    return b"\x00\x00" * int(24000 * seconds)


#: Turns that end at a pause, for a session that asks for it.
SERVER_VAD = {"type": "server_vad", "silence_duration_ms": 800}


def _turns_at_any_pace(
    srv: _Server, pcm24: bytes, turn_detection: Optional[dict] = SERVER_VAD
) -> List[Tuple[str, Optional[str]]]:
    """The turns of a recording of three utterances, which its pace must not change.

    Sent in one message, in many without a pause, and at ten times real time.
    Each turn is its transcript and its ``finish_reason``.
    """
    import asyncio

    recording = (pcm24 + _silence(2.5)) * 3

    async def transcripts(chunk_ms: int, pace: float) -> List[Tuple[str, Optional[str]]]:
        async with _Realtime(f"{srv.ws}?intent=transcription") as session:
            await session.event()  # session.created
            await session.send(_openai_session_update(turn_detection, language=None))
            await session.event()  # session.updated

            async def speak() -> None:
                await session.append(recording, chunk_ms=chunk_ms, pace=pace)
                await session.end()

            speaking = asyncio.create_task(speak())
            turns = await session.turns()
            await speaking
            return [(turn["transcript"], turn["finish_reason"]) for turn in turns]

    paced = asyncio.run(transcripts(50, 0.005))
    assert asyncio.run(transcripts(3_600_000, 0.0)) == paced, "sent in one message"
    assert asyncio.run(transcripts(50, 0.0)) == paced, "sent without a pause"
    return paced


@pytest.fixture(scope="module")
def pcm(audio: str) -> Tuple[bytes, int]:
    with wave.open(audio) as wav:
        assert (
            wav.getsampwidth() == 2 and wav.getnchannels() == 1
        ), "AUDIO_PATH must be mono 16-bit PCM"
        return wav.readframes(wav.getnframes()), wav.getframerate()


def _srt_cues(body: str) -> List[Tuple[float, float, List[str]]]:
    """``[(start, end, lines)]`` of an SRT body."""

    def seconds(stamp: str) -> float:
        clock, millis = stamp.split(",")
        hours, minutes, secs = clock.split(":")
        return int(hours) * 3600 + int(minutes) * 60 + int(secs) + int(millis) / 1000

    cues = []
    for block in body.strip().split("\n\n"):
        lines = block.split("\n")
        start, _arrow, end = lines[1].split(" ")
        cues.append((seconds(start), seconds(end), lines[2:]))
    return cues


class TestWhatAnUploadAsksFor:
    """A field of the request is acted on, or refused by name.

    Ahead of ``TestOneEngineBehindThreeFrontDoors`` in this file on purpose:
    that class's last test stops the server both share.

    An unknown field was read and dropped, ``prompt`` was taken and did
    nothing, unlabelled audio came back as English, and subtitles were one cue
    for the whole file.
    """

    #: The route under test, on whichever port the server took.
    @staticmethod
    def _url(server: _Server) -> str:
        return f"{server.http}/v1/audio/transcriptions"

    @pytest.fixture(scope="class")
    def long_audio(self, pcm: Tuple[bytes, int], tmp_path_factory: pytest.TempPathFactory) -> str:
        """About 45 s: the utterance again and again, 0.8 s apart."""
        samples, rate = pcm
        pause = b"\x00\x00" * int(rate * 0.8)
        repeats = int(45 * rate * 2 / (len(samples) + len(pause))) + 1
        path = tmp_path_factory.mktemp("upload") / "long.wav"
        with wave.open(str(path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(rate)
            out.writeframes((samples + pause) * repeats)
        return str(path)

    def test_the_model_says_what_it_acts_on(self, server: _Server) -> None:
        status, body = _get(f"{server.http}/v1/models")
        assert status == 200, body
        info = json.loads(body)["data"][0]["info"]
        assert info["request_options"] == ["language", "prompt", "task"]
        assert info["word_timings"] == ["offline"]

    def test_subtitles_are_cut_into_cues_a_viewer_can_read(
        self, server: _Server, long_audio: str
    ) -> None:
        status, body = _post_audio(self._url(server), long_audio, response_format="srt")
        assert status == 200, body
        cues = _srt_cues(body.decode())
        assert len(cues) >= 5, "one cue for the whole file is what this used to be"
        for start, end, lines in cues:
            assert 0 < end - start <= 7.001, (start, end)
            assert 1 <= len(lines) <= 2 and all(len(line) <= 42 for line in lines), lines
        assert all(b[0] >= a[1] for a, b in zip(cues, cues[1:])), "cues overlap"
        status, plain = _post_audio(self._url(server), long_audio)
        assert status == 200, plain
        said = [word for _s, _e, lines in cues for line in lines for word in _words(line)]
        assert said == _words(json.loads(plain)["text"])

        status, vtt = _post_audio(self._url(server), long_audio, response_format="vtt")
        assert status == 200, vtt
        assert vtt.decode().startswith("WEBVTT\n\n")
        assert vtt.decode().count(" --> ") == len(cues)

    def test_segments_sit_on_the_word_timings(self, server: _Server, long_audio: str) -> None:
        status, body = _post_audio(
            self._url(server),
            long_audio,
            response_format="verbose_json",
            **{"timestamp_granularities[]": ["segment", "word"]},
        )
        assert status == 200, body
        verbose = json.loads(body)
        segments, words = verbose["segments"], verbose["words"]
        assert len(segments) >= 5
        starts = {round(word["start"], 3) for word in words}
        ends = [word["end"] for word in words]
        for segment in segments:
            assert segment["end"] - segment["start"] <= 7.001
            assert round(segment["start"], 3) in starts
            assert min(abs(segment["end"] - end) for end in ends) <= 0.1
        assert all(b["start"] >= a["end"] for a, b in zip(segments, segments[1:]))
        assert _words(" ".join(s["text"] for s in segments)) == _words(verbose["text"])

    def test_the_language_is_detected_or_the_one_that_was_named(
        self, server: _Server, audio: str
    ) -> None:
        status, body = _post_audio(self._url(server), audio, response_format="verbose_json")
        assert status == 200, body
        assert json.loads(body)["language"] == "en"
        status, body = _post_audio(
            self._url(server), audio, response_format="verbose_json", language="fr"
        )
        assert status == 200, body
        assert json.loads(body)["language"] == "fr"

    @pytest.mark.requires_assets("OASR_PARAFORMER_CKPT")
    def test_unlabelled_mandarin_is_not_transcribed_as_english(self, server: _Server) -> None:
        sample = Path(assets.require("OASR_PARAFORMER_CKPT")) / "example" / "asr_example.wav"
        assets.require_contents(
            "OASR_PARAFORMER_CKPT", sample.exists(), "has no example/asr_example.wav"
        )
        status, body = _post_audio(self._url(server), str(sample), response_format="verbose_json")
        assert status == 200, body
        verbose = json.loads(body)
        assert verbose["language"] == "zh"
        assert sum("\u4e00" <= c <= "\u9fff" for c in verbose["text"]) >= 5, verbose["text"]

    def test_an_unknown_field_is_refused_by_name(self, server: _Server, audio: str) -> None:
        status, body = _post_audio(self._url(server), audio, diarize="true")
        assert status == 400, body
        error = json.loads(body)["error"]
        assert error["param"] == "diarize" and "diarize" in error["message"], error

    def test_a_prompt_is_taken_and_one_that_spells_a_control_token_is_not(
        self, server: _Server, audio: str
    ) -> None:
        status, body = _post_audio(self._url(server), audio, prompt="Glossary: Gutenberg, Caxton.")
        assert status == 200, body
        assert len(_words(json.loads(body)["text"])) >= 3
        status, body = _post_audio(self._url(server), audio, prompt="go <|notimestamps|> on")
        assert status == 400, body
        assert "control token" in json.loads(body)["error"]["message"], body

    def test_a_browser_recording_is_transcribed(self, server: _Server) -> None:
        """WebM/Opus is what ``MediaRecorder`` writes; it was answered 501."""
        recording = REPO_ROOT / "rust/crates/oasr-asr/tests/fixtures/speech.webm"
        status, body = _post_audio(self._url(server), str(recording))
        assert status == 200, body
        heard = _words(json.loads(body)["text"])
        assert {"printing", "sense", "concerned"} <= set(heard), heard


class TestOneEngineBehindThreeFrontDoors:
    """In file order: the last test stops the server the others share."""

    def test_the_probes_answer_and_the_model_is_listed(self, server: _Server) -> None:
        assert _get(f"{server.http}/healthz")[0] == 200
        assert _get(f"{server.http}/readyz")[0] == 200
        status, body = _get(f"{server.http}/v1/models")
        assert status == 200
        (model,) = json.loads(body)["data"]
        # `auto` resolved against the checkpoint: Whisper has no chunk forward.
        assert model["info"]["service_mode"] == "offline"
        # Published by name.  It used to be the checkpoint's absolute path on
        # the server, in a route every client can read.
        assert model["id"] == Path(assets.require("WHISPER_CKPT")).name
        assert "ckpt_dir" not in model["info"]

    def test_an_upload_is_transcribed(self, server: _Server, audio: str) -> None:
        words = server.reference(audio)
        assert len(words) >= 3, f"a transcript of real speech, got {server.transcript!r}"
        status, body = _post_audio(
            f"{server.http}/v1/audio/transcriptions", audio, response_format="verbose_json"
        )
        assert status == 200, body
        verbose = json.loads(body)
        assert _words(verbose["text"]) == words
        assert verbose["duration"] > 0

    def test_a_file_longer_than_the_models_window_is_transcribed(
        self, server: _Server, audio: str, pcm: Tuple[bytes, int], tmp_path: Path
    ) -> None:
        """Whisper's window is 30 s.  A longer file used to be refused with a 400
        unless the server had been started with ``--long-form``."""
        samples, rate = pcm
        pause = b"\x00\x00" * int(rate * 0.8)
        repeats = int(45 * rate * 2 / (len(samples) + len(pause))) + 1
        long_path = tmp_path / "long.wav"
        with wave.open(str(long_path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(rate)
            out.writeframes((samples + pause) * repeats)
        status, body = _post_audio(f"{server.http}/v1/audio/transcriptions", str(long_path))
        assert status == 200, body
        once = server.reference(audio)
        # Every repetition is heard: not the first 30 s alone, which is what a
        # truncating frontend would return.
        assert len(_words(json.loads(body)["text"])) >= 0.8 * repeats * len(once)

    def test_a_bad_request_is_refused_and_the_server_stays_up(
        self, server: _Server, audio: str
    ) -> None:
        status, body = _post_audio(
            f"{server.http}/v1/audio/transcriptions", audio, response_format="no-such-format"
        )
        assert status == 400, body
        assert "error" in json.loads(body)
        assert _get(f"{server.http}/readyz")[0] == 200

    def test_the_realtime_websocket_gives_the_same_transcript(
        self, server: _Server, audio: str, pcm: Tuple[bytes, int]
    ) -> None:
        websockets = pytest.importorskip("websockets")
        import asyncio

        samples, rate = pcm

        async def run() -> str:
            async with websockets.connect(server.ws, proxy=None, max_size=None) as sock:
                await sock.send(
                    json.dumps(
                        {
                            "type": "session.update",
                            "session": {"sample_rate": rate, "encoding": "LINEAR16"},
                        }
                    )
                )
                step = rate // 5 * 2  # 200 ms of 16-bit samples
                for start in range(0, len(samples), step):
                    await sock.send(samples[start : start + step])
                await sock.send(json.dumps({"type": "input_audio_buffer.commit"}))
                while True:
                    event = json.loads(await asyncio.wait_for(sock.recv(), timeout=120.0))
                    if event["type"] == "error":
                        raise AssertionError(event)
                    if event["type"].endswith("transcription.completed"):
                        return str(event["transcript"])

        assert _words(asyncio.run(run())) == server.reference(audio)

    def test_grpc_health_reports_serving(self, server: _Server) -> None:
        grpc = pytest.importorskip("grpc")
        with grpc.insecure_channel(server.grpc, options=_GRPC_LOCAL) as channel:
            check = channel.unary_unary(
                "/grpc.health.v1.Health/Check",
                request_serializer=lambda raw: raw,
                response_deserializer=lambda raw: raw,
            )
            # HealthCheckRequest{} is empty; HealthCheckResponse{status: SERVING} is field 1 = 1.
            assert check(b"", timeout=10.0) == b"\x08\x01"

    def test_grpc_recognize_gives_the_same_transcript(
        self, server: _Server, audio: str, pcm: Tuple[bytes, int]
    ) -> None:
        grpc = pytest.importorskip("grpc")
        pytest.importorskip("grpc_tools")
        from benchmarks.asrbench.backends import grpc_speech

        pb, pb_grpc = grpc_speech.stubs()
        samples, rate = pcm
        request = pb.RecognizeRequest(
            config=grpc_speech.recognition_config(pb, "LINEAR16", rate),
            audio=pb.RecognitionAudio(content=samples),
        )
        with grpc.insecure_channel(server.grpc, options=grpc_speech.CHANNEL_OPTIONS) as channel:
            response = pb_grpc.SpeechStub(channel).Recognize(request, timeout=120.0)
        text = " ".join(result.alternatives[0].transcript for result in response.results)
        assert _words(text) == server.reference(audio)

    def test_a_realtime_session_carries_many_turns_as_pipecat_drives_it(
        self, server: _Server, audio: str, pcm24: bytes
    ) -> None:
        """Pipecat's OpenAI client, message for message: the nested session at
        24 kHz with turn detection off, base64 audio, one commit per turn.

        The socket used to close after the first transcript, and this session
        shape was accepted without being applied: 24 kHz audio read at 16 kHz.
        """
        import asyncio

        reference = server.reference(audio)

        async def run() -> list:
            async with _Realtime(f"{server.ws}?intent=transcription") as session:
                created = await session.event()
                assert created["type"] == "session.created", created
                assert created["session"]["audio"]["input"]["format"]["rate"] == 24000
                await session.send(_openai_session_update(turn_detection=None))
                updated = await session.event()
                assert updated["type"] == "session.updated", updated
                assert updated["session"]["audio"]["input"]["transcription"]["language"] == "en"

                turns = []
                for _ in range(3):
                    await session.append(pcm24)
                    await session.send({"type": "input_audio_buffer.commit"})
                    turns.append(await session.turn())
                # ... and the socket is still open: a commit with nothing behind it
                # is answered, in OpenAI's words, rather than met with a close.
                await session.send({"type": "input_audio_buffer.commit", "event_id": "c9"})
                empty = await session.event()
                assert empty["error"]["code"] == "input_audio_buffer_commit_empty", empty
                assert empty["error"]["event_id"] == "c9"
                return turns

        turns = asyncio.run(run())
        assert [_words(t["transcript"]) for t in turns] == [reference] * 3
        items = [t["item_id"] for t in turns]
        assert len(set(items)) == 3, "turns share an item id"
        assert [t["previous_item_id"] for t in turns] == [None, items[0], items[1]]

    def test_every_answer_names_its_request(
        self, server: _Server, audio: str, pcm: Tuple[bytes, int]
    ) -> None:
        """``x-request-id``: the caller's own comes back, one is made otherwise,
        and the server's log has it on the lines written for that request.  No
        header named a request before, so a caller's report of a failure could
        not be matched to anything in the log."""
        # A caller's id is returned, on a success and on a refusal.
        status, headers, _ = _post_audio_as(
            f"{server.http}/v1/audio/transcriptions", audio, request_id="e2e-upload-7f3a"
        )
        assert status == 200
        assert headers["x-request-id"] == "e2e-upload-7f3a"
        status, headers, _ = _exchange(
            f"{server.http}/v1/nothing", headers={"x-request-id": "e2e-lost"}
        )
        assert (status, headers["x-request-id"]) == (404, "e2e-lost")

        # None sent: the server makes one.
        status, headers, _ = _exchange(f"{server.http}/v1/models")
        made = headers["x-request-id"]
        assert status == 200 and re.fullmatch(r"[0-9a-f]{32}", made), made

        # The line that reports the upload is under its id.
        reported = [line for line in server.log_text().splitlines() if "e2e-upload-7f3a" in line]
        assert any("transcript_chars=" in line for line in reported), server.log_tail()

        # gRPC: metadata in, metadata out.
        grpc = pytest.importorskip("grpc")
        pytest.importorskip("grpc_tools")
        from benchmarks.asrbench.backends import grpc_speech

        pb, pb_grpc = grpc_speech.stubs()
        samples, rate = pcm
        request = pb.RecognizeRequest(
            config=grpc_speech.recognition_config(pb, "LINEAR16", rate),
            audio=pb.RecognitionAudio(content=samples),
        )
        with grpc.insecure_channel(server.grpc, options=grpc_speech.CHANNEL_OPTIONS) as channel:
            _, call = pb_grpc.SpeechStub(channel).Recognize.with_call(
                request, timeout=120.0, metadata=(("x-request-id", "e2e-rpc-42"),)
            )
            assert dict(call.initial_metadata())["x-request-id"] == "e2e-rpc-42"
            _, call = pb_grpc.SpeechStub(channel).Recognize.with_call(request, timeout=120.0)
            assert re.fullmatch(r"[0-9a-f]{32}", dict(call.initial_metadata())["x-request-id"])
        assert any("e2e-rpc-42" in line for line in server.log_text().splitlines())

    def test_the_metrics_say_how_fast_a_final_is_and_how_many_sessions_are_open(
        self, server: _Server, audio: str, pcm: Tuple[bytes, int]
    ) -> None:
        """What a deployment is watched and scaled by, and that nothing exported:
        how an upload's wall time compares with its audio, how long a final took
        once the caller stopped, and how many sessions are open now.  It counts
        an upload and a turn of its own, so it does not need the tests above."""
        import asyncio

        uploads = 'oasr_request_real_time_factor_count{api="openai",mode="offline"}'
        faster = 'oasr_request_real_time_factor_bucket{api="openai",mode="offline",le="1"}'
        finals = 'oasr_time_to_final_seconds_count{api="realtime"}'
        sessions = 'oasr_sessions_active{api="realtime"}'
        samples, rate = pcm

        def scrape() -> dict:
            status, body = _get(f"{server.http}/metrics")
            assert status == 200
            series = {}
            for line in body.decode().splitlines():
                if line and not line.startswith("#"):
                    name, _, value = line.rpartition(" ")
                    series[name] = float(value)
            return series

        async def one_turn() -> float:
            async with _Realtime(server.ws) as session:
                assert (await session.event())["type"].endswith("session.created")
                is_open = scrape()[sessions]
                audio_format = {"sample_rate": rate, "encoding": "LINEAR16"}
                await session.send({"type": "session.update", "session": audio_format})
                await session.append(samples, rate=rate)
                await session.send({"type": "input_audio_buffer.commit"})
                assert _words((await session.turn())["transcript"]) == server.reference(audio)
                return is_open

        server.reference(audio)  # a server's first request may have a kernel to compile
        before = scrape()  # a series is absent until something is counted in it
        assert before.get(sessions, 0) == 0
        status, body = _post_audio(f"{server.http}/v1/audio/transcriptions", audio)
        assert status == 200, body
        assert asyncio.run(one_turn()) == 1

        seen = scrape()
        assert seen[uploads] == before[uploads] + 1
        # Whisper tiny on a GPU transcribes far faster than it is spoken.
        assert seen[faster] == before[faster] + 1
        assert seen[finals] == before.get(finals, 0) + 1
        assert seen["oasr_decodes_running"] == 0 and seen["oasr_decodes_waiting"] == 0
        # Closed again: the count follows the socket, not a request.
        deadline = time.monotonic() + 10.0
        while scrape()[sessions] != 0:
            assert time.monotonic() < deadline, "the closed session is still counted"
            time.sleep(0.05)

    def test_the_log_says_how_long_a_transcript_was_not_what_was_said(
        self, server: _Server, audio: str
    ) -> None:
        """Every front-end wrote each transcript into its log line, at the default
        level: reading the logs was reading what people had said.  By now this
        server has answered an upload, a realtime session and two RPCs."""
        said = server.reference(audio)
        assert len(said) >= 8, "the fixture audio is too short to tell"
        log = server.log_text()
        assert "transcript_chars=" in log, "no request was logged at all:\n" + server.log_tail()
        logged = _words(log)
        phrase = said[2:6]  # four words in a row, past any that could be a field name
        runs = [logged[i : i + len(phrase)] for i in range(len(logged) - len(phrase) + 1)]
        assert phrase not in runs, f"the log holds the transcript: {' '.join(phrase)!r}"

    def test_sigterm_drains_and_the_process_exits_cleanly(self, server: _Server) -> None:
        server.proc.send_signal(signal.SIGTERM)
        try:
            code = server.proc.wait(timeout=EXIT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            pytest.fail(
                f"oasr-server was still running {EXIT_TIMEOUT_S:.0f} s after SIGTERM:\n{server.log_tail()}"
            )
        assert code == 0, server.log_tail()
        with pytest.raises(OSError):
            _get(f"{server.http}/readyz", timeout=2.0)


class TestTheServerWhileItLoads:
    """The ports are bound before the engine loads, and the probes answer on them."""

    def test_the_probes_answered_alive_and_not_ready(self, server: _Server) -> None:
        """Until the listeners existed, nothing could tell a loading server from a dead one."""
        assert server.answered_while_loading, (
            "/healthz 200 with /readyz 503 'loading' was never seen during the load:\n"
            + server.log_tail()
        )

    def test_a_port_in_use_fails_the_start_before_the_model_loads(self, tmp_path: Path) -> None:
        """It used to be reported after the load: minutes into a start that could never work."""
        ckpt = assets.require("WHISPER_CKPT")
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))
            taken.listen(1)
            port = taken.getsockname()[1]
            done = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "oasr._server_cli",
                    "--ckpt-dir",
                    str(ckpt),
                    "--http-bind",
                    f"127.0.0.1:{port}",
                    "--grpc-bind",
                    f"127.0.0.1:{_free_port()}",
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
        output = done.stdout + done.stderr
        assert done.returncode != 0, output
        assert "bind http" in output, output
        assert "loading ASREngine" not in output, "the engine was loaded before the port was tried"
        assert "Traceback" not in output, output


class TestADeadEngineTakesTheServerDown:
    """A device-side assert, for real, in a live server.

    Two things used to happen, depending on what the failing path held.  With
    nothing page-locked to free, the engine answered every later request with
    an error and stayed "ready": the executors isolate failures per request,
    the readiness heartbeat only stopped for a step that *raised*, ``/healthz``
    was a constant 200 and nothing ended the process.  Otherwise PyTorch ended
    it from inside a destructor (``terminate``, status 134) the moment the
    failed request's pinned audio was released, and the client waiting on that
    request got a closed connection.

    Now the request is answered with the reason, and the server exits by its
    own decision, status 1, without tearing down what cannot be torn down --
    whenever one of the engine's own calls is the first to see the error.  A
    page-locked buffer released on the ordinary path can still be first, and
    then PyTorch ends the process as before: the two cases below.
    """

    @staticmethod
    def _exit_status(srv: _Server) -> int:
        try:
            return srv.proc.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            pytest.fail(
                "the server was still running 30 s after its engine died:\n" + srv.log_tail()
            )

    def test_a_fault_during_a_request_fails_it_and_ends_the_process(
        self, faulty: Tuple[_Server, Path], audio: str
    ) -> None:
        srv, trigger = faulty
        status, body = _post_audio(f"{srv.http}/v1/audio/transcriptions", audio)
        assert status == 200, body  # a working server, first

        trigger.write_text("step:observed")
        status, body = _post_audio(f"{srv.http}/v1/audio/transcriptions", audio)
        # Answered, and as the engine's failure: not a 200 with an empty
        # transcript, and not a connection closed under the client.
        assert status == 500, (status, body)
        assert "device-side assert triggered" in json.loads(body)["error"]["message"]

        assert self._exit_status(srv) == 1, srv.log_tail()
        log = srv.log.read_text(errors="replace")
        assert "engine is dead" in log and "exiting without teardown" in log, srv.log_tail()
        assert "terminate called" not in log, "PyTorch ended the process, not the server"

    def test_whichever_call_sees_it_first_the_server_does_not_stay_up(
        self, faulty: Tuple[_Server, Path], audio: str
    ) -> None:
        """The fault as a kernel of the engine's own would raise it: unobserved.

        Whether the engine's next call or a released buffer reports it first is
        a race the host cannot settle.  Either way the request is not answered
        as a success, and the process ends with a failure status.
        """
        srv, trigger = faulty
        trigger.write_text("step")
        try:
            status, body = _post_audio(f"{srv.http}/v1/audio/transcriptions", audio)
        except OSError:
            status = None  # PyTorch got there first: the connection went with the process
        assert status is None or status >= 500, (status, body)
        assert self._exit_status(srv) != 0
        assert "device-side assert triggered" in srv.log.read_text(errors="replace")

    def test_a_device_lost_while_idle_is_found_without_a_request(
        self, faulty: Tuple[_Server, Path]
    ) -> None:
        """Nobody is asking for anything; the idle check is what notices."""
        srv, trigger = faulty
        trigger.write_text("health_check")
        assert self._exit_status(srv) == 1, srv.log_tail()
        log = srv.log.read_text(errors="replace")
        assert "the periodic health check" in log, srv.log_tail()
        assert "device-side assert triggered" in log, srv.log_tail()
        assert "terminate called" not in log, "PyTorch ended the process, not the server"


class TestAHungEngineTakesTheServerDown:
    """One step that never returns, holding the interpreter's lock.

    Nothing in the process that needs Python can run again, the engine cannot
    be stopped, and the interpreter cannot be finalized.  The server reports
    not-ready once the step is older than ``--engine-stall-secs``, gives up
    after ``--engine-unready-exit-secs``, and leaves without any of them.
    """

    def test_it_stops_reporting_ready_and_then_exits(self, tmp_path: Path, audio: str) -> None:
        srv, trigger = _faulty_server(
            tmp_path,
            "--engine-stall-secs",
            "2",
            "--engine-unready-exit-secs",
            "2",
            "--shutdown-grace-secs",
            "1",
            "--health-check-interval-secs",
            "0",
        )
        try:
            trigger.write_text("step:hang")
            # Its answer never comes, so it is sent from a thread nobody waits for.
            request = threading.Thread(
                target=lambda: _quietly(_post_audio, f"{srv.http}/v1/audio/transcriptions", audio),
                daemon=True,
            )
            request.start()
            try:
                stalled = None
                deadline = time.monotonic() + 15.0
                while time.monotonic() < deadline and srv.proc.poll() is None:
                    try:
                        status, body = _get(f"{srv.http}/readyz", timeout=2.0)
                    except OSError:
                        break
                    if status == 503 and b"stalled" in body:
                        stalled = body
                        # Alive, as far as a liveness probe goes: it is the
                        # server's own decision to leave that ends it.
                        assert _get(f"{srv.http}/healthz", timeout=2.0)[0] == 200
                        break
                    time.sleep(0.2)
                assert stalled, (
                    "the hung step never made /readyz report a stall:\n" + srv.log_tail()
                )
                # Past the grace, the 15 s the engines get to stop, and a margin.
                try:
                    status = srv.proc.wait(timeout=40.0)
                except subprocess.TimeoutExpired:
                    pytest.fail("the server outlived its hung engine:\n" + srv.log_tail())
                assert status == 1, srv.log_tail()
                log = srv.log.read_text(errors="replace")
                assert "no engine has been able to serve" in log, srv.log_tail()
                assert "exiting without teardown: an engine step is still running" in log
            finally:
                request.join(timeout=10)
        finally:
            _stop(srv)


def _server_processes_under(pid: int) -> List[int]:
    """The ``oasr._server_cli`` processes descended from *pid*, nearest first."""
    parents: dict = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue  # it exited while we looked
        # The command name is in parentheses and may hold spaces; the parent
        # pid is the second field after it.
        parents[int(entry.name)] = (int(stat.rsplit(")", 1)[1].split()[1]), command)
    found, frontier = [], [pid]
    while frontier:
        parent = frontier.pop(0)
        for child, (ppid, command) in parents.items():
            if ppid == parent:
                frontier.append(child)
                if "oasr._server_cli" in command:
                    found.append(child)
    return found


@pytest.fixture(scope="class")
def from_env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Server]:
    """A launcher with one replica, told everything through ``OASR_*`` variables."""
    srv = _start_server(
        tmp_path_factory.mktemp("oasr-env"), from_environment=True, env={"OASR_GPUS": "0"}
    )
    try:
        yield srv
    finally:
        srv.proc.send_signal(signal.SIGTERM)
        try:
            srv.proc.wait(timeout=EXIT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            pass
        _stop(srv)


class TestAServerConfiguredByItsEnvironment:
    """Every flag is an environment variable too; this server has no flag at all.

    It is also a launcher (``OASR_GPUS``), which is the case with a trap in it:
    a replica inherits its launcher's environment, and one that read
    ``OASR_GPUS`` there would start replicas of its own.
    """

    def test_it_serves_without_a_single_flag(self, from_env: _Server, audio: str) -> None:
        status, body = _get(f"{from_env.http}/v1/models")
        assert status == 200, body
        (model,) = json.loads(body)["data"]
        assert model["id"] == Path(assets.require("WHISPER_CKPT")).name
        assert len(from_env.reference(audio)) >= 3, from_env.transcript

    def test_its_replica_is_not_a_launcher_too(self, from_env: _Server) -> None:
        replicas = _server_processes_under(from_env.proc.pid)
        assert len(replicas) == 1, f"{len(replicas)} server processes under the launcher"

    def test_one_request_id_names_the_request_in_both_processes(
        self, from_env: _Server, audio: str
    ) -> None:
        status, headers, _ = _post_audio_as(
            f"{from_env.http}/v1/audio/transcriptions", audio, request_id="e2e-through-launcher"
        )
        assert status == 200
        assert headers["x-request-id"] == "e2e-through-launcher"
        # The launcher's log carries its replica's lines; the replica's report
        # of the upload is under the id the launcher forwarded.
        reported = [
            line for line in from_env.log_text().splitlines() if "e2e-through-launcher" in line
        ]
        assert any("transcript_chars=" in line for line in reported), from_env.log_tail()
        # One made by the launcher is the one that comes back.
        _, headers, _ = _exchange(f"{from_env.http}/v1/models")
        assert re.fullmatch(r"[0-9a-f]{32}", headers["x-request-id"])


@pytest.fixture(scope="class")
def both_modes(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Server]:
    """A launcher with an offline and a streaming replica of one checkpoint."""
    srv = _start_server(
        tmp_path_factory.mktemp("oasr-both-modes"),
        "--replica-set",
        "service-mode=offline",
        # Sized by hand, as the streaming fixture is: the two share a GPU.
        "--replica-set",
        "service-mode=streaming vad-mode=endpoint max-batch-size=4 max-num-blocks=2048",
        ckpt_asset="CKPT_DIR",
    )
    try:
        # The launcher is ready with its first replica; these tests want both.
        deadline = time.monotonic() + READY_TIMEOUT_S
        while True:
            ready = re.findall(
                r"^oasr_router_replica_ready\{[^}]*\} 1$",
                _get(f"{srv.http}/metrics")[1].decode(),
                re.M,
            )
            if len(ready) == 2:
                break
            if srv.proc.poll() is not None or time.monotonic() > deadline:
                pytest.fail(f"the two replicas were not both ready:\n{srv.log_tail()}")
            time.sleep(0.2)
        yield srv
    finally:
        srv.proc.send_signal(signal.SIGTERM)
        try:
            srv.proc.wait(timeout=EXIT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            pass
        _stop(srv)


@pytest.mark.requires_assets("CKPT_DIR")
class TestBothModesBehindOnePort:
    """Two replica sets, one address: uploads to the offline one, sessions to the other.

    Each half is something only one of the two replicas can do, so a request
    sent to the wrong one fails: a streaming server refuses an upload, and an
    offline one refuses a session that asks it to end turns.  Sent to either at
    random, about half of each would be refused.
    """

    ROUNDS = 6

    def test_the_launcher_started_one_replica_of_each_mode(self, both_modes: _Server) -> None:
        assert len(_server_processes_under(both_modes.proc.pid)) == 2
        bound = [line for line in both_modes.log_text().splitlines() if "replica bound" in line]
        # In the order the sets were written: they share a GPU, and the first
        # to start sizes itself from what is free.
        assert [re.search(r"replica=(\d) .*mode=(\w+)", line).groups() for line in bound] == [
            ("0", "offline"),
            ("1", "streaming"),
        ], bound

    def test_every_upload_is_transcribed(self, both_modes: _Server, audio: str) -> None:
        reference = both_modes.reference(audio)
        assert len(reference) >= 3, both_modes.transcript
        for _ in range(self.ROUNDS):
            status, body = _post_audio(f"{both_modes.http}/v1/audio/transcriptions", audio)
            assert status == 200, body
            assert _words(json.loads(body)["text"]) == reference

    def test_every_session_is_a_live_one(self, both_modes: _Server, pcm24: bytes) -> None:
        import asyncio

        server_vad = {"type": "server_vad", "silence_duration_ms": 800}

        async def session() -> dict:
            async with _Realtime(f"{both_modes.ws}?intent=transcription") as live:
                created = await live.event()
                assert created["type"].endswith("session.created"), created
                # Only a streaming engine ends turns itself.
                await live.send(_openai_session_update(server_vad, language=None))
                updated = await live.event()
                assert updated["type"].endswith("session.updated"), updated
                await live.append(pcm24)
                await live.append(b"\x00\x00" * 24000 * 2)
                turn = await live.turn()
                turn["mode"] = created["session"]["mode"]
                return turn

        for _ in range(self.ROUNDS):
            turn = asyncio.run(session())
            assert turn["mode"] == "streaming"
            assert len(_words(turn["transcript"])) >= 3, turn

    def test_an_rpc_goes_where_its_method_is_served(
        self, both_modes: _Server, audio: str, pcm: Tuple[bytes, int]
    ) -> None:
        grpc = pytest.importorskip("grpc")
        pytest.importorskip("grpc_tools")
        from benchmarks.asrbench.backends import grpc_speech

        pb, pb_grpc = grpc_speech.stubs()
        samples, rate = pcm
        config = grpc_speech.recognition_config(pb, "LINEAR16", rate)
        unary = pb.RecognizeRequest(config=config, audio=pb.RecognitionAudio(content=samples))

        def stream():
            yield pb.StreamingRecognizeRequest(
                streaming_config=pb.StreamingRecognitionConfig(config=config, interim_results=True)
            )
            step = rate // 5 * 2  # 200 ms of 16-bit samples
            for start in range(0, len(samples), step):
                yield pb.StreamingRecognizeRequest(audio_content=samples[start : start + step])

        with grpc.insecure_channel(both_modes.grpc, options=grpc_speech.CHANNEL_OPTIONS) as channel:
            stub = pb_grpc.SpeechStub(channel)
            for _ in range(self.ROUNDS):
                # One client connection carries both kinds.
                response = stub.Recognize(unary, timeout=120.0)
                text = " ".join(r.alternatives[0].transcript for r in response.results)
                assert _words(text) == both_modes.reference(audio)
                responses = list(stub.StreamingRecognize(stream(), timeout=120.0))
                finals = [r for resp in responses for r in resp.results if r.is_final]
                interim = [r for resp in responses for r in resp.results if not r.is_final]
                assert finals, responses
                # An offline engine answers a stream with its final alone.
                assert interim, "no interim result: the stream was not served live"

    def test_a_message_that_is_too_large_is_refused_with_the_reason(
        self, both_modes: _Server
    ) -> None:
        """The client is still sending it, here through the launcher, when the
        server refuses it.  The connection used to end there, with no reason."""
        import asyncio

        from oasr.client import AsyncOASRClient, OASRClientError

        async def send() -> None:
            async for _ in AsyncOASRClient(both_modes.http).stream([bytes(18 << 20)]):
                pass

        with pytest.raises(OASRClientError, match="18874368 bytes exceeds the 16777216-byte"):
            asyncio.run(send())


KEY = "e2e-s3cret-key"


@pytest.fixture(scope="class")
def locked(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Server]:
    """A server that asks for a key, and that was told to log transcripts."""
    srv = _start_server(
        tmp_path_factory.mktemp("oasr-locked"),
        "--log-transcripts",
        env={"OASR_API_KEY": KEY},
    )
    try:
        yield srv
    finally:
        _stop(srv)


class TestAServerWithAnApiKey:
    """``OASR_API_KEY`` set: the routes that read audio or describe the deployment ask for it.

    The server had no access control: whoever could reach its port could use
    the GPU, read the model's name and scrape the host's metrics.
    """

    def test_the_probes_answer_without_it(self, locked: _Server) -> None:
        assert _get(f"{locked.http}/healthz")[0] == 200
        assert _get(f"{locked.http}/readyz")[0] == 200

    @pytest.mark.parametrize("path", ["/v1/models", "/metrics"])
    def test_a_get_route_is_refused_without_it_and_served_with_it(
        self, locked: _Server, path: str
    ) -> None:
        status, body = _get(f"{locked.http}{path}")
        assert status == 401, body
        assert json.loads(body)["error"]["code"] == "invalid_api_key"
        assert _get(f"{locked.http}{path}", key="not-the-key")[0] == 401
        assert _get(f"{locked.http}{path}", key=KEY)[0] == 200

    @pytest.mark.parametrize("route", ["/v1/audio/transcriptions", "/v1/audio/translations"])
    def test_an_upload_is_refused_without_it_and_transcribed_with_it(
        self, locked: _Server, audio: str, route: str
    ) -> None:
        assert _post_audio(f"{locked.http}{route}", audio)[0] == 401
        status, body = _post_audio(f"{locked.http}{route}", audio, key=KEY)
        assert status == 200, body
        assert len(_words(json.loads(body)["text"])) >= 8

    def test_the_first_party_client_presents_it(self, locked: _Server, audio: str) -> None:
        from oasr.client import OASRClient, OASRClientError

        assert len(_words(OASRClient(locked.http, api_key=KEY).transcribe(audio).text)) >= 8
        with pytest.raises(OASRClientError, match="(?i)api key") as refused:
            OASRClient(locked.http, api_key="not-the-key").transcribe(audio)
        assert refused.value.status == 401

    def test_the_first_party_client_presents_it_for_a_live_session(
        self, locked: _Server, pcm: Tuple[bytes, int]
    ) -> None:
        """Refused at the handshake, where the client's caller got an exception of
        ``websockets`` that had the status and not the reason."""
        pytest.importorskip("websockets")
        import asyncio

        from oasr.client import AsyncOASRClient, OASRClientError

        samples, rate = pcm

        async def said(key: str) -> str:
            events = AsyncOASRClient(locked.http, api_key=key).stream([samples], sample_rate=rate)
            return " ".join([e.text async for e in events if e.is_final])

        assert len(_words(asyncio.run(said(KEY)))) >= 8
        with pytest.raises(OASRClientError, match="(?i)api key") as refused:
            asyncio.run(said("not-the-key"))
        assert refused.value.status == 401
        assert refused.value.request_id

    def test_a_realtime_session_is_refused_at_the_handshake(
        self, locked: _Server, pcm: Tuple[bytes, int]
    ) -> None:
        websockets = pytest.importorskip("websockets")
        import asyncio

        from websockets.exceptions import InvalidHandshake

        from oasr.client import _ws_header_kwarg

        samples, rate = pcm

        async def session(headers) -> str:
            async with websockets.connect(
                locked.ws, proxy=None, max_size=None, **_ws_header_kwarg(headers)
            ) as sock:
                update = {"sample_rate": rate, "encoding": "LINEAR16"}
                await sock.send(json.dumps({"type": "session.update", "session": update}))
                await sock.send(samples)
                await sock.send(json.dumps({"type": "input_audio_buffer.commit"}))
                while True:
                    event = json.loads(await asyncio.wait_for(sock.recv(), timeout=120.0))
                    if event["type"] == "error":
                        raise AssertionError(event)
                    if event["type"].endswith("transcription.completed"):
                        return str(event["transcript"])

        with pytest.raises(InvalidHandshake) as refused:
            asyncio.run(session({}))
        assert "401" in str(refused.value)
        assert len(_words(asyncio.run(session(_bearer(KEY))))) >= 8

    def test_grpc_asks_for_it_on_speech_and_not_on_health(
        self, locked: _Server, pcm: Tuple[bytes, int]
    ) -> None:
        grpc = pytest.importorskip("grpc")
        pytest.importorskip("grpc_tools")
        from benchmarks.asrbench.backends import grpc_speech

        pb, pb_grpc = grpc_speech.stubs()
        samples, rate = pcm
        request = pb.RecognizeRequest(
            config=grpc_speech.recognition_config(pb, "LINEAR16", rate),
            audio=pb.RecognitionAudio(content=samples),
        )
        with grpc.insecure_channel(locked.grpc, options=grpc_speech.CHANNEL_OPTIONS) as channel:
            stub = pb_grpc.SpeechStub(channel)
            with pytest.raises(grpc.RpcError) as refused:
                stub.Recognize(request, timeout=30.0)
            assert refused.value.code() == grpc.StatusCode.UNAUTHENTICATED
            with pytest.raises(grpc.RpcError) as refused:
                stub.Recognize(request, timeout=30.0, metadata=[("authorization", "Bearer nope")])
            assert refused.value.code() == grpc.StatusCode.UNAUTHENTICATED

            answer = stub.Recognize(
                request, timeout=120.0, metadata=[("authorization", f"Bearer {KEY}")]
            )
            assert len(_words(answer.results[0].alternatives[0].transcript)) >= 8

            check = channel.unary_unary(
                "/grpc.health.v1.Health/Check",
                request_serializer=lambda raw: raw,
                response_deserializer=lambda raw: raw,
            )
            assert check(b"", timeout=10.0) == b"\x08\x01"  # SERVING, to a probe with no key

    def test_log_transcripts_puts_the_text_back(self, locked: _Server, audio: str) -> None:
        """The flag this server was started with, for debugging a private deployment."""
        status, body = _post_audio(f"{locked.http}/v1/audio/transcriptions", audio, key=KEY)
        assert status == 200, body
        said = _words(json.loads(body)["text"])
        logged = _words(locked.log_text())
        phrase = said[2:6]
        runs = [logged[i : i + len(phrase)] for i in range(len(logged) - len(phrase) + 1)]
        assert phrase in runs, "--log-transcripts did not log the transcript"

    def test_the_key_itself_is_never_logged(self, locked: _Server) -> None:
        assert KEY not in locked.log_text()


@pytest.fixture(scope="class")
def streaming(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Server]:
    """A streaming engine that ends turns itself: what a voice agent connects to."""
    srv = _start_server(
        tmp_path_factory.mktemp("oasr-streaming"),
        "--service-mode",
        "streaming",
        "--vad-mode",
        "endpoint",
        # Sized by hand, for a handful of streams: derived from free VRAM, the
        # cache cannot be sized at all on a GPU another job has filled.
        "--max-batch-size",
        "4",
        "--max-num-blocks",
        "2048",
        ckpt_asset="CKPT_DIR",
    )
    try:
        yield srv
    finally:
        _stop(srv)


@pytest.mark.requires_assets("CKPT_DIR")
class TestAVoiceAgentsSession:
    """One socket, a conversation: LiveKit's OpenAI client, message for message.

    The nested session at 24 kHz with ``server_vad``, base64 audio sent without
    pause, no commit until the end of the input.  The server ends each turn
    itself, answers with one ``completed`` event, and stays on the line.
    """

    def test_three_utterances_become_turns_on_one_socket(
        self, streaming: _Server, pcm24: bytes
    ) -> None:
        import asyncio
        from collections import Counter

        # LiveKit's defaults but for the silence that ends a turn: at its 350 ms
        # a read sentence is cut at its commas, which is the detector doing what
        # it was asked and not what this test is about.
        server_vad = {
            "type": "server_vad",
            "threshold": 0.5,
            "prefix_padding_ms": 600,
            "silence_duration_ms": 800,
        }

        async def one_turn() -> list:
            """The same audio as a single committed turn: what the turns should say."""
            async with _Realtime(f"{streaming.ws}?intent=transcription") as session:
                await session.event()  # session.created
                await session.send(_openai_session_update(None, language=None))
                await session.event()  # session.updated
                await session.append(pcm24)
                await session.send({"type": "input_audio_buffer.commit"})
                return _words((await session.turn())["transcript"])

        async def conversation() -> Tuple[list, list]:
            url = f"{streaming.ws}?intent=transcription&model=gpt-4o-mini-transcribe"
            async with _Realtime(url) as session:
                created = await session.event()
                assert created["type"] == "session.created", created
                await session.send(_openai_session_update(server_vad, language=None))
                updated = await session.event()
                assert updated["type"] == "session.updated", updated
                effective = updated["session"]["audio"]["input"]["turn_detection"]
                # What is in effect: the threshold and padding sent are the
                # engine's own here, and are not echoed as though applied.
                assert effective == {"type": "server_vad", "silence_duration_ms": 800}

                async def speak() -> None:
                    # Ten times faster than it was spoken, and never a commit
                    # until the input ends -- which LiveKit signals with one
                    # last commit, whose answer it tells from a failure, and a
                    # clear.
                    for _ in range(3):
                        await session.append(pcm24 + _silence(2.5), pace=0.005)
                    await session.end()

                speaking = asyncio.create_task(speak())
                turns = await session.turns()
                await speaking
                return turns, [*session.event_ids]

        reference = asyncio.run(one_turn())
        assert len(reference) >= 8, reference
        turns, event_ids = asyncio.run(conversation())

        spoken = [t for t in turns if _words(t["transcript"])]
        assert len(spoken) >= 3, f"three utterances, {len(spoken)} turn(s) with words"
        # Everything said three times is heard three times, whatever the turns.
        heard = Counter(w for t in spoken for w in _words(t["transcript"]))
        wanted = Counter(reference * 3)
        missing = sum((wanted - heard).values())
        assert missing <= 0.1 * sum(wanted.values()), (dict(wanted - heard), len(spoken))
        for turn in spoken:
            assert "input_audio_buffer.speech_started" in turn["types"], turn["types"]
            assert turn["deltas"], "no interim results for a turn"
        # One item per turn, each naming the one before it.
        items = [t["item_id"] for t in turns]
        assert len(set(items)) == len(items) and all(items)
        assert [t["previous"] for t in turns] == [None, *items[:-1]]
        assert len(set(event_ids)) == len(event_ids), "event ids repeat"

    def test_a_recording_sent_at_once_is_every_turn_in_it(
        self, streaming: _Server, pcm24: bytes
    ) -> None:
        """The engine ended the first turn with the rest of the recording in its
        hands, and what it had not read went with it: one utterance came back."""
        spoken = [_words(text) for text, _ in _turns_at_any_pace(streaming, pcm24)]
        assert sum(len(words) >= 8 for words in spoken) == 3, spoken

    def test_the_first_party_client_returns_every_utterance(
        self, streaming: _Server, pcm: Tuple[bytes, int]
    ) -> None:
        """It ended at the first final, and this server sends one at every pause:
        the first utterance came back, or nothing of a speaker who began late."""
        import asyncio

        from oasr.client import AsyncOASRClient

        samples, rate = pcm
        pause = b"\x00\x00" * int(2.5 * rate)
        recording = pause * 3 + (samples + pause) * 3

        async def utterances(chunk_ms: int, pace: float) -> List[str]:
            async def chunks():
                step = rate * 2 * chunk_ms // 1000
                for start in range(0, len(recording), step):
                    yield recording[start : start + step]
                    await asyncio.sleep(pace)

            events = AsyncOASRClient(streaming.http).stream(chunks(), sample_rate=rate)
            return [event.text async for event in events if event.is_final]

        paced = asyncio.run(utterances(50, 0.005))
        assert len(paced) == 3 and all(len(_words(text)) >= 8 for text in paced), paced
        assert asyncio.run(utterances(3_600_000, 0.0)) == paced, "sent in one message"

    def test_a_benchmark_session_is_every_utterance_or_a_failure(
        self, streaming: _Server, pcm: Tuple[bytes, int]
    ) -> None:
        """asrbench recorded the first utterance as the transcript of the recording.
        A realtime session holds them all; a gRPC call, which cannot, says so."""
        import asyncio

        import numpy as np

        from benchmarks.asrbench import backends
        from benchmarks.asrbench.audio import split_chunks

        samples, rate = pcm
        speech = np.frombuffer(samples, "<i2").astype(np.float32) / 32768
        pause = np.zeros(int(2.5 * rate), np.float32)

        async def transcript(times: int, **transport: str) -> str:
            recording = split_chunks(np.concatenate([speech, pause] * times), rate // 2)
            options = {"base_url": streaming.http, "sample_rate": rate, **transport}
            backend = backends.create("oasr_server", options, "streaming")
            await backend.load()
            try:
                session = await backend.open_stream()
                for k, chunk in enumerate(recording, 1):
                    await session.send(backend.prepare_chunk(chunk), is_last=k == len(recording))
                    await asyncio.sleep(0.01)
                return (await session.wait_final(60)).text
            finally:
                await backend.close()

        once, thrice = (_words(asyncio.run(transcript(times))) for times in (1, 3))
        assert len(once) >= 8 and len(thrice) >= 2.8 * len(once), (once, thrice)
        with pytest.raises(backends.RequestFailed, match="one utterance"):
            asyncio.run(transcript(3, transport="grpc", grpc_addr=streaming.grpc))

    def test_a_language_this_model_cannot_take_ends_the_session_saying_so(
        self, streaming: _Server, pcm24: bytes
    ) -> None:
        """Both clients send ``language: "en"`` unless told otherwise, and a CTC
        model has no language control.  Refused, by name, when the turn opens:
        never decoded as though the option had meant something."""
        import asyncio

        async def run() -> dict:
            async with _Realtime(f"{streaming.ws}?intent=transcription") as session:
                await session.event()
                await session.send(_openai_session_update(None, language="en"))
                await session.event()
                await session.append(pcm24[: 24000 * 2])
                while True:
                    event = await session.event(timeout=30.0)
                    if event["type"] == "error":
                        return event

        error = asyncio.run(run())["error"]
        assert "language" in error["message"], error

    @pytest.mark.parametrize(
        "script",
        ["examples/recognize/grpc_client.py --rpc streaming_recognize", "scripts/grpc_stream.py"],
    )
    def test_the_grpc_scripts_send_no_language_unless_asked(
        self, streaming: _Server, audio: str, script: str
    ) -> None:
        """Both sent ``en-US`` with every request, which a CTC model refuses, so
        the clients the documentation points at failed on most models that stream."""
        pytest.importorskip("grpc_tools")
        run = subprocess.run(
            [sys.executable, *script.split(), "--addr", streaming.grpc, "--wav", audio],
            cwd=REPO_ROOT,
            env={**os.environ, "no_proxy": "127.0.0.1"},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert run.returncode == 0, run.stderr[-800:]
        final = run.stdout.splitlines()[-1]
        assert "FINAL" in final and len(_words(final.split("text=", 1)[1])) >= 8, final


@pytest.fixture(scope="class")
def streaming_silero(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Server]:
    """:func:`streaming`, with turns ended by a detector of their own."""
    srv = _start_server(
        tmp_path_factory.mktemp("oasr-streaming-silero"),
        *("--service-mode", "streaming", "--max-batch-size", "4", "--max-num-blocks", "2048"),
        *("--vad-mode", "endpoint", "--vad-backend", "silero"),
        *("--vad-model-dir", str(assets.require("SILERO_VAD_DIR"))),
        ckpt_asset="CKPT_DIR",
    )
    try:
        yield srv
    finally:
        _stop(srv)


@pytest.mark.requires_assets("CKPT_DIR", "SILERO_VAD_DIR")
class TestTurnsAWaveformDetectorEnds:
    """Silero judges the audio as it arrives, and the encoder is behind it.

    The turn ended the moment an endpoint was found, with what had been encoded
    by then for a transcript: a few words, or, for a recording sent at once, none.
    """

    def test_a_recording_sent_at_once_is_every_turn_in_it(
        self, streaming_silero: _Server, pcm24: bytes
    ) -> None:
        spoken = [_words(text) for text, _ in _turns_at_any_pace(streaming_silero, pcm24)]
        assert sum(len(words) >= 8 for words in spoken) == 3, spoken

    def test_a_single_utterance_sent_at_once_is_the_whole_utterance(
        self, streaming_silero: _Server, pcm: Tuple[bytes, int]
    ) -> None:
        """The gRPC stream ends with its first utterance; the next is not in it."""
        grpc = pytest.importorskip("grpc")
        pytest.importorskip("grpc_tools")
        from benchmarks.asrbench.backends import grpc_speech

        pb, pb_grpc = grpc_speech.stubs()
        samples, rate = pcm
        silence = b"\x00\x00" * int(2.5 * rate)

        def final(audio: bytes, single_utterance: bool) -> List[str]:
            streaming_config = pb.StreamingRecognitionConfig(
                config=grpc_speech.recognition_config(pb, "LINEAR16", rate),
                single_utterance=single_utterance,
            )
            requests = [
                pb.StreamingRecognizeRequest(streaming_config=streaming_config),
                pb.StreamingRecognizeRequest(audio_content=audio),
            ]
            with grpc.insecure_channel(
                streaming_silero.grpc, options=grpc_speech.CHANNEL_OPTIONS
            ) as channel:
                answers = pb_grpc.SpeechStub(channel).StreamingRecognize(
                    iter(requests), timeout=120.0
                )
                return _words(
                    " ".join(
                        result.alternatives[0].transcript
                        for answer in answers
                        for result in answer.results
                        if result.is_final
                    )
                )

        utterance = final(samples + silence, single_utterance=True)
        assert len(utterance) >= 8, utterance
        assert final((samples + silence) * 3, single_utterance=True) == utterance


@pytest.fixture(scope="class")
def small_cache(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Server]:
    """A streaming engine that ends no turn at a pause, and holds 12.8 s of a stream."""
    srv = _start_server(
        tmp_path_factory.mktemp("oasr-small-cache"),
        *("--service-mode", "streaming", "--max-batch-size", "4", "--max-num-blocks", "80"),
        ckpt_asset="CKPT_DIR",
    )
    try:
        yield srv
    finally:
        _stop(srv)


@pytest.mark.requires_assets("CKPT_DIR")
class TestARecordingLongerThanTheCache:
    """The client ends its turns with a commit, and the engine one that fills its cache.

    What it had been sent past that place went with the turn: all but the first
    12.8 s of a recording sent at once, and a few words at each cut of live speech.
    """

    def test_it_is_every_turn_to_the_end_of_it(self, small_cache: _Server, pcm24: bytes) -> None:
        info = json.loads(_get(f"{small_cache.http}/v1/models")[1])["data"][0]["info"]
        room = info["max_stream_seconds"]
        assert room == pytest.approx(12.8)
        turns = _turns_at_any_pace(small_cache, pcm24, turn_detection=None)
        full = int(3 * (len(pcm24) / 48000 + 2.5) / room)
        assert full >= 2 and [reason for _, reason in turns] == ["length"] * full + [None]

    def test_the_first_party_client_returns_all_that_was_said(
        self, small_cache: _Server, pcm: Tuple[bytes, int]
    ) -> None:
        import asyncio
        from difflib import SequenceMatcher

        from oasr.client import AsyncOASRClient

        samples, rate = pcm

        async def heard(recording: bytes) -> List[str]:
            async def at_once():
                yield recording

            events = AsyncOASRClient(small_cache.http).stream(at_once(), sample_rate=rate)
            return _words(" ".join([e.text async for e in events if e.is_final]))

        once = asyncio.run(heard(samples))
        thrice = asyncio.run(heard((samples + b"\x00\x00" * int(2.5 * rate)) * 3))
        # A word on a cut may be split in two; no other may change.
        alike = SequenceMatcher(None, thrice, once * 3, autojunk=False).ratio()
        assert len(once) >= 8 and alike > 0.9, (once, thrice)
