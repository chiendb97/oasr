# OASR Serving — Rust frontend

The `rust/` Cargo workspace builds the OASR serving core, which exposes the
engine over both HTTP and gRPC.  `/v1/audio/*` and `/v1/realtime` are shaped
after **OpenAI's audio API**, the gRPC service and `POST /v1/speech:recognize`
after **Google Cloud Speech-to-Text v1**, so existing tooling (OpenAI's client
libraries, `grpcurl`, OpenAPI-style clients) feels familiar.

`pip install` compiles the core into the `oasr._core` PyO3 extension module (via
setuptools-rust) and installs the `oasr-server` console script that runs it
(`oasr/_server_cli.py`, which sends Python's log records to the server's log,
checks the JIT's toolchain and forwards `sys.argv` into `oasr._core.serve`),
so the front-end ships with the wheel — no separate build step.  The same code
also builds as a standalone binary (`rust/crates/oasr-server`) for `cargo`-only
workflows; both share the `oasr-serve` crate.

The core is built with Cargo's release profile, an editable `pip install -e .`
included (`debug = false` in `pyproject.toml`). Left unset, setuptools-rust
builds an in-place extension in debug mode, and request ingest — per sample, in
Rust — then costs time in proportion to the audio: a 10 s request served about
4× slower. To step through the Rust side, build a debug core explicitly with
`python setup.py build_rust --inplace --debug`; `oasr-server` logs a warning at
startup whenever it runs one.

The `oasr` Python package is a **runtime dependency** of the front-end: it must
be importable by the active interpreter.  There is no Python serving process.

The engine runs **in-process** via PyO3 — one Python `ASREngine` per
`oasr-server` process, or `--engine-workers` of them on its one GPU.  Multi-GPU
scale is one process per GPU, not multiplexing inside one process; `--gpus`
starts and routes to them from one command
([Multi-GPU topology](#multi-gpu-topology)).

## Workspace layout

| Crate | Role |
|---|---|
| `oasr-wire` | Shared event/command types (`Cmd`, `Event`, `ErrorCode`, `ModelInfo`, `DecodingParams`), and what both front-ends share: the API-key check, the request ids and the rule for logging a transcript. Pure Rust — no codec, no IPC. |
| `oasr-metrics` | Every metric's name, kind, unit, help text and buckets, declared once, and the Prometheus recorder. |
| `oasr-engine-client` | PyO3-backed driver: the `PyEngine` wrapper, the dispatcher thread that owns the GIL and drives `engine.step()`, and the `EngineClient` / `EnginePool` async facades. Exposes `auto-initialize` / `extension-module` features forwarding to pyo3. |
| `oasr-asr` | Audio decode to f32 mono `bytes::Bytes` (WAV via `hound`, raw PCM and G.711, other containers via `symphonia`, Opus via libopus), plus sample-rate conversion (`resample.rs`, windowed-sinc via `rubato`), the `encoding` parser both front-ends share, the decode pool and the audio budget. |
| `oasr-server-http` | axum routes: the OpenAI-compatible uploads, the `/v1/realtime` WebSocket, the Google STT v1-shaped REST route, the probes and `/metrics`. |
| `oasr-server-grpc` | tonic `oasr.speech.v1.Speech` service. Proto in `rust/proto/oasr_speech_v1.proto`. |
| `oasr-serve` | Mode-agnostic serving core: `Cli` + `run(cli, argv, relaunch)` — builds the engine, the tokio runtime, and both listeners, the standard `grpc.health.v1.Health` service on the gRPC one; with `--gpus`, the launcher instead (`src/launcher/`: replica processes, the per-request router, merged metrics). Shared by the binary and the extension module. |
| `oasr-server` | Standalone binary: thin `main.rs` → `oasr_serve::run`; pulls `oasr-engine-client` with `auto-initialize`. |
| `oasr-core` | cdylib `oasr._core` PyO3 module: `#[pymodule]` exposing `serve(argv)` → `oasr_serve::run` under `allow_threads`; pulls `oasr-engine-client` with `extension-module`. Built by setuptools-rust. |

**The PyO3 linkage mode is the key split.** The binary embeds and links
libpython (`pyo3/auto-initialize`); the extension module is loaded by the host
interpreter (`pyo3/extension-module`). Those features are mutually exclusive and
Cargo unifies features per build, which is why the shared logic lives in
`oasr-serve` and why `oasr-core` is excluded from `default-members`. Never run
`cargo build/test --workspace`.

Three request handles cross the PyO3 boundary: `OfflineHandle` (unary — one
terminal event), `StreamingHandle` (chunked audio in), and `OfflineStreamHandle`
(audio in one shot, **every** event streamed out). All three arm
`CancelOnDrop`, so a client disconnect stops the request.

## Quick start

```bash
# Install the Python package — builds the _C decoder extension, the oasr._core
# serving extension (Rust), and the `oasr-server` console script.  Needs a Rust
# toolchain + protobuf-compiler on PATH at build time.
pip install -e .

# Launch — one engine per process
oasr-server \
    --ckpt-dir /path/to/wenet/ckpt \
    --service-mode offline \
    --http-bind 127.0.0.1:8080 --grpc-bind 127.0.0.1:50051

# Transcribe something
oasr transcribe meeting.mp3
```

`--ckpt-dir` takes the same sources as `EngineConfig.ckpt_dir`: a directory in
any supported checkpoint format, a catalogue name (`oasr models --available`
lists them), or a HuggingFace Hub repo id.  The last two are downloaded on first
use — see `docs/checkpoints.md`.

`oasr-server --help` lists every flag.  `--service-mode` pins the engine to
either `offline` or `streaming` for its entire lifecycle.  The default, `auto`,
lets the checkpoint choose when it is loaded: `streaming` when its encoder and
the decode family can stream, `offline` otherwise (Whisper, Paraformer, a
speech-LLM, attention rescoring).  The log line `--service-mode auto resolved`
and `GET /v1/models` say which.  A `streaming` engine
rejects the unary `Recognize` with `FAILED_PRECONDITION`, and an HTTP upload
with `400`; an `offline` engine serves **both** RPCs — see [Streaming text out
of an offline engine](#streaming-text-out-of-an-offline-engine).

> Building the workspace with `cargo build --release` instead produces the same
> server as the `rust/target/release/oasr-server` binary; substitute that path
> for `oasr-server` in the commands below if you go that route.

## Clients

### The `oasr` command

```bash
oasr transcribe meeting.mp3                        # against a running server
oasr transcribe meeting.mp3 --ckpt-dir ./ckpt      # in-process, no server
oasr translate  entretien.m4a --language fr
oasr transcribe talk.wav --response-format srt -o talk.srt
oasr transcribe talk.wav --response-format verbose_json --timestamp-granularity word
oasr models
oasr serve --ckpt-dir ./ckpt                       # forwards to oasr-server
oasr convert /path/to/wenet /path/to/native        # forwards to oasr-convert
```

`--ckpt-dir` switches from "call a server" to "load the engine in this process",
which is the path `examples/recognize/local_engine.py` spells out; everything
else uses `--url` (default `http://127.0.0.1:8080`). `oasr translate` takes the
same options as `oasr transcribe`.

The server writes the subtitles and cuts the segments. With `--ckpt-dir`, both
commands therefore refuse `--response-format srt` and `vtt` and
`--timestamp-granularity segment`, and `verbose_json` holds only `text` and, when
asked for, `words`.

### `oasr.client`

```python
from oasr.client import OASRClient

client = OASRClient("http://127.0.0.1:8080")
print(client.transcribe("meeting.mp3").text)
print(client.translate("entretien.m4a", language="fr").text)

# Word timings — `words` is empty unless asked for, and the request is
# refused outright if the running decode family cannot align.
# `translate` takes the same arguments, and times the English words.
timed = client.transcribe(
    "meeting.mp3", response_format="verbose_json", timestamp_granularities=["word"]
)
for w in timed.words:
    print(f"{w['start']:6.2f}-{w['end']:6.2f}  {w['word']}")
```

and, for live audio, an async iterator over `/v1/realtime`:

```python
from oasr.client import AsyncOASRClient

async with AsyncOASRClient("http://127.0.0.1:8080") as client:
    async for event in client.stream(mic_chunks(), sample_rate=16000):
        print(event.text, end="\n" if event.is_final else "\r")
```

`chunks` is any (async) iterable of raw PCM; frames go out as binary, skipping
base64. Utterances follow one another until the audio has ended and all of it is
transcribed: `text` is the current one so far, and the event that closes it has
`is_final` set. A server started with `--vad-mode endpoint` ends an utterance at
every pause. Any other takes all the audio for one, up to
[where its cache for a stream is full](#get-v1realtime-websocket): that event says
`finish_reason="length"`, and the rest follows as the next. To stop after the first
utterance, leave the loop at its final event.

`stream` raises `OASRClientError`, as the other calls do, when the server cannot be
reached, when it refuses the session, and when the connection is lost before all of
the audio is transcribed. `status` is the HTTP status of a refusal, `401` for a wrong
key or `503` from a server that is full, and `None` otherwise. An exception that
`chunks` raises comes through unchanged.

Both clients need the `serving` extra (`pip install "oasr-server[serving]"`).

An existing **OpenAI client** works too — see
[`POST /v1/audio/transcriptions`](#post-v1audiotranscriptions).

## API surface

| Surface | Path / Service | Notes |
|---|---|---|
| HTTP | `POST /v1/audio/transcriptions` | **OpenAI-compatible** multipart upload (offline mode). Any supported container; `json` / `text` / `srt` / `vtt` / `verbose_json`; `stream=true` for SSE. |
| HTTP | `POST /v1/audio/translations` | The same, forcing `task=translate` (Whisper-family checkpoints). |
| HTTP | `GET /v1/realtime` | **WebSocket** streaming transcription. Binary PCM frames or base64; OpenAI realtime-transcription event names. |
| HTTP | `POST /v1/speech:recognize` | Google-STT-shaped unary recognition (offline mode). Raw body, config in the query string — the lowest-overhead HTTP path. |
| HTTP | `GET /v1/models` | Loaded model metadata, in OpenAI's list shape. |
| HTTP | `GET /openapi.json` | The HTTP routes in OpenAPI 3.1: for a client generator, or a reader. Held to the router by a test: every route, and no other. |
| HTTP | `GET /healthz` | Liveness. 200 from the moment the port is bound, engine load included; 503 with the reason once the engine can never serve again. |
| HTTP | `GET /readyz` | Readiness. 200 while an engine can be sent a request; 503 with the reason while it loads and when it is dead, wedged or stalled. See [When the engine fails](#when-the-engine-fails). |
| HTTP | `GET /metrics` | Prometheus exposition. |
| gRPC | `oasr.speech.v1.Speech/Recognize` | Synchronous unary (offline mode). |
| gRPC | `oasr.speech.v1.Speech/StreamingRecognize` | Bidi streaming. In `streaming` mode audio is fed to the engine chunk by chunk; in `offline` mode audio is buffered until half-close and the **text** streams back (token by token from a speech-LLM, one final from the other families). |
| gRPC | `grpc.health.v1.Health/Check` and `Watch` | Standard gRPC health checking. |

### Request ids

Once the engine has loaded, every response carries `x-request-id`, on both
ports: a transcript, an error, a refusal for the key and a `404` alike. The
`503` a loading server answers with has none. Over gRPC it is in the call's
metadata and comes back in the response's.

- **Send one and it comes back.** An id of up to 128 visible ASCII characters
  without spaces is repeated as sent. Anything else is replaced, because the id
  is written to the log and to a header and must not be able to end either.
- **Send none and one is made**: 32 hexadecimal digits.
- **The log lines the front-end writes for the request have it**, as
  `request_id`. That is how a caller's "this request failed" is found in the
  server's log. A realtime session is the exception: the id comes back on the
  upgrade response, but the session's log lines have only the `rid` of each turn.
- **With `--gpus`** the id is settled by the launcher and sent on to the
  replica it picks, so the same id finds the request in both logs.

It names the request as the transport saw it. The engine keeps an id of its own
for each decode (`rid` in the log, and `request_id` in the bodies that have
one): a realtime session has one per turn, a long file one per window. The
front-end's line that reports a result carries both, outside a realtime session;
the dispatcher's lines carry `rid` alone. `oasr.client` puts the header's id on
the error it raises (`OASRClientError.request_id`).

**Two request shapes, one engine.** The OpenAI-shaped routes exist because
every ASR client library, LLM app framework and "swap the endpoint" migration
already speaks them — pointing existing code at OASR is a base-URL change. The
Google-shaped route is unchanged and remains the fastest HTTP path (no
multipart framing, no container parse). Both are thin adapters over the same
engine handles; neither is privileged.

## HTTP — the OpenAI-compatible surface

### `POST /v1/audio/transcriptions`

A multipart upload, exactly as OpenAI's audio API takes it:

```bash
curl -sS http://127.0.0.1:8080/v1/audio/transcriptions \
     -F file=@meeting.mp3 \
     -F model=whisper-1 \
     -F response_format=json | jq
# {"text": "..."}
```

and from an existing OpenAI client, unchanged apart from the base URL:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
print(client.audio.transcriptions.create(model="whisper-1", file=open("a.mp3", "rb")).text)
```

| Field | Meaning |
|---|---|
| `file` | **Required.** The audio, in any [supported container](#audio-formats). |
| `model` | Accepted and ignored unless `--served-model-name` is set, in which case an unknown name is `404`. One process serves one model. |
| `language` | Source language. BCP-47 (`en-US`) or ISO-639 (`en`); reduced to the primary subtag. Honored by models with a language control (Whisper, and a Nemotron checkpoint with a language prompt); **rejected** by models without one, rather than ignored. Left out, a multilingual Whisper detects it and `verbose_json` says which. |
| `prompt` | Text the decoder is conditioned on: spellings, names and style for Whisper (its last 223 tokens), the user turn for the speech-LLM family. **Rejected** by a model that cannot condition on one. |
| `response_format` | `json` (default) · `text` · `srt` · `vtt` · `verbose_json`. |
| `temperature` | `0` (default) is greedy; `> 0` samples (AR families). |
| `timestamp_granularities[]` | `segment` and `word`, with `response_format=verbose_json`. `word` fills a `words` array; `segment` cuts `segments` into phrases. Both need a model that times words. |
| `chunking_strategy` | `"auto"` or a `server_vad` object, with `response_format=verbose_json`: segments from detected speech, on a server in `--vad-mode observe` (see [Voice activity](#voice-activity)). |
| `stream` | `true` streams the transcript as SSE (`json` / `text` formats only). Read in any letter case; anything that is not a boolean is `400`. |
| `include[]` | **Rejected** (400, `param: "include"`) for any value: no decode family returns token log-probabilities or other optional fields, and a caller that asked would look for them. An empty value is ignored. |
| `known_speaker_names[]`, `known_speaker_references[]` | **Rejected**: this server does not diarize. |
| anything else | **Rejected** (400, `param` naming the field): a client could not tell that a field had been dropped. |

What a model can act on is listed by `GET /v1/models` (`info.request_options`,
`info.word_timings`), so a client can ask before it sends.

**Word timestamps.** `timestamp_granularities[]=word` with
`response_format=verbose_json` returns a `words` array:

```json
{"words": [{"word": "PRINTING", "start": 0.4, "end": 0.68, "confidence": 0.995}]}
```

`confidence` is an OASR extension (OpenAI has no per-word confidence); a client
that does not know about it ignores the field. Each `word` is a literal
substring of `text`, in order, so a caller can highlight a span without
re-tokenizing.

Not every decode family can align, and the ones that can cannot always do it in
both modes — a transducer under beam search cannot, and an AED decoder without a
cross-attention surface cannot at all. The refusal is at admission and names the
modes that work; a response with the array silently missing would read as "this
audio had no words". Which family aligns how is in
[decoding.md § Word timings](decoding.md#word-timings).

The array is **absent**, not empty, when nothing asked for it — the two mean
different things.

**Segments and subtitles.** With a model that times words, `srt` and `vtt` are
cut from the word timings, and so are the `segments` of a `verbose_json` request
that asks for `timestamp_granularities[]=segment`. A cue ends at a pause of
0.6 s, at the end of a sentence once it has three words, at 7 s or at 84
characters, whichever comes first; it is shown on at most two lines of 42
characters, starts where its first word does, and never overlaps the next. Its
text is a slice of `text`, so the cues joined are the transcript.

A model that does not time words (`info.word_timings` in `GET /v1/models` has
no `offline`) answers `srt` / `vtt` with one cue over the whole file, and
**refuses** `timestamp_granularities[]=segment`: one row spanning the file is
not a segmentation.

`verbose_json` without a granularity carries one segment spanning the
utterance. Under `chunking_strategy`, a server in `--vad-mode observe` returns
one per detected speech span instead, each with the words said in it. Whisper
finds no spans: it keeps the one segment and adds the file's `no_speech_prob`. A
server in `--vad-mode segment` accepts the field and still returns the one, and
one without a VAD mode refuses it. `language` is the language the transcript was
decoded in: the one the request named, or the one Whisper detected.
`avg_logprob` and `compression_ratio` are omitted rather than filled with
plausible numbers. `end` is the last token's alignment when the family has one,
the audio's duration otherwise. `request_id` and `finish_reason` are OASR
extensions.

### `POST /v1/audio/translations`

It takes the same fields and forces `task=translate`. `language` is the
**source** language hint, and `timestamp_granularities[]` times the English
words.

This needs a checkpoint whose decode family has a task control — Whisper today.
Anything else answers `400` naming the limitation instead of transcribing and
calling the result a translation.

### `stream=true` (server-sent events)

```
data: {"type":"transcript.text.delta","delta":"hello"}
data: {"type":"transcript.text.delta","delta":" world"}
data: {"type":"transcript.text.done","text":"hello world"}
data: [DONE]
```

The engine's partials are cumulative and the protocol's `delta` is an
increment, so each event carries what the partial *added*. A frame-synchronous
family can revise a partial rather than extend it; such an update yields no
delta, and `transcript.text.done` — always the complete text — settles it.

Only `json` and `text` may stream: `srt`, `vtt` and `verbose_json` need the
utterance's total duration, which does not exist until the last token.

A streamed upload is bounded like any other upload, although its response head
goes out before the engine starts. It holds its `--max-inflight-connections`
permit until its last event has been sent, and `--request-timeout-secs` still
applies. A buffered response past the deadline is a `408`; a stream past it
ends with an `error` event (`"type": "DeadlineExceeded"`) and `[DONE]`, and the
engine request is cancelled.

### Voice activity

When the server is started with `--vad-mode`, three surfaces gain speech
activity; without it they behave exactly as before. Full detail in
[vad.md](vad.md).

| Surface | What appears |
|---|---|
| `POST /v1/audio/transcriptions`, `/v1/audio/translations` | `chunking_strategy` (`"auto"` or a `server_vad` object): under `--vad-mode observe`, one row per speech span in `verbose_json`, with its `no_speech_prob`; for Whisper, one `no_speech_prob` for the file |
| `GET /v1/realtime` | `turn_detection` in `session.update`; `input_audio_buffer.speech_started` / `.speech_stopped` / `.committed` |
| gRPC `StreamingRecognize` | `single_utterance` is honoured, `enable_voice_activity_events` emits `SPEECH_ACTIVITY_BEGIN` / `_END`, and `END_OF_SINGLE_UTTERANCE` is sent |

`--vad-mode segment --vad-backend energy` works in streaming as well as offline,
and needs no new wire field: a turn boundary is already a `speech_stopped` event
(`SPEECH_ACTIVITY_END` on gRPC, `input_audio_buffer.speech_stopped` on realtime),
and the transcript keeps growing across it rather than restarting, so a client
accumulating interims needs no change either. What the mode adds server-side is
that the silence between turns is not encoded and the encoder cache is reset
across it.

**A turn ends at a place in the audio, whatever the pace it is sent at**, so a
recording sent at once is cut into the turns it would have had at real time; only
`energy` with a short silence setting may cut it elsewhere ([`vad.md`](vad.md)).
Over `/v1/realtime` the turns follow one another until the audio is used up
([below](#get-v1realtime-websocket)). gRPC's `single_utterance` is one utterance
by definition: the stream ends with it, and the audio after it is not
transcribed.

Two things are rejected rather than ignored, and deliberately so. Per-request
`chunking_strategy` thresholds and gRPC's `voice_activity_timeout` are
**engine-level** settings here — a client setting one and seeing no change
would reasonably conclude it had tuned something, so the request fails naming
`--vad-option` instead. And `turn_detection.type: "semantic_vad"` is refused
because deciding a turn is over from *what was said* needs a model trained to
predict end-of-utterance, which this engine does not have. A realtime session's
`threshold` / `prefix_padding_ms` are engine-level too, but accepted and not
applied ([below](#get-v1realtime-websocket)).

Event offsets are **audio** milliseconds, not wall clock, so transmission jitter
cannot move a reported boundary.

### `GET /v1/realtime` (WebSocket)

Streaming transcription for clients that cannot speak gRPC — every browser, and
most scripting clients. The protocol is OpenAI's realtime *transcription*
session, so a client written for that API needs its base URL changed and
nothing else. A session is **any number of turns on one socket**: each turn
ends in one `completed` event, and the socket stays open for the next.

Client → server:

| Message | Meaning |
|---|---|
| `{"type":"session.update","session":{…}}` | Configure. Three spellings are read (below); a key that is not understood is **refused**, not ignored. Between turns it applies at once; during a turn, from the next one, except that a change of audio format is an `error` and ends the session. |
| `{"type":"input_audio_buffer.append","audio":"<base64>"}` | One audio chunk. The first of a turn opens it. |
| *a binary frame* | The same chunk without base64 — a third fewer bytes and no JSON parse. An OASR extension. |
| `{"type":"input_audio_buffer.commit"}` | End of the turn, or of the last of several (below). With nothing to commit, which is under 100 ms of audio no turn has taken, the answer is an `error` whose `code` is `input_audio_buffer_commit_empty` (and whose `error.event_id` is the commit's own), and the session goes on. |
| `{"type":"input_audio_buffer.clear"}` | Discard the turn in progress, and all audio that has not been transcribed. |

Server → client. Every event carries an `event_id`; every event about a turn,
`cleared` and `error` apart, carries its `item_id`:

| Message | Meaning |
|---|---|
| `{"type":"session.created","session":{…}}` | Sent on connect: what the session is configured to before the client has said anything. |
| `{"type":"session.updated","session":{…}}` | After each `session.update`: what is in effect now. |
| `{"type":"input_audio_buffer.speech_started"}` / `.speech_stopped` | With server-side turn detection. `audio_start_ms` / `audio_end_ms` count from the session's first sample. |
| `{"type":"input_audio_buffer.committed","item_id":…,"previous_item_id":…}` | The turn's audio is closed: by the client's commit, or by the detector. |
| `{"type":"input_audio_buffer.cleared"}` | The answer to `clear`. |
| `{"type":"conversation.item.input_audio_transcription.delta","delta":"…"}` | Interim: `delta` extends the transcript. A partial that *revises* it instead (a beam re-ranked) carries `"delta":""` and `"text":"…"`, an OASR extension holding the whole transcript so far, which replaces what the client holds. |
| `{"type":"conversation.item.input_audio_transcription.completed","transcript":"…"}` | The turn's final transcript. Carries `"finish_reason":"length"`, an OASR extension, when the engine stopped before the turn's audio did: the stream's cache filled, and the rest of the audio is the next turn (below), or the transcript hit a cap (a CTC beam's token capacity, an AED/LLM's `max_new_tokens`), and is cut short. A turn that failed inside the engine ends with an `error` event instead, never with an empty `completed` one (see [engine.md](engine.md) on failure isolation). |
| `{"type":"error","error":{…}}` | A failure, which ends the session — except the empty-commit answer above. |

**Audio past the end of a turn is the start of the next.** A streaming engine can
end a turn before the client does:

- at a pause, with server-side turn detection, or on a server started with
  `--vad-mode endpoint`, whether the session asks for it or not;
- where the stream's cache is full, which is `info.max_stream_seconds` of
  [`GET /v1/models`](#get-v1models) into the turn, 328 s at most by default. That
  turn's `completed` says `"finish_reason":"length"`. The place is not a pause, so
  a word spoken across it can be split between two turns. Memory sizing, under
  [tuning knobs](#tuning-knobs-exposed-on-oasr-server), says how to move or lift
  this limit.

A client that sends faster than real time has sent more by then. The session keeps
what the engine has not read, and the next turn begins with it, so all of a
recording comes back, in order, however fast it is sent. A commit covers all the
audio sent before it: every turn still to be made of that gets its own `committed`
and `completed`, and the last one's transcript is empty when only silence was
left. Messages sent after the commit are read once those are out, so the `cleared`
that answers a `clear` sent right behind it marks the end of them.

**The session object**, in `session.update`, in any of three spellings:

| Spelling | Audio format | Transcription | Turn detection |
|---|---|---|---|
| OpenAI, nested | `audio.input.format`: `{"type":"audio/pcm","rate":24000}`, `{"type":"audio/pcmu"}`, `{"type":"audio/pcma"}` | `audio.input.transcription`: `model`, `language`, `prompt` | `audio.input.turn_detection` |
| OpenAI, flat (the beta API) | `input_audio_format`: `pcm16` (24 kHz), `g711_ulaw`, `g711_alaw` (8 kHz) | `input_audio_transcription` | `turn_detection` |
| OASR | `sample_rate`, `encoding` (`LINEAR16`, `LINEAR32F`, `MULAW`, `ALAW`) | `language`, `task`, `prompt`, `model`, `interim_results` | `turn_detection` |

`turn_detection` is `null` (the default: the client commits each turn) or
`{"type":"server_vad","silence_duration_ms":…}`. `threshold` and
`prefix_padding_ms` are accepted and not applied per session — they are
engine-level here (`--vad-option`) — and the session object sent back shows
only what is in effect. `semantic_vad`, a non-empty `include`, keyword lists
and a list of several candidate `languages` are refused: nothing here does
what they ask. Server-side turn detection needs a streaming engine; an offline
one transcribes each turn when it is committed.

**Where a session starts.** A client that connects as OpenAI's do —
`?intent=transcription` in the URL, or the `OpenAI-Beta` header — starts from
OpenAI's default format, 16-bit PCM at 24 kHz, because such a client may send
audio before it configures anything. With the header the first event also has
its beta name, `transcription_session.created`; a client that configures with
`transcription_session.update` is answered by `transcription_session.updated`.
Any other connection starts from the model's own rate. Either way, the first
event says which.

Checked message for message against LiveKit's and Pipecat's OpenAI
speech-to-text clients: both send the nested shape at 24 kHz, LiveKit with
`server_vad`, Pipecat with `turn_detection: null` and a commit per turn. Both
also send `language: "en"` by default, and a decode family with no language
control refuses a per-request language ([engine.md](engine.md)): serve those
clients a checkpoint that takes one, or clear the language on the client.

Configuration is optional — a client that opens the socket and starts sending
`LINEAR16` at the model's rate gets the defaults. The session takes **headerless PCM only**
(`LINEAR16`, `LINEAR32F`, `MULAW`, `ALAW`): a container header arrives once, at
the front of a stream whose chunks are decoded independently. Post containers to
`/v1/audio/transcriptions`.

Works in both service modes. A `streaming` engine consumes chunks as they
arrive; an `offline` one buffers them and streams the *text* back, exactly as
the gRPC surface does and for the same reason.

A session outlives the HTTP request that opened it, so it carries its own
bounds rather than the route's: it holds one `--max-inflight-connections`
permit for its whole life (`503` on connect when none is free, the same budget
gRPC draws on), it is counted for the shutdown drain, the engine
stream opens at the first audio rather than at the handshake, and
`--stream-idle-timeout-secs` ends a session that sends nothing before commit,
or gets no transcription event after it, with an `error` event. An offline
session's buffered audio is capped by `--max-audio-seconds`.

**One message holds at most 16 MiB**: 8.7 minutes of 16-bit audio at 16 kHz as a
binary frame, 6.5 minutes as base64. (A client that splits it into several
WebSocket frames may send 64 MiB.) One over the limit ends the session with an
`error` event, which gives its size and the limit, and the close code `1009`. Send
a long recording in smaller messages; a session takes any number of them.

**Browsers need CORS**, which is off by default:

```bash
oasr-server --ckpt-dir ... --cors-allow-origin 'https://app.example.com'
oasr-server --ckpt-dir ... --cors-allow-origin '*'          # local demo
```

Whether an inference endpoint should be callable from any page is an operator's
decision, so it is never a default. `examples/web` is a working browser client
of this route and `/v1/audio/transcriptions`; its `server.py` relays the API
calls from the page's own origin, so it needs no CORS.

## Audio formats

The front-end decodes, downmixes to mono and resamples to the model's rate
before anything crosses PyO3.

| Family | Formats |
|---|---|
| Containers | WAV · FLAC · MP3 · AAC / M4A (ISO-MP4) · ALAC · OGG (Vorbis, Opus) · AIFF · CAF · MKV/WebM (Vorbis, Opus) |
| Headerless PCM | `LINEAR16` (i16-LE) · `LINEAR32F` (f32-LE) · `MULAW` · `ALAW` |
| **Not supported** | AMR, AMR-WB, Speex; Opus with more than two channels |

A browser's `MediaRecorder` writes WebM/Opus, so that is what a web client
uploads unless it transcodes; it decodes as it is.

Decoding is `symphonia`, behind the `codecs` feature of `oasr-asr` — on by
default. Building with `--no-default-features` leaves WAV, raw PCM and G.711
working and turns every other container into a clear rejection.

Opus is the exception: symphonia demuxes its containers and has no decoder for
it, so the track goes to **libopus**, the reference decoder, compiled from
bundled source and linked statically (the `opus` feature, also on by default).
It is the one C library in the Rust build and needs a C compiler and CMake,
which building the Python extension already needs. A build without the feature
refuses an Opus track with a message naming the codec, as it refuses a codec
nothing here decodes, rather than producing something wrong.

**Two caps, and they measure different things.** `--max-audio-mib` (default 256)
bounds the *encoded* request body on both surfaces. `--max-audio-seconds`
(default 4 h) bounds the *decoded* waveform — once compressed containers are
accepted the two stop being related, since a few MiB of MP3 is hours of audio
and the allocation happens before anything could notice. Exceeding it is refused
(`413` on the OpenAI routes, `400` on `speech:recognize`, `INVALID_ARGUMENT`
over gRPC, an `error` event on a realtime session), never a truncated
transcript. A live stream to a `streaming` engine is not held to it.

**Decoding runs off the async workers.** Decoding and resampling a whole clip
is CPU work for as long as the clip is -- seconds for an hour of compressed
audio -- so the unary routes (`speech:recognize`, the OpenAI uploads, gRPC
`Recognize`) run it on tokio's blocking pool, at most
`--max-concurrent-decodes` at once (default: the CPU count); the rest wait for
a slot. Inline, one long upload held a worker and every health check, metrics
scrape and stream forward queued behind it. The exception is raw PCM already at
the model's rate and at most 2^18 samples (16 s at 16 kHz): that decode is one
pass over the body, cheaper than the hop to another thread, so it runs in place
and the throughput path pays nothing for the pool. A mono 16-bit or float WAV at
the model's rate counts as raw PCM: its header is read, and its data chunk is
converted in the same single pass rather than sample by sample. The waveform stays one `Vec<f32>`
from the decoder to the engine hand-off: the decoder fills it, the resampler
reads it, and it becomes the request's bytes without a copy. So the peak of a
WAV or raw-PCM decode is the waveform at the source rate plus the waveform at
the model's rate; a compressed container is converted packet by packet, and only
its waveform at the model's rate is held. The streaming surfaces decode each
chunk inline, which is a chunk's worth of work.

## HTTP — the Google-shaped surface

### `POST /v1/speech:recognize`

The request **body is the raw audio payload** (no base64, no JSON envelope) and
the recognition config travels in the **query string**.  Dropping the base64 +
JSON request framing avoids the ~33% wire inflation and a multi-MB JSON parse —
measured at **~2× the throughput** of a base64-JSON body at moderate
concurrency (188 → 377 req/s at c=128 on the reference box).  The response is a
small JSON `RecognizeResponse` (transcript + tokens — no base64).

```bash
# POST a WAV container (server reads the embedded sample rate)
curl -sS -X POST 'http://127.0.0.1:8080/v1/speech:recognize?encoding=WAV' \
     -H 'Content-Type: application/octet-stream' \
     --data-binary @audio.wav | jq

# POST headerless raw PCM (little-endian f32 mono)
curl -sS -X POST \
  'http://127.0.0.1:8080/v1/speech:recognize?encoding=LINEAR32F&sample_rate=16000' \
  -H 'Content-Type: application/octet-stream' \
  --data-binary @audio.f32 | jq
```

Query parameters: `encoding` (required), `sample_rate` (defaults to the model's
own rate; ignored when the body carries a container header), `priority` (lower
is sooner; `0`, the default, is the most urgent class and a negative value counts
as `0`), `max_alternatives`, `enable_word_time_offsets` (word timings; refused by
a model that cannot time words), plus the per-request decoding options:
`max_new_tokens`, `temperature` (0 = greedy), `top_k` and `top_p` (autoregressive
decode families only — AED / speech-LLM; the others ignore them), `prompt`
(Whisper's text prompt, the speech-LLM's user turn), `task` and `language` (each
refused by a model without that control).  `max_alternatives > 1` makes the engine
detokenize that many n-best hypotheses (beam decode families), so every returned
alternative carries a real transcript.

`encoding` accepted values (the same names the proto enum uses, so the REST and
gRPC surfaces cannot disagree — they share one parser):

| Value | Meaning |
|---|---|
| `AUTO` | Sniff the container from the body's own header *(OASR extension — the right choice when relaying files you did not create)*. |
| `LINEAR16` | Little-endian 16-bit signed PCM, mono. |
| `LINEAR32F` | Little-endian 32-bit float PCM, mono *(OASR extension)*. |
| `MULAW` / `ALAW` | ITU-T G.711, one byte per sample — what telephony sends. |
| `WAV`, `FLAC`, `MP3`, `M4A`, `AIFF`, `CAF`, `OGG`, `WEBM` | The container in the body; its embedded rate wins over `sample_rate`. `CAF`, `OGG` and `WEBM` are not in the proto enum: over gRPC, send them as `AUTO`. |
| `OGG_OPUS`, `WEBM_OPUS` | Opus in the named container (the codec is read from the container either way). |
| `AMR`, `AMR_WB`, `SPEEX_WITH_HEADER_BYTE` | `UNIMPLEMENTED` — see [Audio formats](#audio-formats). |

A body whose magic bytes name a container is decoded as one even when the caller
declared PCM — except for MP3/AAC, whose 11-bit frame sync headerless PCM hits by
chance. Sniffing never overrides a declared `LINEAR16` on that basis.

> For the lowest-overhead binary transport, gRPC `Recognize` is still preferred.

### Sample rates

The **engine accepts exactly one rate** — the model's, from the checkpoint's
`FeatureSpec` (16 kHz for every checkpoint in tree, reported as `sample_rate` in
`GET /v1/models`).  It does not resample: every frame count comes from
`FeatureConfig.sample_rate` and the mel filterbank is built for it, so audio at
another rate would be transcribed at the wrong speed — confidently, and with no
error anywhere.  `ASREngine` therefore *rejects* a mismatched
`Request.sample_rate` outright.

The front-end converts instead, so clients need not care.  Any rate in
`[4000, 384000]` Hz is accepted on both surfaces and resampled to the model's
rate (windowed-sinc via `rubato`, in `oasr-asr::resample`) before the waveform
crosses PyO3; anything outside that range is `INVALID_ARGUMENT`.  The streaming
RPC keeps one resampler per stream, so the filter state carries across chunks
and the tail is flushed on half-close.  Cost is a few hundred µs per
audio-second on one core — negligible next to the GPU step, and skipped entirely
when the rates already match (the common 16 kHz case builds no filter).

Measured on 12 LJSpeech utterances (201 words) against the u2pp-conformer
checkpoint, taking each file's **native 16 kHz transcript as the reference** and
feeding the same audio resampled to another rate:

| Client rate | Divergence from native 16 kHz |
|---|---|
| 44100 Hz | **0.00%** — transcript-identical |
| 8000 Hz | **6.47%** — the missing 4–8 kHz band, not a resampler artifact |

Two things worth knowing:

- **8 kHz telephony is correct but degraded**, which is what that 6.47% is.
  Upsampling cannot invent the band above 4 kHz that the source never carried.
  The honest fix is an 8 kHz model variant, which the feature-frontend registry
  already anticipates.  For scale: the same 8 kHz bytes submitted *without*
  conversion decoded to
  `LAURE HO OFRESS WILL NOT CUT TWOS FROM NORTH THE SECOND HER UNCLE` in place
  of `PRINTING IN THE ONLY SENSE WITH WHICH WE ARE AT PRESENT CONCERNED …`.
- **A WAV body's header wins.**  It is the only rate signal for `encoding=WAV`,
  so a 44.1 kHz media file is converted from 44.1 kHz even if the client also
  passes `sample_rate=16000`.

Success response (`200`):

```json
{
  "results": [
    {
      "alternatives": [
        {
          "transcript": "hello world",
          "confidence": 0.93,
          "tokens": [12, 305, 119]
        }
      ],
      "resultEndTimeS": 3.42
    }
  ],
  "requestId": "8f4c9b..."
}
```

`confidence` is the hypothesis's softmax-normalized posterior among the
returned n-best scores (`0.0` when the decode family emits a single
hypothesis — Google's "unset when unavailable" convention).
`resultEndTimeS` (end time of the last decoded token, seconds) appears when the
decode aligned its tokens: always for Paraformer, and for the other families
that time words when the request set `enable_word_time_offsets`.  That option
also puts `words` (`word`, `startTimeS`, `endTimeS`, `confidence`) on the first
alternative.  `finishReason` (`stop` or `length`) appears when the decode family
reports one.

Error responses use the canonical Google error envelope:

```json
{ "error": { "code": 400, "status": "INVALID_ARGUMENT", "message": "..." } }
```

| HTTP status | `status` field | When |
|---|---|---|
| 400 | `INVALID_ARGUMENT` | missing/empty body, missing `encoding`, undecodable audio bytes, audio over `--max-audio-mib` or `--max-audio-seconds`, out-of-range decoding options, an option the model cannot act on, audio longer than a fixed-window frontend allows under `--long-form false` |
| 400 | `FAILED_PRECONDITION` | server is in `streaming` mode |
| 404 | `NOT_FOUND` | unknown request id (internal bug) |
| 501 | `UNIMPLEMENTED` | unsupported encoding |
| 503 | `RESOURCE_EXHAUSTED` | over-capacity, retry with backoff |
| 503 | `UNAVAILABLE` | dispatcher shutting down or engine lost; or the decoded audio does not fit `--max-buffered-audio-mib` (`Retry-After: 1`) |
| 500 | `INTERNAL` | the engine failed the request (`finish_reason="error"`, see [engine.md § Failure isolation](engine.md#failure-isolation)), or otherwise |

Three answers come from outside the route's handler and do not use this
envelope: a missing or wrong API key (`401`) and an upload that does not fit
`--max-buffered-audio-mib` as it arrives (`503`, `Retry-After: 1`) use OpenAI's,
and a request past `--request-timeout-secs` is a `408` with an empty body.

**A request the engine failed is a 500, not an empty transcript.** The engine
answers a failed request with a terminal output whose `finish_reason` is
`"error"` and whose text is whatever it had, usually nothing. The unary routes
(this one, `/v1/audio/transcriptions` and `/translations`) and gRPC `Recognize`
(`INTERNAL`) turn that into an error status. A streamed transcription
(`stream=true`) ends with its `error` event instead of `transcript.text.done`, a
realtime turn with an `error` event instead of `completed`, and gRPC
`StreamingRecognize` with `INTERNAL` instead of a final.

**Rejections are per-request.** Decoding options are range-checked at the mapping
layer (`oasr_wire::DecodingParams::validated`, shared by HTTP and gRPC) and the
engine's bulk admission (`ASREngine.add_requests_batch_checked`) validates and
admits per spec. Since the dispatcher coalesces up to `--admit-threshold`
envelopes into one Python call, this matters: one client sending `top_p=1.5` gets
a 400 while every request coalesced with it is served normally. Bounds:
`temperature` ∈ {0} ∪ [0.01, 100], `top_p` ∈ (0, 1], `max_alternatives` ≤ 30,
`prompt` ≤ 4096 bytes.

Two engine-side rejections also surface here as 400s rather than as wrong output:
under `--long-form false`, audio exceeding a fixed-window frontend's capacity
(`whisper_logmel`: the 30 s Whisper window, shared by Qwen2-Audio — by default
longer audio is cut in its pauses and decoded window by window), and a
per-request `streaming` flag that disagrees with the engine's mode.

### `GET /v1/models`

```json
{
  "object": "list",
  "data": [
    {
      "id": "u2pp_conformer",
      "object": "model",
      "owned_by": "oasr",
      "info": {
        "device": "cuda",
        "dtype": "torch.bfloat16",
        "chunk_size": 16,
        "max_batch_size": 64,
        "decoder_type": "ctc_cuda",
        "vocab_size": 5000,
        "service_mode": "offline",
        "decode_method": "ctc",
        "capabilities": ["ctc", "ctc_aed_rescoring"],
        "sample_rate": 16000,
        "quantization": null,
        "request_options": [],
        "word_timings": ["offline", "streaming"],
        "vad_mode": "off",
        "max_stream_seconds": null
      }
    }
  ]
}
```

One entry per name this process answers to: the checkpoint, plus any
`--served-model-name` aliases. The checkpoint's `id` is its public name: a Hub
repository id or a catalogue name as given, the repository id for a Hub snapshot
directory, or the last component of any other directory. The path on the
server is never sent, since every client can read this route. `object: "list"` and the per-row `object` /
`owned_by` are what an OpenAI client expects; `info` is the OASR extension
carrying what the engine actually loaded.

`service_mode` / `decode_method` / `capabilities` / `sample_rate` /
`quantization` / `request_options` / `word_timings` / `vad_mode` /
`max_stream_seconds` are read back **from the engine**, not from the CLI flags:
`--engine-config` JSON wins on the Python side
and several decode families are offline-only (`aed`, `llm`, `paraformer`,
`ctc_aed_rescoring`), so the engine is the authority on what this process can
serve. The front-ends configure themselves from the engine's `service_mode` and
log a warning when `--service-mode` disagrees. Note `decoder_type` is only the
CTC *kernel* selector (`ctc_cuda` / `ctc_wfst`) — `decode_method` is the family.

`request_options` lists the per-request options that change *what is decoded*
and that this model acts on (`language`, `task`, `prompt`); one that is not
listed is refused, not ignored. `word_timings` lists the modes in which it can
time words (`offline`, `streaming`), which is also what decides whether
subtitles and `verbose_json` segments are cut into phrases. `quantization` names
the scheme the weights are served in (`int8_w8a8`); `null` is full precision.
`vad_mode` is what the engine does with [voice activity](#voice-activity):
`off`, `observe`, `endpoint` or `segment`. `max_stream_seconds` is how much audio
one stream can take before its cache is full and the engine ends it there, counted
from the last pause under `segment`; `null` when nothing limits it, and in offline
mode.

## gRPC

Service: `oasr.speech.v1.Speech` in `rust/proto/oasr_speech_v1.proto`.
Messages mirror Google's v1 schema; `tokens` (token IDs), `finish_reason`,
`request_id`, `priority` and the `RecognitionConfig` decoding extensions
(`max_new_tokens`, `temperature`, `top_k`, `top_p`, `prompt`, `task` —
per-request `DecodingOptions` for the AR decode families) are OASR extensions in
the reserved field-number range.  `max_alternatives` is honored (n-best transcripts
on beam decode families), `confidence` carries the softmax-normalized n-best
posterior, and `result_end_time` is set when the decode aligned its tokens:
always for Paraformer, elsewhere with `enable_word_time_offsets`.

`enable_word_time_offsets` is honored — Google's own field name and shape.  The
**top** alternative carries `WordInfo{start_time, end_time, word, confidence}`;
the others do not, because the engine aligns the hypothesis it returns as
`transcript`, and timing an alternative the caller is not shown would put one
transcript's words on another's clock.  Word `confidence` is the mean per-token
posterior, so unlike the alternative-level one it is defined for a
single-hypothesis decode — which is every request that did not ask for n-best.
A family that cannot align rejects the request; see
[decoding.md § Word timings](decoding.md#word-timings).

`language_code` selects the language on models that take one (Whisper's language
token, Nemotron's language prompt), reduced from BCP-47 to its primary subtag
(`en-US` → `en`). A model with no language control rejects a set
value rather than transcribing in the checkpoint's own language while the client
believes otherwise. `model` and `audio_channel_count` are accepted and
ignored. `single_utterance` is honoured on a server started with `--vad-mode`
(see [Voice activity](#voice-activity)) and rejected with `INVALID_ARGUMENT`
on one without it, as is `enable_voice_activity_events`.

`StreamingRecognize` requires a **headerless PCM** encoding, for the same reason
the realtime WebSocket does. A container (`WAV`, `FLAC`, `AUTO`, …) is
`INVALID_ARGUMENT`.

### `Recognize` (unary, offline mode)

```bash
B64=$(base64 -w0 audio.wav)
grpcurl -plaintext -import-path rust/proto -proto oasr_speech_v1.proto \
        -d "$(jq -n --arg b64 "$B64" \
              '{config:{encoding:"WAV",sampleRateHertz:16000},
                audio:{content:$b64}}')" \
        127.0.0.1:50051 oasr.speech.v1.Speech/Recognize
```

### `StreamingRecognize` (bidi)

The first inbound message **must** carry `streaming_config.config`;
subsequent messages carry `audio_content` (raw PCM bytes in the declared
encoding).  Set `streaming_config.interim_results=true` to receive partials;
unset, only the final is sent.  Each transcript message contains one
`StreamingRecognitionResult`, with `is_final=true` on the terminal frame; a
voice-activity event is a message of its own, without results.

`sampleRateHertz` is validated at *open*, before any audio is admitted, and a
non-model rate builds one resampler for the life of the stream (see
[Sample rates](#sample-rates)).  Two consequences for a resampling stream: an
outbound chunk is not the same duration as the inbound one that produced it (the
filter takes blocks of 1024 input samples, so it holds up to 128 ms back at
8 kHz and 23 ms at 44.1 kHz), and a chunk that splits a sample across the
message boundary is still `INVALID_ARGUMENT` — frame your chunks on whole
samples.

```bash
python scripts/grpc_stream.py --addr 127.0.0.1:50051 \
    --wav /path/to/audio.wav --chunk-ms 640
```

The script sends no language.  For a checkpoint with a language control, such as
Whisper, name one with `--language-code en-US`; any other checkpoint refuses it.

#### Streaming text out of an offline engine

Four decode families are offline-only — `aed`, `llm`, `paraformer` and
`ctc_aed_rescoring` — because they cannot start before the utterance is complete
(and `whisper_logmel` normalizes over a fixed 30 s window).  That is a constraint
on **audio in**, not on **text out**: the speech-LLM emits one partial per
request per engine tick, which is the normal token-streaming UX for an LLM
ASR client.

So `StreamingRecognize` is served in `offline` mode too, with a different
mechanism: the server buffers the inbound `audio_content` frames, submits the
utterance as **one** offline request on client half-close, and then streams the
generated text back as interim results.  The client-visible shape is identical —
`is_final=false` partials followed by one `is_final=true` final.

Two consequences to plan for:

* **`--max-tick-ms` sets the inter-token cadence.**  It bounds how long the
  dispatcher holds the GIL per tick, and one partial is emitted per tick, so it is
  a *user-visible latency knob* here rather than only an internal bound.  Measured
  cadence on a real 7B: `.artifacts/serving_perf.md` §4.
* **The other families send one final.**  An AED (Whisper), CTC, transducer,
  Paraformer or rescoring engine produces a single final through the same path
  (`interim_results` simply yields nothing extra) — verified against a WeNet
  Conformer: exactly one response.

Half-close is the submit trigger; a client that never half-closes gets no result,
exactly like a unary client that never finishes its request body.  A client that
disconnects mid-generation cancels the request, so the AR row stops occupying a
decode slot instead of running to its `max_new_tokens` cap.

### gRPC health checking

The binary exposes the standard `grpc.health.v1.Health` service.  Both an
empty service name (overall process health) and `oasr.speech.v1.Speech`
track **engine readiness**, re-evaluated once a second against the same signal
`/readyz` reads, so the two probes cannot disagree about a process.  That means
an engine that cannot serve -- dead, wedged or stalled, see
[When the engine fails](#when-the-engine-fails) -- drains: the check goes
`NOT_SERVING` and a k8s deployment following the probe recipe below removes the
pod.  gRPC connections made while the engine loads wait in the listen backlog
until it has.  A shutdown signal also flips it
`NOT_SERVING` *before* the drain, so a load balancer sees the transition while
in-flight requests are still finishing.

```bash
# k8s-style probe
grpc-health-probe -addr 127.0.0.1:50051

# Specific service
grpcurl -plaintext -d '{"service":"oasr.speech.v1.Speech"}' \
        127.0.0.1:50051 grpc.health.v1.Health/Check
```

gRPC status mapping mirrors HTTP: `RESOURCE_EXHAUSTED`, `NOT_FOUND`,
`INVALID_ARGUMENT`, `UNIMPLEMENTED`, `FAILED_PRECONDITION`, `UNAVAILABLE`,
`DEADLINE_EXCEEDED`, `UNAUTHENTICATED`, `INTERNAL`.

## Multi-GPU topology

One engine process fills one GPU, and engines that share a process share one
GIL, so the topology that scales is **one server process per GPU**: two of them
on two GPUs serve twice what one does at saturation.  `--gpus` makes
`oasr-server` build that itself:

```bash
OASR_API_KEY=change-me oasr-server --gpus 0,1 --ckpt-dir /path/to/ckpt --service-mode offline \
    --http-bind 0.0.0.0:8080 --grpc-bind 0.0.0.0:50051
```

The process becomes a **launcher**.  It never loads a model.  It starts one
*replica* per listed GPU — the same command, with `CUDA_VISIBLE_DEVICES` set to
that device — and serves the configured ports by routing to them.

- **What a replica gets.** Every flag except `--gpus`, `--processes-per-gpu`,
  `--replica-set`, `--http-bind` and `--grpc-bind`.  Every limit therefore applies per replica:
  `--max-concurrent-requests`, `--max-batch-size`, `--max-num-blocks`,
  `--max-inflight-connections`.  N replicas admit N times as much.  Each
  replica binds loopback ports of its own and reports them back.  The launcher
  logs them (`replica bound ... http=127.0.0.1:…`), so a replica can still be
  reached directly for debugging.
- **`--gpus`** takes either a comma list of device ordinals or `all`.
  Ordinals are read the way CUDA would read them in the launcher, through an
  inherited `CUDA_VISIBLE_DEVICES`: `--gpus 0` under `CUDA_VISIBLE_DEVICES=2,3`
  runs on device 2.  `all` means every visible device; `nvidia-smi` counts them
  when nothing restricts the list.  A device listed twice is refused, because
  that is what `--processes-per-gpu` is for.
- **Routing is per request.** Each HTTP request, gRPC call, gRPC stream and
  realtime session goes to the ready replica with the fewest open.  Ties are
  taken in turn.  Routing is per request, not per connection: a gRPC client
  multiplexes every call over one connection, and an HTTP client keeps its
  connections alive.  Balancing connections (`SO_REUSEPORT`, an L4 balancer)
  would therefore land one client's whole load on one GPU.  A stream or
  session stays on its replica for its whole life.  Bodies stream through in
  both directions, and the router adds no limit or deadline of its own.
- **Health.** The launcher answers `/readyz` and `grpc.health.v1.Health`
  itself.  It is ready while any replica is (the rule an in-process
  `EnginePool` applies), and not ready from the shutdown signal on.
  `/healthz` answers for the launcher process.
- **Metrics.** One scrape of `/metrics` returns the launcher's own series and
  every replica's, each sample labelled `replica` and `gpu`.  See
  [Launcher](#launcher) below.
- **Failures.** A replica that exits is restarted after a backoff: 1 s,
  doubling to 30 s, and reset once it is ready.  A replica whose engine can no
  longer serve exits by itself (see
  [When the engine fails](#when-the-engine-fails)), and one whose `/readyz`
  keeps failing for a minute after it was ready is stopped and restarted.  Requests in flight on a
  replica that dies fail, as they would without the launcher.  So may an HTTP
  request routed to it in the moment before its exit is seen.  A gRPC call
  whose replica refuses the connection is sent to another replica instead.  If
  every replica's first start fails (a bad checkpoint path fails them all
  alike), the launcher exits non-zero rather than restarting them forever.
- **Startup.** The launcher binds its ports before any replica starts, so a
  port already in use fails at once.  Replicas on different GPUs start
  together.  Replicas sharing a GPU start one after another, in replica
  order, because each sizes its pools from the memory the GPU has free when
  it starts.
- **Shutdown.** SIGTERM stops readiness, stops the listeners accepting, and
  sends SIGTERM to every replica.  Each replica then drains as described under
  [Limits, timeouts and shutdown](#limits-timeouts-and-shutdown).  A replica
  still running `--shutdown-grace-secs` + 24 s later is killed.  Each replica
  runs in its own process group, so a terminal's Ctrl-C reaches only the
  launcher.  A launcher that dies without stopping its replicas takes them
  with it (`PR_SET_PDEATHSIG`).
- **Logs.** Replicas' lines come out of the launcher's stdout and stderr,
  prefixed `[replica 1 gpu 1]`.  With `--log-format json` they gain `"replica"`
  and `"gpu"` fields instead.

`--engine-workers` is not a substitute.  Its workers are full engines on the
first visible GPU and share the process's GIL.  Inside one process, a request
goes to the least-loaded worker and stays there, because its handle carries that
worker's command sender.  Workers' steps overlap, but a CUDA-graph capture does
not overlap anything: torch captures in global mode, where another thread's
allocation or sync fails and takes the capture with it, so a capture waits for
the other workers' current steps and holds their next ones until it closes
(`oasr.utils.capture_guard`).  Captures happen at start-up and on first-seen
shapes, so this costs tens of milliseconds, rarely.  Without it, offline
workers failed each other's requests by the hundred and crashed the process on
exit.

**Without the launcher.** One process per GPU behind a balancer you already
run still works.  It is also the shape for a fleet that spans hosts:

```bash
CUDA_VISIBLE_DEVICES=0 oasr-server --ckpt-dir /path/to/ckpt \
    --http-bind 127.0.0.1:8080 --grpc-bind 127.0.0.1:50051 &
CUDA_VISIBLE_DEVICES=1 oasr-server --ckpt-dir /path/to/ckpt \
    --http-bind 127.0.0.1:8081 --grpc-bind 127.0.0.1:50052 &
```

Sticky routing is not required, because one process serves a request end to
end.  For gRPC the balancer has to work per call (L7), for the reason above.

### Processes per GPU is mode-dependent

The right number of server processes **per GPU** differs by service mode
(`--processes-per-gpu`, default 1; without `--gpus` it implies `--gpus 0`):

| Mode | Recommended | Why |
|---|---|---|
| **offline** | **1 / GPU** | The batched forward already saturates the GPU. Two engines on one GPU thrash on CUDA-graph capture + memory and regress badly. Scale offline only **across** GPUs. |
| **streaming** | **2–3 / GPU** | Chunk-by-chunk decoding is launch/CPU-bound and leaves the GPU under-utilised. A second process is a second GIL, which interleaves kernel launches and fills the idle. |

For streaming, enabling **CUDA MPS** (`nvidia-cuda-mps-control -d`) lets the
processes' kernels run concurrently rather than time-slice, improving the
multiplier further.

### Both modes behind one port

A server process serves one mode. `--replica-set` gives the launcher replicas
that differ, so one address takes uploads and live sessions:

```bash
OASR_API_KEY=change-me oasr-server --ckpt-dir /path/to/ckpt \
    --replica-set 'gpus=0 service-mode=offline' \
    --replica-set 'gpus=1 processes-per-gpu=2 service-mode=streaming max-batch-size=128' \
    --http-bind 0.0.0.0:8080 --grpc-bind 0.0.0.0:50051
```

- **A set is space-separated `flag=value` pairs**, the flags named as on the
  command line. `gpus=` and `processes-per-gpu=` place the set and default to
  the launcher's own, so `--gpus 0,1 --replica-set service-mode=offline
  --replica-set service-mode=streaming` runs both modes on both GPUs. Every
  other pair is a server flag the set's replicas are started with. In the
  environment, `;` separates sets:
  `OASR_REPLICA_SET='gpus=0 service-mode=offline; gpus=1 service-mode=streaming'`.
- **A flag is given in one place.** What is on the command line goes to every
  replica and wins there, so a set that names such a flag is refused. So is an
  unknown flag or a value the flag would not take: the launcher checks each
  set before it starts anything.
- **Requests go to the replicas that serve their kind.**

  | Request | Goes to |
  |---|---|
  | `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/speech:recognize`, gRPC `Recognize` | an offline replica |
  | `/v1/realtime`, gRPC `StreamingRecognize` | a streaming replica |
  | anything else (`/v1/models`, `/openapi.json`) | any replica |

  Each kind is balanced over its own replicas, by the fewest open. While
  every replica of one mode is down, its requests are answered `503` (gRPC
  `UNAVAILABLE`) saying which mode is missing. They are not sent to the other
  mode, which would answer a session without partial results. A launcher
  whose replicas all serve one mode routes as it always did.
- **`/readyz` is ready once any replica is**, as without sets. While the
  replicas of the other mode are still loading, its requests get the `503`
  above; a client that needs both waits for both kinds to answer.
- **Sets may share a GPU.** Their replicas start one after another, in the
  order the sets are written, and each sizes its pools from the memory then
  free. Put the set that should size itself first, and size the other by
  hand (`max-num-blocks=` for a streaming set).
- **The mode is the engine's.** A set that names `service-mode` is routed by
  it from the start. With `auto` the replica reports the mode its engine
  resolved, and is routed by that.
- **A set cannot change the model.** `ckpt-dir`, `engine-config` and
  `served-model-name` are refused in a set: the router reads a request's path,
  not its `model` field, so two checkpoints behind one port would answer for
  each other. Serve a second model from a second launcher. `/v1/models` is
  answered by any replica, and its `info` describes that replica.
- **A set cannot change what the launcher owns.** `http-bind`, `grpc-bind`,
  `api-key` and `log-format` are refused in a set too: they are the server's,
  not a replica's.

The set syntax is new in this release and may change before 1.0.

### Streaming throughput levers

Three composable knobs, in order of simplicity:

1. **`--max-batch-size`** — batches more streams into each encoder / fbank / CTC
   launch, amortising launch overhead. Simplest, but with **diminishing returns**,
   and each step gets longer, so it **raises per-stream chunk latency**. Use it
   for throughput-biased or batch streaming, not interactive. Needs
   `--max-num-blocks ≥ max_batch_size × blocks_per_seq`.
2. **`--chunk-size`** — twice the audio per step is half the steps. Same latency
   trade-off; keep it small for interactive first-token latency.
3. **Processes per GPU** — the only lever that **also preserves per-stream
   latency**, because each process keeps a modest batch. It adds a second Python
   GIL, breaking the single-GIL launch-issuing ceiling that batch and chunk alone
   cannot.

They stack: throughput-biased → large batch + large chunk, plus extra processes
for the GIL-bound remainder; interactive → keep batch and chunk modest and scale
with processes.

Measured deltas for each lever, on a specific box, are in
`.artifacts/serving_perf.md`.

### Tuning knobs (exposed on `oasr-server`)

Beyond `--max-batch-size` / `--chunk-size` / `--preferred-batch-sizes` /
`--schedule-policy` / `--max-offline-pad-ratio`, the server has flags for these
`EngineConfig` tuning knobs: `--max-batch-frames`, `--length-bucket-ratio`,
`--max-wait-time`, `--streaming-cohort-admit`, `--streaming-feature-lookahead`,
`--recycle-streaming-history`, `--partial-decode-interval`,
`--overlap-partial-readback`, `--offline-collate-prefetch`, `--overlap-admit`,
`--max-pinned-audio-seconds` / `--max-pinned-audio-total-seconds`,
`--enable-sequence-packing` / `--max-packed-frames`,
and the default-off `--use-ctc-cuda-graphs` / `--use-feature-cuda-graphs`
(**keep them off** — both measured to regress; `.artifacts/engine_perf.md` §1).
`oasr-server --help` lists them all, and a field without a flag of its own goes
in the `--engine-config` JSON.

**Offline CUDA-graph shapes.** In offline mode the server captures the offline
encoder's graphs before it reports ready, and never while it serves
(`--offline-graph-capture startup`, the default there). The shapes are
`--offline-graph-batch-sizes` (default `--preferred-batch-sizes` when that is
set, else powers of two and the widths half-way between,
`1, 2, 3, 4, 6, 8, … 48, 64`, or up to `--max-batch-size` if smaller)
times the lengths: `--offline-graph-frame-buckets`
(feature frames, 100 per second at a 10 ms hop), or by default every 64 frames
up to 35 s of audio (`offline_graph_prewarm_seconds` in `--engine-config`, and
never past `--offline-graph-max-frames`). A batch pads up
to the nearest captured shape; one wider or longer than any runs eager. On U2++
at `--max-batch-size 64` that is 660 graphs, about 21 s of start-up, a 3.2 GiB
graph pool and 0.3 GiB of buffers the graphs share. With
nothing left to capture under load, the backlog deferral and the front-end's
intake count have nothing to do for this cache. `--offline-graph-capture lazy`
captures each shape the first time traffic brings it instead. See
[`engine.md`](engine.md) §9.7 for what each costs.

**Audio hand-off.** At admission the dispatcher asks the engine for a
**page-locked** buffer (`ASREngine.new_audio_buffer`) and copies the decoded
waveform into it, so the waveform is copied once rather than twice: the engine
can then DMA each row of a micro-batch straight into the padded device batch
instead of packing the batch into staging first. Worth **1.13–1.19×** on the
engine's offline path (`.artifacts/engine_perf.md` §10.7). The copy touches no
Python object, so it runs off the GIL. Helper threads from the runtime's blocking
pool start it while the dispatcher builds the admission specs, and the
dispatcher joins them. A tick that copies 1 MiB or more joins with the GIL
released, so a VAD or admission-prep thread, or another engine worker, runs
meanwhile. Page-locked memory is process-global and
the allocator keeps what it takes, so it is bounded twice:
- `--max-pinned-audio-seconds` caps one request.
- `--max-pinned-audio-total-seconds` (default 3600) caps all of them at once.
  Without it, the high-water mark was the per-request cap times
  `--max-concurrent-requests`.

A request past either cap, or a `0`, falls back to ordinary heap buffers, which
is the older path and still correct. So does a request whose page-lock fails
(`cudaHostAlloc` out of memory, or any error from the engine's offer), and only
that request: the next one is offered pinned memory again. An idle engine also returns the host
cache's pages once they exceed what the total cap could need.

**Memory sizing.** `--max-num-blocks 0` hands the paged KV pool to the engine,
which derives it from free VRAM at startup (`--gpu-memory-utilization`, default
0.90, is the share of the card it may occupy in total). That is what makes one
launch command portable across card sizes, and it is also what an unset flag
does: the engine default is `None`. An explicit count caps each stream at its
share of the pool, `max_num_blocks / max_batch_size` blocks of 16 frames, and no
stream gets more than `max_blocks_per_seq`, 512. The engine ends a stream that
fills its share, with `finish_reason="length"`; `info.max_stream_seconds` of
`GET /v1/models` says how much audio that is (328 s for 512 blocks of a Conformer).
A gRPC stream is over there, and its transcript cut short. A realtime session goes
on with the rest in a new turn. `--recycle-streaming-history` lifts the limit: a
stream then forgets its oldest audio instead of ending.

The same profile sizes the AR decoder-KV ceiling: leave `--decode-kv-budget-gib`
unset and it is derived, pass `0` to switch the byte budget off. Both derivations
are logged with their full arithmetic — see
[engine.md §6.1](engine.md#61-vram-aware-capacity-sizing).

**Quantization.** `--quantization int8_w8a8` quantizes the model's GEMMs at load
(online round-to-nearest W8A8 on an fp checkpoint), and a repeatable
`--quantization-option key=value` tunes it — same split as `--vad-mode` /
`--vad-option`: the flags fold into **one** `quantization` object,
`{"scheme": ..., <options>}`, that the Python side receives as
`EngineConfig.quantization`, with every value sent as a string for the engine to
type. The option keys are `ignore` (comma-separated module-path globs kept in
full precision: `--quantization-option ignore=ctc.*,decoder.*`), `module_types`
(the layer kinds to quantize, default `linear,pointwise_conv`; a `conv1d` /
`conv2d` needs a calibrated checkpoint from `oasr quantize --module-types`, so it
is refused here) and `kv_cache` (`fp8_e4m3`). `ignore` and `module_types` select
the layers online quantization quantizes, so they need `--quantization` and a
full-precision checkpoint; `kv_cache` stands alone. A checkpoint written by
`oasr quantize` needs **no** flag — it is served quantized as-is — so leave
`--quantization` unset to follow the checkpoint; with neither flag the key is not
sent at all. A `quantization`
object in `--engine-config` JSON wins over both flags.

> **Engine log lines.** The `oasr-server` command sends the engine's own log
> lines — the VRAM derivation, the streaming-cache ceiling, the long-form
> messages — to the server's log, at the `--log-level` and in the `--log-format`
> given on the command line. Set as variables, `OASR_LOG_LEVEL` and
> `OASR_LOG_FORMAT` change the server's own lines only. The standalone Rust binary
> configures `tracing`, not Python's `logging`, so there only Python *warnings*
> surface: to see a derivation, construct the engine from Python with
> `logging.basicConfig(level=logging.INFO)`.

Multi-paradigm serving: `--decode-method` selects among the checkpoint's
advertised capabilities (e.g. `ctc_aed_rescoring` on a U2++ hybrid, `llm` on
a Qwen2-Audio checkpoint; unset = model default, validated at startup).  The
incremental AR families additionally take `--max-new-tokens`,
`--decode-steps-per-tick` (step cap per engine tick), `--max-tick-ms`
(wall-clock cap per tick — the actual dispatcher-starvation guard),
`--decode-admit-window-ms` (coalesce near-simultaneous arrivals into one decode
batch), `--max-decode-slots` (in-flight AR request cap), and `--llm-prompt`
(deployment-wide speech-LLM user prompt; per-request `prompt` decoding options
override it).  The options that belong to one family go through
`--decode-option key=value` ([decoding.md § Per-family
options](decoding.md#per-family-options)).  LLM decode emits token-streaming
partials over the same `Event::Partial` wire streaming CTC uses.

**`--decode-admit-window-ms` trades first-token latency for AR throughput.** An
AR decoder step is weight-read bound, so its cost barely depends on how many rows
it carries: total decoder forwards is the *sum over groups* of each group's step
count. Under greedy decoding, requests that arrive apart still share those steps:
a batch prefilled while another generates joins its group (see
[decoding.md](decoding.md#groups-merge-so-arrival-order-stops-mattering)). What
they do not share is the encoder and prefill pass, and with dense decoder KV each
join copies both caches.

The window holds a thin waiting queue until it reaches `max_batch_size` or expires,
which saves those passes and copies. It costs up to one window of first-token
latency for an *isolated* request, so it is **off by default** — turn it on for
throughput-oriented deployments, leave it off when time-to-first-token dominates.

**`--max-tick-ms` is the knob that bounds latency, not `--decode-steps-per-tick`.**
A step count bounds work, not time, and step cost is model-dependent, so one
fixed step budget behaves very differently per model. Since the dispatcher holds
the GIL for a whole tick, tick p99 is the floor on cancel latency, admission
latency, and the interval between streaming partials — the deadline cuts it
sharply for a throughput cost inside run-to-run noise.

The residual p99 is the **prefill** tick (audio tower + projector + one LM forward
over the whole prompt), which the decode deadline deliberately does not bound; a
tick that spends its decode budget leaves the prefill to a later one. After eight
such ticks in a row it prefills anyway, so long generations cannot starve
admission.

Measurements for both knobs: `.artifacts/engine_perf.md` §3.

## The dispatcher

`oasr-engine-client::dispatcher` is the GIL-owning thread. It drains commands
from the tokio mpsc channel, replays them into Python
(`add_requests_batch_checked` / `feed_chunk` / `abort_request`), runs
`engine.step()`, and pushes the resulting events back through per-request
channels. HTTP and gRPC handlers stay on tokio and never touch the GIL.

**Admission coalescing.** Contiguous `CreateOffline` / `CreateStreaming`
envelopes are batched into one `add_requests_batch_checked` Python call, which
turns shallow service batches into deep ones under `asyncio.gather`-style bursts.
`--admit-window-ms` waits at most that long after the first envelope for
siblings, and `--admit-gap-us` (default 500) closes it early once no admission
has arrived for that long: a burst of clients lands within a few hundred
microseconds and still coalesces, while a lone request pays the gap rather than
the whole window (`0` keeps the full window). The adaptive window holds
admissions only while the engine has nothing in flight; with work in flight a new
arrival joins the next step anyway. Requests the last tick finished count as
arrivals to wait for: while fewer admissions than that have come back (within
20 ms), the window stays open past the gap, and once they are all in it closes
at once. `--admit-threshold` stops
coalescing once that many have drained.
`FeedChunk` / `Cancel` / `Ping` flush the admit batch first, to preserve
`CreateStreaming → FeedChunk` ordering — and a `Cancel` or `FeedChunk` in hand,
or landing mid-window, **ends** the wait, so the window does not tax the two
most latency-sensitive commands.

**Requests still in the front-end.** An offline request spends time in the
front-end before it reaches the engine: its body uploads, it waits for a decode
slot or an in-flight permit, and its audio decodes. Meanwhile the engine cannot
see it. Each offline handler (`/v1/audio/transcriptions`,
`/v1/audio/translations`, `/v1/speech:recognize`, gRPC `Recognize`) counts its
request in when it starts, with `EnginePool::accept`, and out once the request
has been submitted or refused. Before each tick, the dispatcher passes its
worker's share of that count (the count over the workers, rounded up) to
`ASREngine.set_upstream_waiting` whenever it changes. The offline executor adds
it to the requests waiting behind a forward when it decides whether to defer a
CUDA-graph capture (`offline_graph_defer_when_backlogged` in
[engine.md §6](engine.md#6-configuration-options)). Without it, the first request
of a burst reached an idle engine alone and its shape was captured, holding the
GIL that the rest of the burst needed for its own admission.

**Tick pacing has two waits**, both a bounded `recv` (an arriving command wakes
them in microseconds) rather than a sleep:

| Wait | When |
|---|---|
| `IDLE_RECV_TIMEOUT` (500 ms) | the engine is empty |
| `NO_WORK_BACKOFF` (2 ms) | a tick received nothing, emitted nothing, **and** ran faster than `NO_WORK_TICK_MAX` (1 ms) |

The second exists because "the engine has requests" ≠ "the engine has work": one
open stream waiting on the client's next chunk would otherwise spin the thread
through empty steps for the whole session. **Gating on tick *duration* is what
keeps the backoff off the working paths** — an AR decode group grinding through
its per-tick step budget costs far more than 1 ms even when it emits nothing.

## Benchmarking

`benchmarks/bench_service.py` is a load generator for `oasr-server`.  It
auto-spawns the server unless `--server-url` is given, resolving it via
`$OASR_RS_BIN`, then the `oasr-server` console script on `PATH`.  To measure a
server built with cargo, set `OASR_RS_BIN=rust/target/release/oasr-server`.

```bash
# Offline (HTTP + gRPC unary) — must launch the server in offline mode
# A run measures one subroutine: --subroutine offline is the HTTP one
python benchmarks/bench_service.py \
    --ckpt-dir /path/to/ckpt --audio-dir /path/to/wavs \
    --subroutine grpc_offline \
    --max-batch-size 64 --num-utterances 200 --concurrency 8

# Streaming (gRPC bidi) — must launch the server in streaming mode
python benchmarks/bench_service.py \
    --ckpt-dir /path/to/ckpt --audio-dir /path/to/wavs \
    --subroutine grpc_streaming \
    --max-batch-size 64 --num-utterances 200 --concurrency 8 \
    --chunk-ms 640
```

Available subroutines:

| Name | Transport |
|---|---|
| `offline` | `POST /v1/speech:recognize` (HTTP, raw PCM body — no base64/JSON) |
| `grpc_offline` | gRPC `Recognize` |
| `grpc_streaming` | gRPC `StreamingRecognize` |

> **Throughput note.** For high-throughput offline serving prefer **gRPC**
> (`grpc_offline`) — it stays well ahead of the HTTP path at scale on the
> reference box. The HTTP `offline` path uses a raw-PCM body (no base64/JSON),
> which is ~2× a base64-JSON body would be. The remaining gap between gRPC and
> the raw engine ceiling is GPU-bound + online-padding bound; scale out with
> **one server process per GPU** (`--gpus`) to multiply total throughput.

Output reports requests `ok` / `rejected` (server backpressure —
`RESOURCE_EXHAUSTED`) / `fail` (transport errors), wall-clock time, total
audio processed, **RTF**, throughput, and latency percentiles.  For
`grpc_streaming` it also reports first-partial latency and
partials-per-request.

## Metrics (`GET /metrics`)

Prometheus exposition. Every metric — name, kind, unit, help text and histogram
buckets — is declared once, in
[`rust/crates/oasr-metrics`](../rust/crates/oasr-metrics/src/lib.rs), and
`oasr_metrics::install_recorder` is the only thing that builds the exporter.

A ready-made Grafana dashboard of the main series below ships at
[`docker/monitoring/grafana/oasr-overview.json`](../docker/monitoring/grafana/oasr-overview.json), with
a Prometheus scrape config and a compose file that provisions both next to it.
**[`docker/monitoring/README.md`](../docker/monitoring/README.md) has the setup steps** — scraping,
retargeting the stack from the command line, and the datasource scrape-interval
setting that is the usual reason an imported dashboard looks broken. What to
page on is below, under [What to alert on](#what-to-alert-on).

### Scopes and labels

Metrics are grouped by *who owns the clock*, and that decides the labels:

| Scope | Owner | Labels |
|---|---|---|
| Transport | the HTTP / gRPC listener | `method`, `route` / `code`, `status` |
| Request | the front-end handler, arrival → terminal event | `api`, `mode`, `outcome` |
| Dispatcher | the GIL-owning dispatcher thread | `engine`, `model`, `decode_method` |
| Engine | Python, drained through the dispatcher | `engine`, `model`, `decode_method`, plus a per-metric key |

Only the last two carry `engine`. They are the ones several engines in one
process would otherwise collide on; a transport metric has no engine to name,
since one listener fronts the whole pool.

`api` is one of `google`, `openai`, `realtime`, `grpc`, `grpc_streaming`;
`mode` is `offline` or `streaming`; `outcome` is `ok`, `error` or `cancelled`.
**A client hanging up is `cancelled`, not `error`** — on a realtime surface
disconnects are normal, and counting them as failures makes an error-rate alert
useless. Over gRPC a draining server (`UNAVAILABLE`) stays `error`, because that
one is the server's problem to see; an HTTP request or realtime turn that the
drain cuts off is `cancelled`.

### The SLIs

| Metric | Type | What it tells you |
|---|---|---|
| `oasr_request_duration_seconds{api,mode,outcome}` | histogram | End-to-end request wall time. The number an SLO is written against. |
| `oasr_audio_seconds_total{api,mode}` | counter | Audio the front-end accepted — counted **before** the submit, so audio a saturated engine refuses still reaches the numerator. **RTFx** is `rate(oasr_audio_seconds_total) / rate(oasr_request_duration_seconds_sum)`. |
| `oasr_request_audio_seconds{api,mode}` | histogram | Audio duration of one request — the utterance-length distribution the latency histogram has to be read against. |
| `oasr_time_to_first_partial_seconds{api}` | histogram | The streaming SLI: **first inbound audio byte** to first partial transcript. Not from the socket opening — a client may hold a realtime session open and stay silent, and timing that would report the caller's behaviour as the server's latency. |
| `oasr_time_to_final_seconds{api}` | histogram | The other streaming SLI: the **last audio** a stream, or one turn of a realtime session, sent to its final transcript. What a caller waits after it stops talking, which the request duration cannot say for a stream. |
| `oasr_request_real_time_factor{api,mode}` | histogram | Wall time over audio duration, for one offline request that ended `ok`; below 1 is faster than real time. The ratio of rates above is the average; this is the spread across requests. |
| `oasr_sessions_active{api}` | gauge | Realtime sessions and gRPC streams open now. A session holds its seat while its caller is silent, so this, not a request rate, is what a streaming deployment is scaled on. |

### Transport

| Metric | Type | What it tells you |
|---|---|---|
| `oasr_http_requests_total{method,route,status}` | counter | `route` is the **matched axum route pattern**, never the request URI: the raw path is unbounded, so every query string and scanner probe would become a permanent series. An unmatched request collapses to `route="<unmatched>"`. |
| `oasr_http_request_duration_seconds{method,route}` | histogram | Listener-to-response wall time. |
| `oasr_http_requests_in_flight{method,route}` | gauge | Requests currently being served. |
| `oasr_decodes_running`, `oasr_decodes_waiting` | gauge | Uploads holding a decode slot (`--max-concurrent-decodes`) and uploads waiting for one. Read when `/metrics` is scraped. A queue here is the host's CPUs, not the GPU. |
| `oasr_grpc_requests_total{method,code}` | counter | `code` is the canonical gRPC status name, recorded when the RPC really ends — for a server-streaming RPC that is at the trailer, which is why these are recorded in the handler rather than by a tower layer. |
| `oasr_grpc_request_duration_seconds{method}` | histogram | Same clock: to the terminal status, not to the response head. |

### Dispatcher

| Metric | Type | What it tells you |
|---|---|---|
| `oasr_dispatch_tick_seconds` | histogram | Wall time of one tick, **GIL held** (admit + step + extract). Its p99 is the worst-case latency a cancel, a new admission, or a streaming partial can experience — the number to watch when running an autoregressive decode family, where a batched decoder step is orders of magnitude slower than a CTC chunk. |
| `oasr_engine_step_seconds` | histogram | Time inside `ASREngine.step()`. |
| `oasr_dispatch_{admit,extract,route}_seconds` | histogram | The tick's sub-stages; `route` runs with the GIL released. |
| `oasr_engine_{running,waiting}` | gauge | Engine-reported queue depth. `running` includes parked AR generations. |
| `oasr_engine_outputs_total` | counter | `RequestOutput`s returned by `step()`. |
| `oasr_requests_{admitted,rejected,busy}_total` | counter | Accepted / rejected at admission (invalid options, mode mismatch) / refused at the worker's cap (`--max-concurrent-requests`, and for a stream `--max-waiting-streams`). |
| `oasr_engine_step_failures_total` | counter | Steps that raised, or that failed every request they finished for an engine reason. Three in a row make the engine *wedged*: `/readyz` and the gRPC health check go NotServing and it is sent nothing. |
| `oasr_requests_cancelled_total` | counter | Requests aborted before completion — almost always a client disconnect. A rising count next to a flat `oasr_engine_outputs_total` means clients are giving up before the engine answers. |
| `oasr_requests_failed_total{stage}` | counter | Requests the engine finished with an error, labelled by the stage that failed (`offline_prep`, `vad`, `offline_forward`, `offline_oom`, `prefill_oom`, `decode_step`, `decode_oom`, `streaming_forward`, `streaming_features`, `streaming_allocate`, `streaming_turn`, `streaming_finalize`). Distinct from `oasr_engine_step_failures_total`: this one means the executor *contained* the failure to the requests responsible and kept ticking, so a rising count here with a flat step-failure count is isolation working, not an outage. |
| `oasr_events_{dropped,deferred}_total` | counter | Per-request channel was full. *Dropped*: a partial with no speech transition, which is harmless because the next one supersedes it (also counted when a queued partial is folded into a newer one). *Deferred*: an event that must still arrive — the **terminal**, or a partial carrying `speech_started` / `speech_stopped` — queued for in-order delivery, with everything after it queued behind it. Sustained non-zero here means clients are reading slower than the engine emits. |

### Engine internals

Recorded inside Python (`oasr/engine/metrics.py`) and drained by the dispatcher
every 250 ms, in a GIL scope of its own after the tick's events are routed.
Counters cross as **absolute totals** and are replayed with `Counter::absolute`,
so a missed drain loses nothing and a repeated one double-counts nothing.

| Metric | Type | What it tells you |
|---|---|---|
| `oasr_engine_stage_host_seconds{stage}` | histogram | **Host** wall time per engine stage — see the warning below. `stage` is one of `offline.{vad,collate,encode,prefill,decode,finalize,advance}` or `streaming.{schedule,allocate,features,encode,decode,vad,finalize}`. |
| `oasr_engine_batch_size{mode}` | histogram | Rows in one executed batch. |
| `oasr_engine_batch_padding_ratio` | histogram | Fraction of a padded offline batch that is padding — whether the bucketing policy is working, which is otherwise pure guesswork. Derived from host-side waveform lengths so the collate path gains no device-to-host sync. |
| `oasr_engine_offline_{valid,batched,encoded}_frames_total` | counter | Offline encoder work in feature frames, at three points: the real audio, what the micro-batch spanned (rows × its longest row), and what the encoder ran after padding to a captured graph shape (the valid frames alone when packed). `rate(…batched…) / rate(…valid…)` is what mixing lengths in one batch costs, and `rate(…encoded…) / rate(…batched…)` what bucketing costs. Frame-weighted, unlike the histogram above, so the ratios hold over any window and any number of replicas. |
| `oasr_engine_offline_graph_replays_total` | counter | Offline forwards served by replaying a captured CUDA graph. |
| `oasr_engine_offline_graph_fallbacks_total{reason}` | counter | Offline forwards the graph cache ran eager, by cause: `oversized` (wider or longer than any captured shape), `unplanned` (start-up capture: outside the plan), `padding` (padded past `offline_graph_max_padded_frames`), `budget` (capturing it would leave too little memory for eager forwards), `deferred` (a backlog was waiting), `cold`, `saturated`, `failed` and `disabled`. A rising rate here next to a flat replay rate is a cache that has stopped serving. |
| `oasr_engine_offline_graph_{captures,evictions}_total` | counter | Graphs captured, at start-up or under traffic, and graphs released to make room. A capture under traffic holds the step it lands on for ~100 ms. |
| `oasr_engine_offline_graph_{shapes,planned_shapes}` | gauge | Graphs held, and how many the start-up plan asked for. Fewer held than planned means the plan was cut, usually for memory, and those shapes run eager for the life of the process. |
| `oasr_engine_offline_graph_{pool,io}_bytes` | gauge | Device memory the offline graphs hold: what their shared pool added, and their static input and output buffers, which live outside it. |
| `oasr_engine_offline_graph_startup_capture_seconds` | gauge | Time the start-up plan took to capture. |
| `oasr_engine_queue_wait_seconds{mode}` | histogram | Admission to first scheduled. A rising tail with a flat tick time means saturated, not slow. |
| `oasr_engine_kv_blocks_{used,capacity}` | gauge | Paged streaming-encoder pool occupancy. Absent on the slot and stateful runtimes, which have no block pool. |
| `oasr_engine_kv_exhausted_total` | counter | Streams finalized early because their encoder cache filled, with `finish_reason="length"` — a **truncated transcript** over gRPC; a realtime session goes on with the rest in a new turn. Not "evictions": the pool does not evict, and its capacity gate means it is never asked for a block it cannot give. |
| `oasr_engine_decode_slots_{in_use,capacity}` | gauge | AR decode slots. A capacity of `0` means no ceiling applies — the family is one-shot and parks nothing. |
| `oasr_engine_tokens_generated_total` | counter | Tokens on finished outputs, counted once per request. |
| `oasr_engine_search_overflow_total` | counter | Finished results whose decoder search hit a capacity limit it could not recover from, so the transcript **may be missing or have wrong words** (`RequestOutput.search_overflow`; each is also logged). Only the WFST decoder has such limits, and it re-decodes an overflowed lane offline and restarts an overrun stream before counting here. A steady rate means its capacity is too small for the traffic. |
| `oasr_engine_audio_seconds_total` | counter | Audio the engine took on: an offline request's when it is admitted, a stream's as it is read. Distinct from the front-end's `oasr_audio_seconds_total`, which the in-process Python API never touches; the gap between them is rejection at admission, what a stream had not read when it ended, and offline under `--vad-mode segment` also the audio the detector removed. |
| `oasr_engine_vad_segments_total` | counter | Pieces `--vad-mode segment` cut audio into: the windows of an offline request, or the turns closed on a live stream. |
| `oasr_engine_audio_seconds_skipped_total` | counter | Audio that `--vad-mode segment` removed before the encoder. |
| `oasr_engine_endpoints_total` | counter | Turns the voice-activity endpointer ended (gRPC `single_utterance`, realtime `server_vad`). A turn that ended because its audio did is not counted. |
| `oasr_engine_metric_samples_dropped_total` | counter | Non-zero means a histogram above is showing a **truncated** distribution — the collector buffered more samples between two drains than it may hold. Exported so the cap is visible instead of passing for a complete one. |
| `oasr_gpu_{memory_used_bytes,memory_total_bytes}` | gauge | Device memory, sampled once a second. Device-wide, not this process's. |
| `oasr_gpu_utilization_ratio` | gauge | NVML's fraction of its sampling window in which any kernel was resident — a **saturation hint, not SM occupancy**. A kernel using one SM of 170 reads as `1.0`. |

### Launcher

A launcher's `/metrics` is one exposition for the whole host.  It holds the
launcher's own series, below, and every replica's series from the tables
above, fetched at scrape time with labels `replica` (index) and `gpu` (the
device it runs on) added to each sample.  Each family keeps one `# TYPE` line.
`sum without (replica, gpu) (…)` is the host's total.  A replica that does not
answer within 2 s is left out, and a comment line says which.

| Metric | Type | What it tells you |
|---|---|---|
| `oasr_router_replica_ready{replica,gpu}` | gauge | `1` while the launcher routes to the replica: its `/readyz` answered 200 at the last poll (once a second). |
| `oasr_router_replica_in_flight{replica,gpu}` | gauge | Requests, streams and realtime sessions the launcher has open on the replica.  This is what it balances on; a request counts until the last byte of its response. |
| `oasr_router_replica_restarts_total{replica,gpu}` | counter | Restarts after the replica exited or stopped answering `/readyz`.  Any increase is worth a look in the replica's log lines. |
| `oasr_router_unrouted_total{reason}` | counter | Requests the launcher answered itself: `no_replica` (none ready: `503` / `UNAVAILABLE`), or `replica_error` (the replica chosen failed before answering: `502` / `UNAVAILABLE`). |

> **`stage_host_seconds` is host time, and the name says so.** CUDA is
> asynchronous: the encoder forward returns while the GPU is still working, and
> the decode that reads tokens back pays for both. Read as *"where does the step
> loop's wall clock go"* — the right question for a loop that is
> interpreter-bound at batch — it is exactly right. Read as *"where does GPU
> time go"* it is worse than nothing. For real GPU attribution use Nsight
> Systems over the NVTX ranges already in the tree (`OASR_NVTX=1`); see
> [`benchmarks.md`](benchmarks.md).

Collection is designed to cost nothing worth switching off, and two invariants
hold it there rather than a benchmark result: batch padding is derived from
**host-side** waveform lengths, so nothing on the collate path reads the device
(`tests/engine/test_metrics.py` asserts that against a CUDA event); and each
series' sample buffer is capped, with the cap short-circuiting before the
append, so a collector nobody drains neither slows down nor grows. Measured
overhead: `.artifacts/monitoring_overhead.md`.

`OASR_METRICS=0` binds the engine-side collector to a no-op if you want it gone
anyway. The front-end and dispatcher metrics have no switch: the dispatcher's
handles are resolved once at thread start, so its per-tick cost is a direct
atomic update — *cheaper* than a macro call.

`--trace-dispatch` additionally logs rolling 2 s means of the tick sub-stages at
INFO; the histograms above are the ones to alert on.

### Why the buckets matter

`metrics-exporter-prometheus` defaults `buckets: None`, and a histogram with no
buckets is not exported as a histogram at all — it becomes a **rolling summary**
with fixed quantiles. No `_bucket` series, so `histogram_quantile` is
unavailable and heatmaps cannot be drawn; and, the part that actually hurts,
quantiles that **cannot be aggregated across replicas**.
`avg(oasr_engine_step_seconds{quantile="0.99"})` over four pods is not the fleet
p99; it is not any number at all.

Every histogram in `METRICS` therefore carries an explicit bucket set, and
`metrics_table_is_coherent` fails the build if a new one arrives without —
because the failure mode is silent: the endpoint still renders, and what it
renders still looks like a working metric.

### What to alert on

The dashboard is for looking; these are the expressions worth paging on. No
rules file ships, because every threshold is a decision about *your* SLO and a
wrong default is worse than none.

```promql
# Error rate. Cancellations excluded — a client hanging up is not a server fault.
sum(rate(oasr_request_duration_seconds_count{outcome="error"}[5m]))
  / sum(rate(oasr_request_duration_seconds_count[5m]))            > 0.01

# Requests the engine failed, on every route. The error rate above misses some of
# them: a gRPC stream the engine failed is counted `ok`, a realtime turn `cancelled`,
# and an upload answered with `stream=true` is not in the histogram at all.
sum(rate(oasr_requests_failed_total[5m]))                         > 0

# Streaming SLI: time to first partial.
histogram_quantile(0.99,
  sum by (le) (rate(oasr_time_to_first_partial_seconds_bucket[5m]))) > 0.5

# Streaming SLI: the final transcript, after the caller stopped talking.
histogram_quantile(0.99,
  sum by (le) (rate(oasr_time_to_final_seconds_bucket[5m])))         > 0.5

# Falling behind real time. Only meaningful for streaming.
sum(rate(oasr_audio_seconds_total[5m]))
  / sum(rate(oasr_request_duration_seconds_sum[5m]))              < 1

# Capacity: the pool is about to start truncating streams.
sum by (engine) (oasr_engine_kv_blocks_used)
  / sum by (engine) (oasr_engine_kv_blocks_capacity)              > 0.9

# Already truncating them: gRPC transcripts are cut short, realtime ones are split.
sum(rate(oasr_engine_kv_exhausted_total[5m]))                     > 0

# The engine is failing its steps. Three in a row already flips /readyz; alert before that.
sum(rate(oasr_engine_step_failures_total[5m]))                    > 0

# Clients cannot keep up with the engine, and an event that must arrive (a
# terminal, or a speech transition) waited in a request's backlog.
sum(rate(oasr_events_deferred_total[5m]))                         > 0

# The metrics themselves are lying: a histogram above is truncated because the
# collector's buffer filled between two drains.
sum(rate(oasr_engine_metric_samples_dropped_total[5m]))           > 0
```

`oasr_engine_waiting` is the natural HPA signal for autoscaling an offline
deployment — it is queue depth the engine itself reports, so it rises before
latency does. A streaming one scales on `oasr_sessions_active` against the
sessions a replica holds (`--max-batch-size`): its sessions are open whether
or not anyone is waiting.

**A counter at zero and a counter that is absent are different things**, and
which one you get depends on the scope it comes from. The dispatcher's per-tick
handles are resolved once at startup, and resolving a handle registers the
series, so `oasr_engine_step_failures_total … 0` is in the very first scrape.
The `oasr_requests_*_total` counters appear with their first event, and
request-scope series with the first request on their `api`. Engine-scope metrics
drained from Python appear only once they have a value — on a healthy server
`oasr_engine_metric_samples_dropped_total`
and `oasr_engine_kv_exhausted_total` are **missing entirely**. Two of the rules
above are therefore over absent series: they return *no data* rather than `0`
and simply never fire, which is the behaviour you want but is indistinguishable
from a broken query when you test it by hand.

## Access

The server listens on **this machine only** by default
(`--http-bind 127.0.0.1:8080`, `--grpc-bind 127.0.0.1:50051`), because it has no
access control unless you give it one. To serve other machines, choose the
address and set a key:

```bash
OASR_API_KEY="$(openssl rand -hex 32)" \
    oasr-server --ckpt-dir /path/to/ckpt --http-bind 0.0.0.0:8080 --grpc-bind 0.0.0.0:50051
```

Every flag on this page is also an environment variable named after it
(`--request-timeout-secs` is `OASR_REQUEST_TIMEOUT_SECS`); a flag wins over its
variable. [Deployment](deployment.md#configuration-from-the-environment) has the
rules for switches and repeated flags.

| Setting | Default | Effect |
|---|---|---|
| `--http-bind` / `OASR_HTTP_BIND` | `127.0.0.1:8080` | Where the HTTP listener answers. The container image sets `0.0.0.0:8080`: a container's loopback reaches nobody. |
| `--grpc-bind` / `OASR_GRPC_BIND` | `127.0.0.1:50051` | The same, for gRPC. |
| `--api-key` / `OASR_API_KEY` | *(unset)* | Require this key on every request. Prefer the environment variable: a flag is visible to every user of the machine. |

With a key set:

- HTTP and the realtime WebSocket take `Authorization: Bearer <key>`, as
  OpenAI's clients send it. A browser, which cannot set a header on a WebSocket,
  offers the subprotocol `openai-insecure-api-key.<key>` instead.
- gRPC takes `authorization: Bearer <key>` metadata on the Speech service.
- A request without it, or with another, is `401` (`error.code` is
  `invalid_api_key`) / `UNAUTHENTICATED`, before any of its body is read.
- `/healthz`, `/readyz` and the gRPC health service stay open: whatever
  restarts the server has to be able to ask whether it is up. `/metrics` and
  `/v1/models` ask for the key.

`oasr transcribe` and `OASRClient` read `OASR_API_KEY` and send it;
`OASRClient(api_key=...)` names another. Under `--gpus` the replicas check the
key on what the launcher forwards, and the launcher asks for it on its own
`/metrics`.

Without a key, a server bound beyond the loopback logs a warning at start-up
and answers anyone who can reach it. That is a legitimate way to run it --
behind a proxy that authenticates, or on a private network -- and it should be a
decision.

**Transcripts are not logged.** The line that reports a request carries
`transcript_chars` and `transcript=[not logged]`: reading the logs is not
reading what was said. `--log-transcripts` puts the text back, for debugging a
deployment whose logs are as private as its audio.

## Limits, timeouts and shutdown

Every bound below is explicit, and the main ones are logged at startup
(`"serving limits"`), because the defaults that bit hardest were the ones nobody
had written down.

| Flag | Default | What it bounds |
|---|---|---|
| `--max-audio-mib` | `256` | Largest audio payload per request. Drives **both** the HTTP body cap (including the multipart routes) and gRPC's `max_decoding_message_size`. One number, because tonic's undeclared 4 MiB default against HTTP's 256 MiB meant the same ~2-minute clip was accepted on REST and rejected on the surface this doc recommends for offline throughput — and axum's own 2 MiB multipart default would have reintroduced exactly that asymmetry on the upload routes. A `/v1/realtime` message is not held to it: its limit is fixed, at [16 MiB](#get-v1realtime-websocket). |
| `--max-buffered-audio-mib` | `4096` | Most audio the server holds **at once**, across every request: uploads being received plus decoded waveforms waiting for the engine. `--max-audio-mib` and `--max-audio-seconds` bound one request; without this one their product was the bound (256 requests of 256 MiB uploaded and 0.9 GiB decoded each). An upload reserves its `Content-Length` before its body is read, and a request that does not fit is answered `503` with `Retry-After: 1` (gRPC: `RESOURCE_EXHAUSTED`) rather than read, decoded and then refused. A compressed upload's waveform is reserved from an estimate and corrected once decoded. One request larger than the whole budget is still served, alone. Audio that an offline engine's `/v1/realtime` sessions and gRPC streams buffer until their commit or half-close is not counted. `0` disables. |
| `--max-audio-seconds` | `14400` (4 h) | Longest **decoded** waveform. A separate bound because a compressed container breaks the relationship between body bytes and audio seconds: a few MiB of MP3 is hours of waveform, allocated before anything could notice. Exceeding it is refused (see [Audio formats](#audio-formats)), never a truncated transcript. `0` disables. |
| `--max-concurrent-decodes` | the CPU count | Unary requests decoding and resampling their audio at once, shared by both listeners; the rest wait for a slot. Decodes run on tokio's blocking pool rather than the async workers, so the bound is on CPU and on resident waveforms -- a decode holds its audio at the model's rate, and a WAV or raw-PCM one at the source rate too, until it finishes. Short raw PCM (or mono 16-bit / float WAV) at the model's rate bypasses the pool (see above). A decoder that panics on some input fails that request with `500` / `INTERNAL`. Minimum `1`. |
| `--served-model-name` | *(unset)* | Names the OpenAI surface's `model` field must match. Unset accepts any name — what makes a client hardcoded to `whisper-1` work after a base-URL change. Set, an unknown name is `404`. Repeatable. |
| `--cors-allow-origin` | *(unset)* | Origins allowed to call the HTTP API from a browser; `*` allows any. No CORS layer is installed when unset. Repeatable. |
| `--request-timeout-secs` | `300` | Deadline for one **unary** request (HTTP `speech:recognize` and the OpenAI upload routes, gRPC `Recognize`), covering time queued for an in-flight permit. HTTP answers `408`, gRPC `DEADLINE_EXCEEDED`; a client's shorter `grpc-timeout` wins. A `stream=true` upload has sent its headers by then, so it ends with an `error` event instead, and the engine request is cancelled. `0` disables. |
| `--stream-idle-timeout-secs` | `300` | Aborts a streaming RPC or `/v1/realtime` session that goes this long with no inbound message (the config, audio before half-close / commit) or no decode event (after). `0` disables. Deliberately *not* a blanket deadline — that would cut off healthy long-lived streams; a live stream can only be bounded by inactivity. |
| `--max-concurrent-requests` | `256` | Requests one engine worker holds at once, waiting or running. Past it a new one is refused with `503` / `RESOURCE_EXHAUSTED`. |
| `--max-inflight-connections` | `4 x --max-concurrent-requests` | Requests the **process** handles at once, one budget for both listeners; the rest queue (and are eventually cut off by the timeout). A unary request takes a permit for its life, which on HTTP lasts until its response has been sent, so a `stream=true` upload holds it until its last event; a `/v1/realtime` session or a gRPC `StreamingRecognize` holds one for its whole life and is refused when none is free (`503` / `RESOURCE_EXHAUSTED`), because a stream parked for a permit would sit outside every other bound. On HTTP the permit is taken before the body is read, so it also bounds resident bodies; on gRPC tonic has already read the message (`--max-audio-mib`) when the handler takes it. `/healthz`, `/readyz`, `/metrics` and the gRPC health service are **exempt** — a saturated server must still answer its own probes. `0` disables. |
| `--max-waiting-streams` | `16` | Streaming only: live streams a worker accepts beyond its slots (`--max-batch-size`) before refusing new ones with `503` / `RESOURCE_EXHAUSTED`. A stream past the slots waits for one to free while its audio keeps arriving, so it falls behind real time with nothing telling the client; a refusal lets a load balancer place it elsewhere. The worker's cap is `min(--max-concurrent-requests, slots + this)`. |
| `--shutdown-grace-secs` | `10` | How long in-flight work — requests, RPCs and realtime sessions — gets to finish after SIGTERM/SIGINT before what is left is cut. |
| `--engine-stall-secs` | `300` | How long one engine step may run before the engine counts as hung and is sent nothing. Keep it above your slowest step: a kernel family compiling on a cold cache takes minutes. |
| `--engine-unready-exit-secs` | `60` | How long the server keeps running with no engine able to serve (wedged or stalled) before it exits with a failure status. `0` never exits for that. A dead engine does not wait for it. |
| `--health-check-interval-secs` | `10` | How often an idle engine runs one kernel on its device, so a GPU lost between requests is found before the next client. `0` turns the check off. |
| `--listen-backlog` | `4096` | Accept-queue depth of both listeners (`listen(2)`; the kernel caps it at `net.core.somaxconn`). tokio's and std's `bind` use 128, and past it the kernel drops a new connection's SYN, which the client resends only after Linux's 1 s initial retransmission timeout — so a burst of reconnecting clients bigger than the queue turned into a second of latency for whichever requests did not fit. |

The dispatcher's command channel is derived from `--max-concurrent-requests`
(2x, floor 64) rather than fixed, because every queued `CreateOffline` envelope
holds its full audio payload: the two bounds have to be related or the channel
buffers several times the admissible work, each up to `--max-audio-mib`.

**Shutdown is graceful, and the server owns everything it started.**  In order:

1. SIGTERM flips the gRPC health check and `/readyz` to not-serving and stops
   both listeners accepting.  New `/v1/realtime` upgrades are refused with `503`.
2. In-flight requests, RPCs and realtime sessions get up to `--shutdown-grace-secs`
   to finish, with the engines still running.  A realtime session is waited for
   separately: once upgraded, a WebSocket is no longer a request the HTTP
   listener's graceful shutdown can see.
3. At the deadline, each realtime session still open gets an `error` event and a
   `1001 going away` close (the code a client takes as "reconnect elsewhere"),
   and its engine request is cancelled.
4. Each engine dispatcher is stopped and joined: it fails whatever it still holds
   with `SHUTDOWN` (`503` / `UNAVAILABLE`), aborts it, and calls
   `ASREngine.shutdown()`, which returns the CUDA-graph pools, the pinned
   staging buffers and any parked decoder KV.  The process exits after that,
   not under it.

### When the engine fails

The engine answers a failure per request, so one bad batch costs its own
requests and nothing else.  Three conditions are not that, and each takes the
engine out of service rather than letting it answer every request with an error:

| State | What it is | How it is detected | What happens |
|---|---|---|---|
| **dead** | The device no longer runs kernels: a device-side assert, an illegal address, a lost GPU. CUDA does not recover from these within a process. | After any step that failed a request, the engine runs one kernel on its device and waits for it. While idle, the dispatcher does the same every `--health-check-interval-secs`. | The engine is sent nothing more, `/healthz` and `/readyz` answer 503 with the reason, and the server drains and **exits with status 1** at once, without tearing the engine down. |
| **wedged** | Three steps in a row raised, or failed every request they finished for a reason that is the engine's (not out of memory, and not the request's own audio). The device still answers. | Counted by the dispatcher. | `/readyz` answers 503 and the engine is sent nothing new. A step that then succeeds, for a stream it still holds, clears it. |
| **stalled** | One step has been running for longer than `--engine-stall-secs`. | The age of the step in progress. | `/readyz` answers 503. |

A server with no engine able to serve for `--engine-unready-exit-secs` (60 by
default; 0 keeps it running) exits with a failure status too.  Readiness follows
the step in progress against the stall bound, not how recently a step ended, so
a long step -- a kernel family compiling on a cold cache takes minutes -- leaves
a working server ready.

Requests in flight when an engine dies are answered with an error (`500` /
`INTERNAL`); a stream or realtime session ends with an error status or event,
never with an empty transcript reported as success.

A dead device is left as it is. PyTorch ends the process, from inside a
destructor, at the first page-locked buffer freed on a dead CUDA context, so
the server stops the engine's teardown, answers what is in flight and exits
directly ([engine.md § A device that has died](engine.md#a-device-that-has-died)).
That same behaviour of PyTorch's can get there first: a buffer released on the
ordinary path, between the fault and the first call that reports it, ends the
process with status 134 and closes the connections in flight. Either way the
server does not stay up, and a supervisor should restart it on any failure
status.

The ports are bound before the engine loads, so a port already in use fails the
start in milliseconds.  While it loads, `/healthz` answers 200, `/readyz` 503,
and every other HTTP route 503 with `Retry-After`.

**Client disconnects cancel.**  All three request handles — streaming, offline
streaming, and the unary one behind HTTP `speech:recognize` / gRPC `Recognize` —
cancel their engine request when the handler future is dropped.  Watch
`oasr_requests_cancelled_total`.  Each handle also owns its request's entry in
the dispatcher's router from the moment it is registered, so a submit that fails,
or is abandoned while the command channel is full, leaves nothing behind either.

## Operational tips

- Tune `--max-concurrent-requests` to a small multiple of the engine's
  `max_batch_size`.  Excess load returns HTTP 503 /
  gRPC `RESOURCE_EXHAUSTED` — clients should back off and retry.
- Watch `oasr_dispatch_tick_seconds` p99. If it is far above your latency budget
  on an AR decode family, lower `--max-tick-ms`.
- For local development, a single process pinned to one GPU keeps things
  simple; multi-GPU scale is `--gpus` (see
  [Multi-GPU topology](#multi-gpu-topology)).
- Run the server under a process manager (systemd, supervisord, k8s) that
  restarts it on a failure status: that is how it recovers from an engine that
  can no longer serve (see [When the engine fails](#when-the-engine-fails)).
  An out-of-memory batch is not that: its requests are refused and the server
  keeps running.  Under `--gpus` the launcher restarts the replica itself, and
  only the launcher needs a manager.

## Out of scope (v1)

- Users, roles and per-key limits. The server checks **one** API key
  ([Access](#access)); anything finer belongs to a proxy in front of it.
- TLS. The listeners speak plain HTTP and HTTP/2: terminate TLS in a proxy or
  a mesh, and with an API key, do — a key sent over plain HTTP crosses the
  network in the clear.
- Cross-host engine fleets — single-host only at the binary level; clusters
  go through your LB.
- AMR, AMR-WB and Speex — see [Audio formats](#audio-formats). Every other
  common container and codec decodes.
- **Segments without word timings** — subtitles and `verbose_json` segments
  are cut from word timings. A model that does not time words gets one cue, or
  the detector's speech spans under `chunking_strategy`.
- **Temperature fallback** — Whisper is decoded once. A transcript that loops
  is returned as decoded, not retried at a higher temperature.
- **Word timings on a realtime session** — the *engine* produces them for a
  streaming CTC or transducer request, but `/v1/realtime` has nowhere to put
  them: the transcript arrives as deltas and a word list is a property of the
  finished utterance. The gRPC `StreamingRecognize` final carries them.
- **Speaker labels** — no diarization, so `WordInfo.speaker_tag` is not in the
  proto at all rather than present and always zero.
- TLS termination — assume a reverse proxy handles it.
- `LongRunningRecognize` (Google STT v1 LRO) — not implemented.
- `RecognitionAudio.uri` — `UNIMPLEMENTED`; send the bytes in `audio.content`.
  The server does not fetch audio on a client's behalf, so a request cannot
  make it open a URL or a storage path.
- `RecognitionConfig.model` and `audio_channel_count` — accepted, ignored.
  (`language_code` is honored where the decode family can act on it, and
  `single_utterance` where the server runs a VAD.)
