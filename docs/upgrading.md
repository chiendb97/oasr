# Upgrading

What changes for someone who already runs OASR, release by release, newest
first. The [changelog](https://github.com/chiendb97/oasr/blob/main/CHANGELOG.md)
lists everything; this page lists what you have to **do**.

Before 1.0 a minor release (0.x) may change the Python API, the configuration
and the server's flags. Each such change is listed here with what replaces it.

## How to upgrade

```bash
pip install -U oasr-server          # or pull the new image tag
oasr doctor
```

- **The kernel cache rebuilds.** Its key covers the kernel sources, so the
  first start after an upgrade compiles again, for a few minutes. An old
  cache directory is never read by a new version and can be deleted
  (`oasr jit prune`, or remove `~/.cache/oasr/jit`).
- **Native bundles keep loading.** A bundle written by `oasr-convert` or
  `oasr quantize` loads in later versions. Where a release adds something a
  bundle has to be converted again to get, it says so below.
- **Roll one replica first.** `/readyz` answers 503 until the new version has
  compiled and loaded, so a rolling update waits for it by itself.

## 0.1.0

The first release. These notes are for a deployment that tracked `main` before
it.

### The server listens on the loopback, and can require a key

`--http-bind` and `--grpc-bind` default to `127.0.0.1`. A server that other
machines reach needs them set (`--http-bind 0.0.0.0:8080`), and should be given
a key (`OASR_API_KEY`). The container image still listens on every interface,
because a container's loopback reaches nobody. See
[deployment](deployment.md#access).

### A request field is acted on or refused

The upload routes used to read fields they did not know and drop them. They now
answer `400` naming the field. What this turns into an error:

| You send | Before | Now |
|---|---|---|
| A form field the route does not have (`diarize=true`) | ignored | `400`, `param` names it |
| `prompt` to a model that cannot condition on one | ignored | `400`. Whisper and the speech LLM take it |
| `timestamp_granularities[]=segment` to a model that does not time words | one segment for the whole file | `400` |
| `stream=True` (capitalized) | read as false | read as true; a non-boolean is `400` |
| `known_speaker_names[]` | ignored | `400`: the server does not diarize |

`GET /v1/models` lists what the loaded model acts on (`info.request_options`,
`info.word_timings`), so a client can check first.

### Whisper detects the language

A request that names no `language` used to be decoded as English. A
multilingual Whisper now detects it, and `verbose_json` reports it.

- To keep the old behaviour: `--decode-option detect_language=0`, or send
  `language=en`.
- **A Whisper bundle converted to the native format by an earlier build has
  detection off and refuses `prompt`**: the two fields that enable them were
  not written. Convert it again from the original checkpoint.

### Subtitles are cut into cues

`response_format=srt` and `vtt` returned one cue spanning the file. With a
model that times words they now return cues of at most 7 seconds and two
lines. A model that does not time words still returns one cue.

### `--ckpt-dir` refuses a path that does not exist

`--ckpt-dir ./models/whispr` used to be sent to the Hugging Face Hub as a
repository id and fail there. It now fails at once, naming the directory it
looked for. A repository id that the catalogue lists is downloaded at the
catalogue's pinned revision, only the files the engine reads; `oasr pull
--revision` and `--all-files` restore the old behaviour for one download.

### An engine that cannot serve stops the server

A GPU that can no longer run kernels (a device-side assert, a lost device)
used to leave a server that answered every request with an error. It now
answers the requests in flight, reports not-ready and **exits with a failure
status**, so that whatever supervises it restarts it. Run it under something
that does: `docker run --restart=on-failure`, systemd `Restart=on-failure`, or
a Kubernetes Deployment.

### The realtime WebSocket follows OpenAI's protocol

`/v1/realtime` carries any number of turns per connection and puts ids on
every event, as OpenAI's realtime transcription sessions do. A client written
against the earlier one-turn protocol needs to read
[serving.md](serving.md#get-v1realtime-websocket) again; LiveKit's and
Pipecat's OpenAI clients connect unchanged.
