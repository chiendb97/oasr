# Upgrading

What changes for someone who already runs OASR, release by release, newest
first. The [changelog](https://github.com/chiendb97/oasr/blob/main/CHANGELOG.md)
lists everything; this page lists what you have to **do**.

Before 1.0 a minor release (0.x) may change the Python API, the configuration
and the server's flags. Each such change is listed here with what replaces it.
[API stability](api_stability.md) says which names are stable, and that a
stable one is deprecated before it is removed.

## How to upgrade

```bash
pip install -U oasr-server          # or pull the new image tag
oasr doctor
```

- **The kernel cache rebuilds.** Its key covers the kernel sources, so the
  first start after an upgrade that changed them compiles again, for a few
  minutes. What was built from the old sources is not read again and can be
  deleted: `oasr jit prune` removes what nothing has loaded for 30 days
  (`--unused-days 0` everything but each module's last-used build), or remove
  `~/.cache/oasr/jit`.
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

One commit can be answered by several `completed` events. A streaming engine ends a
turn where its cache for the stream is full, 328 s into it at most by default, and
the audio sent past that place used to be lost. It is now the next turn. Each turn
cut there says `"finish_reason":"length"`, and the whole transcript is the text of
all of them.

### The Python client's `stream()` returns every utterance

On a server started with `--vad-mode endpoint`, `AsyncOASRClient.stream()` ended
with the first utterance, and the rest of the audio was not sent. It now goes on
until the audio has ended, with one `is_final` event for each utterance.

- The whole transcript is the text of all the final events, not of the last one.
- Code that wants the first utterance only leaves the loop at its final event.

Against any other server there is one final event, as before, unless the recording
is longer than the server's cache for a stream holds: it then has
`finish_reason="length"`, and the rest follows as utterances of its own.

### The Python client's `stream()` raises `OASRClientError`

When the server could not be reached, refused the session or was lost,
`AsyncOASRClient.stream()` let the error underneath out: `ConnectionRefusedError`,
`TimeoutError`, or an exception of the `websockets` package. It now raises
`OASRClientError`, as `transcribe()` does. Code that caught the others has to catch
this one. An exception raised by the audio source still comes through unchanged.

### `import oasr` no longer initializes CUDA

The package used to query the first GPU through `torch.cuda` while it was being
imported, which created a CUDA context in every process that imported it. It
now asks the driver instead. Code that relied on CUDA being initialized after
the import (a `fork` that happened to work, a device count read without
`torch.cuda.init()`) should initialize it explicitly.

### CuTe-DSL kernels are kept on disk

The attention, gated-MLP and recurrent-step kernels written in the CuTe DSL
used to be compiled by every process that needed them. They are now exported
into the kernel cache (`OASR_JIT_DIR`, `/cache` in the image) the first time
and loaded from it afterwards, like every other kernel. Nothing needs doing;
the first start after the upgrade compiles them once more, and later starts
are that much shorter. A cache on temporary storage loses them with
everything else. `OASR_CUTE_PERSIST=0` restores the old behaviour, and
`OASR_DISABLE_JIT=1` now applies to these kernels too: one that is neither
precompiled nor cached is not compiled, and an unnamed attention call takes
the C++ lane instead.

### The default GEMM tile changed

A GEMM whose shape neither a tuning entry nor the cost model places, and the
GEMM inside the fused CTC head, run one configuration per GPU architecture,
chosen from measurements on that architecture and held in one table for C++ and
Python ([kernels](kernels.md#one-default-configuration-per-architecture)). It was two
tables, and neither tile was the measured one. On Ampere, Ada and the RTX 50
series the old and the new default are both in the batch-invariant class, so
outputs are bit-identical and only timing moves. On Hopper and data-center
Blackwell the default is a different CUTLASS 3.x kernel, whose rounding differs
in the last bit as any two such kernels do. A tuning file built before the
upgrade stays valid: an entry names its configuration explicitly, except
`"default"`, which means this process's default and so follows the table.

### `OASR_DISABLE_JIT` degrades before it refuses

A kernel that is not precompiled used to be an error under
`OASR_DISABLE_JIT=1`, always. Where another backend computes the same
function, that one now serves and the log says so once: a portable module in
place of a tuned one, the C++ attention lane in place of a missing CuTe-DSL
kernel ([kernels](kernels.md#when-a-backend-cannot-be-had)). A kernel with no
stand-in is refused as before. `oasr jit status --require-prebuilt` is
unchanged: it still fails on a tuned module that would have to be compiled,
stand-in or not, which is the check for a deployment that wants none. A missing
CuTe-DSL kernel is listed and does not fail it.

### The container image has no default argument

The image used to run `oasr-server --help` when started without arguments. It
now runs `oasr-server`, so a container configured only through `OASR_*`
variables serves ([deployment](deployment.md#configuration-from-the-environment)).
Started with neither a flag nor a variable, it says which is missing and exits.
A script that relied on `docker run IMAGE` printing the help passes `--help`.

### An `EngineConfig` is checked when it is built

Every field has a declared type and, where it has one, a range. A value outside
them raises `TypeError` or `ValueError` naming the field, before the model
loads. Code that built a configuration with a wrong-typed value and never hit
the path that read it now fails at construction.

### `EngineConfig.sentencepiece_model` is used

The engine decodes with the file it names
([engine](engine.md#decoding-and-detokenization)). Nothing read it before, and
setting it turned the checkpoint's own tokenizer off: without a `units.txt` in the
directory the transcript was the token ids.

- A file that cannot be loaded now stops the engine. It used to go unnoticed.
- It decodes only ids that are SentencePiece pieces. A WeNet checkpoint's are those of
  its `units.txt`, and Whisper, Paraformer, Nemotron and Qwen2-Audio have vocabularies of
  their own. These keep their own tokenizer and the engine logs a warning: remove the
  setting.
- The field is no longer filled with a `*.model` found in `ckpt_dir`. It is `None`
  unless it was set.

### `long_form_overlap_seconds` is deprecated

`EngineConfig.long_form_overlap_seconds` and `--long-form-overlap-seconds` are
still accepted, do nothing and warn. They go in 0.3.0. Long-form windows are cut
in pauses and share no audio, so there is no overlap to set: remove them.

### The kernel functions refuse a wrong operand

`oasr.gemm`, `oasr.gemm_activation`, `oasr.bmm`, `oasr.group_gemm` and the dense
convolutions check every operand. Two things follow for code that calls them
directly; `oasr.layers` is not affected.

- An `out=`, a weight or a bias of the wrong device, dtype, shape or layout
  raises `TypeError` or `ValueError`. The alignment refusal ("8-aligned") was
  a `RuntimeError` and is now a `ValueError`.
- The bias of a GEMM is one row of `N`, added to every output row. An
  `[M, N]` bias was documented and was read as its first row; it is refused.
