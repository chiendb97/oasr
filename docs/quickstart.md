# Quickstart

From nothing to a transcript, then to subtitles, word timestamps and a live
stream. Ten minutes, most of it waiting for a download and a compile.

You need a Linux machine with an NVIDIA GPU, a driver that supports CUDA 13
and a CUDA 13 toolkit. [Install](install.md) has the details and the
alternatives; a container that needs only the driver is
[one command](#the-same-in-a-container).

## 1. Install

```bash
pip install "oasr-server[all]"
oasr doctor
```

The package is `oasr-server` and imports as `oasr`. **`pip install oasr` is a
different project** and replaces the `oasr` command.

`oasr doctor` checks the driver, the CUDA toolkit, the compilers, the GPU and
the compiled extensions, and prints the fix for whatever is missing. Run it
before anything else: every problem it finds would otherwise appear later as a
compiler error in the server's log.

## 2. Serve a model

```bash
oasr models --available        # the tested checkpoints, by name
oasr-server --ckpt-dir whisper-tiny
```

The first start downloads the checkpoint (148 MiB for this one) and **compiles
the CUDA kernels for your GPU**, which takes a few minutes; the log names each
module as it builds. Both are cached, so the next start takes seconds. The
server is ready when `curl -sf http://127.0.0.1:8080/readyz` succeeds.

`--ckpt-dir` takes a name from the catalogue, a Hugging Face repository id or a
local directory ([checkpoints](checkpoints.md)). The server listens on this
machine only until you tell it otherwise ([deployment](deployment.md)).

## 3. Transcribe

From another shell, three ways to the same route:

```bash
oasr transcribe meeting.mp3
```

```bash
curl -sS http://127.0.0.1:8080/v1/audio/transcriptions \
    -F file=@meeting.mp3 -F model=whisper-1
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
with open("meeting.mp3", "rb") as audio:
    print(client.audio.transcriptions.create(model="whisper-1", file=audio).text)
```

Any common container works, at any sample rate: MP3, M4A, FLAC, WAV, Ogg, and
the WebM/Opus a browser records. A file longer than the model's 30-second
window is cut in its pauses and stitched.

## 4. Ask for more

```bash
# Subtitles: cues of at most 7 s and two lines, cut from word timings
oasr transcribe meeting.mp3 --response-format srt -o meeting.srt

# Word timestamps
oasr transcribe meeting.mp3 --response-format verbose_json --timestamp-granularity word

# Names and spellings the model should know
oasr transcribe meeting.mp3 --prompt "Attendees: Nguyen, Okonkwo, Mäkinen."

# Say the language, or leave it out and read what was detected
oasr transcribe entretien.m4a --language fr
oasr transcribe entretien.m4a --response-format verbose_json

# Translate to English
oasr translate entretien.m4a
```

What a model can act on is in `GET /v1/models` (`info.request_options`,
`info.word_timings`). A field it cannot act on is **refused by name** (`400`),
never accepted and ignored: a `prompt` sent to a CTC model is an error, not a
transcript that silently took no notice.

## 5. Stream

Whisper transcribes files. For a live stream, serve a model that streams:

```bash
oasr-server --ckpt-dir zipformer-transducer-librispeech-streaming
```

`/v1/realtime` then speaks OpenAI's realtime transcription protocol over a
WebSocket, with partial transcripts as the audio arrives and server-side turn
detection; `examples/web` is a browser client for it, and gRPC
`StreamingRecognize` carries the same stream. [serving.md](serving.md#get-v1realtime-websocket)
has the events.

A server runs one mode. A model that can stream starts in streaming mode;
`--service-mode offline` serves the upload routes with it instead.

## The same in a container

Only the NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)
on the host:

```bash
docker run --gpus all --rm -p 127.0.0.1:8080:8080 -v oasr-cache:/cache \
    ghcr.io/chiendb97/oasr:0.1.0 --ckpt-dir whisper-tiny
```

Keep the `/cache` volume: it holds the compiled kernels and the checkpoint.

## Next

- A bigger model: `whisper-large-v3-turbo` is a common choice for accuracy at
  speed. `oasr models --available` lists the rest.
- Other machines, a key, several GPUs, TLS: [deployment](deployment.md).
- Something did not work: [troubleshooting](troubleshooting.md).
- Your own WeNet, icefall, FunASR or Hugging Face checkpoint:
  [checkpoints](checkpoints.md).
- Every route and flag: [serving](serving.md).
