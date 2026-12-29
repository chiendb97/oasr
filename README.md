<p align="center">
  <picture>
    <img alt="OASR" src="https://raw.githubusercontent.com/chiendb97/oasr/main/docs/assets/logos/oasr-logo-text.png" width=55%>
  </picture>
</p>

<h3 align="center">
Easy, fast, and cheap ASR serving for everyone
</h3>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-blue.svg"></a>
  <img alt="Python 3.10–3.13" src="https://img.shields.io/badge/python-3.10%E2%80%933.13-blue.svg">
  <img alt="CUDA 13" src="https://img.shields.io/badge/CUDA-13-76B900.svg">
  <a href="https://github.com/chiendb97/oasr/actions/workflows/lint.yml"><img alt="lint" src="https://github.com/chiendb97/oasr/actions/workflows/lint.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/chiendb97/oasr/actions/workflows/test-cpu.yml"><img alt="test-cpu" src="https://github.com/chiendb97/oasr/actions/workflows/test-cpu.yml/badge.svg?branch=main"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#supported-models">Models</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="docs/faq.md">FAQ</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

**OASR** (Open Automatic Speech Recognition) is an open-source inference and serving engine for
speech recognition on NVIDIA GPUs. It runs **Whisper**, **WeNet Conformer**, **icefall Zipformer and
RNN-T**, **NVIDIA Nemotron ASR**, **FunASR Paraformer** and **Qwen2-Audio** checkpoints, offline or
streaming, from one engine built on custom CUDA/CUTLASS kernels, and serves them through an
**OpenAI-compatible** HTTP API, a realtime WebSocket and gRPC.

## Why OASR

- **A self-hosted, OpenAI-compatible speech-to-text API.** Clients of `/v1/audio/transcriptions`,
  including the official `openai` SDKs and plain `curl`, work after a base-URL change, with SRT/VTT
  subtitles, word timestamps and streamed output.
- **Real-time streaming recognition.** Partial transcripts arrive over a WebSocket or gRPC
  bidirectional streaming, with concurrent streams batched dynamically on the GPU. An upload can
  stream its transcript back as server-sent events.
- **One server for models from many toolkits.** WeNet, icefall/k2, FunASR and Hugging Face
  checkpoints load as released, with no ONNX or TensorRT export step.
- **Efficient GPU use.** Custom kernels, dynamic batching, CUDA-graph capture, paged caches, GPU
  CTC and WFST beam search, and W8A8 int8/fp8 quantization keep cost per audio-hour down.

## Key Features

**Performance**

- Custom CUDA / CUTLASS kernels for GEMM, attention, normalization, convolution, feature extraction
  and decoding, JIT-compiled for your GPU on first use
- Dynamic batching of offline and streaming requests, with length bucketing and sequence packing
  for offline
- CUDA-graph capture of the offline forward, the steady-state streaming encoder and autoregressive
  decoder steps
- Paged KV cache for streaming attention and for autoregressive decoders
- W8A8 int8 and fp8 quantization, online or calibrated with SmoothQuant (`oasr quantize`), plus
  an fp8 KV cache
- FP16 / BF16 / FP32 paths from Turing through Blackwell (SM75–SM120)

**Models and decoding**

- Seven architectures across five decode families: CTC, RNN-T, AED, NAR (CIF) and speech-LLM
- Checkpoints load directly from Hugging Face, WeNet, icefall and FunASR, with no conversion step
- Decoders: CTC greedy and prefix beam, GPU WFST beam search, transducer and AED greedy/beam, and
  CTC+AED rescoring
- Word-level timestamps and confidences across CTC, RNN-T, AED and CIF, each from the model's own
  alignment. Families that have no alignment refuse the request rather than fake one.
- Voice activity detection as its own extension axis: segment long audio at speech boundaries and
  end streaming turns on silence, with a separate VAD model (Silero v5, rebuilt on `oasr.layers`)
  **or** with the ASR model's own per-frame output when none is configured

**Serving**

- A production Rust frontend with an **OpenAI-compatible** HTTP API, a realtime WebSocket and gRPC
- Real-world audio in: MP3, M4A/AAC, FLAC, OGG Vorbis, WAV, AIFF and G.711 telephony, at any sample
  rate
- Prometheus metrics, health and readiness probes, and a Grafana dashboard
- An `oasr` CLI and a Python client, so trying it needs no code

## Supported Models

| Architecture | Registry key   | Decode family                | Offline | Streaming | Source format |
|--------------|----------------|------------------------------|---------|-----------|---------------|
| Conformer (U2/U2++) | `conformer` | CTC (beam / WFST) + CTC/AED rescoring | ✅ | ✅ | WeNet |
| Zipformer    | `zipformer`    | CTC (beam / WFST)            | ✅ | ✅ | icefall |
| Transducer (RNN-T) | `transducer` | Transducer (greedy + beam) | ✅ | ✅ | icefall |
| Nemotron ASR (FastConformer + RNN-T) | `nemotron` | Transducer | ✅ | ✅ | Hugging Face |
| Whisper      | `whisper`      | AED (greedy + beam)          | ✅ | — | Hugging Face |
| Paraformer   | `paraformer`   | NAR / CIF (with timestamps)  | ✅ | — | FunASR |
| Qwen2-Audio (speech-LLM) | `speech_llm` | LLM (token-streaming partials) | ✅ | — | Hugging Face |

The test suite runs against released checkpoints. `oasr models --available` lists them by the
name `--ckpt-dir` and `oasr pull` take: Whisper tiny, large-v3, large-v3-turbo and
distil-large-v3, `nvidia/nemotron-3.5-asr-streaming-0.6b`, `Qwen/Qwen2-Audio-7B-Instruct`,
`funasr/paraformer-zh` and the icefall LibriSpeech Zipformer CTC and transducer releases, each
pinned to the commit it was tested at ([`docs/checkpoints.md`](docs/checkpoints.md#the-catalogue)).
WeNet's LibriSpeech U2++ Conformer is tested from a local copy. See
[`docs/models.md`](docs/models.md) for the decode-family matrix, and
[`docs/architecture.md`](docs/architecture.md) to register an architecture of your own.

---

## Quick Start

```bash
# 1. Install (the CUDA kernels compile for your GPU on first use)
pip install "oasr-server[all]"

# 2. Serve a model by name (`oasr models --available` lists the tested ones);
#    a Hugging Face repository id or a local directory works too
oasr-server --ckpt-dir whisper-tiny

# 3. Transcribe, from another shell
oasr transcribe meeting.mp3
curl -sS http://127.0.0.1:8080/v1/audio/transcriptions -F file=@meeting.mp3 -F model=whisper-1
```

> [!IMPORTANT]
> The package is named `oasr-server` and imports as `oasr`. The `oasr` package on PyPI is an
> **unrelated project**: `pip install oasr` does not install this engine, and it replaces the
> `oasr` command.

The [quickstart](docs/quickstart.md) goes on from here to subtitles, word timestamps and a live
stream. [Install](docs/install.md) has the requirements in full, [deployment](docs/deployment.md)
covers containers, TLS and several GPUs, and [troubleshooting](docs/troubleshooting.md) is
organized by what you see. Questions about GPUs, models, streaming or alternatives are answered
in the [FAQ](docs/faq.md).

### Requirements

- Linux on x86_64.
- An NVIDIA GPU of compute capability 7.5 or newer, Turing through Blackwell. What each
  generation gets is in the [FAQ](docs/faq.md#which-gpus-does-oasr-support).
- An NVIDIA driver that supports CUDA 13: R580 or newer.
- Python 3.10 to 3.13, and PyTorch 2.12, which `pip` installs as a dependency.
- A **CUDA 13 toolkit** (`nvcc`, found through `CUDA_HOME` or `PATH`) and a C++ compiler. OASR
  compiles its CUDA kernels for your GPU the first time each one is used, which takes from
  seconds to a few minutes per kernel family, and caches them in `~/.cache/oasr/jit`
  (`OASR_JIT_DIR` moves it).
- To build from source, also CMake ≥ 3.18, a Rust toolchain and `protobuf-compiler`.

`oasr doctor` checks these on your machine (the driver, the toolkit, the compilers, the GPU, the
compiled extensions) and prints the fix for anything that is missing.

### Install

```bash
pip install oasr-server              # the engine, the server and the CLI
pip install "oasr-server[all]"       # + audio, Hub, tokenizers, fused attention, client libs
```

From source, for development (or from the `oasr-X.Y.Z-src.tar.gz` attached to each
[release](https://github.com/chiendb97/oasr/releases), which includes the CUTLASS headers that
GitHub's own source archives leave out):

```bash
git clone https://github.com/chiendb97/oasr.git && cd oasr
git submodule update --init     # provides 3rdparty/cutlass

# PyTorch first: a source build compiles the _C extension against it
pip install "torch>=2.12,<2.13"

# Editable install — kernels are JIT-compiled on first use
pip install -e .

# Optional extras
pip install -e ".[all]"         # audio + hub + tokenizers + attention + serving
pip install -e ".[audio]"       # soundfile, soxr, librosa
pip install -e ".[kaldifeat]"   # the opt-in kaldifeat feature backend (compiles from source)
pip install -e ".[attention]"   # CuTeDSL fused attention (SDPA fallback without it)
pip install -e ".[serving]"     # client libs for the benchmark scripts
pip install -e ".[wfst]"        # k2 — to build a WFST graph and export it; decoding an .img needs none

# Optional: standalone server binary at rust/target/release/oasr-server
cd rust && cargo build --release
```

### Docker

```bash
docker pull ghcr.io/chiendb97/oasr:0.1.0
docker run --gpus all --rm -p 127.0.0.1:8080:8080 -p 127.0.0.1:50051:50051 \
    -v oasr-cache:/cache ghcr.io/chiendb97/oasr:0.1.0 --ckpt-dir openai/whisper-tiny
```

The image runs `oasr-server`: arguments after the image name are its flags, and with none it
prints its help. It needs an NVIDIA driver that supports CUDA 13 (R580 or newer) and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

- **Keep `/cache`.** Kernels compile the first time each is used and checkpoints download on
  first start; both land in `/cache`, so a named volume (`-v oasr-cache:/cache`) makes every start
  after the first fast. The image is built on the CUDA *devel* image because of that compiler.
- **Local checkpoints**: mount them read-only and point `--ckpt-dir` at the mount,
  `-v /path/to/models:/models:ro … --ckpt-dir /models/whisper-tiny`.
- **Health**: the image's health check polls `/readyz` on port 8080, so it assumes the image's
  `OASR_HTTP_BIND` (`0.0.0.0:8080`). The server runs as UID 1000, not root.
- **Access**: the container listens on every interface, so whoever can reach the published port
  can use the server. Publish it on the loopback (`-p 127.0.0.1:8080:8080`) or set a key
  (`-e OASR_API_KEY=...`); see [serving.md § Access](docs/serving.md#access).

To build it yourself: `docker build -t oasr docker/` installs the latest release from PyPI
(`--build-arg OASR_VERSION=0.1.0` pins one). `docker/Dockerfile.dev` is the development image:
the CUDA toolkit, the locked Python environment, Rust and the debugging tools, with a checkout
mounted at run time ([docs/development_image.md](docs/development_image.md)).

---

## Checkpoints

WeNet, icefall, FunASR, and Hugging Face checkpoints load as-is: the format is auto-detected, and the
tokenizer, feature frontend, and decoding defaults travel with the checkpoint.

| Source format | Architectures                          |
|---------------|----------------------------------------|
| Hugging Face  | `whisper`, `speech_llm`, `nemotron`    |
| WeNet         | `conformer`                            |
| icefall       | `zipformer`, `transducer`              |
| FunASR        | `paraformer`                           |
| OASR native   | any                                    |

```python
from oasr.engine import ASREngine, EngineConfig

# A local directory in any supported format, or a Hugging Face Hub repo id
engine = ASREngine(EngineConfig(ckpt_dir="openai/whisper-tiny"))
```

`oasr-convert <src> <dst>` materializes any supported directory as a native bundle
(safetensors + tokenizer assets) that loads with no format conversion.

See [`docs/checkpoints.md`](docs/checkpoints.md) for detection rules, the converter contract, and the
native format.

---

## Usage

### From the command line

```bash
# Against a running server (see Serving below)
oasr transcribe meeting.mp3
oasr translate  entretien.m4a --language fr
oasr transcribe talk.wav --response-format srt -o talk.srt
oasr transcribe talk.wav --response-format verbose_json --timestamp-granularity word

# Or in-process, no server at all
oasr transcribe meeting.mp3 --ckpt-dir /path/to/checkpoint
```

MP3, M4A, FLAC, OGG Vorbis, WAV, AIFF and G.711 telephony audio all work as-is — no transcoding, and
any sample rate is resampled to the model's.

### From Python

An engine runs in one mode for its lifetime, `EngineConfig.service_mode`: `"streaming"` or
`"offline"`. The default, `"auto"`, picks streaming when the checkpoint and the decode family can
stream and offline otherwise (Whisper, Paraformer, a speech-LLM); `engine.service_mode` says which.

### Offline transcription

```python
import soundfile as sf             # soundfile and soxr: pip install "oasr-server[audio]"
import soxr
from oasr.engine import ASREngine, EngineConfig

engine = ASREngine(EngineConfig(ckpt_dir="/path/to/checkpoint", service_mode="offline"))

# The engine takes waveforms, not files: mono float32 at the model's sample rate
def wav(path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    return audio if rate == engine.sample_rate else soxr.resample(audio, rate, engine.sample_rate)

# Single file
text = engine.transcribe_offline(wav("audio.wav"))

# Batch — dynamic length-bucketed micro-batches
texts = engine.transcribe_offline([wav(p) for p in ("a.wav", "b.wav", "c.wav")])

# Word timings and confidences (offline; the families that cannot align refuse)
from oasr.engine import DecodingOptions

(out,) = engine.transcribe_outputs(
    [wav("audio.wav")], streaming=False, decoding=DecodingOptions(word_timestamps=True)
)
for w in out.words or ():
    print(f"{w.start:6.2f}-{w.end:6.2f}  {w.confidence:.2f}  {w.word}")
```

### Streaming transcription

```python
from oasr.engine import ASREngine, EngineConfig

engine = ASREngine(EngineConfig(ckpt_dir="/path/to/checkpoint", service_mode="streaming"))

# Attached-audio streaming — chunk-by-chunk decode, paged KV cache (`wav` as above)
texts = engine.transcribe([wav(p) for p in ("a.wav", "b.wav", "c.wav")])

# Real-time feed loop
rid = engine.add_streaming_request()
for chunk in mic_chunks():
    engine.feed_chunk(rid, chunk, is_last=False)
    for out in engine.step():
        if not out.finished:
            print("partial:", out.text)
engine.feed_chunk(rid, last_chunk, is_last=True)
final = engine.run()
```

See [`docs/engine.md`](docs/engine.md) for the step loop, batching, and the full `EngineConfig`, and
[`examples/recognize/local_engine.py`](examples/recognize/local_engine.py) for a runnable version of
the above.

### Quantization

```bash
# W8A8 int8 with no calibration (fp8_w8a8 on SM89 and newer)
oasr-server --ckpt-dir /path/to/checkpoint --quantization int8_w8a8

# Calibrated SmoothQuant, written out as a quantized checkpoint
oasr quantize /path/to/checkpoint /path/to/quantized --recipe smoothquant_w8a8 \
    --calib-manifest manifest.jsonl
```

See [`docs/quantization.md`](docs/quantization.md) for the recipes, GPU support and numerics.

---

## Serving

`oasr-server` hosts one in-process `ASREngine` and serves it over HTTP and gRPC. Scale across GPUs
with `--gpus 0,1` (or `all`): one replica process per GPU behind the same ports.

```bash
# --service-mode is `auto` by default: streaming when the checkpoint can stream,
# else offline.  Name `offline` to serve uploads from a checkpoint that can do both.
oasr-server \
    --ckpt-dir /path/to/checkpoint \
    --service-mode offline \
    --http-bind 127.0.0.1:8080 \
    --grpc-bind 127.0.0.1:50051
```

### Endpoints

| Surface | Endpoint                                       | Purpose                                  |
|---------|------------------------------------------------|------------------------------------------|
| HTTP    | `POST /v1/audio/transcriptions`                | **OpenAI-compatible** upload. Any container; `json`/`text`/`srt`/`vtt`/`verbose_json`; word timestamps; SSE with `stream=true`. |
| HTTP    | `POST /v1/audio/translations`                  | The same, translating to English (Whisper-family). |
| HTTP    | `GET /v1/realtime`                             | **WebSocket** streaming transcription.   |
| HTTP    | `POST /v1/speech:recognize`                    | Google-STT-shaped unary; raw body, config in the query string — the fastest HTTP path. |
| HTTP    | `GET /v1/models`                               | Loaded model metadata.                   |
| HTTP    | `GET /healthz` / `/readyz` / `/metrics`        | Liveness, readiness, Prometheus metrics. |
| gRPC    | `oasr.speech.v1.Speech/Recognize`              | Synchronous unary (offline mode).        |
| gRPC    | `oasr.speech.v1.Speech/StreamingRecognize`     | Bidi streaming (streaming mode).         |
| gRPC    | `grpc.health.v1.Health/Check` and `Watch`      | Standard gRPC health checking.           |

`oasr-server` answers anyone who can reach it unless an API key is set (`OASR_API_KEY` or
`--api-key`), and it does not terminate TLS. Keep it on a private network or behind a reverse
proxy; see [`SECURITY.md`](SECURITY.md).

### Point an existing client at it

```bash
curl -sS http://127.0.0.1:8080/v1/audio/transcriptions \
     -F file=@meeting.mp3 -F model=whisper-1
# {"text": "..."}
```

```python
from openai import OpenAI                              # or: from oasr.client import OASRClient
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
client.audio.transcriptions.create(model="whisper-1", file=open("meeting.mp3", "rb")).text
```

Streaming has three transports: the `/v1/realtime` WebSocket (browsers and scripts), the gRPC
`StreamingRecognize` RPC (lowest overhead), and SSE via `stream=true`, for the transcript of an
upload. [`examples/web`](examples/web) is a browser client against the first.

### gRPC streaming

The first inbound message carries `streaming_config.config`, the rest carry `audio_content` (raw PCM).

```bash
grpcurl -plaintext -import-path rust/proto -proto oasr_speech_v1.proto \
        127.0.0.1:50051 oasr.speech.v1.Speech/StreamingRecognize
```

See [`docs/serving.md`](docs/serving.md) for the full CLI, the wire format, per-request decoding
options, and deployment.

---

## Performance

Throughput and latency depend on the model, GPU, batch size, audio length and whether requests
stream, so measure them on your own hardware. `benchmarks.asrbench` reports latency percentiles,
throughput (RTFx) and word error rate together, across offline, streaming and concurrent-load
protocols:

```bash
python -m benchmarks.asrbench run --profile smoke --backend oasr_engine
```

See [`docs/asrbench.md`](docs/asrbench.md) and [`docs/benchmarks.md`](docs/benchmarks.md).

---

## Documentation

Start at the [documentation index](docs/README.md), or the [FAQ](docs/faq.md) for short answers.

| Document                                             | Covers                                                |
|------------------------------------------------------|-------------------------------------------------------|
| [`docs/faq.md`](docs/faq.md)                         | Supported GPUs and models, the OpenAI-compatible API, alternatives |
| [`docs/architecture.md`](docs/architecture.md)       | Engine extension points (the per-axis registries)     |
| [`docs/engine.md`](docs/engine.md)                   | Engine step loop, batching, CUDA Graph capture        |
| [`docs/scheduler.md`](docs/scheduler.md)             | Request scheduling, starvation bounds, micro-batching |
| [`docs/models.md`](docs/models.md)                   | Model contracts, capabilities, the seven architectures |
| [`docs/decoding.md`](docs/decoding.md)               | Decode families, beam search, decoding options        |
| [`docs/kernels.md`](docs/kernels.md)                 | CUDA/CUTLASS layer, the JIT pipeline, the functional API |
| [`docs/quantization.md`](docs/quantization.md)       | W8A8 int8 / fp8, SmoothQuant, `oasr quantize`, the fp8 KV cache |
| [`docs/checkpoints.md`](docs/checkpoints.md)         | Checkpoint resolution, converter contract, native format |
| [`docs/features.md`](docs/features.md)               | Feature frontends, `FeatureSpec`, streaming framing   |
| [`docs/vad.md`](docs/vad.md)                         | Voice activity: detectors, segmentation, endpointing  |
| [`docs/tokenizers.md`](docs/tokenizers.md)           | Tokenizer axis: kinds and `TokenizerSpec`             |
| [`docs/cache_manager.md`](docs/cache_manager.md)     | Paged streaming cache (`BlockPool`, `StreamContext`)  |
| [`docs/ctc_decoder_gpu.md`](docs/ctc_decoder_gpu.md) | GPU CTC decoder, single- and multi-request flows      |
| [`docs/wfst_decoder_gpu.md`](docs/wfst_decoder_gpu.md) | In-tree GPU WFST decoder: k2-parity semantics, kernel pipeline, streaming |
| [`docs/serving.md`](docs/serving.md)                 | Serving frontend, wire format, deployment             |
| [`docs/benchmarks.md`](docs/benchmarks.md)           | Engine, service and accuracy benchmark recipes        |
| [`docs/asrbench.md`](docs/asrbench.md)               | Cross-backend latency, throughput and streaming benchmark suite |
| [`docs/autotuning.md`](docs/autotuning.md)           | Kernel auto-tuning API and cache format               |

---

## Contributing

Contributions are welcome: bug reports, [model requests](https://github.com/chiendb97/oasr/issues/new?template=model_request.yml),
documentation, kernels and new architectures. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) for the
workflow, and open an issue to discuss substantial changes before submitting a pull request.
Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
[`AGENTS.md`](AGENTS.md) has the complete engineering rules, for human contributors and coding
agents alike.

## Citation

If you use OASR in your research, please cite it. GitHub's **Cite this repository** button reads
[`CITATION.cff`](CITATION.cff), or use:

```bibtex
@misc{oasr,
  author       = {Dang, Bao Chien},
  title        = {{OASR}: Open Automatic Speech Recognition},
  year         = {2026},
  howpublished = {\url{https://github.com/chiendb97/oasr}}
}
```

## License

OASR is released under the [Apache License 2.0](LICENSE).
