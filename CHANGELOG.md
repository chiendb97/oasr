# Changelog

All notable changes to OASR are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a minor
release may change the Python API, the configuration and the serving flags.

## [0.1.0] - Unreleased

The first release. It ships as source on GitHub, as `oasr-server` on PyPI
(imported as `oasr`), and as a container image.

### Added

- **Models.** Seven architectures served from one engine: WeNet Conformer
  (U2/U2++), icefall Zipformer (CTC) and Zipformer transducer (RNN-T), NVIDIA
  Nemotron ASR (FastConformer + RNN-T), Whisper, FunASR Paraformer and
  Qwen2-Audio. WeNet, icefall, FunASR and Hugging Face checkpoints load as
  released; `oasr-convert` writes them out in OASR's native safetensors format.
- **Decoding.** Five decode families: CTC (greedy, GPU prefix beam search, GPU
  WFST beam search), transducer (greedy and beam), attention encoder-decoder
  (greedy and beam), non-autoregressive CIF and speech-LLM, plus CTC + AED
  rescoring. Word timestamps and confidences for CTC, RNN-T, AED and CIF.
- **Streaming.** Chunked streaming recognition for the CTC and transducer
  models, with a paged attention cache and dynamic batching of concurrent
  streams.
- **Voice activity detection.** Silero VAD v5 or the ASR model's own output
  segments long audio and ends streaming turns.
- **Kernels.** CUDA and CUTLASS kernels for GEMM, attention, normalization,
  convolution, feature extraction and decoding, compiled for the GPU on first
  use and cached. CUDA-graph capture of the offline forward, the streaming
  encoder and autoregressive decoder steps.
- **Quantization.** W8A8 int8 and fp8, online or calibrated with SmoothQuant
  (`oasr quantize`), and an fp8 KV cache for autoregressive decoders.
- **Serving.** `oasr-server`, a Rust front-end with an OpenAI-compatible HTTP
  API (`/v1/audio/transcriptions`, `/v1/audio/translations`), a realtime
  WebSocket (`/v1/realtime`) that speaks OpenAI's realtime transcription
  session -- its nested and flat session shapes, ids on every event, any number
  of turns per connection, server-side turn detection on streaming models --
  and gRPC (`oasr.speech.v1.Speech`); MP3, M4A/AAC,
  FLAC, Ogg Vorbis, Opus (Ogg and WebM, as a browser records it), WAV, AIFF
  and G.711 input at any sample rate; Prometheus
  metrics, health and readiness probes; one replica per GPU with `--gpus`.
- **Requests.** A request field is acted on or refused by name, never read and
  dropped: an unknown form field, a `prompt` or `language` the model cannot
  take, and speaker labels are `400`. `GET /v1/models` lists what the loaded
  model acts on (`request_options`, `word_timings`). SRT and VTT subtitles and
  `verbose_json` segments (`timestamp_granularities[]=segment`) are cut from
  word timings into cues of at most 7 s and two lines.
- **Whisper.** The language of unlabelled audio is detected and returned
  (`verbose_json` `language`); `prompt` conditions the transcript as in
  OpenAI's API.
- **Access.** The server listens on the loopback unless told otherwise
  (`--http-bind`, `--grpc-bind`; the container image listens on every
  interface). `OASR_API_KEY` / `--api-key` requires a key on every route but
  the probes: `Authorization: Bearer` over HTTP and WebSocket, `authorization`
  metadata over gRPC. Logs carry a transcript's length, not its text
  (`--log-transcripts` to change that). `--max-buffered-audio-mib` bounds the
  audio held across all requests, and an upload that does not fit is refused
  with `503` and `Retry-After` before it is read.
- **Failure handling.** A request that fails is answered on its own: so is a
  stream that cannot be opened, have a turn closed or be finalized. An offline
  batch that runs out of memory is run again as two halves, and the batches
  after it are formed narrower until they run clean. A graph cache that a
  capture's out-of-memory turned off gives back the graphs it held. An engine
  whose GPU can no longer run kernels (a device-side assert, a lost device) is
  detected by a probe, its requests in flight are answered with an error, and
  the server exits with a failure status so a supervisor restarts it; an
  engine that fails every step, or hangs in one, stops reporting ready.
- **Documentation.** A quickstart, and install, deployment (containers, TLS
  behind a proxy, several GPUs, Kubernetes), troubleshooting and upgrading
  pages. The model list and the GPU table are written from the code, and
  `GET /openapi.json` describes the HTTP routes.
- **Model catalogue.** `oasr models --available` lists the checkpoints OASR is
  tested with, and `oasr pull <name>` downloads one: the files the engine
  reads, at the commit it was tested at. `--ckpt-dir` takes the same names. A
  path that does not exist is refused instead of being sent to the Hub as a
  repository id, and a native bundle records its source, licence and the
  version that wrote it.
- **Tools.** The `oasr` command (`transcribe`, `translate`, `models`, `pull`,
  `serve`, `convert`, `quantize`, `doctor`, and `tune` and `jit` for the kernel
  tuning database and cache) and a Python client. `oasr doctor` checks the driver, the
  CUDA toolkit, the compilers, the GPU and the compiled extensions, and prints
  the fix for whatever is missing; `oasr-server` runs the toolchain half when it
  starts.

### Requirements

- Linux on x86_64, Python 3.10 to 3.13, PyTorch 2.12.
- An NVIDIA GPU of compute capability 7.5 or newer (Turing through Blackwell),
  with a driver that supports CUDA 13 (R580 or newer).
- A CUDA 13 toolkit (`nvcc`) and a C++ compiler at run time, because the
  kernels compile on first use. The container image includes both.

### Known limitations

- One mode per server. `--service-mode auto` (the default) starts a checkpoint
  that can stream in streaming mode and one that cannot (Whisper, Paraformer,
  Qwen2-Audio) in offline mode. The OpenAI upload routes need an offline engine,
  so a model that can do both serves them only with `--service-mode offline`.
- The first use of each kernel family compiles it, which takes from seconds to
  minutes; the log names each module as it is built. Later runs load it from
  the cache (`~/.cache/oasr/jit`).
- Streaming covers the CTC and transducer models only. Whisper, Paraformer,
  Qwen2-Audio and CTC + AED rescoring are offline-only.
- On data-center Blackwell (sm100), masked attention runs on PyTorch SDPA. The
  shipped kernel tuning tables cover Hopper (sm90) and sm120 only; other GPUs
  choose kernels by heuristic.
- On Turing (sm75) there is no fused attention, int8 W8A8 runs through the
  PyTorch reference path, and there is no fp8.
- AMR and Speex input is refused (HTTP 501).
- On `/v1/realtime`, a session's `language` is refused by a model that has no
  language control (the Conformer and Zipformer CTC and transducer models).
  LiveKit's and Pipecat's OpenAI clients send `language: "en"` by default: clear
  it on the client for those models. Server-side turn detection needs a
  streaming model; `threshold` and `prefix_padding_ms` are engine-level.
- One API key for the whole server, and no TLS: per-user access and encryption
  belong to a proxy in front of it.
- No contextual biasing (hotwords). `verbose_json` has no `avg_logprob` or
  `compression_ratio`, and a model that does not time words gets one segment
  and one subtitle cue. `include[]` is refused, and gRPC `audio.uri` is
  unimplemented.
- Whisper is decoded once: there is no temperature fallback for a transcript
  that loops. A Whisper bundle converted to the native format by an earlier
  build keeps decoding unlabelled audio as English and refuses `prompt` until
  it is converted again.
- `ctc_wfst` accuracy depends on the decoding graph: the search matches k2's,
  but a graph's closed vocabulary and LM weight can make it score below CTC
  prefix beam search.

[0.1.0]: https://github.com/chiendb97/oasr/releases/tag/v0.1.0
