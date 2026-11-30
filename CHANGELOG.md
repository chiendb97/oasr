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
  WebSocket (`/v1/realtime`) and gRPC (`oasr.speech.v1.Speech`); MP3, M4A/AAC,
  FLAC, Ogg Vorbis, WAV, AIFF and G.711 input at any sample rate; Prometheus
  metrics, health and readiness probes; one replica per GPU with `--gpus`.
- **Tools.** The `oasr` command (`transcribe`, `translate`, `models`, `serve`,
  `convert`, `quantize`, and `tune` and `jit` for the kernel tuning database
  and cache) and a Python client.

### Requirements

- Linux on x86_64, Python 3.10 to 3.13, PyTorch 2.12.
- An NVIDIA GPU of compute capability 7.5 or newer (Turing through Blackwell),
  with a driver that supports CUDA 13 (R580 or newer).
- A CUDA 13 toolkit (`nvcc`) and a C++ compiler at run time, because the
  kernels compile on first use. The container image includes both.

### Known limitations

- `oasr-server` starts in streaming mode. The OpenAI routes need
  `--service-mode offline`, and offline-only models refuse to start without it.
- The first request to use each kernel family compiles it, which takes from
  seconds to minutes. Later runs load it from the cache (`~/.cache/oasr/jit`).
- Long audio needs configuration: Whisper and Qwen2-Audio refuse audio over
  30 s without `--vad-mode segment` or `--long-form`.
- Streaming covers the CTC and transducer models only. Whisper, Paraformer,
  Qwen2-Audio and CTC + AED rescoring are offline-only.
- On Hopper and data-center Blackwell (sm90, sm100), masked attention runs on
  PyTorch SDPA, and the shipped kernel tuning tables cover sm120 only.
- On Turing (sm75) there is no fused attention, int8 W8A8 runs through the
  PyTorch reference path, and there is no fp8.
- Opus, WebM, AMR and Speex input is refused (HTTP 501).
- No contextual biasing (hotwords). `verbose_json` returns one segment, without
  `avg_logprob` or `compression_ratio`. `include[]` is refused, and gRPC
  `audio.uri` is unimplemented.
- `ctc_wfst` accuracy depends on the decoding graph: the search matches k2's,
  but a graph's closed vocabulary and LM weight can make it score below CTC
  prefix beam search.

[0.1.0]: https://github.com/chiendb97/oasr/releases/tag/v0.1.0
