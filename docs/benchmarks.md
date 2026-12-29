# Benchmarks — engine, service, accuracy

This document covers the three top-level harnesses:

| Harness | Measures |
|---|---|
| `run.py --family engine` | In-process `ASREngine` — pure GPU + Python overhead, no IPC, no HTTP/WS. |
| `run.py --family service` | End-to-end `oasr-server` (Rust + HTTP/gRPC + PyO3 dispatcher + engine). |
| `run.py --family accuracy` | WER/CER **and** speed in the same CSV row. |

All three emit the **workload** schema, so an engine row and a service row are
one query apart rather than a CSV-to-JSON join.

For controlled, reproducible measurement across backends — deterministic
workloads drawn from prepared corpora, single-request / batch / closed- and
open-loop load / paced streaming / long-form protocols, resource telemetry,
regression gating and reports — use the ASR inference suite,
[`asrbench.md`](asrbench.md) (`python -m benchmarks.asrbench`). The three
harnesses here remain the per-component tools engine work iterates on. `benchmarks/bench_engine.py`,
`bench_service.py` and `bench_accuracy.py` remain as shims into `run.py`.

Run the first two back-to-back on the same machine for an apples-to-apples
comparison — the engine number is the ceiling, the service number is what real
clients see.

Kernel-level benchmarking is the same CLI with a kernel family selected —
see [`benchmarks/README.md`](../benchmarks/README.md) and the
`/benchmark-kernel` skill.

## Measurement protocol

Three rules, each of which has produced a wrong conclusion when skipped:

1. **Interleave the arms.** A single-order A/B lets the second arm benefit from a
   warm allocator. Report a σ over several iterations, not one run.
2. **Watch issue time against wall time.** At small batch the encoders are
   CPU-issue-bound, and a change that removes GPU work can still make them
   slower.
3. **Verify a fresh JIT hash directory** before trusting a kernel comparison —
   `rm -rf ~/.cache/oasr/jit` after editing a header that the cache key does not
   cover. With `--output <path>.csv` a run also writes `<path>.meta.json`, which
   lists the hash directories in the JIT cache, so this is checkable after the
   fact.

## Setup

1. Install the Python package — this also builds the Rust serving core into
   `oasr._core` and installs the `oasr-server` console script (needs a Rust
   toolchain + `protobuf-compiler` on `PATH`):
   ```bash
   pip install -e ".[audio,serving]"
   ```
   `bench_service.py` reads audio with `soundfile` (`[audio]`) and sends it with
   `httpx` (`[serving]`). No extra installs `transformers` (the accuracy harness's
   normalizers) or `grpcio` and `grpcio-tools` (the gRPC subroutines): install
   what the harness you run needs.

   The engine and accuracy harnesses read audio with `torchaudio`, which decodes
   through `torchcodec` and FFmpeg's shared libraries. PyPI's `torchaudio` wheel
   does not load against torch 2.12. Build it from source against that torch, as
   [`docker/dev/steps/torchaudio.sh`](../docker/dev/steps/torchaudio.sh) does, and
   install `torchcodec` 0.13 beside it, or use the
   [development image](development_image.md), which has all three.

2. Copy `.env.example` to `.env`, edit the paths, then source it:
   ```bash
   cp .env.example .env
   $EDITOR .env
   set -a; source .env; set +a
   ```

   The recipes below assume these env vars are exported:

   | Variable | Purpose |
   |---|---|
   | `CKPT_DIR` | WeNet checkpoint directory (expanded into `--ckpt-dir`; also its default in `bench_accuracy.py`) |
   | `AUDIO_DIR` | Directory of mono 16 kHz `.wav` files (expanded into `--audio-dir`; also the default of `bench_accuracy.py`'s `--audio-root`) |
   | `WAV_DIR` | Audio directory of the shipped LJSpeech manifest (expanded into `--audio-root` in the accuracy recipes) |
   | `SPEECH_LLM_CKPT` | Speech-LLM checkpoint directory (expanded into `--ckpt-dir` in one accuracy recipe) |
   | `SILERO_VAD_DIR` | Default for `--vad-model-dir` (`bench_accuracy.py`) |
   | `OASR_RS_BIN` | Optional override for the `oasr-server` path (`bench_service.py` reads it directly); defaults to the `oasr-server` console script on `PATH`. Set it to `rust/target/release/oasr-server` to measure a cargo build |
   | `NUM_UTTERANCES` | Default for `--num-utterances` (`bench_engine.py`, `bench_service.py`) |
   | `MAX_BATCH_SIZE` | Default for `--max-batch-size` (`bench_engine.py`, `bench_service.py`) |
   | `CONCURRENCY` | Default for `--concurrency` (`bench_service.py`) |
   | `CHUNK_MS` | Default for `--chunk-ms` (`bench_service.py`) |
   | `CHUNK_SIZE` | Optional default for `--chunk-size` (`bench_engine.py`); `.env.example` does not set it |

   The CLI flag still wins when both are given — `.env` sets the default, the
   flag overrides it for a single run.

## Engine benchmark

`bench_engine.py` runs the engine directly — no HTTP, no IPC, just
`transcribe_offline(...)` calls, `add_streaming_request` / `feed_chunk` / `run` for
streaming, and `add_request` / `step` for the per-family offline subroutines. Use
it to characterise the GPU + Python ceiling.

Template — substitute the bracketed placeholders, or drop a sizing flag
to pick up the matching `.env` default (CLI flag still wins when both are
given; `--ckpt-dir` and `--audio-dir` are required):

```bash
python benchmarks/run.py --family engine \
    --ckpt-dir [CKPT_DIR] \
    --audio-dir [AUDIO_DIR] \
    --subroutine [SUBROUTINE] \
    --max-batch-size [MAX_BATCH_SIZE] \
    --num-utterances [NUM_UTTERANCES] \
    --chunk-size [CHUNK_SIZE] \
    --dtype [float16|bfloat16|float32] \
    --cuda-graphs [on|off]
```

`--subroutine` is one of `offline`, `streaming`, `offline_wfst`, `streaming_wfst`,
`offline_packing`, `offline_length_batch`, or one of the per-family
`transducer_offline`, `transducer_streaming`, `paraformer_offline`,
`rescoring_offline`, `aed_offline` and `llm_offline`, which record nothing for a
checkpoint of another decode family. An offline run needs a batch size and a
streaming run a chunk size, from the flag or the environment; without one it
measures a built-in sweep over at most 10 utterances.

Concrete invocations with `.env` sourced:

```bash
# Offline — length-sorted batches
python benchmarks/run.py --family engine \
    --ckpt-dir "$CKPT_DIR" --audio-dir "$AUDIO_DIR" \
    --subroutine offline \
    --max-batch-size "$MAX_BATCH_SIZE" \
    --num-utterances "$NUM_UTTERANCES"

# Streaming — interleaved chunk-by-chunk decode, paged KV cache
python benchmarks/run.py --family engine \
    --ckpt-dir "$CKPT_DIR" --audio-dir "$AUDIO_DIR" \
    --subroutine streaming --chunk-size 16 \
    --max-batch-size "$MAX_BATCH_SIZE" \
    --num-utterances "$NUM_UTTERANCES"

# WFST decoding (in-tree GPU decoder) — pass the lang dir (contains HLG.pt;
# words.txt beside it provides the word table) or a direct .img/.pt path.
# The HLG.pt is exported to a cached .img next to it on first use.
# Streaming is the same with --subroutine streaming_wfst --chunk-size 16.
python benchmarks/run.py --family engine \
    --ckpt-dir "$CKPT_DIR" --audio-dir "$AUDIO_DIR" \
    --wfst-path /path/to/lang_bpe \
    --subroutine offline_wfst \
    --max-batch-size "$MAX_BATCH_SIZE" \
    --num-utterances "$NUM_UTTERANCES"

# CUDA-Graph toggle — captured (default) vs eager for profiling
python benchmarks/run.py --family engine \
    --ckpt-dir "$CKPT_DIR" --audio-dir "$AUDIO_DIR" \
    --subroutine streaming --chunk-size 16 --cuda-graphs off

# Export the results to CSV (without --subroutine a run measures `offline`)
python benchmarks/run.py --family engine \
    --ckpt-dir "$CKPT_DIR" --audio-dir "$AUDIO_DIR" \
    --output engine_results.csv
```

The output is one block per measured configuration:

```
[PERF] offline                      :: median time 1024.0 ms; std 87.0 ms
         RTFx=13048.83  1951.00 utts/s  audio=13362.0s
         quant=none  weights=…MiB  peak_alloc=…MiB
```

`RTFx` is `audio_seconds / wall_seconds` — higher is faster — and means the same
thing in every harness.

Throughput / RTFx here represent the **GPU + scheduler ceiling** for this batch /
chunk-size config.

## Service benchmark

`bench_service.py` auto-spawns `oasr-server` (resolved via `$OASR_RS_BIN`, then
the `oasr-server` console script on `PATH`), waits for `/readyz`, drives it with
the chosen subroutine — the whole set once untimed (`--warmup-requests`), then
timed — and shuts it down on exit. Use it to measure the gap closed (or not) by
Rust + HTTP/gRPC.

Template — substitute the bracketed placeholders, or drop a sizing flag
to pick up the matching `.env` default (CLI flag still wins when both are
given; `--audio-dir` is required, and `--ckpt-dir` unless `--server-url` names a
running server):

```bash
python benchmarks/run.py --family service \
    --ckpt-dir [CKPT_DIR] \
    --audio-dir [AUDIO_DIR] \
    --subroutine [offline|grpc_offline|grpc_streaming] \
    --num-utterances [NUM_UTTERANCES] \
    --concurrency [CONCURRENCY] \
    --max-batch-size [MAX_BATCH_SIZE] \
    --chunk-ms [CHUNK_MS] \
    --wire-encoding [f32_le|i16_le|wav] \
    --realtime [0|1] \
    --dtype [float16|bfloat16|float32]
```

Concrete invocations with `.env` sourced:

```bash
# Offline (HTTP POST /v1/speech:recognize) — i16_le default (halves wire bytes)
python benchmarks/run.py --family service \
    --ckpt-dir "$CKPT_DIR" --audio-dir "$AUDIO_DIR" \
    --subroutine offline \
    --num-utterances "$NUM_UTTERANCES" \
    --concurrency "$CONCURRENCY" \
    --max-batch-size "$MAX_BATCH_SIZE" \
    --wire-encoding i16_le

# Same, explicit f32_le baseline for comparison
python benchmarks/run.py --family service \
    --ckpt-dir "$CKPT_DIR" --audio-dir "$AUDIO_DIR" \
    --subroutine offline \
    --num-utterances "$NUM_UTTERANCES" \
    --concurrency "$CONCURRENCY" \
    --max-batch-size "$MAX_BATCH_SIZE" \
    --wire-encoding f32_le

# WFST decoding end to end (server runs the in-tree GPU WFST decoder):
# --fst-path takes a prebuilt .img or a k2 HLG.pt (exported + cached on first
# use); the words.txt beside it provides the word table. Works for the
# grpc_offline / grpc_streaming subroutines the same way.
python benchmarks/run.py --family service \
    --ckpt-dir "$CKPT_DIR" --audio-dir "$AUDIO_DIR" \
    --subroutine offline \
    --decoder-type ctc_wfst \
    --fst-path /path/to/lang_bpe/HLG.pt \
    --num-utterances "$NUM_UTTERANCES" \
    --concurrency "$CONCURRENCY" \
    --max-batch-size "$MAX_BATCH_SIZE"

# Streaming (gRPC StreamingRecognize) — no realtime pacing for max-rate test
python benchmarks/run.py --family service \
    --ckpt-dir "$CKPT_DIR" --audio-dir "$AUDIO_DIR" \
    --subroutine grpc_streaming --realtime 0 \
    --num-utterances "$NUM_UTTERANCES" \
    --concurrency "$CONCURRENCY" \
    --max-batch-size "$MAX_BATCH_SIZE" \
    --chunk-ms "$CHUNK_MS"

# Streaming under live-mic pacing (each chunk waits chunk-ms wall-time)
python benchmarks/run.py --family service \
    --ckpt-dir "$CKPT_DIR" --audio-dir "$AUDIO_DIR" \
    --subroutine grpc_streaming --realtime 1 \
    --num-utterances "$NUM_UTTERANCES" \
    --concurrency "$CONCURRENCY" \
    --chunk-ms "$CHUNK_MS"

# Unary gRPC (Recognize) — same args, different subroutine
python benchmarks/run.py --family service \
    --ckpt-dir "$CKPT_DIR" --audio-dir "$AUDIO_DIR" \
    --subroutine grpc_offline \
    --num-utterances "$NUM_UTTERANCES" --concurrency "$CONCURRENCY"
```

`--wire-encoding` applies to the HTTP `offline` subroutine only; the gRPC ones
always send 32-bit float PCM.

The summary block reports `requests`, `wall`, `audio`, RTF (audio_s / wall_s),
throughput, latency percentiles, and (streaming only) `first-partial` time +
partials per request. The numbers below only illustrate the **format**:

```
grpc-streaming (StreamingRecognize, chunk=640ms):
  requests   ok=2000  rejected=0  fail=0
  wall       27.71 s
  audio      13362.03 s
  RTF        482.29x   (audio_seconds / wall_seconds — higher is faster)
  throughput 72.19 req/s
  latency    mean=871 ms  p50=604  p90=1647  p95=2475  p99=5412  max=6044
  first-partial   mean=270 ms  p50=132  p95=599
  partials/req    mean=10.8
```

## Accuracy benchmark

`benchmarks/bench_accuracy.py` is the accuracy counterpart: manifest-driven
WER/CER with RTFx, throughput, p50 and p99 **in the same CSV row**, so accuracy
and speed are visible together.

```bash
# Build a manifest from a corpus (audio is not shipped with the repo)
# --transcripts is an `id|text` index or a CSV with a header; without it the text
# is read from the .txt or .lab file beside each .wav.
python benchmarks/bench_accuracy.py \
    --build-manifest benchmarks/manifests/my_corpus.jsonl \
    --audio-root "$AUDIO_DIR" --transcripts /path/to/metadata.csv

# Measure
python benchmarks/run.py --family accuracy \
    --ckpt-dir "$CKPT_DIR" --manifest benchmarks/manifests/my_corpus.jsonl \
    --output accuracy.csv
```

- WER is the **corpus** rate (total errors / total reference words), with
  Whisper `EnglishTextNormalizer` semantics — `oasr/testing/wer.py`.
- Manifests under `benchmarks/manifests/` ship **without audio**; build one for
  your local corpus with `--build-manifest`.
- `--build-manifest` unwraps `(...)`, because the English normalizer deletes
  bracketed spans while a reader speaks them aloud. Skipping that step is pure
  measurement error.
- `oasr/testing/accuracy.py` holds the manifest and transcribe helpers shared
  with the CI accuracy gate (`tests/accuracy/test_accuracy.py`, reference rates in
  `ci/wer-reference.json`).
- A request the engine fails (`finish_reason="error"`: an out-of-memory
  micro-batch, or a prefill that could not reserve its KV) is **counted, not
  scored**. The row's `requests_failed` column holds the count, the log names
  the error stages, the error-rate cells stay empty, and the table prints
  `FAILED` in place of the rate. Scored as empty transcripts, such a batch once read as 94 % WER. Lower
  `--max-batch-size` and re-run. A request that only the untimed warm-up pass
  lost is reported as a `[WARN]` line, and the row is still scored.
- `--decode-option k=v` (repeatable) reaches the decode family's own knobs, and
  the CSV carries them, so two rows that differ only by an option stay tellable
  apart. This is how a storage or capture path is checked *at corpus scale*
  rather than tensor by tensor:

  ```bash
  python benchmarks/bench_accuracy.py --ckpt-dir "$SPEECH_LLM_CKPT" \
      --manifest benchmarks/manifests/ljspeech_200.jsonl --audio-root "$WAV_DIR" \
      --dtype bfloat16 --decode-option kv_storage=dense --decode-option step_graphs=0
  ```

  An entry in `ci/wer-reference.json` may pin the same options, which the `llm*`
  rows do for their prompt: for a speech-LLM the prompt is part of the decode
  configuration, and changing it moves the WER with no defect behind it.
- `--vad-mode` and `--vad-backend` are sweep axes too, with `--vad-model-dir`
  and a repeatable `--vad-option k=v`; the cell is a CSV column and each row
  gets its own `--save-transcripts` file, so "did the transcript change?" is a
  `diff`:

  ```bash
  python benchmarks/bench_accuracy.py --ckpt-dir "$CKPT_DIR" \
      --manifest benchmarks/manifests/ljspeech_200.jsonl --audio-root "$WAV_DIR" \
      --vad-mode off segment --vad-backend energy silero
  ```

  A corpus of **short** utterances measures almost nothing here: the splitter
  declines to cut audio one padded span already covers, so `segment` scores
  identically to `off` — a useful negative control, not evidence that
  segmentation works. Verify that on long-form audio, and read the segment
  count and the seconds dropped beside the rate. The harness reports neither: they
  are `oasr_engine_vad_segments_total` and `oasr_engine_audio_seconds_skipped_total`
  on a server's `/metrics`.

## Notes

- The spawned server's `--service-mode` is **auto-derived** from
  `--subroutine` (offline / grpc_offline → `offline`; grpc_streaming →
  `streaming`). A run measures one subroutine.
- An **explicit-only architecture needs `--architecture`** (e.g.
  `--architecture transducer`): the harness passes it to the spawned server
  through `--engine-config`. Without it an icefall pruned-RNNT directory sniffs
  as `zipformer` and the server refuses to load it.
- gRPC requests carry **no `language_code`** unless `--language-code` is given.
  Only a model with a language control (Whisper, a Nemotron checkpoint with a
  language prompt) accepts one; the others reject it at admission. Pass
  `--language-code en-US` to name the language to Whisper.
- The client is **one asyncio process** (unary request bodies are encoded before
  the clock starts, stream chunks as they are sent). On a fast model it, not the
  server, is the ceiling — about 2,400x RTFx over HTTP on an RTX 5090 against a
  server that sustains several times that. To measure the server itself, drive it
  from several client processes. Clients that reconnect in bursts also need the
  server's `--listen-backlog` (default 4096): past the accept queue each new
  connection waits out a 1 s SYN retransmit.
- `--num-workers > 1` is rejected — `oasr-server` is one process per GPU.
  For multi-GPU, start the server with `--gpus 0,1` and point the bench at it
  with `--server-url` (and `--grpc-bind` for the gRPC subroutines), or launch N
  `oasr-server` processes with distinct `--http-bind`/`--grpc-bind` +
  `CUDA_VISIBLE_DEVICES`.
- Wire encoding `i16_le` halves the HTTP bytes vs `f32_le`. Server-side
  decode (`oasr-asr::decode_raw_pcm`) widens i16 back to f32 by dividing by
  32768, matching the bench's scale-by-32767 encode (one count short of
  saturation at ±1.0).
- For Nsight-Compute kernel profiling, see `benchmarks/run.py --profile` and
  the `/benchmark-kernel` skill.
- Point-in-time results — engine, serving, decoders and kernels — live under
  the gitignored `.artifacts/` (`engine_perf.md`, `serving_perf.md`,
  `decoder_perf.md`, `fmha_tuning.md`, `gemm_tuning.md`, `profiling_report.md`).
  Record new measurements there, not in this file.
