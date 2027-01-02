# Troubleshooting

Organized by what you see. Start with `oasr doctor`: it checks the driver, the
CUDA toolkit, the compilers, the GPU and the compiled extensions, and prints
the fix for whatever is missing.

## Installing

| You see | Cause | Do |
|---|---|---|
| `oasr: command not found`, or `oasr` runs something that is not a speech recognizer | `pip install oasr` installed an unrelated PyPI project of that name | `pip uninstall oasr`, then `pip install oasr-server` |
| `ImportError` on `oasr._C` or `oasr._core` | A source checkout imported before it was built | `pip install -e .` |
| `oasr doctor` says no `nvcc` | No CUDA 13 toolkit on `PATH` or under `CUDA_HOME` | Install the CUDA 13 toolkit (the compiler, not only the runtime), or use the container image |
| `cannot bundle the kernel sources: 3rdparty/cutlass/… missing`, or `oasr doctor` does not find the `CUTLASS headers` | The submodule of a source checkout is not there | `git submodule update --init` |
| A source build fails in `cargo` with errors about `tower` or `indexmap` generics | The build directory is on a filesystem rustc's probes cannot use (NFS) | `export CARGO_TARGET_DIR=/tmp/oasr-target` |
| A source build fails building `opusic-sys` | No CMake or C compiler | Install both; they are required for a source build |
| The server or tests behave like an older version after `git pull` | The compiled extensions are older than the sources | `pip install -e .`; `oasr doctor` reports this |

## Starting the server

| You see | Cause | Do |
|---|---|---|
| The start seems to hang for minutes | It is compiling kernels for your GPU; the log says `compiling CUDA kernel module ...` for each | Wait, or [build them ahead of time](deployment.md#kernels-built-ahead-of-time). The next start uses the cache. Keep `~/.cache/oasr/jit` (in a container, the `/cache` volume) |
| Every start compiles again | The cache is not kept: a container without the `/cache` volume, or `OASR_JIT_DIR` on temporary storage | Mount the volume |
| The log says `kernel family 'gemm': ... using the portable module` (or `'attention': ... using cxx`) | `OASR_DISABLE_JIT=1`, and the tuned kernel for this GPU is not among the precompiled ones. The server is running on the next backend that computes the same thing, more slowly | Build the pinned provider for this architecture (`python -m oasr.aot --arch ...`); for an attention kernel, warm the cache with your model first. `oasr doctor` lists what is on a stand-in ([deployment](deployment.md#kernels-built-ahead-of-time)) |
| `JitDisabledError: kernel module ... is not precompiled` | `OASR_DISABLE_JIT=1` and a kernel no ahead-of-time provider holds for this GPU. The message says why each candidate was passed over: another architecture, or sources that have changed since it was built | Rebuild with `python -m oasr.aot` in the image you run ([deployment](deployment.md#kernels-built-ahead-of-time)); `oasr jit status` lists every module. Or unset the variable and let it compile |
| `no such checkpoint directory: ...` | `--ckpt-dir` is a path that does not exist | Fix the path. The message names the directory it looked for |
| `... is not a directory here, not a name in the catalogue, and not a repository the Hub will give this machine` | A mistyped model name, or a private or gated repository | `oasr models --available` for the names; `hf auth login` or `HF_TOKEN` for a private repository |
| `the checkpoint does not fill 2 of the zipformer model's tensors ...`, and advice to pass `--architecture transducer` | An icefall transducer directory given as a path reads as a Zipformer CTC model, and the server has no `--architecture` flag | Put `{"architecture": "transducer"}` in a file and pass it as `--engine-config`, or convert the directory once with `oasr-convert SRC DST --architecture transducer` ([checkpoints](checkpoints.md#resolution-precedence)) |
| `Address already in use` | Another process holds the port; the server checks before it loads the model | `--http-bind` / `--grpc-bind` with another port |
| `CUDA out of memory` while loading | The model and its caches do not fit beside what else is on the GPU | `nvidia-smi` to see what else is there; a smaller `--max-batch-size`; `--gpu-memory-utilization` |
| `cannot size the paged KV cache from VRAM` | Too little free GPU memory to hold the streaming cache for `--max-batch-size` streams | Free the GPU, lower `--max-batch-size`, or set `--max-num-blocks` |
| A warning that the server is reachable without a key | It is bound beyond the loopback with no `OASR_API_KEY` | Set a key, or bind `127.0.0.1` behind a proxy that authenticates |
| A kernel change has no effect (developers) | A stale kernel cache | `rm -rf ~/.cache/oasr/jit` |

## Requests

Every response has an `x-request-id` header, except the `503` of a server that
is still loading. Send it with a report, or search the server's log for it: the
HTTP and gRPC front-ends write it as `request_id` on their lines for that request.
A realtime session's lines have only the `rid` of each turn
([serving](serving.md#request-ids)).

| Status | You see | Cause | Do |
|---|---|---|---|
| `400` | `unknown field "…"` | A form field the route does not have | Remove it. Fields are acted on or refused, never dropped |
| `400` | `… cannot honour the per-request 'language' option` | The model has no language control: only Whisper, and a Nemotron checkpoint with a language prompt, have one | Do not send `language`. LiveKit's and Pipecat's OpenAI clients send `language: "en"` by default: clear it |
| `400` | `… cannot honour the per-request 'prompt' option` | The model cannot condition on a prompt | `GET /v1/models` lists `request_options` |
| `400` | `the prompt contains a control token` | The prompt text spells a Whisper control token (`<|…|>`) | Remove it from the prompt |
| `400` | on `timestamp_granularities[]` or `response_format=verbose_json` with words | The model does not time words in this mode | `info.word_timings` in `GET /v1/models` |
| `401` | `invalid_api_key` | The server has a key and the request did not send it | `Authorization: Bearer <key>`; the `oasr` command reads `OASR_API_KEY` |
| `400` | `this server is running in streaming mode` | A model that can stream starts in streaming mode, which does not serve uploads | Start it with `--service-mode offline`, or use `/v1/realtime` |
| `404` | `the model "…" does not exist` | `--served-model-name` is set and the request's `model` is not on it | Send a served name; the message lists them |
| `408` | | The request took longer than `--request-timeout-secs` | Raise it, or look at the queue (`/metrics`) |
| `400` | `could not read the uploaded file: …`, or `length limit exceeded` | The upload is over `--max-audio-mib`, or was cut short on its way | Raise the limit or split the audio |
| `413` | `decoded audio is too long (…)` | The audio decodes to more than `--max-audio-seconds`. `/v1/speech:recognize` answers `400` for it | Raise the limit or split the audio |
| close `1009` | `message of … bytes exceeds the …-byte limit`, on `/v1/realtime` | One WebSocket message holds [16 MiB at most](serving.md#get-v1realtime-websocket), whatever `--max-audio-mib` is | Send the audio in smaller messages |
| `413` | from a proxy | The proxy's body limit, not the server's | nginx: `client_max_body_size` ([deployment](deployment.md#tls-and-a-reverse-proxy)) |
| `400` | `unrecognised audio container; …`, or `container decode: …` | A file the server does not decode, such as AMR, WMA or Speex, or one that is damaged | Transcode: `ffmpeg -i in.amr out.wav` |
| `501` | `unsupported codec: …`, or `encoding AMR is not supported` | A container the server reads, around a codec it does not; or an `encoding=` on `/v1/speech:recognize` it has no decoder for (AMR, Speex) | Transcode, as above |
| `500` | `the engine failed request …` | The engine failed that request; the server log has the cause | See [below](#the-engine) |
| `503` | `in-flight … >= cap …` | The engine already has `--max-concurrent-requests` requests or, streaming, as many streams as it has slots (`--max-batch-size`) and `--max-waiting-streams` more | Retry; raise the cap, or add servers |
| `503` | `the server is holding too much audio …`, with `Retry-After` | The server is at `--max-buffered-audio-mib` | Retry |
| `503` | anything else | The server is loading (with `Retry-After`) or draining, or its engine cannot serve | Retry; if it persists, `/readyz` says why |

A transcript that is **wrong** rather than refused:

| You see | Cause | Do |
|---|---|---|
| English text for non-English audio, with Whisper | Language detection is off: `detect_language=0`, or a native bundle converted before detection existed | Send `language`, or convert the bundle again ([upgrading](upgrading.md#whisper-detects-the-language)) |
| A transcript that stops early with `finish_reason: "length"` | The generation cap (`max_new_tokens`) or a streaming cache limit was reached | It is reported, not silent: raise the cap, or see `--max-num-blocks`. On `/v1/realtime` a full cache ends only the turn, and the rest of the audio follows [in the next](serving.md#get-v1realtime-websocket) |
| A stream's transcript falls behind the audio | More live streams than the server forwards per tick | Fewer streams per server, or more servers ([serving.md](serving.md#streaming-throughput-levers)) |
| A subtitle file with one cue for the whole file | The model does not time words | A model that does (`info.word_timings`) |
| A stream's transcript is fluent and wrong | The client sends audio at another sample rate than it declares | Declare the rate you send; the server resamples |

## The engine

`/readyz` answers 503 with a reason when the engine cannot serve. The states,
and what the server does about each, are in
[serving.md § When the engine fails](serving.md#when-the-engine-fails):

| `/readyz` says | Meaning | Do |
|---|---|---|
| loading | The model is loading or kernels are compiling | Wait |
| the device cannot run another kernel | A sticky CUDA error: a device-side assert, a lost GPU. The process exits with status 1 | Let the supervisor restart it; if it recurs, the server log names the kernel, and `nvidia-smi` and `dmesg` (an `Xid`) say whether the GPU itself is failing |
| wedged | Three steps in a row failed for a reason that is the engine's | The log has the exception. A kernel that will not build is the usual cause on a new GPU or toolkit: `oasr doctor` |
| stalled | One step has run longer than `--engine-stall-secs` | Normal on a cold cache (compiling). Otherwise the log shows what the step was doing |

Individual failures that leave the server ready are counted by stage in
`oasr_requests_failed_total{stage}`:

| Stage | Meaning |
|---|---|
| `offline_oom` | The batch did not fit in memory, and neither did this half of it: the engine retries a batch once, as two halves, and forms the ones after it narrower. A request that keeps failing alone is too long for the GPU's free memory |
| `prefill_oom`, `decode_oom` | The decoder's cache did not fit (Whisper, Qwen2-Audio). Not retried: lower `--max-decode-slots` or `--max-new-tokens` |
| `offline_forward`, `decode_step`, `streaming_forward` | The engine failed that request or cohort; the log has the exception |
| `streaming_allocate` | A stream could not be opened; most often its caches did not fit because the pool is full |
| `streaming_turn`, `streaming_finalize` | A stream's turn could not be closed, or its final transcript produced; the log has the exception |
| `offline_prep`, `vad` | The request's own audio could not be prepared |

## Performance

| You see | Cause | Do |
|---|---|---|
| The first request after start is slow | Kernels compile and CUDA graphs are captured on first use | Send a warm-up request before taking traffic |
| Throughput far below a published number | Another process shares the GPU; or a small `--max-batch-size`; or one request at a time (batching needs concurrency) | `nvidia-smi`; load with concurrent clients |
| GPU utilization low while requests queue | A CPU-bound stage: decoding compressed audio, or Python between kernels | `--max-concurrent-decodes`; the stage timings in `/metrics` say where the time goes |
| Memory grows with traffic and then stops | The CUDA-graph caches fill to their bound | Expected |

## Asking for help

`oasr doctor` output (the GPU and the versions), the server's start-up log (its
configuration and memory plan), the request that failed and the log lines with
its `request_id` are what a report needs. Logs do not contain transcripts unless
`--log-transcripts` is set.
