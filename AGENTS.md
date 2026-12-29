# AGENTS.md

**OASR** (Open Automatic Speech Recognition) is a high-performance CUDA inference
framework for ASR. It serves seven encoder architectures across five decode
paradigms — CTC, transducer (RNN-T), AED, non-autoregressive CIF, and speech-LLM
— from one engine, with custom CUDA/CUTLASS kernels exposed to Python via TVM-FFI
JIT compilation and a Rust HTTP/gRPC serving front-end. Voice activity detection
is an eighth registry axis on top of it, usable with or without a separate VAD
model; quantization (W8A8 int8 and fp8, SmoothQuant) is the ninth.

- User-facing overview and quick start: [`README.md`](README.md)
- Stable technical documentation: [`docs/`](docs/README.md)
- Point-in-time results, issues and investigations: a gitignored `.artifacts/`
  working directory, never cited from here (see rule 12)

---

> If a `CLAUDE.local.md` file exists alongside this file, read and respect it — it contains developer-specific overrides that supplement this shared guidance.

---

## Rules (read first)

1. **Never edit the engine core to add a variant.** Every extension lands through
   a registry — subclass a base, register under a name, select by configuration.
   There are nine such axes; see [Architecture](#architecture).
2. **Models are built from `oasr.layers`, never from bare `nn.Linear` /
   `nn.LayerNorm` / `nn.Embedding` / `nn.Conv*`.** `tests/models/test_layer_waist.py`
   enforces this and fails on a newly registered architecture that has no tiny
   config to check.
3. **A missing kernel must be declared, not routed around.** `oasr.layers._backend`
   distinguishes *out of scope* (CPU/fp32), *a declared kernel gap*
   (`KERNEL_GAPS` — or the call raises), and *a performance choice*. A silent
   reroute to torch makes a missing kernel invisible.
4. **The output tensor is the first parameter** of every TVM-FFI launcher.
5. **Do not run `cargo build/test --workspace`**, and run cargo from `rust/`, not
   the repo root. See [Rust workspace](#rust-workspace).
6. **Do not add a `pull_request` trigger to `.github/workflows/test-gpu.yml`** —
   the repo is public and that workflow runs on a self-hosted runner.
7. **Never read a gating environment variable directly in a test.** Declare the
   asset in `tests/assets.py` and gate through `assets.require(...)` /
   `@pytest.mark.requires_assets(...)`, so every skip is counted and reported.
   What a present asset holds (a file count, a sub-path) goes through
   `assets.require_wavs(n)` / `assets.require_contents(...)`, never a bare
   `pytest.skip`.
8. **Run the tests and the benchmarks with the checkpoints exported.** Start every
   session with `set -a; source .env; set +a` (copy `.env.example` if you have no
   `.env`); every command in this file assumes it. The dangerous half is silent:
   without the assets the real-checkpoint tests **skip** and the suite still exits
   0, so a green run says nothing about the architecture you changed. A benchmark
   is louder — it refuses (`--ckpt-dir is required`) — but its *sizing* comes from
   `.env` too (`$NUM_UTTERANCES`, `$MAX_BATCH_SIZE`, `$CONCURRENCY`, `$CHUNK_MS`
   are argparse defaults), so a missing one changes the measurement without
   saying so. Then *read* the `external assets:` table pytest prints at the end of
   the run: the asset covering your change must say `ok`, not `MISSING`. Use
   `--strict-assets` to make a missing one fail instead of skip. A kernel, layer
   or model change is not validated until it has been run this way.
9. **Per-decode-family knobs go on the strategy's `options_cls`, not on
   `EngineConfig`.** Engine-level knobs (tick budget, decode slots, KV budget)
   stay on `EngineConfig`. Per-*request* knobs go on `DecodingOptions`, and one
   that changes *what is decoded* or that a caller will look for in the response
   must be declared (`selective_options` / `word_timing_modes`) so a family
   without it rejects rather than ignores.
10. **Never let a fully masked K-tile become the carried `row_max`.** The online
    softmax's empty-row clamp (`row_max == -inf` → 0) must stay *local to the
    tile*: stored, the running max becomes `max(0, m)`, `P` loses `max(P) == 1`,
    and the fp16 cast before `P @ V` flushes the row to zero. That is what made
    `-inf` in `attn_bias` wrong beside a large finite bias; fixed and pinned by
    `tests/kernels/test_fmha.py::TestInfiniteMaskFloorWithALargeBias`.
11. **Never branch kernel dispatch on CUDA-graph capture state.** A
    capture-dependent branch makes the graph pick a different kernel than eager,
    and the resulting one-ulp difference has changed decoded tokens.
12. **Keep transient material out of `CLAUDE.md` and `README.md`, and do not
    cite `.artifacts/` from them.** Benchmark numbers, known issues,
    investigations and experiment results go in the gitignored `.artifacts/`;
    a fresh clone does not have those files, so a pointer to one is a dead link.
13. **Never advance a stream past frames the encoder did not see without
    resetting its cache and position.** Both streaming backends assume every
    chunk is contiguous in encoder-frame time — the paged one advances
    `req.offset` only on a forward, and the encoder's positions derive from it. Skipping a
    silent chunk tells the encoder "this immediately follows the last one", so
    non-adjacent audio is spliced at contiguous relative positions and the conv
    cache carries left context across a gap that no longer exists. The primitive
    that makes it sound is `StreamingEncoderBackend.reset`, which rewinds
    *both* halves in one call — halving it is the trap, because either half
    alone still produces a transcript. `vad.mode="segment"` in streaming is the
    only caller; a reset also cuts the decoder's context, so the turn is closed
    and folded into the stream's running transcript, and the *model* clock
    (`req.offset`) restarts while the *reporting* clock
    (`req.stream_time_offset`) does not. Same family as rules 10 and 11: a silent
    state error whose output stays plausible. Pinned bit-exactly, against a fresh
    stream fed the same chunks, by
    `tests/engine/test_streaming_backend.py::TestBackendReset`.
14. **A speech detector declares what its signal can resolve.** The ASR-derived
    signals are peaky — measured on read speech, only ~15 % of CTC frames clear
    `p=0.5` and in-word blank runs reach 840 ms — so
    `VadSpec.min_silence_floor_ms` exists and the engine raises a preset to meet
    it. A detector registered without one gets a 100 ms minimum silence applied
    to a spike train, and one utterance becomes dozens of segments. See
    [`docs/vad.md`](docs/vad.md).
15. **Do not commit or push unless asked.** Create the branch and the files, then
    hand off.
16. **Run the applicable lint checks after every modification.** Do not defer
    lint validation until the end of the task. For Python edits, run
    `black --check`, `isort --check-only`, and `ruff check` on the changed files.
    For Rust edits, run `cargo fmt --check` and
    `cargo clippy --all-targets -- -D warnings` from `rust/`; lint `oasr-core`
    separately with `cargo clippy -p oasr-core --lib -- -D warnings` when it is
    affected (never use `--workspace`). Run `git diff --check` after every edit,
    including documentation and configuration changes. Fix any lint failures
    introduced by the modification and rerun the checks before proceeding.

---

## Common commands

Every test and benchmark row below assumes the checkpoints are exported first
(rule 8). `pytest` does **not** read `.env` itself.

```bash
set -a; source .env; set +a          # cp .env.example .env first, and edit the paths
```

| Task | Command |
|---|---|
| Editable install | `pip install -e .` |
| Install everything | `pip install -e ".[all]"` |
| Run all Python tests | `pytest tests/` |
| Run them the way CI does | `pytest $(python ci/gpu_suites.py --paths <family>) --strict-assets` (`--list` for the family names) |
| One test file / function | `pytest tests/kernels/test_conv.py::TestDepthwiseConv1D -v` |
| Skip slow tests | `pytest tests/ -m "not slow"` |
| Engine concurrency stress (opt-in) | `pytest tests/engine/test_concurrent.py -m concurrent -v` |
| Format Python | `black oasr/ tests/ benchmarks/ scripts/ ci/` then `isort` the same paths |
| Lint Python | `ruff check oasr/ tests/ benchmarks/ scripts/ ci/` |
| Type check (ratchet) | `python scripts/mypy_ratchet.py` |
| Stable Python API agrees with its record | `python scripts/public_api.py` (`--update` records a change that is meant; a removal needs a `Deprecation` in `oasr/_api.py`) — see [`docs/api_stability.md`](docs/api_stability.md) |
| Release metadata agrees (version, CUDA archs, Python classifiers) | `python scripts/check_release_metadata.py` |
| Third-party licenses | `cd rust && cargo deny check licenses` · `python scripts/third_party_licenses.py` regenerates `THIRD_PARTY_LICENSES.md` |
| Release wheels (manylinux, as CI builds them) | `python -m build --sdist` then `ci/wheels/build.sh` in the manylinux image · `python ci/wheels/check_wheel.py dist/*.whl` — see [`docs/releasing.md`](docs/releasing.md) |
| Development image (toolchains only; the checkout is mounted) | `docker build -f docker/Dockerfile.dev -t oasr-dev:local .` · `docker run --rm --gpus all oasr-dev:local oasr-dev-validate --gpu` · re-lock its Python with `docker/dev/lock.sh` — see [`docs/development_image.md`](docs/development_image.md) |
| Source tarball (the repo + the pinned CUTLASS headers, reproducible) | `ci/release/source_tarball.sh [REF] [OUTDIR]` · notes: `python scripts/release_notes.py X.Y.Z` |
| Format C++/CUDA | `clang-format -i csrc/**/*.cu csrc/**/*.h csrc/**/*.cpp` — **`csrc/` only**, never `include/` (see below) |
| Rust build / test / lint | `cd rust && cargo build --release && cargo test && cargo clippy --all-targets -- -D warnings` |
| Serve a checkpoint | `oasr-server --ckpt-dir <dir> --service-mode offline --http-bind 127.0.0.1:8080 --grpc-bind 127.0.0.1:50051` |
| Convert a checkpoint | `oasr-convert <src> <dst>` |
| Quantize a checkpoint (SmoothQuant W8A8) | `oasr quantize $CKPT_DIR <dst> --recipe smoothquant_w8a8 --calib-manifest $LIBRISPEECH_DEV_DIR/manifest.jsonl` |
| Serve int8 without calibration | `oasr-server --ckpt-dir <dir> --quantization int8_w8a8` · `EngineConfig(quantization="int8_w8a8")` (`fp8_w8a8` on sm89+) |
| Quantize convolutions too (calibrated static scale) | `oasr quantize $CKPT_DIR <dst> --recipe smoothquant_w8a8_fused --module-types linear,pointwise_conv,conv2d --calib-manifest ...` |
| An fp8 KV cache for an AR decoder | `oasr-server --ckpt-dir <dir> --quantization-option kv_cache=fp8_e4m3` · `EngineConfig(quantization={"kv_cache": "fp8_e4m3"})` |
| Transcribe (server / in-process) | `oasr transcribe audio.mp3` · `oasr transcribe audio.mp3 --ckpt-dir <dir>` |
| Word timestamps | `oasr transcribe audio.mp3 --response-format verbose_json --timestamp-granularity word` |
| Compile kernels ahead of time (the `nvcc` modules need no GPU) | `python -m oasr.aot --out-dir <dir> --arch "9.0a 12.0a"` (`--portable` adds the multi-architecture modules, `--list` prints the set; the CuTe-DSL kernels are added on a GPU of the architecture being built for, `--no-cute-dsl` leaves them out) · run on it with `OASR_AOT_DIR=<dir>`, and `OASR_DISABLE_JIT=1` to forbid compiling |
| Move CUTLASS (headers + `nvidia-cutlass-dsl`) to another release | the pins and the order of checks are [`docs/kernels.md`](docs/kernels.md) § Upgrading CUTLASS; `pytest tests/kernels/test_cute_dsl_strict.py` holds the DSL kernels to the release |
| Rank an architecture's candidate default GEMM configs from tuner measurements | `python scripts/gemm_default_config.py rank <measurements.jsonl>` (`measure` re-measures named candidates on every cell on this GPU) -- the line it argues for goes in `include/oasr/gemm/default_configs.inc` |
| Where each kernel module would be loaded from | `oasr jit status` (`--require-prebuilt` exits 1 if anything would compile) |
| Helm chart (`charts/oasr`) lints, renders and matches the Kubernetes schemas | `ci/check_chart.sh` (needs `helm` and `kubeconform`) |
| Docs site (a new `docs/` page must be added to the `mkdocs.yml` nav) | `pip install -r requirements-docs.txt && mkdocs build --strict` · `mkdocs serve` to preview |
| Any benchmark | `python benchmarks/run.py --list` (kernels, decoders, engine, service, accuracy) |
| Engine / service / accuracy benchmark | `python benchmarks/run.py --family {engine,service,accuracy}` — flags default from `.env` |
| WER for one architecture | `python benchmarks/run.py --family accuracy --ckpt-dir $CKPT_DIR --manifest benchmarks/manifests/ljspeech_200.jsonl --audio-root $WAV_DIR` |
| …for an explicit-only one | as above with `--ckpt-dir $TRANSDUCER_CKPT --architecture transducer` |
| ASR inference suite (cross-backend latency/throughput/streaming, regression gate) | `python -m benchmarks.asrbench run --profile smoke --backend oasr_engine` · `… compare BASE CAND` · `… report RUN` |

---

## Installation & build

```bash
git submodule update --init          # provides 3rdparty/cutlass — CMake does not
pip install -e .                     # editable install
CUDA_ARCHITECTURES=80 pip install -e .
pip install -e ".[all]"              # audio + hub + tokenizers + attention + serving
cd rust && cargo build --release     # optional standalone oasr-server binary
```

The distribution is named `oasr-server`; the import name is `oasr`. **Never
`pip install oasr`**: that PyPI project is unrelated, and it replaces the `oasr`
command and writes top-level `cli`, `config` and `registry` modules into
site-packages.

`pip install` produces three artifacts inside the package:

| Artifact | Built by | Contains |
|---|---|---|
| `oasr/_C.so` | CMake + pybind11 | CPU-side CTC/WFST decoders, the post-decode alignment pass, legacy enums |
| `oasr/_core.so` | setuptools-rust | `oasr._core` — the Rust serving core, in release even for `pip install -e .` (`python setup.py build_rust --inplace --debug` for a debug one) |
| `oasr-server` | console script | forwards `sys.argv` into `oasr._core.serve` |

CUDA kernels are **not** built here: they JIT-compile on first *call* via TVM-FFI
and cache in `~/.cache/oasr/jit/`. That is why `import oasr` works on a machine
with no compiled extension, and why `test-cpu.yml` builds nothing.

They can be built beforehand instead. `python -m oasr.aot` runs the same
`JitSpec`s into *provider* directories, one per architecture, that the JIT
loads before it compiles anything (`OASR_AOT_DIR`, the package's `_data/aot`,
or a package in the `oasr.jit_cache` entry-point group). A precompiled module
is used only when its sources, flags and architecture are the ones this process
would build, and `OASR_DISABLE_JIT=1` turns a miss into an error instead of a
compile -- or, where another backend computes the same function, into a step
down to it that is logged and counted (`oasr/jit/fallback.py`). See
[`docs/kernels.md`](docs/kernels.md) § Ahead-of-time compilation.

The CuTe-DSL kernels (`oasr/kernels/cute`) follow the same lifecycle: each is
exported as an object into the JIT cache the first time it is compiled, loaded
from there by later processes, and carried by a provider
(`oasr/jit/cute_dsl.py`).

The JIT reads `csrc/`, `include/` and CUTLASS's include roots **at run time**.
An editable install reads them from the checkout; a wheel or `pip install .`
gets a copy in `oasr/_data/` (`setup.py`'s `KERNEL_SOURCES`, copied by its
`build_py`), and `oasr/jit/env.py` takes the checkout when the package sits in
one, else the copy. A kernel source outside those roots is missing from every
installed package — add its directory to `KERNEL_SOURCES` and `MANIFEST.in`.

**Build requirements:** a CUDA 13 toolkit, CMake ≥ 3.18, Python 3.10–3.13,
PyTorch 2.12, a Rust toolchain and `protobuf-compiler` on `PATH`, C++17. With
`--no-build-isolation`, `pip install "setuptools>=77" "setuptools-rust>=1.10"`
first.

**Package metadata** lives in `pyproject.toml` only; `setup.py` holds build
steps. The version is `oasr/__init__.py`'s `__version__`, and
`python scripts/check_release_metadata.py` (run by `lint.yml`) fails when
`rust/Cargo.toml`, `CITATION.cff`, `CHANGELOG.md`, the CUDA architecture lists
or the Python classifiers drift from it. A `Cargo.lock` change needs
`python scripts/third_party_licenses.py` to regenerate `THIRD_PARTY_LICENSES.md`,
and a crate under a license not allowed in `rust/deny.toml` fails CI.

On a filesystem whose I/O semantics break rustc's autocfg probes (an NFS mount,
for example), redirect cargo's target directory — via `CARGO_TARGET_DIR`, or via
a **gitignored** `.cargo/config.toml`. Two are needed, because cargo is invoked
from two places: `rust/.cargo/config.toml` for `cd rust && cargo build`, and one
at the repo root for `pip install`, which runs cargo from there.

Extras: `[audio]`, (`[hub]` and `[tokenizers]` are empty names kept for old
commands: Hub download, native checkpoint I/O and every tokenizer kind are in
the base install), `[attention]` (CuTeDSL fused attention; SDPA
fallback without it), `[serving]` (benchmark client libs), `[wfst]` (k2 — offline
graph export only, never at decode time), `[kaldifeat]` (the opt-in kaldifeat
feature backend; PyPI has only its sdist, so it is outside `[all]`).

Full details: [`docs/kernels.md`](docs/kernels.md).

### Rust workspace

```bash
cd rust                                          # always — not the repo root
cargo build --release                            # default-members (incl. oasr-server)
cargo test                                       # default-members
cargo test -p oasr-asr                           # one crate
cargo fmt                                        # before committing Rust
cargo clippy --all-targets -- -D warnings
cargo clippy -p oasr-core --lib -- -D warnings   # excluded from default-members
```

**Never `--workspace`.** `oasr-core` enables `pyo3/extension-module` while
`oasr-server` enables `pyo3/auto-initialize`; those features are mutually
exclusive and Cargo unifies them per build, so one invocation covering both fails
to compile. `oasr-core` is therefore excluded from `default-members` and is built
by setuptools-rust on its own (`pip install`, or
`python setup.py build_rust --inplace`).

---

## Architecture

```
Request → [VAD segmenter] → InputProcessor (GPU fbank) → Scheduler (BatchingPolicy + PartitionPolicy)
   → ModelRunner
        ├─ offline:   model.forward_offline / forward_offline_packed → enc_out
        └─ streaming: StreamingEncoderBackend.forward_step           → enc_out
   → OutputProcessor → DecodeStrategy (+ Detokenizer) → RequestOutput
```

Kernels are layered strictly:

```
Python functional API (oasr/functionals/<family>.py)  — @oasr_api
    └── JIT generator (oasr/jit/<family>.py) → JitSpec / JinjaJitSpec
            └── TVM-FFI JIT binding (csrc/<family>_jit_binding.cu)
                    └── TVM-FFI launcher (csrc/<family>.cu)
                            └── Pure CUDA kernels (include/oasr/<family>.cuh)
```

### The nine extension axes

Each is a registry. Adding a variant means subclass + register — no engine edits.

| Axis | Base class | Selected by |
|---|---|---|
| Encoder architecture | `oasr.models.BaseAsrModel` / `BaseEncoder` | native format → `architecture=` → `CheckpointConverter.detect` |
| Checkpoint format | `CheckpointConverter` (`oasr/models/converter.py`) | `detect()`, ranked by `detect_specificity` |
| Decode family | `oasr.engine.decode.DecodeStrategy` | `EngineConfig.decode_method` (validated against `model.capabilities`) |
| Streaming runtime | `oasr.engine.streaming_backend.StreamingEncoderBackend` | `model.encoder.streaming_kind` |
| Batching | `oasr.engine.batching.BatchingPolicy` / `PartitionPolicy` | `EngineConfig.schedule_policy` |
| Tokenizer | `oasr.tokenizers.Tokenizer` | converter-emitted `TokenizerSpec.kind` |
| Feature frontend | `oasr.features.ExtractorSpec` | `FeatureConfig.feature_type`, from `FeatureSpec` |
| Speech detector | `oasr.vad.SpeechDetector` / `VadSpec` | `VadConfig.backend`; `None` = the decode family's own |
| Quantization scheme | `oasr.quantization.QuantMethod` (+ `ScaledMMLane`, `QuantAlgorithm`) | the checkpoint's `QuantizationSpec` (native v2), else `EngineConfig.quantization`; per layer by module path |

A package outside the repository registers on an axis through its entry-point
group: `oasr/_plugins.py` lists them, and
[`docs/architecture.md`](docs/architecture.md) § From a package of your own
has the recipe.

Orthogonal to all nine is the **layer waist**: `oasr.layers` is what every
architecture is built from, so a kernel improvement, CUDA-graph capture or a
quantized path applies to all of them (`Linear`, `LinearActivation` and
`PointwiseConv1d` are `QuantizableGemm`s, `Conv1d` / `Conv2d` `QuantizableConv`s, selected
by `module_types`; see [`docs/quantization.md`](docs/quantization.md)).

[`docs/architecture.md`](docs/architecture.md) is the authoritative map, with the
extension cookbook for each axis.

---

## Key files

| Path | Role |
|---|---|
| `oasr/engine/engine.py` | `ASREngine` — the step loop; offline + streaming in one pool |
| `oasr/engine/config.py` | `EngineConfig` — every engine-level knob |
| `oasr/engine/scheduler.py` | Batch selection and partition, starvation bounds |
| `oasr/engine/decode/` | Decode strategies (`ctc_gpu`, `ctc_wfst`, `transducer`, `aed`, `llm`, `paraformer`, `rescoring`) + `options.py` |
| `oasr/engine/decode/{alignment,ctc_align,attention_align}.py` | Word timings: the shared frames→words half, and the two per-family aligners |
| `oasr/engine/streaming_backend/` | `PagedStreamingBackend`, `SlotStreamingBackend` (fixed-extent state the encoder declares, graph-captured), `StatefulStreamingBackend` |
| `oasr/engine/graph_cache.py` | CUDA-graph capture of the steady-state streaming encoder |
| `oasr/engine/offline_graph.py` | CUDA-graph capture of the offline forward, keyed `(B_bucket, T_bucket)` |
| `oasr/engine/packed_graph.py` | CUDA-graph capture of the sequence-packed offline forward, keyed by token bucket: every batch runs at its bucket's capacity, replayed or not, so a graph never changes a transcript |
| `oasr/engine/nar_graph.py` | CUDA-graph capture of Paraformer's CIF predictor and NAR decoder: two graphs, keyed `(B, T)` and `(B, T, U_bucket)`, with the token counts read back between them |
| `oasr/engine/memory.py` | VRAM-aware capacity derivation (paged pool, AR decoder KV) |
| `oasr/engine/health.py` | The device probe: a dead CUDA context raises `EngineDeadError` from `step()` instead of failing one request after another |
| `oasr/engine/decoder_graph.py` | CUDA-graph capture of the AR decoder (needs paged decoder KV): one step, a multi-step greedy loop with the selection on the device, and an AED prefill's prompt forward |
| `oasr/cache/decoder_state.py` | Per-row decoder KV — dense capacity buffers and paged — that both AR decoder surfaces thread |
| `oasr/models/base.py` | `BaseAsrModel` / `BaseEncoder` / `CacheSpec` / `LoadReport` |
| `oasr/models/interfaces.py` | `CAPABILITIES` — what each decode family requires of a model |
| `oasr/models/registry.py` | `register_model`, `build_model_from_checkpoint`, entry-point discovery |
| `oasr/vad/` | Speech detectors (registry), the shared segmenter and the Kaldi-shaped endpointer |
| `oasr/vad/detectors/silero.py` | Silero VAD v5 rebuilt on `oasr.layers` + the upstream weight conversion |
| `oasr/engine/vad_stage.py` | The two engine entry points: offline splitter, per-tick streaming stage |
| `oasr/layers/` | The narrow waist; `_backend.py` holds the routing rules and `KERNEL_GAPS`; `_quantizable.py` the quantization seam |
| `oasr/quantization/` | The ninth axis: `spec` (formats, `QuantizationSpec`), `layout` (what a model declares), `methods/` + `kernels/lanes.py` (runtime), `calibration/` + `algorithms/` (offline), `export.py` / `cli.py` (`oasr quantize`) |
| `oasr/functionals/{quant,scaled_mm}.py`, `include/oasr/{quant,scaled_mm}/`, `oasr/jit/scaled_mm.py` | Per-token / static 8-bit quantize (int8, fp8 e4m3) and the 8-bit GEMM with its EVT dequant epilogue: CUTLASS 2.x `mma.sync` (int8 Sm80, e4m3 Sm89) everywhere, plus small-M int8 GEMV variants (`scaled_gemv.cuh`, the same bits), and the native CUTLASS 3.x lanes on sm90 (wgmma, ping-pong / cooperative), sm100 (tcgen05) and, for fp8, sm120 (TMA around `mma.sync`, serving *beside* the 2.x lane: the same bits, the faster of the two per shape) -- a *lane* is a kernel generation with its own config space, JIT module and tuning entries |
| `oasr/functionals/scaled_conv.py`, `include/oasr/scaled_conv/`, `oasr/jit/scaled_conv.py` | The int8 implicit-GEMM convolution of a quantized `Conv1d` / `Conv2d` (broadcast epilogue: per-channel scale vector, zero-stride bias) |
| `oasr/jit/core.py`, `oasr/jit/env.py` | JIT specs, nvcc flags, the two keys (the JIT cache's and the source key a precompiled module is matched on) and the lifecycle: `try_load` (precompiled, then cached) → `build` → `load` |
| `oasr/aot.py`, `oasr/jit/artifacts.py` | `gen_all_modules()` -- every module a server loads, and the one list a new kernel is registered in -- and the ahead-of-time builder; providers, their manifest and the lookup |
| `oasr/jit/portable.py` | The portable modules: the dispatching launchers (`csrc/{gemm,group_gemm,gemm_log_softmax,conv2d,recurrent}.cu`) built without `OASR_TARGET_SM`, one binary for several architectures |
| `oasr/compilation_context.py` | Which architectures to compile for: the device (asked of the driver, so no CUDA context at import) and the list of a portable or ahead-of-time build |
| `oasr/jit/cute_dsl.py` | `CuteDslJitSpec`: a CuTe-DSL kernel as a module with the lifecycle of the others -- compiled once, exported as an object, kept in the JIT cache under a key of its sources, parameters, target and compiler, found in a provider |
| `oasr/jit/fallback.py` | Which backend serves a kernel family when its first choice cannot be had (`JitDisabledError` only), the pinned-to-portable table (`STAND_INS`) and the record of every step |
| `include/oasr/gemm/default_configs.inc`, `oasr/jit/default_configs.py`, `scripts/gemm_default_config.py` | The one table of default GEMM / Conv2D configurations per architecture, its Python reader (`GEMM_DEFAULT`, `CONV2D_DEFAULT`; C++ reads it through `DefaultGemmConfig<SM>`), and the ranking a line is chosen by |
| `oasr/functionals/gemm.py`, `oasr/functionals/attention.py` | The two families with shape-aware routing |
| `include/oasr/common/{cute_sm80,tile_rules}.h`, `oasr/jit/arch_facts.py` | The Ampere-class CuTe toolkit and tile rules the three C++ CuTe families (attention, gated MLP, recurrent step) share, and their Python mirror |
| `include/oasr/attention/`, `oasr/jit/fmha.py` | The C++ CUTLASS/CuTe fused attention and its lane -- with a warp-specialized wgmma/TMA kernel on sm_90 (`fmha_*_sm90.h`, tile chosen per call by `sm90_tile_for`, or by the sm_90 `fmha` tuning file) and a CUDA-core single-query decode kernel (`fmha_decode.h`, cluster-merged splits, sm_90+) serving `T_q == 1` where measured -- on sm_90 only what TMA cannot address, the Hopper kernel running the rest as a prefill of the step's query heads packed per KV head; `oasr/jit/attention.py` is the arbiter between it, the CuTeDSL one and SDPA |
| `oasr/kernels/cute/attention/fmha_sm90.py` | The CuTeDSL lane's sm_90 kernel: the C++ Hopper kernel's design (TMA, wgmma, warp-specialized, persistent) written in CuTe DSL, bit-identical to it at one tile and one split count (split-KV by the same rule, `combine.py` its combine), reading q/k/v/o through their strides; `backend="cute"` reaches it, `auto` stays on the C++ lane |
| `oasr/functionals/attention_external.py` | cuDNN, FlashAttention-3 and FlashInfer as opt-in `fmha` lanes: each serves only the calls it computes exactly (top-left causal, per-row `[start, len)`), never a dependency; named per call or by an `--allow-external` tuning file |
| `include/oasr/mlp/`, `oasr/jit/gated_mlp.py` | The C++ CUTLASS/CuTe fused gated MLP and its lane; `oasr/jit/mlp.py` is the arbiter between it and the CuTeDSL one |
| `include/oasr/recurrent/recurrent_step_*.h`, `oasr/jit/recurrent_step.py` | The C++ CUTLASS/CuTe fused recurrent step and its lane; `oasr/jit/recurrent_cute.py` is the arbiter between it and the CuTeDSL one |
| `csrc/tvm_ffi_utils.h` | DLPack dispatch + the validation macros every launcher uses, and the GEMM / convolution operand checks (`CheckGemmOperands`, ...) |
| `csrc/alignment/` | The post-decode alignment pass and the beam read-back, in C++ (`_C.alignment`) |
| `rust/crates/oasr-engine-client/` | The GIL-owning dispatcher thread |
| `rust/crates/oasr-serve/` | Mode-agnostic serving core shared by binary and extension |
| `rust/crates/oasr-serve/src/launcher/` | `--gpus`: one replica process per GPU behind the server's ports -- supervisor, per-request router, merged `/metrics`; `--replica-set` (`sets.rs`): replicas that differ in mode, each request sent to the mode that serves its kind |
| `rust/crates/oasr-server-http/src/{openai,realtime}.rs` | The OpenAI-compatible routes and the `/v1/realtime` WebSocket |
| `rust/crates/oasr-asr/src/{codec,encoding}.rs` | Container decoding (symphonia, and libopus for Opus: the one C library in the Rust build, behind the `opus` feature) + the one `encoding=` parser both front-ends share |
| `rust/crates/oasr-asr/src/{pool,budget}.rs` | `DecodePool` (unary decodes off the async workers) and `AudioBudget`, the bound on audio held across all requests |
| `rust/crates/oasr-wire/src/{auth,privacy}.rs` | The API key and its one comparison; what a log line may say about a transcript |
| `rust/crates/oasr-metrics/` | Every metric's name, kind, unit, help and **buckets**, declared once; `install_recorder` is the only place the exporter is built |
| `oasr/engine/metrics.py` | Engine-scope collection, drained by the dispatcher and replayed into the exporter |
| `oasr/client.py`, `oasr/cli.py` | The Python client and the `oasr` command |
| `tests/assets.py` | The single declaration point for every external test asset |
| `ci/gpu_suites.py` | The per-family GPU test split, shared by both GPU backends |

---

## Design patterns

| Pattern | Where | Note |
|---|---|---|
| Registry per extension axis | `oasr/models`, `oasr/engine/{decode,streaming_backend,batching}`, `oasr/tokenizers`, `oasr/features` | Subclass + register; selection is by configuration |
| Narrow waist | `oasr/layers` | Every architecture composes the same layers; each layer owns a kernel path **and** a torch path |
| Config / template / dispatch split | `include/oasr/<family>/` | `cutlass_*_configs.h`, `*_cutlass_template.h`, and the dispatch in the family's `.cuh` (`gemm.cuh`, `conv2d.cuh`), or in `*_cutlass.h` for the 8-bit families; the CuTe families split the template into mainloop + epilogue collectives and dispatch from `*_launch_template.h` — one file layout for all three (`docs/kernels.md` § The C++ CuTe families) |
| JIT on first call | `oasr/jit/` | Cache key covers sources, `include/`, nvcc flags and the CUTLASS version stamp |
| One spec, two build times | `oasr/aot.py`, `oasr/jit/artifacts.py` | An ahead-of-time build runs the JIT's own specs; its output is loaded first, and only when its source key and architectures match |
| Pinned and portable | `OASR_TARGET_SM`, `OASR_DISPATCH_SM`, `oasr/jit/portable.py` | Every module can be pinned to one architecture; the dispatching launchers also build portable, choosing the architecture at run time |
| One lifecycle, two compilers | `KernelSpec` → `JitSpec` (nvcc), `CuteDslJitSpec` (CuTe DSL) | `try_load` (provider, then cache) → `build` → `load`, the same for a shared library and for a DSL kernel's object |
| One table, two readers | `include/oasr/gemm/default_configs.inc` | C++ includes it, Python parses it: a default tile is spelled once, and chosen from measurements |
| Declared fallback | `oasr/jit/fallback.py` | A backend is passed over only when it cannot be had (`JitDisabledError`); the stand-in computes the same function, and every step is logged and listed |
| Checkpoint-derived specs | `TokenizerSpec`, `FeatureSpec`, `DecodingDefaults` | Converters emit them; the engine materializes config from them |
| Declared capability | `CAPABILITIES` + `require_capability` | An unserviceable checkpoint fails at engine construction, naming the missing members |
| Declared cache | `streaming_state_specs`, `fixed_attention_window`, `streaming_geometry`, `ExtractorSpec.framing` | A new streaming cache is data, not a new manager |
| Per-family options | `DecodeStrategy.options_cls` + `--decode-option k=v` | Adding a family needs no new CLI flag and no `EngineConfig` field |
| Declared alignment | `word_timing_modes` + `TokenAlignment` → `word_timings` | Per-family *how*, shared *what happens next*; a family that cannot align says so per mode |
| Counted gaps | `KERNEL_GAPS`, `format_gap_report()`, `rule_miss_report()` | What is missing is measurable, not invisible |
| Declared detector role | `VadSpec.consumes` + `modes` + `min_silence_floor_ms` | An ASR-derived detector *cannot* pre-segment, and the registry refuses the claim rather than the request |

---

## Anti-patterns & gotchas

### Build & JIT
- **Stale JIT cache.** Editing a vendored CUTLASS header without bumping `version.h` leaves
  the cache short-circuiting on an old `.so`. `rm -rf ~/.cache/oasr/jit`, and confirm a fresh
  hash directory before trusting a kernel benchmark. The key omits the checkout path, so
  worktrees share the cache; give an experiment on vendored headers its own `OASR_JIT_DIR`.
- **A launcher branch only the portable build compiles.** A pinned build instantiates one
  architecture's branch of a dispatching header (`gemm.cuh`, `group_gemm.cuh`,
  `gemm_log_softmax.cuh`, `conv2d.cuh`), so on any one machine the others are text
  nothing compiles. The grouped GEMM's Hopper and Blackwell branches named a config with a
  ninth template argument for months. The portable build compiles every branch:
  `tests/kernels/test_aot.py` runs it on the test GPU, the `aot` workflow compiles it for
  five architectures, and a new `OASR_DISPATCH_SM` launcher must be added to
  `oasr.jit.portable.PORTABLE_SOURCES` (a test fails on one that is not).
- **A `torch.cuda` device query at import.** `get_device_capability` and its siblings
  initialize CUDA, and the JIT resolves an architecture at import (a family's default
  tile), so `import oasr` used to create a context on the first GPU of every process:
  a client, a forking data loader. Ask `oasr.compilation_context.current_device_capability()`,
  which asks the driver first. Pinned by
  `test_aot.py::test_importing_the_package_creates_no_cuda_context`.
- **A second set of sources for an ahead-of-time build.** There is one: `oasr.aot` builds
  the `JitSpec`s the JIT builds, and a precompiled module is recognised by its source key.
  A kernel outside `gen_all_modules()` is not precompiled, and under `OASR_DISABLE_JIT=1`
  its first call raises `JitDisabledError`.
- **Stepping past a backend that failed.** `oasr.jit.fallback` gives way to the next
  backend on `JitDisabledError` and on nothing else: a compile error, a launch that faults or
  a missing symbol behind a stand-in is a defect turned into a slowdown and a green test
  run, which is rule 3 again. A new family's stand-in goes in `fallback.STAND_INS` (and must
  compute the same function); a new except clause that widens what counts as "cannot be
  had" does not. Nor is a caller that *named* a backend stepped past.
- **A default GEMM tile spelled outside the table.** `GEMM_DEFAULT` and the dispatching
  headers read `include/oasr/gemm/default_configs.inc`; they were two literals for months
  (`16x128x64` in C++, `128x128x64` in Python), so "the default kernel" was two kernels and
  neither was the measured one. A line must be a variant the architecture's generator emits
  -- the Turing Conv2D default was not, and an untuned Conv2D there asked its module for a
  function that was never compiled. `tests/kernels/test_default_configs.py` checks both.
- **A CuTe-DSL kernel parameter that is not in its spec.** A compile site hands
  `CuteDslJitSpec` the kernel's *whole* specialization as `params` -- they name the object on
  disk -- and compiles with `cute_dsl.compile_options()`. A value the compile reads from
  anywhere else (an environment variable, a module global that is not in
  `oasr/kernels/cute` or the compile site's own file) is not in the key, and the next
  process loads the kernel built for the old value. Same for calling `cute.compile`
  directly: the kernel is then compiled at every start, and under `OASR_DISABLE_JIT=1` it is
  compiled where compiling was forbidden. What every compile is given is keyed in one
  place instead -- `cute_dsl.compile_options` / `export_options`, each naming a setting
  whose default the DSL has moved (`--divmod-semantics`, the launcher's `host_cpu`) --
  and so are the DSL's own `CUTE_DSL_*` variables, for the local cache: a new option
  goes there, not into a compile site's string.
- **Changing `[tool.isort]` without `[tool.ruff.lint.isort]`** (or vice versa). Both sort
  imports and mirror `known_first_party` / `combine_as_imports` /
  `force_sort_within_sections`; change them together or the two tools fight and CI flaps.

- **Running `clang-format` over `include/`.** The documented command covers `csrc/`
  deliberately. `.clang-format` sets `IncludeBlocks: Regroup` with `SortIncludes: true`,
  and the CuTe families hand-order their includes because `cute/tensor.hpp` must precede
  any `cute/atom/*` or `cute/arch/*` header — the atoms' free functions are declared
  against what it pulls in. Sorting them is a parse error, not a style change; it cost 91
  test failures once. The CuTe families now take that block from one place,
  `include/oasr/common/cute_sm80.h`, which guards it with `// clang-format off`; a new
  header that needs an individual `cute/atom/*` or `cute/arch/*` include should include
  `cute_sm80.h` rather than reorder its own.

### Testing & measuring
- **Assuming a green `pytest tests/` means coverage.** Without the external assets the
  real-checkpoint tests skip. Read the `external assets:` table, or pass `--strict-assets`.
  Not hypothetical: a fused-mask kernel shipped green while returning an empty transcript for
  *every* Paraformer request, because the validating shell had no `$OASR_PARAFORMER_CKPT`.
- **Validating a kernel change with an fp32 parity oracle alone.** fp32 and CPU route to
  torch, so a launcher precondition — contiguity, alignment, a dtype dispatch — is never
  reached. Test in a served dtype (fp16/bf16, on CUDA).
- **Benchmarking an explicit-only architecture without `--architecture`.** An icefall
  pruned-RNNT dir sniffs as `zipformer`, so you measure a different branch or fail outright.
- **Trusting a single-order A/B.** Interleave the arms — the second benefits from a warm
  allocator. Report a σ, not one run.
- **Optimizing GPU time at small batch.** Encoders are CPU-issue-bound at batch 1–2, where
  removing GPU work can make them *slower*. Compare issue time against wall time.
- **Trusting a regression test that has never been seen to fail.** Revert the fix and watch it
  fail in exactly the predicted parametrisations.
- **Believing a solo test proves a stream is synchronised.** A missing cross-stream ordering
  only misbehaves under concurrent load: congest the other stream on purpose, don't rely on
  timing. And `CUDA_LAUNCH_BLOCKING=1` "fixing" it is not a diagnosis — it serialises
  everything, including the overlap that may be the actual bug.

### CUDA graphs & kernels
- **Reusing a CUDA-graph replay buffer's output.** One buffer per shape key — or, in the
  offline cache, one shared by every key — so a returned tensor is live only until the next
  replay *or capture* that writes it. Copy when a step can hit the same buffer twice.
- **Keying a graph on how old a stream is rather than on what it holds.** The streaming
  `cache_t1` is the attention key extent and a graph-key axis, so it must be the cached
  length (`AttentionCacheManager.cached_frames`), not `req.offset`: they agree until
  history is evicted, then the offset grows forever and so did the key -- a capture on a
  live tick every 64 frames until the cache saturated into eager, and a bias as wide as
  the stream was old. Outputs never changed, which is why nothing caught it.
- **A tensor a CUDA graph reads, freed after capture.** A graph reads the *address* it was
  captured with; an `arange` or fill value built as a local of the capture function is freed on
  return and its address handed to the next allocation, so the replay reads garbage — a
  device-side assert if lucky, wrong tokens if not. Keep every captured input on the captured
  record (`greedy_graph._Captured`).
- **CUDA work on a thread that holds neither the engine lock nor `cuda_work()`.** Torch
  captures in global mode: while any capture is open, another thread's allocation, pinned
  buffer or sync fails *and* invalidates the capture. `oasr.utils.capture_guard` is the
  readers-writer lock that keeps them apart. Captures take it exclusively. The engine's
  lock (`CudaWorkLock`), `new_audio_buffer` and the VAD thread take it shared. A new thread,
  or a new entry point outside the engine lock, that issues CUDA work must hold
  `cuda_work()`. Without it, `--engine-workers 2` failed hundreds of requests and segfaulted.
- **Warming each capture up on a fresh `torch.cuda.Stream()`.** cuBLAS keeps a workspace per
  stream it has run on and `torch.cuda.Stream()` hands out up to 32 pooled streams, so a
  capture cache doing this strands tens of MiB per captured shape for the life of the process
  (~1 GiB for 32 widths of transducer loop graphs). Warm up on
  `capture_recovery.capture_warmup_stream(device)`; and when captures share a pool, capture
  the widest shape first or no later capture can reuse what it freed.
- **Retrying a capture that already failed.** Capture costs a warm-up forward before it records
  anything, then runs eager regardless — strictly worse than never trying. Remember the failed
  shape; treat an OOM as a fact about the process and stop capturing (`DecoderStepGraphCache`).
- **A shape cache that keeps the first shapes it met, or one that replaces on every miss.** A
  decoder step keys on exact rows and a width bucket, so a server reaches hundreds of shapes.
  A cache of 64 that only refused was full in the first minute, and 9-55 % of Qwen2-Audio's
  steps then ran eager for the life of the process, behind one INFO line. Replacing on the
  first miss is the opposite trap: with more shapes live than the cache holds it captures on
  every step, at several eager steps each. `DecoderStepGraphCache` replaces the least recently
  replayed shape only for one asked for `REPLACE_AFTER_MISSES` times while it sat unused, and
  counts every step it does not serve by cause (`stats()`). And size a per-shape output by
  what the cache holds at its limit: one `(rows, V)` logits buffer per shape was all the
  tensor memory a shape held, so the shapes share one.
- **A paged block table whose width is not a whole number of K tiles.** The fused kernel's
  paged loader walks `N_BLOCK // block_size` pages per K tile *unpredicated*, so a short table
  reads its last tile past the tensor and dereferences whatever followed as a page id. Only
  bites when a page is smaller than a K tile — hence decoder pages, not encoder ones.
- **Adding a field to the paged region without updating both allocators.** `init_paged_state`
  and `setup_internal_data_paged_pointers` bump-allocate the *same* bytes: a missing field
  shifts every later pointer, and the illegal access lands far from the edit.
- **A CUTLASS 2.x tile whose epilogue cannot address it.** The tensor-op epilogue derives its
  per-warp lane grid from the *tile* and asserts nothing about that grid covering a warp; at
  half precision's 8-element store, `block_n < 32` maps 16 of 32 lanes and the kernel compiles,
  launches, writes every row and returns values ~100x off. Nothing in the dispatch or the tuner
  can see it — one is "is the config compiled?", the other "which is fastest?" — so the
  constraint lives in the config space (`_epilogue_covers_warp`, and `epilogueCoversWarp` for
  the BMM general lane, where the store width is chosen at run time from N's alignment). A
  `block_n=16` rule shipped and returned an **empty transcript** for any 1.1-2.2 s Zipformer
  request that arrived alone. Pinned by the per-variant fp32 sweeps in
  `tests/kernels/test_{gemm,conv}.py`.
- **`LinearActivation(activation="gelu")`.** Only `gelu_tanh` exists — the CUDA epilogue is the
  tanh approximation, and fusing it under the exact-erf name is a silent accuracy change.
- **Padding to a capture bucket on the captured path only.** No encoder is obliged to be
  invariant to how much padding trails its valid frames, and neither shipped one is —
  Zipformer's `SimpleDownsample` fills its last window by *replicating the final frame*, so the
  padded width reaches valid outputs (~2.5e-1 in bf16, three orders above rounding). Pad in
  `GraphedOfflineForward.pad_time`, **before** the graph/eager branch, or an utterance decodes
  differently depending on whether its shape happened to be captured — with a saturated cache or
  an oversized batch as the silent trigger.
- **Bucketing the time axis of a fixed-window frontend.** `whisper_logmel` (shared by
  Qwen2-Audio) pads *and trims* to one width and the encoder then discards the lengths
  (`WhisperEncoder.forward` does `del xs_lens`), so rounding 3000 up to 3008 is not waste, it is
  wrong: capture raises and the eager fallback returns an **empty transcript**. Read
  `feature_config.fixed_window_frames` and make the key exact — the same field
  `request_cost_frames` already reads for the same reason.

### Decode path
- **Per-token or per-character Python on the decode path.** The step loop is interpreter-bound
  and holds the GIL for every request the engine finishes; word grouping and the beam read-back
  both cost more than the work they decorated, hence `_C.alignment`. Threads are not a lever —
  pure Python holds the GIL, and a prefetch producer measured 0.95–0.98× against a 1.2× ceiling.
- **`torch.tensor(ids, device="cuda")` in a per-step path.** A pageable H2D copy synchronises
  the stream, so a 40-byte slot-id tensor costs whatever is queued behind it — one of these sat
  after the streaming encoder forward and the host waited out that forward every step. Use
  `oasr.utils.staging.to_device`; same for `.to(device, non_blocking=True)` from unpinned memory.
  **`t[i, j] = 0` into a CUDA tensor is the same copy** — basic indexing as well as advanced —
  and cost 41.6 ms behind queued GEMMs; write through `fill_` on a slice or a device scalar.
- **A streaming window that omits the front-end's lookahead.** An encoder whose subsampling
  contracts its input (Zipformer's embed: `(T - 7) // 2 - 3`) needs `window > stride` —
  `streaming_window_frames` vs `streaming_chunk_frames`. Feeding `window == stride` still
  produces a transcript: Zipformer then streamed 9-frame chunks for a trained 16, its
  downsampled stacks padded by repeating frames into their caches, and short tails crashed
  the embed. Only a real causal checkpoint and the upstream streaming export could show it.
- **Reading a streaming frame index out of `select_seqs`.** It is a ring of width `max_seq_len`
  and a stream decodes past its token cap, so the value wraps. Use `device_frame_idx_ptr`;
  offline may read the ring, where step == frame.
- **Re-deriving what the decoder already knew.** A frame-synchronous decoder knows the emitting
  frame *as* it emits it; recovering it afterwards cost 10× the decode and cannot serve a
  stream. Record it in the beam.
- **A shared scalar generation offset in an AR decoder.** It is why two decode groups could not
  be merged, and merging is worth ~1.5× on trickle arrivals. Index KV per row
  (`oasr/cache/decoder_state.py`).
- **Guessing a frame rate, or rebuilding words from tokenizer pieces.** Both produce output
  that is plausible and wrong. `FrameClock.resolve` returns `None` and the request is refused;
  words are cut out of the rendered transcript so each is a literal substring of `text`.
- **Changing the alignment rule without its oracle.** The pass is C++ only (`csrc/alignment/`)
  and Python raises rather than falling back. `tests/decoders/test_alignment.py` states the same rule
  and must agree **exactly**, so a change lands in both — which is also why neither side uses
  `std::isspace` or `sum()`: both differ across implementations and the difference reaches the
  published output. See [`docs/decoding.md`](docs/decoding.md) § Word timings.
- **A length limit nobody declared.** The GPU CTC beam defaulted to a 200-token output, so every
  transcript past it lost its tail with `finish_reason` unset (a 500-unit vocabulary hits that at
  ~36 s); WeNet's 5000-row position table — a cache of a formula, not a property of the weights —
  failed U2++ above 200 s and device-asserted an evicting stream. Size a buffer from the input, or
  report `finish_reason="length"` when a cap binds. The 200-utterance accuracy gate cannot reach
  any of this: `tests/accuracy/test_long_audio.py` joins it into one 300 s request.

### Declare, don't ignore
- **Declaring `streaming_kind` from what the class implements** rather than what *this config's
  weights* can do. Over-claiming raises on the first request instead of failing at construction.
  Same for `word_timing_modes`, a **property** because a transducer times both modes under
  greedy and neither under beam search.
- **Accepting a per-request option a decode family cannot act on.** `task` / `language` change
  *what is decoded*, so a family without the control rejects at admission
  (`DecodeStrategy.validate_options`). Sampling knobs differ — ignoring one returns the same
  transcript.
- **An `EngineConfig` field for one decode family** (use `options_cls`), or **`nn.Linear` in a
  model file** (use `oasr.layers`).

### Quantization
- **`model.to(dtype)` on a quantized model.** It casts every floating tensor, fp32 scales
  (and float8 storage) included; `QuantizableGemm._apply` moves quantized slots by device
  only. A new quantized slot must be listed in its method's `preserved_tensors`.
- **Creating quantized slots before a converted load.** Legacy remaps run inside
  `_load_from_state_dict` and `param.copy_` casts fp32 into int8 silently. Quantize after the
  fp load (online), or create slots and dtype-check before a *native* strict load —
  `materialize_model` is the one sequence.
- **Routing a quantized layer through the fp row floor.** `GEMM_MIN_ROWS` sends small M to
  `F.linear`, which has no fp weight to use; the `quant_method` branch comes first.
- **Split-K in the int8 EVT kernel.** The Sm80 EVT rejects split-K only by `assert`, which
  NDEBUG removes; the config space excludes it. Stream-K is the supported split, and exact
  (int32 partials) — but it loses on every Conformer shape, so only a measured tuning entry
  picks it.
- **An 8-bit tile set sized for one CTA per SM.** At K = 256 a CTA runs four K tiles, so its
  prologue and its dequant epilogue are most of its life, and only a second resident CTA
  overlaps them with MMA work. A set of 1-CTA/SM tiles lost on the Conformer widths above
  M = 256, and neither the tuner nor the heuristic could see it, because both only rank
  the production set. Before changing that set, sweep candidates outside it with the
  tuner's own `measure_case`.
- **Expecting a quantized model to be batch-invariant because its layers are.** Per-token
  scales and the int32 accumulator make each quantized layer row-local, but an fp16 GEMM
  ahead of it picks an M-dependent config (cuBLAS, split-K, Stream-K), and int8 rounding
  amplifies its ulps. Name such GEMMs in `QuantLayout.batch_invariant` (the Conformer pins
  `embed.out.0` and `linear_pos`). Attention still differs at batch 1 (split-KV).
- **A static activation scale at the calibration maximum.** The median frame then spans a
  small part of the range, so most of the int8 levels go unused and streaming WER pays for
  it. `static_inputs` searches the clip (`observer=mse`).
- **A smoothing fold the full-precision master does not compute.** The calibration passes
  run in sequence on the master (`smoothquant`, then `static_inputs` / `static_conv_inputs`),
  so every fold must leave its function unchanged. A `runtime` smoother is applied by the
  quantize kernel, which the fp forward never runs, so its `W · s` waits for
  `quantize_weight`; folded at calibration time, it scaled every later layer's input and the
  static scales were calibrated on activations serving never sees. A twin-vs-direct oracle
  is blind to it (both sides are distorted alike); the oracle is the unsmoothed model,
  with all four folds (`tests/models/test_quant_layouts.py::TestSmoothQuantInvariance`).
- **Declaring `fuse_output_quant` or a `GemmChain` on an output something else reads.** The
  producer then returns a `QuantizedActivation`, which only its declared consumers accept;
  a residual, a mask or a cache `cat` in between needs the tensor (hence no fused `norm_conv`).
  The oracle for any fusion is the whole model armed vs disarmed, `torch.equal`.
- **CUTLASS's default operator in the fp8 GEMM.** `OpMultiplyAdd` on Sm89 e4m3 selects
  *staged* accumulation, which makes the fp32 summation order a function of the warp's K
  extent: tiles of one production set then disagree in the last bit and a row's output
  depends on M (it picks the tile) -- batch dependence with no exact accumulator to save it.
  The fp8 config uses `OpMultiplyAddFastAccum` and forbids sliced K (`BK == WK`) and any
  split, so every tile sums in K order; `tests/kernels/test_scaled_mm.py::TestFp8` fails
  with the staged operator.
- **Two fp8 tiles sharing a call at a K of part MMA steps.** "Every tile sums in K order"
  says nothing about where a K that is not whole 32-element MMA steps leaves its remainder,
  and the tiles disagree about it: a 2.x tile takes `K % block_k` elements *first*, so its
  64- and 128-deep tiles differ when `K % 128` is 80 or 112 (about one output in a
  million), and the sm120 TMA kernel takes the remainder *last*, so it differs from every
  2.x tile at any `K % 32 == 16` (one in 50 000 at K = 1040). Either passes any tolerance
  and makes a row depend on the M that picked its tile.
  `oasr.jit.scaled_mm.serves_shape` leaves such a K to the tiles that place it alike -- in
  the heuristic, in a tuning entry and in the tuner's candidates -- and
  `tests/kernels/test_scaled_mm.py::TestFp8` and
  `test_scaled_mm_native.py::TestCompanionLaneOnDevice` fail without it. Tiles that are to
  share calls have their bits compared over tens of millions of outputs at a K of every
  remainder, not at layer widths, which are all multiples of 128: the 2.x tiles had
  disagreed since the lane was written.
- **`torch._scaled_mm` row-wise scales with an fp16 output.** A torch / CUDA build can
  accept it and return wrong values on unit scales, silently. The fp8 torch lane runs
  tensor-wise into fp32 and dequantizes in torch.
- **A torch lane as the fallback for a shape or SM the CUTLASS lanes refuse.** It is a real
  kernel, so nothing fails, and the report calls it served: the sm75 gap became unreachable
  that way. `auto` considers only lanes with `in_auto`; a GEMM outside the 8-bit operand
  contract (`K % 16`, `N % 8`) is skipped at selection, and the torch lanes are reached only
  by naming them (`OASR_SCALED_MM_BACKEND=torch`). Key a lane table by `sm_family`, never by
  the raw capability, or an sm_121 device misses every sm_120 entry.
- **Building a tcgen05 int8 kernel for `sm_100f`.** CUTLASS enables `kind::i8` for the
  arch-specific `sm_100a` / `sm_101a` / `sm_110a` targets only, so the family target every other
  sm100 module uses compiles an int8 kernel with no MMA instruction in it -- it builds, and fails
  at run time. The native int8 sm100 lane is built for `sm_100a` and serves compute capability
  10.0 alone (`oasr/jit/scaled_mm.py::_NATIVE_CAPABILITIES`); B300 keeps the `mma.sync` lane.
  Check a new 3.x kernel's PTX for its MMA instruction, not only that it compiles.
- **A per-token scale on a convolution's input.** An output pixel sums over a receptive
  field spanning several input pixels, so their scales do not factor out of the sum:
  a quantized `Conv1d` / `Conv2d` takes a calibrated static per-tensor scale
  (`int8_w8a8_static`), which is why `module_types` refuses `conv1d` / `conv2d` online
  and `oasr quantize` calibrates them with any recipe.  `QuantizableGemm` is the GEMM
  seam (`K % 16`, `N % 8`, smoothable); a convolution is `QuantizableConv` -- a code path that
  needs GEMM semantics must not widen its `isinstance` to `QuantizableLayer`.
- **A target glob that selects a raw-read weight.** The transducer joiner's fused-decode
  weights are `quantizable = False`; mark any new one. (The gated MLP's gate/up are
  quantizable: a quantized block leaves its fused dual-B kernel for two scaled GEMMs, and so
  does one a calibration hook watches -- the fused kernel never calls its projections.)
- **SmoothQuant scales for a channel the calibration never saw active.** At `s`'s floor
  such a channel is divided by ~1e-5 and owns its token's scale on out-of-domain audio:
  Paraformer calibrated on English turned every encoder FFN to noise on Chinese. The
  algorithm leaves zero-activation channels at `s = 1`.
- **Routing a waist layer to its kernel on `is_cuda` alone.** Calibration runs the fp32
  master on CUDA, which an fp16/bf16-only launcher refuses (`CtcProjection` did, and
  broke `oasr quantize`). Route by `SERVED_DTYPES` through `oasr.layers._backend`.

### Serving
- **Cleaning up before asking whether the device is alive.** On a dead CUDA context
  (a device-side assert, an illegal address, a lost GPU) PyTorch throws from the
  destructor of the first page-locked host tensor freed, and the process ends in
  `std::terminate` with every client in flight cut off. A handler that turns a failure into
  per-request errors therefore calls `health.raise_if_device_died(exc)` as its **first**
  statement: it raises before anything is released and keeps the failing frames alive, so
  the server can answer and exit. A new broad `except` on the step path needs the same
  line; `abort_request`, `shutdown` and the dispatcher's wind-down release nothing once a
  device is dead, and the server leaves through `_exit`. The only test that sees this is
  one that faults a real device (`tests/engine/test_server_e2e.py`): with a fake probe the
  first version passed while building its probe on the dead device.
- **Logging a transcript, or anything else a client said.** A front-end's log line reports
  `transcript_chars = privacy::chars(&text)` and `transcript = %privacy::Transcript(&text)`,
  which prints the text only under `--log-transcripts`. All seven result lines used to write
  it at the default level, so reading the logs was reading the audio.
- **A new route outside the key check.** `build_router` puts every route but `/healthz` and
  `/readyz` behind `require_api_key`; a route added after the `protected` router is closed,
  or a new gRPC service added beside the intercepted Speech service, is open to whoever
  reaches the port. `tests/routes.rs::every_route_but_the_probes_asks_for_the_key` lists
  the routes: add the new one there.
- **Handing the engine heap audio.** After the codec, ask
  `ASREngine.new_audio_buffer(n)` for page-locked memory and decode into that: the engine
  then DMAs each row of a micro-batch straight into the padded device batch instead of
  packing it into staging, which is a second full copy of the waveform (**1.13-1.19×**
  offline). Hand over the **tensor**, never a `numpy()` re-wrap of its pages — PyTorch can
  only event-track the in-flight copy through the tensor whose storage it allocated, and an
  anonymous re-wrap can be recycled under a live DMA. The offer is bounded
  (`max_pinned_audio_seconds`); page-locked memory is process-global.
- **Decoding or resampling a whole clip on a tokio worker.** It is seconds of CPU for
  long compressed audio, and inline it parks the worker together with every probe,
  scrape and stream forward queued behind it. Unary decodes go through
  `oasr_asr::DecodePool` (`spawn_blocking` behind `--max-concurrent-decodes`), and the
  waveform stays a `Vec<f32>` until one zero-copy hand-off to `Bytes`: passing f32-LE
  bytes between the codec, the resampler and the hand-off was about six copies of it.
  The converse holds too: short raw PCM at the model rate stays inline, because the hop
  costs more than that pass (`INLINE_MAX_SAMPLES`).
- **Sniffing a container out of a declared `LINEAR16` body.** MP3 and AAC are identified by an
  11-bit frame sync that real PCM hits by chance; only unambiguous magic may override a
  caller's declared encoding (`oasr-asr::codec::Container::is_unambiguous`).
- **Bounding audio by request bytes once codecs are accepted.** A few MiB of MP3 is hours of
  waveform. `--max-audio-seconds` bounds the decode; `--max-audio-mib` bounds the body.

---

## Development workflow

1. Branch from `main` (see [Branching](#branching-policy-and-prs)).
2. `pip install -r requirements-dev.txt` — pinned; CI gates on these exact
   versions. Optionally `pip install pre-commit && pre-commit install`, which
   mirrors the fast half of the lint workflow locally.
3. Make the change. If it touches a registry axis, follow the cookbook in
   [`docs/architecture.md`](docs/architecture.md) rather than editing the engine.
4. Add tests. A new architecture also needs a tiny config in
   `tests/models/test_layer_waist.py` and, if it changes decode behaviour, an entry in
   `ci/wer-reference.json`.
5. Run locally, in this order:
   ```bash
   set -a; source .env; set +a          # rule 8 — without this the real-checkpoint tests skip
   black oasr/ tests/ benchmarks/ scripts/ ci/ && isort oasr/ tests/ benchmarks/ scripts/ ci/
   ruff check oasr/ tests/ benchmarks/ scripts/ ci/
   python scripts/mypy_ratchet.py
   python ci/gpu_suites.py --check      # a new test file in no family never runs on the matrix
   pytest tests/ -m "not slow"
   cd rust && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test
   ```
   `mypy` and `cargo test` are deliberately **not** pre-commit hooks — too slow
   for a commit. Run them before opening a PR, or let CI do it.
6. **Check the `external assets:` table at the end of the pytest run**, not just
   the pass count. If the asset covering your change reads `MISSING`, the tests
   that would have exercised it skipped and you have not tested your change. Add
   `--strict-assets` to make that a failure. If your change touches an
   architecture, also measure it: `bench_accuracy.py` against that
   architecture's checkpoint, compared with `ci/wer-reference.json`.
7. Record any measurements in `.artifacts/`, not in `AGENTS.md` or `README.md`.

Style: Python is 100 characters (black + isort's black profile). C++ is Google
style, 100 characters, C++17. CUDA flags include `--expt-relaxed-constexpr`,
`--expt-extended-lambda`, `-O3`, `--use_fast_math`.

### Branching policy and PRs

- `main` is the default and merge target. Never commit to it directly.
- Branch names follow `<type>/<topic>`: `feat/`, `fix/` or `bugfix/`, `perf/`,
  `refactor/`, `chore/`, `docs/`.
- Open a GitHub PR against `main` (`gh pr create`); merges go through PRs.
- Keep a PR to one concern. Discuss substantial changes in an issue first.
- Do not commit or push on a maintainer's behalf unless explicitly asked.

---

## CI / testing

Tests live under `tests/`, **one directory per GPU-suite family**, one file per
module under test:

```
tests/{kernels,models,decoders,features,engine,accuracy}/
```

The directories *are* the split — `ci/gpu_suites.py` maps a family to its
directory, so a new file is covered by the matrix the moment it lands in the
right one. Two rules follow:

- **A test file belongs to the family that owns the module it imports**, not the
  one that reads well. `test_decoder_kv.py` is `oasr/cache/`, so it is in
  `engine/`; the sequence-packing tests are `oasr/models/conformer/packing.py`,
  so they are in `models/`.
- **Basenames are globally unique.** `tests/` has no `__init__.py`, so pytest
  keys modules by basename and two `test_registry.py` in different folders is an
  "import file mismatch", not a merge. `ci/gpu_suites.py --check` enforces both.

`tests/helpers/` holds what more than one file needs — `REPO_ROOT`, the dtype
tolerance ladder, the destination-passing and graph-replay assertions, the SDPA
and LSTM oracles, the signal generators, the engine and cache builders. It
imports by name (`from helpers import ...`) because `tests/` is on `sys.path`.
Reach for it before writing a fourth copy of a fake model; that is how the suite
got to eight `ASREngine` builders and four SDPA references.

`tests/conftest.py` provides `device`, `dtype`, and the asset fixtures
`ckpt_dir` / `wav_dir` / `audio_path` / `lang_dir` / `silero_vad_dir` (which
**gate**, not return `""`). Default options `-v --tb=short` come from
`pyproject.toml`.

Markers: `slow`, `concurrent` (opt-in), `cuda`, `requires_assets(*names)`.

**External assets are declared once, in `tests/assets.py`** — checkpoints, audio
directories, decoding graphs, upstream reference source trees, each with the
marker file that proves it is really present (a dangling-LFS-symlink HF snapshot
is not a usable checkpoint). Flags: `--strict-assets` (missing asset ⇒ failure),
`--allow-missing-asset NAME` (documented exception), `--min-passed N` (coverage
floor), `--test-timeout SECONDS` (a hung test ends the run with every thread's
stack; an hour by default) and `--max-other-skips N` (skips that are neither a
missing asset nor a missing GPU, which the `other skips:` lines list).

**Supplying them is on you, per rule 8.** `pytest` never reads `.env`; the paths
reach it only from the environment, so `set -a; source .env; set +a` is part of
running the suite rather than an optimisation. A run without it still exits 0 —
that is the whole hazard. CI passes `--strict-assets` for exactly this reason and
names each genuinely-absent asset with `--allow-missing-asset`, so a gap lives in
the workflow file instead of hiding in a skip. Adding an architecture means
adding its checkpoint to `tests/assets.py` **and** to `.env.example`, so the next
person can run what you ran.

Three gates matter beyond the unit tests:

| Gate | File | Checks |
|---|---|---|
| Accuracy | `tests/accuracy/test_accuracy.py` | WER on a fixed 200-utterance LJSpeech manifest against `ci/wer-reference.json`. The one check a numerical-parity oracle structurally *cannot* make — parity feeds identical features to both sides, so a frontend-convention bug cancels on both. |
| Structural | `tests/models/test_layer_waist.py` | No bare torch layer in any registered architecture; every architecture has a tiny config; kernel and torch paths agree on CUDA. |
| Contract | `tests/models/test_contract.py` | The `CAPABILITIES` table is satisfiable by every registered architecture. |

Workflows in `.github/workflows/`:

| Workflow | Runner | Trigger |
|---|---|---|
| `lint.yml` | GitHub-hosted | push to `main`, every PR |
| `build.yml` | GitHub-hosted (manylinux container) | PRs touching the packaging files, weekly + manual: the release build for one Python, nothing published |
| `test-cpu.yml` | GitHub-hosted | push to `main`, every PR (Python 3.10 + 3.12, no GPU) |
| `test-gpu.yml` | self-hosted `oasr-gpu` | manual (the nightly schedule is off while no runner is registered) — **do not add a `pull_request` trigger** |
| `test-gpu-modal.yml` | Modal: sm_120 by default, `gpus=all` for one GPU per arch (sm_80/89/90/100/120) | manual only (`pr=<n>` tests a PR and posts a commit status; `sha=` pins the reviewed commit) |
| `aot.yml` | GitHub-hosted (the CUDA devel image, no GPU) | PRs and pushes touching the kernel sources or the JIT: compiles each portable module for five architectures through `python -m oasr.aot` |
| `docs.yml` | GitHub-hosted | PRs and pushes touching `docs/` or `mkdocs.yml`; deploys the site to GitHub Pages from `main` |
| `release.yml` | GitHub-hosted (manylinux container) | a `v*` tag + manual — builds the sdist, the wheels, the container image and the source tarball, checks them, drafts the GitHub Release, publishes to TestPyPI, then PyPI, GHCR and the release on approval ([`docs/releasing.md`](docs/releasing.md)) |
| `security.yml` | GitHub-hosted | weekly + manual, and PRs touching `rust/Cargo.lock` or `rust/deny.toml` — RustSec advisories and gitleaks over the history, the release's `audit` job on a schedule |
| `scorecard.yml` | GitHub-hosted | push to `main` + weekly — OpenSSF Scorecard, published; not a gate |

Both GPU backends run the same per-family split from `ci/gpu_suites.py` with
`--strict-assets`. Modal runs it across architectures — `modal run
ci/modal_app.py::main --gpus all` is one accelerator per distinct SM — and fills
its own asset Volume: `ci/modal_assets.py` names every checkpoint and corpus by
`(source, pinned revision)` and `fetch_assets` downloads them *inside* the
container, so neither the checkpoints nor `3rdparty/cutlass` is ever uploaded
from a developer box. `mypy` is a **per-file ratchet** against
`ci/mypy-baseline.json`, not a zero-error gate (`--update` after a cleanup).
Full detail: [`docs/ci.md`](docs/ci.md).

---

## Benchmarking

Four harnesses. All of them take their checkpoint, corpus **and sizing** defaults
from `.env` (copy `.env.example`, edit the paths, then
`set -a; source .env; set +a` — rule 8). A missing `$CKPT_DIR` stops the run, but a
missing `$NUM_UTTERANCES` or `$MAX_BATCH_SIZE` does not: it silently measures a
different working point than the number you are comparing against, which is the
same trap as an unsourced test run wearing a different hat.

| Harness | Measures |
|---|---|
| `benchmarks/run.py --family <kernel family>` | Kernel level, via the family registry (`benchmarks/core/registry.py`) |
| `benchmarks/run.py --family engine` | In-process `ASREngine` — the GPU + Python ceiling |
| `benchmarks/run.py --family service` | End-to-end `oasr-server` — what clients see |
| `benchmarks/run.py --family accuracy` | WER/CER **and** RTFx / p50 / p99 in the same row |

`python -m benchmarks.asrbench` is the fifth: the controlled, cross-backend
suite (prepared corpora, deterministic workloads, single/batch/load/streaming/
long-form protocols, resource telemetry, `compare` with exit codes). Its sizing
comes from the profile it records, **not** from `.env`; `.env` supplies only
paths. See [`docs/asrbench.md`](docs/asrbench.md).

Two output schemas, declared once in `benchmarks/core/schema.py` and printable
with `run.py --print-schema`: **kernel** rows and **workload** rows (engine,
service, accuracy, decoders). `rtfx = audio_s / wall_s` in all of them.

```bash
python benchmarks/run.py --list
python benchmarks/run.py --family gemm --subroutine bmm \
    --backends cutlass torch --batch-count 256 --M 200 --N 200 --K 64 \
    --dtype float16 --refcheck -vv
python benchmarks/run.py --testlist benchmarks/testlists/conformer_base.txt \
    --output results.csv --refcheck

ncu --set full -o gemm_profile python benchmarks/run.py \
    --family gemm --subroutine gemm --backends cutlass --profile --warmup-iters 0
```

Backend names differ by family: `cutlass` / `torch` for GEMM and Conv2D;
`cuda` / `torch` for Norm, Conv1D, Activation and composites.

**Methodology:** interleave the arms, report a σ over several iterations, watch
issue time against wall time at small batch, and confirm a fresh JIT hash
directory. Recipes: [`docs/benchmarks.md`](docs/benchmarks.md) and the
`/benchmark-kernel` skill. Results go in `.artifacts/`.

---

## Configuration

Engine configuration is `EngineConfig` ([`docs/engine.md`](docs/engine.md) §6);
serving flags are on `oasr-server --help` ([`docs/serving.md`](docs/serving.md)).
Environment variables. Every `oasr-server` flag is also a variable named after
it (`--max-batch-size` is `OASR_MAX_BATCH_SIZE`); the ones below have no flag.
The table is generated from `oasr/_switches.py` (`python scripts/gen_docs.py`),
which is where a new variable is declared: `tests/engine/test_switches.py`
fails on one the code reads and the table lacks.

<!-- generated:switches -->
**What the JIT compiles, and with what**

| Variable | Purpose |
|---|---|
| `CUDA_ARCHITECTURES` | SM targets for the build (e.g. `80` or `80;86`) |
| `OASR_CUDA_ARCH_LIST` | The architecture(s) to compile for, instead of the visible devices'. One entry (`9.0a`) is the JIT's target: cross-compiling on a machine without that GPU. Several (`8.0 9.0a 12.0a`) are the list of a portable module and of an ahead-of-time build (`python -m oasr.aot`); the JIT ignores a list |
| `OASR_EXTRA_CFLAGS` | Extra flags for the host compiler of a JIT build, shell-quoted. They are part of the cache key |
| `OASR_EXTRA_CUDAFLAGS` | Extra flags for `nvcc` in a JIT build, shell-quoted. They are part of the cache key |
| `OASR_EXTRA_LDFLAGS` | Extra flags for the link of a JIT build, shell-quoted. They are part of the cache key |
| `OASR_NVCC` | The `nvcc` to compile kernels with, when it is not the one in the CUDA toolkit found |
| `OASR_GEMM_COMPILE_SET` | Which GEMM configs the JIT compiles: `tuned` (default: the ones the tuning tables, the untuned default and the coverage basis name) or `all` (the whole tuning space) |
| `OASR_GEMM_STREAMK` | `0` skips compiling the Stream-K GEMM variants |
| `OASR_GEMM_SPLITK_PARALLEL` | `0` skips compiling the parallel split-K GEMM variants |
| `OASR_DISABLE_JIT` | `1` forbids compiling: a kernel module that is neither precompiled (`OASR_AOT_DIR`) nor in the JIT cache gives way to another backend that computes the same function, or, where there is none, raises `JitDisabledError` naming it. For an image whose kernels were built ahead of time (`python -m oasr.aot`) |
| `OASR_USE_K2` | `1` builds the k2-backed WFST decoder (needs `pip install k2` + `K2_SOURCE_DIR`) |

**Where things are kept**

| Variable | Purpose |
|---|---|
| `OASR_JIT_DIR` | Where compiled kernels are cached (default `~/.cache/oasr/jit`). The container image sets it inside its `/cache` volume |
| `OASR_AOT_DIR` | Where precompiled kernel modules are looked for before the JIT cache: one or more directories written by `python -m oasr.aot` (a provider, or a directory of them), separated like `PATH`. Read-only. A module is loaded from one only when its sources, flags and architecture are this process's |
| `OASR_JIT_CACHE_DIR` | The older name of `OASR_JIT_DIR`, read when that is unset |
| `OASR_TUNE_USER_DB` | The user tier of the tuning database (default `~/.cache/oasr/tune`): a path moves it, `off` disables it. The test suite disables it, so a developer's own tuning never changes what a test observes |
| `OASR_RS_BIN` | Path to an `oasr-server` executable, for `bench_service.py` and asrbench |

**Which lane or back-end runs**

| Variable | Purpose |
|---|---|
| `OASR_ATTN_BACKEND` | `auto` (default: the `fmha` tuning file's lane and tile for a covered shape, else the C++ kernel on sm90 and the CuTeDSL one elsewhere -- except a single-query decode step on sm120, which takes the C++ lane, the one that splits its keys) / `cxx` (the C++ CUTLASS/CuTe kernel) / `cute` (the CuTeDSL one) / `sdpa` (force fallback). Naming one **requires** it: a shape it cannot serve raises rather than falling back, and the tuning file is not consulted. Aliases: `cpp`/`cutlass`→`cxx`, `cutedsl`→`cute`. The library lanes (`cudnn`, `fa3`, `flashinfer`) are not process-wide: name one per call (`fmha(backend=...)`) or let a tuning file built with `oasr tune build --allow-external` pick it per shape |
| `OASR_LAYERS_BACKEND` | `oasr` (default) or `torch` (parity oracles, and the "is this the kernels' fault" A/B). There is no `auto`. |
| `OASR_FEATURE_BACKEND` | `torch` forces the reference feature frontend (A/B, parity oracle) |
| `OASR_GATED_MLP_CUTE` | `auto` (default: the `gated_mlp` tuning file's path and tile for a covered shape, else the one-m-tile band) / `1` (take the fused gated MLP wherever it fits) / `0` (never). `1` / `0` bypass the tuning file |
| `OASR_GATED_MLP_BACKEND` | Which fused gated-MLP lane: `auto` (default, prefers `cxx`) / `cxx` (the C++ CUTLASS/CuTe kernel) / `cute` (the CuTeDSL one). Separate from the switch above, which decides whether to fuse at all |
| `OASR_RECURRENT_CUTE` | `auto` (default: the `recurrent` tuning file's path -- scalar, GEMM and its tactic, or a fused lane and tile -- for a covered shape, else the hand-timed bands) / `1` / `0` for the fused recurrent step — whether to fuse at all. `1` / `0`, and a pinned `OASR_RECURRENT_BACKEND`, bypass the tuning file |
| `OASR_RECURRENT_BACKEND` | Which fused recurrent-step lane: `auto` (default, prefers `cxx`) / `cxx` (the C++ CUTLASS/CuTe kernel) / `cute` (the CuTeDSL one). Separate from the switch above, which decides whether to fuse at all |
| `OASR_SCALED_MM_BACKEND` | Quantized-GEMM lane: `auto` (default: the CUTLASS lanes only, native 3.x first on sm90/sm100 and, for fp8 on sm120, beside the 2.x kernel where it is faster -- what they cannot serve is a declared gap or a refusal, never the torch lane) / `cutlass` (the int8 and fp8 CUTLASS kernels) / `mma_sync` (the CUTLASS 2.x kernels only: the A/B arm for the native lanes) / `torch` (`torch._int_mm` / `torch._scaled_mm` + a torch epilogue). Naming one **requires** it; an unknown value is refused at the first quantized layer's bind |
| `OASR_TUNE_MODEL_FALLBACK` | `auto` (default) ranks a GEMM shape no tuning entry covers with the cost model the architecture's tuning file ships, when it ships one; `0` keeps every such shape on the default config (A/B, rollback) |

**An old path kept beside its replacement**

| Variable | Purpose |
|---|---|
| `OASR_FMHA_SM90` | `auto` (default: on sm_90 the C++ lane runs its warp-specialized wgmma/TMA kernel for every call TMA can address, and the CuTeDSL lane its own for head dims 64 / 128) / `0` (keep both lanes on sm_90 on their Ampere-class mainloops: the A/B arm). Goes in 0.3.0 |
| `OASR_RELPOS_FOLD` | `0` builds the Conformer's offline rel-pos term as the `(B, H, T, T)` `matrix_bd` bias rather than folding it into the keys plus one per-key bias row (`RelPositionMultiHeadedAttention._forward_offline_folded`). Not bit-identical: the two round differently (A/B, rollback). Goes in 0.3.0 |
| `OASR_ATTN_WINDOW` | `0` keeps a model's trained key window off the C++ attention lane, so Nemotron attends by blocks of queries under a materialized mask, as it does on a GPU without that lane. Not bit-identical: the two round differently (A/B, rollback). Goes in 0.3.0 |
| `OASR_PACKING_NATIVE` | `0` plans the packed offline layout in numpy instead of the C++ planner (`_C.packing`, which a build without `_C` lacks anyway). The same layout either way (A/B, rollback). Goes in 0.3.0 |
| `OASR_GEMM_HEURISTIC` | `0` disables shape-aware GEMM selection (A/B, rollback). Goes in 0.3.0 |
| `OASR_GEMM_WS_CACHE` | `0` disables the persistent split-K/Stream-K workspace cache. Goes in 0.3.0 |
| `OASR_CTC_FUSED` | `0` forces the legacy multi-kernel CTC beam-search step (A/B, rollback). Goes in 0.3.0 |
| `OASR_SCALED_MM_GEMV` | `0` keeps the int8 shape heuristic off the small-M GEMV variants (`scaled_gemv.cuh`): every M takes a tiled kernel. Bit-identical either way (A/B, rollback). Goes in 0.3.0 |
| `OASR_QUANT_FUSION` | `0` disarms the fused quantize producers (a norm emitting int8, a GEMM quantizing for its chained consumer): every quantized layer quantizes its own input again. Bit- identical either way (A/B, rollback). Goes in 0.3.0 |
| `OASR_CUTE_PERSIST` | `0` compiles every CuTe-DSL kernel in the process that needs it and keeps none, as before: nothing is read from or written to the JIT cache or a provider for them. Bit-identical either way (A/B, rollback). Goes in 0.3.0 |
| `OASR_FUSED_ADDNORM` | `0` builds the Conformer's residual adds as separate kernels instead of folding each into the layer norm that follows it (`oasr.add_layer_norm_residual`). Decode-identical either way (A/B, rollback). Goes in 0.3.0 |
| `OASR_STREAMING_NATIVE` | `0` appends to a stream's feature ring in the Python loop instead of the C++ one (`_C.streaming`, which a build without `_C` lacks anyway). The same ring either way (A/B, rollback). Goes in 0.3.0 |
| `OASR_CUDNN_CONV_FUSED` | `0` runs the cuDNN `Conv2d` lane as convolution, bias add and activation in three passes rather than one fused call (A/B, rollback). Goes in 0.3.0 |

**Diagnostics**

| Variable | Purpose |
|---|---|
| `OASR_CAPTURE_GEMM` | A path: record the shape, dtype and call count of every GEMM the process runs, and write them there at exit. CUDA-graph replays are not seen, so turn graphs off when the counts matter |
| `OASR_NVTX` | `1` emits NVTX ranges around the engine's step stages, for Nsight Systems |
| `OASR_METRICS` | `0` binds the engine-side metric collector to a no-op (front-end metrics are unaffected) |

**Credentials**

| Variable | Purpose |
|---|---|
| `OASR_API_KEY` | The key `oasr.client` and the `oasr` command present, and the one `oasr-server` asks for (its `--api-key`) |
<!-- /generated:switches -->

The rollback switches exist so a regression can be attributed, and each has a
release it goes in: by then the old path is deleted, or the table says why it
stays. Set a variable before process start; most are read once, at import.

---

## Troubleshooting

| Symptom | Check |
|---|---|
| `ImportError` on `oasr._C` / `oasr._core` | The package was imported before it was built. `pip install -e .` again. |
| `AttributeError: 'NoneType' object has no attribute 'align_…'` on a word-timestamp request | Same cause: the alignment pass is C++ only and `_C` was never built. `pip install -e .`. |
| A kernel change has no effect | Stale JIT cache — `rm -rf ~/.cache/oasr/jit`. |
| CUTLASS headers not found | `git submodule update --init`. |
| Cargo fails on autocfg probes (bogus generic-argument errors in `tower` / `indexmap`) | The target dir is on a filesystem rustc's probes cannot use. Set `CARGO_TARGET_DIR` to a local path. |
| Cargo fails on conflicting pyo3 features | You used `--workspace`. Don't. |
| Green tests but no real coverage | The external assets are absent — read the `external assets:` table, or use `--strict-assets`. |
| A cold start looks hung | It is compiling kernels: the log names each module (`compiling CUDA kernel module ...`). `oasr doctor` checks the toolchain first. `python -m oasr.aot` compiles them beforehand. |
| `JitDisabledError: kernel module ... is not precompiled` | `OASR_DISABLE_JIT=1` and a module no provider holds for this device. The message says why each candidate was passed over; `oasr jit status` lists every module. Rebuild the provider (`python -m oasr.aot`) after any kernel-source change, or unset the variable. |
| `kernel family '...': ... is not available (...); using the portable module` in the log | The same situation for a family that has a stand-in: the server runs, on the default tile for every shape. `oasr.jit.fallback.fallbacks()` and `oasr doctor` list them; build the pinned provider to get the tuned kernels back. |
| The server or the tests behave like an older build | `oasr/_C*.so` / `oasr/_core*.so` are older than their sources after a `git pull`: `oasr doctor` says so, and `pip install -e .` rebuilds them. |
| `BlockPool exhausted` mid-stream | Size `max_num_blocks`, or set it to `None` and let the engine derive it from free VRAM. |

---

## Key documentation

| Document | Covers |
|---|---|
| [`docs/README.md`](docs/README.md) | Documentation index |
| [`docs/faq.md`](docs/faq.md) | Short user-facing answers: supported GPUs and models, the OpenAI-compatible API, alternatives |
| [`docs/api_stability.md`](docs/api_stability.md) | The stable, provisional and internal tiers, and the deprecation policy |
| [`docs/architecture.md`](docs/architecture.md) | The seven seams, the layer waist, the extension cookbook |
| [`docs/engine.md`](docs/engine.md) | `ASREngine` step loop, executors, `EngineConfig`, VRAM sizing |
| [`docs/scheduler.md`](docs/scheduler.md) | Batching and partition policies, starvation bounds |
| [`docs/models.md`](docs/models.md) | Model contracts, capabilities, the seven architectures |
| [`docs/decoding.md`](docs/decoding.md) | Decode families, the incremental AR protocol, beam search, decoding options |
| [`docs/kernels.md`](docs/kernels.md) | CUDA/CUTLASS layer, the JIT pipeline, the functional API |
| [`docs/features.md`](docs/features.md) | Feature frontends, `FeatureSpec`, streaming framing |
| [`docs/vad.md`](docs/vad.md) | Speech detectors, segmentation, endpointing, and the API surfaces |
| [`docs/quantization.md`](docs/quantization.md) | W8A8 int8 / fp8 at the layer waist, SmoothQuant and `oasr quantize`, native v2, GPU support, the fp8 KV cache, numerics |
| [`docs/tokenizers.md`](docs/tokenizers.md) | Tokenizer axis and `TokenizerSpec` |
| [`docs/checkpoints.md`](docs/checkpoints.md) | Resolution precedence, converter contract, native format |
| [`docs/cache_manager.md`](docs/cache_manager.md) | Paged and slot streaming caches |
| [`docs/ctc_decoder_gpu.md`](docs/ctc_decoder_gpu.md) | GPU CTC prefix beam search |
| [`docs/wfst_decoder_gpu.md`](docs/wfst_decoder_gpu.md) | In-tree GPU WFST decoder |
| [`docs/serving.md`](docs/serving.md) | Rust front-end, HTTP/gRPC APIs, dispatcher, deployment |
| [`docs/development_image.md`](docs/development_image.md) | The development image (`docker/Dockerfile.dev`): contents, layout, running without root, building, validating, tags, publishing |
| [`docs/benchmarks.md`](docs/benchmarks.md) | Benchmark recipes and measurement protocol |
| [`docs/asrbench.md`](docs/asrbench.md) | The ASR inference suite: datasets, workloads, protocols, backends, results, regression gating |
| [`docs/ci.md`](docs/ci.md) | The workflows, the asset gate, the accuracy gate, why mypy is a ratchet |
| [`docs/autotuning.md`](docs/autotuning.md) | `oasr.tune` API and cache format |

### Skills

| Skill | Use for |
|---|---|
| `/add-cuda-kernel` | The authoritative walkthrough for a new kernel family — CUDA header → csrc launcher → JIT binding → JIT generator → Python API → tests → AOT registration |
| `/benchmark-kernel` | Benchmarking and profiling with `benchmarks/run.py`, testlists, CSV output, Nsight Compute |
