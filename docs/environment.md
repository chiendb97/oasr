# Environment variables

Two kinds of variable configure OASR.

- **The server's flags.** Every flag of `oasr-server` is also a variable named
  after it: `--max-batch-size` is `OASR_MAX_BATCH_SIZE`. `oasr-server --help`
  lists them, and [Deployment](deployment.md#configuration-from-the-environment)
  has the rules. They are part of the [stable](api_stability.md) surface.
- **The variables on this page**, which have no flag (`OASR_API_KEY` excepted:
  it is here because the client reads it too). They say what the kernel
  compiler builds and where its output is kept, choose between kernel lanes,
  and put an old code path back so a regression can be attributed to the new
  one. They are read by the engine itself, in any process that imports `oasr`.

Set one before the process starts: most are read once, when the module that
uses them is imported.

These are **not** stable. A lane selector stays as long as both lanes do. A
rollback switch has the release it goes in beside it: when that release comes,
the old path is deleted and the variable with it.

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

`OASR_ATTN_BACKEND` does not reach every call yet. A packed call with a causal
mask, a window or a per-segment bias runs the C++ kernel whatever the variable
says, and so does a windowed one under `cute`; `backend=` on the call is
honoured ([kernels](kernels.md#fused-attention)).

The table is generated from `oasr/_switches.py`, the one place a variable is
declared. A test fails on a variable the code reads and the table lacks, and
on a rollback switch that has outlived its release.
