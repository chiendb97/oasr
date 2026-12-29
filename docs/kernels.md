# Kernel Layer — CUDA, JIT, and the Functional API

OASR exposes custom CUDA / CUTLASS kernels to Python through TVM-FFI JIT
compilation, in the style of FlashInfer. Nothing is linked ahead of time in the
default build: a kernel is compiled by `nvcc` on its first *call* and cached, so
`import oasr` works on a machine with no compiled extension at all.

This document covers the C++/CUDA layer, the JIT pipeline, and the Python
functional API. For the `nn.Module` layer that models are built from, see
[architecture.md § The layer waist](architecture.md#the-layer-waist). For a
step-by-step walkthrough of adding a kernel, use the `/add-cuda-kernel` skill.

## Layered design

```
Python functional API (oasr/functionals/<family>.py)  — @oasr_api decorated
    └── JIT generator (oasr/jit/<family>.py) → JitSpec / JinjaJitSpec
            └── TVM-FFI JIT binding (csrc/<family>_jit_binding.cu)
                    └── TVM-FFI launcher (csrc/<family>.cu)
                            └── Pure CUDA kernels (include/oasr/<family>.cuh)  — facade
                                    └── Config    (cutlass_*_configs.h)
                                    └── Template  (*_cutlass_template.h)
                                    └── Dispatch  (<family>.cuh, or *_cutlass.h)
```

## The C++/CUDA layer

### Directory map

| Path | Contents |
|---|---|
| `include/oasr/common/` | Shared types (`types.h`), scalar/vector dtype conversion (`vec_dtypes.h`), block-size and pointer-alignment helpers (`utils.h`), warp/block reduction (`reduction.h`), SM dispatch (`arch_dispatch.h`), per-SM hardware facts (`arch_facts.h`), epilogue functors, math utilities, and the split-K / Stream-K workspaces (`workspace_cache.h`, `graph_safe_workspace.h`); plus the Ampere-class CuTe toolkit the three CuTe families share (`cute_sm80.h`) and its CuTe-free tile rules (`tile_rules.h`) — see [The C++ CuTe families](#the-c-cute-families) |
| `include/oasr/activation.cuh` | Vectorized exact GELU, sigmoid, tanh, ReLU, GLU, Swish, and Swoosh activations; sigmoid, tanh, ReLU, Swish and both Swooshes also consume regular padded row strides such as channel chunks without a copy |
| `include/oasr/norm.cuh` | LayerNorm, RMSNorm, fused add+LayerNorm/RMSNorm (with optional residual passthrough), LayerNorm with a per-token 8-bit output, BatchNorm1d, GroupNorm, BiasNorm, CMVN, fused norm+activation |
| `include/oasr/conv/` | `conv1d.cuh` (depthwise with asymmetric padding and optional FSMN mask/residual fusion, its varlen form over packed segments, depthwise fused with SiLU, causal); `grouped_conv2d.cuh` (grouped, depthwise and small-channel Conv2D); the CUTLASS implicit GEMM of dense Conv2D (`conv2d_cutlass_template{,_sm90}.h`, `cutlass_conv2d_configs.h`) and its dispatching entry point `conv2d.cuh`. Dense BTC Conv1D is the height-one specialization of the same template, and a pointwise Conv1D is a GEMM (`oasr.layers.PointwiseConv1d`) |
| `include/oasr/pooling.cuh` | BTC AvgPool1D and MaxPool1D; vectorized 2×2 specialization, generic padding/ceil/count semantics, and a flat narrow-channel path for one-channel traces |
| `include/oasr/slot_state.cuh` | The batched gather / scatter of slot-cached streaming state: every declared state's active slots in one launch (per 48 states), each tensor as `[outer, rows, inner]` around its slot axis, descriptors passed by value as a `__grid_constant__` parameter block so a captured graph bakes them in |
| `include/oasr/recurrent/` | LSTM and tanh/ReLU RNN inference: fused GEMV/cohort kernels (`recurrent.cuh`), CUTLASS 2.x recurrent GEMM and state epilogues (`recurrent_cutlass.cuh`) with Stream-K/Split-K candidates, the CUTLASS 3.x TMA warp-specialized path for SM90/SM100 (`recurrent_cutlass_sm90.cuh`), and the CuTe fused recurrent step (`recurrent_step_*.h`) |
| `include/oasr/attention/` | The CuTe fused multi-head attention (`fmha_*.h`, `cutlass_fmha_configs.h`) |
| `include/oasr/mlp/` | The CuTe fused gated MLP (`gated_mlp_*.h`, `cutlass_gated_mlp_configs.h`) |
| `include/oasr/gemm/` | `gemm_cutlass_template.h` and `cutlass_gemm_configs.h` (the GEMM and grouped-GEMM kernels, instantiated once per config from `csrc/templates/`), `bmm.cuh`, and the dispatching entry points `gemm.cuh`, `group_gemm.cuh` and `gemm_log_softmax.cuh`: each names a tile per architecture, and instantiates one architecture when pinned or all of them when portable (see [Pinned and portable](#pinned-and-portable-modules)) |
| `include/oasr/quant/`, `include/oasr/scaled_mm/` | Per-token and static 8-bit activation quantization, int8 and fp8 e4m3 (`quantize.cuh`'s `QuantTraits`; pinned numerics, bit-exact with the torch twins) and the 8-bit scaled GEMM: CUTLASS 2.x int8 `mma.sync` (int32 accumulator) or Ada e4m3 `mma.sync` (fp32, fast accumulation, one summation order for every tile) with an Sm80 EVT epilogue that dequantizes (per-token × per-channel), adds the bias and applies the activation — in the three-header layout, one JIT module per format. On sm90 / sm100 the native lanes (`*_sm90.h`): CUTLASS 3.x collective builders over TMA and wgmma (ping-pong or cooperative warpgroups) or tcgen05 (1-SM / 2-SM, a double-buffered tensor-memory accumulator), with the same epilogue as an Sm90 EVT tree whose activation is a runtime argument (one kernel per tile and output dtype, not five) and whose activation-scale leaf is a dynamic per-token / per-tensor broadcast; one JIT module per format and lane, int8 on sm100 built for `sm_100a` (`sm_100f` has no tcgen05 `kind::i8`). On sm120 the same template builds an fp8 lane (TMA and ping-pong warpgroups around `mma.sync`, CUTLASS's sm120 builder being fp8 only), which serves *beside* the e4m3 `mma.sync` lane rather than instead of it: one instruction in one K order, so the same bits at a K of whole 32-element MMA steps, and there each call takes the faster of the two at its shape (any other K stays on the `mma.sync` lane). The element functors both generations share are `scaled_mm_functors.h`; the launcher checks, `csrc/scaled_mm_launcher.h`. The int8 `mma.sync` lane, and on sm90 the native int8 lane, also builds small-M *GEMV* variants (`scaled_gemv.cuh`: a CTA per few output channels, K split across its warps, `dp4a` into an exact int32 and the tiled epilogue's own functors, so the same bits) for decode-step M. See [quantization.md](quantization.md#gpu-support) |
| `include/oasr/scaled_conv/` | The int8 implicit-GEMM forward convolution of a quantized `Conv2d` / `Conv1d` (NHWC int8 input, KRSC int8 filter, exact int32 accumulator): CUTLASS 2.x has no EVT convolution, so it is `DefaultConv2dFpropWithBroadcast` with `ScaledConvOutputOp` -- the per-channel `input_scale * weight_scale` as the broadcast vector, the bias as a zero-stride source, the activation fused. JIT module `scaled_conv` (`oasr/jit/scaled_conv.py`), functional `oasr.scaled_conv2d` / `scaled_conv1d`. See [quantization.md](quantization.md#convolutions-and-module_types) |
| `include/oasr/kv_quant/` | The quantize-and-scatter that writes an fp8 KV cache, one power-of-two scale per `(token, kv-head)` (`kv_quant.cuh`); the attention kernels that read it are the [FP8 KV variants](#fp8-kv-variants-fmha_kv8h) |
| `include/oasr/transducer/` | The fused transducer decodes: greedy over a stateless predictor (`greedy_decode.cuh`; one utterance per thread-block cluster on sm_90+, `greedy_cluster.cuh`), greedy over an LSTM predictor (`lstm_greedy.cuh`), the `(logit, token)` argmax key those two exchange (`greedy_key.cuh`), modified beam search (`beam_decode.cuh`), and one frame of that search after the joiner (`beam_topk.cuh`) |
| `include/oasr/{softmax,topk,fft,features}.cuh`, `sort/` | The remaining families |
| `include/oasr/ctc_decoder.cuh`, `include/oasr/wfst/` | GPU decoder kernels |
| `csrc/<family>.cu` | TVM-FFI launcher. Two export their functions themselves, with no binding file: `cudnn_conv2d_kernel_launcher.cu` (the cuDNN convolutions) and `gemm_ws_cache.cu` (the workspace cache's counters, built into the `gemm` module) |
| `csrc/<family>_jit_binding.cu` | JIT binding exports |
| `csrc/tvm_ffi_utils.h` | DLPack dtype dispatch, validation macros (`CHECK_CONTIGUOUS_INPUT`, `CHECK_LAST_DIM_CONTIGUOUS_INPUT`, `CHECK_VECTOR_ALIGNED`, `FLATTENED_ROWS`), the operand checks of the GEMM and convolution launchers (`CheckGemmOperands`, `CheckBmmOperands`, `CheckGroupGemmOperands`, `CheckConv2dOperands`), `OptionalDataPtr` |
| `csrc/templates/` | Jinja2 templates (`.cu.jinja`) for config-specific instantiations: `{gemm,bmm,group_gemm,conv2d,scaled_mm}_cutlass_template{,_sm90}`, `scaled_conv2d_cutlass_template`, `scaled_gemv_template`, `bmm_general_template`, and the CuTe families' `fmha{,_split,_kv8,_decode}_template`, `gated_mlp_template` and `recurrent_step_template` |
| `csrc/decoder/ctc/` | GPU CTC launcher + binding (`ctc_decoder.cu`, `ctc_decoder_jit_binding.cu`); `ctc/cpu/` holds the CPU-side C++ decoders compiled into `_C.so` — greedy search, prefix beam search, WFST beam search (via k2), the streaming WFST decoder, `ContextGraph` for phrase boosting, and shared `common/utils` |
| `csrc/decoder/wfst/` | In-tree GPU WFST decoder (TVM-FFI JIT). Its exact-semantics CPU reference oracle is **test-only** and lives separately under `csrc/tests/wfst/`, out of the production decoder library. |
| `csrc/pybind/` | pybind11 module for the CPU decoder bindings, the alignment bindings, the packing planner, the streaming feature ring and legacy enums (`pybind_main.cpp`, `pybind_decoder.h`, `pybind_alignment.h`, `pybind_packing.h`, `pybind_streaming.h`) |
| `csrc/alignment/` | The post-decode alignment pass in C++ — emission frames → per-token spans → words, plus `extract_beam_tokens` / `extract_beam_row`, which turn a padded `[batch, beam, max_len]` host tensor into nested lists.  Not a kernel: plain host data shuffling, compiled into `_C.so` |
| `csrc/packing/` | The Conformer's sequence-packing planner (`packed_layout.cc`, bound as `_C.packing`): a batch's packed extent, and every index of its layout at a capacity, written into one page-locked buffer.  The host half of a packed forward a CUDA graph replays, where numpy's per-call overhead was most of the step loop's time; `oasr/models/conformer/packing.py` keeps the numpy reference |
| `csrc/streaming/` | The streaming step loop's feature-ring append (`feature_ring.cc`, bound as `_C.streaming`): one call per tick for every ready stream, instead of a Python-to-ATen crossing per slice.  `oasr/engine/input_processor.py` keeps the Python reference (`OASR_STREAMING_NATIVE=0`) |
| `csrc/tokenizers/` | The rendering half of the `symbol_table` tokenizer kind (`token_pieces`), which the word grouping calls once per finished hypothesis |

Three launcher/binding pairs do not live at the `csrc/` root: the GPU CTC
decoder's (`csrc/decoder/ctc/`, JIT generator `oasr/jit/ctc_decoder.py`), the
GPU WFST decoder's (`csrc/decoder/wfst/`, `oasr/jit/wfst_decoder.py`) and that
decoder's test-only CPU reference (`csrc/tests/wfst/`, the same generator
module). Everything else follows the flat convention.

### The three-header CUTLASS pattern

Each CUTLASS kernel family splits config, template, and dispatch:

| Header | Purpose | Example (GEMM) |
|---|---|---|
| `cutlass_*_configs.h` | Config structs (`CutlassGemmConfig`, `CutlassGemmConfigSm90`) and per-SM arch traits (`CutlassArch<SM>`); the default configs are apart, in `default_config.h` ([below](#one-default-configuration-per-architecture)) | `gemm/cutlass_gemm_configs.h` |
| `*_cutlass_template.h` | CUTLASS kernel template parameterized by a config | `gemm/gemm_cutlass_template.h` |
| `<family>.cuh` | Public dispatch interface (pinned to `OASR_TARGET_SM`, or portable through `OASR_DISPATCH_SM`) | `gemm/gemm.cuh` |

The 8-bit families name theirs `scaled_mm_cutlass.h` and
`scaled_conv_cutlass.h`; those choose the activation's epilogue, and the
architecture is fixed by the config the caller renders.

Non-CUTLASS kernels (depthwise and causal Conv1D, Norm, Activation) have no
config or dispatch header: the kernels and the typed launchers that choose
between them share one `.cuh`. A launcher takes the 128-bit vector path when the
extent it vectorizes is a whole number of vectors *and* every operand accessed in
vectors is 16-byte aligned, and the scalar path otherwise. Checking the extent
alone is not enough: an odd-offset view then faults with `misaligned address`.
None of these kernels branches on the GPU architecture: one source serves every
GPU, compiled for the one it runs on.

The three CuTe families (attention, the gated MLP, the recurrent step) keep the
same three roles but split the template into CUTLASS 3.x-style collectives: the
config is `cutlass_*_configs.h`, the template is a mainloop + epilogue composed
by an arch-free kernel shell, and the dispatch is `*_launch_template.h` — see
[The C++ CuTe families](#the-c-cute-families).

### Dispatch modes

| Kernel family | Mode | Config source | Source generation |
|---|---|---|---|
| GEMM, BMM, GroupGEMM | **jinja** | `cutlass_gemm_configs.h` | Jinja renders `.cu` with baked-in config |
| Dense Conv1D / Conv2D | **jinja** | `cutlass_conv2d_configs.h` | Jinja renders `.cu` with baked-in config; each tactic exports strict BTC/KSC Conv1D and NHWC/KRSC Conv2D entry points. SM75–89 and SM120 use the CUTLASS 2.x implicit GEMM; SM90/SM100 use the 3.x `conv::CollectiveBuilder` — see [Conv2D on SM90/SM100](#conv2d-on-sm90--sm100) for why that config is *not* a copy of the GEMM one. A Conv2D with fewer than 8 input channels runs on cuDNN instead (`csrc/cudnn_conv2d_kernel_launcher.cu`), or on sm_90, for the shapes they serve, on the small-channel kernels below. A Conv1D whose input or output channels are not a multiple of 8 runs on cuDNN |
| Depthwise / causal Conv1D | **direct** | `conv1d.cuh` | Depthwise launchers pick the vector or scalar path; the causal kernel is scalar |
| Grouped / depthwise Conv2D | **direct** | `grouped_conv2d.cuh` | NHWC 3×3/7×7 specializations; bias and optional activation share the convolution launch. Padding may be `(before, after)` on either axis, and `lengths` makes the rows of `x[n]` past `lengths[n]` read as zero: a causal stem's masked, padded copy of a 256-channel activation is then never written. It also holds the subsampling stems' dense kernels (at most nine input taps, chosen over cuDNN on sm_90 by `_small_channel_eligible`): `smallChannelConv2d3x3Kernel` for the one-channel 3×3 window every in-tree front end opens with (U2++, Nemotron, Zipformer) -- input rows staged in shared memory, taps in registers, grid-stride tiles, an interior path with no bounds test; it writes at up to 1.8 TB/s on H100, 0.29–0.47× of cuDNN's time on U2++'s 1→256 -- and `smallChannelConv2dKernel` for any other window. Both accumulate in one order, bit-identical to the generic grouped kernel |
| Norm | **direct** | `norm.cuh` | The launcher picks the vector or scalar path; a row-wise norm sizes its block from the hidden size |
| Activation | **direct** | `activation.cuh` | The launcher picks the vector or scalar path, in blocks of 256 threads |
| Pooling | **direct** | `pooling.cuh` | 128-bit channel vectors in BTC layout when both operands are aligned, scalar otherwise; specialized 2×2, generic, and narrow-channel launches |
| Slot state | **direct** | `slot_state.cuh` | One warp per work item (a 4 KiB chunk of a wide row, or several narrow rows); the vector width per state is the widest that divides its addresses and strides |
| Recurrent | **direct + CUTLASS** | `recurrent/recurrent.cuh` + `recurrent/recurrent_cutlass{,_sm90}.cuh` | fused low-latency GEMV at small batch, shared-weight batch warps for cohorts, sequence-wide input projection, state epilogues, autotuned Stream-K/Split-K for wide states, and TMA warp-specialized collectives on SM90/SM100 |
| Fused attention, gated MLP, recurrent step (C++ CuTe) | **jinja (per variant)** | `cutlass_{fmha,gated_mlp,recurrent_step}_configs.h` + the CuTe-free tile headers | Jinja renders one `.cu` per variant of a *cell*; the tile is derived (attention) or chosen from a compiled table (MLP, recurrent step) — see [The C++ CuTe families](#the-c-cute-families) |
| 8-bit GEMM and convolution | **jinja** | `cutlass_scaled_mm_configs{,_sm90}.h`, `cutlass_scaled_conv_configs.h` | Jinja renders one `.cu` per production tile, plus the int8 GEMM's small-M GEMV variants — see [quantization.md](quantization.md) |
| GEMM + log-softmax, softmax, top-k, FFT, features, 8-bit quantize, fp8 KV store, CTC and WFST decoders, transducer decodes | **direct** | their `.cuh` | Static sources under `csrc/`; the GEMM + log-softmax one runs the architecture's [default tile](#one-default-configuration-per-architecture) |

### Pinned and portable modules

A module is compiled in one of two modes. Which one is a property of the
build, not of when it happens: either can be built on first use or ahead of
time.

| | Pinned | Portable |
|---|---|---|
| `OASR_TARGET_SM` | defined: one architecture family | undefined |
| `-gencode` targets | one | one per architecture of the list |
| Architecture chosen | when the module is generated | at run time, from the device (`OASR_DISPATCH_SM`) |
| Which modules | all of them | the launchers written for it |
| Exported functions | per tile where a family has tiles (`gemm_<tile>`) | fixed (`gemm`) |
| Built by | the JIT for the device it finds; `oasr.aot` once per architecture | `oasr.jit.portable`; `oasr.aot --portable` |

The portable mode is the headers' own: `gemm.cuh`, `group_gemm.cuh`,
`gemm_log_softmax.cuh` and `conv2d.cuh` each take the architecture's
[default configuration](#one-default-configuration-per-architecture) and wrap
the choice in `OASR_DISPATCH_SM`, which is a `constexpr` when `OASR_TARGET_SM`
is defined and a `switch` on the device's architecture when it is not. The
recurrent launcher takes its architecture-neutral composition in that mode.
So `csrc/{gemm,group_gemm,gemm_log_softmax,conv2d,recurrent}.cu` compile both
ways, and `oasr/jit/portable.py` lists them (`PORTABLE_SOURCES`) and builds
their `<family>_portable` modules. The WFST decoder is in the list too, for
another reason: it has no architecture-specific kernel at all, so its sources
build for one target or for many unchanged.

A portable module is a baseline, not a replacement. It runs the architecture's
one default configuration for every shape; the tiles the shape heuristic and
the autotuner choose between are rendered per architecture and are pinned by
construction. The engine's layers call the pinned modules. A portable one
serves in a pinned module's place in exactly one situation -- the pinned
module cannot be had and compiling is forbidden -- and says so when it does:
[when a backend cannot be had](#when-a-backend-cannot-be-had).
`oasr.jit.portable.load("gemm")` hands the module to a caller who wants one
binary for several GPU generations.

A binary runs only where it lists a target. `a`-suffixed targets (`sm_90a`,
`sm_120a`) are not forward compatible and a newer generation does not run an
older one's code, so a portable build names every generation it must serve:
`OASR_CUDA_ARCH_LIST="8.0 9.0a 12.0a"`. A launch on a GPU the binary has no
image for raises. A GEMM passes on CUDA's own message (`no kernel image is
available`); a dense Conv2D says only `operation not supported`, and a GEMM with
log-softmax `unknown error`.

Nothing on the serving path builds the portable mode, so it is kept alive by its
tests: `tests/kernels/test_aot.py` builds each portable module and runs it
against a reference on the test GPU (`tests/decoders/test_wfst.py` the WFST
decoder's), and the `aot` workflow compiles them for several architectures at
once on every change to the kernel sources. That is not hypothetical care: the
grouped GEMM's Hopper and Blackwell branches did not compile for months, and
nothing noticed, because nothing built them.

`CUDA_ARCHITECTURES` (`CMAKE_CUDA_ARCHITECTURES`) configures the CMake graph,
which builds `oasr/_C.so` and compiles no kernel. The kernels' architectures
are the JIT's device, or `OASR_CUDA_ARCH_LIST`.

### One default configuration per architecture

`include/oasr/gemm/default_configs.inc` holds one GEMM configuration, and one
Conv2D configuration, per GPU architecture. It is the only place either is
spelled:

```cpp
OASR_GEMM_DEFAULT_MMA(80, 64, 128, 64, 32, 64, 64, 3)        // sm, block m/n/k, warp m/n/k, stages
OASR_GEMM_DEFAULT_WGMMA(90, 128, 64, 64, 1, 1, 1, 3, 0)      // sm, tile m/n/k, cluster m/n, sms, stages, pingpong
```

| Reader | How | What it makes |
|---|---|---|
| C++ | `oasr/gemm/default_config.h` (and `oasr/conv/default_config.h`) includes the file with the macros defined | `DefaultGemmConfig<SM>::type`, which every dispatching header names instead of a tile |
| Python | `oasr/jit/default_configs.py` parses the same lines | `oasr.jit.gemm.GEMM_DEFAULT`, `oasr.jit.conv.CONV2D_DEFAULT` |

So three kernels that used to be chosen in three places are one: the variant a
shape runs when neither a tuning entry nor the cost model names another
([Shape-aware backend selection](#shape-aware-backend-selection)), the kernel a
portable module runs, and the GEMM inside the fused `gemm_log_softmax` launcher.
They were not: the headers ran a `16x128x64` tile and Python a `128x128x64` one.
On the CUTLASS 2.x architectures a default must stay in the
[batch-invariant](#batch-invariant-gemm-batch_invarianttrue) class (one 64-wide
K tile, not sliced), which also makes the choice of default invisible in the
output: every member of the class gives a row the same bits.

**How a GEMM line is chosen.** `scripts/gemm_default_config.py rank` reads the
tuner's measurements for an architecture and scores every candidate by its
geometric-mean slowdown against the best kernel of each cell of the shape
census, cuBLAS included. A cell a candidate was not measured in counts as that
cell's slowest: the tuner screens, so a candidate's measured cells are the ones
that flatter it. Candidates within 2 % of the best are told apart by total time
over the cells all of them were measured in, which is where a large problem
counts for more than a small one. `... measure` takes named candidates and
measures each on every cell of a list on the GPU at hand, with the tuner's
protocol. The table's header says which architectures were measured and which
inherit a neighbour's line. The Conv2D lines were not measured this way. An
untuned dense Conv2D on a CUTLASS 2.x architecture starts from its line and
takes the narrowest compiled N tile that still covers its output channels
(`oasr.jit.conv.select_default_conv2d_config`): less work, the same bits.

`tests/kernels/test_default_configs.py` holds the arrangement: no dispatching
header spells a tile, every line is a variant the architecture's generator
emits (the module that is compiled must contain the default it is asked for by
name), and on a GPU whose default is a CUTLASS 2.x kernel the portable `gemm`
and the pinned default variant give the same bits.

### When a backend cannot be had

Every family has a best backend and, usually, others that compute the same
function more slowly. `oasr/jit/fallback.py` is the one rule for stepping down
that list, fastest first:

| Family | Order |
|---|---|
| `gemm`, `gemm_activation`, `group_gemm`, `gemm_log_softmax` | the pinned module (tuned variants) → the portable module |
| `conv2d` (dense and grouped), `recurrent`, `wfst_decoder` | the pinned module → the portable module |
| attention (`fmha`), unnamed (`auto`) | the tuned or preferred lane → the other fused lane, where it serves the call (not the CuTeDSL one on sm_90, which runs there only when named) → SDPA |
| gated MLP, recurrent step (`auto`) | the preferred fused lane → the other → the unfused path |

**A backend is passed over for one reason: it cannot be had in this process.**
That is `JitDisabledError` -- nothing precompiled matches this device and
these sources, and `OASR_DISABLE_JIT` forbids compiling. A backend that
*fails* (a compile error, a launch that faults, a wrong shape) is never stepped
past: that would turn a defect into a slowdown and a green test run. With the
JIT enabled nothing here engages, so a development machine and the test suite
see every failure as one. The gated MLP and the recurrent step do not follow
this rule yet: when a lane fails to build or load, for any reason and with the
JIT enabled too, their arbiters log a warning and try the next one.

Each step keeps three promises:

- **Hardware.** A stand-in is loaded only if it was built for this device's
  architecture: a provider's manifest lists its targets and the lookup matches
  them.
- **Constraints.** The stand-in comes through the same lifecycle, so it is not
  compiled where compiling is forbidden either. When nothing is left the error
  names every backend and why it was passed over.
- **Correctness.** A stand-in computes the same function. A portable GEMM runs
  the default configuration, unsplit, for every shape -- what is lost is the
  shape-aware choice of tile, split-K and Stream-K included; the cuBLAS route a
  tuning entry may name still runs, since it needs no module. A lane steps down
  only to a lane that serves the call's masks and layout. A caller that *named*
  an attention lane (`OASR_ATTN_BACKEND=cute`, `backend="cxx"`) is not stepped
  past: naming one requires it. A named gated-MLP or recurrent-step lane that
  cannot be had gives way to the unfused path.

A step is remembered, because the caller above a refusal asks again on every
call. A module that was refused is not looked for again while compiling stays
forbidden, and an attention geometry (head dim, dtype, head counts, layout,
masks) whose CuTe-DSL kernel was missing goes straight to its stand-in lane
from then on. Without that, a stepped-down attention call cost three times the
call it was for, most of it spent being refused.

Not every entry point steps down. Packed attention (`fmha_varlen`), the FP8-KV
attention kernels, `bmm`, the 8-bit GEMM and convolution, the cuDNN convolutions
and the CUDA-core families (normalisation, activations, Conv1d, the CTC decoder,
...) have no stand-in: where their module cannot be had they are refused by
name, as before. A CUDA-core module has no tile to lose, so there is nothing a
portable build of it would trade away -- only the WFST decoder and, inside the
portable `conv2d` module, the grouped Conv2D have one so far.

Nothing is silent (rule 3). The first step in a family is logged once at
WARNING; `oasr.jit.fallback.fallbacks()` lists every one for the process;
`oasr jit status` says beforehand which modules have a stand-in in reach, and
`oasr doctor` reports a deployment that would run on stand-ins as a warning and
one that would be refused as a failure.

### Conv2D on SM90 / SM100

The CUTLASS 3.x implicit-GEMM conv builder is close enough to the GEMM one to
invite a copy, and far enough away that the copy does not compile. Four
differences, each load-bearing:

| | GEMM | Conv |
|---|---|---|
| K mode of `TileShape` | flat `Int<BK>` | **nested** `Shape<Int<BK>>` — implicit GEMM's K axis is the filter's (C, S, R) modes |
| Mainloop schedule | pingpong / cooperative | `conv::KernelScheduleAuto`; SM90 conv has **one** schedule (CUTLASS's own auto-selector has the cooperative branch commented out, and `conv/dispatch_policy.hpp` `static_assert`s on the persistent tags) |
| 2-SM SM100 atom | named by the config (`kSMs`: `SMTypeAdapter` picks the atom and the schedule) | not named: it comes from the **cluster**. Both take the M tile as-is; doubling it here is `"Invalid TileShape_M."` |
| `Arguments` | leading `GemmUniversalMode` | the mode-less constructor — SM90's `ConvUniversal` inherits `GemmUniversal` and has the mode, SM100's does not |

Two tile rules bound the space, both measured by compiling the grid rather than
documented upstream, and both enforced as filters in `oasr/jit/conv.py` because
a single unbuildable variant fails the whole JIT module:

- **SM90** — `(BM + BN) * BK * 2 ≤ 106,496 B`. `StageCountAutoCarveout` has to fit
  two stages plus the epilogue into Hopper's 227 KiB; above that it resolves to
  zero stages and the build stops.
- **SM100** — a 256-row tile requires `cluster_m == 2`.

The tile ladders themselves are **unmeasured**: they span the M range at two N
widths. They are also sized against build cost — each 3.x conv translation unit
peaks near 3.7 GB in `cicc`, and a build on first use only bounds its
parallelism when `MAX_JOBS` is set (`python -m oasr.aot` and
`oasr tune prebuild` take `--jobs`).

On sm_90 `oasr.layers.Conv2d` does not run these kernels: a dense convolution
that is not pointwise and has eight or more input channels goes to cuDNN through
`F.conv2d`, which measured faster on H100 (`CONV2D_CUDNN_SMS` in
`oasr/layers/_backend.py`). `oasr.conv2d` and the dense Conv1D still run them.

### Recurrent execution paths

The CUDA FP16/BF16 recurrent waist retains two complementary implementations:

- `recurrent/recurrent.cuh` owns the latency path. A CTA computes one hidden unit
  of one batch row, all four gates together for an LSTM. From four rows up the
  cohort specialization stages that unit's weights in shared memory (when they
  fit) and reuses them for up to 32 rows, one warp each. Affine accumulation,
  bias, gate activation, and state writes share a launch.
- `recurrent/recurrent_cutlass.cuh` owns the throughput path. The input affine is one
  sequence-wide OASR GEMM. LSTM weights are cached in `[hidden, gate, K]` order,
  so the four gates for a cell are adjacent; the recurrent CUTLASS epilogue can
  apply i/f/g/o and write h/c directly. Vanilla RNN uses the common tanh/ReLU
  CUTLASS epilogue and writes the hidden state directly. Matrix-C and output
  leading dimensions are independent, so BTC input projections feed the
  recurrence as strided batch rows without a transpose or intermediate copy.

The recurrent autotuner compares 16/32/64-row M tiles, Stream-K, and parallel
Split-K. LSTM also exposes serial Split-K: its custom epilogue delays the
nonlinear state transition until the final K partition and reuses GEMM's
self-restoring semaphore path, avoiding a workspace clear per timestep.
Parallel Split-K and
Stream-K materialize one interleaved LSTM gate tile before the state finalizer;
this costs one extra launch but is mathematically safe and can expose more SM
parallelism for a thin M and large K. Vanilla RNN excludes serial Split-K
because applying tanh/ReLU to an intermediate K partition is incorrect.

**The new state is never written over the old.** At one timestep a single
launch reads `initial_h` while other CTAs of it already store `final_h`, so an
in-place call (`final_h=initial_h`) returns half-updated state: on an RTX 5090
the scalar LSTM and RNN, the tensor-core LSTM and the fused step all did. Every
recurrent launcher but the slot steps therefore refuses an output that shares
storage with an input (`oasr::StorageOverlaps` in `csrc/tvm_ffi_utils.h`, exact
for row-strided views, so two column halves of one buffer are fine). A layer's
outputs may share storage with each other: the single-timestep cell ring *is*
`final_c`. The fused step's two may not. The slot steps keep their state in the
caller's buffers: `state_h` is a ring of two slices, one read while the other is
written, and `state_c` is updated in place, each element by the one thread that
reads it. The CuTeDSL step checks nothing on the host, so the fused path leaves
it for the decomposed one when the state overlaps.

The direct kernel remains the default where it measured faster, and on Turing,
where the crossover was not measured. The crossovers are tables by hidden width
(`_TENSOR_CORE_MIN_BATCH_STEP` and `_SEQ` in `oasr/layers/recurrent.py`). For a
single timestep an LSTM up to 256 wide takes tensor cores from 128 rows, one
wider than 768 from 32; for a longer sequence those are 32 rows up to 256 wide
and a single row above 1536. A `recurrent` tuning file answers first for the
shapes it covers. A tensor-core GEMM can underfill the device at small M, and
packing/projection plus dependent GEMM launches may cost more than the work
saved. `benchmarks/kernels/recurrent.py` exposes `native`, `cutlass16`,
`cutlass32`, `cutlass64`, `streamk`, `splitk`, and `serial_splitk` (LSTM only)
arms so architecture-specific crossover changes are measured instead of
inferred. The focused matrix is `benchmarks/testlists/recurrent_tactics.txt`.

**Architecture mapping.** Every target gets a CUTLASS 2.x composition, and
SM90/SM100 additionally get a 3.x one.

`recurrent_cutlass.cuh` holds the 2.x side. For FP16/BF16 that API specialises
exactly two arch tags, so every target maps onto one of them:

| JIT target | CUTLASS tag | MMA | Stages |
|---|---|---|---|
| 75 (Turing) | `Sm75` | `m16n8k8` | 2 |
| 80, 86, 89, 90, 100, 120 | `Sm80` | `m16n8k16` | 3 |

Turing needs its own row twice over: a narrower MMA, and a `kernel::DefaultGemm`
that is specialised for a two-stage pipeline and no other stage count. Nothing
between the two rows is usable — `Sm86` has no 2.x tensor-op specialisation at
all, and `Sm89`/`Sm90` have one whose `DefaultGemmConfiguration` covers FP8
only — so Ada, Hopper and Blackwell all run the SM80 composition, which is
forward compatible and keeps one epilogue output-thread mapping across them.
Two `static_assert`s pin the arch/stage and arch/instruction-shape pairings, so
a remap that would issue an instruction the target lacks fails at compile time
instead of at decode.

`recurrent_cutlass_sm90.cuh` adds the CUTLASS 3.x collective path — TMA plus
wgmma on Hopper, tcgen05 on Blackwell datacenter — as two extra tactics,
`tma_64` (id 6) and `tma_128` (id 7). It is compiled only for targets 90 and
100 (an sm_103 device's target is 100), the two whose 3.x `OpClassTensorOp`
builders accept FP16/BF16; SM120's is restricted to F8/F6/F4. Everywhere else
the two ids are *refused* rather than rerouted, and the autotuner does not
offer them. Hopper's cooperative schedule `static_assert`s on an M tile below
128 rows, so the 64-row tile takes the pingpong schedule; SM100 selects from
`kSMs` and ignores the flag, which is why one pair of configs covers both.

On the 3.x path the LSTM is *decomposed*: the collective GEMM materialises one
gate-interleaved tile and the existing finalizer applies the state transition.
The fused custom epilogue cannot come along — it reconstructs logical
coordinates from a `PredicatedTileIterator` thread map, and 3.x replaced that
with cute layouts and an epilogue visitor tree, where a four-gates-to-one-cell
column reduction is not an elementwise node. The vanilla RNN has one gate, so
its nonlinearity stays fused in the collective epilogue.

The layer's *automatic* tensor-core selection still requires compute capability
8.0 (`oasr/layers/recurrent.py`), because the crossover was not measured on
Turing; there the path is reachable through the functional API and the
autotuner.

### Conventions

- **The output tensor is the first parameter** of every TVM-FFI launcher.
- Launchers take N-D tensors and flatten with `FLATTENED_ROWS` rather than
  making Python call `reshape(-1, K)`.
- Output allocation stays in **Python** (`new_empty` varargs) — allocating in
  the C++ launcher was measured and is slower.
- The GEMM and tuned BMM launchers enforce the CUTLASS alignment-8 rule
  uniformly via `RequireGemmAligned`, with a message naming the fix. The general
  BMM lane takes any `N` and `K`. The grouped GEMM has the rule but no check: an
  `N` or `K` off 8 faults the device (`misaligned address`).
- **A GEMM or Conv2D launcher checks every operand before it takes a pointer**
  (`CheckGemmOperands` and its siblings in `csrc/tvm_ffi_utils.h`): device,
  element type, shape, contiguity, the size of `out`, and that `out` shares no
  memory with an input. `oasr.layers` always passes valid operands, but
  `oasr.gemm(..., out=)` is public, and a short `out` used to be a write past
  the tensor. A wrong operand raises `TypeError` (device, dtype) or
  `ValueError` (shape, layout), not the `RuntimeError` of a failed launch. Two
  launchers check less: the general BMM lane and the grouped Conv2D raise
  `RuntimeError` and do not look for shared memory. Two check hardly at all: the
  cuDNN Conv2D (fewer than 8 input channels) and the portable one look only at the
  device, the ranks and the input's type (the portable one at the 2 GiB limit
  too), so a short `out` there is still a write past the tensor.
- **One convolution launch addresses at most 2 GiB per tensor.** CUTLASS's
  implicit-GEMM convolutions use 32-bit byte offsets and refuse anything larger;
  the launchers say so via `CHECK_CONV_LAUNCH_BYTES`. Every `oasr.conv*` entry
  point therefore splits an oversized batch into launches over row slices
  (`_row_slices` in `oasr/functionals/conv.py`) — exact, because convolution
  rows are independent — before choosing a backend, and refuses a single row
  that is already too large. A 1×1 Conv2D that runs as a GEMM is not split. The
  in-tree grouped, depthwise and depthwise-1D kernels offset whole rows in 64
  bits and positions within one in 32, and their launchers refuse a row past
  that; 64-bit arithmetic in the inner loop measured 1.8–4.6% slower on
  depthwise shapes.

## The JIT pipeline

| Module | Role |
|---|---|
| `oasr/jit/core.py` | `JitSpec` (static sources) and `JinjaJitSpec` (Jinja-rendered), `gen_jit_spec()` (pinned), `gen_portable_jit_spec()`, `gen_jinja_jit_spec()`, and the lifecycle `try_load()` / `build()` / `load()` behind `build_and_load()` |
| `oasr/jit/artifacts.py` | Precompiled providers: where they are looked for, the manifest, and `find()`, which returns a module only when its source key and architectures match |
| `oasr/jit/portable.py` | The portable modules: which launchers build without `OASR_TARGET_SM`, their generators and `load()` |
| `oasr/jit/cute_dsl.py` | `CuteDslJitSpec`: a CuTe-DSL kernel as a module with the same lifecycle -- exported as an object, kept in the JIT cache, found in a provider |
| `oasr/jit/fallback.py` | Which backend serves a family when its first choice cannot be had, and the record of every step |
| `oasr/jit/default_configs.py` | Python's reader of `include/oasr/gemm/default_configs.inc`, the one table of default GEMM and Conv2D configurations |
| `oasr/aot.py` | `gen_all_modules()` (every module a server loads) and the ahead-of-time builder, `python -m oasr.aot` |
| `oasr/jit/templates.py` | Jinja2 rendering (`get_template_env()`, `render_template()`) |
| `oasr/jit/env.py` | Path constants (`OASR_TEMPLATE_DIR`, `OASR_JIT_DIR`), `cutlass_version_stamp` |
| `oasr/jit/cpp_ext.py` | The compile and link commands (`build_commands`), the `build.ninja` made from them, and their part of the cache key (`build_identity`) |
| `oasr/jit/<family>.py` | Per-family generators: `gemm`, `conv`, `norm`, `activation`, `pooling`, `recurrent`, `slot_state`, `softmax`, `topk`, `fft`, `features`, `quant`, `kv_quant`, `scaled_mm`, `scaled_conv`, `transducer`, `ctc_decoder`, `wfst_decoder` |
| `oasr/jit/fmha.py` | Fused attention, C++ CUTLASS/CuTe lane — one module per `(sm, dtype, head_dim)` **cell**, holding every feature variant; the fp8-KV and the Hopper kernels are cells of their own |
| `oasr/jit/gated_mlp.py`, `oasr/jit/recurrent_step.py` | The gated-MLP and recurrent-step C++ CUTLASS/CuTe lanes — one module per `(sm, dtype, activation)` / `(sm, dtype, kind)` cell |
| `oasr/jit/arch_facts.py` | The Python mirror of `include/oasr/common/{arch_facts,tile_rules}.h` the three CuTe lanes' tile mirrors are built on |
| `oasr/jit/attention.py`, `oasr/jit/mlp.py`, `oasr/jit/recurrent_cute.py` | The backend arbiter of each CuTe family, **and** its CuTeDSL lane — different model, see below |
| `oasr/jit/selection.py`, `oasr/jit/{attention,mlp,recurrent}_select.py` | The `fmha`, `gated_mlp` and `recurrent` tuning families: the lane, path and tile a tuning file names for a shape |
| `oasr/jit/measured.py` | The GPU each hand-timed routing table was measured on, and the record of its use on another |
| `oasr/jit/cute_runtime.py` | `current_stream()`, the stream handle a CuTeDSL kernel is called with |
| `oasr/jit/cubin_loader.py` | The build lock (`locked_compile`), the completeness check of a cached library, atomic writes |
| `oasr/jit/errors.py` | `JitBuildError`, `JitBuildLockTimeout`, `JitDisabledError`, `VariantUnsupportedError` |
| `oasr/compilation_context.py` | Which architectures to compile for: the current device (`current_device_capability`, asked of the driver so that no CUDA context is created at import) and the list of a portable or ahead-of-time build (`CompilationContext`, from `OASR_CUDA_ARCH_LIST` or the visible devices) |

Compiled modules are cached in `~/.cache/oasr/jit/<name>/<key>/` (`OASR_JIT_DIR`).
The key covers what is compiled, how, and with which tools:

- **What:** the sources (a rendered one by its text), the `include/` tree and
  the `csrc/` headers by relative path and content, and the CUTLASS version
  stamp.
- **How:** the expanded compile and link commands, whatever put each flag
  there: the module, `OASR_EXTRA_{CFLAGS,CUDAFLAGS,LDFLAGS}`, `CC`, `CXX`,
  `OASR_NVCC` or the arch list.
- **Which tools:** nvcc's build and the host compilers' and TVM-FFI's versions.

Where the checkout sits is not in the key. Its root is replaced by a
placeholder in the commands, so worktrees with the same sources share
libraries. The tools' own paths stay in, because they select the tools.

A rendered source stays in memory until its module is built. The build writes
it into the key's directory, under `gen/`, so the file a build compiles is
always the text its key hashed. Renderers used to write a shared path named
after the variant, and another checkout rendering different text could
replace that file between the hash and the compile.

The key has no device in it. A process compiles for one architecture: the
current device's, or the one `OASR_CUDA_ARCH_LIST` names. It keeps one module
per family, so `ASREngine` refuses a device of another architecture at
construction (`jit.core.require_device_family`). On a host with mixed GPUs,
run one process per architecture and select its GPUs with
`CUDA_VISIBLE_DEVICES`.

A module is built under a file lock to `<name>.so.partial` and renamed into
place only once the link has finished (`cubin_loader.locked_compile`), so the
cached name never refers to a partly written library. That matters more than
it looks: `dlopen` of a truncated library does not raise, it kills the process
with `SIGBUS`. A process that finds a module mid-build therefore waits on the
lock instead of loading it, and a build killed mid-link leaves only the
`.partial`, which the next build discards. Before loading, `build_and_load`
also checks that every section and segment the ELF headers describe is in the
file (`is_complete_shared_object`) and rebuilds a library that fails.

A failed build is not repeated:
- **In one process:** once a module's build fails, later calls raise
  `oasr.jit.errors.JitBuildError` with the original error, without building.
  The failure belongs to the key, meaning the same sources, flags and tools.
  The module getters are `functools.cache`-wrapped, and that caches results but
  not exceptions, so each call used to pay for the whole compile again.
  `oasr.jit.core.forget_failed_builds()` re-arms the build once the cause is
  fixed, and `clear_cache()` does the same.
- **Across processes:** a process that was waiting on the build lock when the
  build failed gets that failure too, instead of running the same build after
  it. The builder records its failure in `<name>.so.failed` before releasing
  the lock. A process that arrives after the failure builds again, so a fixed
  cause is picked up.
- **While waiting:** a waiter logs every 30 s, naming the process that holds
  the lock. After `lock_timeout` (600 s) it raises `JitBuildLockTimeout`. A
  timeout is not a build failure and is not remembered.

Nothing removes old keys automatically. Every change to a header, a flag or
the toolchain leaves the previous key behind, and so does every one-off
module. `oasr jit prune` removes them explicitly:

```bash
oasr jit prune --dry-run                 # list what would go
oasr jit prune --unused-days 30          # remove keys nothing has loaded in 30 days
oasr jit prune --unused-days 7 --keep 0  # also let a whole unused module go
```

How the prune decides:
- **When a key was last used:** every load touches `last_used` in its key's
  directory. A key built before that stamp existed has only its library's build
  time to go on.
- **What it always keeps:** each module's `--keep` most recently used keys
  (default 1), however old.
- **What it never touches:** a key whose build holds its lock.
- **When to run it:** when no OASR process is starting up. A process that has
  found a library but not yet loaded it would fail if the prune removed it in
  between. A process that already loaded a library keeps running on it.

The default flags (`core._default_cuda_cflags`) include `-DNDEBUG`, which is
how CUTLASS's own release builds compile. Without it, CuTe's device-side
`assert()`s become `__assertfail` calls inside the GEMM mainloop, and ptxas
serialises every wgmma across a function call. A build log shows that as
`C7510: wgmma pipeline crossing function boundary`; every SM90 GEMM kernel had
it. OASR's own kernel sources contain no `assert()`.

Fused attention has **two** kernel lanes and one arbiter over them.

`oasr/jit/attention.py` is the arbiter: `select_backend()`, `set_backend_mode()`,
`fmha_config_supported(...)`, `fmha_backend_for(...)`, `warmup_fmha(...)`. It is
also the CuTeDSL lane — each configuration a `CuteDslJitSpec`
([CuteDSL kernels](#cutedsl-kernels-oasrkernels)) behind a `functools.cache`,
rather than a Ninja JIT spec, which is why it sits apart from the table above.
`select_backend()` probes the device capability eagerly at module load. Under
`auto` it resolves to `"cute"` on sm_80 / 86 / 89 / 120 (`"sdpa"` when the DSL is
absent), to `"cxx"` on sm_90, and to `"sdpa"` elsewhere.

`oasr/jit/fmha.py` is the C++ lane and *is* an ordinary Ninja spec. Jinja
renders one translation unit per feature variant and ninja builds them into one
`.so` per **cell** = `(target_sm, dtype, padded_head_dim)` — the axes that
change the shared-memory layouts and so cannot share a binary. Inside a cell:

    3 (none / causal / local) × 2 (bias) × 2 (dense / paged)   = 12
    + 4 split-KV (unmasked only)                                = 16
    + 2 single-query decode (dense / paged; sm_90, sm_120)      = 18
    + 1 static binding

Everything else is runtime, not a compile axis: head counts, page size, window
bounds, `cache_seqlens` / `cache_seqstarts`, packed-vs-dense input, and whether
the bias is vectorisable. nvcc parallelises across translation units but not
within one, so a cell costs about one variant's wall time on a many-core box and
then covers every shape that cell will ever be asked for.

`select_backend()` answers a *mode* question and cannot see the shape.
`fmha_backend_for(...)` answers the rest — whether the preferred lane can serve
*this* call, and what to degrade to when it cannot. The case that needs it is
the sliding window, which the C++ lane has and the CuTeDSL one has no argument
for.

### CUTLASS

CUTLASS is the **`3rdparty/cutlass` git submodule, pinned to v4.9.0**.
`git submodule update --init` is what provides it — CMake fetches only pybind11.
Nothing links it: every CUTLASS kernel is JIT-compiled, so `oasr/jit/env.py`
hands the include directories to `nvcc` at runtime.

An installed package has no checkout beside it, so the build copies what the
JIT reads — `csrc/`, `include/`, and CUTLASS's `include/`,
`tools/util/include/` and license — into `oasr/_data/` at the same relative
paths (`setup.py`'s `KERNEL_SOURCES`), about 3 MB compressed. `env.py` takes
the checkout when the package sits in one, else that copy, and the JIT cache
key abstracts either root, so a wheel and a checkout with the same sources
share compiled modules.

Its `version.h` is folded into the JIT cache key. Without that, `build_and_load`
short-circuits on an existing `.so` and a submodule bump keeps silently loading
binaries built against the old headers. **Editing a vendored CUTLASS header
without bumping the version still needs `rm -rf ~/.cache/oasr/jit`.** The stale
libraries also reach every other checkout that shares the cache, so give an
experiment on vendored headers its own `OASR_JIT_DIR`.

The CuTeDSL half of CUTLASS is the separate `nvidia-cutlass-dsl` wheel
(`pip install -e .[attention]`, floor in `oasr/jit/attention.py::MIN_CUTEDSL_VERSION`),
kept at the same 4.9.0 release: the floor is the pin, because the kernels spell
the 4.8+ names (`cutlass.memory`, `cutlass.tensor_utils`). It is **optional**:
`OASR_ATTN_BACKEND=auto` degrades `oasr.fmha` to SDPA when it is absent, except
on sm_90, where `auto` is the C++ lane. The plain wheel is what is installed and
measured, which is its `cu12` code generator; the `cu13` extra adds a second one
that the DSL prefers on a CUDA 13 driver, and it is a different compiler, to be
measured before it is pinned.

What the release changes for a kernel depends on what compiles it:

| Compiled by | What 4.9.0 changes |
|---|---|
| `nvcc` older than 13.3 (the images' 13.0, a 13.2 toolkit) | On sm_75, sm_80, sm_90 and sm_120, nothing in the instructions: every module of a build disassembles to the code 4.6.1 gave. On sm_100 the tcgen05 kernels (GEMM, BMM, Conv2D, the recurrent GEMM, both 8-bit lanes) are other code around the same tensor-core instructions, because the tile scheduler's cluster-launch-control query now declares its outputs read-write. The rest is host code -- a TMA descriptor's 128 KiB out-of-bounds fetch window is closed for every tensor that is not dense for 128 KiB from its base, a small or a strided operand, on any driver (4.6.1 closed it only on drivers up to CUDA 13.1), and a tensor stride of 256 MiB or more no longer overflows the 32-bit scale its TMA coordinates are computed with -- and what refuses to compile |
| `nvcc` 13.3 and newer | The same, plus `#pragma nv_mma_throughput` on every CUTLASS entry point (`cutlass::Kernel`, `device_kernel`, which the C++ CuTe families launch through). It changes no instruction of the kernels built here on sm_90, sm_100 or sm_120. `lstmGreedyKernel` is the one tensor-core kernel with an entry point of its own, so it does not inherit the pragma; given it by hand under 13.4, its code changes and its speed does not |
| The CuTe DSL | A newer code generator and two new passes, so every DSL kernel is other code: measure, do not assume |

`tests/kernels/test_cute_dsl_strict.py` holds the DSL kernels to the release:
each family, and the Hopper kernel cross-compiled from any GPU, compiles under
`CUTE_DSL_WARNINGS_AS_ERRORS=1`, which fails on a deprecated name, a register
spill or an operator whose semantics are moving.

Upstream's epilogue thread map now `static_assert`s that its access width
divides a warp. That is a subset of `oasr.jit.gemm._epilogue_covers_warp`: a
16-column tile at eight elements per access passes the assert and is still
wrong, so the rule stays in the config space.

Evaluations: `.artifacts/cutlass_upgrade.md` (4.4.2 → 4.6.1),
`.artifacts/cutlass_upgrade_490/` (4.6.1 → 4.9.0).

#### Upgrading CUTLASS

The two halves move together, and the pin is in more places than the submodule:

| What | Where |
|---|---|
| The headers | `3rdparty/cutlass` (the gitlink), `ci/modal_app.py::_cutlass_ref` (the fallback literal), `docker/Dockerfile.dev` (`CUTLASS_REF`) |
| The DSL wheel | `pyproject.toml` (`attention`), `oasr/jit/attention.py::MIN_CUTEDSL_VERSION`, `ci/modal_app.py`, `docker/Dockerfile` (`CUTLASS_DSL_VERSION`), `docker/dev/requirements.in` then `docker/dev/lock.sh` |
| The text | this section, `docs/development_image.md`, `CHANGELOG.md` |

Then, in this order:

1. **Read the changelog and the DSL's deprecation list**
   (`3rdparty/cutlass/CHANGELOG.md`, `media/docs/pythonDSL/deprecation.rst`).
   Upstream ships a migration skill beside them
   (`skills/cute-dsl-deprecation-migration`).
2. **Compile everything, for every architecture, before running anything.**
   `oasr tune prebuild --all` with `OASR_CUDA_ARCH_LIST` set to each of `7.5`,
   `8.0`, `8.6`, `8.9`, `9.0`, `10.0`, `12.0` needs no GPU of that kind, and
   `python -m oasr.aot --out-dir DIR --no-pinned --arch "7.5 8.0 9.0a 10.0f 12.0a"`
   compiles the branches a pinned build never instantiates (what the `aot`
   workflow runs, a module per job). Do it with the oldest `nvcc` an image ships
   and the newest one available: a header that a newer toolkit stops including is a
   compile error on that toolkit only.
3. **Disassemble before benchmarking, per architecture.** `cuobjdump -sass` on
   the old and the new library of each module says whether the code changed at
   all, and the cross-compiles of step 2 are enough to ask it of an architecture
   that is not here. Identical code needs no A/B and no re-tuning; a benchmark
   of it measures noise. One architecture does not answer for another: 4.9.0
   left sm_75, sm_80, sm_90 and sm_120 as they were and changed every tcgen05
   kernel of sm_100.
4. **Run the strict test and the DSL families' tests**, then the whole suite
   per family with the checkpoints exported (rule 8).
5. **Benchmark what did change**, arms interleaved: the DSL lanes always, the
   `nvcc` lanes where step 3 found a difference.
6. **Tuning files go stale, on purpose.** Each carries the CUTLASS stamp and its
   runners' library versions as soft validators (`oasr tune status`). Entries
   whose kernels step 3 found identical are still right; entries that choose
   between a DSL lane and another are the ones to re-measure
   (`oasr tune build --family fmha`).
7. **Rebuild ahead-of-time providers**, after warming the JIT cache with the
   served models: a DSL kernel's key holds the DSL version, so right after an
   upgrade none of the kernels the cache has recorded is under the new key, and
   `python -m oasr.aot` would build a provider without the attention and MLP
   kernels.

## The Python functional API

Every entry point is `@oasr_api`-decorated (`oasr/api_logging.py` — debug logging
plus exception context), JIT-compiles on first call via `@functools.cache`,
allocates its output tensor, and calls into the compiled module.

| Module | Exposes |
|---|---|
| `oasr/functionals/gemm.py` | `gemm`, `bmm`, `group_gemm`, and the fused epilogues `gemm_activation` (RELU/tanh-GELU/exact-erf GELU/SWISH) and `gemm_log_softmax` (the CTC head fast path) |
| `oasr/functionals/gemm_torch.py` | Torch/cuBLAS runners — `torch_gemm`, `torch_gemm_activation`, `torch_bmm`, `torch_gemm_log_softmax` — mirroring the CUTLASS launcher contract exactly (output-first, in-place / CUDA-graph-safe, `D = A @ Bᵀ`). Doubles as a `Tactic("torch")` autotuner candidate and as the production dispatch target. Deliberately free of any `oasr.tune` import. |
| `oasr/functionals/norm.py` | `layer_norm`, `rms_norm`, `batch_norm_1d`, `group_norm`, `bias_norm`, `cmvn`; fused `add_layer_norm` / `add_rms_norm` (and their `_residual` forms, which also return the sum), fused norm+activation, and the 8-bit-output norms ([below](#layernorm-with-a-per-token-int8-output)) |
| `oasr/functionals/conv.py` | dense / depthwise / causal Conv1D; dense, grouped and depthwise Conv2D; the fused-activation forms `conv1d_activation`, `depthwise_conv1d_silu` and `conv2d_activation`. A pointwise Conv1D is `gemm`, and a dense NHWC 1×1 Conv2D dispatches as GEMM when it has no padding, unit stride and dilation, and channel counts that are multiples of 8; Conv1D depthwise padding may be an integer or `(left, right)` pair; a grouped Conv2D takes such a pair on either axis, and per-image valid `lengths`. `depthwise_conv1d_varlen` convolves each segment of a packed `(total, C)` row alone, over `cu_seqlens`, reading an optional per-channel `fill` for the taps before a segment's start (a causal module's left context); length-preserving padding only, and bit-identical per segment to `depthwise_conv1d` over the segment with the fill rows prepended |
| `oasr/functionals/activation.py` | standalone exact-erf `gelu`, `sigmoid`, `tanh`, `relu`, `glu`, `swish`, `swoosh_l`, `swoosh_r` |
| `oasr/functionals/pooling.py` | BTC/TC `avg_pool1d` and `max_pool1d`, including symmetric padding and ceil mode (`count_include_pad` for avg; `dilation` and `return_indices` are refused, not ignored) |
| `oasr/functionals/slot_state.py` | `slot_state_gather` / `slot_state_scatter` — `index_select` / `index_copy_` over a list of slot-cached states in one launch (per 48 states), and `rows_dense`, the launcher's layout contract stated in Python |
| `oasr/functionals/softmax.py`, `oasr/functionals/topk.py`, `oasr/functionals/fft.py` | `softmax`, `log_softmax`, `masked_softmax` (one pass over an attention score tensor: an additive bias and two boolean masks, each **broadcast against the scores through its own strides**, so a shifted `as_strided` relative-position window or a `[..., ::ds]` mask slice is consumed where it is), `topk`, `rfft` / `rfft_power` |
| `oasr/functionals/feature.py` | `stft_frame`, `dct_lifter`, `fbank_preprocess`, `mel_log`, `whisper_logmel`, `lfr_gather` — see [features.md](features.md) |
| `oasr/functionals/attention.py` | `fmha(...)` and `fmha_varlen(...)`, the sequence-packed form — see [Fused attention](#fused-attention) |
| `oasr/functionals/attention_external.py` | The opt-in library lanes of `fmha` (`cudnn`, `fa3`, `flashinfer`): what each can serve, and the count of what it refused |
| `oasr/functionals/mlp.py` | `gated_mlp` — a whole SwiGLU/GeGLU gate+up+activation+multiply in one dual-B GEMM, plus `gated_mlp_available` (the routing question, so a layer can ask before building anything) and `gated_mlp_backend` (which of the two lanes answered it). Refuses rather than falling back |
| `oasr/functionals/recurrent.py` | `lstm_layer`, `rnn_layer` (the direct kernels), `lstm_gemm_layer`, `rnn_gemm_layer` (tensor cores), and `lstm_slot_step`, `rnn_slot_step`, one timestep over slot-addressed state |
| `oasr/functionals/transducer.py` | `transducer_greedy_decode`, `transducer_lstm_greedy_decode`, `transducer_beam_decode`, `transducer_beam_topk` — the fused transducer decodes |
| `oasr/functionals/quant.py`, `oasr/functionals/scaled_mm.py`, `oasr/functionals/scaled_conv.py`, `oasr/functionals/kv_quant.py` | `quantize_per_token`, `quantize_static`; `scaled_mm`, `scaled_mm_quant`; `scaled_conv1d`, `scaled_conv2d`; `quantize_kv_store`, `quantize_kv` — see [quantization.md](quantization.md) |
| `oasr/functionals/ctc_decode.py` | `ctc_beam_search_decode` (and `_async`, without the blocking read-back), `GpuStreamingDecoder` — see [ctc_decoder_gpu.md](ctc_decoder_gpu.md) |
| `oasr/decode.py` | `Decoder` / `DecoderConfig`: one offline and streaming interface over the `oasr.decoder` searches, greedy and prefix beam on the CPU, WFST on the GPU by default (`wfst_backend="k2"` for the CPU-side one) |

`oasr/decoder/` holds the Python wrappers for the CPU-side C++ decoders —
`CtcGreedySearch`, `CtcPrefixBeamSearch`, `CtcWfstBeamSearch` (requires k2), and
`ContextGraph` (a phrase-boosting trie) — plus the `k2_available` flag, and the
GPU WFST decoder's wrapper (`wfst_decoder.py`, with graph export and lattices
under `wfst/`). The three searches import the compiled `_C` extension lazily and
delegate to a `_*Core` C++ object. `ContextGraph` and `k2_available` are read
from it when the package is imported: without `_C` they are `None` and `False`.

### LayerNorm with a per-token int8 output

`layer_norm_quant` and `add_layer_norm_residual_quant` (`oasr/functionals/norm.py`)
are LayerNorm and the fused add + LayerNorm with residual passthrough, emitting
the normalized output as per-token int8 (or fp8 e4m3, by the output tensor's
dtype -- a runtime flag in the store, not a second instantiation) plus one fp32
scale per row for an 8-bit GEMM consumer ([quantization.md](quantization.md)). That replaces two launches
(the norm storing T, then `quantize_per_token` reading it back) with one. The
contract is **bit-exactness with that pair**, `torch.equal` on `q`, `scale` and
`residual_out`:

```
layer_norm_quant(x, w, b, eps, qeps)  ==  quantize_per_token(layer_norm(x, w, b, eps), None, qeps)
```

- **One kernel template, two sinks.** `layerNormKernel` and
  `addLayerNormResidualKernel` take a `kQuantOut` parameter. The mean and
  variance passes, the block size and the vector/scalar choice are shared. Only
  the normalize pass's store differs. The plain kernels compile to the same
  instructions as before.
- **What is quantized is the T value.** Each normalized value is rounded to the
  input dtype exactly as the store would round it. The row's amax is taken over
  those values, and `quant::QuantTraits<Q>::quantize`
  (`include/oasr/quant/quantize.cuh`, `Q` int8 or fp8 e4m3) quantizes the held
  values rather than recomputing them. A thread's first vector stays in
  registers. Past 1024 vectors a row, the rest are staged in dynamic shared
  memory, with an opt-in past 40 KiB.
- **The launcher's vector/scalar choice must be LayerNorm's**, decided from the
  hidden size and every pointer the plain norm checks but its output: input,
  weight and bias, and for the add its residual and sum. It fixes each thread's
  accumulation order and hence the bits of the mean. The int8 tensor's alignment
  only decides whether the int8 store is 8 bytes wide.
- **The affine's rounding is spelled out in source.** nvcc contracts
  `n * w + b` into an FMA only when it unswitches the `bias != nullptr` branch,
  and that is a per-instantiation decision. The plain LayerNorm contracted, the
  first `kQuantOut` build did not, and the two then differed by one ulp in a few
  elements per million. Each kernel now writes the rounding it compiled to before
  the change: an `fmaf` in `layerNormKernel` and in the scalar
  `addLayerNormResidualKernel`, `__fadd_rn` in its vector path.
  `tests/kernels/test_norm_quant.py::TestBitExactVsUnfused::test_volume_catches_a_one_ulp_drift`
  is the config that sees such a drift every time; a rows=1000 grid sees it in
  about one config in seventy.

In the layer, `LayerNorm.quantize_output` is armed by
`oasr.quantization.bind_quantization`, never by hand. When armed, `forward`
returns a `QuantizedActivation`, and so does the first element of
`forward_add_residual`. That happens only where the fused kernel applies: CUDA,
fp16/bf16, a contiguous input (and residual), and the `oasr` backend. Everywhere
else the layer returns the plain tensor. `reference_layer_norm_quant` and
`reference_add_layer_norm_residual_quant` are the torch twins: bit-exact in the
quantize, within one int8 step overall, because torch's LayerNorm reduction is
not the kernel's. `RMSNorm` has no quant-out variant yet; the same `kQuantOut`
templating applies to `rmsNormKernel` / `addRmsNormResidualKernel` unchanged.

### Shape-aware backend selection

`gemm`, `gemm_activation`, `bmm` and `gemm_log_softmax` route per shape.
`jit.gemm.select_default_config(op, M, N, K, dtype, sm)` picks:

- a CUTLASS variant — default tile, serial split-K, parallel split-K (`pk`), or
  Stream-K;
- on SM90 and SM100, from either of two lanes. The native one is CUTLASS 3.x:
  TMA plus wgmma (SM90) or tcgen05 (SM100). It includes small 64-row and 64-wide
  tiles at K-tile 64 with 1×1 clusters. The other is the CUTLASS 2.x `mma.sync`
  space, with its split-K and Stream-K, rendered with the Sm80 arch tag
  (`jit.gemm._MIXED_LANE_SMS`). Only the GEMM family takes both lanes; BMM and
  grouped GEMM stay native (`is_native_lane`). CUTLASS's 3.x Stream-K
  scheduler was built and measured, and it won nowhere: its deterministic
  split-K ran about 1.3× behind the unsplit kernel;
- the torch/cuBLAS backend (`oasr/functionals/gemm_torch.py`);
- or, for the CTC head only, the legacy single-call fused launcher.

The rules are **data** — the tuning database (`oasr/tune/database.py`, format
and policy in [autotuning.md](autotuning.md#the-tuning-database)). One file per
`(arch family, kernel family)`: the shipped *system* tier
(`oasr/tune/db/<arch>/<family>.json`: on sm120 `gemm`, `conv1d`, `fmha`,
`scaled_mm` and `scaled_mm_fp8`, on sm90 `gemm`, `fmha` and `recurrent`), and a
*user* tier in `~/.cache/oasr/tune/v2/` written by tuning runs on the machine
that measured them, which wins per signature. An entry is keyed by the static
signature (`gemm|op=gemm|dt=half|N=512|K=256`) and its ascending
`(m_hi, config)` regions are looked up by rounding M **up**: a region serves the
sizes up to its `m_hi`. The last region of a shipped `gemm` entry has no `m_hi`,
so it serves every M above the region before it.

The lookup chain is user → system → **cost model** → `GEMM_DEFAULT`, each tier
counted (`oasr.tune.database.tier_counts()`, `format_gap_report()`). The model
tier ranks the *compiled* configs with the analytic model the arch's tuning file
ships (`oasr/tune/cost_model.py`) for an aligned `gemm`/`gemm_activation` shape
no entry covers, and only replaces the default when it predicts at least a 5%
gain (`OASR_TUNE_MODEL_FALLBACK=0` disables it). On sm90 it never does: the
model prices the `mma.sync` lane only, and sm90's default is a native kernel. A
shape with no entry is still a **rule miss** — counted by
`jit.gemm.rule_miss_report()`, and exported for re-tuning by
`ASREngine.export_tuning_misses(path)`, in the process that ran the shapes
(`oasr tune export-misses` sees only its own process, which has run none).

**Per architecture.** `jit.gemm._GEMM_HEURISTIC_RULES` is a view of the system
tier keyed by SM family (and `jit.conv._CONV1D_HEURISTIC_RULES` likewise); an
arch with no file is tuned by `oasr tune build` on that card, not by an edit to
the selector. **SM90** and **SM120** ship a GEMM table; the Conv1D one is SM120's
alone.

An architecture with no table is not an error — `GEMM_DEFAULT` computes the right
answer — but it is the largest gap the heuristic can have, because it is *every*
shape rather than one width, and it is the one gap that used to be invisible: the
arch fall-through returned before recording anything, so `rule_miss_report()`
printed "every shape this process issued had a tuned rule" on a box that had
never opened the table. It is now counted per architecture (not per shape, which
would name every GEMM the process issued) and reported by both
`rule_miss_report()` and `oasr.layers.format_gap_report()`:

```
GEMM heuristic inactive on sm80: no tuned rule table (tuned: sm90, sm120), so all 8
shape lookup(s) used GEMM_DEFAULT. Tune this card with scripts/tune_asr_gemm.py.
```

**The production module compiles the tuned subset.**
`get_production_configs(sm)` is what the tuning DB references for the arch (both
tiers), the default and a small coverage basis — with the shipped tables, 15 of
35 variants on sm120 and 8 of 43 on sm80; the tuning modules (`gemm_tune`,
`bmm_tune`, `group_gemm_tune`) compile the rest of the space
(`get_unique_compile_configs` minus production) and are only built by a process
that tunes or sweeps. Never a variant in both: two libraries instantiating one
CUTLASS kernel share its one-time initialisation (`STB_GNU_UNIQUE` statics), so
the second skips its own shared-memory opt-in and fails to launch. Each family's
production set is therefore frozen at first use (`jit.gemm._production_set`) — a
tuning-DB reload cannot move it under a loaded library, and a config the reload
adds is compiled by the tuning module instead. `OASR_GEMM_COMPILE_SET=all`
restores the old single-module behaviour.

**What a failed launch does.** A variant whose `can_implement` refuses the
problem raises `oasr.jit.errors.VariantUnsupportedError` before anything
launches (`CHECK_GEMM_STATUS`, `csrc/tvm_ffi_utils.h`). The GEMM, BMM and Conv1D
dispatch answer it with the default variant, remember it per shape and log it
once. Every other failure — a CUDA error, a failed shared-memory opt-in,
`initialize()` — is a plain `RuntimeError` and reaches the caller: relaunching
the default over it hid a sticky CUDA error until a later call tripped over it,
and a variant that could never launch until someone profiled.
The candidate space itself is one generator per MMA lane: every CUTLASS 2.x
family (sm_75/80/86/89/120) gets the lane's tiles at every pipeline depth its
template can take *and* its shared memory fits — which is how sm_86/sm_89, with
sm_120's 100 KiB budget, came to be offered the 4-stage tiles sm_120's table
uses.

Adding a table is a *measurement*. Rules that were reasoned about rather than
timed have shipped a 4.6x regression and an empty transcript here; the entries a
new table may name are held to its own architecture's emitted variant set by
`tests/kernels/test_gemm_heuristic.py::TestPerArchRuleRegistry`.

Three rules are structural rather than tuned:

- **`GEMM_MIN_ROWS`** — a row floor below which CUTLASS's M-tiling leaves most of
  every tile empty and cuBLAS's GEMV-shaped kernel wins.
- **The candidate space is constrained before it is tuned**
  (`jit.gemm._epilogue_covers_warp`). CUTLASS's tensor-op epilogue folds a
  warp's 32 lanes into a grid derived from the *tile*, and asserts nothing about
  that grid covering a warp; a tile where it does not compiles, launches at full
  speed and returns **wrong numbers**. At the 8-element access width half
  precision uses, that is every `block_n < 32` tile. Such a tile is refused by
  the per-SM builders — for GEMM, BMM, grouped GEMM and Conv2D alike, since all
  four render from the same list — and the refusal is readable through
  `jit.gemm.rejected_tiles()`. This is not a tuning preference: a rule naming
  such a tile is a correctness bug that neither dispatch nor timing can see, and
  one shipped (`.artifacts/gemm_thin_n_tile_epilogue.md`).
- The dispatch decision is a **pure function of the call** and is deliberately
  *not* relaxed under CUDA-graph capture, even though dispatch cost is free
  there: a capture-dependent branch makes the graph pick a different kernel than
  eager, and the resulting one-ulp fp16 difference has produced different tokens.

`OASR_GEMM_HEURISTIC=0` disables the whole thing. Tuning a card:
`oasr tune census` + `oasr tune build` ([autotuning.md](autotuning.md)).

### Batch-invariant GEMM (`batch_invariant=True`)

Every choice above depends on M, and with it the order a row is summed in
(cuBLAS's own kernel and split, split-K, Stream-K, and `F.linear` below
`GEMM_MIN_ROWS`). The result is an ulp of drift per row as the batch changes.
An int8 quantizer downstream can turn that drift into a changed word
([quantization.md](quantization.md)). `gemm(..., batch_invariant=True)` and
`gemm_activation(..., batch_invariant=True)` **pin** the call: every output row
is bitwise independent of M. They run only the CUTLASS 2.x **data-parallel**
variants that `jit.gemm.is_batch_invariant` defines: `split_k == 1`, no
Stream-K, no parallel split-K, not sliced-K (`warp_k == block_k`), at the shared
64-wide K tile. In these variants one thread owns each output element and walks
all of K in the same `mma.sync` order, whatever the tile, stage count or grid.
So every member of the class returns the same bits for a row, and the selector
may still pick the tile from M (`tests/kernels/test_gemm_batch_invariant.py`).

`jit.gemm.select_batch_invariant_config` picks the config:

- It keeps a measured rule's choice when that choice is already a member.
- Otherwise it applies an occupancy rule: among grids that fit in one wave, the
  smallest warp tile; past one wave, the least operand traffic.
- It is a pure function of the shape and the SM count.
- It never picks cuBLAS, split-K, Stream-K or the autotuner, even with tuning
  enabled.
- It falls back only to a `GEMM_DEFAULT` that is itself a member, and raises if
  no member is compiled.

On sm_120 at `embed.out` (N=256, K=4864), the pin costs 2.7-3.0× at M=64 and
2.1× at 256. Each CTA walks all 4,864 of K alone, which takes about 15 µs. It
costs 1.25× at 1024 and 1.02-1.20× from 2048 to 8192.

`oasr.layers.Linear` and `LinearActivation` expose the pin as
`batch_invariant = False`, set per instance. A pinned projection takes the
pinned call at **every** M on the CUDA fp16/bf16 path, row floor included. CPU,
fp32 and `OASR_LAYERS_BACKEND=torch` keep their routes, and `quant_method` runs
first.

### The BMM general lane

`bmm` has a second lane that the shape rules do not reach. The rendered tile
variants are alignment-8 iterators over contiguous 3-D operands; a decomposed
attention block does not have that shape. Zipformer's is the case that forced
the lane: five products per layer, four over 4-D permuted views of a
`(time, batch, head, dim)` activation and the relative-position one over 3-D
views with the request batch folded into its rows, head dims of 32 / 4 / 12 and
a relative-position extent that is always odd. FMHA cannot substitute — the
probabilities are materialized once and *shared* by `SelfAttention` and
`NonlinAttention`, and a fused kernel never materializes them.

`oasr.bmm` therefore accepts one or two broadcasting batch dimensions, arbitrary
N and K, and — the part that saves a copy at every call site — a `B` operand
contiguous along **either** trailing axis, so `[..., N, K]` and its transposed
view are both legal and neither needs `.contiguous()`. A contiguous 3-D
alignment-8 call still takes the tuned lane; everything else lands in
`include/oasr/gemm/bmm.cuh`, which turns four run-time facts into one
instantiation:

| Chosen from | Values | Why it is compile-time |
|---|---|---|
| B's memory layout | CUTLASS `ColumnMajor` / `RowMajor` | the iterator's contiguous axis |
| operand alignment along K | 8 / 4 / 2 elements | `cp.async` cannot issue a 2-byte copy, so alignment 1 is not a tensor-op case at all |
| alignment along N (epilogue, and B when RowMajor) | 8 / 4 / 2 / 1 for a ColumnMajor B, 8 / 4 for a RowMajor one | an odd N has to be able to store one element at a time; with a RowMajor B it runs on SIMT |
| threadblock tile | 128×128 / 64×64 / 32×32, and 64×16 (thin-N) for a RowMajor B with N ≤ 16 | see below |

The grid is 124 instantiations (62 per dtype), rendered one translation unit per
(layout, dtype) from `csrc/templates/bmm_general_template.cu.jinja` — the same
template-per-configuration pattern as the tile variants, and for a measured
reason: nvcc parallelizes across translation units but not within one, so the
module's cold build is set by its largest TU. Inlining the grid into `bmm.cu`
costs 112 s; this split costs 40 s.

Anything outside that grid runs on CUTLASS SIMT `GemmBatched`, which constrains
nothing. **Nothing falls back to PyTorch**: a shape either has a kernel or the
call raises.

Two properties of the lane are worth knowing before changing it:

- **The tile ladder is the difference between the lane and a regression.** These
  problems are 2–70 MFLOP, so they are latency-bound and the only thing that
  matters is how much of the device the grid covers. A single 128×128 tile put
  8–64 CTAs on an RTX 5090's 170 SMs and burned 246 registers/thread for 8.3%
  achieved occupancy — 1.74× slower than cuBLAS. Selecting the largest tile that
  still fills one wave brought that to 1.07×. Note the ceiling: CUTLASS's
  tensor-op epilogue divides the tile's rows by the warp count in M before it
  computes an iteration count, so a 32-row tile is a **single-warp** shape and
  nothing smaller than 64 rows can use 128 threads. The same ceiling has a
  *column* half, and that one is not an assert: the epilogue derives its lane
  width from the tile's columns and its lane rows from the tile's rows
  independently, and never checks that the two cover a warp — so the 16-column
  tile is addressable at 4 elements per access and **silently wrong** at 8.
  `epilogueAlignment` in `bmm.cuh` caps the store width for that tile alone;
  the `cp.async` load keeps its 8 elements.
- **`GemmBatched` advances every operand by one constant stride**, so two batch
  axes are one launch only when all three tensors are affine in the flattened
  index. Both flattening orders are tried, because a contiguous output satisfies
  one and a head-major view of a `(time, batch, head, dim)` activation satisfies
  the other. A broadcast *inner* axis satisfies neither and costs
  `min(batch0, batch1)` launches.

Measurements, including the profile that produced the ladder:
`.artifacts/kg5_strided_bmm.md`.

### Fused attention

```python
oasr.fmha(q, k, v, *, softmax_scale, attn_bias, cache_seqlens, cache_seqstarts,
          block_table, causal, window_left, window_right, window_chunk,
          window_offset, k_scale, v_scale, out, validate, backend)
```

Three cache modes share one signature:

| Mode | `block_table` | `cache_seqlens` |
|---|---|---|
| Offline | `None` | `None` |
| Dense streaming (caller concatenated old + new K/V) | `None` | set |
| Paged streaming (K/V are pool views) | set | required |

Three backends share that signature — `cxx` (C++ CUTLASS/CuTe), `cute`
(CuTeDSL) and `sdpa` (PyTorch, fp32-friendly). `OASR_ATTN_BACKEND` selects
process-wide; the per-call `backend=` overrides it *without* touching the
global, which matters because `set_backend_mode()` drops the loaded kernels (all
but the CuTeDSL lane's varlen and combine ones) and the routing answers the
family has memoised: an in-process A/B driven through it loads its kernels again
on every flip, and compiles the CuTeDSL one again under `OASR_CUTE_PERSIST=0`.
`validate=False` skips checks for proven inputs.

Naming a backend **requires** it: a request it cannot serve raises rather than
quietly computing something else. The one exception is a call that is not
fp16/bf16: `fmha` runs it on the `sdpa` reference whatever lane is named, where
`fmha_varlen` refuses a named fused lane. That is the per-call `backend=`. The
process-wide variable is weaker in two places: a packed call with a causal mask,
a window or a per-segment bias runs on `cxx` under `OASR_ATTN_BACKEND=sdpa` and
`=cute` alike, and a windowed `fmha` does under `=cute`. To keep the fused
kernel out of such a call, pass `backend="sdpa"`. `backend=None` (the default) is
the only mode that may degrade. A windowed call, and any call where the preferred
lane is `cxx` (sm_90), degrades through `fmha_backend_for(...)`, which asks
whether the preferred lane can serve *this* shape rather than only which lane
the process prefers. For the packed calls only `cxx` serves (causal, windowed, a
per-segment bias), `fmha_varlen` asks `fmha_cxx_supports(...)` and takes SDPA
where it says no. Any other call runs on the preferred lane: where that is
`cute`, a head dim it cannot tile raises; `oasr.layers.Attention` asks
`fmha_config_supported(...)` first and takes SDPA there. A single-query decode
step (no bias, no mask but the key window: lengths, and left padding) asks
`fmha_decode_backend(...)` instead, which takes the `cxx` lane on the
architectures where a sweep showed it faster: there the step is short of CTAs at
small batch, and outside sm_90 only `cxx` splits the keys (on sm120 the CuTeDSL
default tile measured 1.22x the faster lane in geometric mean, up to 4.6x).
Before either, under `OASR_ATTN_BACKEND=auto`, it consults the `fmha` tuning
file, which names a lane and its tile or split-KV setting per shape -- on sm_90,
a Hopper tile in place of `sm90_tile_for`'s
([autotuning.md](autotuning.md#attention-lanes-and-tiles-fmha)).

Three more backends are libraries, opt-in and never dependencies: `cudnn`
(SDPA's cuDNN backend, forced), `fa3` (FlashAttention-3, sm_90) and `flashinfer`
(`oasr/functionals/attention_external.py`). Each serves only the calls on which
it computes `fmha`'s semantics exactly. Neither FlashAttention-3 nor FlashInfer
takes a bias, and both align a causal diagonal bottom-right. Named, a backend
raises on a call it cannot serve. Chosen by a tuning file built with
`--allow-external`, that call runs as untuned, and the refusal is counted in
`fmha_coverage_report()`
([autotuning.md](autotuning.md#external-attention-lanes)).

Six capabilities exist on the `cxx` lane only:

| Capability | Why not on `cute` |
|---|---|
| `window_left` / `window_right` — a per-row sliding window, top-left aligned; with `window_chunk`, one that moves a whole chunk of rows at a time, and with `window_offset`, one that starts behind a KV cache | its `local` axis is the per-*stream* `[seqstart_k, seqlen_k)` pair, a different thing with no argument for this |
| causal and windowed **varlen**, and varlen at all without a second kernel | packed input there is a separate ~440-line `kernel_varlen`; here it is the same instantiation with a zero batch stride |
| a varlen bias read through its strides, per segment or per packed row, and a packed one past `2**31` elements | its varlen kernel reads the packed buffer only, with 32-bit indices |
| an fp8 KV cache (`k_scale` / `v_scale`) | it has no fp8 gather; see [FP8 KV variants](#fp8-kv-variants-fmha_kv8h) |
| a page size that does not divide the K tile | its paged loader walks whole pages per K tile; only its Hopper kernel takes a page larger than the tile |
| a paged or packed call at a head_dim that is a multiple of 8 but not of 32 | its paged and varlen paths do not predicate the head dimension |

A window costs nothing to build and skips the K tiles outside it. Row `r` reads
keys `[offset + c - left, offset + c + chunk - 1 + right]`, where `c` is the
first row of its chunk (`include/oasr/attention/fmha_window.h`, one definition
for the block range and the mask). The mask *assigns* `-inf` after the bias is
added, so an `attn_bias` may hold anything outside the window: a relative-position
bias can then be a skewed view of its scores by distance rather than a
`(T_q, T_k)` tensor. `oasr.layers.Attention` takes the window as an
`AttentionWindow`, and `Attention.takes_window(x)` says whether a kernel will
apply it, for a model with something better than a materialized mask to turn to
(`OASR_ATTN_WINDOW=0` makes it say no: the A/B arm).

The `cxx` lane also splits the K range when the grid cannot fill the machine
(flash-decoding). `num_splits` is a pure function of `(shape, SM count)` —
never of CUDA-graph capture state, because splitting changes the order the fp32
partials are summed (rule 11). The workspace is allocated in Python, from
torch's caching allocator, deliberately **not** from `oasr::getCachedWorkspace`,
which branches on `cudaStreamIsCapturing`.

A single-query decode step (`T_q == 1`, no bias, no mask but the key window) is
served by a separate CUDA-core kernel on sm_90 and sm_120
(`oasr.jit.fmha.DECODE_KERNEL_SM`): see
[the decode kernel](#the-single-query-decode-kernel-fmha_decodeh) below. On
sm_90 the Hopper kernel serves it instead wherever TMA can address it, a grouped
call's query heads packed into one tile's rows (see
[the Hopper lane](#the-hopper-lane-fmha__sm90h)); the decode kernel keeps the
rest.

The kernel moves q, k, v and the output in 128-bit vectors along the head
dimension:
- **Every operand:** the base must be 16-byte aligned, and the stride of every
  axis longer than one must be a whole vector. `oasr.fmha` and
  `oasr.fmha_varlen` copy an operand that breaks this, except the `k` and `v` of
  an fp8 KV cache, which are refused.
- **head_dim:** it must be a multiple of 8, or 16 for an fp8 KV cache. Naming
  `cxx` refuses any other, and an fp8 call is refused under `auto` too. A
  served-dtype call under `auto` runs on SDPA when it is windowed, when it is
  packed and causal, or where `auto` is this lane (sm_90); any other raises,
  because `cute` needs a multiple of 8 as well.
- **Integer inputs:** the wrappers convert lengths, `cu_seqlens` and block
  tables to int32, and packed-bias offsets to int64.
- **Direct callers:** the launchers check all of this again
  (`csrc/fmha_launcher.h`), along with dtypes and shapes. Calling the module
  directly therefore raises an error instead of stopping the CUDA context with
  `misaligned address`.

Packed-bias offsets are int64 because the bias buffer holds `sum_s H * T_s^2`
elements, which passes `2**31` at 256 segments of 1024 frames and 8 heads. The
CuTeDSL varlen kernel still indexes the buffer with 32-bit indices. A larger
packed bias therefore runs on `cxx` under `auto`, and `backend="cute"` refuses
it. A packed bias may start at any element; when its base is not 4-byte
aligned, the kernel reads it element by element instead of in pairs.

`fmha_varlen` takes a bias in two forms. With `bias_offsets` it is the packed
block-diagonal buffer above. Without, it is a **per-segment** `(S, H, rows,
cols)` bias read through its strides and indexed by each segment's *local* query
row and key column -- the plane of `(segment, head)` exactly as a dense call
reads the plane of `(batch, head)`, so the kernel needed no new code for it.
Its point is the broadcast: a per-key bias, one `(H, T)` row table expanded to
`(S, H, T_q, T_k)`, costs one table's memory instead of `sum_s H * T_s^2`. The
per-segment form runs on `cxx` (`auto` routes it there) and `sdpa`; the CuTeDSL
varlen kernel reads the packed form only, so `backend="cute"` refuses it.

With `bias_by_row` the first axis of that strided form is the packed query row
instead of the segment, `(total_q, H, rows, cols)`, and segment `s` reads the
plane at `cu_seqlens_q[s]`. It serves a bias held once per packed row, such as
Nemotron's scores by distance, as a view with no copy per segment. A segment whose
plane starts at an odd element is read element by element rather than in pairs.
`window_chunk` works as in `fmha`, its chunks counted from each segment's first
row.

**A per-key bias is read as one row.** A dense or per-segment bias whose row
stride is zero (`row.expand(B, H, T_q, T_k)`) reaches the C++ kernels without a
copy, and both collectives read one row of it per K tile instead of a
`(block_m, block_n)` block, then copy it down their threads' accumulator rows in
registers: the Ampere-class one as it loads (`load_bias_tile`), the Hopper one
after the QK gemm (`load_bias_regs`, `apply_bias`). The values added and their
order are unchanged, so a broadcast bias returns, bit for bit, what the same bias
materialised returns, on every lane (`TestRowBroadcastBias`). This is what the
folded rel-pos attention passes ([models.md](models.md#conformer-wenet-u2u2)).
The CuTeDSL lane's Hopper kernel reads it through its strides as well; its
Ampere-class mainloop takes canonical strides only, so there it is
materialised, as every non-canonical operand of that mainloop is.

Routing policy and measurements: `.artifacts/fmha_tuning.md` (CuTeDSL) and
`.artifacts/fmha_cpp_validation.md` (the C++ lane's falsifications and the A/B).

### The C++ CuTe families

Three kernel families are written in C++ CUTLASS/CuTe rather than CUTLASS 2.x
device templates: fused attention, the fused gated MLP and the fused recurrent
step. They share one layout, file for file, so a reader who knows one knows
where everything is in the other two:

| Role | attention | gated MLP | recurrent step |
|---|---|---|---|
| Which SMs are served, and the family's ceilings | `cutlass_fmha_configs.h` | `cutlass_gated_mlp_configs.h` | `cutlass_recurrent_step_configs.h` |
| Tile choice | `cutlass_fmha_configs.h` (derived) | `gated_mlp_tiles.h` (table, CuTe-free) | `recurrent_step_tiles.h` (ladder, CuTe-free) |
| Arguments / params | `fmha_params.h` | `gated_mlp_params.h` | `recurrent_step_params.h` |
| Family-only CuTe helpers | `fmha_utils.h`, plus softmax, mask, window, bias, block, seqlen, paged-KV, fp8-KV, combine | `gated_mlp_utils.h` (the dual-B gemm) | — |
| Mainloop collective | `fmha_mainloop_sm80.h` | `gated_mlp_mainloop_sm80.h` | `recurrent_step_mainloop_sm80.h` |
| Epilogue collective | `fmha_epilogue.h` | `gated_mlp_epilogue.h` | `recurrent_step_epilogue.h` |
| Kernel shell (arch-free) | `fmha_kernel.h` + `fmha_tile_scheduler.h` | `gated_mlp_kernel.h` | `recurrent_step_kernel.h` |
| Launch template (the one file naming an arch) | `fmha_launch_template.h` | `gated_mlp_launch_template.h` | `recurrent_step_launch_template.h` |
| TVM-FFI launcher, one TU per variant | `csrc/templates/fmha{,_split,_kv8,_decode}_template.cu.jinja`, checks in `csrc/fmha_launcher.h` | `gated_mlp_template.cu.jinja` | `recurrent_step_template.cu.jinja` |
| Capability oracle (the static TU) | `csrc/fmha_jit_binding.cu` | `csrc/gated_mlp_jit_binding.cu` | `csrc/recurrent_step_jit_binding.cu` |
| JIT generator + Python tile mirror | `oasr/jit/fmha.py` | `oasr/jit/gated_mlp.py` | `oasr/jit/recurrent_step.py` |
| Arbiter over the C++ and CuTeDSL lanes | `oasr/jit/attention.py` | `oasr/jit/mlp.py` | `oasr/jit/recurrent_cute.py` |

Names follow the files: `Collective<Family>MainloopSm80`,
`Collective<Family>Epilogue`, `<Family>Kernel`, `<Family>Arch<SM>`,
`run_<family>` — so a profile's kernel name says which family it is.

What the three have in common lives in `include/oasr/common/`, not in three
copies:

- **`cute_sm80.h`** — the Ampere-class toolkit: `ArchAmpere<SM>`, the traits
  base every `<Family>Arch<SM>` derives from (the `mma.sync` atom, the ZFILL
  `cp.async`, `ldmatrix`, the budgets and the capability bools); the swizzled
  shared-memory atom; the accumulator re-views; the packed down-conversion; the
  zero-filling (`copy_zfill`) and skipping (`copy_if`) tiled copies; the two
  warp-level gemm shapes, one with a refill hook; and `launch_kernel`, the one
  launcher. The copies this replaced had drifted: the gated MLP found that
  branching around an asynchronous copy costs three dead `LDS` per copy and
  that attention's down-conversion returned a view of a dead local, and
  neither fix had reached the other family.
- **`tile_rules.h`** — the CuTe-free half: the swizzle-row rule, the warp
  tiling and tiled-copy pass geometry every tile validator composes, and the
  occupancy estimate. CuTe-free so the gated MLP's and the recurrent step's
  capability oracles build in seconds; mirrored in Python by
  `oasr/jit/arch_facts.py`.

What stays in a family directory is what is actually that family's: the online
softmax, the masks, the bias read, the paged gather, the split-KV combine, the
dual-B gemm, the recurrent state transition, and each family's decision of
which architectures it serves.

Three rules hold for all of them. Dispatch on `ArchTraits::kIsWarpSpecialized`
/ `kHasTma`, never on `Tag::kMinComputeCapability >= 90` (true for sm_120,
whose kernels here use neither). Every tile choice is a pure function of shape
and machine, never of CUDA-graph capture state (rule 11). And a new architecture
is a new `<Family>Arch<SM>` and, if it wants a mainloop of its own, a new
collective behind one `conditional_t` arm in the launch template — nothing else
moves. Attention is the exception: its warp-specialized mainloop is a kernel of
its own, [the Hopper lane](#the-hopper-lane-fmha__sm90h).

### The C++ attention kernel (`include/oasr/attention/`)

The headers are structured the way CUTLASS 3.x structures a collective:
`CollectiveFmhaMainloopSm80` + `CollectiveFmhaEpilogue` + `SingleTileScheduler`,
composed by `FmhaKernel` — a shell that names no architecture and
touches no layout. `fmha_launch_template.h` is the **one** file that names
one, so serving another architecture with this kernel is one more
`FmhaArch<SM>`; the arguments and the FFI signature do not move. The Hopper
lane below is the exception that proves the shape: warp specialization changes
the *shell* (a producer warpgroup, a persistent scheduler), so it is a second
kernel, with its own entry point, behind the same arguments and FFI signature.

Two rules of the traits `FmhaArch<SM>` derives from (`ArchAmpere` in
`include/oasr/common/cute_sm80.h`) are load-bearing rather than stylistic:

- **`Tag` selects instructions; the architecture's shared-memory budget selects
  tuning** (`smemBudgetForSm`, which `fmhaResolveTile` reads).
  `cutlass::arch::Sm86` exists, but the collective is the same one sm_80 uses.
- **Never branch on `Tag::kMinComputeCapability >= 90`.** `Sm120`'s *is*
  120, so FlashAttention's `Use_TMA_O` test is true on a part that runs the
  Ampere-class kernel here. `FmhaArch<SM>::kHasTma` / `::kIsWarpSpecialized` say
  what they mean.

`fmha_softmax.h`'s header comment carries the numerics contract — eight numbered
items, seven of them places where FlashAttention's reference, copied verbatim, is
wrong for OASR, with the failure each one prevents.

Three implementation notes:

- **Every load is branch-free but one.** Q, every deeper K/V tile and the paged
  gather fold their predicates into the ZFILL `cp.async` (`cute_sm80::copy_zfill`);
  the branching form had left 144–168 dead `LDS` and a `BSSY`/`BSYNC` pair per
  copy in every variant. The exception is the dense *first* K tile, issued once
  per CTA: its branches keep ptxas from hoisting later stages' address math
  above the Q and first-K requests, which is the critical path of a CTA that
  walks one or two K tiles (`copy_rows_or_clear` records the measurement).
- **The bias is read at its point of use, in the right shape.** Rows past the
  plane are branched around (they are register loads, so there is no
  asynchronous copy to order against) and boundary tiles read column pairs; a
  plane with a zero row stride reads its one row and copies it down in
  registers. A one-tile-ahead register prefetch was built and measured: it
  bought 3–4% on streaming chunks and cost up to 6% on interior 2–4-tile CTAs,
  including a realistic Conformer batch, so it is not shipped (`fmha_bias.h`).
- **A lambda in a loop is marked `CUTLASS_LAMBDA_FUNC_INLINE`.** The compiler
  stops inlining into a function that has grown big enough, and a K step it
  leaves out of line passes the tiles it captured through the stack: about
  1 KiB a thread, a right answer, and seven times the time (a paged, biased,
  windowed streaming step at head dim 128). `TestEveryLoopStepIsInlined` reads
  the frame size of every built variant. Each call is then a copy of the step,
  and a launch between other kernels finds the instruction cache cold, so the
  calls are few: every tile an edge crosses shares one masked copy, and the
  interior has a bare one.

#### The single-query decode kernel (`fmha_decode.h`)

A decode step attends one query row per sequence over its cache, and the MMA
mainloop serves it badly: on an RTX 5090 it ran one 4-warp CTA per SM (57 KB of
shared memory, 168 registers), 8 % of warp slots active, and reached 42-52 % of
DRAM bandwidth on a step that is nothing but a read of K and V; its split pass
paid a second launch for the combine. `fmha_decode.h` is the read and nothing
else:

- **CUDA cores, one CTA per (split, query head, batch row).** A group of `D / 8`
  threads, rounded up to a power of two, holds one key row, one 128-bit load
  each; 256 threads walk the split's keys 4 per group per step, with two
  register buffers in ping-pong so the next step's K and V are in flight during
  this step's dot products. A paged split of at most 512 pages reads its page
  ids into shared memory once; a longer one reads the table. Each group keeps an
  fp32 online softmax on base-2 exponents (the scale is folded into `q`); the
  groups merge once, through shared memory.
- **Splits merge through a thread-block cluster**, so there is no workspace and
  no second launch: every rank reads all ranks' `(max, sum)` in one round of
  distributed-shared-memory reads and writes its own slice of the row. Hence
  sm_90+ only; the older parts keep the MMA path.
- **Split rule** (`oasr.jit.fmha.decode_num_splits`): split while the unsplit
  grid fills under 75 % of the SMs and the key range is at least 384 keys, to
  the count that fills that share, each split at least 128 keys, at most 8 (the
  portable cluster). A pure function of shape and SM count (rule 11). Fitted on
  sm_120 over 284 shapes: 0.6 % geomean regret against the best measured
  split. A measured `cxx_s{n}` caps it (`clamp_decode_splits`).
- **The same contract as the MMA path**: lengths, left padding, an empty key
  window gives exactly zero, GQA, dense and paged at any page size, padded head
  dims up to 256 (`tests/kernels/test_fmha_decode.py`, including graph replay
  bit-equal to eager). Its summation order differs from the MMA path's, so the
  two agree to rounding, not bit for bit.
- **On sm_90 it is the fallback.** Each CTA reads its own query head's K and
  V, so grouped heads read them once each: on H100, 32 query heads over 8 KV
  heads at batch 16 and 16384 keys ran 909 us, bound by L2 bandwidth. The
  Hopper lane reads them once per group by `wgmma` (345 us) and takes every
  step TMA can address; this kernel keeps pages that are not whole 16-row TMA
  boxes, head dims other than 64 and 128, and every step under
  `OASR_FMHA_SM90=0`.

Measured on an RTX 5090 through `oasr.fmha`, graph-replayed, L2 rotated (the
served, DRAM-bound case), against the MMA path it replaces: Whisper-tiny
cross-attention (6 x 64 heads, 1500 keys) B1 1.21x, B8 1.07x, B16 1.12x,
**B32 1.44x**, B64 1.18x; Whisper-tiny self-attention 1.25-1.54x;
Whisper-large-v3 cross-attention 1.02-1.13x; Qwen2-Audio-7B self-attention
(32 x 128, bf16, left-padded) 1.04-1.23x. With L2 warm (a small decoder's working
set) it is 1.24-3.2x. The one loss is the shortest range: 64 keys at B8, 0.94x
(0.2 us), which the shipped `fmha` table sends to a CuTeDSL tile anyway. Against
cuDNN SDPA on a dense copy it is 3-10 % behind on cross-attention with L2
rotated, and ahead on every masked step and on Qwen2-Audio.

#### The Hopper lane (`fmha_*_sm90.h`)

On sm_90 the C++ lane is a second kernel, not a second tuning of the first:
warp-specialized, persistent, TMA for every load, `wgmma` for both gemms. Same
arguments, same FFI signature, same numerics contract (`fmha_softmax.h`), and
`oasr.fmha` reaches it through the same `cxx` lane -- `_call_cxx` hands it every
call TMA can address (`_sm90_lane_serves`: 16-byte aligned q/k/v/out bases and
strides, head dim 64 or 128, pages of a multiple of 16 rows), and the rest keeps
the Ampere-class collective. Varlen packing and the fp8-KV variants stay where
they were. `OASR_FMHA_SM90=0` is the A/B switch, for this kernel and for the
CuTeDSL lane's own Hopper kernel
([below](#the-cutedsl-hopper-kernel-oasrkernelscuteattentionfmha_sm90py)).

| Header | Role |
|---|---|
| `fmha_pipeline_sm90.h` | The K and V stage rings (`FmhaTmaPipeline`: transaction barriers in, one release arrival per consumer warpgroup -- or per warp, see the bias), and the named-barrier ids |
| `fmha_mainloop_sm90.h` | The producer's loads and the consumers' gemms and softmax |
| `fmha_epilogue_sm90.h` | `stmatrix` to shared memory, then one TMA store per consumer warpgroup |
| `fmha_kernel_sm90.h` | The warp-specialized shell and the static persistent tile scheduler (causal Q tiles handed out in equal-work pairs) |
| `fmha_launch_template_sm90.h` | The tile, the bias fit, the addressability refusal, the launch |

What it takes from FlashAttention-3, and keeps as FA3 does it:

- **One producer warp, `setmaxnreg`-rebalanced consumer warpgroups.** The
  producer warpgroup gives its registers back (24-56) and the consumers take
  them (160-256), FA3's split per consumer count.
- **Intra-warpgroup overlap.** Each step issues tile `n`'s `Q K^T` and tile
  `n+1`'s `P V` back to back, waits for the first, and runs `n`'s softmax while
  the second executes; V is therefore loaded one step behind K.
- **Inter-warpgroup ping-pong.** With two or three consumer warpgroups, named
  barriers hand the tensor cores round-robin from one warpgroup's gemms to the
  next one's, so one warpgroup's softmax runs under another's gemm. Only the
  warpgroup at the head of the order polls a stage's barrier (worth ~2 %); with
  a bias on K's TMA stage, every warpgroup waits on that stage.

What it does differently, because OASR's shapes and contract differ:

- **Paged K/V at any page size that is a multiple of 16, through TMA.** FA3
  takes TMA only when one page holds a whole K tile and otherwise falls back to
  `cp.async` from a full producer warpgroup; OASR's pools use 16-row pages. Here
  a K or V tile is `block_n / 16` 16-row boxes, one per producer lane, each lane
  resolving its own page -- the producer stays one warp. A paged call is
  bit-identical to the same keys read densely.
- **The additive bias rides K's TMA stage.** FA3 has no bias. A bias whose rows
  are 16-byte aligned is loaded by the producer into a K-major swizzled tile per
  K stage, its bytes added to that stage's transaction count, and read by the
  consumers with `ldmatrix` straight into the score accumulator's layout -- the
  epilogue's `stmatrix` run backwards. Because ordinary loads now read a stage
  that only `wgmma` read before, the K ring releases per warp rather than per
  warpgroup. An unaligned bias is read thread by thread from global memory
  instead (the same values in the same order: the two paths are bit-identical,
  `test_bias_tma_and_global_paths_agree_exactly`).
- **The bias rows are made aligned at the source.** The offline rel-pos
  attention builds its bias 8 columns at a time -- the per-key row of the
  folded path (`RelPositionMultiHeadedAttention._forward_offline_folded`) and
  the `(T, T)` planes of the `matrix_bd` one (`_forward_offline`) -- so every
  row starts on a 16-byte boundary. An odd `T` -- half of all offline lengths
  -- otherwise made every lane read the bias element by element (3.2x slower at
  `T = 249`, on the Ampere-class collective as well).
- **A per-key bias is never TMA'd, and is read as one row.** A zero row stride
  is not a tensor map, so a broadcast bias takes the global-load path, and
  there `load_bias_regs` reads only row 0's columns -- issued before the QK
  gemm, as every bias load is -- and `apply_bias` copies that row down to the
  thread's other rows after the gemm, where the loads have landed. Copying it
  inside the load measured slower than reading every row: the copies consume
  the loads before the gemm, which puts their latency on the critical path.
  The add stays the one loop every bias takes. An add that read row 0 for
  every row, in a branch of its own, changed how the *general* path compiled:
  its bias adds became `FMUL` + `FADD` instead of `FFMA` (256 fewer in the head
  dim 128 module), so it rounded twice and fell one ulp off the CuTeDSL kernel
  it is pinned to equal (`test_equals_the_cxx_hopper_kernel_exactly`). With the
  copy-down, the module's floating-point instruction mix is main's exactly.
- **A caller's odd-width bias is re-staged.** A bias whose rows start on odd
  2-byte boundaries is copied once into 16-byte rows (`_sm90_bias_rows`, a
  pure function of its strides; broadcast dimensions stay broadcast) rather
  than read element by element: 1.7x at `B = 64, T = 249`. Rows that are
  4-byte aligned already load in pairs, and there the copy measured slower.
- **Small tiles keep two CTAs per SM.** A 64-row tile (one consumer
  warpgroup) at head dim 64 runs under `__launch_bounds__(256, 2)` without
  `setmaxnreg`, and the persistent grid is sized to two CTAs an SM: a
  streaming chunk's tile is a few K blocks long, so one CTA's prologue and
  epilogue are most of its life, and only a second resident CTA hides them. At
  head dim 128 the 128-register cap spills, so those keep one CTA.
- **Causal Q tiles are handed out in equal-work pairs.** Top-left causal tile
  `m` of `N` walks `m + 1` K tiles, so the static scheduler gives one CTA the
  pair `(N - 1 - m, m)` -- `N + 1` K tiles whatever `m` -- and strides the grid
  over pairs. Handing out single tiles longest first left the slowest CTA
  1.1-1.75x the mean (a simulation of the schedule against the measured
  times). It is a fixed function of the grid, so the output bits do not
  change: on H100, head dim 128, 16 heads of 4096 frames ran 249 us at 64 x 64
  before, 161 us after; at the 128 x 64 tile the rule now picks there, 124 us
  (FlashAttention-3: 104 us).
- **The key range is split by the Hopper tile's grid.** Split-KV follows
  `num_splits` counted on `B * H * ceil(T_q / block_m)` of the tile the
  Hopper kernel runs (`sm90_splits`), not the Ampere-class collective's
  64-row grid, which is up to three times larger: one head of 6000 frames at
  head dim 64 is 32 CTAs of 192 rows, which the old count left unsplit at
  70.5 us; split four ways it runs 27.3 us. A range of fewer than 12 K tiles
  is not split (`SM90_MIN_BLOCKS_FOR_SPLIT`): the partials and their merge
  cost more than the idle SMs they fill.
- **A single-query step is a prefill of its packed heads.** `_call_cxx` views
  a decode step's `(B, H, 1, D)` query as `(B, H_kv, H / H_kv, D)`: each KV
  head's query heads become the rows of one unmasked 64-row tile, which is the
  same computation because every row of a decode step sees the same keys. Each
  K/V row is then read once per group, by `wgmma`, where the decode kernel reads
  it once per query head on CUDA cores. Splits follow `num_splits` with the
  machine counted in persistent CTA slots (`sm90_single_query_splits`: two an
  SM for a head-dim-64 64-row tile), not SMs. Measured on H100 (paged, 16-row
  pages, bf16; 339 shapes: 6, 8 and 20 heads at 64, 32 at 128, and 32/8, 28/4
  and 32/16 grouped heads at 128; batch 1-64, `T_k` 128-8192), against the
  decode kernel at its own rule: 0.49x its time in geometric mean over the
  grouped shapes (never slower), 0.91x over the ungrouped ones (the worst a
  1.15x on a 7.6 us step). Grouped, that is within 1-3 % of cuDNN reading an
  unpaged copy of the cache, and ahead of FlashAttention-3 and FlashInfer on the
  same pages. A page TMA cannot address keeps the decode kernel.
- **The output store is asynchronous and per warpgroup.** Each consumer
  warpgroup `stmatrix`-stages its own 64 rows, syncs only its own 128 threads,
  and one thread issues a TMA store and moves on; the slab is reused once that
  store has *read* it. No barrier spans the warpgroups (their ping-pong keeps
  them a softmax apart). The store clips to the tensor, so a head-split view's
  padding is never written. A synchronous store cost 7-9 % of a long
  head-dim-64 call (measured by compiling it out); this recovers about half.
- **The tile is chosen per call, from the shape and the SM count**
  (`sm90_tile_for`; rule 11: nothing else). It counts the grid in waves:
  - 64 x 64 for any bias, and for a query of at most 64 rows (a streaming chunk,
    a cross-attention, a packed decode step);
  - 64 x 64 for an unmasked call whose 64-row grid fits one wave of CTA slots
    and whose keys are at most 2048 long. Under a wave a bigger tile leaves SMs
    idle; past 2048 keys, splitting the bigger tile fills them for less. Few
    heads at 200-1500 frames ran 1.3-1.6x faster;
  - 64 x 64 for a causal or windowed head dim 64 longer than one 128-row tile
    (1.1-1.5x over 128 x 64, two CTAs an SM interleaving their masked tiles);
  - for a causal head dim 128, 64 x 64 while its equal-work pairs fit one wave,
    else 128 x 64 (1.2-1.3x once the grid is full). A windowed one keeps
    64 x 64;
  - otherwise 192 x 128 (three consumer warpgroups) for a long head-dim-64
    sequence. Past one wave it takes 128 x 128 where that needs no more waves:
    Whisper's 20 heads of 1500 frames at batch 1 are two part-empty waves of
    192 rows, 32.0 us at 128 rows against 40.7 us. 128 x 128 for a long
    head-dim-128 one, and 128 x 64 between.

  Measured on H100 over 84 under-filled unmasked prefills (head dim 64 and
  128, 1-40 heads x batch, 200-6000 frames), the rule and split together run
  0.82x the previous rule's time in geometric mean and within 1 % of the best
  tile-and-split pair. The worst case is 1.13x, a 0.9 us miss. A causal or
  windowed call never takes a K tile wider than a bias call's 64 columns, so a
  mask passed as a parameter equals the same mask passed as an `-inf` bias bit
  for bit (the summation order follows the K tiling). A bias
  variant runs at most 128 rows (the bias tile in registers spills three
  consumer warpgroups) and narrows to 64 key columns where its stages would
  overflow shared memory (`fmhaSm90FitBias`, mirrored by `sm90_fit_bias`).
  Every tile the rule can pick is compiled by an AOT build
  (`SM90_ROUTED_TILES`).

Measured on an H100 80GB HBM3 (bf16, `oasr.fmha` as routed, each arm a CUDA
graph of 20 calls, arms interleaved, median of 21; microseconds), against the
Ampere-class collective it replaces on sm_90, FlashAttention-3 and cuDNN (through
SDPA, the bias as an additive mask):

| Workload (B, heads x head dim, T_q / T_k) | Hopper lane | Ampere-class | FA3 | cuDNN |
|---|---|---|---|---|
| U2++ offline, rel-pos bias, 64, 4x64, 249 | **23.3** | 39.0 | 29.1* | 60.0 |
| U2++ offline, rel-pos bias, 8, 4x64, 249 | **5.6** | 8.2 | 10.4* | 15.0 |
| U2++ offline, rel-pos bias, 64, 4x64, 148 | **15.3** | 18.2 | 12.1* | 28.4 |
| U2++ offline, rel-pos bias, 2, 4x64, 1499 | **25.5** | 48.1 | 21.9* | 59.7 |
| U2++ streaming, paged 16, bias, 1, 4x64, 16 / 80 | **4.6** | 6.3 | 8.5* | 7.4 |
| U2++ streaming, paged 16, bias, 64, 4x64, 16 / 272 | **8.5** | 13.2 | 18.2* | 19.2 |
| Nemotron streaming, paged 16, bias, 16, 8x128, 16 / 80 | **6.2** | 7.9 | 8.7* | 9.7 |
| Paraformer self-attention, 64, 4x128, 166 | **20.5** | 24.1 | 25.9 | 40.1 |
| Paraformer self-attention, 64, 4x128, 100 | **10.1** | 11.7 | 16.9 | 15.8 |
| Paraformer cross-attention, 64, 4x128, 52 / 166 | 8.6 | **8.4** | 16.1 | 21.1 |
| Qwen2-Audio tower, 16, 20x64, 1500 | **361.0** | 601.3 | 371.1 | 811.4 |
| Whisper encoder, 16, 6x64, 1500 | 123.5 | 213.3 | **118.3** | 150.7 |
| Speech-LLM prefill, causal, paged 16, 16, 32x128, 285 | **73.1** | 92.6 | 80.8 | 129.5 |
| Speech-LLM prefill, causal, paged 16, 2, 32x128, 794 / 1242 | **43.8** | 60.0 | 60.0 | 132.3 |
| Generic, 8, 16x64, 2048 | **291.6** | 519.2 | 294.5 | 302.6 |
| Generic, 4, 16x128, 2048 | 226.2 | 466.4 | **207.1** | 222.5 |

\* FlashAttention-3 has no additive bias: run without it, a lower bound rather
than a like-for-like. The U2++ offline rows are the bias as the layer now
builds it (rows padded to 8 columns). Where the lane is behind: Whisper's
encoder by 4 % and a long head-dim-128 non-causal call by 9 % against FA3 --
FA3 runs 128 x 176 there, which needs the output buffer to overlay V -- that
call by 2 % against cuDNN, and Paraformer's cross-attention by 2 % against the
Ampere-class collective.

Measured and *not* shipped -- each was built, A/B'd with interleaved arms and
paired ratios, and lost:

- **The exponent as one FFMA** (`exp2(s * c - m * c)`, FA3's form) behind a
  warp vote that falls back to subtract-first where `|m * c|` is large enough
  for the FFMA's rounding to matter (OASR's `-1e10` mask floor): 3-4 %
  *slower*. The vote and the branch restructure the schedule more than the
  saved FADD buys.
- **The row sum as a pairwise tree**: slower, because the chain consumes each
  `exp2` as the MUFU produces it while the tree waits for all of them -- and it
  is not bit-equal to the contract's sequential sum.
- **The row max as a pairwise tree** is bit-identical (max is exact) and *is*
  shipped, but only for three consumer warpgroups: there it wins 1.5-2 %; with
  two, ptxas schedules the softmax worse and it loses 4-11 % (`Softmax`'s
  `kTreeMax`).
- **Pinning the softmax ahead of the `P V` wait** with an operand fence: ptxas
  sinks the max and exponent past `wgmma.wait_group` regardless (as it does in
  FA3's own SASS); the empty asm vanishes at the PTX level.

Shared with the Ampere-class lanes, and changed for both: `MaxOp` is `fmaxf`
rather than a ternary, one `FMNMX` instead of an `FSETP` + `FSEL` pair per
element; bit-identical on every input without a NaN, and a row holding a NaN
score still comes out NaN (`fmha_utils.h`). That alone was 6-8 % on the Hopper
lane's long shapes.

Limitations: head dims 64 and 128 only (others keep the Ampere-class
collective); no packed varlen; no fp8 KV; the 128 x 176 head-dim-128 tile FA3
uses does not fit beside this lane's separate output buffer (it would need the
output to overlay V, with a barrier to order them); clocks could not be locked
and Nsight Compute could not be run on the measuring machine, so every number
here is a paired-ratio wall-clock A/B, not a counter.

#### The CuTeDSL Hopper kernel (`oasr/kernels/cute/attention/fmha_sm90.py`)

The same design written a second time, in CuTe DSL, as the CuTeDSL lane's sm_90
kernel: `pick_arch_cls(9, 0)` is `FmhaSm90`, a subclass of `FmhaSm80` that
compiles a warp-specialized kernel where it is built for the call -- head dim
64 or 128, fp16 / bf16, tiles of 64, 128 or 192 rows by 64 or 128 key columns,
dense K/V or pages of a multiple of 16 rows that divide the K tile or are a
multiple of it -- and the inherited Ampere-class mainloop everywhere else (head
dims 96 and 256, packed varlen, a page of 8). `backend="cute"` and
`OASR_ATTN_BACKEND=cute` reach it; `auto` on sm_90 stays on the C++ lane, and a
tuning build does not measure the CuTeDSL lane there, so the shipped
`sm90/fmha.json` is unchanged. `OASR_FMHA_SM90=0` returns it to the Ampere-class
mainloop along with the C++ kernel.

| Piece | C++ (`fmha_*_sm90.h`) | CuTeDSL (`FmhaSm90`) |
|---|---|---|
| K / V rings | `FmhaTmaPipeline` | `PipelineTmaAsync`, 2 stages, one release per consumer warp |
| Q | its own barrier, released through `QueryEmpty` | one `mbarrier` waited at phase `work_idx % 2`, the same `QueryEmpty` named barrier |
| Overlap | QK of tile `n` in flight with PV of tile `n + 1`, rescale of `O` deferred | the same: `Softmax.online_softmax(row_scale=...)` stores the factor, `rescale_o` applies it after the PV wait |
| Warpgroups | ping-pong named barriers for two and three | the same, in the same order (numbered differently) |
| Registers | `setmaxnreg` 56 / 256, 24 / 240, 32 / 160; two CTAs an SM for one warpgroup at head dim 64 | the same (`min_blocks_per_mp=2` there) |
| Schedule | static persistent, causal Q tiles in equal-work pairs | the same order: m-block fastest, then head, then batch |
| Epilogue | `stmatrix` to a per-warpgroup slab, one TMA store each | the same |
| Bias | a TMA stage beside K, or element-wise from global | registers, from global memory, loaded one K tile ahead |
| Operands | q / k / v / o through their strides (TMA) | the same: bound layout-dynamic, every stride assumed a multiple of 8 elements |
| Paged K / V | one TMA box per 16 rows, a lane resolving each box's page once per K tile, V reusing K's | the same scheme over boxes of a whole page, or of the K tile where the page is larger (`_page_boxes`, handed to the warp by shuffle) |
| Split-KV | `fmhaSplitRange`, fp32 partials + base-2 LSE, `fmha_combine.h` | the same ranges, partials and LSE; `FmhaCombine` (`combine.py`), operation for operation |

The bias is where the two differ. The CuTeDSL kernel loads each tile's bias
into the registers the previous tile's add has just freed, so the loads have a
softmax and two gemms to land in. It reads the bias through its own strides --
a broadcast (stride-0) head or batch, padded rows, a 2-byte-aligned base --
in 32-bit column pairs where the base is 4-byte aligned and every stride is
even, and element by element otherwise, unpredicated on an interior tile. An
odd-width bias is not re-staged as for the C++ lane (`_sm90_bias_rows`): the
unpredicated element loads measured faster than the copy (U2++ offline, `B` 64,
`T` 249: 62 us against 75). With no shared-memory stage it needs no
`sm90_fit_bias`. And with every bias read predicated and every page box resolved
against the stream's length, a paged call skips `_pad_paged_inputs`, which is
what lets it serve pages larger than a K tile (128, 256) that the Ampere-class
CuTeDSL kernel cannot.

Its untuned tile is `sm90_tile_for`'s, except that an unbiased causal call
longer than one 128-row tile takes 128 x 64: the rule's 64 x 64 there leans on
the C++ kernel's one-warpgroup efficiency, which this kernel does not match.
The K tile stays 64 wide under any mask, as the rule keeps it, so a causal call
and the same mask passed as an `-inf` bias agree bit for bit.

**Split-KV** is the C++ lane's, rule and arithmetic. A single-query step packs
its query heads per KV head into one tile's rows, as the C++ lane does -- MHA
included, where a group is one head -- and splits its keys by
`sm90_single_query_splits`; an unmasked prefill by `sm90_splits`; a causal call
never. The split index is the fastest coordinate of the persistent
schedule's batch, each split takes a `fmhaSplitRange` chunk of the K tiles, and
stores its rows as fp32 partials with a base-2 LSE; an empty split -- a short
stream's trailing ones -- stores zeros and `-inf` without loading Q, K or V.
`FmhaCombine` then merges them one warp per row exactly as `fmha_combine.h`
does: the lanes hold the splits' LSEs, the weights sum in ascending split
order, and the partials are accumulated four splits at a time with fused
multiply-adds. That is what a Whisper decode tail needs: a few streams over a
1500-frame memory are 6-60 CTAs unsplit, and they ran 1.7-2.5x the C++ lane's
device time before the split, 1.12-1.15x after it (H100, 16-row pages, 1 and 10
streams; at 64 streams, unsplit, the two are level).

**Operands are read through their strides.** TMA takes any stride that is a
whole 16 bytes, so q, k, v and the output are bound layout-dynamic and the
kernel assumes `divby=8` of each stride; the host (`_cute_tma_operand`) checks
it, rewrites a length-1 axis's stride for free, and copies only what TMA cannot
address -- a stride that is not a whole 16 bytes, a broadcast (stride-0) axis
longer than one, a misaligned base, a pool whose pages are not consecutive rows.
A head-split view of a packed projection -- the Conformer's q and its fused k /
v, the AED decoder's cross-attention memory -- is not copied. The Ampere-class
mainloop still needs canonical operands (`_ensure_canonical`), and the copy that
implied cost the U2++ rescoring forward 61 ms of device time over a
400-utterance pass.

**Numerics.** At one tile, with the keys unsplit, the two Hopper kernels are
bit-identical -- every mask, lengths, left padding, GQA, the bias in every
layout, paged or dense -- and so they are at one tile and one split count, empty
splits included, so the C++ kernel is the oracle
(`tests/kernels/test_fmha_cute_sm90.py`). Routed, they pick tiles that differ
at most in rows, never in key columns, and split by the same rule, so a decode
step lands on the C++ lane's bits.

**What the DSL made hard**, for the next kernel written in it:

- A Python object (an `AttentionMask`, a `Softmax`) cannot be carried through a
  run-time branch or loop. Build it inside the branch, or move the loop body
  into a `@cute.jit` method that takes it as an argument.
- `TiledMma.set(Field.ACCUMULATE, ...)` inside a loop rebinds an SSA value, and
  a use of that MMA after the loop is an internal compiler error ("operand does
  not dominate"). Set every field once, before any loop -- hence two QK MMAs,
  one that overwrites (the first k-block) and one that accumulates.
- Pipeline producers and consumers are loop-carried only when a helper returns
  them and the caller reassigns.
- A TMA descriptor over a layout-dynamic tensor needs every stride but the
  unit one known to be a whole 16 bytes. `cute.assume(stride, divby=8)` on each
  (`_with_tma_strides`) is what lets it accept a strided view; binding the
  operands compact (`mark_compact_shape_dynamic`) instead forces the host to
  copy every view.
- A per-element predicated loop over a whole shared-memory stage is far slower
  than its arithmetic suggests: the V-tail clear written that way cost a paged
  decode step 3 us. Clear only the rows past the limit, a 16-byte chunk per
  store, as the C++ kernel does.
- The DSL reads a kernel's source from disk when it compiles, against the line
  numbers of the module it imported. Editing the file under a running process
  breaks that process's next compile with an "internal error" such as
  `range_constexpr should be preprocessed by preprocessor`. That is not a
  kernel bug: rerun in a fresh process.

**Measured** on H100 SXM (132 SMs), fp16, GPU time per call from CUPTI over 20
launches -- every kernel the call runs, so the C++ lane's bias re-stage and
the CuTeDSL lane's 1 us length fill are in it -- each lane at its own untuned
tile (and, for the C++ lane, split). The last column is what `backend="cute"`
ran on sm_90 before this kernel: its Ampere-class mainloop
(`OASR_FMHA_SM90=0`).

| Workload (B, heads x head dim, T_q / T_k) | CuTeDSL Hopper (us) | C++ Hopper (us) | ratio | CuTeDSL Ampere-class (us) |
|---|---|---|---|---|
| Prefill, 1, 16x64, 4096 | 154.4 | 149.2 | 1.03 | 284.5 |
| Prefill, 1, 16x128, 4096 | 206.9 | 208.0 | 0.99 | 488.4 |
| Causal, 1, 16x64, 4096 | 105.0 | 92.4 | 1.14 | 211.8 |
| Causal, 1, 16x128, 4096 | 140.1 | 125.4 | 1.12 | 320.9 |
| Causal, 4, 8x64, 2048 | 57.7 | 50.0 | 1.15 | 108.4 |
| Causal, 16, 8x64, 512 | 23.1 | 19.2 | 1.20 | 34.5 |
| Causal, 16, 16x128, 256 | 28.5 | 29.0 | 0.98 | 36.0 |
| GQA causal, 2, 32 (8 KV) x128, 2048 | 148.7 | 134.2 | 1.11 | 294.9 |
| U2++ offline, rel-pos bias, 64, 4x64, 249 | **60.0** | 68.7 | 0.87 | 55.6 |
| U2++ offline, rel-pos bias, 64, 4x64, 256 | 29.4 | 23.0 | 1.28 | 38.7 |
| Head-broadcast bias, 64, 4x64, 249 | 31.8 | 23.7 | 1.34 | 80.8 |
| Conformer, 16, 8x64, 1000 | 88.4 | 86.5 | 1.02 | 148.1 |
| Whisper encoder, 8, 20x64, 1500 | 203.8 | 198.2 | 1.03 | 395.0 |
| Streaming chunk, 32, 4x64, 16 / 320 | 6.4 | 5.0 | 1.26 | 7.0 |
| Streaming chunk with a bias, 32, 4x64, 16 / 320 | 7.3 | 6.4 | 1.13 | 17.3 |
| Decode step, GQA, 32, 32 (8 KV) x128, 1 / 2048 | 88.6 | 87.8 | 1.01 | 244.7 |

The ratio is CuTeDSL over C++ time (above 1: the C++ kernel is faster). The
CuTeDSL kernel matches the C++ one on unmasked prefill and on decode. It is
1.1-2.8x faster than its own Ampere-class mainloop (1.7-2.4x on long
prefill) everywhere but an odd-width bias, where it still beats the C++
lane's re-stage. It trails by 11-20 % on every causal call but one, and by
13-34 % on an aligned or a head-broadcast bias and on short chunks. It does not
spill (118 registers at 64 x 64), and its occupancy is as designed, so the
difference is in the instruction schedule. It has not been traced to one cause,
because Nsight Compute could not run on the measuring machine. Two candidates:
the C++ kernel's TMA-staged bias, and its tree row-max for three warpgroups,
which this kernel does not have yet. Until a measurement says otherwise, `auto`
keeps the C++ kernel.

#### FP8 KV variants (`fmha_kv8.h`)

An autoregressive decoder's KV cache can be stored as `float8_e4m3fn` with one
fp32 scale per `(token, kv-head)` (`EngineConfig.quantization.kv_cache =
"fp8_e4m3"`; see [cache_manager.md](cache_manager.md#106-fp8-kv-for-the-ar-decoders)).  `oasr.fmha`
reads such a cache when `k`/`v` are fp8 and `k_scale`/`v_scale` are given:

- **Dequantized in shared memory, inside the tile loop.** `mma.sync` has no
  fp16 x fp8 shape and quantizing Q to use the e4m3 MMA would spend the
  precision the format keeps, so the cp.async ring carries the fp8 bytes (and
  each row's scale, in the same commit group) and every stage is converted into
  one served-dtype tile right before the gemm that reads it -- K, then V, one
  tile for both.  Each thread converts the 16-byte chunks it issued itself, so
  only the scales need the barrier the ring already takes; the conversion costs
  one extra `__syncthreads` per gemm.  Nothing past the conversion changes.
- **Bit-identical to the served-dtype MMA kernel on the dequantized cache.** The
  scales are powers of two (`include/oasr/kv_quant/kv_quant.cuh`), so `q * scale`
  rounded to fp16/bf16 is exact, and `fmhaResolveTileKv8` walks the same ladder
  as `fmhaResolveTile`, so a shipped head dim lands on the same K tile (the split
  count and the online-softmax tiling both follow it).  `tests/kernels/
  test_fmha_kv8.py` holds the lane to that at `atol=0`, dense and paged.  (A
  served-dtype decode step takes the decode kernel above instead on sm_120, and
  the Hopper lane on sm_90; the fp8 variants have no counterpart of either yet.)
- **Own cell, own variants.** `fmha_kv8_sm{SM}_{dtype}_d{D}` -- dense / paged x
  unsplit / split, rendered from `csrc/templates/fmha_kv8_template.cu.jinja` --
  so a process that never reads fp8 never compiles it.  Rendered for unmasked,
  bias-free reads only (a decode step, a cross-attention read): a prefill attends
  its own fresh K/V in the served dtype, so causal / windowed / biased fp8 reads
  have no caller, and asking for one raises with the reason
  (`oasr.jit.attention.fmha_kv8_refusal`), as does a padded head dim the 16-byte
  gather cannot tile exactly (it covers padded 32 / 64 / 128 / 256).
- **Routing is a declared rule** (`fmha_kv8_backend`): fp8 goes to this lane
  under `auto` and `cxx`; `OASR_ATTN_BACKEND=cute` raises (that lane cannot read
  fp8) and `sdpa` runs the dequantizing reference, which is also what CPU and an
  fp32 query get.  The engine refuses `kv_cache` under `cute` / `sdpa`.

Measured on an RTX 5090, graph-replayed decode steps (median of 15
interleaved rounds): Whisper-large-v3 cross-attention, B16 x H20 x 1500 keys,
**51 us vs 82 us** fp16 (1.61x); Qwen2-Audio-7B self-attention, B16 x H32 x ~800
keys, d128, bf16, 114 us vs 120-126 us (1.05-1.10x); at B4 the same step is
34 us vs 26-27 us (0.78x) -- with little K/V to read, the in-smem conversion is
the critical path.  The quantize-and-scatter that writes the cache
(`oasr.functionals.kv_quant.quantize_kv_store`) is one launch for K and V per
layer, replacing the two `index_put_` the fp16 path issues.

### The C++ gated-MLP kernel (`include/oasr/mlp/`)

The same collective decomposition, one family over:
`CollectiveGatedMlpMainloopSm80` + `CollectiveGatedMlpEpilogue`, composed by
`GatedMlpKernel`, with `gated_mlp_launch_template.h` the one file that names
an architecture. `gated_mlp_tiles.h` is deliberately CuTe-free — it holds the
CTA tiles and the arithmetic that picks one, as plain `constexpr` integers, so
`csrc/gated_mlp_jit_binding.cu` can export them as a cheap capability oracle
and `tests/kernels/test_gated_mlp_cpp.py` can hold the Python mirror to them
over four architectures from one box.

Where it differs from the attention family, and why:

| | attention | gated MLP |
|---|---|---|
| tile | **resolved**: `fmhaResolveTile` derives it from the architecture, because the question is "what fits" | **tabled**: the question is a wave count, so it depends on `rows`, `N` *and* the SM count, and all six tiles are compiled as siblings in one module |
| cell | `(sm, dtype, head_dim)` — the axes that change the smem layouts | `(sm, dtype, activation)` — the activation is the one axis that changes the arithmetic, and a checkpoint means one of them |
| variants in a cell | 3 masks x 2 bias x 2 paged = 12, plus 4 split-KV, plus 2 decode on sm_90 / sm_120 | 6 tiles x 2 bias = 12 |

Two things it does that the CuTeDSL lane cannot:

| Capability | Why not on `cute` |
|---|---|
| a **K residue** — `K` need not be a whole number of K tiles | there the mainloop predicates only the row axis, so a partial K tile reads the next row of `x`; `gated_mlp_shape_supported` has to refuse it |
| **arbitrary row strides** on every operand (the launcher's; `oasr.gated_mlp` takes contiguous tensors on either lane, so that both serve the same calls) | there the compiled signature marks the tensors compact, so a row-slice of a wider buffer has to be copied first |

One implementation note is worth carrying, because nothing in the C++ says it.
The K residue is predicated into the ZFILL `cp.async`'s own `src_size` operand
(`cute_sm80::copy_zfill`), not into control flow. Written the obvious way —
`if (pred) copy(...) else clear(...)` — ptxas has to order a synchronous `STS`
against an asynchronous `LDGSTS` to the same shared address, and it does that
by bracketing every copy in `BSSY`/`BSYNC` and padding it with three dead
`@!PT LDS RZ, [RZ]`. Measured on the 64x64x32 tile: the K loop's load section
went from ~60 instructions to ~12, the LSU pipe from 2.34M instructions to
1.2M, and the kernel from 0.89x of the CuTeDSL lane to ahead of it everywhere.

### The C++ fused recurrent step (`include/oasr/recurrent/recurrent_step_*.h`)

The same collective decomposition again, and the second lane for the kernel
`oasr/kernels/cute/recurrent/step.py` already implements in CuTeDSL:
`CollectiveRecurrentStepMainloopSm80` + `CollectiveRecurrentStepEpilogue`,
composed by `RecurrentStepKernel`, with `recurrent_step_launch_template.h` the
one file that names an architecture. `recurrent_step_tiles.h` is CuTe-free, so
`csrc/recurrent_step_jit_binding.cu` exports it as a capability oracle and
`tests/kernels/test_recurrent_cpp.py` holds the Python mirror to it over six
architectures from one box.

One fused timestep, with the gate dimension *interleaved* so column `n` is
`(hidden n / G, gate n % G)`:

```
gates[m, n] = sum_k previous_h[m, k] * weight_hh[n, k] + input_gates[m, n]
c[m, i]     = sigmoid(g1) * previous_c[m, i] + sigmoid(g0) * tanh(g2)
h[m, i]     = sigmoid(g3) * tanh(c[m, i])
```

The interleaving is what keeps the epilogue inside one CTA tile — a hidden
unit's gates are adjacent columns, so no cross-tile reduction is needed, and
`recurrentStepTileValid` refuses any `block_n` that would straddle one.

| | gated MLP | recurrent step |
|---|---|---|
| tile | **wave count**: is the last wave still saturating DRAM? | **tabled ladder** on `(hidden, batch)`: a dependent launch has no next kernel to overlap its tail with, so what the measurements found was a boundary between two regimes, not a wave count |
| cell | `(sm, dtype, activation)` | `(sm, dtype, kind)` — `lstm` / `rnn_tanh` / `rnn_relu` |
| variants in a cell | 6 tiles x 2 bias = 12 | 8 tiles |

The ladder is *inherited* from the CuTeDSL lane rather than re-derived, so both
lanes run the same tile on every shape and an A/B between them compares
kernels. `test_the_ladder_reproduces_the_cutedsl_lane` pins that.

Three things it does that the CuTeDSL lane cannot:

| Capability | Why not on `cute` |
|---|---|
| a **K residue** — the hidden width need not be a whole number of K tiles | there the mainloop loops `ceil_div(K, k_block)` and predicates only the row axis, so a partial K tile reads past the end of *both* operands |
| **arbitrary row strides** on every operand | there the compiled signature marks the tensors compact, so a row-slice has to be copied first |
| a staging buffer larger than the ring | there the epilogue *aliases* the ring; here it is a `union`, so `can_implement` needs no such clause |

Two epilogue details are worth carrying, because nothing in the C++ says them:

- **The global loads are issued before the mainloop.** The transition needs
  `input_gates` and `previous_c` from global memory and the affine from shared;
  the first two depend on nothing the K loop computes, so the kernel shell issues
  them first (`load_inputs`) and their latency hides behind the whole loop —
  1.04–1.10x on the latency-bound steps. The 128x128 tile, where the carried
  values would be 16 (RNN) or 20 (LSTM) registers against a 512-thread CTA's
  128-register cap, loads them after the loop instead (`kPrefetchInputs`).
- **The accumulator staging is padded by 8 floats per row, not 1.** Both avoid
  the MMA-C store's bank conflict; only 8 also keeps every row 16-byte aligned,
  so a cell's four gates come back in one `LDS.128` instead of four `LDS.32`.
  `stride % 32 == 8` puts a 16-lane `STS.64` phase on 32 distinct banks and an
  8-lane `LDS.128` phase likewise. `cuobjdump -sass` confirms both.

One declared limitation: the widest **one-gate** variant (tile 7, 32 epilogue
slots on a 512-thread CTA) sits at REG:128 with a 32-byte stack frame, where
every LSTM variant is at REG:54-120 with no spill. Nothing reaches it — a
vanilla RNN is never routed under `auto`, and tile 7 needs `hidden > 1536` and
`batch > 128` — so it is declared rather than fixed. The header comment records
the two causes that were tested and refuted, so a later attempt starts past
them.

Routing is `oasr/jit/recurrent_cute.py` — the arbiter, and the CuTeDSL lane's
compile cache. `OASR_RECURRENT_CUTE` decides whether to fuse;
`OASR_RECURRENT_BACKEND` decides which lane. Measurements:
`.artifacts/recurrent_cpp_validation.md`.

### CuteDSL kernels (`oasr/kernels/`)

`oasr/kernels/` holds low-level implementations that `nvcc` and Ninja do **not**
build: the CuTe DSL compiles them.

- `kernels/cute/attention/base.py` — abstract `FmhaBase` + `pick_arch_cls(major, minor)`
- `kernels/cute/attention/fmha_sm80.py` — `FmhaSm80`, the mainloop (sm_80: A100, A30)
- `kernels/cute/attention/fmha_sm{86,89,120}.py` — thin subclasses for Ampere
  consumer, Ada and consumer Blackwell.
- `kernels/cute/attention/fmha_sm90.py` — `FmhaSm90`, a warp-specialized
  TMA + `wgmma` kernel for H100, with `FmhaSm80`'s mainloop for what it is not
  built for ([the CuTeDSL Hopper kernel](#the-cutedsl-hopper-kernel-oasrkernelscuteattentionfmha_sm90py))
- `kernels/cute/attention/combine.py` — `FmhaCombine`, `FmhaSm90`'s split-KV
  combine pass, written operation for operation like `fmha_combine.h`
- `kernels/cute/recurrent/step.py` — `RecurrentStepCute`, one fused LSTM/RNN
  timestep as a tensor-core GEMM with the state transition in the epilogue
- `kernels/cute/mlp/gated.py` — `GatedMlpCute`, a **dual-B** GEMM: one A tile in
  shared memory feeding *two* `mma.sync` chains against two B tiles, with
  `activation(gate) * up` applied to the FP32 accumulators. The shape of
  CUTLASS's `examples/45_dual_gemm`, and the reason a gated MLP needs no
  intermediate tensor
- `kernels/cute/` — FlashAttention-style helpers: `block_info.py`, `seqlen_info.py`,
  `mask.py`, `softmax.py`, `tile_scheduler.py`, `pack_gqa.py`, `paged_kv.py`,
  `named_barrier.py`, `copy_utils.py`, `layout_utils.py`, `ampere_helpers.py`, `utils.py`

Each is compiled via `cutlass.cute.compile()` and cached per config —
`oasr/jit/attention.py::_compiled_fmha`,
`oasr/jit/recurrent_cute.py::_compiled_step`,
`oasr/jit/mlp.py::_compiled_gated_mlp` — always with `--enable-tvm-ffi`, which
is what lets the callable take torch tensors directly and be captured into a
CUDA graph.

**The compiled kernel is kept.** A compile site does not call `cute.compile`
for its result; it hands a `CuteDslJitSpec` (`oasr/jit/cute_dsl.py`) the
function that would, and the spec follows the lifecycle of every other module:

1. a precompiled object in an [ahead-of-time provider](#ahead-of-time-compilation);
2. the JIT cache's: `<OASR_JIT_DIR>/cute_<family>/<key>/<kernel>.o`;
3. a compile -- without the DSL's execution engine, which an exported kernel
   never uses -- exported with `export_to_c` and published under the object's
   file lock by an atomic rename. `OASR_DISABLE_JIT` refuses this step.

What a process calls is always the object reloaded through
`cute.runtime.load_module`, whether it compiled the kernel or found it, so a
hit and a miss run the same code; the reloaded kernel is the in-process one bit
for bit. This is FlashInfer's mechanism (`JitSpecCuteDsl`); the store differs,
being addressed by content like the rest of the cache rather than wiped when a
`meta.json` stops matching.

A kernel is five things, and each is in its key:

| | In the key as | Changes when |
|---|---|---|
| Its sources | a digest of every file under `oasr/kernels/cute` and of the module that compiles the family | a kernel, a shared helper or a compile site is edited |
| Its parameters | the object's name: a label and a digest of the whole specialization, the same values the in-process cache is keyed on | another head count, dtype, tile, mask |
| Its target | `--gpu-arch`, named to the compiler explicitly (`sm_120a`) | another architecture, or `CUTE_DSL_ARCH` |
| How it is compiled | the options every compile is given (`--enable-tvm-ffi --divmod-semantics=legacy`) and how its launcher is exported (`host_cpu`); for the local cache also every `CUTE_DSL_*` variable of the process | `cute_dsl.compile_options` / `export_options` are edited; a DSL variable is set (`CUTE_DSL_COMPILER_OPT`, `CUTE_DSL_USE_EXTENSION_COMPILER`, `CUTE_DSL_KEEP`, ...) |
| The compiler | every `nvidia-cutlass-dsl*` distribution and TVM-FFI | an upgrade; for the local cache also a rebuilt wheel of one version (`RECORD`) or another Python |

Each compile setting is named because its default moves between DSL releases.
`--divmod-semantics=legacy`: 4.9 began taking signed `%` to Python's semantics,
and a compile that says nothing warns at every site it cannot prove unaffected;
the kernels take `%` of non-negative indices only, so both semantics compute
the same values and `legacy` keeps the instructions they were measured with.
`host_cpu`: a kernel's object is a cubin and the host code that launches it,
and the DSL compiles that host code for the CPU it runs on unless told
otherwise -- AVX, on the machines these are built on -- so an object built on
one machine, which is what a provider is, faults on a CPU without it. Every
export names the baseline of its architecture; the cubin is the same either
way. The DSL's own variables are keyed for the local cache only, as
`OASR_EXTRA_CUDAFLAGS` is for an `nvcc` module: they change what the DSL
compiles on top of the options it is given, and a variable such as
`CUTE_DSL_KEEP` acts only when a kernel is compiled, which a cache hit would
skip.

An edit therefore leaves the old key directory for `oasr jit prune` rather
than deleting objects another process may be about to load. Sources that
cannot be read are not half-keyed: the kernel is compiled in process and not
kept, as it is when the cache cannot be written. `OASR_CUTE_PERSIST=0` does the
same for every kernel (the A/B arm).
`tests/kernels/test_cute_dsl_cache.py` holds each row of the table.

Each of the three also owns a **routing** module beside its compile cache, because
a fused kernel that is faster on some shapes and slower on others has to say
which: `OASR_ATTN_BACKEND`, `OASR_RECURRENT_CUTE`, `OASR_GATED_MLP_CUTE`, each
with the measured rule in the module. Under `auto` a tuning file (`fmha`,
`recurrent`, `gated_mlp`) answers first, for the shapes it covers. For the gated
MLP the band is **one m-tile** (`M <= 64`): with one m-tile every weight element
is read from DRAM once, which is the bandwidth argument the fusion rests on;
with two it is an ordinary GEMM reading its operands twice and cuBLAS wins. The
*tile* inside the band is chosen by `N` and not only by `M` — see
`select_gated_mlp_tile`, and the ten lines of it that exist because a rows-keyed
table lost 10% at one model width.

Each of the three has **two** fused lanes, `cute` and `cxx`, and they spell the
choice differently on purpose. Attention folds both questions into
`OASR_ATTN_BACKEND`, because its fallback (`sdpa`) is itself a backend and sits
in the same list. The gated MLP cannot: its fallback is *two GEMMs*, which is
not a lane of this kernel at all, so "fuse or not" (`OASR_GATED_MLP_CUTE`) and
"which lane" (`OASR_GATED_MLP_BACKEND`, `auto` / `cute` / `cxx`) are separate
switches. The recurrent step has the same pair (`OASR_RECURRENT_CUTE`,
`OASR_RECURRENT_BACKEND`). Collapsing them would make a rollback and an A/B the
same knob, and they are different decisions: the first is an operator's call
about a shape, the second is a claim about two implementations of the same
thing.

`auto` resolves to `cxx` for the MLP — 1.00x-1.11x of the CuTeDSL lane over
four interleaved, graph-replayed sweeps with no row regressing, plus a strictly
wider shape contract — and for the recurrent step, for the same two reasons. It
resolves to `cute` for attention, where the C++ lane's paged mode still reads
0.85-0.94x, except on sm_90 (`CXX_PREFERRED_SM`), where it is the C++ lane's
Hopper kernel.

### Which routing decisions travel, and which are extrapolations

The routing splits cleanly in two, and only one half follows the card it runs on:

| | reads the machine | example |
|---|---|---|
| **derived** | yes | `gated_mlp_ctas_per_sm` takes the real opt-in shared memory and `max_threads_per_multi_processor`, and `select_gated_mlp_tile` does wave arithmetic against that and `multi_processor_count`; `selectBmmTile` takes `getDeviceMultiProcessorCount()` |
| **measured** | no | `_LSTM_BANDS`'s `(hidden, batch)` cut-offs, the `_TILES` ranking, the gated-MLP candidate list — timed once and written down |

A measured cut-off is neither wrong nor a guess; it is the best available
estimate. But the crossover it encodes is a function of SM count and memory
bandwidth, and the supported set — sm_80, sm_86, sm_89, sm_120 — spans an A30
(56 SMs, 933 GB/s), an A100 (108, 1555), an L40S (142, 864) and an RTX 5090
(170, 1792). All four got the same numbers, with nothing saying whose they were.

`oasr/jit/measured.py` is where each table now names the GPU it was timed on, the
note holding the protocol, and what moves the crossover. Off that card the table
still applies — which side wins at each extreme is a property of the algorithm,
only the boundary between them is a property of the machine — but the fact is
logged once and reported by `oasr.layers.format_gap_report()`:

```
  routing tables measured on another GPU (applied as an extrapolation):
    jit.recurrent_cute._LSTM_BANDS / _TILES
        measured on NVIDIA GeForce RTX 5090 (sm_120, 170 SMs), 1792 GB/s; running on NVIDIA A30 (sm_80, 56 SMs)
```

Identity is `(compute capability, SM count)`, both queried exactly. Bandwidth is
deliberately *not* computed from `memory_clock_rate × bus_width`: that formula is
right for HBM and GDDR6 and wrong for GDDR7, so on an RTX 50-series card it would
report the measured machine as an extrapolation of itself.

## Utilities

`oasr/utils/`:

| Module | Contents |
|---|---|
| `validation.py` | `@supported_compute_capability([80, 86, ...])` marks a check function with the SMs it supports; `@backend_requirement(backend_checks={...}, common_check=fn)` wires validation into a public API function and adds `.is_backend_supported()` / `.is_compute_capability_supported()` helpers. Offered to a new kernel; no shipped entry point uses either |
| `mappings.py` | dtype and enum helpers |
| `timer.py` | `Timer`, a wall-clock context manager that synchronizes the device |
| `staging.py` | `to_device(values, dtype=, device=)`: small host index lists to the device through pinned memory, without draining the stream |
| `capture_guard.py` | `capture_guard()`, `cuda_work()`, `CudaWorkLock`: the readers-writer lock that keeps a CUDA-graph capture apart from other threads' CUDA work |
| `nvtx.py` | `nvtx_push` / `nvtx_pop` / `nvtx_range`, no-ops unless `OASR_NVTX=1` |

`oasr.testing.bench_gpu_time(fn, args, ...)` times one callable: CUDA event
timing, or CUPTI through `triton.testing.do_bench` with `enable_cupti=True`
where Triton is installed. It returns `(median_s, std_s)`. The benchmark harness
and the tuner time with protocols of their own (`benchmarks/core/timing.py`,
`oasr/tune/bench.py`).

## Ahead-of-time compilation

Kernels compile on first use by default. An ahead-of-time build compiles them
beforehand and puts them where the JIT looks first, so a process starts without
waiting for a compiler, or without having one.

```bash
python -m oasr.aot --out-dir /opt/oasr/aot --arch "9.0a 12.0a"   # the nvcc modules need no GPU
OASR_AOT_DIR=/opt/oasr/aot OASR_DISABLE_JIT=1 oasr-server --ckpt-dir ...
oasr jit status            # where each module would come from, compiling nothing
```

Nothing is compiled differently for it. `oasr.aot.gen_all_modules()` returns
the same `JitSpec` objects the JIT builds, and the build runs them: one set of
sources, generators and flags, which is why a new kernel family is registered
there once and is then both. What an ahead-of-time build adds is where the
result goes.

**Two kinds of module, one lifecycle.** `KernelSpec` (`oasr/jit/core.py`) is
what both are: `JitSpec`, a module of C++/CUDA sources that `nvcc` builds into
a shared library, and `CuteDslJitSpec`, one
[CuTe-DSL kernel](#cutedsl-kernels-oasrkernels) kept as an object file. A
provider holds both and `try_load` → `build` → `load` is the same three steps
for either.

**CuTe-DSL kernels in a build.** A pinned provider takes them when the build
machine can compile them: it needs the DSL and a CUDA device *of the
architecture being built for*, because a compile site describes its operands
with device tensors and reads its kernel class from the device. Otherwise the
build says so and the provider holds the `nvcc` modules alone
(`--no-cute-dsl` skips them outright). Which kernels: the recurrent step's
tile table, which is finite, and **every kernel this machine's JIT cache holds
for the current sources** -- attention and the gated MLP are specialized on a
model's geometry, which no table lists, so the set a deployment needs is the
set its own start-up and traffic compiled. Warm the cache with the model first
(start the server, or run a benchmark), then build. A kernel recorded under an
older key is not rebuilt: the warm-up is what says which are wanted now. A specialization the provider
lacks is not fatal under `OASR_DISABLE_JIT`: an unnamed attention call
[steps down](#when-a-backend-cannot-be-had) to the C++ lane.

**Providers.** A build writes one directory per architecture (`sm90a/`,
`sm120a/`: every module as that device would build it) and, with `--portable`,
one for the [portable](#pinned-and-portable-modules) modules. Each holds
`<module>/<module>.so`, `cute_<family>/<kernel>.o` for the CuTe-DSL kernels,
and a `manifest.json` describing what every one was built from. Providers are looked for, in order, in `OASR_AOT_DIR` (one or more
directories, each a provider or a directory of them), in the package's own
`oasr/_data/aot`, and in installed packages that name a directory in the
`oasr.jit_cache` entry-point group, so a package per architecture can ship
them. They are only ever read.

**The lifecycle** (`KernelSpec.build_and_load`):

1. `try_load()`: a precompiled copy that matches, else the JIT cache's library;
2. `build()`: a compile into the JIT cache, under the module's file lock;
3. `load()`.

**A precompiled module is loaded only when it is the one this process would
build.** The manifest records each module's *source key* (its sources, the
project headers, CUTLASS's version and the flags the spec declares;
`JitSpec.source_key`), its `-gencode` targets, and the TVM-FFI version it was
linked against. It is used when the key is the caller's, the targets include the
caller's and that version is the installed one. So an edited kernel is compiled,
not shadowed by a stale copy, and a module built for another GPU generation is
passed over with the reason kept. The source key asks no compiler, which is how
a machine without a toolkit recognises what a build machine wrote. It is
deliberately weaker than the JIT cache's key, which also names the compiler and
the expanded commands: that one names a file in a cache this machine writes.

**`OASR_DISABLE_JIT=1`** forbids compiling. A module that is neither
precompiled nor in the JIT cache then raises `JitDisabledError`, naming the
module, the providers that were looked at and why each candidate did not match,
instead of starting a compiler. `oasr jit status --require-prebuilt` answers
the same question for every `nvcc` module before a deployment does.

What an ahead-of-time build does not cover:

- **CuTe-DSL kernels for another architecture, or with no GPU.** See above:
  they are built on the architecture they run on. The `nvcc` modules have no
  such limit.
- **Cells no shipped model asks for.** The C++ attention cells are built for the
  head dims that pad to 64 and 128, the gated MLP's for SiLU and the recurrent
  step's for the LSTM. Another head dim or activation, or an RNN's step,
  compiles its cell on first use.
- **The tuning modules** (`gemm_tune`, ...): what `oasr tune build` measures,
  not what a server loads. `oasr tune prebuild` compiles those.
- **A mixed-GPU process.** A process still serves one architecture; providers
  for several can sit side by side, and each process loads its own.

The design follows FlashInfer's: one set of module generators, an abstract
spec with an `nvcc` kind and a CuTe-DSL kind, per-architecture precompiled
providers consulted before the JIT, and a switch that turns a miss into an
error. Three things differ. A provider's module is matched by content rather
than by package version. A miss under that switch steps down to another
backend where one computes the same function, instead of always raising. And
the per-call dispatch across architectures that FlashInfer does for mixed
hosts is not implemented.

## Autotuning

`oasr/tune/` produces what the shape-aware selection reads: the census of shapes
a deployment runs, one benchmark protocol (`oasr/tune/bench.py`), the cost
model, the region partitioner and the tuning database, driven by the `oasr tune`
subcommands (`census`, `build`, `prebuild`, `evaluate`, `diff`, `status`,
`export-misses`, `compare-inductor`) and by the `oasr.autotune()` context
manager, whose GEMM winners land in the user tier. See
[autotuning.md](autotuning.md).

## Adding a kernel family

Seven steps, in order:

1. Kernel header in `include/oasr/<family>.cuh`
2. TVM-FFI launcher in `csrc/<family>.cu`
3. TVM-FFI JIT binding in `csrc/<family>_jit_binding.cu`
4. JIT generator in `oasr/jit/<family>.py`
5. Python functional API in `oasr/functionals/<family>.py`
6. `nn.Module` wrapper in `oasr/layers/<family>.py`
7. AOT registration in `oasr/aot.py`

The `/add-cuda-kernel` skill (`.claude/skills/add-cuda-kernel/SKILL.md`) walks
through all but the layer wrapper with worked code, and through the tests, the
export and the benchmark. `/benchmark-kernel` covers measuring the result.

pybind11 bindings (`csrc/pybind/`) remain for the work that is **not** a kernel:
the CPU-side CTC/WFST decoders, the post-decode alignment pass, the packing
planner and the streaming feature ring. New *kernels* do not use them — TVM-FFI
JIT is the route for anything that runs on the device.

The distinction is about where the work runs, not how fast it is. `csrc/alignment/`
holds no CUDA at all; it is there because the pass runs on the engine's step-loop
thread, which holds the GIL for every request the engine finishes, and in Python
it cost more than the CTC decode it decorated. The beam read-back is the same
story on the *untimed* path: `out_lengths[b, k]` is a 0-d tensor plus an
`item()`, and a slice is another tensor, so materialising a 16-beam block row by
row cost more than the decode's own device→host copy.

Neither has a Python twin in the package — `oasr/engine/decode/alignment.py` is
marshalling only, because a fallback here is a slow path a deployment lands on
silently. Both are compiled into `_C` unconditionally, so a successful build
always has them and no call site checks. So `test-cpu.yml`, which compiles
nothing, cannot cover the implementation, as it cannot cover the CPU-side C++
decoders: the rule is checked against a Python oracle kept inside
`tests/decoders/test_alignment.py` (exact agreement over randomised input and
every Unicode code point), and the classes that run the C++ skip without the
extension.
