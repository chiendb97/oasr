# Engine Architecture — Extension Points

OASR's inference engine is built around **one registry per extension axis** so new
model architectures, decode families, streaming runtimes, batching policies,
checkpoint formats, tokenizers, feature frontends, speech detectors and
quantization schemes plug in by *subclassing a base + registering* —
never by editing the engine core. This mirrors the `model_executor` split in
vLLM / SGLang, adapted to ASR (an acoustic **encoder** feeding a **decode** stage
that is either non-autoregressive CTC/Paraformer or an autoregressive
transducer/AED/LLM loop).

## The nine seams

| Axis | Base class | Registry / builder | Selected by | Detail |
|------|-----------|--------------------|-------------|--------|
| Encoder architecture | `oasr.models.BaseEncoder` / `BaseAsrModel` | `oasr.models.registry` (`register_model`, `build_model_from_checkpoint`) | native format → `architecture=` override → `CheckpointConverter.detect` | [models.md](models.md) |
| Checkpoint format | `oasr.models.registry.CheckpointConverter` | same registry; `oasr.from_pretrained` resolves local dir / catalogue name / HF Hub id | `converter.detect()` | [checkpoints.md](checkpoints.md) |
| Decode family | `oasr.engine.decode.DecodeStrategy` | `oasr.engine.decode` (`register_decode_strategy`, `build_decode_strategy`) | `EngineConfig.decode_method` validated against `model.capabilities`, else `model.default_decode_type` (+ `config.decoder_type` splits CTC into `ctc_cuda` / `ctc_wfst`) | [decoding.md](decoding.md) |
| Streaming runtime | `oasr.engine.streaming_backend.StreamingEncoderBackend` | `oasr.engine.streaming_backend` (`register_streaming_backend`, `build_streaming_backend`) | `model.encoder.streaming_kind` | [cache_manager.md](cache_manager.md) |
| Batching | `oasr.engine.batching.BatchingPolicy` / `PartitionPolicy` | `oasr.engine.batching` (`register_*_policy`, `build_*_policy`) | `config.schedule_policy` / partition flags | [scheduler.md](scheduler.md) |
| Tokenizer | `oasr.tokenizers.Tokenizer` | `oasr.tokenizers` (`register_tokenizer`, `build_tokenizer`) | converter-emitted `TokenizerSpec.kind` | [tokenizers.md](tokenizers.md) |
| Feature frontend | `oasr.features.ExtractorSpec` | `oasr.features` (`register_extractor`, `build_extractor`) | `FeatureConfig.feature_type`, materialized from the converter-emitted `FeatureSpec` | [features.md](features.md) |
| Speech detector | `oasr.vad.SpeechDetector` / `VadSpec` | `oasr.vad` (`register_vad`, `build_detector`) | `VadConfig.backend`; `None` = the decode family's own per-frame signal | [vad.md](vad.md) |
| Quantization scheme | `oasr.quantization.QuantMethod` (+ `ScaledMMLane`, `QuantAlgorithm`) | `oasr.quantization` (`register_quant_method`), `oasr.quantization.kernels` (`register_lane`), `oasr.quantization.algorithms` (`register_quant_algorithm`) | the checkpoint's `QuantizationSpec` (native format v2), else `EngineConfig.quantization`; per layer by module path; a model declares its smoothing groups in `quantization_layout()` | [quantization.md](quantization.md) |

## The layer waist

Orthogonal to the nine registries — which are about *what plugs in* — is the
one about *what every architecture is built from*. Model implementations use
`oasr.layers`, never `nn.Linear` / `nn.Conv1d` / `nn.AvgPool1d` / `nn.LSTM` /
`nn.RNN` / `nn.LayerNorm` / `nn.Embedding` directly.
That is what makes a kernel improvement, CUDA-graph capture or a quantized
path apply to **every** architecture instead of one: `Linear`,
`LinearActivation` and `PointwiseConv1d` are `QuantizableGemm`s and `Conv1d` /
`Conv2d` are `QuantizableConv`s, whose `quant_method` takes over the forward when
a spec selects them (`module_types` chooses which kinds)
([quantization.md](quantization.md)). The kernels underneath are documented in
[kernels.md](kernels.md).

| What | Use |
|---|---|
| Projections | `Linear`, and the TP-shaped `ColumnParallelLinear` / `RowParallelLinear` where the shard axis is unambiguous (QKV and gate/up are column, output and down are row); `CtcProjection` for a CTC head's projection and log-softmax in one kernel |
| Activation | `Gelu`, `Relu`, `Sigmoid`, `Tanh`, and Zipformer's `SwooshL` / `SwooshR` for standalone activation; `Glu` for gating; `LinearActivation` for fused `relu` / `swish` / exact-erf `gelu` / `gelu_tanh` GEMM epilogues |
| Normalization | `LayerNorm`, `RMSNorm`, `BiasNorm`, `GroupNorm`, `BatchNorm1d`, `GlobalCMVN`, `AddLayerNorm`, and `AddRMSNorm`; LayerNorm/RMSNorm expose fused residual-add methods (including residual passthrough for pre-norm chains), with the eps conventions named (`TORCH_EPS`, `ESPNET_EPS`, `QWEN2_RMS_EPS`) |
| Embeddings | `Embedding` (alias `VocabParallelEmbedding`) |
| Attention compute | `Attention` — takes projected, head-split q/k/v; the projections stay on the model under their checkpoint's names. `RelPositionMultiHeadedAttention` is the Conformer's, projections and relative-position term included |
| Position-wise FFN | `FeedForward`, `GatedMLP` — where the upstream layout already nests them under a name. `GatedMLP` offers its whole gate/up/activation/multiply to `oasr.gated_mlp` as one kernel, inside a measured band |
| Rotary | `NeoxRotaryEmbedding` + `apply_rotary_pos_emb` for HF-style per-row positions; `RotaryEmbedding` for the complex `freqs_cis` form |
| Convolution | BTC-native `Conv1d`, `Conv1dActivation`, `DepthwiseConv1d`, and `PointwiseConv1d`; `DepthwiseConv1d` accepts `(left, right)` padding and an optional fused masked residual for FSMN blocks, and `forward_varlen` convolves the segments of a packed row; NHWC-native `Conv2d` / `Conv2dActivation` |
| Pooling | BTC-native `AvgPool1d` and `MaxPool1d`; the CUDA kernel covers symmetric padding, ceil mode, and include/exclude-pad divisors without transposing the residual stream to BCT |
| Recurrent | `LSTM` and tanh/ReLU `RNN`; PyTorch-compatible checkpoint parameters with fused CUDA inference and formula-level CPU/fp32 oracles |
| Attention scores | `MaskedSoftmax` (an additive bias and two broadcast boolean masks, one pass) for a relative-position attention that forms its own scores |
| Softmax and top-k | `Softmax`, `TopK` |
| Kaldi features | `Fbank`, `Mfcc` as modules; a served model's frontend is an [extractor](features.md) |

### OASR is the backend; torch is one you select

OASR targets GPU inference, so `oasr.layers._backend` does **not** treat
PyTorch as a safety net. A layer that quietly reroutes an unsupported shape to
`F.linear` makes a missing kernel invisible, and an invisible gap never gets
closed. Three cases, kept apart on purpose:

| Case | What happens |
|---|---|
| **Out of scope** — CPU tensor, fp32 | Torch serves it, reported once (the norm, softmax and pooling kernels take CUDA fp32 too). The framework does not target these; they exist so the upstream parity oracles can run. Not debt — there is nothing to close. |
| **In scope, no kernel** | A **kernel gap**. It must be declared in `KERNEL_GAPS` naming what is missing and *which layer has to fix it*, or the call **raises**. Declared gaps are counted and printable (`format_gap_report()`). |
| **Kernel is slower** | A performance choice, counted separately so it is never mistaken for a gap — and itself a standing argument for kernel work. |

`OASR_LAYERS_BACKEND` selects the backend: `oasr` (default) or `torch` (the
optional backend, used by the CPU oracles and as the "is this the kernels'
fault" A/B). There is no `auto`.

A model that calls a kernel inline -- from a free function, or on a path too
host-bound to pay a module call -- uses the routed function form of the same
decision rather than the bare `oasr.<op>` functional, which has no torch path:
`oasr.layers.matmul.bmm`, `oasr.layers.softmax.masked_softmax`,
`oasr.layers.conv.glu`, `oasr.layers.activation.swoosh_l` / `swoosh_r`.
A model that calls the functionals directly raises on a CPU tensor and ignores
`OASR_LAYERS_BACKEND=torch`; `test_architecture_encodes_on_cpu` runs every
architecture's encoder on CPU to catch one.

Six gaps are declared, three of them in attention:

| Gap | Missing | Reached by |
|---|---|---|
| `fmha-head-dim` | head dims so wide that even the narrowest K tile at the shallowest cp.async ring overflows smem: **>384** on sm_86/89/120's 98 KiB budget, **>640** on sm_80's 162 KiB, **>896** on sm_90's 226 KiB | nothing in-tree |
| `fmha-arch` | any fused attention on sm_100: neither attention lane (CuTeDSL, C++ CuTe) is built for data-center Blackwell, so masked attention there is SDPA with the mask materialized (Hopper runs the C++ lane) | every padded or windowed attention call on a B200 |
| `fmha-paged-config` | paged attention at a head dim that is not a multiple of 32, or at a page size no K tile is a multiple of: the pages are gathered for SDPA | tiny test configs |
| `transducer-beam-topk` | the fused selection of a transducer beam-search frame past a vocabulary of 1024 or a beam of 32 | nothing in-tree |
| `scaled-mm-int8-sm75` | the int8 GEMM on Turing, which cannot run its sm_80 MMA instruction: the torch reference of the same numerics runs | every int8-quantized GEMM on sm_75 |
| `scaled-conv-int8-sm75` | the int8 convolution on Turing, for the same reason | every int8-quantized convolution on sm_75 |

A process that runs SDPA by choice (`OASR_ATTN_BACKEND=sdpa`, or no CuTeDSL
anywhere but on sm_90, where `auto` takes the C++ lane) is counted as the policy
`fmha-backend-sdpa`, not as a gap.

Full-precision convolution and pooling declare none. Grouped and depthwise
Conv2d calls use the direct NHWC kernel, dense 1×1 calls use the
layout-equivalent GEMM path, and Zipformer's subsampler stays NHWC through its
ConvNeXt block. Speech-LLM pools its BTC tower output directly, using a
vectorized `kernel=2, stride=2` path; generic pooling arguments share the same
direct CUDA family. Both keep a torch path, so convolutional front-ends can run
under fp32 CPU parity oracles.

An unaligned projection is not a declared gap either: a GEMM whose input or
output width is not a multiple of 8 raises, and the fix is at the *model* layer,
via `align_out_features` + `pad_output_projection`.

### Routing rules — capability is necessary, not sufficient

A kernel that *can* serve a shape is not automatically the one that *should*.
These measured policies live here rather than in any model:

* **Attention fuses only when there is a mask to fuse.** A fused call has a fixed
  cost however little attention work there is, and the CuTeDSL lane's
  Ampere-class kernel adds to it: it needs canonical row-major q/k/v, so
  `_ensure_canonical` copies what is not (the C++ lane and the CuTeDSL Hopper
  kernel read strides). Masked shapes win, unmasked ones are a wash, and a masked
  shape with a short query extent can lose. Whisper's encoder and its dense
  cross-attention are never masked, so they run SDPA without any model-side flag;
  its decoder's length-bounded steps fuse.
* **Causal alone stays on SDPA** (`fmha-causal-short`); **causal combined with a
  window is fused** above `FMHA_CAUSAL_WINDOW_MIN_MACS`. The kernel implements
  causal masking with per-CTA block skipping, verified against SDPA — it is a
  policy, not a gap. SDPA has a flash path for causal alone and the fused path
  has a fixed floor at any `T`; but SDPA *refuses* `is_causal` alongside
  `attn_mask`, so the windowed case must materialize a `(B, 1, T_q, T_k)` tensor
  and forfeits flash with it. The crossover is a **work** floor, not a shape one.
* **GEMM has a row floor** (`GEMM_MIN_ROWS`). CUTLASS tiles the M axis, by
  default at 64 or 128 rows depending on the architecture, so a GEMM with few
  rows leaves most of every tile empty and cuBLAS's GEMV-shaped kernel wins. This
  is a *shape* rule, not a work rule — a 51 M-MAC decode-step GEMM is the worst
  shape measured. **It is a pure function of the
  call and is deliberately not relaxed under CUDA-graph capture**, even though
  dispatch cost is free there: a capture-dependent branch makes the graph pick a
  different kernel than eager, and that one-ulp fp16 difference has come out of
  the transducer decoder as different tokens.
* **Dense Conv2d runs through cuDNN on sm_90** (`conv2d-cudnn-faster`), for every
  ungrouped kernel but 1×1 with at least 8 input channels, on a channels-last
  view of the same tensor.
* **The gated MLP fuses inside a measured band.** Outside it
  (`gated-mlp-unfused`) the block runs as two GEMMs and a multiply, which are
  kernels too.

The measurements behind the first three: `.artifacts/fmha_tuning.md`,
`.artifacts/gemm_tuning.md`.

### Two behaviours to know

* **A fully-masked query row comes back zero** from the fused kernel (its
  documented empty-row clamp) where SDPA's math backend gives NaN. Zero is the
  safe answer — a NaN pad row is not inert, because in the next layer a masked
  key still contributes `0 * NaN` and poisons the *real* rows. The torch path
  reaches the same end by keeping the diagonal open, so both backends agree on
  every row a caller can legitimately read.
* **`v` must be finite wherever the kernel can read**, which is up to the K
  *tile* boundary above `cache_seqlens`, not up to the length itself. Finite
  stale data past the length is provably inert; `NaN` / `Inf` are not, and enter
  through `P @ V` where no mask can intercept them. Capacity caches are therefore
  zeroed, guarded by a zeroed-tail assertion rather than a parity check — the
  corruption is non-deterministic, which parity tests structurally cannot catch.

`tests/models/test_layer_waist.py` is the ratchet: it builds every registered
architecture tiny on CPU, walks `named_modules()`, and fails on a bare torch
layer. Its tiny-config table is keyed off `list_models()`, so a new
architecture with no entry fails rather than going uncovered. It also pins that
each layer's kernel and torch paths agree on CUDA — without that, the CPU parity
oracles are evidence about nothing the server runs.

One non-migration is deliberate: `fc1` / `fc2` stay flat modules in HF Whisper
and the Qwen2-Audio tower because composing a `FeedForward` there would insert a
level into every checkpoint key. Their `fc1` is a `LinearActivation("gelu")`,
which keeps the same `weight` / `bias` keys and selects the exact-erf epilogue;
the post-conv sites use standalone `Gelu`. `gelu_tanh` remains a distinct name
for checkpoints trained with the approximation.

## Data flow

```
Request → [VAD segmenter] → InputProcessor (fbank) → Scheduler (BatchingPolicy + PartitionPolicy)
   → ModelRunner
        ├─ offline:   model.forward_offline / forward_offline_packed → enc_out
        └─ streaming: StreamingEncoderBackend.forward_step           → enc_out
   → OutputProcessor (facade) → DecodeStrategy (+ Detokenizer) → RequestOutput
```

- The **model** splits into `encoder` (acoustic) + `head` (CTC) **or** `decoder`
  (autoregressive). `encode_offline` / `encode_chunk_paged` return raw hidden
  states; the fused `forward_offline` / `forward_chunk_paged` (encoder+head →
  log-probs) are the CTC fast path that CUDA-graph capture preserves.
- A `DecodeStrategy` declares `consumes` = `"log_probs"` (CTC fused-head fast
  path), `"hidden"` (autoregressive families drive `model.decoder` themselves),
  or `"both"` (hidden + log-probs — CTC+AED rescoring); and `incremental = True`
  for label-synchronous AR families driven via the bounded
  `begin_offline` / `advance(StepBudget)` / `has_pending` protocol.
- The encoder declares `streaming_kind` (`"paged"` / `"slot"` / `"stateful"` /
  `"none"`) plus `subsampling_rate` / `right_context` / (slot, stateful)
  `streaming_chunk_frames` and `streaming_window_frames`; the engine reads
  streaming geometry from there, not from hardcoded constants.
- The encoder also declares **what it carries across chunks**, so a new streaming
  cache is data rather than a new manager: `streaming_state_specs` (extra
  fixed-extent per-stream tensors beside paged K/V — see `docs/cache_manager.md`
  §10), `slot_state_specs` (the *whole* cache, when every tensor in it is
  fixed-extent — the slot runtime's contract),
  `fixed_attention_window` (a *trained* attention span, which makes the engine
  pre-fill the K/V window so one shared position table is correct), and
  `streaming_geometry(chunk_size)` (a front-end the generic window formula does not
  describe, and the place to **refuse** a chunk size it cannot serve). All four
  default to "nothing declared", so an encoder that needs none of them is unaffected
  by their existence.
- The **feature frontend** declares its streaming frame grid the same way:
  `ExtractorSpec.framing` → `StreamingFraming(span, hop, history, prefill)` plus an
  optional `streaming_fn`. `supports_streaming` is derived from it, so streamability
  cannot disagree with the arithmetic; every number in the streaming feature loop's
  frame arithmetic comes from here.

## Extension cookbook

**Add an encoder architecture** (e.g. Paraformer, Branchformer):
1. `class FooEncoder(BaseEncoder)` — implement `forward`, the introspection
   properties, and (for streaming) either `forward_chunk_paged`
   (`streaming_kind="paged"`, for K/V that grows) or
   `get_streaming_init_states`/`streaming_forward` over a list of state tensors.
   When every tensor in that list is fixed-extent, also declare it
   (`slot_state_specs`, in list order, zero-initialised) plus
   `streaming_pad_value`, and return `"slot"`: the engine then owns the state in
   a slot cache and captures the step. `"stateful"` threads the list per request
   and captures nothing.
   `streaming_kind` must describe what *this config's weights* can actually do,
   not what the class implements — return `"none"` when the loaded checkpoint has
   no chunk-wise path (Zipformer does this for `causal=False`). It is the value
   the engine gates on: `"none"` makes streaming service mode fail at
   construction with a clear message and makes `cache_spec` `None` so no paged
   pool is allocated. An encoder that over-claims builds an engine that raises on
   its first request instead.
2. `class FooModel(BaseAsrModel)` with `from_config` + `load_weights`.
3. A `CheckpointConverter` + `register_model("foo", ...)` in the package
   `__init__`. In this repository, also list the package in `_BUILTIN_PACKAGES`
   (`oasr/models/registry.py`) and export its model class from `oasr.models`; from
   another one, declare an [entry point](#from-a-package-of-your-own). No engine
   edits.
4. Build it from `oasr.layers` (see **The layer waist** above) and add a tiny
   config to `tests/models/test_layer_waist.py` and
   `tests/models/test_contract.py`. All of it is enforced: the conformance
   test fails on a bare `nn.Linear`, and both files fail if your architecture
   has no tiny config to check.

**Add a decode family** (e.g. a new AR paradigm):
1. `class FooDecoder(BaseDecoder)` (`oasr.models.decoders`), whose one abstract
   method is `init_state` — for label-synchronous AR families add the batched
   incremental surface `prefill` / `step` / `select`
   (see `oasr/models/whisper/model.py` and `oasr/models/speech_llm/llm.py`).
   Transducers, which are frame-synchronous, compose a `TransducerPredictor`
   (`init_state` / `predict` / `advance` and `stack_states` / `unstack_states`) +
   `Joiner`.
2. Declare the family's required model surface in
   `oasr/models/interfaces.py::CAPABILITIES` — dotted attribute paths plus a one-line
   `why`.  `build_decode_strategy` validates every model against it once, so a
   checkpoint advertising a capability it cannot serve fails at engine construction
   naming the missing members, and `tests/models/test_contract.py` checks the table
   against every registered architecture (built tiny on CPU).  This is the answer to
   "what must a model implement to support family X".
3. `@register_decode_strategy("foo")` on a `DecodeStrategy`.  Its abstract
   methods are `decode_offline`, `decode_streaming_batch`,
   `decode_streaming_chunk` and `finalize`; an offline-only family raises from the
   last three.  Frame-synchronous: `decode_offline` decodes in one shot.
   Label-synchronous AR: set `incremental = True` and implement `begin_offline` /
   `advance(StepBudget)` / `has_pending`, or subclass `IncrementalArStrategy`,
   which implements them over two hooks, `_prefill` and `_is_eos`.  Call
   `budget.take()` before every batched decoder step and stop when it returns
   `False`: the budget carries **both** a step cap
   (`EngineConfig.decode_steps_per_tick`) and a wall-clock deadline
   (`EngineConfig.max_tick_ms`), whichever binds first.  The deadline is the one
   that matters for a serving deployment — the dispatcher holds the GIL for a
   whole tick, and step cost is model-dependent — an order of magnitude between
   a tiny AED decoder and a 7B LM (`.artifacts/engine_perf.md` §3) — so a step
   count alone lets one model's tick run far longer than another's.  Working
   references: `transducer.py` (frame-sync greedy, offline + streaming sessions),
   `rescoring.py` (`consumes="both"`), `aed.py` / `llm.py` (incremental).
4. Declare the family's knobs as an **options dataclass** and point
   `options_cls` at it (`oasr/engine/decode/options.py`).  Read them through
   `self.options`; do **not** add fields to `EngineConfig`.  Each field is
   `option(default, legacy=..., doc=...)`, where `legacy` names a deprecated flat
   `EngineConfig` attribute carrying the same default — that is how the existing
   families keep their public API and their `oasr-server` flags working.
   Resolution order is defaults → legacy field → `EngineConfig.decode_options`,
   and an unknown key in `decode_options` **raises** at engine construction
   naming the valid ones.  Operators reach every knob through the generic
   `oasr-server --decode-option k=v`, typed from the option's annotation, so a new
   family needs no new flag.  This is what keeps `EngineConfig` from growing a
   field per family, and a Whisper engine from constructing a CTC beam config and a
   WFST config it would never read.

   A knob that governs the *tick loop* rather than one family — `max_tick_ms`,
   `decode_steps_per_tick`, `max_decode_slots`, `decode_kv_budget_gib` — still
   belongs on `EngineConfig`: the executor owns those, not the strategy.

   Per-**request** options are a different axis: they live on
   `oasr.engine.DecodingOptions`, are mirrored by `oasr_wire::DecodingParams`,
   and the two key sets are asserted equal at server startup
   (`DecodingOptions.assert_matches_wire_keys`): one added on a single side would
   be accepted and silently ignored.

**Add a streaming runtime:** `@register_streaming_backend("my_kind")` on a
`StreamingEncoderBackend` (`allocate` / `forward_step` / `free` + window
geometry); have the encoder report `streaming_kind = "my_kind"`.

The `consumes` axis is orthogonal to this one and must stay that way.  A backend
gets the decode strategy's declared `consumes` and picks the matching chunk
forward — fused `forward_chunk_paged` (encoder + head → log-probs) or
encoder-only `encode_chunk_paged` (→ hidden).  Everything downstream of that
choice, CUDA-graph capture included, must treat the result as an opaque
`(B, chunk, C)` tensor: `GraphedEncoderForward` takes the *callable*
(`chunk_forward`) and never inspects its output, so `consumes` never decides
which optimisations a family gets.

One contract the backend owns: a captured graph reuses **one output buffer per
shape key**, in a memory pool all keys share, so a tensor it hands out is live only
until the next replay at that key or the next capture at any key.
`PagedStreamingBackend` copies a replayed batch's output exactly when the step still
has a short final window to run after it.

**Beam search** is available to both AR shapes and is worth reading before adding
a third: `decode/transducer_beam.py` (frame-synchronous) scores and reorders on the
**device**, recording a back-pointer per slot and frame, because it runs one beam
step per encoder frame and a host-side reorder would be Θ(T²), and reads each
chunk's result back in one copy; `decode/incremental_beam.py` (label-synchronous)
keeps its hypotheses as host lists because an AR step is a full decoder forward and
`k` list copies are free next to it.  The label-synchronous one needs **no new model
method**: on dense decoder KV `select(state, idx)` is an `index_select`, so
repeated indices both expand a prefilled batch into a `B*k` grid and reorder it
onto each slot's parent.  Paged KV refuses a repeated index, so a beam runs on
dense KV.  Both are gated by the same property — beam width 1 must reproduce
greedy token-for-token — which is the only exactness oracle available without a
reference implementation.

**Add a speech detector** (e.g. Silero, MarbleNet, FSMN-VAD):
1. Subclass `oasr.vad.SpeechDetector` and implement whichever entry point your
   declared `consumes` names — `detect` for a waveform, `detect_from_asr` for a
   tensor the ASR produced. Build it from `oasr.layers` like any other model.
2. `register_vad(VadSpec(...))`. Four declarations carry consequences:
   * `consumes` decides which entry point the engine calls, and makes *"an
     ASR-derived detector cannot pre-segment"* a fact of the type — the registry
     **refuses** a spec that claims `presegment` with an ASR-derived `consumes`,
     at registration rather than at first request;
   * `modes` is the role set (`presegment` / `stream` / `posthoc`), checked
     against the engine's service mode and `vad.mode` at construction — a
     streaming `vad.mode="segment"` needs `presegment` *and* `stream`, because
     there the detector has to decide what the encoder sees, incrementally;
   * `min_silence_floor_ms` is the shortest silence the signal can distinguish
     from its own sparsity. The ASR-derived signals are peaky, and without this
     the streaming preset's 100 ms would be applied to a spike train;
   * `needs_weights` says the detector is a model of its own, so the engine
     refuses a configuration with no `vad.model_dir` at construction and names
     the flag — rather than the factory discovering it, or worse, a randomly
     initialised network producing an activity trace that looks like a
     distribution.
3. A detector that reads the waveform declares its own `framing`, and the registry
   refuses one without it; one whose grid is the encoder's leaves it `None` and is
   told `seconds_per_frame`.
4. A detector that carries state across chunks sets `stateful` and implements
   `new_state`, `detect_streaming` and `stack_states` / `unstack_states`. The pair
   is what keeps the streaming stage's detector call **batched across the pool**:
   the stage holds N opaque per-stream states and only the detector knows how to
   lay them out as a batch — the same protocol the transducer predictor uses.

The segmenter and the endpointer are **not** part of the axis — they are shared
policy, so every detector produces the same segment semantics, the same knobs and
the same events. That split is what makes a neural VAD and a CTC blank posterior
interchangeable downstream, and it is why the policy half is tested against
synthetic probability traces with no GPU and no checkpoint. See
[vad.md](vad.md).

**Add a batching / partition policy:** `@register_batching_policy("my")` and set
`config.schedule_policy="my"`. The partition policy's name comes from two flags —
`packing` under `enable_sequence_packing`, `frames` when `max_batch_frames` is set,
else `count` — so `@register_partition_policy` replaces one of those three, and
nothing selects a new name.

**Add a checkpoint format:** subclass `BaseCheckpointConverter`
(`oasr/models/converter.py`), declare `architecture` / `source_format` /
`default_checkpoint_name` / `default_decode_type` / `detect_specificity`, and
implement three methods — `detect`, `build_config`, `load_state_dict`.  Then
`register_model`; `from_pretrained` auto-detects it for both local dirs and HF
Hub ids.

The base provides the bundle assembly (`convert()`), the HuggingFace weight-loading
chain (sharded safetensors → single → `.bin`, the last with `weights_only=True`),
and the shared `whisper_logmel` feature spec.  The optional hooks fill the rest of
the bundle: `build_tokenizer_spec(ckpt_dir)` and `build_feature_spec(ckpt_dir)`,
`build_aux(ckpt_dir)` for buffers `from_config` takes (CMVN),
`build_decoding_defaults(config, ckpt_dir)` for blank/sos/eos ids, and
`build_config_for_convert(ckpt_dir, state_dict)` for formats that *infer* the
architecture from tensor shapes — overriding it reuses the weights `convert`
already loaded instead of deserialising a multi-GB checkpoint twice.

Inheriting is optional: the registry still accepts anything satisfying the
protocol, so out-of-tree converters keep working.  Out-of-tree *architectures*
need no edit here at all — declare a `oasr.models` entry point and the registry
imports it on first access.

**Add a feature frontend** (e.g. raw waveform for wav2vec, an 8 kHz telephony
recipe):
1. Write the batch function — `(padded_waveforms (B, T), lengths (B,), FeatureConfig)
   → (features (B, T', F) fp32, feat_lengths (B,))`.  LFR stacking is **not** part of
   it: the engine applies `apply_lfr_batch` over any extractor's output.
2. `register_extractor(ExtractorSpec(kind="my_kind", fn=..., ...))`.  Two declared
   properties carry real consequences, so set them deliberately:
   * `framing=...` gives the frame grid of a frontend that can stream, with a
     `streaming_fn` where the incremental features need a function of their own.
     Leave it out if the frontend normalizes over a fixed window and therefore
     cannot consume a growing buffer — `prepare_streaming` then rejects the
     request with an actionable message instead of producing wrong features;
   * `window_seconds_attr="..."` names the `FeatureConfig` field holding that window.
     `FeatureConfig.fixed_window_seconds`/`_frames` read it, which is what tells the
     batching policies that **every row costs the same** regardless of its length
     (otherwise `max_offline_pad_ratio` splits batches to avoid padding waste that
     does not exist).  It is also the length `long_form`, on by default for such a
     frontend, cuts longer audio into; with nothing to cut it, over-long audio is
     rejected at admission rather than silently transcribed as a prefix.
3. Emit `FeatureSpec(kind=...)` from the checkpoint converter so the engine
   materializes the matching `FeatureConfig` automatically. For a kind of your
   own, say how: `ExtractorSpec(config_from_spec=lambda spec: FeatureConfig(...))`
   is the step from the checkpoint's spec to the config your extractor runs
   under, and `spec_mismatches` reports where an explicit config disagrees
   with it. (The built-in kinds have theirs in `FeatureSpec.to_feature_config`.)

`FeatureConfig.feature_type` is validated against the registry, so registering the
kind is what makes it legal — no edit to the config, the `InputProcessor`, or the
CUDA-graph feature cache.

### From a package of your own

None of the recipes above needs a change to this repository. A package
registers a variant by naming, in the axis's entry-point group, a module whose
import makes the registration:

```toml
# pyproject.toml of the plugin package
[project.entry-points."oasr.decode"]
my_family = "my_package.decode"

[project.entry-points."oasr.tokenizers"]
my_tokenizer = "my_package.tokenizer"
```

```python
# my_package/decode.py
from oasr.engine.decode import DecodeStrategy, register_decode_strategy

@register_decode_strategy("my_family")
class MyStrategy(DecodeStrategy):
    ...
```

[`examples/plugin`](https://github.com/chiendb97/oasr/tree/main/examples/plugin)
is such a package to copy, with a module for every axis but the model and the
speech detector.

After `pip install`, `EngineConfig(decode_method="my_family")` selects it for
any model whose `capabilities` name `my_family`. Which family a model can be
decoded by is the model's to declare, so a new family usually comes with the
model, or a subclass of one, that lists it.

<!-- generated:plugins -->
| Axis | Entry-point group | The module calls | Selected by |
|---|---|---|---|
| model | `oasr.models` | `oasr.models.register_model` | the checkpoint's format, or `architecture=` |
| decode | `oasr.decode` | `oasr.engine.decode.register_decode_strategy` | `EngineConfig.decode_method` |
| streaming | `oasr.streaming` | `oasr.engine.streaming_backend.register_streaming_backend` | the encoder's `streaming_kind` |
| batching | `oasr.batching` | `oasr.engine.batching.register_batching_policy` | `EngineConfig.schedule_policy` |
| tokenizer | `oasr.tokenizers` | `oasr.tokenizers.register_tokenizer` | the checkpoint's `TokenizerSpec.kind` |
| features | `oasr.features` | `oasr.features.register_extractor` | the checkpoint's `FeatureSpec.kind` / `FeatureConfig.feature_type` |
| vad | `oasr.vad` | `oasr.vad.register_vad` | `VadConfig.backend` |
| quantization | `oasr.quantization` | `oasr.quantization.methods.register_quant_method` | the checkpoint's `QuantizationSpec`, or `EngineConfig.quantization` |
<!-- /generated:plugins -->

A checkpoint converter is registered with the architecture it converts to, so
it arrives through the `oasr.models` group. A group is read the first time its
registry is asked for a name, never at `import oasr`, and a plugin that fails
to import is logged and skipped: it costs its own variant, not the built-in
ones. The base classes and registration calls above are **provisional** API
([api_stability.md](api_stability.md)): they can change in a minor release,
with a changelog entry.

## Paradigm coverage

Five decode paradigms across seven encoder architectures, all through the same
seams. Per-architecture detail is in [models.md](models.md).

| Paradigm | Model package | Strategy | Mode |
|---|---|---|---|
| CTC (GPU prefix-beam / WFST) | `conformer`, `zipformer` | `ctc_cuda` / `ctc_wfst` | offline + streaming |
| Transducer (RNNT) | `transducer` (icefall converter, explicit `architecture=`) | `transducer` (`consumes="hidden"`) | offline + streaming |
| CTC+AED rescoring (U2++) | `conformer` (decoder branch kept) | `ctc_aed_rescoring` (`consumes="both"`, opt-in via `decode_method`) | offline |
| AED (Whisper) | `whisper` (HF converter) | `aed` (incremental) | offline |
| Paraformer (NAR) | `paraformer` (FunASR converter) | `paraformer` (one-shot, CIF timestamps) | offline |
| LLM-ASR (Qwen2-Audio) | `speech_llm` (HF converter) | `llm` (incremental, token-streaming partials) | offline |
| Transducer, recurrent predictor (Nemotron ASR) | `nemotron` (HF converter) | `transducer` (`consumes="hidden"`, greedy only) | offline + streaming |

`list_models()` returns this table's model column as the registry sees it at
runtime, including any out-of-tree architecture that arrived through the
`oasr.models` entry point group.

**The first row is one capability with two decoders behind it, not two model
families.** A CTC checkpoint decodes through the GPU prefix-beam decoder by
default; `EngineConfig.decoder_type="ctc_wfst"` plus an `fst_path` (a prebuilt
`.img` or a k2 `HLG.pt`) routes the *same* checkpoint through the in-tree GPU
WFST decoder, offline and streaming alike. That split is on `decoder_type`, below
`decode_method` — see [wfst_decoder_gpu.md](wfst_decoder_gpu.md).

Two seams were reshaped rather than extended when the last row landed, and both
are worth reading before adding an eighth architecture:

* **The transducer predictor state is opaque to its strategy**
  (`TransducerPredictor.init_state` / `predict` / `advance` / `stack_states` /
  `unstack_states`), so one greedy loop serves both a stateless label-window
  predictor and a recurrent one. Beam search is the declared exception. See
  [models.md](models.md#the-transducer-predictor-state-is-opaque).
* **A streaming cache is a declaration, not a manager.**
  `streaming_state_specs`, `fixed_attention_window` + `streaming_geometry`, and
  `ExtractorSpec.framing` between them cover the four kinds of state a chunk
  carries, which is why adding them changed no other architecture. See
  [cache_manager.md §10](cache_manager.md) and [features.md](features.md).

Per-request `DecodingOptions` (`oasr.engine.DecodingOptions` — n-best, generation
cap, sampling knobs, prompt, task and language, word timestamps, end-of-turn and
speech events) ride on `Request` and through the serving front-end; engine-level
knobs stay on `EngineConfig`.

Three streaming runtimes are wired: Conformer/Nemotron (paged), Zipformer
(slot) and the list-state `stateful` runtime, which serves any encoder exposing
the list API and is the slot runtime's parity oracle. Both of the latter batch
ready streams into one `B = N` forward; the slot runtime also captures it, per
power-of-two width through its padding lane. Encoders with
`streaming_kind="none"` are rejected in streaming service mode.
