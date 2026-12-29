# Feature Frontends

Audio feature extraction runs **on the GPU, batched**, and is a registry axis like
every other extension point: a frontend is a registered `ExtractorSpec`, selected
by `FeatureConfig.feature_type`, which the engine materializes from a
converter-emitted `FeatureSpec`.

Registering a frontend is the whole change — no edit to the config, the
`InputProcessor`, the engine, or the CUDA-graph feature cache.

## Module map (`oasr/features/`)

| File | Contents |
|---|---|
| `config.py` | `FeatureConfig` — sample rate, mel bins, frame length/shift, dither, window, LFR, `feature_type` |
| `spec.py` | `FeatureSpec` — the **checkpoint-derived** description a converter emits |
| `registry.py` | `ExtractorSpec`, `StreamingFraming`, `register_extractor`, `build_extractor(config)`, `list_extractors()` |
| `extractors.py` | Registers the built-ins |
| `batched.py` | `batched_fbank` / `batched_mfcc` — the engine's entry into the Kaldi frontend, and the predicate deciding whether a config is served fused or per-utterance |
| `whisper.py` | `batched_whisper_logmel` — the 30 s Whisper recipe |
| `nemotron.py` | `batched_nemotron_logmel` — the NeMo recipe |
| `mel.py` | `slaney_mel_filterbank` — the mel table of the Whisper and NeMo recipes |
| `lfr.py` | `apply_lfr_batch` — low-frame-rate stacking |
| `streaming.py` | `BatchedStreamingFeatureExtractor` — `B` parallel chunked streams |
| `backends.py` | `torchaudio.compliance.kaldi` (default) and the optional `kaldifeat` GPU path — the per-utterance reference |
| `oasr/layers/feature.py` | The Kaldi pipeline itself: the four kernels, the torch path beside them, and `Fbank` / `Mfcc` |

## `FeatureSpec` — what travels with the checkpoint

A converter emits a `FeatureSpec`, and the engine materializes `feature_config`
from it unless the caller set one explicitly (a mismatch logs a warning).

| Field | Notes |
|---|---|
| `kind` | `"kaldi_fbank"` / `"kaldi_mfcc"` / `"whisper_logmel"` / `"nemotron_logmel"`, or [a kind you register](#adding-a-frontend) |
| `sample_rate`, `feature_dim`, `frame_length_ms`, `frame_shift_ms` | The grid |
| `dither` | Converters emit `0.0`, so inference is deterministic |
| `window_type` | The Kaldi analysis window: `"povey"` by default, `"hamming"` for FunASR |
| `lfr_m` / `lfr_n` | Low-frame-rate stacking (FunASR) |
| `window_seconds` | Replaces the width of the recipe's fixed window; `None` keeps the default (30 s for Whisper) |
| `normalize` | Records the normalization the model applies itself (`"global_cmvn"`); no frontend reads it |
| `preemphasis` | Exists so a NeMo config that *disables* the filter can say so |
| `audio_scale` | **Per framework.** WeNet and FunASR multiply by `1 << 15`; icefall/lhotse, HF Whisper, Qwen2-Audio and Nemotron use `1.0`. A wrong value silently drops only the leading token. |

The engine adopts `FeatureSpec.audio_scale` unless the caller set a non-default
`audio_scale` explicitly.

## `ExtractorSpec` — what a frontend declares

```python
register_extractor(ExtractorSpec(
    kind="my_kind",
    fn=...,                     # (padded (B,T), lengths (B,), FeatureConfig)
                                #   -> (features (B,T',F) fp32, feat_lengths (B,))
    framing=...,                # FeatureConfig -> StreamingFraming (optional)
    streaming_fn=...,           # incremental variant of fn, if the grid needs one
    window_seconds_attr="...",  # names the FeatureConfig field holding the window
    frame_counter=...,          # FeatureConfig -> (samples -> frames) | None
    config_from_spec=...,       # FeatureSpec -> FeatureConfig, for a new kind
    spec_mismatches=...,        # (FeatureSpec, FeatureConfig) -> what disagrees
))
```

The last two serve a checkpoint whose `FeatureSpec.kind` is not built in; see
[Adding a frontend](#adding-a-frontend). Three of the others carry real
consequences.

### `framing` — how to reproduce this grid from a growing buffer

`StreamingFraming(span, hop, history, prefill)`:

| Field | Meaning |
|---|---|
| `span` | What one frame *reads* — `n_fft`, **not** `win_length`, for a centered STFT |
| `hop` | Frame advance |
| `history` | Leading samples that are context only. Non-zero exactly when the per-sample transform reaches backwards — NeMo pre-emphasises the *signal* |
| `prefill` | The zeros an offline pass implicitly starts with |

`supports_streaming` is **derived** from `framing is not None`, so streamability
cannot disagree with the arithmetic, and `prepare_streaming` rejects a frontend
that declares none.

Every number the streaming feature loop needs — the per-frame sample span, the
frame count, the initial tail, the pre-emphasis reach — comes from here. The
samples are stored per stream, in `request.audio_tail`: it starts as the prefill
and then holds what the frames emitted so far have not consumed.

`streaming_fn` is the incremental variant of `fn`, for a grid that is not simply
"restart at buffer position 0". Kaldi's `snip_edges` framing *is* its streaming
semantics, so it declares none.

### `window_seconds_attr` — a fixed window makes every row cost the same

It names the `FeatureConfig` field holding the window, which
`FeatureConfig.fixed_window_seconds` / `fixed_window_frames` read. That is what:

- tells the batching policies every row costs the same regardless of its length
  (otherwise `max_offline_pad_ratio` splits batches to avoid padding waste that
  does not exist),
- gives `long_form` the length to cut longer audio into — an offline engine turns
  it on by default for such a frontend — and
- lets the engine reject audio that nothing cuts, with `long_form` and VAD
  segmentation off, **at admission** rather than silently transcribing a prefix.

### `frame_counter` — a frame count the engine may plan from

Given the config, a function from a waveform's samples to the frames `fn`
returns for it, or `None` where the frontend cannot promise one. The engine
estimates every offline request's frame count at admission, for batching. Where
the frontend declares a counter, the estimate is that count, and LFR's
arithmetic on top of it is exact too. `InputProcessor.frame_counts_exact` then
holds, so a caller may plan from the count instead of reading the extracted
lengths back: the packed forward lays out its row from it
([models.md](models.md#sequence-packing)). Kaldi fbank and MFCC declare their
`snip_edges` grid; `snip_edges=False` is another grid and declares nothing, so
its count stays an estimate. A wrong counter misplaces every later utterance of
a packed row, so declare one only for a count `fn` is held to
(`tests/engine/test_input_processor.py::TestExactFrameCounts`).

### LFR is deliberately not per-extractor

It is a post-transform the caller applies over any extractor's output.
`lfr.py::apply_lfr_batch` is a clamped gather driven by `FeatureConfig.lfr_m` /
`lfr_n` (spec-emitted; FunASR Paraformer is 80-mel LFR 7/6 → 560-dim at a 60 ms
hop), and `FeatureConfig.output_dim` folds the stacking in. The engine applies it
in the offline `_fbank_batch` path only; streaming `prepare_streaming` rejects
LFR configs. CUDA inputs use `oasr.lfr_gather`; CPU and
`OASR_FEATURE_BACKEND=torch` retain the vectorized torch reference.

## Built-in recipes

### `fbank` / `mfcc` — Kaldi-compatible

The batched CUDA chain is `stft_frame(remove_dc_offset=True)` → `rfft_power` →
`mel_log` → `dct_lifter` (MFCC only). It frames each varlen row directly from
the padded waveform; there is no `unfold` or framed-waveform copy. `snip_edges`
framing means the offline grid *is* the streaming grid. CPU and
`OASR_FEATURE_BACKEND=torch` use the torch path beside the kernels.

**One implementation.** The pipeline lives in `oasr/layers/feature.py` — the
layer waist — and `batched.py` delegates to it, so `oasr.layers.Fbank` and a
served request are the same code and produce bit-identical output. That is a
property worth asserting (`tests/features/test_batched.py::
test_the_engine_path_and_the_waist_module_are_one_implementation`) rather than
maintaining: two copies of a frontend convention is how a frontend drifts.

**All five Kaldi windows** — povey, hanning, hamming, blackman, rectangular —
stay on the fused path. A window is a table built once per length and device, so
none of them is a reason to fall back. `dither`, `snip_edges=False`,
`use_energy` and `backend="kaldifeat"` still are, and those configs are served by
the per-utterance reference: correct and slow beats fused and approximate.
Streaming refuses `snip_edges=False`, whose half-window offset its per-stream
sample cursor cannot follow.

**The mel-energy floor is `FLT_EPSILON`, not `float32` tiny.** Kaldi is
`mel_energies.ApplyFloor(numeric_limits<float>::epsilon())`, and
`torchaudio.compliance.kaldi` agrees. The two constants are 31 orders of
magnitude apart, so a floored bin is `-15.94` under Kaldi and `-87.34` under
tiny — and which bins get floored depends on `audio_scale`: at `32768` (WeNet,
FunASR) only digital silence reaches it, at `1.0` (icefall) a fifth of real
speech frames do. Only the external oracle can see this. A parity test feeds
the same convention to both sides, which is why the pin lives in
`tests/features/test_feature_kernels.py::TestKaldiMelFloor` against torchaudio.

### `whisper_logmel`

The Whisper recipe: 30 s pad/trim, `n_fft` 400 / hop 160, slaney mels, global
max-norm, `audio_scale=1.0`. Returns **real** per-row frame counts
(`ceil(len/hop)`, HF attention-mask semantics) — Whisper ignores them, the
Qwen2-Audio tower masks by them. Fixed-window, so not streamable.

CUDA uses `stft_frame(pad_mode="reflect")` → cuFFT's 400-point transform →
`whisper_logmel`. The last launcher fuses mel projection and
`log10`, then applies the `row_max - 8` floor and affine normalization in a
second pass per utterance. The logical 30 s padding is read by the framing
kernel rather than materialized. CPU and `OASR_FEATURE_BACKEND=torch` retain
the upstream torch recipe.

### `nemotron_logmel`

The NeMo recipe: pre-emphasis on the waveform, STFT `n_fft` 512 / hop 160 /
win 400 with a **non-periodic** Hann window and **constant** (not reflect)
padding, slaney mels, `log(mel + 2**-24)` — a natural log with no normalization
at all.

It runs on kernels — `oasr.stft_frame` → `oasr.rfft_power` → `oasr.mel_log`:
three launches, no waveform temporaries. The torch path is kept as the CPU path,
the fp32 parity oracle, and the `OASR_FEATURE_BACKEND=torch` A/B.

**Streamable.** It declares `StreamingFraming(512, 160, 1, 257)` and a
`center=False` incremental variant that reproduces the offline centered grid
exactly: `n_fft` span, one sample of pre-emphasis history, `n_fft // 2 + 1` of
prefill.

## The feature primitives

`oasr/functionals/feature.py` exposes the kernels the recipes are composed from.

### `stft_frame` — the general framing stage

Waveform → optionally DC-removed, pre-emphasised, windowed, zero-padded frames.
`hop_length`, `center_offset`, `win_offset`, `signal_length`, `pad_mode` and the
pre-emphasis boundary are **parameters**, so one launcher covers:

| Grid | `center_offset` |
|---|---|
| Centered NeMo / Whisper | `n_fft / 2` (constant / reflect padding respectively) |
| Kaldi `snip_edges` | `0` |
| A streaming buffer whose head is pre-emphasis history | negative |

`remove_dc_offset=True` selects the one-block-per-frame reduction used by
Kaldi and makes pre-emphasis frame-local; `preemph_replicate=True` gives it
Kaldi's replicate boundary.

### `mel_log` — an additive guard alongside the floor

Kaldi is `log(max(m, FLT_EPSILON))`; NeMo is `log(m + 2**-24)`. One knob would
move the value of every silent bin — which *is* the encoder's input scale — so
both are exposed.

It also takes optional per-row `frame_lengths` masking, which has to happen
**after** the log, because `log(0 + 2**-24)` is a large negative constant, not
zero.

### Others

`dct_lifter` (MFCC), `whisper_logmel`, `lfr_gather`, and `rfft` / `rfft_power`
(`oasr/functionals/fft.py`).

`fbank_preprocess` is the same per-frame work as `stft_frame` for a caller that
*already has frames* — it takes `(..., frame_length)` rather than a waveform.
It is not on the request path: producing frames means `unfold` plus a
`(B, N, frame_length)` copy of the waveform at 2.5× its size, which is exactly
what `stft_frame` exists to avoid. It stays as a primitive, with its own tests
and benchmark routine.

## Extraction entry points

| API | Use |
|---|---|
| `fbank_batch` / `mfcc_batch` / `extract_features_batch` | Offline batch over padded `(B, T)` or a list of waveforms |
| `BatchedStreamingFeatureExtractor` | `B` parallel chunked streams — `process_chunk` / `flush` / `reset` |

Both rows are for use outside the engine. They run the per-utterance backends of
`backends.py`, so they serve `fbank` and `mfcc` only, without LFR stacking.

`InputProcessor` and `GraphedFeatureExtraction` each resolve **one** extractor at
construction, so an unregistered `feature_type` fails at engine build rather than
on the first request. `FeatureConfig.__post_init__` validates `feature_type`
against the registry. The graph cache is built only with
`use_feature_cuda_graphs`, which is off by default, and only for a Kaldi config
the fused path serves.

## Adding a frontend

1. Write the batch function:
   `(padded_waveforms (B, T), lengths (B,), FeatureConfig) → (features (B, T', F) fp32, feat_lengths (B,))`.
   LFR stacking is **not** part of it.
2. `register_extractor(ExtractorSpec(kind="my_kind", fn=..., ...))`, setting
   `framing`, `window_seconds_attr` and `frame_counter` deliberately — see above.
   From a script, `import oasr.features.extractors` before the call: the built-in
   frontends load only into an empty registry, so one registered ahead of them
   hides them all, `fbank` included. A plugin on the `oasr.features` entry-point
   group loads after them and needs no such import.
3. Emit `FeatureSpec(kind=...)` from the checkpoint converter so the engine
   materializes the matching `FeatureConfig` automatically. A kind of your own
   also needs `config_from_spec` on its `ExtractorSpec`: without it engine
   construction raises `ValueError`, unless the caller passed a `feature_config`.
   `spec_mismatches` lists where such an explicit config disagrees with the spec;
   unset, only the frontend and the sample rate are compared.

## Environment

`OASR_FEATURE_BACKEND=torch` forces the torch path of every built-in recipe and
of LFR stacking — the CPU path, the fp32 parity oracle, and the rollback / A/B
switch.
