# Checkpoints — formats, conversion, and the native bundle

How OASR loads models: `oasr.from_pretrained(id_or_path)` accepts a local
checkpoint directory, a name from the [catalogue](#the-catalogue) or a
HuggingFace Hub repo id (downloaded via `snapshot_download`) and resolves it to
a registered model
architecture plus a **complete bundle** — weights, model config, tokenizer
spec, feature spec, and decoding defaults all travel together, so the engine
applies no default of its own that fights the checkpoint. A `units.txt` or
`words.txt` it finds in the directory is read only when the bundle has no
tokenizer spec.

```python
import torch
import oasr
model, config = oasr.from_pretrained("/path/to/ckpt_dir")

# Engine path (what ASREngine uses) — also returns the specs + LoadReport:
from oasr.models import load_pretrained
loaded = load_pretrained("/path/to/ckpt_dir", device="cuda", dtype=torch.bfloat16)
loaded.model, loaded.config, loaded.tokenizer_spec, loaded.feature_spec
```

## The catalogue

`oasr models --available` lists the checkpoints OASR is tested with
(`oasr/models/catalog.py`). An entry has a short name, the Hub repository, the
**commit it was tested at**, the **files the converter reads**, the decode
methods and modes it serves, and the licence its publisher states.

```bash
oasr models --available              # the list; --json for a machine
oasr pull whisper-large-v3-turbo     # those files, at that commit; prints the directory
oasr pull whisper-tiny --to ./models/whisper-tiny
oasr-server --ckpt-dir whisper-large-v3-turbo      # pulls on the way, if it has to
```

<!-- generated:models -->
| Name | Model | Modes | Languages | Download | Licence (as its publisher states) |
|---|---|---|---|---|---|
| `whisper-tiny` | Whisper (attention encoder-decoder)<br>[`openai/whisper-tiny`](https://huggingface.co/openai/whisper-tiny) at `169d4a4341b3` | offline | multilingual (99); translates to English | 148 MiB | apache-2.0 |
| `whisper-large-v3` | Whisper (attention encoder-decoder)<br>[`openai/whisper-large-v3`](https://huggingface.co/openai/whisper-large-v3) at `06f233fe06e7` | offline | multilingual (100); translates to English | 2.9 GiB | apache-2.0 |
| `whisper-large-v3-turbo` | Whisper (attention encoder-decoder)<br>[`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) at `41f01f3fe87f` | offline | multilingual (100); does not translate | 1.5 GiB | mit |
| `distil-large-v3` | Whisper (attention encoder-decoder)<br>[`distil-whisper/distil-large-v3`](https://huggingface.co/distil-whisper/distil-large-v3) at `8d451f7dd78e` | offline | English | 1.4 GiB | mit |
| `zipformer-ctc-librispeech` | Zipformer (CTC)<br>[`Zengwei/icefall-asr-librispeech-zipformer-large-cr-ctc-20241018`](https://huggingface.co/Zengwei/icefall-asr-librispeech-zipformer-large-cr-ctc-20241018) at `cfde898d2a0f` | offline | English | 562 MiB | not stated |
| `zipformer-transducer-librispeech` | Zipformer (transducer)<br>[`Zengwei/icefall-asr-librispeech-zipformer-2023-05-15`](https://huggingface.co/Zengwei/icefall-asr-librispeech-zipformer-2023-05-15) at `d8bdbc60b27c` | offline | English | 251 MiB | not stated |
| `zipformer-transducer-librispeech-streaming` | Zipformer (transducer, causal)<br>[`Zengwei/icefall-asr-librispeech-streaming-zipformer-2023-05-17`](https://huggingface.co/Zengwei/icefall-asr-librispeech-streaming-zipformer-2023-05-17) at `37cb5606808f` | streaming, offline | English | 255 MiB | apache-2.0 |
| `paraformer-zh` | Paraformer (non-autoregressive CIF)<br>[`funasr/paraformer-zh`](https://huggingface.co/funasr/paraformer-zh) at `d7811ee3ac58` | offline | Mandarin, with English words | 848 MiB | apache-2.0 |
| `nemotron-asr-streaming-0.6b` | Nemotron ASR (FastConformer transducer)<br>[`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) at `1c8deaecc64b` | streaming, offline | multilingual; `language` selects the prompt | 2.4 GiB | other (openmdw-1.1, see the model card) |
| `qwen2-audio-7b-instruct` | Qwen2-Audio (speech LLM)<br>[`Qwen/Qwen2-Audio-7B-Instruct`](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct) at `0a095220c30b` | offline | multilingual; `prompt` is the instruction | 15.6 GiB | apache-2.0 |
<!-- /generated:models -->

A name is what `--ckpt-dir`, `from_pretrained`, `oasr-convert` and
`oasr quantize` all take. A repository id that is in the catalogue gets the
same pin and the same file list, so `--ckpt-dir nvidia/nemotron-3.5-asr-streaming-0.6b`
leaves out that repository's 2.3 GiB `.nemo` archive, which nothing here reads.
`oasr pull --revision` and `--all-files` (and `revision=` / `allow_patterns=` in
Python) override either.
An entry also carries the architecture a directory cannot state for itself, so
the icefall transducer releases load by name with nothing else said. The same
files given as a local path need it [named](#resolution-precedence).

Any other repository id is downloaded whole, at its default branch.

Where a checkpoint is looked for, in order:

1. A **directory that exists** is used as it is.
2. A **catalogue name**, or a repository id the catalogue lists.
3. Anything else that *could* be a repository id (`name`, `owner/name`).

A string that is none of these is **refused without asking the Hub**:
`./models/whispr`, `/srv/x`, `a/b/c`, `final.pt`, and `models/whispr` when a
`models` directory sits right there. Sent as a repository id, it would name a
directory on your machine to a third party and come back as "repository not
found".

The licence column is what the publisher's repository says, verbatim, or "not
stated". It is there so a converted bundle can say where it came from; it is
not legal advice, and a repository that states no licence grants none here.

Adding an entry means running it. `tests/models/test_catalog.py` loads every
entry whose checkpoint is present the way the catalogue says to (but the 7B
speech LLM, which has a suite of its own), and holds the catalogue's pins equal
to the ones CI downloads by (`ci/modal_assets.py`).

## Resolution precedence

1. **Native format** — the directory contains `oasr_config.json` → loaded
   directly (safetensors, no conversion, no third-party deps). An
   `architecture=` that names another architecture raises.
2. **Explicit override** — `from_pretrained(dir, architecture="transducer")`
   picks that converter, no sniffing.  Required for icefall
   pruned-transducer dirs (they sniff as `zipformer`, and hybrid checkpoints
   carry both branches).  `EngineConfig` has the same field, and `oasr-convert`
   and `oasr quantize` take `--architecture`.  `oasr-server` has no such flag: put
   `{"architecture": "transducer"}` in a JSON file and pass it as
   `--engine-config`, or convert the directory first, since a native checkpoint
   states its own.
3. **Converter detection** — every registered `CheckpointConverter.detect()`
   inspects the directory for its own format markers, and the claims are
   **ranked** by `detect_specificity`:

   | Level | Meaning | Declared by |
   |---|---|---|
   | `DETECT_KEYED_VALUE` (30) | a named config file whose field names the architecture (`config.json: model_type == "whisper"`, `config.yaml: model: Paraformer`) | `whisper`, `speech_llm`, `paraformer`, `nemotron` |
   | `DETECT_NAMED_CONFIG` (20) | a framework-specific config file exists (WeNet's `train.yaml`) — identifies the framework, not the architecture | `conformer` |
   | `DETECT_ASSET_LAYOUT` (10) | filename / asset conventions only (`exp/` layout, `epoch-*.pt`, `tokens.txt` beside the weights) — the default for a converter that declares nothing | `zipformer`, `transducer` |

   The highest-specificity claim wins; a **tie** at the top raises, listing the
   candidates (pass `architecture=`).  **Zero** claims raises too: a guessed
   architecture would fail deep inside weight loading with a shape error, so it is
   refused where the information is actually missing.

   Ranking exists so each `detect()` can state **only positive markers**. Several
   formats share filenames — a FunASR dir carries a `model.pt`, which satisfies
   icefall's asset rule — and a `return False` guard *inside
   `IcefallConverter.detect`* naming FunASR's markers would put one format's
   knowledge in another's converter, so a new format would mean editing an
   unrelated file. **When adding a converter, declare `detect_specificity` and
   never add a negative guard for another format.**

## Converter contract

A `CheckpointConverter` (registered together with its model via
`register_model(name, model_cls=..., config_cls=..., converter=...)`) implements
`detect` / `build_config` / `build_aux` / `load_state_dict`, and `convert()`
returns a `ConvertedCheckpoint` bundle:

| Field | Meaning |
|---|---|
| `architecture` | model registry key |
| `model_config` | `BaseModelConfig` subclass (shape/topology) |
| `aux` | side objects (e.g. CMVN stats) |
| `state_dict` | source-format weights (name mapping happens in `Model.load_weights`) |
| `tokenizer` | `TokenizerSpec` — kind + asset files + options (see `docs/tokenizers.md`) |
| `features` | `FeatureSpec` — feature kind, sample rate, mels, LFR, window, normalize, `audio_scale` |
| `decoding` | `DecodingDefaults` — default decode family, blank/unk/sos/eos ids |
| `source_format` | which reader made the bundle (`"wenet"`, `"icefall"`, `"native"`, …) |
| `quantization` | `QuantizationSpec` of a quantized native bundle, else `None` |
| `provenance` | a native bundle's `provenance` section, else `None` |

`convert()` is optional. A converter without it goes through an adapter that takes
a `units.txt` / `words.txt` as the tokenizer, leaves the decoding ids at their
defaults and emits no feature spec, so the engine's own `FeatureConfig` serves.

### Weight-load accounting

`Model.load_weights` returns a `LoadReport{mapped, dropped, missing}`.  The
registry accounts for drops per the converter's declaration:
`expected_unused_prefixes` are silently fine (e.g. icefall's pruned-RNNT
`simple_am_proj` / `simple_lm_proj` training heads), while
`capability_drop_hints` produce a **named warning** describing the capability
being lost (e.g. dropping a U2++ `decoder.*` branch would lose
`ctc_aed_rescoring`).  A drop under `required_prefixes` **fails the load** with the
converter's reason, because the model would compute something else without it
(WeNet's `encoder.global_cmvn.*`).  Any other drop is a warning that lists the
first few names.  Silent weight drops are a bug by policy.

A model tensor the checkpoint does not fill (`missing`, beyond the computed
buffers a model declares) **fails the load**: the model would otherwise run with
it at its initial value and serve garbage, as an icefall transducer sniffed as
Zipformer-CTC would with a random CTC head.  The error carries whichever drop
hints fired, which usually say what the directory really is — for the transducer,
to load it with `architecture='transducer'`.  (The hint also spells that
`--architecture transducer`, a flag `oasr-server` does not have: see
[above](#resolution-precedence).)  Every real checkpoint of every architecture
fills its model exactly.

## Built-in converters

| Ecosystem | Detect marker | Architecture | Notes |
|---|---|---|---|
| WeNet | `train.yaml` | `conformer` | U2/U2++ dirs with a `(bi)transformer` decoder keep the AED branch → `capabilities={"ctc","ctc_aed_rescoring"}`; an encoder, model class or `encoder_conf` value the Conformer does not implement is refused (see [models](models.md#conformer-wenet-u2u2)) |
| icefall | any one of `tokens.txt`, `bpe.model`, `epoch-*.pt`, `pretrained.pt`, `model.pt`, `checkpoint.pt`, `cpu_jit.pt` | `zipformer` (CTC) | config shape-inferred from the checkpoint; weights from `checkpoint_name` if present, else `pretrained.pt` / `model.pt` / `checkpoint.pt` / `cpu_jit.pt`, else the highest-numbered `epoch-<N>.pt`, else a lone `*.pt` (several other `.pt` files are refused, not resolved by name order); in the directory or its `exp/` |
| icefall pruned-transducer | **not auto-detected** — `architecture="transducer"` | `transducer` | a Zipformer encoder, its config shape-inferred; predictor and joiner dims from `decoder.*`/`joiner.*` |
| HF Whisper | `config.json: model_type=whisper` | `whisper` | emits `whisper` tokenizer + `whisper_logmel` features (`audio_scale=1.0`) |
| HF Qwen2-Audio | `config.json: model_type=qwen2_audio` | `speech_llm` | fills omitted `text_config` fields from Qwen2 defaults; sharded safetensors |
| FunASR Paraformer | `config.yaml: model: Paraformer` | `paraformer` | parses `am.mvn` CMVN into synthetic state-dict buffers; `funasr_char` tokenizer; LFR 7/6 features |
| HF Nemotron ASR | `config.json: model_type=nemotron3_5_asr` | `nemotron` | reads the frontend geometry out of `processor_config.json` rather than guessing it; `huggingface` tokenizer with the blank id (which sits *past* the vocabulary) named as a special; `nemotron_logmel` features (`audio_scale=1.0`, `preemphasis=0.97`) |

## Native format

`oasr-convert <src> <dst>` (also `python -m oasr.checkpoints.convert`)
materializes any supported directory as a round-trippable native bundle:

`<src>` is a directory, a catalogue name or a repository id, as above.

```
dst/
├── oasr_config.json      # format_version 1: architecture + model config + aux +
│                         # tokenizer/feature/decoding specs (2: + quantization),
│                         # and where it came from (provenance)
├── model.safetensors     # post-load_weights state dict — loads via strict
│                         # load_state_dict, no name mapping
└── tokenizer/            # tokenizer assets copied verbatim
```

Properties worth knowing:

- Loads need **no third-party ecosystem installed** (no wenet / icefall /
  transformers / funasr on the serving host) and mmap via safetensors.
- Model-declared computed buffers (e.g. Conformer's `pos_enc.pe`) are listed
  in `_computed_buffer_suffixes` and skipped at save; they rebuild at load.
- The model's own state-dict `_metadata` is stamped at load so version-gated
  `_load_from_state_dict` remaps don't re-fire on native round-trips.
- A **quantized** bundle (`oasr quantize`) is `format_version: 2` and carries a
  `quantization` section — which layers are quantized, by which scheme, and what
  produced it — with int8 or fp8 `weight` and fp32 `weight_scale` tensors, plus
  `smooth_inv` and `input_scale` where the scheme has them.  A
  full-precision export stays version 1; readers accept both.  The load sequence
  that keeps quantized tensors out of fp slots is
  `oasr.models.registry.materialize_model` ([quantization.md](quantization.md)).
- `oasr_config.json` carries a **`provenance`** section: the OASR version that
  wrote the bundle and its `source` — the repository, commit and stated licence
  for a catalogue entry, the repository and commit (`license` is `null`) for any
  other Hub repository or cache snapshot, or the source directory's *name* (never
  its path) for one of your own. A bundle converted or quantized again keeps its
  first source. A bundle written before the section existed has none; nothing
  requires it to load.

  ```json
  "provenance": {
    "oasr_version": "0.1.0",
    "source": {"name": "whisper-tiny", "repo": "openai/whisper-tiny",
               "revision": "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
               "license": "apache-2.0"}
  }
  ```
- Bundles load host-side (`map_location="cpu"`) and the engine casts dtype
  **before** the device move — a GPU-mapped bundle would hold a full second
  weight copy resident while the model moves over (an 8.4 B-param checkpoint
  cannot load on a 32 GB card otherwise).
