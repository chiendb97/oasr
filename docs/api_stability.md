# API stability

What you can build on, what may still move, and how something stable is taken
away. OASR is before 1.0, so "stable" does not yet mean "forever": it means a
change is announced, and never silent.

## The three tiers

| Tier | What is in it | What it promises |
|---|---|---|
| **Stable** | The names below, the HTTP and gRPC APIs, and the server's flags | Removed or changed incompatibly only through a deprecation: it keeps working, and warns, for two minor releases first |
| **Provisional** | The extension points: the registries (`register_model`, `DecodeStrategy`, `StreamingEncoderBackend`, `BatchingPolicy`, `CheckpointConverter`, `Tokenizer`, `ExtractorSpec`, `SpeechDetector`, `QuantMethod`), `oasr.layers`, the native checkpoint format's Python writers | Meant to be built on. May change in a minor release, with an entry in the changelog and in [Upgrading](upgrading.md) |
| **Internal** | Everything else: `oasr.functionals` and the kernel functions `oasr` re-exports (`oasr.gemm`, `oasr.conv1d`, ...), `oasr.jit`, `oasr.kernels`, `oasr.cache`, `oasr.utils`, `oasr._C`, `oasr._core`, and any name that starts with an underscore | Nothing. It changes whenever the engine needs it to |

The kernels are internal on purpose. They are what OASR is fastest at changing,
and a signature held still for outside callers would be a kernel that cannot be
fused with its neighbour.

## The stable Python names

```python
from oasr import ASREngine, EngineConfig, DecodingOptions, RequestOutput
from oasr import EngineDeadError, from_pretrained
from oasr.client import OASRClient, AsyncOASRClient
from oasr.client import Transcription, TranscriptEvent, OASRClientError
```

`from oasr.engine import ASREngine, EngineConfig` is the same two classes and
stays.

- **`ASREngine`**: its constructor, `transcribe`, `transcribe_offline`,
  `transcribe_outputs`, the step loop (`add_request`, `add_streaming_request`,
  `feed_chunk`, `step`, `run`, `abort_request`), `health_check`, `shutdown`, and
  the properties `sample_rate`, `service_mode`, `decode_method`, `capabilities`,
  `request_options`, `word_timing_modes`, `quantization`, `num_running`,
  `num_waiting` and `dead_reason`. Its other public methods are what the server
  and the tuner call, and move with them.
- **`EngineConfig`, `DecodingOptions`, `RequestOutput`, `Transcription`,
  `TranscriptEvent`**: their fields. A field keeps its name and stays optional
  if it was. Its *default* is not part of the promise: a default that changes
  is listed in the changelog.
- **The clients and `from_pretrained`**: their public methods and parameters.

The list lives in `oasr/_api.py` (`STABLE`), and `ci/public-api.json` records
every name, member, field and parameter in it.

## The stable wire and command-line surface

- **HTTP**: the routes in `GET /openapi.json`. The two upload routes follow
  OpenAI's audio API and change when it does.
- **gRPC**: `oasr.speech.v1`. Fields are added, never renumbered or reused.
- **`oasr-server`**: its flags and the environment variable each one is read
  from. A flag that goes is first accepted, ignored and said to be so in the log.
- **Metrics**: the names and labels in [Serving](serving.md#metrics-get-metrics).
  A dashboard is code that depends on them.

The [variables](environment.md) that switch a kernel or an engine path are not
flags and are not stable: they exist to attribute a regression, and each
rollback switch names the release it goes in.

## How something stable is removed

1. **It is deprecated.** It keeps working. Using it raises a
   `DeprecationWarning` (and, in a server, logs a warning) that names the
   release it goes in and what to use instead. The deprecation is recorded in
   `oasr/_api.py` and listed in [Upgrading](upgrading.md).
2. **It stays for two minor releases.** Deprecated in 0.3, it is still there in
   0.4 and may go in 0.5.
3. **It is removed**, and the changelog says so.

The waiting period is enforced from 0.3.0. For 0.1 and 0.2 the tiers are
announced and the first step still applies, but the removal may follow in the
next release.

### Deprecated now

| Name | Since | Goes in | Instead |
|---|---|---|---|
| `EngineConfig.long_form_overlap_seconds` (`--long-form-overlap-seconds`) | 0.1.0 | 0.3.0 | Nothing; it is ignored. Long-form windows are cut in pauses and share no audio |

## For contributors: the check

`tests/engine/test_public_api.py` compares the stable tier in the code with
`ci/public-api.json`. Any difference fails, so a stable name cannot change by
accident.

```bash
python scripts/public_api.py              # the record is current
python scripts/public_api.py --update     # record a change that is meant
```

- **An addition** (a new method, an optional parameter, a field with a default)
  only has to be recorded.
- **A break** (a name, member, field or parameter that is gone, moved or newly
  required) is refused by `--update` unless a `Deprecation` in `oasr/_api.py`
  covers it and its release has come.
- **A pull request** is also compared with the record of the branch it merges
  into (`--base`), so editing the record by hand does not pass a break.

To add a name to the stable tier, list it in `STABLE` and run `--update`. That
is a promise: prefer leaving a name provisional until someone outside the
project has used it.
