# A plugin package for OASR

OASR is extended by registration: a decode family, a tokenizer, a feature
frontend and the rest are each a subclass or a spec registered under a name.
A package of your own does that without a change to OASR. This directory is
one, small enough to copy.

```bash
pip install -e examples/plugin
python -c "from oasr.tokenizers import list_tokenizers; print(list_tokenizers())"
# [..., 'demo_tokenizer', ...]
```

`pyproject.toml` names one module per extension axis in that axis's
entry-point group. OASR imports a module the first time its axis is used, and
the import makes the registration. Keep the modules you need, delete the
others and their tables, and rename the package.

| Module | Registers | Selected by |
|---|---|---|
| `decode.py` | a decode family | `EngineConfig(decode_method=...)`, for a model whose `capabilities` name it |
| `streaming.py` | a streaming runtime | an encoder's `streaming_kind` |
| `batching.py` | a batching policy | `EngineConfig(schedule_policy=...)` |
| `tokenizer.py` | a tokenizer | a checkpoint's `TokenizerSpec.kind` |
| `features.py` | a feature frontend | a checkpoint's `FeatureSpec.kind` |
| `quantization.py` | a calibration algorithm | a quantization recipe |

A model architecture (`oasr.models`) and a speech detector (`oasr.vad`)
register the same way; they are not in the template because each needs
weights to be worth showing. `docs/architecture.md` has the recipe for every
axis.

The classes here are placeholders: they register, and do nothing more.
`tests/engine/test_plugins.py` checks that each one is found by its registry
in a process that has this package installed. The extension points are
provisional API (`docs/api_stability.md`): they can change in a minor release.
