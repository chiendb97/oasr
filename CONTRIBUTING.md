# Contributing to OASR

Thanks for your interest in OASR. Bug reports, model requests, documentation
fixes, kernels and new architectures are all welcome. Everyone taking part is
expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

This page is the short version. The complete rules (the nine extension axes,
the kernel layering, and the traps that have already cost the project a
release) are in [`AGENTS.md`](AGENTS.md). It is written for human contributors
and coding agents alike, and it is worth reading before a non-trivial change.

## Ways to contribute

- **Report a bug.** Use the
  [bug report form](https://github.com/chiendb97/oasr/issues/new?template=bug_report.yml).
  The GPU, the checkpoint and the service mode matter most, so the form asks
  for them.
- **Request a model.** OASR serves checkpoints from WeNet, icefall/k2, FunASR
  and Hugging Face. If one you need does not load, open a
  [model request](https://github.com/chiendb97/oasr/issues/new?template=model_request.yml).
- **Pick up an issue.** Issues labelled
  [`good first issue`](https://github.com/chiendb97/oasr/labels/good%20first%20issue)
  and [`help wanted`](https://github.com/chiendb97/oasr/labels/help%20wanted)
  are scoped for outside contributors, where there are some. Where there are
  none, [what needs no GPU](#contributing-without-a-gpu) is always open.
- **Improve the docs.** [`docs/`](docs/README.md) holds stable technical
  documentation, and a fix there needs no GPU to validate.
- **Add a model to the catalogue.** A checkpoint that already loads becomes a
  tested one with an entry in `oasr/models/catalog.py`
  ([docs/checkpoints.md](docs/checkpoints.md#the-catalogue)).

For a substantial change, such as a new architecture, decode family or kernel
family, please open an issue first so the design can be agreed before you
write the code.

## Development setup

```bash
git clone https://github.com/chiendb97/oasr.git && cd oasr
git submodule update --init          # provides 3rdparty/cutlass
pip install "torch>=2.12,<2.13"      # first: the _C extension is built against it
pip install -e ".[all]"              # CUDA kernels JIT-compile on first call
pip install -r requirements-dev.txt  # the pinned lint/test versions CI uses
pre-commit install                   # optional: the fast half of the lint workflow

cp .env.example .env                 # then edit the checkpoint and audio paths
set -a; source .env; set +a          # every test and benchmark command assumes this
```

Requirements: a CUDA 13 toolkit, an NVIDIA GPU of compute capability 7.5 or
newer on a driver that supports CUDA 13 (R580 or newer), Python 3.10 to 3.13,
PyTorch 2.12, CMake ≥ 3.18, a Rust toolchain and `protobuf-compiler`.

## Contributing without a GPU

Much of OASR can be changed and checked on a laptop. Everything below is what
the pull-request checks run, on GitHub-hosted machines with no GPU:

```bash
# Python: no build step, CPU-only PyTorch
pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.12.*" torchaudio torchcodec
pip install numpy "apache-tvm-ffi>=0.1.0" "jinja2>=3.0" "PyYAML>=5.4" safetensors \
    huggingface_hub sentencepiece tokenizers transformers soundfile \
    "httpx>=0.27.0" "websockets>=12.0" "soxr>=0.3"
pip install -r requirements-dev.txt

black --check oasr/ tests/ benchmarks/ scripts/ ci/
isort --check-only oasr/ tests/ benchmarks/ scripts/ ci/
ruff check oasr/ tests/ benchmarks/ scripts/ ci/
python scripts/mypy_ratchet.py
PYTHONPATH=. python -m pytest tests/ -m "not slow and not concurrent" -q

# The checks that keep the repository consistent with itself
python scripts/check_release_metadata.py   # versions, CUDA architectures, classifiers
python scripts/check_doc_commands.py       # every command in the docs names real flags
python scripts/gen_docs.py --check         # the generated tables in the docs are current
python ci/gpu_suites.py --check            # every test file belongs to a suite

# The Rust front-end: needs a Rust toolchain, protobuf-compiler, CMake and Python headers
cd rust && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test

# The documentation site
pip install -r requirements-docs.txt && mkdocs build --strict
```

`import oasr` works without the compiled extensions and without CUDA, which is
what lets the CPU suite run: the tests that need a GPU or a checkpoint skip,
and the summary says how many.

What this covers well: the HTTP, WebSocket and gRPC front-ends (Rust, with a
stand-in engine), audio decoding, the scheduler and the batching policies, the
executors' failure handling, tokenizers, checkpoint conversion logic, the model
catalogue, the command-line tools, the benchmark harnesses, and the
documentation.

What it cannot check: a kernel, a layer, a model's numerics, or anything whose
answer is a transcript. For those, open the pull request and say what you could
not run; a maintainer runs the GPU suites on your branch before merging.

## Making a change

1. Branch from `main` as `<type>/<topic>`, where the type is `feat/`, `fix/`,
   `perf/`, `refactor/`, `chore/` or `docs/`.
2. **Extend through a registry, not the engine core.** Model architectures,
   checkpoint formats, decode families, streaming runtimes, batching policies,
   tokenizers, feature frontends, speech detectors and quantization schemes are
   each added by subclassing a base class and registering it. Each one has a
   cookbook entry in [`docs/architecture.md`](docs/architecture.md).
3. **Build models from `oasr.layers`**, never from bare `nn.Linear`,
   `nn.LayerNorm`, `nn.Embedding` or `nn.Conv*`.
   `tests/models/test_layer_waist.py` enforces this.
4. **Add tests** next to the module they cover, under
   `tests/{kernels,models,decoders,features,engine,accuracy}/`. A new
   architecture also needs a tiny config in `tests/models/test_layer_waist.py`,
   and its checkpoint declared in `tests/assets.py` and `.env.example`.

## Before you open a pull request

```bash
set -a; source .env; set +a
black oasr/ tests/ benchmarks/ scripts/ ci/ && isort oasr/ tests/ benchmarks/ scripts/ ci/
ruff check oasr/ tests/ benchmarks/ scripts/ ci/
python scripts/mypy_ratchet.py
python ci/gpu_suites.py --check
pytest tests/ -m "not slow"
cd rust && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test
```

- **Read the `external assets:` table** that pytest prints at the end. Without
  the checkpoints, the real-checkpoint tests *skip* and the run still exits 0.
  If the asset covering your change says `MISSING`, your change has not been
  tested. `--strict-assets` turns a missing asset into a failure.
- **Run cargo from `rust/`, and never with `--workspace`.** Two crates enable
  mutually exclusive pyo3 features. See
  [AGENTS.md § Rust workspace](AGENTS.md#rust-workspace).
- **Test a kernel change in a served dtype** (fp16/bf16 on CUDA). fp32 and CPU
  route to the torch reference, so they never reach the kernel.
- **Keep benchmark numbers out of `README.md`, `AGENTS.md` and `docs/`.**
  Those pages describe what stays true across releases. Put measurements in the
  pull request description.

Pull requests run lint and CPU tests on GitHub-hosted runners. The GPU suites
run on self-hosted and Modal runners that a maintainer triggers, so a
maintainer will run them on your branch before merging.

## Pull request guidelines

- Keep one concern per pull request, and keep it small: under about 500 changed
  lines is reviewable; past about 1,500 non-test lines, open with a short
  design note and split what can be split.
- Describe *what* changed and *why*, and say how you validated it (which GPU,
  which checkpoints, and what the asset table said). A change to a kernel, a
  layer, a model or the engine carries the link to its GPU run.
- Update the relevant page in `docs/` when you change behaviour that a user or
  an extender relies on, and add a line to `CHANGELOG.md` when a user would
  notice.
- A pull request that is not urgent stays open for a day before it merges.

## Sign your work

Commits carry a `Signed-off-by` line, which `git commit -s` adds:

```
Signed-off-by: Your Name <you@example.com>
```

It certifies the [Developer Certificate of Origin](https://developercertificate.org/):
that you wrote the change or otherwise have the right to submit it under the
project's license. No contributor agreement is signed.

## AI assistance

Using an AI assistant to write or review a change is fine. Submitting what it
wrote without owning it is not. For any pull request, with or without
assistance:

- **A person has read every changed line** and can explain it.
- **A person has validated the behaviour**, end to end, on real inputs: run the
  tests with the assets present, read the asset table, and for a kernel, layer
  or model change, run it on a GPU. Generated tests that pass are not evidence
  that the change is right.
- **The pull request says assistance was used**, and for what. This is not a
  mark against it; it tells the reviewer where to look harder.

A pull request opened by an unattended agent, with no person answerable for it,
is closed. The sign-off above is made by a person, about the whole change.

## Reporting a security issue

Please do not open a public issue for a vulnerability. Follow
[`SECURITY.md`](SECURITY.md).

## License

OASR is licensed under the [Apache License 2.0](LICENSE). By contributing, you
agree that your contributions are licensed under the same terms.
