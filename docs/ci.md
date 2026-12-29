# CI and Testing

Ten workflows under `.github/workflows/`, plus a pre-commit config that mirrors
the fast half of them locally. Every action they use is pinned to a commit, with
its tag in a comment; `.github/dependabot.yml` proposes the next one each week,
along with updates to the Rust lock file and the pinned Python tools, and newer
base images for `docker/` each month.

| Workflow | Runner | Trigger | Gates |
|---|---|---|---|
| `lint.yml` | GitHub-hosted | push to `main`, every PR; manual | black, isort, ruff, the mypy ratchet, the GPU suite split, the release-metadata check, the generated blocks and the commands in the docs, the sdist built from a clean clone, `cargo fmt`, `cargo clippy -D warnings`, `cargo test`, `cargo deny check licenses`, a current `THIRD_PARTY_LICENSES.md` and the Helm chart |
| `build.yml` | GitHub-hosted (manylinux container) | PRs touching the packaging files (`setup.py`, `pyproject.toml`, `CMakeLists.txt`, `MANIFEST.in`, the `_C` sources, `rust/`, `ci/wheels/`); weekly; manual | the release build for one Python: the sdist, a cp312 wheel built from it by `ci/wheels/build.sh`, `ci/wheels/check_wheel.py` (static and in a clean install). Nothing is published |
| `test-cpu.yml` | GitHub-hosted | push to `main`, every PR; manual | `pytest tests/` on Python 3.10 + 3.12 with no GPU, behind a `--min-passed` coverage floor; on a PR, the stable Python API against the base branch's record |
| `aot.yml` | GitHub-hosted, in the CUDA devel image | PRs and pushes touching `csrc/`, `include/`, `oasr/jit/`, `oasr/aot.py`, `oasr/compilation_context.py`, `oasr/tune/prebuild.py` or `.gitmodules`; manual | each portable kernel module compiles for five architectures at once, through `python -m oasr.aot`, and the provider it writes lists what was asked |
| `test-gpu.yml` | self-hosted `oasr-gpu` | manual (the nightly schedule is off while no runner is registered) | the full suite **with `--strict-assets`**, split per family and once more in one process, plus the `slow` and `concurrent` markers |
| `test-gpu-modal.yml` | GitHub-hosted → Modal GPU | manual only | the same per-family split, on one rented sm_120 accelerator, or with `gpus=all` on one per architecture (sm_80 / 89 / 90 / 100 / 120) |
| `docs.yml` | GitHub-hosted | PRs and pushes touching `docs/`, `mkdocs.yml`, `requirements-docs.txt` or the hook; manual | `mkdocs build --strict` (broken links and anchors, pages missing from the nav); deploys the site to GitHub Pages from `main` |
| `release.yml` | GitHub-hosted | a `v*` tag; manual (`testpypi` = a dev build to TestPyPI, `image` = the container image pushed as `sha-<commit>`) | the sdist, manylinux_2_28 wheels for CPython 3.10–3.13 built from it, `ci/wheels/check_wheel.py` (static and in a clean install), then TestPyPI, and PyPI after a reviewer approves; the container image, built once from the cp312 wheel, pushed by commit and tagged with the version after that approval; the GitHub Release (source tarball with CUTLASS, the PyPI files, `SHA256SUMS`, notes from the CHANGELOG), drafted, then published last — see [releasing.md](releasing.md) |
| `security.yml` | GitHub-hosted | weekly; manual; PRs touching `rust/Cargo.lock`, `rust/deny.toml` or `.gitleaksignore` | `cargo deny check advisories bans sources` and gitleaks over the whole history: the release workflow's `audit` job, on a schedule, because an advisory is published on its own date and not on a release's |
| `scorecard.yml` | GitHub-hosted | push to `main`; weekly; a branch-protection change | OpenSSF Scorecard. Results go to code scanning and to the public Scorecard API. Not a gate |

## Running the gates locally

```bash
pip install -r requirements-dev.txt

black --check oasr/ tests/ benchmarks/ scripts/ ci/
isort --check-only oasr/ tests/ benchmarks/ scripts/ ci/
ruff check oasr/ tests/ benchmarks/ scripts/ ci/
python ci/gpu_suites.py --check
python scripts/mypy_ratchet.py
python scripts/check_release_metadata.py
python scripts/gen_docs.py --check
python scripts/check_doc_commands.py
ci/check_chart.sh                              # helm and kubeconform on PATH

(cd rust && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test)
(cd rust && cargo clippy -p oasr-core --lib -- -D warnings)

# Licenses (cargo install --locked cargo-deny; cargo install --locked cargo-about --features cli)
(cd rust && cargo deny check licenses)
python scripts/third_party_licenses.py --check
```

`check_release_metadata.py` holds together the facts a release repeats: the
version (`oasr/__init__.py` is the source; `rust/Cargo.toml`, `CITATION.cff`,
`charts/oasr/Chart.yaml` and the `CHANGELOG.md` entry must match it), the default
CUDA architecture lists in `setup.py`, `CMakeLists.txt` and `oasr/jit/core.py`,
and the Python classifiers against `requires-python`. The licenses job fails on a
Rust crate whose license is not on `rust/deny.toml`'s reviewed allow-list, and on
a `THIRD_PARTY_LICENSES.md` that no longer matches `Cargo.lock`; cargo-about is
pinned there because its output is the file.

Or install the hooks and let them run on commit:

```bash
pip install pre-commit && pre-commit install
pre-commit run --all-files
```

Tool versions are **pinned** in `requirements-dev.txt` and
`.pre-commit-config.yaml`, and the two files must agree: black and ruff reformat
differently across releases, so an unpinned toolchain turns a green PR red on an
upstream release with no change to this repo.

A full local GPU run additionally needs the external assets exported:

```bash
set -a; source .env; set +a                      # the asset paths .env.example lists

pytest tests/ -m "not slow and not concurrent" -q -rs
```

**Read the asset table at the end before believing the count.**

## The asset gate

`pytest tests/` used to report a fully green suite while silently skipping every
real-checkpoint test. Several environment variables gated those suites, each read
ad hoc in its own module with its own default path, and pytest's summary does not
distinguish "passed" from "skipped because the checkpoint was not on this box".
That is how the `audio_scale` defect — which drops the leading token of every
transcript — shipped and survived a green suite.

Two mechanisms close it.

**Every gated input is declared once**, in `tests/assets.py`, together with the
marker file that proves it is really there. An HF snapshot present as dangling
LFS symlinks with no payload is not a usable checkpoint, and the probe says so.
`assets.require(...)` is the single skip site, so every skip is counted and every
reason string is uniform.

**Every run prints what it did not check.** Not behind a flag — always:

```
external assets:
  CKPT_DIR                 ok       /.../20210610_u2pp_conformer_exp_librispeech
  WAV_DIR                  ok       /.../wavs  [3 test(s) skipped: incomplete]
  WHISPER_CKPT             MISSING  /.../whisper-tiny  [18 test(s) skipped]
  ...
  -> 21 test(s) skipped for missing or incomplete assets. A green run does not
     cover them; use --strict-assets to make this fatal.
```

An asset can be present and still too small for a test: a `WAV_DIR` with fewer
clips than the test decodes, a release without the sub-path the test reads, an
audio file too short to chunk. That is the same gap as a missing asset, so it
goes through the same gate, is counted against the asset (`incomplete`) and
fails under `--strict-assets`.

`--strict-assets` makes it fatal, which is what the GPU workflows run. An asset a
runner genuinely cannot have is named one by one, so the gap sits in the workflow
file where it can be read rather than inside a skip nobody reads:

```bash
pytest tests/ --strict-assets --allow-missing-asset WENET_REF_DIR
```

An unknown name is a usage error, not a silent no-op.

`--min-passed N` guards the passed *count*. A CUDA guard added at the wrong
scope, or an import that quietly turns a module into skips, otherwise shrinks
coverage without turning anything red. Raise the floor to just under the observed
count after a green run; never lower it to make a red run pass.

### Skips nothing else counts, and tests that never end

The asset gate counts the tests a missing checkpoint skipped, and the GPU gate
is one reason (`CUDA not available`). Every other skip (an `importorskip`, a
`pytest.skip` for a variant that is not built) used to be invisible beside
them. The end of each run now lists them, by reason:

```
other skips: 7 test(s) skipped for a reason that is neither a missing asset nor a missing GPU
     4  could not import 'k2': No module named 'k2'
     3  this GPU has no kernel for the packed forward
```

`--max-other-skips N` turns that count into a failure, for a runner where the
number is known.

`--test-timeout SECONDS` (an hour by default, `$OASR_TEST_TIMEOUT`) bounds one
test. A test hung in a CUDA call cannot be interrupted from Python, so the
watchdog is `faulthandler`'s: it writes every thread's stack, which names the
test and the call it is stuck in, and ends the process. The run fails with
evidence instead of at the runner's limit with none.

### Damaged audio

`rust/crates/oasr-asr/tests/robustness.rs` damages each container fixture in 150
or 300 deterministic ways (cut short, bytes changed, a piece repeated or
removed) and requires each to be refused or decoded: no panic, no fault, no
sample that is not a number, no more audio than the cap. It runs in
`cargo test`. `rust/fuzz/` holds coverage-guided targets for the same entry
points (`cargo +nightly fuzz run decode_container ...`), which find what sits
behind a checksum or a length field; they are run by hand, not in CI.

### Adding a gated input

Add an `Asset` to `tests/assets.py`, its path to `.env.example`, and its source to
`ci/modal_assets.py` (`SOURCES`, or `NO_PUBLIC_SOURCE` with the reason): a strict
Modal run fails on an asset it has neither fetched nor allow-listed. Then, in the
test:

```python
@pytest.mark.requires_assets("MY_CKPT")      # class or function
```

or, inside a fixture or body:

```python
path = assets.require("MY_CKPT")
wavs = assets.require_wavs(4)                # also gates on the file count
assets.require_contents("MY_CKPT", (Path(path) / "exp").is_dir(), "no exp/ subdir")
```

The `tests/helpers/audio.py` readers (`waveforms(wav_dir, n)`, `speech_corpus`)
gate their own count the same way.

**Never read the environment variable directly**, and never `pytest.skip` on what
an asset holds. Both are exactly the pattern that produced the trap: the
variable is unset when the asset resolves through `$OASR_ASSET_ROOT`, and a
bare skip is not counted and stays green under `--strict-assets`. Taking `[:n]`
of a listing without the count gate is the quiet version, because the test then
runs on however many files there are. A skip that splits *valid* assets into
variants is different: of a causal and a non-causal release, one test of a pair
must skip whichever is supplied, and that skip stays a plain one.

### The compiled extension is an asset too

`oasr._C` (the CPU decoders, the word-alignment pass, the streaming feature
append, the packed-layout planner) is declared in `tests/assets.py` as `OASR_C`,
kind `build`. It is present when it imports with its `alignment`, `decoder`,
`packing` and `streaming` submodules. Tests that need it carry `@pytest.mark.requires_assets("OASR_C")`,
never an `importorskip`. The two behave the same in a skip run, but only the
declared asset is counted, and under `--strict-assets` it fails.

`oasr._core`, the Rust serving front-end, is declared the same way as
`OASR_CORE`. `tests/engine/test_server_e2e.py` needs it: it starts a real
`oasr-server` on Whisper tiny and requires the HTTP upload, the realtime
WebSocket and gRPC `Recognize` to return the same transcript, then sends SIGTERM
and expects exit code 0. Every other front-end test drives a fake engine or a
stub server, so this is the one place the listeners, the dispatcher, the engine
and a model meet.

The self-hosted run is where that matters. `actions/checkout` runs
`git clean -ffdx`, which deletes every gitignored build output, so a job with
no build step tests a checkout with no `_C`. With `importorskip`, those tests
skipped and `--strict-assets` stayed green. Every `test-gpu.yml` job now
rebuilds the extensions (`pip install --no-deps --no-build-isolation -e .`) and
runs `python -c "import oasr._C, oasr._core"` before pytest, so a broken build
fails that step and no test runs. The cargo target directory is kept outside
the workspace, so the clean does not discard the Rust build.

## The accuracy gate

Everything else in this repo compares tensors. That is necessary and it is not
sufficient: a parity oracle feeds identical features to both sides, so a bug in
*how audio becomes features* cancels on both and the suite stays green.

`tests/accuracy/test_accuracy.py` measures WER on a fixed 200-utterance LJSpeech subset and
fails when a rate exceeds its recorded value in `ci/wer-reference.json` plus a
tolerance of 0.3 absolute.

A request the engine fails (`finish_reason="error"`, for instance an out-of-memory
micro-batch) fails the row by name and error stage before any rate is computed.
Scored as an empty transcript, it would read as a WER regression, or, if only a few
rows failed, pass inside the tolerance.

**Those rates are for regression detection, not publication.** LJSpeech is
out-of-domain for every architecture and the subset is 200 utterances. Do not
quote them as OASR's WER.

The tolerance is slack for a different GPU or torch build, not for noise: the
offline rates are bit-identical across consecutive runs *and* across
`max_batch_size` 1 / 8 / 16 / 32, which also makes "batching does not change the
answer" a measured property rather than an assumption. Where that does **not**
hold the entry says so and records the spread instead of widening the tolerance —
see the `transducer` and `nemotron_streaming` comments.

A rate can also depend on the GPU with nothing wrong: a bf16 LLM breaks near-ties
in its logits differently on GPUs whose kernels differ. A row whose rate on one SM
family sits outside the tolerance of the shared rate records that family's rate
under `by_sm_family` (`"sm90": {...}`), with its counts, where it was recorded
and why. Every other family keeps the shared rate. An override may re-record
only the rate, its counts and its provenance, never the configuration or the
denominator; `TestPerFamilyRates` checks that, and that its counts add up to its
rate. The `llm` and `llm_kv_fp8` rows carry one for sm_90.

An entry may pin `decode_options`, which is the decode configuration the rate was
measured under. The four `llm*` rows do: for a speech-LLM the prompt is part of
what is being asked, and a different prompt moves the WER with no defect behind
it. Those rows are also the family's end-to-end check — its decode path is the one
with per-row KV offsets, group merging, paged KV and step CUDA graphs behind it,
and a graph that captured the wrong thing returns a *plausible transcript*, which
is exactly what a tensor oracle cannot see.

### Manifests ship; audio does not

A manifest is JSON Lines — `{"id", "audio", "text"}` — with `audio` resolved
against `--audio-root`, so 200 utterances is 31 KB of checked-in text. Build one
for a corpus you have:

```bash
python benchmarks/run.py --family accuracy --build-manifest out.jsonl \
    --audio-root $WAV_DIR --transcripts .../metadata.csv --limit 200
```

**One trap.** Whisper's `EnglishTextNormalizer` *deletes* `(...)` and `[...]`
spans, because in many corpora they annotate non-speech events. In LJSpeech the
parenthetical is read aloud, so leaving brackets in the manifest drops those
words from the reference while the hypothesis keeps them — scoring a correct
transcription as a run of insertions. `--build-manifest` unwraps brackets by
default (`--keep-brackets` to opt out) and
`TestManifest::test_no_bracketed_spans_survive` keeps it that way.

`oasr/testing/wer.py` reports the **corpus** rate — total edits over total
reference words — not the mean of per-utterance rates. Averaging weights a
three-word utterance like a thirty-word one and is not comparable to any
published figure.

Sweeping rather than gating is `benchmarks/run.py --family accuracy` — see
[benchmarks.md](benchmarks.md).

## Two GPU backends

The GPU suite runs in two places from **one** family split, `ci/gpu_suites.py`. A
split maintained twice drifts, and the failure mode is a test file that runs
nowhere — so `--check` is both a pre-commit hook and a `lint.yml` step. Since
the families *are* directories under `tests/`, it checks two things: every
`tests/**/test_*.py` sits under exactly one family directory, and no two test
modules share a basename (pytest imports them by basename, so a clash is an
import error rather than a merge).

|  | self-hosted (`test-gpu.yml`) | Modal (`test-gpu-modal.yml`) |
|---|---|---|
| GPU | the reference box — one SM | one sm_120 accelerator; one per architecture (`ARCH_SWEEP`) with `gpus=all` |
| checkpoints | already on disk | a Volume the container fills itself |
| cost | none | GPU-minutes per run |
| when | on demand; nightly once a runner is registered again | on demand only — per PR, or when the box is busy or wedged |

**Use the self-hosted box as the primary.** The assets are local and it is a
machine somebody can look at. Modal exists because that box is also the
benchmarking machine (CI competing for clocks is exactly the noise the perf work
fights), because its GPU has fallen off the bus in a way only a *host* reset
recovers, and — the reason that grew — because **one SM is not a test matrix**.
Kernel selection reads the compute capability in half a dozen places,
`_default_cuda_cflags` emits a different `-gencode` per arch, and a kernel that
compiles for an architecture can still take `CUTE_INVALID_CONTROL_PATH` on the
silicon — compiling is cross-targetable, running is not. Code that assumed one
architecture is invisible until a second one runs it.

What a matrix does *not* buy is coverage of the shape-aware rule tables. Those
are pure functions of `(op, M, N, K, dtype, sm)` — `test_gemm_heuristic.py` used
to skip its whole rule-table suite unless the running SM matched the rules, which
meant an SM120 table nobody could validate anywhere else. It now checks every
*registered* architecture's table on any one GPU, and the matrix is left to do
what only it can: run the kernels.

Nothing triggers the Modal workflow automatically — no schedule, no
`pull_request` — because every run is rented GPU-minutes. Run it from
**Actions → test-gpu-modal → Run workflow**, or:

```bash
gh workflow run test-gpu-modal.yml -f pr=123                  # test PR #123
gh workflow run test-gpu-modal.yml -f pr=123 -f gpus=H100 -f suites=kernels
gh workflow run test-gpu-modal.yml --ref my-branch            # a branch, no PR
```

With `pr` set, the job resolves the PR's head commit once, at the start (a push
during the run is not what gets tested), checks that commit out, and posts the
outcome on it as the `test-gpu-modal` commit status, so the result shows on the
PR. A PR from a fork is refused unless `allow_fork` is ticked — see
[Security](#security--this-repo-is-public). The same entry points run from a
developer box:

```bash
modal run ci/modal_app.py::main --gpus H100,B200 --dry-run    # the plan and its worst-case bill
modal run ci/modal_app.py::main --gpus all --max-usd 100      # one per architecture (worst case ~$96)
modal run ci/modal_app.py::main --gpus H100,B200 --max-usd 60 # a subset (worst case ~$52)
modal run ci/modal_app.py::main --gpus L40S --suites kernels  # one arch, one family
modal run ci/modal_app.py::main --gpus B200 --no-assets \
    --paths tests/kernels/test_fmha.py,tests/models/test_layer_waist.py
```

`--gpus all` expands to `ARCH_SWEEP` in `ci/modal_app.py`: one accelerator for
each of sm_80 / 89 / 90 / 100 / 120 rather than one per product, because two
L40S-class cards run the same kernels. `T4` and `A10G` run only when named. Every
(gpu, suite) pair is a separate container and they all run concurrently.

| accelerator | SM | notes |
|---|---|---|
| `T4` | sm_75 | Turing |
| `A100-40GB` / `A100-80GB` | sm_80 | Ampere; matches the A30 dev box's arch |
| `A10G` | sm_86 | |
| `L4` / `L40S` | sm_89 | Ada |
| `H100` / `H200` | sm_90 | Hopper — the `sm_90a` arch-conditional path |
| `B200` | sm_100 | Blackwell datacentre |
| `RTX-PRO-6000` | sm_120 | GB202, the SM the reference box ships on |

### What a run costs, and what keeps it down

Every Modal run is billed by the second for the GPU and for the cores and memory
its container reserves, so `ci/modal_app.py` is built around three facts.

**Compiling, not testing, is most of a cold run, and compiling needs no GPU.**
The kernels JIT-compile on first call; on an empty cache the kernels family
took 20 min on an A100 and was cut at 38 % after 90 min on a B200, almost all of
it nvcc on the GPU container's CPU share. So `main` first runs `precompile` on a
CPU-only container per architecture -- `oasr tune prebuild --all` with
`OASR_CUDA_ARCH_LIST` set -- into the per-arch prefix of the JIT Volume. Its
memory limit (`COMPILE`) is measured, not guessed: every module compiles at
once, so more compilers are in flight than jobs, and sm_89's 36 modules peaked
at 34 GiB at 20 jobs (a 48 GiB limit at 32 jobs thrashed until Modal killed the
container). The cache key is
device-free, so the GPU run finds every library, and each run lists what it
still compiled itself (`compiled on the GPU: ...`): a module a test generates
for itself, or a sign that the two stages disagree on a key. An architecture
whose kernels do not compile is reported without renting its GPU
(`--run-on-compile-failure` to rent it anyway).

**Containers request little and limit high.** Modal bills CPU and memory at
the higher of the request and the use, so the compile container (4 cores
requested, 24 jobs) and the GPU container (2 requested, 8 allowed, `MAX_JOBS=8`)
pay for what they use: a compile down to its last translation unit (`topk`
alone is 10-23 min) costs the cores it occupies, not 24.

**A run has a ceiling, and the plan has a price.** Each (accelerator, suite) run
stops at `--timeout-s` (30 min). Before spawning, `main` prices the worst case,
every stage running into its timeout at list prices (`GPU_USD_PER_S`), and
refuses a plan above `--max-usd` (20 by default; the workflow's `max_usd`
input). The default admits the default plan, one sm_120 accelerator running
every suite, whose worst case is about $17; at measured run times that plan
costs about $3. With 10, the default dispatch could not start. Each run reports its wall time and estimated cost as it finishes;
`modal billing report --for today` is the authority.

**Run what the change needs.** `--paths` replaces the families with test files
or node ids, `--no-assets` drops the checkpoint-gated tests, and `--dry-run`
prints the plan for nothing. Validate a new invocation on a cheap accelerator
(`L4`, `T4`) before an expensive one; an image or harness problem fails the
same way on both.

### The assets Volume fills itself

`ci/modal_assets.py` names every external asset by `(source, pinned revision)` —
a Hub repo id, a URL, a handful of raw files out of a git tree — and

```bash
modal run ci/modal_app.py::fetch_assets            # ~29 GiB, once
modal run ci/modal_app.py::fetch_assets --dry-run  # the plan, first
modal run ci/modal_app.py::fetch_assets --skip SPEECH_LLM_CKPT
```

downloads them **inside the container**, straight into the Volume they will be
read from. It is idempotent: an asset whose marker file is already in place costs
one `stat`. The workflow runs it on every dispatch that uses the checkpoints (the
default), so a new source reaches CI without anybody remembering to.

This replaced a 29 GiB upload from whichever developer machine had `.env` set.
That upload was slow, it was not reproducible — whatever happened to be on that
box, at whatever revision — and it made a CI whose job is to check the *code*
depend on one person's filesystem. Revisions are pinned for the same reason
`ci/wer-reference.json` records a checkpoint: an asset that moves under CI turns
a WER regression into an unattributable one.

Not everything has a public source. Four assets are listed in
`modal_assets.NO_PUBLIC_SOURCE` with the reason — WeNet's librispeech
`u2pp_conformer` release (`wenet.org.cn/downloads` now 404s for it, and the only
Hub mirror ships an exported TorchScript `final.zip` the converter cannot read),
the generated tiny Qwen2-Audio fixture, a locally built k2 lang directory and the
`HLG.pt` in it. All but the lang directory, which has no place in the Volume
(`LANG_DIR` declares no `relpath`), are uploaded once, per asset:

```bash
set -a; source .env; set +a
modal run ci/modal_app.py::seed_assets --dry-run
modal run ci/modal_app.py::seed_assets --only CKPT_DIR,SPEECH_LLM_TINY
```

`ALLOW_MISSING` is derived from that same dict rather than written out again, so
an asset that gains a public source drops off the allow-list by itself — an
allow-list that outlives the gap it documented is the exact failure `--strict-assets`
exists to prevent. Four more names are listed beside it: the two oracles captured
inside a checkpoint (`SPEECH_LLM_TINY_REF`, `OASR_PARAFORMER_REF`) and the two
attention libraries the image does not install (`FLASH_ATTN_3`, `FLASHINFER`).

A second Volume caches the JIT artifacts, partitioned per architecture under
`/jit/sm<cc>`. Without it every run recompiles the kernels from cold, because
they JIT on first *call*. The partition is not a correctness fix — the cache key
already covers the target, since `_default_cuda_cflags` puts `-gencode=…sm_XX`
and `-DOASR_TARGET_SM` into the flags `JitSpec._content_hash` hashes — it is so
that five suites on five GPUs are not five concurrent writers to one Volume
prefix.

### The image, and what is *not* in it

One image serves every architecture. The CMake half of the build compiles no
kernel (`OASR_SOURCES` is seven `.cc` files), so `CUDA_ARCHITECTURES` is a wide
list, `80;86;89;90;100;120`, and costs nothing; the kernels that actually differ
per arch are JIT-compiled for it, ahead of the GPU run. An image per arch would
mean an image build per arch for no coverage.

The base is `nvidia/cuda:13.0.x-devel`, not `-runtime`, because the JIT shells
out to `nvcc` at run time, and CUDA 13 because sm_100 is built for the
`sm_100f` family target, which nvcc 12.8 rejects -- a 12.8 image compiled
nothing for a B200. Torch is the release's: 2.12 from the `cu130` index, the
build the PyPI wheels are made against, with torchcodec 0.13 beside it.
torchaudio has no release for torch 2.12, and PyPI's wheel of its last, 2.11, does
not load against it, so the image builds it from the `v2.11.0` tag against that
torch, CPU ops only, in a cached layer: the suite uses it as an oracle and to read
audio, while OASR serves without it, short of a Kaldi option its own frontend does
not compute (`dither`, `snip_edges=False`, `use_energy`).

**`3rdparty/cutlass` is not uploaded.** It is 8 256 files and 181 MiB (2.0 GiB in
a checkout that has also built it), and it was going into the image context on
every `modal run`, dwarfing the code change that prompted the run. The container
fetches the pinned commit from GitHub as a source tarball in its own cached
layer, keeps the two include roots `oasr/jit/env.py` collects, and symlinks it to
`/repo/3rdparty/cutlass` — which is the only place that function looks. The sha
comes from `git ls-tree HEAD 3rdparty/cutlass`, i.e. from the *commit*, so it is
correct whether or not the submodule is checked out. That is why the workflow's
`actions/checkout` no longer asks for submodules.

### Security — this repo is public

`test-gpu.yml` triggers on `workflow_dispatch` only. **Never add
`pull_request`** — a fork PR would execute arbitrary code on the maintainer's
machine. The Modal workflow does not have that problem: the GitHub-hosted job
only holds a token and the GPU work happens in Modal's sandbox. It is dispatch-only, so
only someone with write access can start it. A dispatch with `pr=<n>` for a PR
from a fork is refused unless `allow_fork` is ticked: the GitHub-hosted job
*imports* the checked-out `ci/modal_app.py` with the Modal token in its
environment, so a fork's code could read that token. Review the diff first, and
pass the commit you read as `sha=`: the run is refused if the PR has moved past it.

## The one job that compiles kernels: `aot.yml`

Every other GitHub-hosted job leaves the kernels alone: compiling them needs
the CUDA toolkit, and running them a GPU. `aot.yml` needs only the first. It
runs in the image the release compiles kernels with and builds the *portable*
modules, the dispatching launchers compiled without `OASR_TARGET_SM`
([kernels.md](kernels.md#pinned-and-portable-modules)), for one target per
generation: Turing, Ampere, Hopper, Blackwell and sm_120.

It exists for the code no GPU run reaches. A pinned build instantiates one
architecture's branch of a dispatching header, so a GPU test on an RTX 5090
compiles the sm_120 branch and reads the others as text. In the portable build
one translation unit holds every branch, and each is compiled once per target.
The grouped GEMM's Hopper and Blackwell branches did not compile for months
before this job existed. They were also the first thing the portable build
found.

The job compiles and does not run. That the modules compute the right thing is
`tests/kernels/test_aot.py`, in the kernels family on a GPU, which also holds
the list honest: a header that uses `OASR_DISPATCH_SM` and is in no portable
module fails a test that needs no GPU at all. One job per module, because each
is minutes of `nvcc` per target and they do not share work.

It is also the only place every line of the shared default-configuration table
is compiled ([kernels.md](kernels.md#one-default-configuration-per-architecture)).
A GPU run instantiates its own architecture's line; here the GEMM family and
Conv2D instantiate all of them, so a default written for Hopper that no Hopper
kernel can be built from fails in this job rather than on the first H100. The
WFST decoder is in the matrix because its portable build is what stands in for
the pinned one where compiling is forbidden: nothing else builds it for an
architecture the test GPU is not.

What no GitHub-hosted job does is compile a CuTe-DSL kernel: that needs a CUDA
device. `tests/kernels/test_cute_dsl_cache.py` holds the cache's keys and
lifecycle without one, and builds, exports and reloads a real kernel in the
kernels family on a GPU.

## Why `test-cpu.yml` builds nothing

`oasr/_C*.so` (CMake + CUDA) and `oasr/_core*.so` (setuptools-rust) are both
absent on a GitHub-hosted runner, and `pip install -e .` would need the CUDA
toolkit for a job that cannot use a GPU anyway. It does not need to: `import
oasr` works without either, because the CUDA kernels JIT-compile on first *call*
and `_C` is loaded lazily. The job puts the repo on `PYTHONPATH` and runs pytest
directly.

Files whose every test allocates on `device="cuda"` carry a module-level
`pytestmark` skip, the tests that need the compiled `_C` gate on the `OASR_C`
asset (see above), and `@pytest.mark.cuda` actually gates.

Three rules follow, each of which cost a red run to learn:

- **"No GPU" and "no CUDA toolkit" are different conditions**, and a developer box
  has both. Reproducing a GitHub runner locally therefore needs *four* things
  removed, not one — the GPU, the compiled extensions, the checkpoints, **and**
  nvcc plus a warm `~/.cache/oasr/jit`. Anything that JIT-compiles will otherwise
  pass locally off the cache and fail in CI.
- **No pipes in a step that is supposed to gate.** GitHub runs steps under
  `bash -e`, so `pytest ... --collect-only | tail -5` reports *tail's* exit
  status. A collection error then looks like a passing step, and the real failure
  surfaces later as a bare `exit code 2` — pytest's `INTERRUPTED`, i.e. "a module
  failed to import", not "a test failed". A test module that imports a
  third-party package at module scope without `importorskip` can take down the
  entire session.
- **No source file may be gitignored.** A bare `checkpoints/` pattern matches a
  directory of that name at *any* depth, which once kept the whole
  `oasr/checkpoints/` package out of every clone while the local worktree had it
  — and silently excluded those files from black, isort and ruff, all three of
  which respect `.gitignore`. Patterns are anchored now (`/checkpoints/`) and
  `scripts/check_no_ignored_sources.py` runs as a pre-commit hook. It only works
  locally: on CI the files are already absent, so there is nothing left to find.

Python 3.10 is in the matrix because `pyproject.toml` declares
`requires-python = ">=3.10,<3.14"`, and a floor nobody tests is a guess. That
floor is real: `oasr/decoder/wfst/graph_image.py` annotates defaults with PEP 604
unions (`np.ndarray | None`) and has no `from __future__ import annotations`, so
importing it on 3.9 raises `TypeError` at def time.

## Why mypy is a ratchet, not a gate

`mypy oasr/` reports several hundred errors. Nearly all are untyped-torch noise
(`no-any-return`, `attr-defined` on tensors) rather than defects, and the CuteDSL
kernels under `oasr/kernels/cute/` are excluded outright because the
`cutlass.cute` decorators rewrite function bodies and mypy sees the DSL's
injected names as undefined.

Gating on zero would mean the job is red forever and nobody reads it. Gating on
*no file got worse* is a check that passes today and still fails on a real
regression:

```bash
python scripts/mypy_ratchet.py            # check against ci/mypy-baseline.json
python scripts/mypy_ratchet.py --update   # after a cleanup, lower the numbers
```

A file whose count *drops* is reported as slack to reclaim, not an error, so a
cleanup commit does not have to touch the baseline to stay green. A file whose
count *rises* fails the job and names the file. Fix the new error or narrow it
with a targeted `# type: ignore[code]` — do not raise the baseline.

Because the baseline counts errors coming out of *third-party stubs*, the
environment is part of it and is pinned in `ci/mypy-requirements.txt`. torch comes
from its CPU index and is held to the minor `pyproject.toml` requires. Its stubs
change between minors: 2.16's `torch.jit` no longer exports `load`, and an
unpinned install failed the ratchet on a file no one had touched.

```bash
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.12,<2.13"
pip install -r ci/mypy-requirements.txt -r requirements-dev.txt
```

One setting there is load-bearing:

- **`[tool.mypy]` sets no `python_version`.** It applies to third-party stubs too,
  so pinning it below the interpreter aborts the run before a line of this repo
  is checked (`"3.8"` dies on torch's `match` statements; `"3.10"` dies on
  numpy's PEP 695 `type` statements). mypy runs at the interpreter's version; CI
  pins that to 3.12. Real 3.10 compatibility is covered by `test-cpu.yml`
  actually running the suite on 3.10.

The mypy pin matters as much as the numpy one. Up to 2.3 mypy hit an INTERNAL
ERROR on the `np.lexsort` in `oasr/decoder/wfst/lattice.py` against numpy 2.5's
stubs, which killed the whole run, so that file was excluded; 2.5 checks it, and
it is in the baseline like any other.

## Known lint deviations

- **`B905` (`zip(..., strict=)`) is in ruff's ignore list.** It is a real bug
  class and enabling it is a worthwhile follow-up, but deciding `strict=True` per
  call site requires knowing the lengths always match, and there are dozens of
  them across the engine and the kernels. Turning it on blind would be a guess,
  not a fix.
- **`oasr-core` allows `clippy::useless_conversion` at crate scope** — it fires
  inside `#[pyfunction]`'s own expansion, where a function-level `#[allow]` does
  not reach.
- **`oasr-server-grpc` and `oasr-server-http` allow `clippy::result_large_err`** —
  `tonic::Status` is 176 bytes and is tonic's type, not ours; the HTTP helpers'
  error is the rendered response, 128 bytes.

## Rust: never `cargo --workspace`

`oasr-core` enables `pyo3/extension-module` while `oasr-server` enables
`pyo3/auto-initialize`; the two are mutually exclusive and Cargo unifies features
per build, so one invocation covering both fails to compile. `oasr-core` is
excluded from `default-members` and linted in its own step. Run cargo from
`rust/`, not the repo root, so the target-dir redirect applies — see
[AGENTS.md](../AGENTS.md#rust-workspace).
