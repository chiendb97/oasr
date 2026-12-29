# Releasing

A release is one commit, tagged `vX.Y.Z`, from which `.github/workflows/release.yml`
builds every artifact, checks it and publishes it. This page covers the three channels —
PyPI, the container image on GHCR, and the GitHub Release — what each gets, how it is
built and checked, the one-time setup, and the steps of a release.

## What PyPI gets

| Artifact | Contents |
|---|---|
| `oasr_server-X.Y.Z.tar.gz` | The sdist: the Python package, the CMake project for `oasr._C`, the Rust workspace for `oasr._core`, the kernel sources and CUTLASS's two include roots (`MANIFEST.in`), the notices |
| `oasr_server-X.Y.Z-cp3{10,11,12,13}-…-manylinux_2_28_x86_64.whl` | One wheel per CPython, each built **from the sdist** |

The package is `oasr-server` and imports as `oasr`. Never publish it as `oasr`:
that PyPI project is unrelated.

A wheel contains `oasr._C` (the CPU decoders and Python bindings, built against
libtorch), `oasr._core` (the Rust serving front-end, stripped of debug info), the
Python package, the kernel sources the JIT compiles on the user's machine
(`oasr/_data/`), and `LICENSE`, `NOTICE` and `THIRD_PARTY_LICENSES.md` in its
`.dist-info/licenses/`. It does **not** contain:

- **libtorch or any CUDA library.** `_C` links the user's torch, which pip installs
  as a dependency; a vendored copy would load beside torch's own. `_C` links
  libtorch's C++ API, so a wheel works with the torch minor it was built against
  and no other — hence `torch>=2.12,<2.13` in the metadata. Moving to a new torch
  minor is a rebuild and a new release.
- **A CUDA toolkit.** Kernels compile on first use, so the user's machine needs
  `nvcc` and a host compiler. The container image brings both.

## How a wheel is built

`ci/wheels/build.sh` runs inside the pinned `quay.io/pypa/manylinux_2_28_x86_64`
image. The same command works locally:

```bash
python -m build --sdist --outdir dist/
docker run --rm -v "$PWD:/src:ro" -v "$PWD/dist:/dist" \
  -e OASR_SDIST=/dist/oasr_server-0.1.0.tar.gz -e PYTHONS="3.12" \
  quay.io/pypa/manylinux_2_28_x86_64:2026.11.21-1 bash /src/ci/wheels/build.sh
```

| Step | Why |
|---|---|
| The manylinux_2_28 image (glibc 2.28) | Rust links against the build machine's glibc: `_core` built on a current distribution required `GLIBC_2.39`. PyTorch's own wheels are manylinux_2_28, so no older glibc could run OASR anyway. |
| Four CUDA 13.0 toolkit packages (nvcc, cudart, nvrtc, the driver stub) | `oasr._C` compiles no device code, but `CMakeLists.txt` declares the CUDA language and torch's exported CMake targets name cudart, the driver and nvrtc as link libraries. `_C` links with `--as-needed`, so none of them ends up in it. |
| `torch` installed with `--no-deps` | Only its headers, its CMake config and the libraries `_C` links. PyPI's torch is the CUDA 13 build. |
| `OASR_WHEEL_BUILD=1` | CMake's `OASR_WHEEL` option: `_C`'s RUNPATH is `$ORIGIN/../torch/lib` instead of the build machine's library directories. |
| `CARGO_PROFILE_RELEASE_STRIP=debuginfo` | `_core` without its line tables: smaller wheels, the dev build unchanged. |
| `auditwheel repair --exclude 'libtorch*.so' --exclude 'libc10*.so' --exclude 'libcudart.so.*'` | Tags the wheel manylinux_2_28 after checking it, and leaves torch's libraries to torch. |

The toolchain versions — CUDA, torch, Rust, `protoc` — are pinned at the top of
the script, and the image tag in `release.yml`.

## What is checked before publishing

`ci/wheels/check_wheel.py` runs in two modes. Statically, on each wheel:

- the platform tag is `manylinux_2_28_x86_64`, and the file is under PyPI's 100 MB limit;
- the kernel sources, CUTLASS and the notices are in it, and tests, bytecode and
  vendored libraries are not;
- `Requires-Python`, the torch requirement and the license expression;
- for `_C` and `_core`: no glibc symbol newer than 2.28, no library outside the
  system's and torch's, the expected RUNPATH, and no debug info in `_core`.

`twine check --strict`, `check-wheel-contents` and `auditwheel show` run beside it.
Then, with `--installed`, in a fresh virtual environment outside the checkout
where the wheel was installed from the file with its dependencies from PyPI:
`import oasr` reads the bundled sources, `_C` and `_core` load against the
installed torch (2.12, CUDA 13), and the console scripts run.

The `audit` job gates every publish step on the supply chain, all but the push of the
image under its commit's tag: `cargo deny check advisories bans sources` (RustSec
advisories against `rust/Cargo.lock`; the reviewed exceptions, each with its reason, are
in `rust/deny.toml`) and `gitleaks` over the whole history (reviewed false positives in
`.gitleaksignore`). `pip-audit` runs on each clean install too, but only reports: what it
finds comes from torch's own pins, which a release on one torch minor cannot move.

The workflow has no GPU. On a GPU host, the same script compiles two kernels from
an empty JIT cache and runs an in-process transcription:

```bash
python -m venv /tmp/oasr-venv
# [audio]: --transcribe decodes the file in this process
/tmp/oasr-venv/bin/pip install "$(ls dist/oasr_server-*-cp312-*.whl)[audio]"
cd /tmp && /tmp/oasr-venv/bin/python /path/to/oasr/ci/wheels/check_wheel.py --installed --gpu \
  --transcribe openai/whisper-tiny /path/to/audio.wav
```

## The container image

| Tag | Points at |
|---|---|
| `ghcr.io/chiendb97/oasr:X.Y.Z`, `:X.Y`, `:latest` | The release |
| `ghcr.io/chiendb97/oasr:sha-<commit>` | Every image the workflow pushed, by commit |

`docker/Dockerfile` starts from `nvidia/cuda:13.0.x-devel-ubuntu24.04` — *devel*,
because the JIT needs `nvcc` and the toolkit headers at run time — and installs
`oasr-server[all]` into a virtual environment with Ubuntu's Python 3.12, with
`nvidia-cutlass-dsl` pinned to the CUTLASS release the kernel headers come from. The
notices are copied to `/usr/share/doc/oasr/`. The server runs as UID 1000 under `tini`,
with `OASR_JIT_DIR` and `HF_HOME` under `/cache` (one volume keeps both compiled
kernels and downloaded checkpoints; writable by group 0 too, so another UID can run it
the way Kubernetes' `runAsUser` does), ports 8080 and 50051, and a health check on
`/readyz`. `docker/Dockerfile.dev` is a separate image, for development; see
[Development image](development_image.md).

The image is built **once**. The `image` job builds it from the cp312 wheel that the
PyPI jobs check (`--build-context wheels=dist/`; without that context the Dockerfile
installs from PyPI instead), pushes it as `sha-<commit>` with an SBOM and a provenance
attestation, and tests what it pushed without a GPU (the installed checks of
`check_wheel.py`, the notices, the user). A dry run without `image` ticked builds and
tests it, and pushes nothing. Publishing, after the `pypi` approval, only adds the
version tags to that digest, so what was tested is what is published.

A GPU host checks the pushed image end to end:

```bash
ci/docker/smoke_test.sh ghcr.io/chiendb97/oasr:sha-1234567 speech.wav speech.mp3
```

It starts the server on an empty cache volume and waits for `/readyz`, transcribes each
file through `/v1/audio/transcriptions`, reads `/metrics` and Docker's health status,
stops it with SIGTERM (it must exit 0), and starts it again on the same volume, timing
the cold and the warm start.

## The GitHub Release

| File | What it is |
|---|---|
| `oasr-X.Y.Z-src.tar.gz` | The repository at the tag — tests, benchmarks and docs included — with CUTLASS's `include/`, `tools/util/include/` and license from the commit `3rdparty/cutlass` pins |
| `oasr_server-X.Y.Z.tar.gz`, `oasr_server-X.Y.Z-cp3*-manylinux_2_28_x86_64.whl` | The files PyPI gets, byte for byte |
| `SHA256SUMS` | The checksums of all of the above: `sha256sum --check --ignore-missing SHA256SUMS` |

Each of these files also has a **build provenance attestation**: which commit and
which run of `release.yml` produced it, signed with that run's identity.
`gh attestation verify oasr_server-X.Y.Z-*.whl --repo chiendb97/oasr` checks one.
A checksum says a download is intact; the attestation says where it was built.

GitHub adds its own *Source code* archives to every release. They leave out the CUTLASS
submodule, and no wheel builds without it, hence the separate tarball.
`ci/release/source_tarball.sh` builds it — `git archive` of the commit, plus the
CUTLASS part from the submodule, which must be at the commit the repository pins — and
it is reproducible: the same commit gives the same bytes. The `source` job attaches it
only after building a wheel from it alone, with no `.git`, in the manylinux image.

The notes are the version's `CHANGELOG.md` entry, followed by how to install that
version from each channel, the image's digest and how to check the downloads
(`scripts/release_notes.py`). So the CHANGELOG entry is what to edit; the release
page is generated. The release is created as a **draft** as soon as the artifacts are
checked, for the maintainers to read, and published last, once PyPI and GHCR have the
version.

## One-time setup

Publishing uses PyPI's trusted publishing: the workflow proves its identity to
PyPI with a short-lived OIDC token, and no API token is stored anywhere.

1. **PyPI** — <https://pypi.org/manage/account/publishing/>, *Add a new pending
   publisher*: PyPI project name `oasr-server`, owner `chiendb97`, repository
   `oasr`, workflow `release.yml`, environment `pypi`. The project is created by
   the first upload; until then the name is not reserved.
2. **TestPyPI** — the same at <https://test.pypi.org/manage/account/publishing/>,
   with environment `testpypi`. TestPyPI is a separate index with separate
   accounts.
3. **GitHub environments** — *Settings → Environments*:
   - `testpypi`: no reviewers needed.
   - `pypi`: *Required reviewers* (the maintainers), and *Deployment branches and
     tags* restricted to the tag pattern `v*`. This is the approval gate: the
     `pypi` job waits for it, and the image's version tags follow it.

   Create both before the first tag. GitHub creates an environment that a job
   names but that does not exist, with no protection, so the first release
   would have published unreviewed. A tag build therefore starts by checking
   that both exist and that `pypi` has a required reviewer, and stops if not.
4. **GHCR** — nothing before the first push: the workflow authenticates with its
   own `GITHUB_TOKEN`. The first push creates the package `oasr` as **private**;
   make it public once, under the package's *Package settings → Change visibility*.
## Cutting a release

1. **Dry run.** *Actions → release → Run workflow* on `main`, with `testpypi`
   and `image` ticked. It builds, checks, uploads `X.Y.Z.devN` to TestPyPI and
   installs it back, and pushes the image as `sha-<commit>`. Run it whenever the
   build changes; each run uploads a new dev version.
2. **Validate on GPUs.** The GPU suites and the accuracy gate on the release
   commit (`test-gpu-modal.yml` with `gpus=all` and `max_usd=100`, or
   `modal run ci/modal_app.py::main --gpus all --max-usd 100`),
   `check_wheel.py --installed --gpu` on a wheel from the dry run, and
   `ci/docker/smoke_test.sh` on its image.
3. **Date it.** In one PR: the `CHANGELOG.md` heading becomes
   `## [X.Y.Z] - YYYY-MM-DD`, and `CITATION.cff` gets the same
   `date-released`. If the tree is not at X.Y.Z yet, the version moves with them:
   `__version__` in `oasr/__init__.py`, and its copies in `rust/Cargo.toml`,
   `CITATION.cff` and `charts/oasr/Chart.yaml` (`version` and `appVersion`).
   `python scripts/check_release_metadata.py --release vX.Y.Z` must pass.
4. **Tag** the merged commit and push the tag:
   `git tag -a vX.Y.Z -m "OASR X.Y.Z" && git push origin vX.Y.Z`.
5. **Review and approve.** The run drafts the GitHub Release with every file
   and the notes; read it. It publishes to TestPyPI, checks that the cp312 wheel
   TestPyPI serves is byte for byte the one it built, installs it, then waits on
   the `pypi` environment. Approve it to publish to PyPI; the image's `X.Y.Z`,
   `X.Y` and `latest` tags follow, and the GitHub Release is published last.
   A pre-release version (`X.Y.ZaN`, `bN`, `rcN`, `.devN`) gets its own image
   tag only and is published as a GitHub pre-release: `latest` and `X.Y` stay
   on the last final release.

PyPI never accepts a filename twice, even after a deletion, so a broken release
is fixed forward with a new version, and the bad one is *yanked*, not deleted.
