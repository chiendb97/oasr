# Install

OASR runs on Linux x86_64 with an NVIDIA GPU. There are three ways to get it:
a container (needs only the driver), `pip` (needs the driver and a CUDA
toolkit), or a source checkout (for development).

## What you need

| | Requirement | Why |
|---|---|---|
| OS | Linux on x86_64 | No macOS, Windows or ARM build. WSL 2 with GPU passthrough is Linux as far as OASR is concerned, and is not tested. |
| GPU | NVIDIA, compute capability 7.5 or newer (Turing through Blackwell) | The table [below](#gpus) says what each generation gets. |
| Driver | One that supports CUDA 13: **R580 or newer** | The container and the wheel both use CUDA 13 runtime libraries. |
| CUDA toolkit | **CUDA 13** (`nvcc`), found through `CUDA_HOME` or `PATH`, and a C++ compiler | OASR compiles its kernels for your GPU the first time each is used. The container image includes both. |
| Python | 3.10, 3.11, 3.12 or 3.13 | |
| PyTorch | 2.12 | Installed by `pip` as a dependency. |

There is no CPU serving path: the engine's kernels are CUDA. `import oasr`
works without a GPU, which is what the CPU test suite uses.

`oasr doctor` checks all of this on your machine and prints the fix for
anything missing. `oasr doctor --no-gpu` checks the toolchain alone, on a build
machine.

### GPUs

| GPU | SM | Fused attention | int8 W8A8 | fp8 W8A8 | Shipped tuning tables |
|---|---|---|---|---|---|
| Turing: T4, RTX 20 | 75 | no, PyTorch SDPA | PyTorch reference | no | no |
| Ampere: A100, A10, RTX 30 | 80, 86 | yes | CUTLASS | no fp8 tensor cores | no |
| Ada: L4, L40S, RTX 40 | 89 | yes | CUTLASS | CUTLASS | no |
| Hopper: H100, H200 | 90 | yes, a native Hopper kernel | native Hopper kernel | native Hopper kernel | yes |
| Blackwell: B200, GB200, B300 | 100, 103 | no, PyTorch SDPA | CUTLASS (native on B200) | native Blackwell kernel | no |
| Blackwell: RTX 50, RTX PRO 6000 | 120 | yes | CUTLASS | CUTLASS, a native Blackwell kernel on large batches | yes |

Every row runs every model. What differs is how fast: without fused attention,
masked attention goes through PyTorch with the mask materialized, and without
tuning tables kernels are chosen by heuristic rather than by measurement on
that GPU.

What the code itself says about each generation, generated from it:

<!-- generated:gpus -->
| SM | Generation | Compiled extension built for it | Kernel tuning tables shipped |
|---|---|---|---|
| 75 | Turing | yes | none: chosen by heuristic |
| 80 | Ampere | yes | none: chosen by heuristic |
| 86 | Ampere | yes | none: chosen by heuristic |
| 89 | Ada | yes | none: chosen by heuristic |
| 90 | Hopper | yes | `fmha`, `gemm`, `recurrent` |
| 100 | Blackwell (data center) | yes | none: chosen by heuristic |
| 120 | Blackwell (RTX 50) | yes | `conv1d`, `fmha`, `gemm`, `scaled_mm`, `scaled_mm_fp8` |
<!-- /generated:gpus -->

## A container

Needs the NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/),
and nothing else: the image carries the CUDA toolkit, the compilers and OASR.

```bash
docker run --gpus all --rm -p 127.0.0.1:8080:8080 -p 127.0.0.1:50051:50051 \
    -v oasr-cache:/cache ghcr.io/chiendb97/oasr:0.1.0 --ckpt-dir whisper-tiny
```

Arguments after the image name are `oasr-server`'s flags. Keep the `/cache`
volume: the compiled kernels and the downloaded checkpoints live there, and
without it every start compiles and downloads again.
[Deployment](deployment.md#a-container) has the rest.

## pip

```bash
pip install oasr-server              # the engine, the server and the CLI
pip install "oasr-server[all]"       # + audio, fused attention, client libraries
oasr doctor
```

**Not `pip install oasr`.** That is an unrelated project on PyPI; it does not
install this engine and it replaces the `oasr` command. The distribution is
`oasr-server`; the import is `oasr`.

Extras:

| Extra | Adds |
|---|---|
| `audio` | `soundfile`, `soxr`, `librosa`: reading audio files from Python |
| `attention` | The CuTeDSL compiler behind one of the two fused-attention lanes. It is the default lane on Ampere, Ada and the RTX 50 series, and without it attention runs on PyTorch there |
| `serving` | `httpx`, `websockets`: what `oasr transcribe` and `oasr.client` reach a server with, and the benchmark scripts |
| `wfst` | `k2` and `kaldilm`, for building a WFST decoding graph and exporting it to the `.img` the decoder reads. Decoding with an `.img` needs neither; an `HLG.pt` given as `fst_path` is exported when the engine first uses it, which needs `k2` |
| `kaldifeat` | The opt-in kaldifeat feature backend (compiles from source) |
| `all` | `audio`, `attention` and `serving` |

### The first run compiles

The CUDA kernels are not in the wheel. Each kernel family is compiled for your
GPU the first time it is used, which takes from seconds to a few minutes, and
cached in `~/.cache/oasr/jit` (`OASR_JIT_DIR` moves it). A first start can take
several minutes; the log names each module as it builds
(`compiling CUDA kernel module ...`). Later starts load the cache.

The cache is keyed by the kernel sources, the compiler flags, the toolchain and
the GPU architecture, so an upgrade or a different GPU compiles again. Treat it
as belonging to one machine, or to one container image: a cache copied to a
machine whose toolchain is installed elsewhere is not reused.

## From source

For development:

```bash
git clone https://github.com/chiendb97/oasr.git && cd oasr
git submodule update --init          # 3rdparty/cutlass, which the kernels include
pip install "torch>=2.12,<2.13"      # first: the _C extension builds against it
pip install -e ".[all]"
```

This needs, beyond the list above: CMake 3.18 or newer, a Rust toolchain and
`protobuf-compiler`. The build compiles no GPU code, so there is no architecture
to choose: the kernels are compiled for your GPU on first use, as with `pip`.

Each [release](https://github.com/chiendb97/oasr/releases) also attaches
`oasr-X.Y.Z-src.tar.gz`, which includes the CUTLASS headers that GitHub's own
source archives leave out.

## Check it

```bash
oasr doctor
oasr-server --ckpt-dir whisper-tiny
```

and, from another shell, `oasr transcribe some-audio.mp3`. The
[quickstart](quickstart.md) continues from here; if something fails,
[troubleshooting](troubleshooting.md) is organized by what you see.
