# Development image

`docker/Dockerfile.dev` builds the environment OASR is developed, tested, profiled and
debugged in: the CUDA 13 toolkit, the locked Python environment, Rust, and the tools around
them. It holds **no OASR**. The checkout, datasets and checkpoints are mounted when the
container starts, so changing the code never means rebuilding the image; the image changes
only when its own inputs do. The same image is meant to serve Kubernetes and Slurm.

It is not the release image. `docker/Dockerfile` installs the published `oasr-server` wheel
to serve it (see [Releasing](releasing.md)).

## What is in it

| Component | Version | Pinned by |
|---|---|---|
| Base | `nvidia/cuda:13.0.2-devel-ubuntu24.04`: nvcc, the toolkit headers, `cuda-gdb`, `compute-sanitizer`, Nsight Compute (`ncu`), `cuobjdump`, `nvdisasm`. A tool the base lacks is installed from its CUDA repository, and the build fails if one is still missing | `BASE_IMAGE` |
| Python | Ubuntu 24.04's 3.12, in a virtual environment at `/opt/venv` | the base |
| Python packages | torch 2.12.1 (CUDA 13.0), the CuTeDSL 4.9.0, `apache-tvm-ffi` 0.1.10, every `[all]` extra, transformers, the build backends, CI's lint, test and docs toolchain at CI's pins, the release checks (`build`, `twine`, `check-wheel-contents`, `auditwheel`), `modal` for the Modal GPU matrix, `pytest-xdist`, `pre-commit`, `ipython`, `debugpy`, and the profilers `py-spy`, `pyinstrument`, `memray`, `line_profiler` (`kernprof`) and `nvtx` | [`docker/dev/requirements.txt`](../docker/dev/requirements.txt), hash-checked |
| uv | 0.13.8 | `UV_VERSION` |
| torchaudio | 2.11.0, built from source against that torch (CPU ops), as CI builds it | `TORCHAUDIO_REF` |
| Rust | 1.100.1, with `rustfmt`, `clippy` and `rust-src`; `cargo-deny` 0.22.2 and `cargo-about` 0.9.3 as `lint.yml` pins them | `RUST_VERSION`, `CARGO_*_VERSION` + sha256 |
| Node.js | 26 LTS, for agent CLIs and editor servers; none is installed | `NODE_VERSION` + sha256 |
| Nsight Systems | the `nsys` CLI | `NSYS_PACKAGE` |
| grpcurl | 1.9.4, for the gRPC API ([Serving](serving.md)) | `GRPCURL_VERSION` + sha256 |
| CUTLASS | the headers of the commit `3rdparty/cutlass` pins, at `/opt/cutlass` | `CUTLASS_REF` |
| k2 | optional, built against the image's torch | `WITH_K2=1`, `K2_REF` |
| Build and edit | git, git-lfs, gh, ripgrep, fd, jq, bc, tmux, vim, ccache, protoc with the well-known types (`libprotobuf-dev`), clang-format, clangd, shellcheck, ffmpeg, tini, sudo | Ubuntu 24.04 |
| Debugging | gdb, gdbserver, valgrind (with `libc6-dbg`), elfutils (`eu-stack`), patchelf, strace, ltrace, lsof; `gdb-attach` and `py-spy-attach`, copies carrying `CAP_SYS_PTRACE` (see [Without root](#without-root)) | Ubuntu 24.04 |
| Performance analysis | `perf` (linux-tools), sysstat (`pidstat`, `mpstat`, `iostat`), hwloc (`lstopo-no-graphics`, `hwloc-bind`), `lspci`, numactl, GNU `time`, hyperfine, stress-ng, htop, nvtop | Ubuntu 24.04 |

Python is the part that decides OASR's numerics, so it is locked to the byte:
[`requirements.in`](../docker/dev/requirements.in) names the direct dependencies and the
pins CI shares (`requirements-dev.txt`, `requirements-docs.txt`, the numpy that
`ci/mypy-requirements.txt` takes the mypy ratchet's counts with). `docker/dev/lock.sh`
compiles it into `requirements.txt`, which pins every transitive package with its hashes,
and the image installs that file with `--require-hashes`. Every binary fetched from
elsewhere is pinned by version and checksum, except uv, which comes from its image's
version tag, and Nsight Systems, a pinned package from a repository whose signing key is
checked against a fingerprint. Ubuntu's own packages are deliberately left unpinned, so a
rebuild picks up their security fixes.

## Layout

| Path | What it is |
|---|---|
| `/workspace` | The working directory, and where to mount a checkout (`/workspace/oasr`) |
| `/data`, `/models` | Conventional mount points for datasets and checkpoints |
| `/cache` | Everything written at run time: compiled kernels (`OASR_JIT_DIR=/cache/oasr/jit`), `HF_HOME`, Triton's, Inductor's and the CUDA driver's caches, the crate registry (`CARGO_HOME=/cache/cargo`, whose `bin/` is last on `PATH` for `cargo install`), and through `XDG_CACHE_HOME` pip, uv, ccache, pre-commit and torch hub. **Mount a persistent volume here**: the kernel cache alone saves tens of minutes of nvcc per GPU architecture on the next container, and without it every restart downloads every crate again |
| `/tmp/oasr-cargo-target` | `CARGO_TARGET_DIR`. It is not under `/cache` because rustc's build-script probes fail on NFS, where checkouts and cache volumes often live. On a platform that wipes `/tmp` with the container, point it at persistent storage that is not NFS, if there is any, or the Rust half of `pip install -e .` rebuilds from scratch after each restart |
| `/opt/venv` | The Python environment, first on `PATH` after `~/.local/bin` |
| `/opt/rust`, `/opt/node`, `/opt/cutlass` | The toolchains (rustup's proxies are on `PATH`; the crate registry is in `/cache`), and the fallback CUTLASS headers |
| `/etc/oasr-dev/` | `build-info` (image version, commit, base image, and the CUDA, Python, torch, Rust and Node.js versions) and `requirements.freeze.txt`: record them with any result you mean to reproduce. Also `bashrc.sh`, the interactive shells' setup |

The image runs as `dev` (UID/GID 1000) under `tini`, but any UID can run it: `/opt/venv`,
`/opt/rust`, `/cache`, `/workspace` and the home directory are writable by every UID, so
`pip install -e .`, the kernel cache, `cargo` and `npm install -g` work for whoever the
container runs as, with or without group 0. The build fails if a directory in those trees,
or a file its owner can write, is not. Directories under `/cache` are setgid to group 0,
and shells run with `umask 002`, so UIDs that share group 0 also share what they write
there. `USER` and `LOGNAME` are set, so `getpass.getuser()` (which `torch.compile` calls)
works for a UID with no passwd entry.

The entrypoint sets `umask 002`, gives such a UID a passwd entry when it runs with group 0,
then hands over to the CUDA image's entrypoint, which checks the driver and runs the
command, `bash` by default. Nothing else depends on it, because some platforms replace it
(a Kubernetes job runner as PID 1). The environment is in the image's `ENV`, and
interactive shells source `/etc/oasr-dev/bashrc.sh`. That script sets the umask, puts
`$HOME/.local/bin` on `PATH` when the platform chose another `HOME`, and warns at once when
the JIT cache, `/cache`, `CARGO_HOME` or the venv is not writable (`OASR_DEV_QUIET=1`
silences it). Otherwise the first sign would be every JIT kernel failing with a
`PermissionError`.

A mounted checkout is trusted by git whoever owns it (`safe.directory`). `dev` has
passwordless sudo where the host allows it, but nothing in the workflow needs it; see
[Without root](#without-root).

## Working with a mounted checkout

These are what make the image usable without a rebuild; the workflow around it is up to you.

- **Install the checkout once per container**:
  `cd /workspace/oasr && pip install --no-build-isolation --no-deps -e .`. This builds
  `oasr._C` and `oasr._core` against the image's torch. `--no-build-isolation` uses the
  build backends already in `/opt/venv`, and `--no-deps` keeps pip from re-resolving the
  locked torch. With `/cache` mounted and ccache warm, a re-install takes well under a
  minute.
- **After an edit:** a Python change needs nothing. A change to a kernel, under `csrc/` or
  `include/`, needs nothing either: the next process that calls it rebuilds it. A change to
  the C++ of `oasr._C` or to the Rust in `rust/` needs the `pip install -e .` again.
- **One checkout per environment.** The extensions are written into the source tree
  (`oasr/_C*.so`, `oasr/_core*.so`), and `_C` links this image's torch. A checkout shared
  with a host environment built against a different torch is rebuilt by whichever side
  installed last, and breaks the other. Give the cluster its own clone or worktree.
- **CUTLASS:** the JIT reads `3rdparty/cutlass`. If the clone has no submodule, run
  `git submodule update --init`, or `ln -s /opt/cutlass 3rdparty/cutlass` in place of the
  empty directory.
- **Test assets:** `set -a; source .env; set +a` works as it does on a host (AGENTS.md rule
  8), provided the paths in `.env` exist inside the container. Mount the data at the same
  paths, or keep a container-specific env file.

## Without root

Many hosts give no way to become root inside a container: rootless Podman, Apptainer,
`docker run --user`, or Kubernetes with `allowPrivilegeEscalation: false`. The image is built
for them. Every system package is installed at build time, and nothing a session writes
needs more than the UID it runs as. A package the lock lacks goes into `/opt/venv` with
`pip install`, a tool into `~/.local/bin` (`uv tool install`, `npm install -g`), a Rust tool
into `/cache/cargo/bin` (`cargo install`), and another Python with `uv python install`.

What the image cannot change is what the container runtime and the host allow: signals,
ptrace, perf events, GPU performance counters. A Kubernetes pod can deny all four while
everything else works. Find out where you stand with:

```bash
oasr-dev-validate --runtime
```

It probes each one without anything that could hang, and reports each as `ok`, `info` or
`warn`.

### Running it as yourself

| Runtime | How |
|---|---|
| Docker | `docker run --user "$(id -u):$(id -g)" ...`. Files the container writes into a mount are then yours. Add `--group-add 0` to also get a passwd entry, which `whoami` and `ssh` (a git remote over SSH) need |
| Podman, rootless | `podman run --userns=keep-id ...` runs as your UID, with a passwd entry. Without it, the container's `dev` maps to one of your subordinate UIDs and cannot write your mounts |
| Kubernetes | `runAsUser: <uid>`, with any `runAsGroup`. Group 0 (`runAsGroup` unset, or `supplementalGroups: [0]`) only adds the passwd entry, where the image's entrypoint runs, and shares what is written under `/cache` |
| Apptainer | The image is read-only. Bind a writable directory over `/cache` (`--bind ~/.cache/oasr-dev:/cache`), and add `--writable-tmpfs` for `pip install -e .`, which writes into `/opt/venv` |
| enroot / pyxis | Runs as your UID in a writable copy of the image |

**Mount a volume at `/cache`** on any platform that discards the container's disk on a
restart. Without it, every restart recompiles every JIT kernel and downloads every crate
again. The volume's root must be writable by the UID: Kubernetes' `fsGroup` does that on
volume types that support it. NFS is fine for `/cache`. It is not fine for
`CARGO_TARGET_DIR`, which is why that stays in `/tmp`.

### What works with nothing granted

All of these need neither ptrace, signals between processes, nor perf events:

- Building, testing and benchmarking: `pip install -e .`, the JIT, `pytest`, `cargo build`,
  `cargo test`, `benchmarks/run.py`. The few tests that stop a subprocess are the exception
  (see the table below).
- Profiling inside the process: `torch.profiler` (a CUPTI trace of every kernel),
  `pyinstrument`, `memray run`, `kernprof`, NVTX ranges (`nvtx`, `torch.cuda.nvtx`).
- Debugging: `compute-sanitizer`, `valgrind`, `debugpy`, `faulthandler`
  (`python -X faulthandler`, or `faulthandler.dump_traceback_later` for a hang).

### What the runtime or the host has to allow

Each tool here is installed, and each fails without its permission. The table gives the
symptom so you can recognise it, and the fix, which only the cluster or host administrator
can apply.

| Symptom | Cause | Fix |
|---|---|---|
| `kill`, `Popen.terminate()` and `timeout` fail with `Permission denied` (`EACCES`), even on your own child. Three tests in `tests/kernels/test_jit.py` and three of `oasr-serve`'s launcher tests fail for this alone, and a server that `tests/engine/test_server_e2e.py` or a benchmark started cannot be stopped | AppArmor. containerd's default profile lets processes signal only peers with the same label, and a `kubectl exec` shell can carry a stacked label that fails the match | Kubernetes: `appArmorProfile: {type: Localhost, localhostProfile: oasr-dev}` with [`docker/dev/apparmor-oasr-dev`](../docker/dev/apparmor-oasr-dev) loaded on the node, or `type: Unconfined`. Docker: `--security-opt apparmor=unconfined` |
| gdb and cuda-gdb print `ptrace: Permission denied`, py-spy says "Permission Denied", nsys prints `Failed to resume the process` (most likely the same cause), and **strace hangs for good**, beyond `timeout` and `kill` when signals are denied too. Do not run strace there | The same AppArmor rule, for ptrace | The same profile |
| gdb warns `Error disabling address space randomization: Operation not permitted` | seccomp refuses `personality()` | Harmless: gdb carries on with ASLR on |
| `perf` fails; nsys prints `CPU IP/backtrace sampling will be disabled` | The host's `kernel.perf_event_paranoid` above 2, or a seccomp profile without `perf_event_open` (the runtime default allows it only with `CAP_PERFMON`) | The host at 2 or below (user space only), and `seccompProfile: {type: Unconfined}` or a Localhost profile that allows the call. Docker: `--cap-add PERFMON`. Use `nsys -s none` meanwhile |
| `ncu` prints `ERR_NVGPUCTRPERM`, **and the program still runs to the end**, so a script sees success with no data. nsys `--gpu-metrics-devices` says "Insufficient privilege" | The driver reserves GPU counters for administrators (`RmProfilingAdminOnly: 1` in `/proc/driver/nvidia/params`) | The host only: the driver option `NVreg_RestrictProfilingToAdminUsers=0`, then reload the driver. A capability inside the container does not help |
| `py-spy dump --pid`, `gdb -p` and `memray attach` refused on a process you did not start | `kernel.yama.ptrace_scope=1`: only descendants may be traced | Start the program under the tool (`py-spy record -- python ...`, `gdb --args ...`, `memray run ...`). Or use `py-spy-attach` and `gdb-attach`, which carry `CAP_SYS_PTRACE` as a file capability: they need `allowPrivilegeEscalation: true` and `capabilities.add: [SYS_PTRACE]` (Docker: `--cap-add SYS_PTRACE`), and nothing else does. Or the host at `ptrace_scope=0` |
| `nvidia-smi -lgc` refused | Clock locking needs root on the host | Interleave the arms and report a σ, as [Benchmarks](benchmarks.md) asks anyway |
| `oasr-server --gpus 0,1` stops with `device 1 does not exist; 1 visible` | One GPU in the container | Request two or more. The launcher's tests need only one |
| Many open sockets (`oasr-server` under load) fail | The hard `nofile` limit | `--ulimit nofile=65536:65536`; `ulimit -n` can be raised only up to the hard limit |
| No core file | The host's `kernel.core_pattern`, often a pipe to the host's collector | Debug live with `gdb --args` |
| Processes that share tensors fail | Docker gives `/dev/shm` 64 MB | `--shm-size=16g`; a memory-backed `emptyDir` in Kubernetes |

In a Kubernetes pod, all of this is the container's `securityContext` plus two volumes:

```yaml
spec:
  securityContext:
    runAsUser: 1001                  # your UID; any runAsGroup works
    fsGroup: 0                       # the /cache volume writable by group 0
    fsGroupChangePolicy: OnRootMismatch
  containers:
    - name: dev
      securityContext:
        appArmorProfile:             # signals and ptrace
          type: Localhost            # docker/dev/apparmor-oasr-dev, loaded on the node
          localhostProfile: oasr-dev
        seccompProfile:              # perf events
          type: Unconfined
        # Only for gdb-attach / py-spy-attach; leave out otherwise.
        allowPrivilegeEscalation: true
        capabilities:
          drop: [ALL]
          add: [SYS_PTRACE]
      volumeMounts:
        - { name: cache, mountPath: /cache }
        - { name: dshm, mountPath: /dev/shm }
  volumes:
    - name: cache
      persistentVolumeClaim: { claimName: oasr-dev-cache }
    - name: dshm
      emptyDir: { medium: Memory, sizeLimit: 16Gi }
```

Kubernetes before 1.30 takes the AppArmor profile as the annotation
`container.apparmor.security.beta.kubernetes.io/dev: localhost/oasr-dev`. Pod Security
Admission's `baseline` level admits a Localhost AppArmor profile, but not an `Unconfined`
seccomp profile or `SYS_PTRACE`. The namespace then needs
`pod-security.kubernetes.io/enforce: privileged`, or a Localhost seccomp profile and no
`*-attach` copies. The Docker equivalent is
`docker run --gpus all --user "$(id -u):$(id -g)" --security-opt apparmor=unconfined --security-opt seccomp=unconfined -v oasr-dev-cache:/cache --shm-size=16g ...`.

The host settings, which neither the image nor the pod can override:

```bash
# GPU performance counters (ncu, nsys GPU metrics); reload the driver afterwards
echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-profiling.conf
# perf events (perf, nsys CPU sampling)
echo 'kernel.perf_event_paranoid = 2' | sudo tee /etc/sysctl.d/90-perf.conf && sudo sysctl --system
# the AppArmor profile, where the pod names it
sudo install -m 0644 docker/dev/apparmor-oasr-dev /etc/apparmor.d/oasr-dev
sudo apparmor_parser -r -W /etc/apparmor.d/oasr-dev
# optional: attach to any of your own processes, node-wide
echo 'kernel.yama.ptrace_scope = 0' | sudo tee /etc/sysctl.d/90-ptrace.conf && sudo sysctl --system
```

On a node managed by the GPU Operator, the driver option goes into the ConfigMap that
`ClusterPolicy.spec.driver.kernelModuleConfig.name` names. Run `oasr-dev-validate --runtime`
again once the changes are in.

## Building

You need Docker 23 or newer (BuildKit is the default builder) and room for the base image
(about 4 GB compressed), the Python environment (about 6.3 GB installed) and the build
cache; leave 50 GB free. The image is `linux/amd64` only. The build context is the
repository root, but [`.dockerignore`](../.dockerignore) is an allow-list, so only the files
the Dockerfile reads (under `docker/dev/`) are sent. Run from the repository root:

```bash
docker build -f docker/Dockerfile.dev -t oasr-dev:local .
```

Build arguments (`--build-arg NAME=value`):

| Argument | Default | Purpose |
|---|---|---|
| `DEV_UID`, `DEV_GID` | `1000`, `1000` | The default user's IDs. Any UID can run the image (see [Without root](#without-root)); set these to `$(id -u)` and `$(id -g)` only so that a container started without `--user` writes files you own |
| `WITH_K2` | `0` | `1` adds k2. It is a CUDA build of about half an hour, controlled by `K2_JOBS` (default 16 nvcc jobs, a few GiB of memory each) |
| `NSYS_PACKAGE` | `nsight-systems-cli-2026.5.1` | Empty skips Nsight Systems |
| `RUST_VERSION` | `1.100.1` | CI lints with whatever stable is current. Move this when clippy starts disagreeing with CI |
| `BASE_IMAGE` | `nvidia/cuda:13.0.2-devel-ubuntu24.04` | Another CUDA **13** devel image only: the locked torch wheels are built for CUDA 13 |
| `IMAGE_VERSION`, `VCS_REF` | `dev`, `unknown` | Recorded in `/etc/oasr-dev/build-info` and the OCI labels; see [Tags](#tags) |

When you change the Python environment, edit `docker/dev/requirements.in` (or the
`requirements-*.txt` files it includes), run `docker/dev/lock.sh`, and commit both files.
Without `--upgrade` the lock keeps every existing pin and changes only what the edit asks
for. `docker/dev/lock.sh --upgrade` refreshes every package `requirements.in` does not pin.
Moving to a new torch is one change across several places: the torch and torchcodec pins,
`BASE_IMAGE`'s CUDA, `pyproject.toml`'s `torch>=2.12,<2.13`, the version
`docker/dev/validate.sh` expects, and possibly `TORCHAUDIO_REF`. `CUTLASS_REF` follows the
submodule (`git ls-tree HEAD 3rdparty/cutlass`).

Each `RUN` runs one script of [`docker/dev/steps/`](../docker/dev/steps/), and the script's
header says what the step does and why. A step bind-mounts only its own script, so editing
`grpcurl.sh` rebuilds that step and the ones after it, not the package install before it.
Versions and checksums stay in the Dockerfile as `ARG`s, and the scripts read them from
their environment. Each script names its inputs at the top and stops at once if its stage
did not declare one. For a new step, add a script, a `RUN` that mounts it, and the `ARG`s
it needs in that stage; `.dockerignore` already admits the directory.

## Validating

The image carries its own check, `oasr-dev-validate`. It works in tiers, and exits non-zero
if any check fails. `--runtime` adds warnings only, because what it probes is not the
image's to change:

```bash
# The image: tools on PATH, the Python environment and its imports, nvcc and cargo
# building, the user, the writable directories.  No GPU needed.
docker run --rm oasr-dev:local oasr-dev-validate

# + what the runtime and the host allow: signals, ptrace, perf events, GPU counters,
# /dev/shm (see "Without root").  Run it where you will work, not only here.
docker run --rm oasr-dev:local oasr-dev-validate --runtime

# + the GPU: the driver, torch running a GEMM, a kernel nvcc builds and runs.
docker run --rm --gpus all oasr-dev:local oasr-dev-validate --gpu

# + a checkout: build it into the environment, import oasr, oasr._C and oasr._core from
# it, run oasr-server --help, and JIT-compile and test a kernel family.  This writes into the
# checkout, so give it a scratch copy rather than your working tree.
mkdir -p /tmp/oasr-validate && git archive HEAD | tar -x -C /tmp/oasr-validate
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
    -v /tmp/oasr-validate:/workspace/oasr -v oasr-dev-cache:/cache \
    oasr-dev:local oasr-dev-validate --gpu --source /workspace/oasr --install --smoke
rm -rf /tmp/oasr-validate
```

`--user "$(id -u):$(id -g)"` runs the container as the owner of the scratch copy, so it can
write there. It is also the strictest of the [Without root](#without-root) cases, a UID and
GID the image never saw: everything must still be writable, and the missing passwd entry is
a warning. Add `--group-add 0` to check the entry the entrypoint writes too. Without
`--install`, `--source` only inspects the checkout. In the scratch copy,
`--install` replaces the empty `3rdparty/cutlass` with a link to `/opt/cutlass`.

## Tags

The image is versioned by its **environment**, not by OASR's release number: one OASR commit
runs in many images, and one image runs many commits. Rebuild it when `docker/Dockerfile.dev`,
`docker/dev/` or the lock changes, and now and then for Ubuntu's security fixes. Never
rebuild it for a code change.

| Tag | Example | Moves | Use it for |
|---|---|---|---|
| `<date>-<commit>` | `2026.12.01-9bd88b7` | never | Job specs, papers, bug reports: anything that must mean the same image tomorrow |
| `<date>-<commit>-k2` | `2026.12.01-9bd88b7-k2` | never | The same, with `WITH_K2=1` |
| `cu<CUDA>-torch<torch>` | `cu13.0-torch2.12` | yes | The newest image of one stack |
| `latest` | | yes | Interactive use only |

`<date>` is the build day (UTC), so tags sort by age. `<commit>` is the commit whose
`docker/` built the image, which tells you which Dockerfile and lock went into it. Rebuilding
the same commit later gives a new date, so a tag is never overwritten. Where exactness
matters most, pin the digest that the push prints (`oasr-dev@sha256:…`); a digest cannot
move at all.

```bash
NAMESPACE=<your Docker Hub user or organisation>
REPO=docker.io/$NAMESPACE/oasr-dev
# The tag names a commit, so the image's inputs must be committed.
git diff --quiet HEAD -- docker/Dockerfile.dev docker/dev .dockerignore \
    || { echo "commit docker/ first: the tag would not describe the image" >&2; exit 1; }
VERSION=$(date -u +%Y.%m.%d)-$(git rev-parse --short=7 HEAD)
STACK=cu13.0-torch2.12

docker build -f docker/Dockerfile.dev \
    --build-arg IMAGE_VERSION="$VERSION" --build-arg VCS_REF="$(git rev-parse HEAD)" \
    -t "$REPO:$VERSION" -t "$REPO:$STACK" -t "$REPO:latest" .
docker run --rm --gpus all "$REPO:$VERSION" oasr-dev-validate --gpu
docker run --rm "$REPO:$VERSION" cat /etc/oasr-dev/build-info
```

If the stack in `build-info` is not the one in `$STACK`, fix `$STACK` before pushing. For a
k2 build, add `--build-arg WITH_K2=1` and the `-k2` suffix to all three tags.

## Publishing to Docker Hub

Sign in with a personal access token, not your password. Create one under Docker Hub,
*Account settings → Personal access tokens*, with *Read & Write* scope, and pipe it in so it
never reaches the shell history:

```bash
read -rsp "Docker Hub token: " DOCKERHUB_TOKEN; echo
printf '%s' "$DOCKERHUB_TOKEN" | docker login docker.io -u "$NAMESPACE" --password-stdin
unset DOCKERHUB_TOKEN

docker push "$REPO:$VERSION"
docker push "$REPO:$STACK"
docker push "$REPO:latest"
docker inspect --format '{{index .RepoDigests 0}}' "$REPO:$VERSION"   # the digest to pin
```

Without a credential helper, `docker login` stores the token, base64-encoded but not
encrypted, in `~/.docker/config.json`. On a shared machine, configure one
(`docker-credential-pass` or `secretservice`), or run `docker logout` when you are done.

The first push uploads every layer. Later pushes upload only the layers that changed, and a
lock change rebuilds the Python environment layer, which is several GB. The first push also
creates the repository, with your account's default visibility. Public suits an image that
holds only open-source tools. If you make it private, the clusters will need pull
credentials.

## Before Kubernetes or Slurm

These belong to the deployment work that comes later, and are recorded here because the
image is built for them. [Without root](#without-root) has the pod's security context,
volumes and host settings:

- **The driver** must support CUDA 13.0 (R580 or newer). On data-center GPUs with an older
  long-term driver, the base image's CUDA forward-compatibility package may still work;
  `oasr-dev-validate --gpu` will tell you.
- **Prefer overriding `args` to `command`** (e.g. `["sleep", "infinity"]`): replacing
  `command` drops `tini`, which reaps orphaned processes, the passwd entry for an
  arbitrary UID, and the command's `umask 002`. Nothing else depends on the entrypoint, so
  a platform that runs its own PID 1 loses only those three.
- **Slurm**: enroot/pyxis imports `docker://docker.io/<namespace>/oasr-dev:<tag>` directly.
  Apptainer images are read-only: bind `/cache` and add `--writable-tmpfs`, as
  [Without root](#without-root) describes. Everything else writes only under `/cache`,
  `$HOME`, `/tmp` and the checkout.
