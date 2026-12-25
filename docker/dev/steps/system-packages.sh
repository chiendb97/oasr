#!/usr/bin/env bash
# Build step of docker/Dockerfile.dev (stage `system`), run as root: the OS
# packages, and the links and system-wide git settings that go with them.
#
# Every system package a session could want is installed here, at build time:
# many hosts give no way to become root at run time (rootless Podman,
# Apptainer, `docker run --user`, Kubernetes' allowPrivilegeEscalation: false),
# so whatever needs apt has to be in the image already.
#
# Unpinned on purpose: Ubuntu's packages take security fixes within a release.
# The lock file pins what decides OASR's numerics (Python), the base image the
# toolkit, and the Dockerfile's ARGs every binary fetched from elsewhere.
set -euo pipefail

packages=(
    # Python (Ubuntu 24.04's 3.12, the cp312 the wheels target) and the native
    # toolchain.  libssl-dev + pkg-config: for whatever a developer builds
    # beside OASR; its own Rust tree no longer links OpenSSL.  protoc: tonic's
    # build.rs; libprotobuf-dev holds the well-known
    # types rust/proto imports (google/protobuf/duration.proto), which
    # protobuf-compiler only recommends -- without it the gRPC crate, and with
    # it oasr._core, does not build.
    python3 python3-dev python3-venv
    build-essential ccache pkg-config libssl-dev protobuf-compiler libprotobuf-dev
    # Source control and transfer.
    git git-lfs gh openssh-client ca-certificates curl wget gnupg
    rsync unzip zip xz-utils zstd
    # Shell, search, editing.
    sudo bash-completion less vim nano tmux tree file jq ripgrep fd-find bc tzdata
    # Debugging, tracing, inspection.  cuda-gdb, compute-sanitizer, ncu,
    # cuobjdump and nvdisasm come with the base image (cuda-tools.sh checks);
    # nsys is nsys.sh's.  gdbserver: an IDE's remote debugging.  valgrind (with
    # libc6-dbg): the host side of oasr._C and oasr._core, and it needs no
    # ptrace.  elfutils: eu-stack, a hung process's native stacks.  patchelf:
    # the RUNPATH of oasr/_C*.so, oasr/_core*.so, a JIT module or a wheel.
    # libcap2-bin: setcap, for attach-tools.sh.
    gdb gdbserver valgrind elfutils patchelf libcap2-bin strace ltrace lsof psmisc procps
    iproute2 iputils-ping netcat-openbsd bind9-dnsutils
    # Host-side performance analysis: at small batch the engine is bound by the
    # CPU that issues its kernels.  perf (linux-tools, linked below); pidstat,
    # mpstat, iostat (sysstat); lstopo and hwloc-bind (CPU, NUMA, PCIe and GPU
    # topology); lspci; numactl; GNU time (`/usr/bin/time -v`, peak RSS);
    # hyperfine (an interleaved A/B of a command, with a σ); stress-ng (a loaded
    # host on purpose, as a co-tenant makes it).
    linux-tools-generic sysstat hwloc-nox pciutils numactl time hyperfine stress-ng
    htop nvtop
    # Format and lint: csrc/ (clang-format, clangd reads .clangd), shell.
    clang-format clangd shellcheck
    # FFmpeg's shared libraries, which torchcodec (torchaudio.load) loads.
    ffmpeg
    # PID 1 that reaps orphans; the primitives agent sandboxes build on.
    tini bubblewrap socat
)

apt-get update
apt-get install -y --no-install-recommends "${packages[@]}"
rm -rf /var/lib/apt/lists/*

# Ubuntu names fd `fdfind`.
ln -s /usr/bin/fdfind /usr/local/bin/fd

# Ubuntu's /usr/bin/perf runs the perf built for the *running* kernel, which in
# a container is the host's and is never installed here.  perf works across
# kernel versions, so run the one that is.
perfs=(/usr/lib/linux-tools-*/perf)
perf=$(printf '%s\n' "${perfs[@]}" | sort -V | tail -n 1)
[ -x "${perf}" ] || { echo "no perf binary under /usr/lib/linux-tools-*" >&2; exit 1; }
ln -s "${perf}" /usr/local/bin/perf
perf --version

git lfs install --system --skip-repo
# A mounted checkout is usually owned by another UID, and git refuses to
# operate on a repository it does not own unless told it is safe.
git config --system --add safe.directory '*'
