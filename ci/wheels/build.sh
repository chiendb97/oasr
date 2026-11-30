#!/bin/bash
# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
#
# Build oasr-server's PyPI wheels from its sdist, inside the manylinux image:
#
#   docker run --rm -v "$PWD:/src:ro" -v "$PWD/dist:/dist" \
#     -e OASR_SDIST=/dist/oasr_server-0.1.0.tar.gz -e PYTHONS="3.12" \
#     quay.io/pypa/manylinux_2_28_x86_64:2026.11.21-1 bash /src/ci/wheels/build.sh
#
# Wheels land in $OUT (default: the sdist's directory), one per Python in
# $PYTHONS, repaired by auditwheel and checked by ci/wheels/check_wheel.py.
#
# Why each piece is here:
# * manylinux_2_28 (glibc 2.28): oasr._core built on a current distro required
#   GLIBC_2.39, and PyTorch's own wheels are manylinux_2_28 -- nothing older
#   could run them anyway.
# * Four CUDA toolkit packages, although oasr._C compiles no device code:
#   CMakeLists.txt declares the CUDA language (nvcc), and torch's exported CMake
#   targets name cudart, the driver stub and nvrtc as link libraries of _C.
#   --as-needed then drops all three from _C, so nothing from the toolkit ends
#   up in the wheel.  The other math libraries are not needed: the full set
#   these four replaced was 4.2 GB installed, these are 0.85 GB.
# * torch itself, installed --no-deps: only its headers, its CMake config and the
#   libraries _C links against.  _C is tied to this torch minor (pyproject pins
#   it), and auditwheel is told never to vendor libtorch.
# * protoc and a Rust toolchain for oasr._core (setuptools-rust; tonic's build.rs).
set -euo pipefail

: "${OASR_SDIST:?set OASR_SDIST to the sdist to build from}"
PYTHONS=${PYTHONS:-"3.10 3.11 3.12 3.13"}
OUT=${OUT:-$(dirname "$OASR_SDIST")}
CUDA_VERSION=${CUDA_VERSION:-13.0}
# The torch the wheels are built against: the pyproject pin's minor, PyPI's
# CUDA 13 build.  A patch release keeps the C++ ABI.
TORCH_SPEC=${TORCH_SPEC:-torch==2.12.1}
RUST_TOOLCHAIN=${RUST_TOOLCHAIN:-1.95.0}
PROTOC_VERSION=31.1
PROTOC_SHA256=96553041f1a91ea0efee963cb16f462f5985b4d65365f3907414c360044d8065
WORK=${WORK:-/tmp/oasr-wheels}

log() { echo "== $(date -u +%H:%M:%S) $*"; }

install_toolchain() {
    local v=${CUDA_VERSION/./-}
    if [ ! -x "/usr/local/cuda-$CUDA_VERSION/bin/nvcc" ]; then
        log "CUDA $CUDA_VERSION: nvcc, and what torch's CMake targets link"
        dnf config-manager --add-repo \
            https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo
        # openssl-devel: openssl-sys is in oasr._core's graph (via the Prometheus
        # exporter's hyper-tls); it needs the headers, and nothing ends up linked.
        dnf install -y -q --setopt=install_weak_deps=False \
            "cuda-nvcc-$v" "cuda-cudart-devel-$v" "cuda-nvrtc-devel-$v" "cuda-driver-devel-$v" \
            openssl-devel
        dnf clean all -q
    fi
    if ! command -v protoc >/dev/null; then
        log "protoc $PROTOC_VERSION"
        curl -sSfL -o /tmp/protoc.zip \
            "https://github.com/protocolbuffers/protobuf/releases/download/v$PROTOC_VERSION/protoc-$PROTOC_VERSION-linux-x86_64.zip"
        echo "$PROTOC_SHA256  /tmp/protoc.zip" | sha256sum -c -
        python3 -c "import zipfile; zipfile.ZipFile('/tmp/protoc.zip').extractall('/usr/local')"
        chmod +x /usr/local/bin/protoc
    fi
    if [ ! -x "$HOME/.cargo/bin/cargo" ]; then
        log "Rust $RUST_TOOLCHAIN"
        curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal \
            --default-toolchain "$RUST_TOOLCHAIN"
    fi
}

build_one() {
    local version=$1 tag py raw
    tag=cp${version/./}
    py=/opt/python/$tag-$tag/bin/python
    [ -x "$py" ] || { echo "no CPython $version in this image ($py)" >&2; exit 1; }
    raw=$WORK/raw-$tag
    rm -rf "$raw" && mkdir -p "$raw"

    log "$tag: build dependencies and $TORCH_SPEC"
    "$py" -m pip install -q --root-user-action=ignore \
        "setuptools>=77.0" "setuptools-rust>=1.10" wheel "cmake>=3.18" "pybind11>=2.10" ninja
    "$py" -m pip install -q --root-user-action=ignore --no-deps "$TORCH_SPEC"

    log "$tag: wheel from $(basename "$OASR_SDIST")"
    # From the sdist alone, so the sdist is proven complete.  CARGO_TARGET_DIR is
    # shared, so the second Python rebuilds only the PyO3 half of the graph.
    (cd "$WORK" && OASR_WHEEL_BUILD=1 CARGO_TARGET_DIR="$WORK/cargo-target" \
        CARGO_PROFILE_RELEASE_STRIP=debuginfo \
        "$py" -m pip wheel -q --no-deps --no-build-isolation -w "$raw" "$OASR_SDIST")

    log "$tag: auditwheel repair"
    # libtorch and its CUDA libraries come from the user's torch, never from this
    # wheel: vendoring them would load a second copy beside torch's own.
    local torch_lib
    torch_lib=$("$py" -c 'import os, sysconfig; print(os.path.join(sysconfig.get_paths()["platlib"], "torch", "lib"))')
    LD_LIBRARY_PATH="$torch_lib:/usr/local/cuda-$CUDA_VERSION/lib64:${LD_LIBRARY_PATH:-}" \
        auditwheel repair --plat manylinux_2_28_x86_64 --only-plat -w "$OUT" \
        --exclude 'libtorch*.so' --exclude 'libc10*.so' --exclude 'libcudart.so.*' \
        "$raw"/*.whl
}

main() {
    export PATH="$HOME/.cargo/bin:/usr/local/cuda-$CUDA_VERSION/bin:$PATH"
    export CUDA_HOME=/usr/local/cuda-$CUDA_VERSION
    mkdir -p "$WORK" "$OUT"
    install_toolchain
    log "nvcc $(nvcc --version | grep -o 'V[0-9][0-9.]*'), $(protoc --version), $(rustc --version)"
    for version in $PYTHONS; do
        build_one "$version"
    done
    log "built:"
    ls -l "$OUT"/*manylinux*.whl
}

main "$@"
