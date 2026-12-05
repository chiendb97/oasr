#!/usr/bin/env bash
# Build step of docker/Dockerfile.dev (stage `cutlass`), run as root: the
# headers of the CUTLASS commit 3rdparty/cutlass pins, at /opt/cutlass.
#
# A fallback for a checkout cloned without its submodule: about 30 MB, the two
# include roots oasr/jit/env.py reads, and the license.
#
# Input: CUTLASS_REF.
set -euo pipefail
: "${CUTLASS_REF:?}"

mkdir -p /opt/cutlass
curl -fsSL "https://github.com/NVIDIA/cutlass/archive/${CUTLASS_REF}.tar.gz" |
    tar -xz --strip-components=1 -C /opt/cutlass \
        "cutlass-${CUTLASS_REF}/include" \
        "cutlass-${CUTLASS_REF}/tools/util/include" \
        "cutlass-${CUTLASS_REF}/LICENSE.txt"
test -f /opt/cutlass/include/cutlass/version.h
