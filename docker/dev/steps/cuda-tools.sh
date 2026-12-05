#!/usr/bin/env bash
# Build step of docker/Dockerfile.dev (stage `system`), run as root: the CUDA
# tools debugging and profiling rely on.
#
# The devel image ships them.  A different BASE_IMAGE that lacks one gets it
# from the CUDA repository the base configures, and the build fails rather than
# ship an image without it.
#
# Input: CUDA_VERSION, which every nvidia/cuda image sets.
set -euo pipefail
: "${CUDA_VERSION:?the base image sets no CUDA_VERSION}"

cuda=$(cut -d. -f1,2 <<<"${CUDA_VERSION}" | tr . -) # 13.0.2 -> 13-0
pkgs=()
command -v ncu >/dev/null || pkgs+=("cuda-nsight-compute-${cuda}")
for tool in cuda-gdb compute-sanitizer cuobjdump nvdisasm; do
    command -v "${tool}" >/dev/null || {
        pkgs+=("cuda-command-line-tools-${cuda}")
        break
    }
done
if [ ${#pkgs[@]} -gt 0 ]; then
    apt-get update
    apt-get install -y --no-install-recommends "${pkgs[@]}"
    rm -rf /var/lib/apt/lists/*
fi

for tool in nvcc ncu cuda-gdb compute-sanitizer cuobjdump nvdisasm; do
    command -v "${tool}" >/dev/null || {
        echo "no ${tool} in the base image" >&2
        exit 1
    }
done
