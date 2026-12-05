#!/usr/bin/env bash
# Build step of docker/Dockerfile.dev (stage `k2-build`, WITH_K2=1 only), run as
# root: a k2 wheel in /out/wheels, built against the venv's torch, and k2's
# source tree in /out/k2-src.
#
# The source tree is kept because OASR_USE_K2=1 builds compile against k2's
# internal headers, and setup.py looks for them in /opt/k2-src (k2-install.sh
# puts it there).  Its build directory and git metadata are not kept.
#
# Inputs: K2_REPO, K2_REF (a commit), K2_JOBS (nvcc jobs).
set -euo pipefail
: "${K2_REPO:?}" "${K2_REF:?}" "${K2_JOBS:?}"

git init -q /out/k2-src
cd /out/k2-src
git remote add origin "${K2_REPO}"
git fetch -q --depth 1 origin "${K2_REF}"
git checkout -q FETCH_HEAD
K2_CMAKE_ARGS="-DCMAKE_BUILD_TYPE=Release -DK2_ENABLE_TESTS=OFF -DK2_ENABLE_BENCHMARK=OFF" \
    K2_MAKE_ARGS="-j${K2_JOBS}" \
    python -m pip wheel --no-build-isolation --no-deps -w /out/wheels .
cd /
rm -rf /out/k2-src/build /out/k2-src/.git
