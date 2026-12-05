#!/usr/bin/env bash
# Build step of docker/Dockerfile.dev (stage `torchaudio`), run as root: a
# torchaudio wheel in /wheels, built against the locked torch.
#
# No torchaudio release loads against torch 2.12 (its last, 2.11, was built for
# 2.11), and the tests read audio and take oracles through it.  Built from
# source, CPU ops only, exactly as CI does (ci/modal_app.py); the build venv and
# the source tree are removed, so the wheel is all that leaves this stage.
#
#     torchaudio.sh REQUIREMENTS          the lock, for torch's and the build
#                                         tools' versions
# Input: TORCHAUDIO_REF.
set -euo pipefail
: "${TORCHAUDIO_REF:?}"
requirements=${1:?usage: torchaudio.sh REQUIREMENTS}

export UV_LINK_MODE=copy PATH=/opt/build/bin:${PATH}
uv venv --python /usr/bin/python3 /opt/build
# The locked torch and build tools only (-c: versions from the lock).
uv pip install --python /opt/build/bin/python -c "${requirements}" \
    torch numpy pip setuptools wheel cmake ninja

git clone --depth 1 --branch "${TORCHAUDIO_REF}" https://github.com/pytorch/audio.git /tmp/audio
cd /tmp/audio
USE_CUDA=0 BUILD_VERSION="${TORCHAUDIO_REF#v}" \
    python -m pip wheel --no-build-isolation --no-deps -w /wheels .
cd /
rm -rf /tmp/audio /opt/build
