#!/usr/bin/env bash
# Build step of docker/Dockerfile.dev (stage `dev`), run as root: what this image
# is, for whoever has to reproduce a result made in it.  Writes
# /etc/oasr-dev/build-info and /etc/oasr-dev/requirements.freeze.txt.
#
# Inputs: BASE_IMAGE, IMAGE_VERSION, VCS_REF.
set -euo pipefail
: "${BASE_IMAGE:?}" "${IMAGE_VERSION:?}" "${VCS_REF:?}"

# UV_NO_CACHE: uv would otherwise create its cache, /cache/uv, owned by root.
# PYTHONDONTWRITEBYTECODE: nor may Python leave root-owned bytecode in the venv.
export UV_NO_CACHE=1 PYTHONDONTWRITEBYTECODE=1

mkdir -p /etc/oasr-dev
uv pip freeze --python /opt/venv/bin/python >/etc/oasr-dev/requirements.freeze.txt
{
    echo "image_version=${IMAGE_VERSION}"
    echo "vcs_ref=${VCS_REF}"
    echo "base_image=${BASE_IMAGE}"
    echo "cuda=$(nvcc --version | sed -n 's/.*release \([0-9.]*\),.*/\1/p')"
    echo "python=$(python -c 'import platform; print(platform.python_version())')"
    echo "torch=$(python -c 'import torch; print(torch.__version__)')"
    echo "rust=$(rustc --version | cut -d' ' -f2)"
    echo "node=$(node --version)"
} >/etc/oasr-dev/build-info
cat /etc/oasr-dev/build-info
