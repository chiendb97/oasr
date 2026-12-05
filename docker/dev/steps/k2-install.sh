#!/usr/bin/env bash
# Build step of docker/Dockerfile.dev (stage `dev`), run as root: k2 into
# /opt/venv and its source tree to /opt/k2-src, when the k2 stage built them
# (WITH_K2=1).  With WITH_K2=0 the directory is empty and this does nothing.
#
#     k2-install.sh DIR                   the k2 stage's /out: wheels/, k2-src/
# Input: DEV_UID.
set -euo pipefail
: "${DEV_UID:?}"
out=${1:?usage: k2-install.sh DIR}

if [ ! -d "${out}/wheels" ]; then
    echo "no k2 (WITH_K2=0)"
    exit 0
fi

UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 \
    uv pip install --python /opt/venv/bin/python --no-deps "${out}"/wheels/k2-*.whl
cp -a "${out}/k2-src" /opt/k2-src
# Only the files this step added are handed over: a recursive chown of the
# venv would copy all of it into this layer.
find /opt/venv -uid 0 -exec chown "${DEV_UID}:0" {} + -exec chmod go=u {} +
/opt/venv/bin/python -c "import importlib.metadata as m, k2; print('k2', m.version('k2'))"
