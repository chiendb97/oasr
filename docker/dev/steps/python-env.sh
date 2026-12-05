#!/usr/bin/env bash
# Build step of docker/Dockerfile.dev (stage `python`), run as root: the locked
# Python environment in /opt/venv, hash-checked, plus the torchaudio wheel.
#
#     python-env.sh REQUIREMENTS WHEELS   the lock, and the directory holding
#                                         the torchaudio stage's wheel
# Input: DEV_UID.
set -euo pipefail
: "${DEV_UID:?}"
requirements=${1:?usage: python-env.sh REQUIREMENTS WHEELS}
wheels=${2:?usage: python-env.sh REQUIREMENTS WHEELS}

export UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
uv venv --python /usr/bin/python3 /opt/venv
uv pip sync --python /opt/venv/bin/python --require-hashes "${requirements}"
uv pip install --python /opt/venv/bin/python --no-deps "${wheels}"/torchaudio-*.whl
/opt/venv/bin/python -c "
import torch, torchaudio, torchaudio.compliance.kaldi
print('torch', torch.__version__, 'cuda', torch.version.cuda, '| torchaudio', torchaudio.__version__)"
uv pip check --python /opt/venv/bin/python

# Writable at run time by any UID: `pip install -e .` registers the checkout
# here, and a package the lock lacks can be added without root.  In this step,
# not a later one: a metadata change in another layer would copy every file of
# the venv (torch included) into it.
chown -R "${DEV_UID}:0" /opt/venv
chmod -R go=u /opt/venv
