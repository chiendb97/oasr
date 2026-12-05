#!/usr/bin/env bash
# Re-lock the development image's Python environment.
#
#     docker/dev/lock.sh                         # requirements.in -> requirements.txt
#     docker/dev/lock.sh --upgrade               # move every unpinned package to its latest
#     docker/dev/lock.sh --upgrade-package transformers
#
# Arguments go to `uv pip compile`.  Without --upgrade, uv keeps the versions
# already in requirements.txt and changes only what requirements.in (or the
# files it includes: requirements-dev.txt, requirements-docs.txt,
# ci/mypy-requirements.txt) now asks for -- so re-locking after an edit is a
# small diff, not a refresh of everything.
#
# The target is the image's interpreter and platform, not this machine's: CPython
# 3.12 on x86_64 glibc 2.39 (Ubuntu 24.04).  Every package carries its hashes,
# and the image installs with --require-hashes.  Needs uv on PATH
# (https://docs.astral.sh/uv/), or UV=/path/to/uv.
set -euo pipefail

cd "$(dirname "$0")/../.."

"${UV:-uv}" pip compile docker/dev/requirements.in \
    --output-file docker/dev/requirements.txt \
    --python-version 3.12 \
    --python-platform x86_64-manylinux_2_39 \
    --generate-hashes \
    --custom-compile-command "docker/dev/lock.sh" \
    "$@"
