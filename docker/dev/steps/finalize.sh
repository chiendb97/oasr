#!/usr/bin/env bash
# Build step of docker/Dockerfile.dev (stage `dev`, the last RUN), run as root:
# the cache directories, and the check that every tree a session writes is
# writable by any UID.
#
# Last, so no step before it can undo it.  The directories the environment
# names are created, so a session finds them rather than failing to make them.
# A root-owned entry left by an earlier step (an earlier image shipped
# /cache/uv root-owned, so no other UID could write uv's cache) fails the build
# here instead of a JIT build in someone's container.  Read-only files the
# packages ship stay read-only; their directories are what pip needs.
# Directories under /cache are setgid, so what any UID in group 0 creates there
# stays in group 0, shared under the shells' umask 002.
#
# Inputs: DEV_UID, HOME, and the cache variables of the final stage's ENV.
set -euo pipefail
: "${DEV_UID:?}" "${HOME:?}"

for v in OASR_JIT_DIR HF_HOME TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR CUDA_CACHE_PATH \
    CARGO_HOME; do
    mkdir -p "${!v:?${v} is not set}"
done
chown -R "${DEV_UID}:0" /cache
chmod -R go=u /cache
find /cache -type d -exec chmod g+s {} +

# sed, not head: head would close the pipe early and fail find under pipefail.
unwritable=$(find /opt/venv /opt/rust /cache /workspace /data /models "${HOME}" \
    \( -type d ! -perm -0002 \) -o \( -type f -perm -0200 ! -perm -0002 \) |
    sed -n '1,20p')
if [ -n "${unwritable}" ]; then
    printf 'not writable by every UID:\n%s\n' "${unwritable}" >&2
    exit 1
fi
