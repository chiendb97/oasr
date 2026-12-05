#!/usr/bin/env bash
# Build step of docker/Dockerfile.dev (stage `system`), run as root: cargo-deny
# and cargo-about, the license checks and THIRD_PARTY_LICENSES.md as
# .github/workflows/lint.yml runs them, from their release archives.
#
# Inputs: CARGO_DENY_VERSION, CARGO_DENY_SHA256, CARGO_ABOUT_VERSION,
# CARGO_ABOUT_SHA256.
set -euo pipefail
: "${CARGO_DENY_VERSION:?}" "${CARGO_DENY_SHA256:?}"
: "${CARGO_ABOUT_VERSION:?}" "${CARGO_ABOUT_SHA256:?}"

for spec in "cargo-deny ${CARGO_DENY_VERSION} ${CARGO_DENY_SHA256}" \
    "cargo-about ${CARGO_ABOUT_VERSION} ${CARGO_ABOUT_SHA256}"; do
    read -r tool version sha <<<"${spec}"
    dist="${tool}-${version}-x86_64-unknown-linux-musl"
    curl -fsSLo "/tmp/${dist}.tar.gz" \
        "https://github.com/EmbarkStudios/${tool}/releases/download/${version}/${dist}.tar.gz"
    echo "${sha}  /tmp/${dist}.tar.gz" | sha256sum -c -
    tar -xzf "/tmp/${dist}.tar.gz" -C /tmp
    install -m 0755 "/tmp/${dist}/${tool}" /usr/local/bin/
    rm -rf "/tmp/${dist}" "/tmp/${dist}.tar.gz"
    "${tool}" --version
done
