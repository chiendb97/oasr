#!/usr/bin/env bash
# Build step of docker/Dockerfile.dev (stage `system`), run as root: grpcurl,
# for the gRPC API as docs/serving.md and the README call it.  Ubuntu does not
# package it, so it comes from its release archive.
#
# Inputs: GRPCURL_VERSION, GRPCURL_SHA256.
set -euo pipefail
: "${GRPCURL_VERSION:?}" "${GRPCURL_SHA256:?}"

curl -fsSLo /tmp/grpcurl.tar.gz \
    "https://github.com/fullstorydev/grpcurl/releases/download/v${GRPCURL_VERSION}/grpcurl_${GRPCURL_VERSION}_linux_x86_64.tar.gz"
echo "${GRPCURL_SHA256}  /tmp/grpcurl.tar.gz" | sha256sum -c -
tar -xzf /tmp/grpcurl.tar.gz -C /tmp --no-same-owner grpcurl
install -m 0755 /tmp/grpcurl /usr/local/bin/grpcurl
rm /tmp/grpcurl /tmp/grpcurl.tar.gz
grpcurl -version
