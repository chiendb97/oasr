#!/usr/bin/env bash
# Build step of docker/Dockerfile.dev (stage `system`), run as root: Node.js LTS
# in /opt/node, the runtime most coding-agent CLIs and editor servers ship on.
#
# No agent is installed: `npm install -g` lands in ~/.local (NPM_CONFIG_PREFIX,
# set in the final stage), so the unprivileged user can add one.
#
# Inputs: NODE_VERSION, NODE_SHA256.
set -euo pipefail
: "${NODE_VERSION:?}" "${NODE_SHA256:?}"

curl -fsSLo /tmp/node.tar.xz \
    "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-x64.tar.xz"
echo "${NODE_SHA256}  /tmp/node.tar.xz" | sha256sum -c -
mkdir /opt/node
tar -xJf /tmp/node.tar.xz -C /opt/node --strip-components=1 --no-same-owner
rm /tmp/node.tar.xz
# PATH has /opt/node/bin (the Dockerfile's ENV); npm runs `env node`.
node --version
npm --version
