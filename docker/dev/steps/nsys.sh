#!/usr/bin/env bash
# Build step of docker/Dockerfile.dev (stage `system`), run as root: the Nsight
# Systems CLI, from NVIDIA's devtools repository.
#
# The CLI alone is half the size of the CUDA repository's GUI package.  That
# repository is signed with a different key from the CUDA one, checked here
# against its fingerprint before apt trusts it.
#
# Inputs: NSYS_PACKAGE (empty skips the step), NVIDIA_DEVTOOLS_FINGERPRINT.
set -euo pipefail
: "${NSYS_PACKAGE?}" "${NVIDIA_DEVTOOLS_FINGERPRINT:?}"

if [ -z "${NSYS_PACKAGE}" ]; then
    echo "NSYS_PACKAGE is empty: no Nsight Systems"
    exit 0
fi

repo=https://developer.download.nvidia.com/devtools/repos/ubuntu2404/amd64
keyring=/usr/share/keyrings/nvidia-devtools.gpg
GNUPGHOME=$(mktemp -d)
export GNUPGHOME

curl -fsSL "${repo}/nvidia.pub" | gpg --dearmor -o "${keyring}"
# Read the whole listing first: `gpg | grep -q` can kill gpg with SIGPIPE.
keys=$(gpg --show-keys --with-colons "${keyring}")
grep -q "^fpr:::::::::${NVIDIA_DEVTOOLS_FINGERPRINT}:" <<<"${keys}" || {
    echo "the devtools key is not ${NVIDIA_DEVTOOLS_FINGERPRINT}" >&2
    exit 1
}
echo "deb [signed-by=${keyring}] ${repo}/ /" >/etc/apt/sources.list.d/nvidia-devtools.list

apt-get update
apt-get install -y --no-install-recommends "${NSYS_PACKAGE}"
rm -rf /var/lib/apt/lists/* "${GNUPGHOME}"
nsys --version
