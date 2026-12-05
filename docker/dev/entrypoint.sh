#!/bin/bash
# Entrypoint of the OASR development image (docker/Dockerfile.dev), run by tini.
#
# A container can run as a UID the image never created: Kubernetes'
# `runAsUser`, `docker run --user`, rootless Podman's keep-id, enroot on Slurm.
# Such a UID has no passwd entry, and then the prompt reads "I have no name!",
# and `whoami` and ssh fail.  Give it one, sharing the dev user's home, when
# /etc/passwd is writable -- the image makes it writable by group 0, the group
# such a UID runs with unless told otherwise.  Without group 0 there is no
# entry; the image's USER and LOGNAME still keep getpass.getuser() (which
# torch.compile calls) working, and every directory a session writes is
# writable by any UID.
#
# Then hand over to the CUDA image's entrypoint, which prints the banner, checks
# the driver against the toolkit, and runs the command (bash when none).
#
# Nothing essential depends on this script: some platforms replace the
# entrypoint (a Kubernetes job runner as PID 1, say), so the environment lives
# in the image's ENV and interactive shells set up in /etc/oasr-dev/bashrc.sh.
set -euo pipefail

# As the interactive shells do: what the command creates stays group-writable.
umask 002

uid=$(id -u)
if ! getent passwd "${uid}" >/dev/null 2>&1 && [ -w /etc/passwd ]; then
    echo "${OASR_DEV_USER:-dev}:x:${uid}:$(id -g):OASR developer:${HOME:-/home/dev}:/bin/bash" \
        >>/etc/passwd
fi

if [ -x /opt/nvidia/nvidia_entrypoint.sh ]; then
    exec /opt/nvidia/nvidia_entrypoint.sh "$@"
fi
if [ $# -eq 0 ]; then
    exec /bin/bash
fi
exec "$@"
