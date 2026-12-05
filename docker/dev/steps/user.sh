#!/usr/bin/env bash
# Build step of docker/Dockerfile.dev (stage `system`), run as root: the image's
# user, and the directories a session writes to.
#
# Ubuntu's image ships `ubuntu` at UID 1000; the dev user takes the UID.
# Passwordless sudo is there for hosts that allow it, but nothing needs it:
# every package is installed at build time, and every directory a session
# writes is writable by any UID (`go=u` here and in the later steps), because a
# container run as `--user UID:GID` or under rootless Podman's keep-id carries
# a UID and GID the image never saw.  /etc/passwd is writable by group 0 only,
# so the entrypoint can name such a UID when it runs with group 0 (see
# entrypoint.sh); USER and LOGNAME, set in the final stage, cover the rest.
#
# Inputs: DEV_USER, DEV_UID, DEV_GID.
set -euo pipefail
: "${DEV_USER:?}" "${DEV_UID:?}" "${DEV_GID:?}"

userdel --remove ubuntu 2>/dev/null || true
getent group "${DEV_GID}" >/dev/null || groupadd --gid "${DEV_GID}" "${DEV_USER}"
useradd --create-home --uid "${DEV_UID}" --gid "${DEV_GID}" --shell /bin/bash "${DEV_USER}"
echo "${DEV_USER} ALL=(ALL) NOPASSWD:ALL" >"/etc/sudoers.d/90-${DEV_USER}"
chmod 0440 "/etc/sudoers.d/90-${DEV_USER}"
chgrp 0 /etc/passwd
chmod g+w /etc/passwd

# Conventional mount points.  The mounts replace them; they exist so the layout
# is self-describing and usable even when nothing is mounted.
home="/home/${DEV_USER}"
mkdir -p /workspace /data /models /cache "${home}/.local/bin"
chown -R "${DEV_UID}:0" /workspace /data /models /cache "${home}"
chmod -R go=u /workspace /data /models /cache "${home}"
