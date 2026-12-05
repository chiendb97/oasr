# Interactive-shell setup of the OASR development image (docker/Dockerfile.dev),
# sourced from /etc/bash.bashrc.  It runs for every shell, so it stays small.
# shellcheck shell=bash

# What a session creates stays writable by its group.  Directories under /cache
# are setgid to group 0, so for UIDs that run with group 0 their caches stay
# shared.
umask 002

# The image puts /home/dev/.local/bin on PATH; a platform that sets another
# HOME (a home directory on NFS, say) gets that one's too: `uv tool install`
# installs into $HOME/.local/bin.
case ":${PATH}:" in
    *":${HOME}/.local/bin:"*) ;;
    *) PATH="${HOME}/.local/bin:${PATH}" ;;
esac

# Say so now when a directory the tools write to is not writable by this UID.
# Otherwise the first sign is every JIT kernel failing with a PermissionError,
# which reads like a bug in the code.  OASR_DEV_QUIET=1 silences it.
if [ -z "${OASR_DEV_QUIET:-}" ]; then
    __oasr_dev_bad=
    for __oasr_dev_dir in "${OASR_JIT_DIR:-}" "${XDG_CACHE_HOME:-}" "${CARGO_HOME:-}" \
        "${VIRTUAL_ENV:-}"; do
        [ -n "${__oasr_dev_dir}" ] || continue
        # The directory, or the nearest existing parent it would be created in.
        __oasr_dev_p=${__oasr_dev_dir}
        while [ ! -e "${__oasr_dev_p}" ]; do
            __oasr_dev_p=${__oasr_dev_p%/*}
            [ -n "${__oasr_dev_p}" ] || __oasr_dev_p=/
        done
        [ -w "${__oasr_dev_p}" ] || __oasr_dev_bad="${__oasr_dev_bad} ${__oasr_dev_dir}"
    done
    if [ -n "${__oasr_dev_bad}" ]; then
        printf 'oasr-dev: not writable by UID %s (GID %s):%s\n' "$(id -u)" "$(id -g)" \
            "${__oasr_dev_bad}" >&2
        printf 'oasr-dev: run oasr-dev-validate; docs/development_image.md, "Without root", says why\n' >&2
    fi
    unset __oasr_dev_bad __oasr_dev_dir __oasr_dev_p
fi
