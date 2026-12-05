#!/usr/bin/env bash
# Build step of docker/Dockerfile.dev (stage `dev`), run as root: gdb-attach and
# py-spy-attach, copies of gdb and py-spy that carry CAP_SYS_PTRACE.
#
# They are for attaching to a process the session did not start (`py-spy dump
# --pid` on a hung engine, `gdb -p`).  Under kernel.yama.ptrace_scope=1 that
# needs CAP_SYS_PTRACE, which a container gives a non-root user only as a file
# capability, and only where the runtime allows it (docs/development_image.md,
# "Without root").
#
# Copies, not the originals: a binary whose capability the runtime cannot grant
# fails to exec, which must not happen to plain gdb and py-spy.  gdb-attach
# sits beside gdb, which finds its data directory relative to itself.  cuda-gdb
# has no copy: it finds its own libraries the same way, from a directory a copy
# would not share; run the target under it instead.
set -euo pipefail

cp /usr/bin/gdb /usr/bin/gdb-attach
cp /opt/venv/bin/py-spy /usr/local/bin/py-spy-attach
# A capability on a script would be ignored: py-spy must still be a binary.
[ "$(head -c 4 /usr/local/bin/py-spy-attach | tail -c 3)" = ELF ] || {
    echo "/opt/venv/bin/py-spy is not an ELF binary" >&2
    exit 1
}
setcap cap_sys_ptrace+ep /usr/bin/gdb-attach
setcap cap_sys_ptrace+ep /usr/local/bin/py-spy-attach
getcap /usr/bin/gdb-attach /usr/local/bin/py-spy-attach
