#!/bin/bash
# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
#
# Build oasr-<version>-src.tar.gz: the repository at a commit, plus the CUTLASS
# headers its 3rdparty/cutlass submodule pins.
#
#   ci/release/source_tarball.sh [REF] [OUTDIR]      # defaults: HEAD, dist/
#
# GitHub's own "Source code" archives omit submodules, and OASR's kernels do not
# compile without CUTLASS, so a release attaches this one.  It carries the whole
# repository (tests, benchmarks and docs included, unlike the sdist) and, from
# CUTLASS, what the build and the JIT read: include/, tools/util/include/ and
# the license -- not the 2 GB submodule.
#
# Reproducible: git archive stamps every entry with the commit's time, and gzip
# -n leaves out its own timestamp, so the same commit gives the same bytes.  The
# archive's pax header records the commit, and the CUTLASS part's records its own.
set -euo pipefail

ref=${1:-HEAD}
out=${2:-dist}
root=$(git rev-parse --show-toplevel)
cd "$root"

version=$(git show "$ref:oasr/__init__.py" | sed -n -E 's/^__version__ = "([^"]+)"$/\1/p')
[ -n "$version" ] || { echo "no __version__ in oasr/__init__.py at $ref" >&2; exit 1; }
name=oasr-$version

# The CUTLASS commit $ref pins, and the one checked out: they must agree, or the
# tarball would carry headers the release was not built against.
pinned=$(git ls-tree "$ref" 3rdparty/cutlass | awk '{print $3}')
present=$(git -C 3rdparty/cutlass rev-parse HEAD 2>/dev/null || true)
if [ -z "$pinned" ] || [ "$pinned" != "$present" ]; then
    echo "3rdparty/cutlass is at '${present:-nothing}', but $ref pins '$pinned'." >&2
    echo "Run: git submodule update --init" >&2
    exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git archive --format=tar --prefix="$name/" "$ref" >"$tmp/src.tar"
git -C 3rdparty/cutlass archive --format=tar --prefix="$name/3rdparty/cutlass/" "$pinned" \
    include tools/util/include LICENSE.txt >"$tmp/cutlass.tar"
tar --concatenate --file="$tmp/src.tar" "$tmp/cutlass.tar"

mkdir -p "$out"
gzip -n -9 <"$tmp/src.tar" >"$out/$name-src.tar.gz"
echo "$out/$name-src.tar.gz ($(du -h "$out/$name-src.tar.gz" | cut -f1); $ref, CUTLASS ${pinned:0:12})"
