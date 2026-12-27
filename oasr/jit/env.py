# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Where the JIT reads its sources, and where it writes what it builds.

Kernels compile on first call, so ``csrc/``, ``include/`` and the CUTLASS
headers have to be on disk at run time, not only at build time.  Two layouts
provide them, with the same relative paths under a *source root*:

* **A checkout** (``pip install -e .``, or the repository on ``PYTHONPATH``):
  the package sits in the repository, beside ``csrc/``, ``include/`` and the
  ``3rdparty/cutlass`` submodule.
* **An installed package** (a wheel, ``pip install .``): ``oasr/``'s parent
  is ``site-packages``, so the build copies them into ``oasr/_data/``
  (``setup.py``'s ``build_py``; see ``KERNEL_SOURCES`` there).

A checkout wins when the package is in one -- it is the live source tree, and
a bundled copy beside it could only be stale.  Neither is a real failure, and
:func:`require_sources` names it when a build is attempted, instead of ninja's
"missing and no known rule to make it".
"""

import os
import pathlib
from typing import Tuple

# Root of the OASR package (oasr/)
_PACKAGE_DIR = pathlib.Path(__file__).resolve().parent.parent

#: The bundled source root's directory name inside the package.
BUNDLED_DIRNAME = "_data"


def is_source_root(root: pathlib.Path) -> bool:
    """Whether *root* holds OASR's kernel sources, as a checkout or a bundled copy."""
    return (root / "csrc" / "tvm_ffi_utils.h").is_file() and (root / "include" / "oasr").is_dir()


def resolve_source_root(package_dir: pathlib.Path) -> Tuple[pathlib.Path, str]:
    """``(root, kind)`` for the package at *package_dir*.

    *kind* is ``"checkout"``, ``"bundled"`` or ``"missing"``; a missing root is
    reported as the checkout's, which is where the sources were looked for first.
    """
    checkout = package_dir.parent
    if is_source_root(checkout):
        return checkout, "checkout"
    bundled = package_dir / BUNDLED_DIRNAME
    if is_source_root(bundled):
        return bundled, "bundled"
    return checkout, "missing"


#: The source root: this checkout's root, or the package's bundled copy.  The
#: JIT cache key replaces it with a placeholder (``cpp_ext.build_identity``), so
#: worktrees -- and an installed wheel -- with the same sources share builds.
OASR_PROJECT_ROOT, OASR_SOURCE_KIND = resolve_source_root(_PACKAGE_DIR)

OASR_CSRC_DIR = OASR_PROJECT_ROOT / "csrc"
OASR_INCLUDE_DIR = OASR_PROJECT_ROOT / "include"
OASR_TEMPLATE_DIR = OASR_PROJECT_ROOT / "csrc" / "templates"

#: Where a wheel or an image bundles precompiled kernel modules: providers
#: written by ``python -m oasr.aot`` (see :mod:`oasr.jit.artifacts`).  In the
#: package itself, never in the checkout, and read-only as far as the JIT knows.
OASR_AOT_BUNDLED_DIR = _PACKAGE_DIR / BUNDLED_DIRNAME / "aot"


def require_sources(what: str) -> None:
    """Raise unless the kernel sources were found; *what* names the build that needs them."""
    if OASR_SOURCE_KIND != "missing":
        return
    raise RuntimeError(
        f"{what} cannot be compiled: OASR's kernel sources are not installed. Looked for "
        f"csrc/ and include/ in {OASR_PROJECT_ROOT} (a checkout) and in "
        f"{_PACKAGE_DIR / BUNDLED_DIRNAME} (an installed package). Reinstall oasr-server, or "
        f"run from a checkout with `git submodule update --init` and `pip install -e .`."
    )


# JIT build directory (Ninja builds, compiled .so artifacts, and the rendered
# sources each build compiled, beside it)
OASR_JIT_DIR = pathlib.Path(
    os.environ.get(
        "OASR_JIT_DIR",
        os.environ.get("OASR_JIT_CACHE_DIR", pathlib.Path.home() / ".cache" / "oasr" / "jit"),
    )
)

# Backward-compatible alias
OASR_JIT_CACHE_DIR = OASR_JIT_DIR


def _find_cutlass_include_dirs():
    """Find CUTLASS include directories for JIT compilation.

    Returns a list of include directories (main + tools/util) under
    ``<source root>/3rdparty/cutlass`` -- the git submodule in a checkout, the
    copy of its two include roots in an installed package.  It is the single
    source of CUTLASS for this project.  CMake never fetches or links it: every
    CUTLASS-dependent kernel is JIT-compiled, so these dirs reach nvcc through
    ``cpp_ext.build_common_cflags`` at runtime instead.  Its version is part of
    the JIT cache key; see :func:`cutlass_version_stamp`.
    """

    def _collect_dirs(cutlass_root):
        """Given a CUTLASS root dir, return all relevant include dirs."""
        dirs = []
        main_inc = cutlass_root / "include"
        if (main_inc / "cutlass" / "cutlass.h").exists():
            dirs.append(str(main_inc))
        # CUTLASS utility headers live under tools/util/include/
        util_inc = cutlass_root / "tools" / "util" / "include"
        if util_inc.exists():
            dirs.append(str(util_inc))
        return dirs

    project_cutlass = OASR_PROJECT_ROOT / "3rdparty" / "cutlass"
    dirs = _collect_dirs(project_cutlass)

    return dirs


OASR_CUTLASS_INCLUDE_DIRS = _find_cutlass_include_dirs()


def cutlass_version_stamp():
    """Identity of the CUTLASS headers the JIT will compile against.

    Returned as ``(include_dir, version.h bytes)`` pairs.  ``JitSpec._content_hash``
    folds the bytes in: the hash covers OASR's own sources and headers, but a JIT
    module that includes ``cutlass/gemm/...`` also depends on *these* headers,
    and ``build_and_load`` short-circuits on an existing ``.so`` without
    consulting ninja.  Bumping the submodule (4.4.2 -> 4.6.1, say) would
    otherwise keep loading binaries built against the old CUTLASS, silently.
    The directory is not hashed here; it reaches the key through the compile
    commands, with this checkout's root abstracted.

    Only ``version.h`` is read, not the whole tree -- hashing several thousand
    third-party headers on every JIT call is not worth it, and a release bump
    always moves this file.  A *local edit* to a vendored CUTLASS header at a
    fixed version still needs the cache cleared by hand, and it reaches every
    checkout that shares the cache: checkouts with the same sources share its
    entries.
    """
    stamp = []
    for inc in OASR_CUTLASS_INCLUDE_DIRS:
        version_h = pathlib.Path(inc) / "cutlass" / "version.h"
        if version_h.is_file():
            stamp.append((inc, version_h.read_bytes()))
        else:
            stamp.append((inc, b""))
    return stamp
