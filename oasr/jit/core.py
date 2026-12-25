# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Core JIT compilation infrastructure.

Mirrors FlashInfer's JIT architecture:
- ``cpp_ext`` for Ninja-based compilation with proper flag construction
- ``cubin_loader`` for concurrent-safe caching with file locking
- ``JitSpec`` / ``JinjaJitSpec`` for specifying compilation units
"""

import dataclasses
import functools
import hashlib
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import filelock

from . import env
from .cpp_ext import (
    build_identity,
    generate_ninja_build_for_op,
    run_ninja,
)
from .cubin_loader import (
    atomic_write_bytes,
    is_complete_shared_object,
    locked_compile,
    write_if_different,
)
from .errors import JitBuildError, JitBuildLockTimeout

logger = logging.getLogger("oasr.jit")

#: Library path -> the message of its build's failure in this process.
#:
#: Keyed by the path, so by the cache key: the same sources, flags and tools.
#: A build that failed under them fails again, and a retry costs the whole
#: compile -- minutes for a CUTLASS module -- on every call, because the module
#: getters are ``functools.cache``-wrapped and ``functools.cache`` does not
#: remember an exception.  See :meth:`JitSpec.build_and_load`.
_FAILED_BUILDS: Dict[str, str] = {}

#: How much of a failure's message is kept.
_FAILURE_TAIL = 4000

#: Touched in a key's directory each time its library is loaded, for
#: :func:`prune_cache`.
_LAST_USED = "last_used"


def forget_failed_builds() -> None:
    """Retry every module whose build failed in this process, on its next use.

    For a cause fixed without restarting -- disk space freed, a toolchain
    installed.  :func:`clear_cache` does this too.
    """
    _FAILED_BUILDS.clear()


def build_failure_behind(exc: BaseException) -> Optional[str]:
    """The library whose failed build *exc* reports, or ``None`` when it reports something else.

    A caller that survives most failures of a warm-up -- an out-of-memory
    capture, a shape it will meet later anyway -- must not survive this one: a
    module that did not build is rebuilt by nothing, and every call that needs
    it raises again.  A first failure is raised as whatever the build raised and
    remembered by its text; a repeat is a :class:`JitBuildError`.  The
    exception's causes are searched too, since a layer may have wrapped it.
    """
    seen: set = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, JitBuildError):
            return str(cur).splitlines()[0]
        tail = str(cur)[-_FAILURE_TAIL:]
        if tail:
            for lib_path, recorded in _FAILED_BUILDS.items():
                if recorded == tail:
                    return lib_path
        cur = cur.__cause__ or cur.__context__
    return None


# ---------------------------------------------------------------------------
# Device / SM detection
# ---------------------------------------------------------------------------


#: What :func:`_get_cuda_arch` reports when nothing could be detected.
#:
#: It exists so ``import oasr`` works on a machine with no GPU: the JIT config
#: generators resolve a target SM at *import* time (``jit.gemm``'s
#: ``GEMM_DEFAULT``, ``jit.conv``'s ``CONV2D_DEFAULT``), and the CPU test job
#: imports the package.  It is **not** a target anything may be compiled for —
#: see :func:`require_known_cuda_arch`.
_ASSUMED_ARCH = (8, 0)


def _arch_from_env() -> Optional[Tuple[int, int]]:
    """``OASR_CUDA_ARCH_LIST`` as a single JIT target, or ``None``.

    Only a **single-entry** list is honoured here, and that is the whole rule.
    The JIT builds one module for one architecture, so a one-entry list is
    unambiguous cross-compilation intent — the escape hatch for a build box with
    no GPU.  Two or more entries cannot mean "the JIT target"; that is an AOT
    concern (``CompilationContext`` reads the same variable for the flags it
    contributes), so this leaves detection alone rather than silently picking
    the first and compiling for the wrong card.
    """
    raw = os.environ.get("OASR_CUDA_ARCH_LIST", "").strip()
    if not raw:
        return None
    tokens = raw.replace(",", " ").split()
    if len(tokens) != 1:
        return None
    token = tokens[0].rstrip("af")  # the 9.0a / 10.0f suffixes are a codegen detail
    try:
        major, _, minor = token.partition(".")
        return (int(major), int(minor or 0))
    except ValueError:
        logger.warning("OASR_CUDA_ARCH_LIST=%r is not a compute capability; ignoring.", raw)
        return None


def _detect_cuda_arch() -> Optional[Tuple[int, int]]:
    """The running device's compute capability, or ``None`` if nothing answered.

    ``None`` is the point.  This used to return ``(8, 0)`` when both probes
    failed, which is a real architecture — so a box where CUDA was invisible
    compiled ``-gencode arch=compute_80`` and produced a library that would not
    run on whatever card eventually appeared.  Nothing reported it: the arch
    flags are in ``JitSpec._content_hash``, so the cache was not poisoned, and
    the guess was indistinguishable from an A100.
    """
    arch = _arch_from_env()
    if arch is not None:
        return arch
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            return (props.major, props.minor)
    except ImportError:
        pass
    # Fallback: use nvidia-smi
    try:
        out = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                text=True,
            )
            .strip()
            .split("\n")[0]
        )
        major, minor = out.split(".")
        return (int(major), int(minor))
    except Exception:
        return None


def _get_cuda_arch() -> Tuple[int, int]:
    """Compute capability of the current CUDA device, or :data:`_ASSUMED_ARCH`.

    Callers that are about to *compile* must not use the assumption; they call
    :func:`require_known_cuda_arch` first.
    """
    return _detect_cuda_arch() or _ASSUMED_ARCH


def require_known_cuda_arch(what: str) -> None:
    """Refuse to build *what* when the target architecture is a guess.

    The guess belongs at probe time and nowhere else.  ``import oasr`` has to
    work on a CPU box — the JIT config generators resolve a target SM at import
    — so :func:`_get_cuda_arch` still answers.  Producing a ``.so`` is the point
    where that stops being harmless: the gencode is baked in, and a library
    built for an assumed sm_80 either fails to load or runs the wrong kernels on
    the card that actually turns up.
    """
    if _detect_cuda_arch() is not None:
        return
    raise RuntimeError(
        f"cannot compile {what}: no CUDA device was detected (torch reports none "
        f"and nvidia-smi did not answer), so the target architecture is unknown. "
        f"OASR will not guess one — a library built for an assumed "
        f"sm_{_ASSUMED_ARCH[0]}{_ASSUMED_ARCH[1]} would not run on another card. "
        f"Build on the target machine, or set OASR_CUDA_ARCH_LIST to a single "
        f'compute capability (e.g. OASR_CUDA_ARCH_LIST="9.0").'
    )


#: Raw compute capability -> the kernel family compiled for it.
#:
#: An explicit table, not "the highest entry at or below sm".  A nearest-lower
#: rule is only safe where the family's kernels actually run on the newer part,
#: and for the CUTLASS 3.x lane they do not: its MMA paths are gated on an exact
#: ``__CUDA_ARCH__`` (``CUTLASS_ARCH_MMA_SM100_ENABLED`` needs ``== 1000``), so
#: an sm_103 part resolved down to the 100 family would compile and then take
#: ``CUTE_INVALID_CONTROL_PATH`` at run time.  Anything absent here raises with
#: its own number instead.
#:
#: Present by family:
#:   * 2.x lane (mma.sync, forward-compatible): 75, 80, 86/87/88, 89, 120/121.
#:   * 3.x lane (TMA + wgmma/tcgen05, arch-exact): 90, 100.
#:
#: **sm_70 (Volta)** is absent because the toolchain dropped it -- ``nvcc
#: --list-gpu-arch`` starts at ``compute_75`` -- and no ``CutlassArch<70>``
#: exists.  It was listed here for a long time and never built.
#:
#: **sm_103 (Blackwell Ultra)** is served by the **100** family, not by a tag of
#: its own.  CUTLASS 4.6.1 has no *dense* FP16/BF16 GEMM collective for
#: ``arch::Sm103`` -- the SM100 dense builder's ``enable_if`` names ``Sm100``
#: alone and the only ``sm103_*`` GEMM builder is block-scaled (NVFP4/MXFP8) --
#: so OASR compiles the Sm100 collectives and reaches B300 through the CUDA
#: *family* target ``sm_100f`` instead.  See :data:`_GENCODE_TARGET`.
_SM_FAMILY = {
    75: 75,
    80: 80,
    86: 86,
    87: 86,
    88: 86,
    89: 89,
    90: 90,
    100: 100,
    103: 100,
    120: 120,
    121: 120,
}

#: The distinct families kernels are generated for, ascending.
_TARGET_SMS = tuple(sorted(set(_SM_FAMILY.values())))


def sm_family(major: int, minor: int) -> int:
    """The kernel family a ``major.minor`` device runs (:data:`_SM_FAMILY`).

    What every per-SM lane table is keyed by: an sm_121 device runs the sm_120
    kernels, an sm_87 one the sm_86 kernels.  A capability OASR builds nothing
    for comes back as its own ``major * 10 + minor``, so a lookup refuses it by
    name rather than reading another architecture's entry.
    """
    sm = major * 10 + minor
    return _SM_FAMILY.get(sm, sm)


#: Capabilities whose kernels must be built for a CUDA **family** target rather
#: than their own arch-conditional one, and which target that is.
#:
#: Default is the capability itself -- ``sm_87``, plain, for an sm_87 device --
#: with the arch-conditional ``a`` suffix from Hopper up, because CUTLASS 3.x
#: gates every wgmma / tcgen05 atom on ``__CUDA_ARCH_FEAT_SM90_ALL`` and friends,
#: which the plain target does not define: the kernel then *compiles* and aborts
#: at run time down ``CUTE_INVALID_CONTROL_PATH``.
#:
#: sm_100 and sm_103 are the exception.  sm_103 runs the Sm100 collectives (it
#: has no dense FP16/BF16 collective of its own), and an ``sm_103a`` build of
#: those would define ``__CUDA_ARCH__ == 1030``, where
#: ``CUTLASS_ARCH_MMA_SM100_ENABLED`` -- gated on ``== 1000`` exactly -- is off
#: and every tcgen05 atom is preprocessed out.  The family target is the
#: mechanism CUDA 13 provides for this: ``sm_100f`` defines
#: ``__CUDA_ARCH__ == 1000`` plus ``__CUDA_ARCH_FAMILY_SPECIFIC__ == 1000``, so
#: CUTLASS enables ``SM100F`` in place of ``SM100A`` and emits the same code.
#: Measured: the PTX for one of these kernels is byte-identical between
#: ``sm_100a`` and ``sm_100f`` (31,588 lines, 162 ``tcgen05`` instructions), and
#: the whole emitted space compiles identically under both.  Both capabilities
#: use it, so they also share one JIT cache entry.
#:
#: Not applied to sm_121: ``sm_120f`` exists, but sm_121 is served by the 120
#: family's **CUTLASS 2.x** kernels, whose ``mma.sync`` is not arch-conditional,
#: so its own ``sm_121a`` target is already correct.  ``sm_90f`` does not exist.
_GENCODE_TARGET = {
    100: "100f",
    103: "100f",
}


def _gencode_target(sm: int, major: int) -> str:
    """The ``compute_X``/``sm_X`` suffix to build this capability for."""
    override = _GENCODE_TARGET.get(sm)
    if override is not None:
        return override
    return f"{sm}a" if major >= 9 else f"{sm}"


def require_device_family(device) -> None:
    """Refuse a CUDA *device* that does not run the kernel family this process builds.

    A process compiles every JIT module for one architecture --
    :func:`_get_cuda_arch`, the current device's unless ``OASR_CUDA_ARCH_LIST``
    names one -- and holds each in a module cache with no device in its key,
    beside config defaults (``GEMM_DEFAULT``, ``CONV2D_DEFAULT``) resolved for it
    at import.  A model on a device of another family would launch kernels built
    and tiled for the wrong one.  The engine calls this at construction, before
    loading any weights; one process per architecture is the way out.
    """
    import torch

    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    current = torch.cuda.current_device()
    index = device.index if device.index is not None else current
    major, minor = torch.cuda.get_device_capability(index)
    target = _get_cuda_arch()
    if sm_family(major, minor) == sm_family(*target):
        return
    source = "OASR_CUDA_ARCH_LIST" if _arch_from_env() is not None else f"cuda:{current}"
    raise RuntimeError(
        f"cuda:{index} is sm_{major}{minor}, but this process compiles its kernels for "
        f"sm_{target[0]}{target[1]} (from {source}), and OASR builds and caches one "
        f"architecture per process.  Run one process per architecture, selecting "
        f"its GPUs with CUDA_VISIBLE_DEVICES."
    )


def _get_target_sm() -> int:
    """The compiled kernel family for this device, or raise naming the device.

    Raising is the fix, not a regression: the old rule defaulted to 80 and
    walked up, so an unlisted card silently got another architecture's kernels
    -- a wrong answer where "this GPU is not supported" was the right one.
    """
    major, minor = _get_cuda_arch()
    sm = major * 10 + minor
    try:
        return _SM_FAMILY[sm]
    except KeyError:
        raise RuntimeError(
            f"unsupported GPU architecture sm_{sm}: OASR compiles for "
            f"{', '.join(f'sm_{s}' for s in sorted(_SM_FAMILY))}"
        ) from None


# ---------------------------------------------------------------------------
# JitSpec
# ---------------------------------------------------------------------------


# Header roots every JIT source may transitively include.  They must be part
# of the cache key: ``build_and_load`` short-circuits on an existing library
# without consulting ninja's dependency tracking, so a header-only edit that
# is absent from the hash would silently keep loading the stale binary.
_PROJECT_HEADER_ROOTS = (
    (env.OASR_INCLUDE_DIR, (".h", ".cuh", ".inc")),
    (env.OASR_CSRC_DIR, (".h",)),
)


@functools.lru_cache(maxsize=1)
def _nvcc_identity() -> str:
    from .cpp_ext import get_nvcc_build

    return f"nvcc-{get_nvcc_build()}"


def _project_headers():
    for root, suffixes in _PROJECT_HEADER_ROOTS:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if p.suffix in suffixes and p.is_file():
                yield root, p


@dataclasses.dataclass(frozen=True)
class GeneratedSource:
    """A rendered translation unit, kept in memory until its module is built.

    The cache key hashes :attr:`text`, and the build writes it into the
    directory that key names (:meth:`JitSpec._compile`), so the file a build
    compiles is a function of the key.  Renderers used to write a shared,
    name-keyed path that the key was then hashed from: two checkouts rendering
    different text under one name could swap the file between the hash and the
    compile, and cache one source's library under the other's key.
    """

    name: str
    text: str

    @property
    def suffix(self) -> str:
        return Path(self.name).suffix


Source = Union[Path, GeneratedSource]


def _source_order(src: Source) -> Tuple[int, str]:
    # Generated sources by name, then files by path: a checkout's root sorts
    # files among themselves but never moves them relative to the generated ones.
    return (0, src.name) if isinstance(src, GeneratedSource) else (1, str(src))


def _materialize(src: GeneratedSource, build_dir: Path) -> Path:
    """Write *src* into *build_dir* and return the path.

    Atomic, and skipped when the file already holds the text, so a build that
    was interrupted resumes with its objects intact rather than rebuilding all
    of them for a newer source mtime.
    """
    path = build_dir / "gen" / src.name
    data = src.text.encode()
    if not (path.is_file() and path.read_bytes() == data):
        atomic_write_bytes(str(path), data)
    return path


class JitSpec:
    """Specification for a JIT-compiled CUDA module.

    Encapsulates source files, compiler flags, and include directories.
    Compilation uses Ninja (via ``cpp_ext``) for parallel builds with
    dependency tracking.  Concurrent builds of the same library are
    serialised via file locks (``cubin_loader``).
    """

    def __init__(
        self,
        name: str,
        sources: Sequence[Union[Path, str, GeneratedSource]],
        extra_cuda_cflags: Optional[List[str]] = None,
        extra_include_dirs: Optional[List[Path]] = None,
        extra_ldflags: Optional[List[str]] = None,
    ):
        self.name = name
        self.sources: List[Source] = [
            s if isinstance(s, GeneratedSource) else Path(s) for s in sources
        ]
        self.extra_cuda_cflags = extra_cuda_cflags or []
        self.extra_include_dirs = [Path(d) for d in (extra_include_dirs or [])]
        self.extra_ldflags = extra_ldflags or []

    def _content_hash(self) -> str:
        """The cache key: what is compiled, how, and by which tools.

        What: the sources (generated ones by their text), OASR's headers by
        relative path and content, and CUTLASS's version.  How: the expanded
        compile and link commands (:func:`~oasr.jit.cpp_ext.build_identity`),
        whatever put each flag there -- the module, ``OASR_EXTRA_*``, ``CC`` /
        ``CXX``, the arch list.  Which tools: nvcc's build, the host compilers'
        and TVM-FFI's versions.  Not where the checkout is: its root is
        abstracted out of the commands, and nothing under it is keyed by path.
        """
        h = hashlib.sha256()
        h.update(self.name.encode())
        h.update(
            build_identity(
                extra_cuda_cflags=self.extra_cuda_cflags,
                extra_ldflags=self.extra_ldflags,
                extra_include_dirs=self.extra_include_dirs,
            ).encode()
        )
        for src in sorted(self.sources, key=_source_order):
            if isinstance(src, GeneratedSource):
                h.update(src.name.encode())
                h.update(src.text.encode())
            elif src.exists():
                h.update(src.read_bytes())
            else:
                h.update(str(src).encode())
        for root, hdr in _project_headers():
            h.update(str(hdr.relative_to(root)).encode())
            h.update(hdr.read_bytes())
        # Third-party headers count too: a CUTLASS submodule bump changes the
        # generated code for every GEMM/BMM/Conv2D module.  See
        # ``env.cutlass_version_stamp`` for why this is version.h and not the
        # whole tree.
        for _inc, version_h in env.cutlass_version_stamp():
            h.update(version_h)
        # And the compiler: ptxas register allocation -- and with it which tile
        # wins -- moves between patch releases, and a toolkit upgrade otherwise
        # keeps loading libraries the old nvcc built (and the tuning results
        # measured on them).
        h.update(_nvcc_identity().encode())
        return h.hexdigest()[:16]

    def _get_lib_dir(self) -> Path:
        """Get the build directory for this module."""
        content_hash = self._content_hash()
        return env.OASR_JIT_DIR / self.name / content_hash

    def _get_lib_path(self) -> Path:
        """Get the path to the compiled shared library."""
        return self._get_lib_dir() / f"{self.name}.so"

    def _compile(self, lib_path: str, jobs: Optional[int] = None) -> None:
        """Compile sources into a shared library at exactly ``lib_path`` (``jobs`` parallel).

        Under :func:`~oasr.jit.cubin_loader.locked_compile` that is a staging
        name in the module's build directory, not the cached ``.so``.  The
        generated sources are written there too, beside the library they make.
        """
        env.require_sources(f"module {self.name!r}")
        require_known_cuda_arch(f"module {self.name!r}")
        output = Path(lib_path)
        build_dir = output.parent
        build_dir.mkdir(parents=True, exist_ok=True)
        sources = [
            _materialize(s, build_dir) if isinstance(s, GeneratedSource) else s
            for s in self.sources
        ]

        ninja_content = generate_ninja_build_for_op(
            name=self.name,
            sources=sources,
            extra_cuda_cflags=self.extra_cuda_cflags,
            extra_include_dirs=self.extra_include_dirs,
            extra_ldflags=self.extra_ldflags,
            build_dir=build_dir,
            output=output,
        )
        ninja_file = build_dir / "build.ninja"
        write_if_different(ninja_file, ninja_content)

        verbose = logger.isEnabledFor(logging.DEBUG)
        run_ninja(workdir=build_dir, ninja_file=ninja_file, verbose=verbose, jobs=jobs)

    def build_and_load(self):
        """Build if needed (with file-lock protection), then load the module.

        Returns a ``tvm_ffi.Module`` handle.  Functions exported via
        ``TVM_FFI_DLL_EXPORT_TYPED_FUNC`` are accessible as attributes
        or via indexing (e.g., ``module["layernorm"]``).

        The check runs without the lock: ``locked_compile`` publishes with an
        atomic rename, so a library under the final name is a finished one.
        It is still a completeness check, not an existence check, because a
        truncated library kills the process in ``dlopen`` rather than raising.

        A build that failed is **not retried in this process**: the next call
        raises :class:`~oasr.jit.errors.JitBuildError` carrying the first
        failure, at once.  The failure is a property of the key -- the same
        sources, flags and tools -- and every family's module getter is
        ``functools.cache``-wrapped, which remembers results but not
        exceptions, so each call used to pay the whole compile again.
        :func:`forget_failed_builds` re-arms it; a lock-wait timeout is not a
        build failure and is not remembered.
        """
        lib_path = self._get_lib_path()
        failed = _FAILED_BUILDS.get(str(lib_path))
        if failed is not None:
            raise JitBuildError(
                f"module {self.name!r} failed to build earlier in this process and is not "
                f"rebuilt (oasr.jit.core.forget_failed_builds() retries it). The failure:\n"
                f"{failed}"
            )
        if not is_complete_shared_object(lib_path):
            # A cold cache compiles each module once, for seconds to minutes,
            # and a start-up that says nothing while it does looks hung.
            logger.info(
                "compiling CUDA kernel module %r (first use on this machine; cached in %s)",
                self.name,
                lib_path.parent.parent.parent,
            )
            started = time.perf_counter()
            try:
                locked_compile(str(lib_path), self._compile)
            except JitBuildLockTimeout:
                raise
            except Exception as exc:
                _FAILED_BUILDS[str(lib_path)] = str(exc)[-_FAILURE_TAIL:]
                raise
            logger.info(
                "compiled CUDA kernel module %r in %.0f s", self.name, time.perf_counter() - started
            )
        import tvm_ffi

        from .errors import register as register_errors

        register_errors()
        module = tvm_ffi.load_module(str(lib_path))
        _mark_used(lib_path.parent)
        return module


def _mark_used(key_dir: Path) -> None:
    """Stamp a key directory as used now, for :func:`prune_cache`.  Never raises.

    The library's own mtime is its build time, so a module built months ago and
    loaded every day would read as unused without this.
    """
    try:
        (key_dir / _LAST_USED).touch()
    except OSError:  # a read-only cache is still a cache
        pass


# ---------------------------------------------------------------------------
# JinjaJitSpec
# ---------------------------------------------------------------------------


class JinjaJitSpec(JitSpec):
    """JitSpec that generates source files from Jinja2 templates.

    Instead of compiling static source files, this renders a Jinja2 template
    with baked-in configuration (tile sizes, SM version, etc.) to produce
    a self-contained ``.cu`` (a :class:`GeneratedSource`) that instantiates
    exactly one kernel config.
    """

    def __init__(
        self,
        name: str,
        template_name: str,
        template_vars: dict,
        extra_cuda_cflags: Optional[List[str]] = None,
        extra_include_dirs: Optional[List[Path]] = None,
        extra_ldflags: Optional[List[str]] = None,
    ):
        self.template_name = template_name
        self.template_vars = template_vars

        # Render template to generated source file
        gen_src = self._render_source(name)

        super().__init__(
            name=name,
            sources=[gen_src],
            extra_cuda_cflags=extra_cuda_cflags,
            extra_include_dirs=extra_include_dirs,
            extra_ldflags=extra_ldflags,
        )

    def _render_source(self, name: str) -> GeneratedSource:
        """Render the Jinja template to the text of a generated .cu file."""
        from .templates import render_template

        return GeneratedSource(
            f"{name}.cu", render_template(self.template_name, **self.template_vars)
        )


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------


def _default_cuda_cflags(gencode_target: Optional[str] = None) -> List[str]:
    """Standard OASR NVCC flags used by all kernel modules.

    *gencode_target* replaces the capability's default target (``"100a"`` for a
    module whose instructions the ``sm_100f`` family target does not enable).
    """
    target_sm = _get_target_sm()
    major, minor = _get_cuda_arch()
    sm = major * 10 + minor
    arch = gencode_target or _gencode_target(sm, major)
    return [
        "-std=c++17",
        "-O3",
        # Release asserts, as CUTLASS's own builds compile.  Without it CuTe's
        # device-side assert()s become __assertfail calls inside the mainloop,
        # and ptxas serialises every wgmma across a function call ("C7510:
        # wgmma pipeline crossing function boundary") -- all ten kernels of
        # every SM90 GEMM variant, the plain ones included (measured
        # 2026-10-01: 10 warnings per TU, 0 with -DNDEBUG).  OASR's own sources
        # contain no assert(); this only drops the libraries' debug checks.
        "-DNDEBUG",
        "--use_fast_math",
        "-DENABLE_BF16",
        f"-DOASR_TARGET_SM={target_sm}",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
    ]


def gen_jit_spec(
    name: str,
    sources: Sequence[Union[Path, GeneratedSource]],
    extra_cuda_cflags: Optional[List[str]] = None,
    extra_ldflags: Optional[List[str]] = None,
    gencode_target: Optional[str] = None,
) -> JitSpec:
    """Create a JitSpec with standard OASR compilation flags.

    *gencode_target* overrides the device's default ``compute_X``/``sm_X`` suffix
    (see :func:`_default_cuda_cflags`); it is part of the flags, so of the cache key.
    """
    return JitSpec(
        name=name,
        sources=sources,
        extra_cuda_cflags=_default_cuda_cflags(gencode_target) + (extra_cuda_cflags or []),
        extra_ldflags=extra_ldflags,
    )


def gen_jinja_jit_spec(
    name: str,
    template_name: str,
    template_vars: dict,
    extra_cuda_cflags: Optional[List[str]] = None,
    extra_ldflags: Optional[List[str]] = None,
) -> JinjaJitSpec:
    """Create a JinjaJitSpec with standard OASR compilation flags.

    Like ``gen_jit_spec()`` but renders a Jinja template instead of using
    static source files.
    """
    return JinjaJitSpec(
        name=name,
        template_name=template_name,
        template_vars=template_vars,
        extra_cuda_cflags=_default_cuda_cflags() + (extra_cuda_cflags or []),
        extra_ldflags=extra_ldflags,
    )


# ---------------------------------------------------------------------------
# Cache management
# ---------------------------------------------------------------------------


def clear_cache() -> None:
    """Remove all JIT-compiled artifacts, and forget this process's failed builds."""
    if env.OASR_JIT_DIR.exists():
        shutil.rmtree(env.OASR_JIT_DIR)
    forget_failed_builds()


@dataclasses.dataclass
class PruneReport:
    """What :func:`prune_cache` found and did (or, under ``dry_run``, would do)."""

    root: Path
    #: Key directories scanned.
    keys: int = 0
    #: Bytes under the root before the prune.
    total_bytes: int = 0
    #: ``(key directory, bytes, days since last use)`` removed.
    removed: List[Tuple[Path, int, float]] = dataclasses.field(default_factory=list)
    #: Key directories left alone because a build held their lock.
    in_use: List[Path] = dataclasses.field(default_factory=list)
    dry_run: bool = False

    @property
    def freed_bytes(self) -> int:
        return sum(b for _, b, _ in self.removed)


def _tree_bytes(path: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_size
            except OSError:
                pass
    return total


def _key_last_used(key_dir: Path, module: str) -> float:
    """When a key directory was last used: its load stamp, else its library's build time.

    A key built before loads were stamped has only its library's mtime, which is
    why :func:`prune_cache` keeps each module's newest key whatever its age.  A
    key with neither -- a build that failed, or never finished -- is as old as
    the newest file a build wrote in it.  Not the directory's own mtime: that
    moves whenever any file is created in it, a lock file included, so probing a
    key would have made it look used.
    """
    stamps = []
    for name in (_LAST_USED, f"{module}.so"):
        try:
            stamps.append((key_dir / name).stat().st_mtime)
        except OSError:
            pass
    if stamps:
        return max(stamps)
    written = [
        f.stat().st_mtime
        for f in key_dir.rglob("*")
        if f.is_file() and not f.name.endswith((".lock", ".owner"))
    ]
    return max(written) if written else key_dir.stat().st_mtime


def _build_in_progress(key_dir: Path, module: str) -> bool:
    """Whether a build holds this key's lock.  Creates no lock file to find out.

    A build creates its lock file before it takes the lock, so a key without one
    has no build running.
    """
    path = key_dir / f"{module}.so.lock"
    if not path.exists():
        return False
    lock = filelock.FileLock(str(path))
    try:
        lock.acquire(timeout=0)
    except filelock.Timeout:
        return True
    lock.release()
    return False


def prune_cache(*, unused_days: float = 30.0, keep: int = 1, dry_run: bool = False) -> PruneReport:
    """Remove the cache keys nothing has used for *unused_days*.

    The cache is ``<OASR_JIT_DIR>/<module>/<key>/``, and nothing ever removed a
    key: every change to a header, a flag or the toolchain left the previous one
    behind (one cache measured 17 GiB in 2369 keys across 75 modules), and so
    did every experiment's one-off module.  This is the explicit half --
    eviction would mean a process deleting libraries another one may be about
    to load.

    Each module keeps its *keep* most recently used keys whatever their age, so
    a module built once long ago and still in use survives a first prune, before
    its loads have been stamped (:func:`_mark_used`).  A key whose build lock is
    held is left alone.  A process that already loaded a removed library keeps
    running on it; the next one to need it rebuilds it.

    Run it when no OASR process is starting up: one that has found a library
    and not yet loaded it would fail to load it if this removed it in between.
    """
    if unused_days < 0 or keep < 0:
        raise ValueError("unused_days and keep must be non-negative")
    root = env.OASR_JIT_DIR
    report = PruneReport(root=root, dry_run=dry_run)
    if not root.is_dir():
        return report
    cutoff = time.time() - unused_days * 86400.0
    for module_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        keys = [k for k in module_dir.iterdir() if k.is_dir()]
        used = {k: _key_last_used(k, module_dir.name) for k in keys}
        sizes = {k: _tree_bytes(k) for k in keys}
        report.keys += len(keys)
        report.total_bytes += sum(sizes.values())
        newest_first = sorted(keys, key=lambda k: used[k], reverse=True)
        for key_dir in newest_first[keep:]:
            if used[key_dir] >= cutoff:
                continue
            if _build_in_progress(key_dir, module_dir.name):
                report.in_use.append(key_dir)
                continue
            age = (time.time() - used[key_dir]) / 86400.0
            report.removed.append((key_dir, sizes[key_dir], age))
            if not dry_run:
                shutil.rmtree(key_dir, ignore_errors=True)
    return report
