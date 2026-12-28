# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Core JIT compilation infrastructure.

Mirrors FlashInfer's JIT architecture:
- ``cpp_ext`` for Ninja-based compilation with proper flag construction
- ``cubin_loader`` for concurrent-safe caching with file locking
- ``KernelSpec`` for the lifecycle every module follows (a precompiled copy,
  the JIT cache, a compile), whatever compiles it
- ``JitSpec`` / ``JinjaJitSpec`` for the modules ``nvcc`` builds;
  :class:`oasr.jit.cute_dsl.CuteDslJitSpec` for a CuTe-DSL kernel
"""

import abc
import dataclasses
import functools
import hashlib
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import filelock

from ..compilation_context import current_device_capability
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
from .errors import JitBuildError, JitBuildLockTimeout, JitDisabledError

logger = logging.getLogger("oasr.jit")

#: Library path -> the message of its build's failure in this process.
#:
#: Keyed by the path, so by the cache key: the same sources, flags and tools.
#: A build that failed under them fails again, and a retry costs the whole
#: compile -- minutes for a CUTLASS module -- on every call, because the module
#: getters are ``functools.cache``-wrapped and ``functools.cache`` does not
#: remember an exception.  See :meth:`JitSpec.build_and_load`.
_FAILED_BUILDS: Dict[str, str] = {}

#: Module name -> the message of its refusal, for a process that may not compile.
#:
#: ``OASR_DISABLE_JIT`` and a module nothing holds is an answer that does not
#: change while the process lives, and the callers that step down to another
#: backend (:mod:`oasr.jit.fallback`) ask again on every call: the module
#: getters are ``functools.cache``-wrapped, which remembers no exception.
#: Without this each of those calls hashed the headers and walked the providers
#: to reach the same refusal.  :func:`forget_failed_builds` clears it.
_UNAVAILABLE: Dict[str, str] = {}

#: How much of a failure's message is kept.
_FAILURE_TAIL = 4000

#: Touched in a key's directory each time its library is loaded, for
#: :func:`prune_cache`.
_LAST_USED = "last_used"


def forget_failed_builds() -> None:
    """Retry every module whose build failed in this process, on its next use.

    For a cause fixed without restarting -- disk space freed, a toolchain
    installed.  :func:`clear_cache` does this too.  Also forgets the modules a
    process that may not compile was refused (a provider installed since).
    """
    _FAILED_BUILDS.clear()
    _UNAVAILABLE.clear()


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
    A pinned module is built for one architecture, so a one-entry list is
    unambiguous cross-compilation intent — the escape hatch for a build box with
    no GPU.  Two or more entries cannot mean "the JIT target": they are the
    list of a *portable* module (``CompilationContext`` reads the same variable
    for it, :mod:`oasr.jit.portable`) and of an ahead-of-time build, which
    builds its pinned modules once per entry (:mod:`oasr.aot`).  So this leaves
    detection alone rather than silently picking the first and compiling for
    the wrong card.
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

    Asked at import (a family's default tile depends on it), so it must not
    create a CUDA context: the driver is asked first, and ``torch.cuda`` only
    once CUDA is already initialized or when the visible GPUs differ in a way
    the driver cannot order (:mod:`oasr.compilation_context`).
    """
    arch = _arch_from_env()
    if arch is not None:
        return arch
    return current_device_capability()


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
#: its own.  CUTLASS (through 4.9.0) has no *dense* FP16/BF16 GEMM collective
#: for ``arch::Sm103`` -- the SM100 dense builder's ``enable_if`` names ``Sm100``
#: (and, since 4.8, Rubin's ``Sm107``), never ``Sm103``, and the only
#: ``sm103_*`` GEMM builder is block-scaled (NVFP4/MXFP8) -- so OASR compiles
#: the Sm100 collectives and reaches B300 through the CUDA *family* target
#: ``sm_100f`` instead.  See :data:`_GENCODE_TARGET`.
#:
#: **sm_107 (Rubin)** is absent on purpose.  CUTLASS 4.8 made the Sm100 dense
#: builders accept ``arch::Sm107``, but its targets (``sm_107a`` / ``sm_107f``)
#: need a CUDA 13.4 toolkit and an R615 driver, and nothing here has been built
#: or run on one: it is refused by name until a family is measured for it.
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


def _headers_digest() -> bytes:
    """One digest of everything a source may include: the part of a key no module owns.

    OASR's headers by relative path and content, then CUTLASS's version: a
    submodule bump changes the generated code for every GEMM/BMM/Conv2D module
    (``env.cutlass_version_stamp`` says why that is version.h and not the whole
    tree).  Read from disk on every call -- a header edited under a running
    process changes the next key -- so a caller that needs two keys for one
    module computes this once and passes it to both.
    """
    h = hashlib.sha256()
    for root, hdr in _project_headers():
        h.update(str(hdr.relative_to(root)).encode())
        h.update(hdr.read_bytes())
    for _inc, version_h in env.cutlass_version_stamp():
        h.update(version_h)
    return h.digest()


def jit_disabled() -> bool:
    """Whether ``OASR_DISABLE_JIT`` forbids compiling (``1``, ``true``, ``yes``, ``on``)."""
    return os.environ.get("OASR_DISABLE_JIT", "").strip().lower() in ("1", "true", "yes", "on")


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


class KernelSpec(abc.ABC):
    """One kernel module, however it is compiled: the lifecycle all of them follow.

    Two kinds exist.  :class:`JitSpec` is a module of C++/CUDA sources that
    ``nvcc`` and ninja build into a shared library;
    :class:`~oasr.jit.cute_dsl.CuteDslJitSpec` is one CuTe-DSL kernel, compiled
    by the DSL in this process and kept as an object file.  Both are found in
    the same three places, in the same order (:meth:`build_and_load`), both are
    recognised in a precompiled provider by a *source key* and a target list,
    and both refuse to compile under ``OASR_DISABLE_JIT``.  A subclass says
    what the module is (:meth:`source_key`, :meth:`gencode_targets`), where its
    cached copy lives (:meth:`_get_lib_path`), and how to compile and load it.
    """

    name: str
    #: ``"pinned"`` to one architecture, ``"portable"`` across several
    #: (:func:`gen_portable_jit_spec`), or ``"cute_dsl"``.
    mode: str = "pinned"
    #: Where the loaded module came from: ``"aot"``, ``"cache"`` or
    #: ``"built"``; ``None`` until it is loaded.
    origin: Optional[str] = None
    #: Why each precompiled candidate was passed over, from the last lookup.
    aot_misses: List[str]

    @abc.abstractmethod
    def gencode_targets(self) -> Tuple[str, ...]:
        """The architectures this module is compiled for (``("120a",)``)."""

    @abc.abstractmethod
    def source_key(self, headers: Optional[bytes] = None) -> str:
        """What this module is, wherever and with whatever tools it is built."""

    @abc.abstractmethod
    def _get_lib_path(self, headers: Optional[bytes] = None) -> Path:
        """Where the JIT cache keeps this module: a path named by its content."""

    @abc.abstractmethod
    def build(self, headers: Optional[bytes] = None, jobs: Optional[int] = None) -> Path:
        """Compile this module into the JIT cache and return its path."""

    @abc.abstractmethod
    def load(self, lib_path: Path):
        """Load the compiled module at *lib_path*."""

    def _key_context(self) -> Optional[bytes]:
        """What both keys of one lookup share, computed once (the headers' digest)."""
        return None

    def provider_file(self) -> Path:
        """Where a provider keeps this module, relative to the provider's directory."""
        return Path(self.name) / f"{self.name}.so"

    def _is_complete(self, lib_path: Path) -> bool:
        # A completeness check, not an existence check: a truncated library
        # kills the process in ``dlopen`` rather than raising.
        return is_complete_shared_object(lib_path)

    def aot_module(self, headers: Optional[bytes] = None):
        """``(module, reasons)``: this module's precompiled copy, if this process may load one.

        See :func:`oasr.jit.artifacts.find`; *reasons* says why each candidate
        that was passed over was.
        """
        from . import artifacts

        return artifacts.find(self.name, self.source_key(headers), self.gencode_targets())

    @property
    def is_aot(self) -> bool:
        """Whether a precompiled copy would be loaded instead of the JIT cache's."""
        return self.aot_module()[0] is not None

    def try_load(self, headers: Optional[bytes] = None):
        """The module, if a library that is known to be it exists; else ``None``.

        Two kinds are known without building: a precompiled one whose manifest
        names these sources and flags and whose architectures cover this
        device's, and the JIT cache's, which is named by its content.  The
        precompiled one is tried first.  One that does not load -- a library it
        needs is missing, the file is damaged -- is reported and passed over
        rather than raised: the cache or a compile can still serve.
        """
        if headers is None:
            headers = self._key_context()
        artifact, reasons = self.aot_module(headers)
        self.aot_misses = reasons
        if artifact is not None:
            try:
                module = self.load(artifact.path)
            except Exception as exc:  # noqa: BLE001 - fall back to the cache or a build
                logger.warning(
                    "precompiled module %r at %s did not load (%s); using the JIT cache instead",
                    self.name,
                    artifact.path,
                    exc,
                )
                self.aot_misses = reasons + [f"{artifact.path}: did not load ({exc})"]
            else:
                self.origin = "aot"
                return module
        lib_path = self._get_lib_path(headers)
        if self._is_complete(lib_path):
            module = self.load(lib_path)
            _mark_used(lib_path.parent)
            self.origin = "cache"
            return module
        return None

    def _disabled_message(self, lib_path: Path) -> str:
        from . import artifacts

        looked = [f"  {p.label} ({p.root}), from {p.origin}" for p in artifacts.providers()]
        lines = [
            f"kernel module {self.name!r} is not precompiled for this device "
            f"({', '.join(self.gencode_targets())}), and OASR_DISABLE_JIT forbids compiling it.",
            (
                "Precompiled providers found:"
                if looked
                else "No precompiled provider was found "
                "(OASR_AOT_DIR, the package's own _data/aot, the oasr.jit_cache entry points)."
            ),
            *looked,
        ]
        misses = getattr(self, "aot_misses", None) or []
        if misses:
            lines += ["This module in them:"] + [f"  {why}" for why in misses]
        lines += [
            f"JIT cache: {lib_path} is absent.",
            "Build it with `python -m oasr.aot --out-dir DIR` and point OASR_AOT_DIR at DIR, "
            "or unset OASR_DISABLE_JIT to compile on first use.",
        ]
        return "\n".join(lines)

    def build_and_load(self):
        """The module: loaded if a valid library exists, compiled first if not.

        The lifecycle every module follows, precompiled or not
        (:meth:`try_load`, :meth:`build`, :meth:`load`):

        1. a precompiled copy that matches this spec and this device;
        2. the JIT cache's library;
        3. a compile into the JIT cache -- unless ``OASR_DISABLE_JIT`` is set,
           in which case the call raises
           :class:`~oasr.jit.errors.JitDisabledError` naming the module and
           what was looked at, instead of starting a compiler.
        """
        refused = _UNAVAILABLE.get(self.name)
        if refused is not None and jit_disabled():
            raise JitDisabledError(refused)
        headers = self._key_context()
        module = self.try_load(headers)
        if module is not None:
            return module
        try:
            lib_path = self.build(headers)
        except JitDisabledError as exc:
            _UNAVAILABLE[self.name] = str(exc)
            raise
        module = self.load(lib_path)
        _mark_used(lib_path.parent)
        self.origin = "built"
        return module


class JitSpec(KernelSpec):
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
        #: ``"pinned"`` to one architecture (``OASR_TARGET_SM``, one target) or
        #: ``"portable"`` across those its flags list (:func:`gen_portable_jit_spec`).
        self.mode = "pinned"
        self.origin = None
        self.aot_misses = []

    def gencode_targets(self) -> Tuple[str, ...]:
        """The ``compute_X`` / ``sm_X`` targets this module is compiled for.

        One for a pinned module (``("120a",)``), several for a portable one.  A
        spec that names none is given the compilation context's by
        :func:`~oasr.jit.cpp_ext.build_cuda_cflags`, so the same are reported.
        """
        prefix = "-gencode=arch=compute_"
        named = [
            f[len(prefix) :].split(",")[0] for f in self.extra_cuda_cflags if f.startswith(prefix)
        ]
        if named:
            return tuple(named)
        from ..compilation_context import CompilationContext

        return tuple(CompilationContext().gencode_targets())

    def source_key(self, headers: Optional[bytes] = None) -> str:
        """What this module is, wherever and with whatever tools it is built.

        The sources (a generated one by its text), the project's headers and
        CUTLASS's version, and the flags the spec itself declares -- without the
        ``-gencode`` targets, which :meth:`gencode_targets` reports and a
        precompiled module is matched on separately (a binary built for more
        architectures serves a process that needs fewer).  No compiler is
        asked, and no path outside the checkout is read: a machine with no CUDA
        toolkit computes the same key as the one that built the module, which is
        how a precompiled copy is recognised (:func:`oasr.jit.artifacts.find`).
        """
        h = hashlib.sha256(b"oasr-source-key-1")
        h.update(self.name.encode())
        root = str(env.OASR_PROJECT_ROOT)
        declared = {
            "cuda_cflags": [f for f in self.extra_cuda_cflags if not f.startswith("-gencode=")],
            "ldflags": list(self.extra_ldflags),
            "include_dirs": [str(d) for d in self.extra_include_dirs],
        }
        h.update(json.dumps(declared, sort_keys=True).replace(root, "<oasr>").encode())
        self._update_with_sources(h)
        h.update(headers if headers is not None else _headers_digest())
        return h.hexdigest()[:16]

    def _update_with_sources(self, h) -> None:
        for src in sorted(self.sources, key=_source_order):
            if isinstance(src, GeneratedSource):
                h.update(src.name.encode())
                h.update(src.text.encode())
            elif src.exists():
                h.update(src.read_bytes())
            else:
                h.update(str(src).encode())

    def _content_hash(self, headers: Optional[bytes] = None) -> str:
        """The JIT cache key: what is compiled, how, and by which tools.

        What: the sources (generated ones by their text), OASR's headers by
        relative path and content, and CUTLASS's version.  How: the expanded
        compile and link commands (:func:`~oasr.jit.cpp_ext.build_identity`),
        whatever put each flag there -- the module, ``OASR_EXTRA_*``, ``CC`` /
        ``CXX``, the arch list.  Which tools: nvcc's build, the host compilers'
        and TVM-FFI's versions.  Not where the checkout is: its root is
        abstracted out of the commands, and nothing under it is keyed by path.

        Stricter than :meth:`source_key`, on purpose: this names a library in a
        cache this machine writes, so anything that could change the binary
        changes the name.  *headers* is :func:`_headers_digest`, for a caller
        that computes both keys.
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
        self._update_with_sources(h)
        # The project's headers, and CUTLASS's version: see ``_headers_digest``.
        h.update(headers if headers is not None else _headers_digest())
        # And the compiler: ptxas register allocation -- and with it which tile
        # wins -- moves between patch releases, and a toolkit upgrade otherwise
        # keeps loading libraries the old nvcc built (and the tuning results
        # measured on them).
        h.update(_nvcc_identity().encode())
        return h.hexdigest()[:16]

    def _key_context(self) -> Optional[bytes]:
        return _headers_digest()

    def _get_lib_dir(self, headers: Optional[bytes] = None) -> Path:
        """Get the build directory for this module."""
        content_hash = self._content_hash(headers)
        return env.OASR_JIT_DIR / self.name / content_hash

    def _get_lib_path(self, headers: Optional[bytes] = None) -> Path:
        """Get the path to the compiled shared library."""
        return self._get_lib_dir(headers) / f"{self.name}.so"

    def _compile(self, lib_path: str, jobs: Optional[int] = None) -> None:
        """Compile sources into a shared library at exactly ``lib_path`` (``jobs`` parallel).

        Under :func:`~oasr.jit.cubin_loader.locked_compile` that is a staging
        name in the module's build directory, not the cached ``.so``.  The
        generated sources are written there too, beside the library they make.
        """
        env.require_sources(f"module {self.name!r}")
        if self.mode != "portable":
            # A pinned module is built for *the* device, which must then be
            # known.  A portable one lists its own targets and needs no device.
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

    def build(self, headers: Optional[bytes] = None, jobs: Optional[int] = None) -> Path:
        """Compile this module into the JIT cache and return the library's path.

        Under the module's file lock, and published with an atomic rename, so a
        library under the final name is a finished one.  A build that failed is
        **not retried in this process**: the next call raises
        :class:`~oasr.jit.errors.JitBuildError` carrying the first failure, at
        once.  The failure is a property of the key -- the same sources, flags
        and tools -- and every family's module getter is
        ``functools.cache``-wrapped, which remembers results but not
        exceptions, so each call used to pay the whole compile again.
        :func:`forget_failed_builds` re-arms it; a lock-wait timeout is not a
        build failure and is not remembered.
        """
        lib_path = self._get_lib_path(headers)
        failed = _FAILED_BUILDS.get(str(lib_path))
        if failed is not None:
            raise JitBuildError(
                f"module {self.name!r} failed to build earlier in this process and is not "
                f"rebuilt (oasr.jit.core.forget_failed_builds() retries it). The failure:\n"
                f"{failed}"
            )
        if is_complete_shared_object(lib_path):
            return lib_path
        if jit_disabled():
            raise JitDisabledError(self._disabled_message(lib_path))
        # A cold cache compiles each module once, for seconds to minutes,
        # and a start-up that says nothing while it does looks hung.
        logger.info(
            "compiling CUDA kernel module %r (first use on this machine; cached in %s)",
            self.name,
            lib_path.parent.parent.parent,
        )
        started = time.perf_counter()
        compile_fn = self._compile if jobs is None else functools.partial(self._compile, jobs=jobs)
        try:
            locked_compile(str(lib_path), compile_fn)
        except JitBuildLockTimeout:
            raise
        except Exception as exc:
            _FAILED_BUILDS[str(lib_path)] = str(exc)[-_FAILURE_TAIL:]
            raise
        logger.info(
            "compiled CUDA kernel module %r in %.0f s", self.name, time.perf_counter() - started
        )
        return lib_path

    def load(self, lib_path: Path):
        """Load the library at *lib_path* through TVM-FFI.

        Returns a ``tvm_ffi.Module``: functions exported with
        ``TVM_FFI_DLL_EXPORT_TYPED_FUNC`` are its attributes.
        """
        import tvm_ffi

        from .errors import register as register_errors

        register_errors()
        return tvm_ffi.load_module(str(lib_path))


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


def _common_cuda_cflags() -> List[str]:
    """The NVCC flags every kernel module is built with, whatever it targets."""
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
    ]


def _default_cuda_cflags(gencode_target: Optional[str] = None) -> List[str]:
    """Standard OASR NVCC flags of a **pinned** module: one architecture, named.

    ``OASR_TARGET_SM`` and the one ``-gencode`` go together: the sources
    instantiate that family alone and the binary holds that target alone.
    *gencode_target* replaces the capability's default target (``"100a"`` for a
    module whose instructions the ``sm_100f`` family target does not enable).
    """
    target_sm = _get_target_sm()
    major, minor = _get_cuda_arch()
    sm = major * 10 + minor
    arch = gencode_target or _gencode_target(sm, major)
    return _common_cuda_cflags() + [
        f"-DOASR_TARGET_SM={target_sm}",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
    ]


def gen_portable_jit_spec(
    name: str,
    sources: Sequence[Union[Path, GeneratedSource]],
    cuda_arch_list: Optional[str] = None,
    extra_cuda_cflags: Optional[List[str]] = None,
    extra_ldflags: Optional[List[str]] = None,
) -> JitSpec:
    """A JitSpec for a **portable** module: several architectures in one binary.

    No ``OASR_TARGET_SM``, so a launcher written against ``OASR_DISPATCH_SM``
    instantiates every architecture it knows and picks one from the device at
    run time; and one ``-gencode`` per architecture of the compilation context
    (*cuda_arch_list*, else ``OASR_CUDA_ARCH_LIST``, else the visible devices).
    Only sources written for it build this way: see :mod:`oasr.jit.portable`.
    """
    from ..compilation_context import CompilationContext

    targets = CompilationContext(cuda_arch_list).get_nvcc_flags_list()
    spec = JitSpec(
        name=name,
        sources=sources,
        extra_cuda_cflags=_common_cuda_cflags() + targets + (extra_cuda_cflags or []),
        extra_ldflags=extra_ldflags,
    )
    spec.mode = "portable"
    return spec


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
    """Whether a build holds one of this key's locks.  Creates no lock file to find out.

    A build creates its lock file before it takes the lock, so a key without one
    has no build running.  An nvcc module has one lock (``<module>.so.lock``);
    a CuTe-DSL key directory has one per kernel object in it.
    """
    for path in sorted(key_dir.glob("*.lock")):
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
