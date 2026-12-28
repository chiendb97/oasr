# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""CuTe-DSL kernels kept on disk: compiled once, then loaded like any other module.

A CuTe-DSL kernel is Python that ``cutlass.cute.compile`` turns into a cubin
and its host launcher.  Compiled that way alone it lives in the process that
compiled it, so every start paid for every kernel again -- a second or two each
for attention, a handful per model.  Here a kernel follows the lifecycle of
every other module (:class:`~oasr.jit.core.KernelSpec`):

1. a precompiled copy in an ahead-of-time provider (:mod:`oasr.jit.artifacts`);
2. the JIT cache's: ``<OASR_JIT_DIR>/cute_<family>/<key>/<kernel>.o``;
3. a compile, exported to that path -- unless ``OASR_DISABLE_JIT`` forbids it.

The mechanism is FlashInfer's (``flashinfer/jit/cute_dsl_core.py``): the
kernel is compiled with ``--enable-tvm-ffi``, exported as one relocatable
object with ``export_to_c``, and reloaded with ``cute.runtime.load_module``.
The object is what a process calls whether it compiled the kernel or found it,
so a cache hit and a miss run the same code.  What differs is the store: this
cache is addressed by content like the rest of ``OASR_JIT_DIR`` -- a key
directory per (sources, target, compiler stack) -- where FlashInfer keeps one
directory per module and wipes it when its ``meta.json`` no longer matches.
An edit therefore leaves the old key for ``oasr jit prune`` rather than
deleting objects another process may be about to load.

**What a kernel is** decides both keys, and it is five things:

* *its sources*: every file under ``oasr/kernels/cute`` and the module that
  compiles the family (the descriptors and options it passes are part of what
  is compiled);
* *its parameters*: the caller's full specialization, which names the object
  (:func:`kernel_name`) -- the same values the in-process ``functools.cache``
  is keyed on;
* *its target*: ``sm_120a``, named to the compiler explicitly
  (:func:`compile_options`), so OASR's device and the DSL's agree;
* *how it is compiled*: the options every compile is given and how its
  launcher is exported (:func:`compile_options`, :func:`export_options`).
  Each names a setting whose default the DSL has moved between releases.  The
  JIT cache also keys the DSL's own environment (``CUTE_DSL_*``), which the DSL
  applies on top of those options; a provider is matched on what OASR
  declares, as an ``nvcc`` module's is;
* *the compiler stack*: every installed ``nvidia-cutlass-dsl*`` distribution
  and TVM-FFI.  The JIT cache also keys their ``RECORD`` (a rebuilt wheel of
  one version is another compiler); a provider is matched on names and
  versions, so one build serves every install of those versions.

Compiling needs a CUDA device even when the target is another architecture:
the descriptors a compile site hands the DSL are device tensors, and a host
tensor is the wrong address space for a global-memory copy.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import platform
import re
import sys
import sysconfig
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import env
from .core import _UNAVAILABLE, KernelSpec, _get_cuda_arch, _mark_used, jit_disabled
from .cubin_loader import atomic_write_bytes, is_complete_shared_object, locked_compile
from .errors import JitDisabledError

__all__ = [
    "MODE",
    "CuteDslJitSpec",
    "build_and_load",
    "cached_kernels",
    "compile_options",
    "compile_target",
    "export_options",
    "forget",
    "forget_sources",
    "kernel_name",
    "persistence_enabled",
    "spec_from_identity",
]

logger = logging.getLogger("oasr.jit")

#: ``KernelSpec.mode`` of a CuTe-DSL kernel, and its ``mode`` in a manifest.
MODE = "cute_dsl"

#: The on-disk format: bump it when what is exported, or how, changes.
_FORMAT = "oasr-cute-dsl-1"

_KERNEL_ROOT = env._PACKAGE_DIR / "kernels" / "cute"

#: The DSL's compiler options are process-global, even for distinct kernels.
_COMPILE_LOCK = threading.RLock()


def _reset_compile_lock() -> None:
    global _COMPILE_LOCK
    _COMPILE_LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_compile_lock)

#: Modules the loader returned, kept alive for the life of the process: a
#: kernel is a function of one, and a CUDA graph may hold its address.
_LOADED: List[Any] = []

#: ``family -> compile site``: how a kernel is rebuilt from its recorded
#: identity alone (:func:`spec_from_identity`).  A family registers the
#: function that takes the identity's ``params`` and returns its spec.
_FAMILIES: Dict[str, Callable[[Mapping[str, Any]], "CuteDslJitSpec"]] = {}

_WARNED: set = set()


def _warn_once(key: str, message: str, *args: Any) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(message, *args)


def persistence_enabled() -> bool:
    """Whether compiled CuTe-DSL kernels are kept on disk (``OASR_CUTE_PERSIST``, default on)."""
    return os.environ.get("OASR_CUTE_PERSIST", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def compile_target() -> str:
    """The DSL target a kernel is compiled for: ``sm_89``, ``sm_90a``, ``sm_120a``.

    ``CUTE_DSL_ARCH`` when it is set -- the DSL's own variable, read as the
    DSL reads it -- else the architecture OASR compiles everything for
    (``OASR_CUDA_ARCH_LIST`` or the device), spelled the way the DSL spells
    its default.
    """
    explicit = os.environ.get("CUTE_DSL_ARCH", "").strip()
    if explicit:
        return explicit
    major, minor = _get_cuda_arch()
    return f"sm_{major}{minor}{'a' if major >= 9 else ''}"


#: What every kernel is compiled with besides its target, and part of both keys.
#:
#: ``--divmod-semantics`` is named because its default is moving: CuTe DSL 4.9
#: began taking signed ``%`` (and floating ``%`` and ``//``) to Python's
#: semantics, and a compile that says nothing keeps the old lowering and warns
#: at every site it cannot prove unaffected.  The kernels take ``%`` of
#: non-negative indices only, so both semantics compute the same values;
#: ``legacy`` keeps the instructions they were measured with, and says so.
_COMPILE_FLAGS = "--enable-tvm-ffi --divmod-semantics=legacy"

#: ``platform.machine() -> the CPU an exported launcher is compiled for``.
#:
#: A kernel's object is a cubin and the host code that launches it, and the DSL
#: compiles that host code for the CPU it is running on unless told otherwise
#: (``export_to_c(host_cpu=...)``, since 4.9): built where AVX is available it
#: uses it, and faults on a CPU without.  A provider is built on one machine
#: and loaded on others, and the JIT cache's objects are what a provider is
#: copied from, so every export names the baseline of its architecture.  The
#: cubin is the same either way.
_EXPORT_HOST_CPU = {"x86_64": "x86-64"}


def compile_options(*, export: bool = False) -> Dict[str, Any]:
    """Keyword arguments for ``cute.compile``: :data:`_COMPILE_FLAGS`, and the target by name.

    Every compile site passes these, so the object a site exports is the one
    :class:`CuteDslJitSpec` keyed.  ``--gpu-arch`` at the device's own
    architecture is what the DSL would have chosen (the objects are
    byte-identical); naming it is what makes another target possible.
    *export* adds ``no_jit_engine``: the kernel is only exported and reloaded,
    so the DSL's execution engine is work nothing uses -- and the object is the
    same without it.
    """
    options: Dict[str, Any] = {"options": f"{_COMPILE_FLAGS} --gpu-arch={compile_target()}"}
    if export:
        options["no_jit_engine"] = True
    return options


def export_options() -> Dict[str, Any]:
    """Keyword arguments for ``export_to_c``: the launcher's CPU (:data:`_EXPORT_HOST_CPU`)."""
    cpu = _EXPORT_HOST_CPU.get(platform.machine())
    return {"host_cpu": cpu} if cpu else {}


def _declared_settings() -> str:
    """What OASR asks of every compile and export: the part of both keys no kernel owns."""
    return json.dumps({"compile": _COMPILE_FLAGS, "export": export_options()}, sort_keys=True)


def _dsl_environment() -> str:
    """Every ``CUTE_DSL_*`` setting of this process: part of the JIT cache's key.

    The DSL applies its environment on top of the options a compile is given:
    the optimisation level and passes (``CUTE_DSL_COMPILER_OPT``), assertions,
    line info, which pipeline lowers the kernel
    (``CUTE_DSL_USE_EXTENSION_COMPILER``).  A kernel compiled under one is
    another kernel.  All of them are keyed, not the ones known to matter: a
    variable that changes only what is printed or kept costs a second copy of
    an object, where one that changes the code and is not keyed costs a stale
    kernel that nothing reports -- and a variable such as ``CUTE_DSL_KEEP``
    acts only when a kernel is compiled, which a cache hit would skip.
    ``CUTE_DSL_ARCH`` is the exception: it is the target, keyed by name.

    Not part of a provider's key, like ``OASR_EXTRA_CUDAFLAGS`` for an ``nvcc``
    module: a provider is matched on what OASR declares.
    """
    settings = sorted(
        (name, value)
        for name, value in os.environ.items()
        if name.startswith(("CUTE_DSL_", "CUTE_EXPERIMENTAL_DSL_")) and name != "CUTE_DSL_ARCH"
    )
    return "\n".join(f"{name}={value}" for name, value in settings)


def _sanitize(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_]", "_", name)


def kernel_name(label: str, params: Mapping[str, Any]) -> str:
    """The file and symbol name of one specialization: *label* and a digest of *params*.

    *params* is the whole specialization -- every value the compiled kernel
    depends on that is not in its sources -- so two kernels differ exactly
    when their names do.  *label* is for people reading a cache directory.
    """
    blob = json.dumps(params, sort_keys=True, default=str).encode()
    return f"{_sanitize(label)}_{hashlib.sha256(blob).hexdigest()[:12]}"


@functools.lru_cache(maxsize=None)
def _sources_digest(sources: Tuple[str, ...]) -> Optional[str]:
    """One digest of the kernel tree and *sources*; ``None`` if any cannot be read.

    Unreadable means "do not cache", never "hash the rest": a key that skipped
    a file would serve a stale object after that file changed.
    """
    h = hashlib.sha256()
    try:
        tree = sorted(_KERNEL_ROOT.rglob("*.py"))
        if not tree:
            return None
        for path in tree:
            h.update(str(path.relative_to(_KERNEL_ROOT)).encode())
            h.update(path.read_bytes())
        for raw in sources:
            path = Path(raw)
            h.update(path.name.encode())
            h.update(path.read_bytes())
    except OSError as exc:
        _warn_once(
            "sources",
            "cannot read the CuTe-DSL kernel sources (%s); kernels are compiled in process "
            "and not kept",
            exc,
        )
        return None
    return h.hexdigest()


def _dsl_distributions() -> List[Any]:
    import importlib.metadata as metadata

    found = []
    for dist in metadata.distributions():
        name = (dist.metadata["Name"] or "").lower().replace("_", "-")
        if name == "apache-tvm-ffi" or name.startswith("nvidia-cutlass-dsl"):
            found.append((name, dist))
    return sorted(found, key=lambda item: item[0])


@functools.lru_cache(maxsize=1)
def _stack_fingerprint() -> str:
    """The compiler stack, strictly: what the JIT cache is keyed on.

    Every ``nvidia-cutlass-dsl*`` distribution, not the main one alone -- the
    code generator lives in the ``libs`` packages and the CUDA family is in
    their *name* -- and TVM-FFI, each with a digest of its ``RECORD`` so a
    rebuilt wheel of one version is another stack.  And the interpreter's ABI.
    """
    stack = [str(sys.implementation.cache_tag), str(sysconfig.get_config_var("SOABI"))]
    for name, dist in _dsl_distributions():
        provenance = json.dumps([dist.read_text("RECORD"), dist.read_text("direct_url.json")])
        stack.append(f"{name}=={dist.version}:{hashlib.sha256(provenance.encode()).hexdigest()}")
    return ";".join(stack)


@functools.lru_cache(maxsize=1)
def _stack_versions() -> str:
    """The compiler stack by name and version: what a provider is matched on.

    An exported object is host code against the DSL's runtime and TVM-FFI's C
    ABI.  ``RECORD`` digests differ between otherwise identical installs, and
    the interpreter matters only at call time, so neither is here: one
    provider serves every install of these versions.
    """
    return ";".join(f"{name}=={dist.version}" for name, dist in _dsl_distributions())


def forget_sources() -> None:
    """Read the kernel sources again on the next key (a file edited under a running process)."""
    _sources_digest.cache_clear()


def forget() -> None:
    """Read sources and the compiler stack again (tests, a package installed late)."""
    forget_sources()
    _stack_fingerprint.cache_clear()
    _stack_versions.cache_clear()


class CuteDslJitSpec(KernelSpec):
    """One CuTe-DSL kernel specialization.

    *compile_fn* ``(**options)`` runs ``cute.compile`` with the options it is
    given (:func:`compile_options`) and returns the compiled kernel; it is
    called only on a miss, so everything expensive -- the kernel object, its
    descriptors -- belongs inside it.  *params* is the specialization
    (:func:`kernel_name`), *sources* the files beside the kernel tree that
    decide what is compiled: the compile site's own module.
    """

    mode = MODE
    #: Whether this spec was rebuilt from a record in the JIT cache rather than
    #: asked for by a caller or a table (:func:`oasr.aot.gen_cute_dsl_specs`).
    recorded: bool = False

    def __init__(
        self,
        family: str,
        label: str,
        params: Mapping[str, Any],
        compile_fn: Callable[..., Any],
        *,
        sources: Sequence[Any] = (),
    ):
        self.family = family
        self.params: Dict[str, Any] = dict(params)
        self.kernel = kernel_name(label, self.params)
        self.module = f"cute_{family}"
        #: The name in manifests, reports and messages.
        self.name = f"{self.module}/{self.kernel}"
        self.symbol = f"oasr_{_sanitize(family)}_{self.kernel}"
        self.target = compile_target()
        self.compile_fn = compile_fn
        self.sources: Tuple[str, ...] = tuple(sorted(str(Path(s)) for s in sources))
        self.origin = None
        self.aot_misses = []

    # -- what the kernel is ------------------------------------------------

    def gencode_targets(self) -> Tuple[str, ...]:
        target = self.target
        return (target[len("sm_") :] if target.startswith("sm_") else target,)

    def _digest(self) -> Optional[str]:
        return _sources_digest(self.sources)

    def source_key(self, headers: Optional[bytes] = None) -> str:
        h = hashlib.sha256(b"oasr-cute-source-key-1")
        for part in (
            _FORMAT,
            self.name,
            self.target,
            _declared_settings(),
            self._digest() or "",
            _stack_versions(),
        ):
            h.update(part.encode())
            h.update(b"\0")
        return h.hexdigest()[:16]

    def _content_hash(self, headers: Optional[bytes] = None) -> str:
        """The JIT cache's key: the family's sources, the target, how it is compiled, the stack.

        Not the kernel: every specialization built from one set of sources by
        one compiler under one set of settings shares a directory, and is a
        file in it.  Stricter than :meth:`source_key`, like an ``nvcc``
        module's: the DSL's environment is here and not there
        (:func:`_dsl_environment`).
        """
        h = hashlib.sha256()
        for part in (
            _FORMAT,
            self.module,
            self.target,
            _declared_settings(),
            _dsl_environment(),
            self._digest() or "",
            _stack_fingerprint(),
        ):
            h.update(part.encode())
            h.update(b"\0")
        return h.hexdigest()[:16]

    def _get_lib_dir(self, headers: Optional[bytes] = None) -> Path:
        return env.OASR_JIT_DIR / self.module / self._content_hash()

    def _get_lib_path(self, headers: Optional[bytes] = None) -> Path:
        return self._get_lib_dir() / f"{self.kernel}.o"

    def provider_file(self) -> Path:
        return Path(self.module) / f"{self.kernel}.o"

    def identity(self) -> Dict[str, Any]:
        """What rebuilds this kernel elsewhere: the family and its parameters."""
        return {"family": self.family, "kernel": self.kernel, "params": self.params}

    # -- compile, export, load ---------------------------------------------

    def _is_complete(self, lib_path: Path) -> bool:
        # An object is published by an atomic rename, so one that exists is
        # whole; the ELF walk still refuses a file something else truncated.
        return is_complete_shared_object(lib_path)

    def _compile(self, *, export: bool) -> Any:
        with _COMPILE_LOCK:
            return self.compile_fn(**compile_options(export=export))

    def _export(self, staging: str) -> None:
        """Compile and write the object to *staging* (:func:`locked_compile` publishes it)."""
        compiled = self._compile(export=True)
        compiled.export_to_c(staging, function_name=self.symbol, **export_options())
        atomic_write_bytes(
            str(self._get_lib_path().with_suffix(".json")),
            (json.dumps(self.identity(), indent=1, sort_keys=True) + "\n").encode(),
        )

    def build(self, headers: Optional[bytes] = None, jobs: Optional[int] = None) -> Path:
        """Compile this kernel and publish its object in the JIT cache.

        Under the object's file lock and with an atomic rename, like a library
        (:func:`~oasr.jit.cubin_loader.locked_compile`): two processes that
        start together compile it once.
        """
        lib_path = self._get_lib_path()
        if self._is_complete(lib_path):
            return lib_path
        if jit_disabled():
            raise JitDisabledError(self._disabled_message(lib_path))
        logger.info(
            "compiling CuTe-DSL kernel %r (first use on this machine; cached in %s)",
            self.name,
            env.OASR_JIT_DIR,
        )
        started = time.perf_counter()
        locked_compile(str(lib_path), self._export)
        logger.info(
            "compiled CuTe-DSL kernel %r in %.1f s", self.name, time.perf_counter() - started
        )
        return lib_path

    def load(self, lib_path: Path):
        """The kernel in the object at *lib_path*: a TVM-FFI function taking torch tensors."""
        import cutlass.cute as cute

        from .errors import register as register_errors

        register_errors()
        module = cute.runtime.load_module(str(lib_path), enable_tvm_ffi=True)
        _LOADED.append(module)
        return getattr(module, self.symbol)

    def build_and_load(self):
        """The kernel: from a provider, from the JIT cache, or compiled now.

        With persistence off (``OASR_CUTE_PERSIST=0``), sources that cannot be
        read, or a cache that cannot be written, the kernel is compiled in
        this process and not kept -- what every kernel did before -- unless
        ``OASR_DISABLE_JIT`` is set, when it is refused like any other module.
        """
        refused = _UNAVAILABLE.get(self.name)
        if refused is not None and jit_disabled():
            raise JitDisabledError(refused)
        if not persistence_enabled() or self._digest() is None:
            return self._in_process()
        kernel = self.try_load()
        if kernel is not None:
            return kernel
        try:
            lib_path = self.build()
        except JitDisabledError as exc:
            _UNAVAILABLE[self.name] = str(exc)
            raise
        except OSError as exc:
            _warn_once(
                "unwritable",
                "the CuTe-DSL kernel cache is not writable (%s); compiling kernels in process "
                "without keeping them",
                exc,
            )
            return self._in_process()
        kernel = self.load(lib_path)
        _mark_used(lib_path.parent)
        self.origin = "built"
        return kernel

    def _in_process(self) -> Any:
        if jit_disabled():
            raise JitDisabledError(self._disabled_message(self._get_lib_path()))
        self.origin = "built"
        return self._compile(export=False)


def build_and_load(
    family: str,
    label: str,
    params: Mapping[str, Any],
    compile_fn: Callable[..., Any],
    *,
    sources: Sequence[Any] = (),
) -> Any:
    """The kernel of one specialization, through the persistent cache.

    What a compile site calls in place of ``cute.compile``; see
    :class:`CuteDslJitSpec` for the arguments.
    """
    return CuteDslJitSpec(family, label, params, compile_fn, sources=sources).build_and_load()


def register_family(family: str, from_params: Callable[[Mapping[str, Any]], CuteDslJitSpec]):
    """Say how *family*'s kernels are rebuilt from a recorded identity's ``params``."""
    _FAMILIES[family] = from_params
    return from_params


def spec_from_identity(identity: Mapping[str, Any]) -> CuteDslJitSpec:
    """The spec an identity (:meth:`CuteDslJitSpec.identity`) names, in this process.

    How an ahead-of-time build compiles the kernels a warm cache recorded, and
    how ``oasr jit status`` asks where each would be loaded from.
    """
    family = str(identity["family"])
    if family not in _FAMILIES:
        # A family registers when its compile site is imported.
        import importlib

        for module in ("attention", "mlp", "recurrent_cute"):
            importlib.import_module(f"{__package__}.{module}")
    try:
        from_params = _FAMILIES[family]
    except KeyError:
        raise KeyError(f"no CuTe-DSL kernel family {family!r}") from None
    return from_params(identity["params"])


def cached_kernels(families: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """The identities of the kernels the JIT cache holds, any key, newest first.

    What this machine has compiled: the specializations its models and traffic
    asked for, which no table lists (attention is specialized on a model's
    head count and width).  An ahead-of-time build rebuilds exactly these.
    One identity per kernel name, however many keys hold it.
    """
    wanted = None if families is None else {f"cute_{f}" for f in families}
    root = env.OASR_JIT_DIR
    found: Dict[Tuple[str, str], Tuple[float, Dict[str, Any]]] = {}
    if not root.is_dir():
        return []
    for module_dir in sorted(root.glob("cute_*")):
        if wanted is not None and module_dir.name not in wanted:
            continue
        for sidecar in module_dir.glob("*/*.json"):
            try:
                identity = json.loads(sidecar.read_text())
                key = (str(identity["family"]), str(identity["kernel"]))
                stamp = sidecar.stat().st_mtime
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if key not in found or stamp > found[key][0]:
                found[key] = (stamp, identity)
    return [identity for _stamp, identity in sorted(found.values(), key=lambda v: -v[0])]
