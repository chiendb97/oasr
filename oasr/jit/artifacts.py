# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Precompiled kernel modules: where they are looked for, and when one may be loaded.

An ahead-of-time build (``python -m oasr.aot``) writes *providers*.  A provider
is a directory holding the modules of one build and a manifest that says what
each was built from::

    <provider>/manifest.json
    <provider>/<module>/<module>.so

A pinned provider holds one architecture's modules; the portable provider holds
the modules that carry several architectures in one binary
(:mod:`oasr.jit.portable`).  Providers are found, in this order, in

1. ``OASR_AOT_DIR``: one or more directories (``os.pathsep`` between them), each
   a provider or a directory of providers;
2. the package's own ``_data/aot``, where a wheel or an image can bundle them;
3. installed packages that name a directory in the ``oasr.jit_cache``
   entry-point group, one package per architecture if they like.

**A module is loaded from a provider only when it is the module this process
would build.**  The manifest records each module's *source key* -- its sources,
the project's headers, the flags that decide what is compiled -- and the
architectures it was built for; :func:`find` returns it only when the key is
the caller's and those architectures cover the caller's.  So a kernel edited in
a checkout is compiled, not shadowed by a stale precompiled copy, and a module
built for another GPU generation is passed over with the reason kept
(:class:`~oasr.jit.errors.JitDisabledError` prints it).  Providers are never
written to at run time: they may be read-only.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import env

__all__ = [
    "ENTRY_POINT_GROUP",
    "FORMAT",
    "MANIFEST",
    "AotModule",
    "AotProvider",
    "find",
    "forget_providers",
    "provider_roots",
    "providers",
    "read_provider",
    "write_manifest",
]

logger = logging.getLogger("oasr.jit")

#: The manifest's format.  A provider written in another is not read.
FORMAT = 1
MANIFEST = "manifest.json"
#: Installed packages advertise a provider directory here.
ENTRY_POINT_GROUP = "oasr.jit_cache"


@dataclass(frozen=True)
class AotModule:
    """One precompiled module, as its provider's manifest describes it."""

    name: str
    #: :meth:`oasr.jit.core.JitSpec.source_key` of the spec it was built from.
    key: str
    #: The ``compute_X`` / ``sm_X`` targets in the binary (``("120a",)``).
    gencode: Tuple[str, ...]
    path: Path
    #: ``"pinned"`` (one architecture, chosen at build) or ``"portable"``.
    mode: str = "pinned"


@dataclass(frozen=True)
class AotProvider:
    """One ahead-of-time build's output directory."""

    root: Path
    #: What the build called itself: ``"sm120"``, ``"portable"``.
    label: str
    #: Where it was found: ``"OASR_AOT_DIR"``, ``"package"``, an entry point's name.
    origin: str
    oasr_version: str = ""
    #: The TVM-FFI the modules were linked against; they are loaded by no other.
    tvm_ffi_version: str = ""
    modules: Dict[str, AotModule] = field(default_factory=dict)


def write_manifest(
    root: Path,
    label: str,
    modules: Iterable[AotModule],
    *,
    oasr_version: str,
    tvm_ffi_version: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write *root*'s manifest, atomically, and return its path.

    Module paths are stored relative to *root*, so a provider can be moved,
    mounted or packaged as it is.
    """
    from .cubin_loader import atomic_write_bytes

    root = Path(root)
    body: Dict[str, Any] = {
        "format": FORMAT,
        "label": label,
        "oasr_version": oasr_version,
        "tvm_ffi_version": tvm_ffi_version,
        "modules": {
            m.name: {
                "key": m.key,
                "gencode": list(m.gencode),
                "mode": m.mode,
                "file": str(Path(m.path).relative_to(root)),
            }
            for m in sorted(modules, key=lambda m: m.name)
        },
    }
    body.update(extra or {})
    path = root / MANIFEST
    atomic_write_bytes(str(path), (json.dumps(body, indent=1, sort_keys=True) + "\n").encode())
    return path


def read_provider(root: Path, origin: str = "") -> Optional[AotProvider]:
    """The provider at *root*, or ``None`` if there is none that can be read.

    A manifest in another format, or one that is damaged, is logged and passed
    over: a provider that cannot be trusted costs its modules a compile, not the
    process its start.
    """
    root = Path(root)
    try:
        body = json.loads((root / MANIFEST).read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        logger.warning("AOT provider %s: unreadable manifest (%s); ignoring it", root, exc)
        return None
    if not isinstance(body, dict) or body.get("format") != FORMAT:
        found = body.get("format") if isinstance(body, dict) else "not an object"
        logger.warning(
            "AOT provider %s: manifest format %r, this OASR reads %r; ignoring it",
            root,
            found,
            FORMAT,
        )
        return None
    modules: Dict[str, AotModule] = {}
    try:
        for name, entry in body.get("modules", {}).items():
            modules[name] = AotModule(
                name=name,
                key=str(entry["key"]),
                gencode=tuple(str(t) for t in entry["gencode"]),
                path=root / str(entry["file"]),
                mode=str(entry.get("mode", "pinned")),
            )
    except (KeyError, TypeError, AttributeError) as exc:
        logger.warning("AOT provider %s: malformed module entry (%r); ignoring it", root, exc)
        return None
    return AotProvider(
        root=root,
        label=str(body.get("label", root.name)),
        origin=origin,
        oasr_version=str(body.get("oasr_version", "")),
        tvm_ffi_version=str(body.get("tvm_ffi_version", "")),
        modules=modules,
    )


def _expand(path: Path) -> List[Path]:
    """*path* if it is a provider, else the providers directly under it."""
    if (path / MANIFEST).is_file():
        return [path]
    try:
        children = sorted(p for p in path.iterdir() if (p / MANIFEST).is_file())
    except OSError:
        return []
    return children


def _entry_point_roots() -> List[Tuple[Path, str]]:
    """Directories installed packages advertise in :data:`ENTRY_POINT_GROUP`.

    An entry point names a directory: a path, or a callable returning one.  One
    that does not load is logged and skipped, like any other plugin.
    """
    from importlib import metadata

    roots: List[Tuple[Path, str]] = []
    for entry in metadata.entry_points(group=ENTRY_POINT_GROUP):
        try:
            target = entry.load()
            target = target() if callable(target) else target
            roots.append((Path(os.fspath(target)), f"{ENTRY_POINT_GROUP}:{entry.name}"))
        except Exception as exc:  # noqa: BLE001 - a bad provider must not be fatal
            logger.warning(
                "could not read the AOT provider %r (%s): %s", entry.name, entry.value, exc
            )
    return roots


def provider_roots() -> List[Tuple[Path, str]]:
    """``(directory, origin)`` of every place providers are looked for, in order."""
    roots: List[Tuple[Path, str]] = []
    for raw in os.environ.get("OASR_AOT_DIR", "").split(os.pathsep):
        if raw.strip():
            roots.append((Path(raw.strip()).expanduser(), "OASR_AOT_DIR"))
    roots.append((env.OASR_AOT_BUNDLED_DIR, "package"))
    roots.extend(_entry_point_roots())
    return roots


#: ``(search signature, providers)``: read once per process and per search path.
_PROVIDERS: List[Tuple[str, Tuple[AotProvider, ...]]] = []


def forget_providers() -> None:
    """Look for providers again on the next query (tests, a provider installed late).

    And ask again for the modules this process was refused while compiling is
    forbidden: what a new provider holds may be one of them.
    """
    _PROVIDERS.clear()
    from . import core

    core._UNAVAILABLE.clear()


def providers() -> Tuple[AotProvider, ...]:
    """Every readable provider, in search order."""
    signature = os.environ.get("OASR_AOT_DIR", "")
    if _PROVIDERS and _PROVIDERS[0][0] == signature:
        return _PROVIDERS[0][1]
    found: List[AotProvider] = []
    seen: set = set()
    for root, origin in provider_roots():
        for path in _expand(root):
            resolved = str(path.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            provider = read_provider(path, origin)
            if provider is not None:
                found.append(provider)
    _PROVIDERS[:] = [(signature, tuple(found))]
    return _PROVIDERS[0][1]


def _tvm_ffi_version() -> str:
    try:
        import tvm_ffi

        return str(getattr(tvm_ffi, "__version__", "unknown"))
    except ImportError:
        return "absent"


def find(
    name: str,
    key: str,
    gencode: Sequence[str],
    *,
    among: Optional[Sequence[AotProvider]] = None,
) -> Tuple[Optional[AotModule], List[str]]:
    """``(module, reasons)``: the precompiled *name* this process may load, if any.

    It may when a provider holds a module of that name built from the same
    sources and flags (*key*), for architectures that include every one of
    *gencode*, against the TVM-FFI that is installed.  *reasons* says why each
    candidate that was passed over was: what a caller prints when it cannot
    compile instead.
    """
    reasons: List[str] = []
    wanted = set(gencode)
    for provider in providers() if among is None else among:
        module = provider.modules.get(name)
        if module is None:
            continue
        where = f"{provider.label} ({provider.root})"
        if provider.tvm_ffi_version and provider.tvm_ffi_version != _tvm_ffi_version():
            reasons.append(
                f"{where}: linked against tvm-ffi {provider.tvm_ffi_version}, "
                f"this is {_tvm_ffi_version()}"
            )
        elif module.key != key:
            reasons.append(f"{where}: built from other sources or flags (key {module.key})")
        elif not wanted <= set(module.gencode):
            reasons.append(
                f"{where}: built for {', '.join(module.gencode) or 'no architecture'}, "
                f"not {', '.join(sorted(wanted - set(module.gencode)))}"
            )
        elif not module.path.is_file():
            reasons.append(f"{where}: {module.path.name} is listed and missing")
        else:
            return module, reasons
    return None, reasons
