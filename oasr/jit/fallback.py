# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Which backend serves a kernel family when its first choice cannot be had.

Every family has a best backend, and most have others that compute the same
function more slowly.  Fastest first:

=====================  ==============================================================
gemm, gemm_activation  the pinned module's tuned variants -> the portable module
group_gemm             the pinned module -> the portable module
gemm_log_softmax       the pinned module -> the portable module
conv2d (dense, group)  the pinned module -> the portable module
recurrent              the pinned module -> the portable module
wfst_decoder           the pinned module -> the portable module
attention (``auto``)   the tuned or preferred lane -> the other fused lane -> SDPA
gated MLP (``auto``)   the preferred fused lane -> the other -> two GEMMs
recurrent step         the preferred fused lane -> the other -> the layer launcher
=====================  ==============================================================

This module is the one rule for stepping down that list, and the one record of
every step taken.

**A backend is passed over for exactly one reason: it cannot be had in this
process.**  That is :class:`~oasr.jit.errors.JitDisabledError` -- nothing
precompiled matches this device and these sources, and ``OASR_DISABLE_JIT``
forbids compiling.  It is a runtime constraint somebody declared, and the next
backend down is a real kernel computing the same function.  A backend that
*fails* -- a compile error, a kernel that will not launch, a wrong result -- is
never stepped past: that would turn a defect into a slowdown and a green test
run (AGENTS.md, rule 3).  With the JIT enabled, nothing here ever engages.

**Each step keeps three promises.**

* *Hardware.*  A stand-in is loaded only if it was built for this device's
  architecture: a portable module's manifest lists its targets and the lookup
  matches them (:func:`oasr.jit.artifacts.find`).
* *Constraints.*  The stand-in comes through the same lifecycle, so it is
  never compiled where compiling is forbidden either.  When no backend is
  left, the error raised names every one and why it was passed over.
* *Correctness.*  A stand-in computes the same function.  A portable module
  runs the architecture's one default configuration
  (``include/oasr/gemm/default_configs.inc``) for every shape; on the
  CUTLASS 2.x architectures that is the batch-invariant class, so a row is
  bit-identical to what a pinned batch-invariant variant gives.  What is lost
  is the shape-aware choice of tile, not the answer.  A lane steps down only
  to a lane that serves the call's masks and layout.

**Nothing is silent.**  The first step in a family is logged once at WARNING;
:func:`fallbacks` lists every one, :func:`format_report` prints them, and
``oasr jit status`` says beforehand which backend each family would get.  A
caller that named a backend (``OASR_ATTN_BACKEND=cute``, ``backend="cxx"``)
asked for that one: nothing steps past a named choice.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .errors import JitDisabledError

__all__ = [
    "Fallback",
    "STAND_INS",
    "PortableVariants",
    "fallbacks",
    "forget",
    "format_report",
    "load_module",
    "portable_stand_in",
    "record",
    "stand_in_available",
    "step_down",
    "unavailable",
]

logger = logging.getLogger("oasr.jit")

#: What a portable module gives up against a pinned one, for the record.
PORTABLE_NOTE = "the default tile for every shape, no shape-aware selection"

#: Pinned module -> the portable family (:mod:`oasr.jit.portable`) that stands
#: in for it.  A module that is not here has no stand-in: ``bmm``, every
#: CUDA-core family, the fused C++ lanes (whose stand-in is another lane).
STAND_INS: Dict[str, str] = {
    "gemm": "gemm",
    "group_gemm": "group_gemm",
    "gemm_log_softmax": "gemm_log_softmax",
    "conv2d": "conv2d",
    # The portable Conv2D module carries the grouped launchers as well.
    "grouped_conv2d": "conv2d",
    "recurrent": "recurrent",
    "wfst_decoder": "wfst_decoder",
}

#: Families whose portable build is the pinned sources unchanged, so nothing
#: is given up: no tile is chosen in them at all, or the pinned module already
#: runs the default one.
SAME_KERNELS = frozenset({"gemm_log_softmax", "grouped_conv2d", "recurrent", "wfst_decoder"})


@dataclass(frozen=True)
class Fallback:
    """One family served by something other than its first choice."""

    family: str
    #: The backend that serves it.
    chosen: str
    #: ``(backend, why it was passed over)``, in the order they were tried.
    skipped: Tuple[Tuple[str, str], ...]
    #: What the stand-in gives up, in a phrase.
    note: str = ""


_LOCK = threading.Lock()
_FALLBACKS: Dict[str, Fallback] = {}
#: ``(family, chosen, the backends passed over)`` already logged.  Not the
#: reasons: a lane steps down per call, and each missing specialization has
#: its own name in its reason, so keying on them would log at request rate.
_SAID: set = set()


def unavailable(exc: BaseException) -> Optional[str]:
    """Why *exc* means "this backend cannot be had here", or ``None`` if it means anything else.

    Only :class:`~oasr.jit.errors.JitDisabledError` does.  Its first line names
    the module and the device; the rest (what each provider holds) belongs to
    the error raised when nothing is left.
    """
    if isinstance(exc, JitDisabledError):
        return str(exc).splitlines()[0]
    return None


def record(
    family: str, chosen: str, skipped: Sequence[Tuple[str, str]], note: str = ""
) -> Fallback:
    """Remember that *family* is served by *chosen* instead of *skipped*, and say it once.

    The record keeps the latest step of each family, reasons included.  The
    log line is written once per ``(family, chosen, backends passed over)``.
    """
    entry = Fallback(family, chosen, tuple(skipped), note)
    said = (family, chosen, tuple(name for name, _why in entry.skipped))
    with _LOCK:
        _FALLBACKS[family] = entry
        first = said not in _SAID
        _SAID.add(said)
    if first:
        logger.warning(
            "kernel family %r: %s; using %s%s",
            family,
            "; ".join(f"{name} is not available ({why})" for name, why in entry.skipped),
            chosen,
            f" ({note})" if note else "",
        )
    return entry


def fallbacks() -> List[Fallback]:
    """Every family this process serves with a stand-in, by family name."""
    with _LOCK:
        return [_FALLBACKS[name] for name in sorted(_FALLBACKS)]


def forget() -> None:
    """Drop the record (tests)."""
    with _LOCK:
        _FALLBACKS.clear()
        _SAID.clear()


def format_report() -> str:
    """The stand-ins in use, one per line; empty when every family has its first choice."""
    lines = []
    for entry in fallbacks():
        why = "; ".join(f"{name}: {reason}" for name, reason in entry.skipped)
        note = f" ({entry.note})" if entry.note else ""
        lines.append(f"{entry.family}: {entry.chosen}{note} -- instead of {why}")
    return "\n".join(lines)


class PortableVariants:
    """A portable module seen through a pinned module's names.

    A pinned GEMM or Conv2D module exports one launcher per compiled
    configuration (``gemm_sm120_b64x64x64_..._s3``); the portable module
    exports one launcher per operation (``gemm``), with the same signature,
    running the architecture's default configuration.  Callers resolve a
    variant by name, so here every variant name resolves to the operation's
    one launcher: whatever tile a rule asked for, the default one runs.

    *prefixes* maps a variant-name prefix to the operation (``{"gemm_":
    "gemm"}``); a name ending in ``_activation`` takes the operation's
    activation launcher.  *refused* maps a prefix to why its operation has no
    portable build: resolving such a name raises
    :class:`~oasr.jit.errors.JitDisabledError` with that reason, so the
    caller is told what is missing rather than handed another operation.  A
    name no prefix covers is looked up as it is, and one the module lacks
    raises ``AttributeError`` like any missing variant.

    *one_slice* is for a family whose launchers end with a split-K count
    (GEMM).  A tuning entry may name a split-K variant with its count, and the
    caller passes that count on; the default configuration is a kernel that
    does not split, and handed a count above one it refuses the problem.  So
    the count is replaced by 1: the same product, computed unsplit.
    """

    def __init__(
        self,
        module: Any,
        prefixes: Dict[str, str],
        refused: Optional[Dict[str, str]] = None,
        one_slice: bool = False,
    ):
        self._module = module
        self._prefixes = dict(prefixes)
        self._refused = dict(refused or {})
        self._one_slice = one_slice
        # One callable per operation, so a caller that memoises by variant name
        # gets a stable object (what CUDA-graph capture and replay compare).
        self._unsplit: Dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        for prefix, why in self._refused.items():
            if name.startswith(prefix):
                raise JitDisabledError(
                    f"{name} is not precompiled, OASR_DISABLE_JIT forbids compiling it, and "
                    f"{why}. Build the pinned modules with `python -m oasr.aot`."
                )
        for prefix, operation in self._prefixes.items():
            if name.startswith(prefix):
                suffix = "_activation" if name.endswith("_activation") else ""
                return self._launcher(operation + suffix)
        return getattr(self._module, name)

    def _launcher(self, operation: str) -> Any:
        launcher = getattr(self._module, operation)
        if not self._one_slice:
            return launcher
        unsplit = self._unsplit.get(operation)
        if unsplit is None:

            def unsplit(*args: Any, _launcher: Any = launcher) -> Any:
                return _launcher(*args[:-1], 1)

            self._unsplit[operation] = unsplit
        return unsplit


def stand_in_available(module: str) -> Optional[Tuple[str, str]]:
    """``(portable module, where)`` if *module*'s stand-in can be loaded here without compiling.

    What ``oasr jit status`` and ``oasr doctor`` ask before a server starts: a
    provider that holds it for this device's architecture, else the JIT cache.
    ``None`` when the module has no stand-in or it would have to be compiled.
    """
    family = STAND_INS.get(module)
    if family is None:
        return None
    from . import portable

    try:
        spec = portable.gen_portable_module(family)
        artifact, _reasons = spec.aot_module()
        if artifact is not None:
            return spec.name, str(artifact.path)
        cached = spec._get_lib_path()
        return (spec.name, str(cached)) if spec._is_complete(cached) else None
    except Exception:  # noqa: BLE001 - no device to name the targets: nothing to load
        return None


def portable_stand_in(family: str) -> Any:
    """*family*'s portable module, loaded -- or :class:`JitDisabledError` if it cannot be had.

    Through :func:`oasr.jit.portable.load`, so the usual lifecycle: a provider
    built for this device's architecture, else the JIT cache.
    """
    from . import portable

    return portable.load(family)


def load_module(
    family: str,
    spec: Any,
    *,
    portable: Optional[str] = None,
    adapt: Optional[Callable[[Any], Any]] = None,
) -> Any:
    """The module that serves *family*: *spec*'s, else its portable stand-in.

    *spec* is the pinned module's.  When it cannot be had
    (:func:`unavailable`) and it has a portable stand-in -- *portable*, by
    default the one :data:`STAND_INS` lists for the spec's name -- that module
    is loaded instead and passed through *adapt* (:class:`PortableVariants`
    for a family whose pinned module exports per-configuration names).  When
    neither can be had, the error is the pinned module's, with the stand-in's
    appended.  Any other failure propagates untouched.
    """
    try:
        return spec.build_and_load()
    except JitDisabledError as exc:
        if portable is None:
            portable = STAND_INS.get(getattr(spec, "name", ""))
        if portable is None:
            raise
        try:
            module = portable_stand_in(portable)
        except JitDisabledError as second:
            raise JitDisabledError(
                f"{exc}\n\nIts portable stand-in cannot be had either:\n{second}"
            ) from second
        note = "the same kernels" if family in SAME_KERNELS else PORTABLE_NOTE
        record(family, "the portable module", [("the pinned module", str(unavailable(exc)))], note)
        return adapt(module) if adapt is not None else module


def step_down(
    family: str,
    lanes: Sequence[Tuple[str, Callable[[], Any]]],
    *,
    last: Optional[str] = None,
) -> Tuple[Optional[str], Any]:
    """``(lane, result)`` of the first lane in *lanes* that can be had.

    *lanes* is fastest first: ``(name, getter)``, the getter returning the
    lane's kernel or raising.  A lane whose getter raises
    :class:`JitDisabledError` is passed over and recorded; any other exception
    propagates.  When every lane is passed over: with *last* -- the name of a
    path that needs none of these kernels (SDPA, two plain GEMMs) -- that is
    recorded as the choice and ``(None, None)`` returned for the caller to take
    it; without, the last lane's error is raised with the others' reasons.
    """
    skipped: List[Tuple[str, str]] = []
    failure: Optional[JitDisabledError] = None
    for name, getter in lanes:
        try:
            result = getter()
        except JitDisabledError as exc:
            skipped.append((name, str(unavailable(exc))))
            failure = exc
            continue
        if skipped:
            record(family, name, skipped)
        return name, result
    if last is not None:
        if skipped:
            record(family, last, skipped)
        return None, None
    assert failure is not None, "step_down() needs at least one lane"
    earlier = "\n".join(f"  {name}: {why}" for name, why in skipped[:-1])
    raise JitDisabledError(
        str(failure) + (f"\n\nNor can the lanes ahead of it be had:\n{earlier}" if earlier else "")
    ) from failure
