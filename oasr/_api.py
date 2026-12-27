# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""What ``oasr`` promises to keep, and how a promise is withdrawn.

Three tiers, stated in ``docs/api_stability.md``:

* **stable** — the names in :data:`STABLE`.  One is removed, or changed so that
  code written against it stops working, only through a :class:`Deprecation`
  recorded here: it keeps working and warns for :data:`MIN_MINORS_DEPRECATED`
  minor releases first.
* **provisional** — the extension points (the registries, ``oasr.layers``).
  Meant to be built on; may change in a minor release, with a changelog entry.
* **internal** — everything else, the kernels included.

:func:`surface` reduces the stable tier to data, and ``ci/public-api.json`` is
that data as of the last deliberate change.  ``tests/engine/test_public_api.py``
compares the two, so a stable name cannot change by accident: see
:func:`compare`.  ``python scripts/public_api.py --update`` records a change
that is meant.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import warnings
from typing import Any, Dict, List, Mapping, Optional, Tuple

#: Minor releases a stable name stays, deprecated and warning, before it goes.
MIN_MINORS_DEPRECATED = 2

#: The version the waiting period is enforced from.  Before it the tiers are
#: announced: a change to a stable name still needs its :class:`Deprecation`,
#: but may land in the next release.
ENFORCED_FROM = "0.3.0"

#: The stable tier: module -> the names it promises.  A class promises the
#: members listed for it in :data:`STABLE_MEMBERS`, or all its public ones.
STABLE: Mapping[str, Tuple[str, ...]] = {
    "oasr": (
        "ASREngine",
        "EngineConfig",
        "DecodingOptions",
        "RequestOutput",
        "EngineDeadError",
        "from_pretrained",
    ),
    "oasr.client": (
        "OASRClient",
        "AsyncOASRClient",
        "Transcription",
        "TranscriptEvent",
        "OASRClientError",
    ),
}

#: For a class that has more public members than it promises: the ones it does.
#: ``ASREngine`` also carries what the serving front-end and the tuner call,
#: which move with them and are no one else's to rely on.
STABLE_MEMBERS: Mapping[str, Tuple[str, ...]] = {
    "oasr.ASREngine": (
        "__init__",
        "transcribe",
        "transcribe_offline",
        "transcribe_outputs",
        "add_request",
        "add_streaming_request",
        "feed_chunk",
        "step",
        "run",
        "abort_request",
        "health_check",
        "shutdown",
        "sample_rate",
        "service_mode",
        "decode_method",
        "capabilities",
        "request_options",
        "word_timing_modes",
        "quantization",
        "num_running",
        "num_waiting",
        "dead_reason",
    ),
    # Their fields, which :func:`surface` records for a dataclass.  The methods
    # are how the engine reads them.
    "oasr.EngineConfig": (),
    "oasr.DecodingOptions": (),
}


@dataclasses.dataclass(frozen=True)
class Deprecation:
    """One stable name on its way out.

    ``name`` is the dotted path :func:`surface` gives it, down to a member or a
    parameter: ``oasr.EngineConfig.long_form_overlap_seconds``,
    ``oasr.ASREngine.transcribe(streaming)``.
    """

    name: str
    #: The release that started warning.
    since: str
    #: The first release that may be without it.
    removal: str
    #: What to use, or why nothing replaces it.
    instead: str

    def message(self) -> str:
        return (
            f"{self.name} is deprecated since {self.since} and goes in {self.removal}: "
            f"{self.instead}"
        )


#: Every deprecation of a stable name, the finished ones included: an entry is
#: what allows the name to be gone, so it outlives the name.
DEPRECATIONS: Tuple[Deprecation, ...] = (
    Deprecation(
        name="oasr.EngineConfig.long_form_overlap_seconds",
        since="0.1.0",
        removal="0.3.0",
        instead="nothing; it is ignored. Long-form windows are cut in pauses and share no audio",
    ),
)


def deprecation(name: str) -> Deprecation:
    """The record for *name*; a ``KeyError`` when it was never deprecated."""
    for entry in DEPRECATIONS:
        if entry.name == name:
            return entry
    raise KeyError(f"{name} has no entry in oasr._api.DEPRECATIONS")


def warn_deprecated(name: str, stacklevel: int = 2) -> None:
    """Warn that *name* is going, in the words of its record.

    The only way a stable name should warn: a warning with no record is a
    removal nothing holds to the waiting period.
    """
    warnings.warn(deprecation(name).message(), DeprecationWarning, stacklevel=stacklevel + 1)


def version_tuple(version: str) -> Tuple[int, ...]:
    """``"0.3.0"`` -> ``(0, 3, 0)``; a pre-release suffix is dropped."""
    parts: List[int] = []
    for piece in version.split("."):
        digits = ""
        for ch in piece:
            if not ch.isdigit():
                break
            digits += ch
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


# ---------------------------------------------------------------------------
# The surface, as data
# ---------------------------------------------------------------------------


def _parameters(func: Any) -> List[str]:
    """A callable's parameters, ``self`` left out.

    ``name`` is required, ``name?`` has a default, ``kw:`` marks keyword-only,
    ``*name`` and ``**name`` the variadic ones.
    """
    out: List[str] = []
    for i, p in enumerate(inspect.signature(func).parameters.values()):
        if i == 0 and p.name in ("self", "cls"):
            continue
        optional = "" if p.default is inspect.Parameter.empty else "?"
        if p.kind is inspect.Parameter.VAR_POSITIONAL:
            out.append(f"*{p.name}")
        elif p.kind is inspect.Parameter.VAR_KEYWORD:
            out.append(f"**{p.name}")
        elif p.kind is inspect.Parameter.KEYWORD_ONLY:
            out.append(f"kw:{p.name}{optional}")
        else:
            out.append(f"{p.name}{optional}")
    return out


def _describe_class(path: str, cls: type) -> Dict[str, Any]:
    described: Dict[str, Any] = {"kind": "class"}
    if issubclass(cls, BaseException):
        # What an `except` clause written against it relies on.
        described["bases"] = [
            b.__name__ for b in cls.__mro__[1:] if b not in (object, BaseException)
        ]
    if dataclasses.is_dataclass(cls):
        described["kind"] = "dataclass"
        described["fields"] = [
            f.name
            + (
                ""
                if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
                else "?"
            )
            for f in dataclasses.fields(cls)
            if not f.name.startswith("_")
        ]
    promised = STABLE_MEMBERS.get(path)
    members: Dict[str, Any] = {}
    for name, member in inspect.getmembers(cls):
        if promised is not None:
            if name not in promised:
                continue
        elif name.startswith("_") and name != "__init__":
            continue
        # Only what this package defines: `add_note` on an exception, or a
        # method of `object`, is Python's to keep.
        owner = next((k for k in cls.__mro__ if name in vars(k)), cls)
        if not owner.__module__.startswith("oasr"):
            continue
        if isinstance(member, property):
            members[name] = "property"
        elif callable(member) and (name != "__init__" or not dataclasses.is_dataclass(cls)):
            members[name] = _parameters(member)
    missing = [name for name in (promised or ()) if name not in members]
    if missing:
        raise AttributeError(f"{path} promises members it does not have: {missing}")
    if members:
        described["members"] = dict(sorted(members.items()))
    return described


def surface() -> Dict[str, Any]:
    """The stable tier as plain data: what ``ci/public-api.json`` records."""
    names: Dict[str, Any] = {}
    for module_name, exported in STABLE.items():
        module = importlib.import_module(module_name)
        for name in exported:
            path = f"{module_name}.{name}"
            obj = getattr(module, name)
            if inspect.isclass(obj):
                names[path] = _describe_class(path, obj)
            else:
                names[path] = {"kind": "function", "parameters": _parameters(obj)}
    return dict(sorted(names.items()))


# ---------------------------------------------------------------------------
# Comparing a recorded surface with the one in the code
# ---------------------------------------------------------------------------


def _parameter_breaks(path: str, old: List[str], new: List[str]) -> List[str]:
    """What stops a call written for *old* from working against *new*."""

    def split(params: List[str]) -> Tuple[List[str], Dict[str, bool], bool, bool]:
        positional = [p for p in params if not p.startswith(("kw:", "*"))]
        keyword = {p[3:].rstrip("?"): p.endswith("?") for p in params if p.startswith("kw:")}
        var_args = any(p.startswith("*") and not p.startswith("**") for p in params)
        return positional, keyword, var_args, any(p.startswith("**") for p in params)

    old_pos, old_kw, old_var, old_kwargs = split(old)
    new_pos, new_kw, new_var, new_kwargs = split(new)
    breaks: List[str] = []
    new_names = {p.rstrip("?") for p in new_pos} | set(new_kw)
    for i, param in enumerate(old_pos):
        name = param.rstrip("?")
        if name not in new_names:
            breaks.append(f"{path}({name})")  # gone
        elif i >= len(new_pos) or new_pos[i].rstrip("?") != name:
            breaks.append(f"{path}({name})")  # moved, or now keyword-only
        elif param.endswith("?") and not new_pos[i].endswith("?"):
            breaks.append(f"{path}({name})")  # was optional, is required
    for name, optional in old_kw.items():
        if name not in new_names:
            breaks.append(f"{path}({name})")
        elif optional and not new_kw.get(name, True):
            breaks.append(f"{path}({name})")
    old_names = {p.rstrip("?") for p in old_pos} | set(old_kw)
    for param in new_pos:
        if param.rstrip("?") not in old_names and not param.endswith("?"):
            breaks.append(f"{path}({param})")  # a new argument every caller must now pass
    for name, optional in new_kw.items():
        if name not in old_names and not optional:
            breaks.append(f"{path}({name})")
    if old_var and not new_var:
        breaks.append(f"{path}(*)")
    if old_kwargs and not new_kwargs:
        breaks.append(f"{path}(**)")
    return breaks


def compare(recorded: Mapping[str, Any], current: Mapping[str, Any]) -> Tuple[List[str], List[str]]:
    """``(breaks, additions)`` going from *recorded* to *current*.

    A break is a dotted path that code written against *recorded* can no longer
    use: a name, a member, a field or a parameter that is gone, moved or newly
    required.  An addition is anything new that breaks nobody.
    """
    breaks: List[str] = []
    additions: List[str] = []
    for path, old in recorded.items():
        new = current.get(path)
        if new is None:
            breaks.append(path)
            continue
        if old["kind"] != new["kind"]:
            breaks.append(path)
            continue
        if old["kind"] == "function":
            breaks += _parameter_breaks(path, old["parameters"], new["parameters"])
            if old["parameters"] != new["parameters"] and not _parameter_breaks(
                path, old["parameters"], new["parameters"]
            ):
                additions.append(path)
            continue
        for base in old.get("bases", []):
            if base not in new.get("bases", []):
                breaks.append(f"{path}:{base}")
        old_fields = {f.rstrip("?"): f.endswith("?") for f in old.get("fields", [])}
        new_fields = {f.rstrip("?"): f.endswith("?") for f in new.get("fields", [])}
        for name, optional in old_fields.items():
            if name not in new_fields or (optional and not new_fields[name]):
                breaks.append(f"{path}.{name}")
        for name, optional in new_fields.items():
            if name not in old_fields:
                # A field with no default is an argument every constructor call lacks.
                (additions if optional else breaks).append(f"{path}.{name}")
        old_members, new_members = old.get("members", {}), new.get("members", {})
        for name, was in old_members.items():
            now = new_members.get(name)
            member = f"{path}.{name}"
            if now is None or (was == "property") != (now == "property"):
                breaks.append(member)
            elif was != "property":
                found = _parameter_breaks(member, was, now)
                breaks += found
                if not found and was != now:
                    additions.append(member)
        additions += [f"{path}.{name}" for name in new_members if name not in old_members]
    additions += [path for path in current if path not in recorded]
    return breaks, additions


def unexcused(breaks: List[str], version: str) -> List[str]:
    """Why each of *breaks* may not happen at *version*; empty when all may.

    A break is excused by a :class:`Deprecation` of that path, or of the name
    it belongs to, whose removal release has come.
    """
    now = version_tuple(version)
    problems: List[str] = []
    for path in breaks:
        entry: Optional[Deprecation] = None
        for candidate in DEPRECATIONS:
            name = candidate.name
            if path == name or path.startswith((name + ".", name + "(", name + ":")):
                entry = candidate
                break
        if entry is None:
            problems.append(f"{path} changed and was never deprecated (oasr._api.DEPRECATIONS)")
        elif now < version_tuple(entry.removal):
            problems.append(
                f"{path} is deprecated for removal in {entry.removal}; this is {version}"
            )
    return problems


def check_deprecations(version: str) -> List[str]:
    """What is wrong with :data:`DEPRECATIONS` itself; empty when nothing is."""
    problems: List[str] = []
    seen = set()
    for entry in DEPRECATIONS:
        if entry.name in seen:
            problems.append(f"{entry.name} is deprecated twice")
        seen.add(entry.name)
        since, removal = version_tuple(entry.since), version_tuple(entry.removal)
        if len(since) < 2 or len(removal) < 2:
            problems.append(f"{entry.name}: versions must be MAJOR.MINOR[.PATCH]")
            continue
        if removal <= since:
            problems.append(f"{entry.name}: removal {entry.removal} is not after {entry.since}")
        # From ENFORCED_FROM on, a name is given its full waiting period.
        if since >= version_tuple(ENFORCED_FROM) and since[0] == removal[0]:
            if removal[1] - since[1] < MIN_MINORS_DEPRECATED:
                problems.append(
                    f"{entry.name}: deprecated in {entry.since}, it stays until at least "
                    f"{since[0]}.{since[1] + MIN_MINORS_DEPRECATED}.0, not {entry.removal}"
                )
        if not entry.instead.strip():
            problems.append(f"{entry.name}: say what to use instead, or that nothing replaces it")
    return problems
