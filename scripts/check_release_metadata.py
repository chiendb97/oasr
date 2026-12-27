#!/usr/bin/env python3
# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Check that the facts a release repeats in several files agree.

* **The version.**  ``oasr/__init__.py`` is the one source: ``pyproject.toml``
  reads it (``dynamic = ["version"]``), ``rust/Cargo.toml``'s workspace version,
  ``CITATION.cff`` and the Helm chart (its ``version`` and the ``appVersion``
  it deploys) must equal it, and ``CHANGELOG.md`` must have its entry.
* **The CUDA architectures.**  ``setup.py``'s default, ``CMakeLists.txt``'s
  default and the JIT's target families (``oasr/jit/core.py``) are one list.
* **The Python versions.**  Each minor ``requires-python`` admits has a
  classifier, and none other.

With ``--release TAG`` (the release workflow, on a tag), also: the tag is
``v<version>``, and the release is dated -- ``## [<version>] - YYYY-MM-DD`` in
the changelog and the same ``date-released`` in ``CITATION.cff``.

Nothing is imported: the files are parsed, so this runs on a bare Python 3.11+.

    python scripts/check_release_metadata.py
    python scripts/check_release_metadata.py --release v0.1.0
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

try:
    import tomllib
except ImportError:  # pragma: no cover - Python 3.10
    sys.exit("check_release_metadata.py needs Python 3.11+ (tomllib)")

REPO = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def _assigned(rel: str, name: str) -> ast.expr:
    """The expression assigned to the module-level *name* in the file at *rel*."""
    for node in ast.parse(_read(rel)).body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return node.value  # type: ignore[union-attr]
    raise LookupError(f"{rel}: no module-level `{name} = ...`")


def package_version() -> str:
    return ast.literal_eval(_assigned("oasr/__init__.py", "__version__"))


def check_version(errors: list[str]) -> str:
    version = package_version()
    project = tomllib.loads(_read("pyproject.toml"))
    if "version" in project["project"] or "version" not in project["project"].get("dynamic", []):
        errors.append("pyproject.toml: the version must be dynamic (read from oasr/__init__.py)")
    attr = project["tool"]["setuptools"]["dynamic"]["version"].get("attr")
    if attr != "oasr.__version__":
        errors.append(f"pyproject.toml: [tool.setuptools.dynamic] version reads {attr!r}")

    cargo = tomllib.loads(_read("rust/Cargo.toml"))["workspace"]["package"]["version"]
    if cargo != version:
        errors.append(f"rust/Cargo.toml: workspace version {cargo} != {version}")

    m = re.search(r"^version:\s*\"?([^\"\n]+?)\"?\s*$", _read("CITATION.cff"), re.M)
    if not m or m.group(1) != version:
        errors.append(f"CITATION.cff: version {m.group(1) if m else 'missing'} != {version}")

    chart = _read("charts/oasr/Chart.yaml")
    for key in ("version", "appVersion"):
        found = re.search(rf"^{key}:\s*\"?([^\"\n]+?)\"?\s*$", chart, re.M)
        if not found or found.group(1) != version:
            errors.append(
                f"charts/oasr/Chart.yaml: {key} {found.group(1) if found else 'missing'} != {version}"
            )

    if not re.search(rf"^## \[{re.escape(version)}\]", _read("CHANGELOG.md"), re.M):
        errors.append(f"CHANGELOG.md: no `## [{version}]` entry")
    return version


def check_release(version: str, tag: str, errors: list[str]) -> None:
    if tag != f"v{version}":
        errors.append(f"tag {tag} != v{version} (the version in oasr/__init__.py)")
    m = re.search(rf"^## \[{re.escape(version)}\] - (\S+)", _read("CHANGELOG.md"), re.M)
    date = m.group(1) if m else None
    if not date or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        errors.append(f"CHANGELOG.md: the [{version}] entry is not dated ({date or 'missing'})")
    c = re.search(r"^date-released:\s*\"?(\d{4}-\d{2}-\d{2})\"?\s*$", _read("CITATION.cff"), re.M)
    if not c or c.group(1) != date:
        found = c.group(1) if c else "missing"
        errors.append(f"CITATION.cff: date-released {found} != the changelog's {date}")


def _cmake_default_archs() -> list[int]:
    m = re.search(r"set\(CMAKE_CUDA_ARCHITECTURES ([\d ;]+)\)", _read("CMakeLists.txt"))
    if not m:
        raise LookupError("CMakeLists.txt: no default `set(CMAKE_CUDA_ARCHITECTURES ...)`")
    return sorted(int(a) for a in re.split(r"[ ;]+", m.group(1).strip()))


def check_architectures(errors: list[str]) -> None:
    setup = ast.literal_eval(_assigned("setup.py", "DEFAULT_CUDA_ARCHITECTURES"))
    lists = {
        "setup.py DEFAULT_CUDA_ARCHITECTURES": sorted(int(a) for a in setup.split(";")),
        "CMakeLists.txt CMAKE_CUDA_ARCHITECTURES": _cmake_default_archs(),
        "oasr/jit/core.py _SM_FAMILY": sorted(
            set(ast.literal_eval(_assigned("oasr/jit/core.py", "_SM_FAMILY")).values())
        ),
    }
    if len({tuple(v) for v in lists.values()}) > 1:
        errors.append(
            "the CUDA architecture lists disagree: "
            + "; ".join(f"{k} = {v}" for k, v in lists.items())
        )


def check_python_versions(errors: list[str]) -> None:
    project = tomllib.loads(_read("pyproject.toml"))["project"]
    spec = project["requires-python"]
    lo = re.search(r">=\s*3\.(\d+)", spec)
    hi = re.search(r"<\s*3\.(\d+)", spec)
    if not lo or not hi:
        errors.append(f"pyproject.toml: requires-python {spec!r} needs a floor and a ceiling")
        return
    admitted = set(range(int(lo.group(1)), int(hi.group(1))))
    classified = {
        int(m.group(1))
        for c in project["classifiers"]
        if (m := re.fullmatch(r"Programming Language :: Python :: 3\.(\d+)", c))
    }
    if admitted != classified:
        errors.append(
            f"pyproject.toml: requires-python {spec!r} admits 3.{sorted(admitted)} but the "
            f"classifiers list 3.{sorted(classified)}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--release", metavar="TAG", help="also check a release tag (vX.Y.Z)")
    args = parser.parse_args()

    errors: list[str] = []
    version = check_version(errors)
    check_architectures(errors)
    check_python_versions(errors)
    if args.release:
        check_release(version, args.release, errors)
    for e in errors:
        print(f"error: {e}", file=sys.stderr)
    if not errors:
        print(f"release metadata agrees (version {version})")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
