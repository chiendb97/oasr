#!/usr/bin/env python3
# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Write the parts of the user pages that are facts about the code -- or, with ``--check``, fail if stale.

A page holds a generated block between two markers::

    <!-- generated:models -->
    ...
    <!-- /generated:models -->

and this script owns what is between them.  Hand-written text around a block
can explain it; it cannot contradict it, because the block is rewritten from
the code and CI fails on a stale one.

    python scripts/gen_docs.py           # rewrite the blocks
    python scripts/gen_docs.py --check   # CI: exit 1 when a page is stale

Nothing here imports torch or needs a GPU: the catalogue is plain data, and
the kernel facts are read from source and from the files that ship.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import importlib.util
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List

REPO = Path(__file__).resolve().parents[1]

#: GPU generation per compute capability the build targets, for the table.
_GENERATIONS = {
    75: "Turing",
    80: "Ampere",
    86: "Ampere",
    89: "Ada",
    90: "Hopper",
    100: "Blackwell (data center)",
    103: "Blackwell (data center)",
    120: "Blackwell (RTX 50)",
}


def _load(path: str, name: str):
    """Import one source file without importing the package around it."""
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def _assigned(path: str, name: str):
    """The literal assigned to ``name`` at the top level of ``path``."""
    tree = ast.parse((REPO / path).read_text(encoding="utf-8"))
    for node in tree.body:
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target] if isinstance(node, ast.AnnAssign) and node.value else []
        )
        for target in targets:
            if isinstance(target, ast.Name) and target.id == name:
                return ast.literal_eval(node.value)  # type: ignore[arg-type]
    raise LookupError(f"{path}: no top-level `{name} = ...`")


def models() -> str:
    """The catalogue, as the table a reader chooses a model from."""
    catalog = _load("oasr/models/catalog.py", "_oasr_catalog_for_docs")
    rows = [
        "| Name | Model | Modes | Languages | Download | Licence (as its publisher states) |",
        "|---|---|---|---|---|---|",
    ]
    for e in catalog.available():
        size = f"{e.size_mib / 1024:.1f} GiB" if e.size_mib >= 1024 else f"{e.size_mib} MiB"
        rows.append(
            f"| `{e.name}` | {e.family}<br>[`{e.repo}`](https://huggingface.co/{e.repo}) "
            f"at `{e.revision[:12]}` | {', '.join(e.modes)} | {e.languages} | {size} | "
            f"{e.license or 'not stated'} |"
        )
    return "\n".join(rows)


def gpus() -> str:
    """What is built and what is shipped, per GPU architecture."""
    built = sorted(int(a) for a in _assigned("setup.py", "DEFAULT_CUDA_ARCHITECTURES").split(";"))
    tables: Dict[int, List[str]] = {}
    for directory in sorted((REPO / "oasr" / "tune" / "db").glob("sm*")):
        families = sorted(p.stem for p in directory.glob("*.json"))
        if families:
            tables[int(directory.name[2:])] = families
    rows = [
        "| SM | Generation | Compiled extension built for it | Kernel tuning tables shipped |",
        "|---|---|---|---|",
    ]
    for sm in sorted(set(built) | set(tables)):
        shipped = ", ".join(f"`{f}`" for f in tables.get(sm, [])) or "none: chosen by heuristic"
        rows.append(
            f"| {sm} | {_GENERATIONS.get(sm, '')} | {'yes' if sm in built else 'no'} | {shipped} |"
        )
    return "\n".join(rows)


def contradictions() -> List[str]:
    """Hand-written GPU tables that say otherwise about the shipped tuning tables.

    The tables in ``docs/install.md`` and ``docs/faq.md`` say, per GPU
    generation, whether tuning tables ship.  That column is a fact about a
    directory; the FAQ once said only sm_120 had any, three sm_90 files later.
    """
    shipped = {
        int(d.name[2:])
        for d in (REPO / "oasr" / "tune" / "db").glob("sm*")
        if any(d.glob("*.json"))
    }
    found = []
    for page in ("docs/install.md", "docs/faq.md"):
        lines = (REPO / page).read_text(encoding="utf-8").splitlines()
        header = next((i for i, row in enumerate(lines) if "Shipped tuning tables" in row), None)
        if header is None:
            found.append(f"{page}: no GPU table with a `Shipped tuning tables` column")
            continue
        for line in lines[header + 2 :]:
            if not line.startswith("|"):
                break
            cells = [c.strip() for c in line.strip("|").split("|")]
            sms = {int(n) for n in re.findall(r"\d+", cells[1])}
            says = cells[-1].lower().startswith("yes")
            if says != bool(sms & shipped):
                found.append(
                    f"{page}: `{cells[0]}` says tuning tables "
                    f"{'ship' if says else 'do not ship'}; oasr/tune/db says otherwise"
                )
    return found


#: Block name → what writes it.
def switches() -> str:
    """Every environment variable without a flag, from the one table that declares them."""
    return _load("oasr/_switches.py", "oasr_switches").reference().rstrip("\n")


def plugins() -> str:
    """The entry-point group of each extension axis, from the table the registries read."""
    return _load("oasr/_plugins.py", "oasr_plugins").reference()


BLOCKS: Dict[str, Callable[[], str]] = {
    "models": models,
    "gpus": gpus,
    "switches": switches,
    "plugins": plugins,
}
#: Page → the blocks it holds.
PAGES: Dict[str, List[str]] = {
    "docs/checkpoints.md": ["models"],
    "docs/install.md": ["gpus"],
    "docs/environment.md": ["switches"],
    "docs/architecture.md": ["plugins"],
    "AGENTS.md": ["switches"],
}


def render(text: str, names: List[str], page: str) -> str:
    for name in names:
        block = re.compile(
            rf"(<!-- generated:{name} -->\n).*?(<!-- /generated:{name} -->)", re.DOTALL
        )
        if not block.search(text):
            raise SystemExit(f"{page}: no `<!-- generated:{name} -->` block")
        body = BLOCKS[name]()
        text = block.sub(lambda m, body=body: f"{m.group(1)}{body}\n{m.group(2)}", text)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail instead of writing")
    args = parser.parse_args()
    stale = []
    for page, names in PAGES.items():
        path = REPO / page
        current = path.read_text(encoding="utf-8")
        wanted = render(current, names, page)
        if wanted == current:
            continue
        if args.check:
            stale.append(page)
            sys.stdout.writelines(
                difflib.unified_diff(
                    current.splitlines(True), wanted.splitlines(True), page, f"{page} (generated)"
                )
            )
        else:
            path.write_text(wanted, encoding="utf-8")
            print(f"wrote {page}")
    wrong = contradictions()
    for line in wrong:
        print(line, file=sys.stderr)
    if wrong:
        return 1
    if stale:
        print(
            f"\n{len(stale)} page(s) have a stale generated block: run "
            "`python scripts/gen_docs.py` and commit the result.",
            file=sys.stderr,
        )
        return 1
    if args.check:
        print("generated documentation blocks are up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
