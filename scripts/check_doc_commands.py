#!/usr/bin/env python3
# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Check that the commands the documentation shows can be typed.

Two failures reached users through the README, and neither is visible to a
linter that reads prose:

* a comment after a line-continuation backslash (``--flag value \\   # note``),
  which ends the command there and hands the shell the rest as a new one;
* a flag the program does not have: renamed, removed, or never added.

This reads every fenced shell block in the README, ``docs/``, CONTRIBUTING and
the example READMEs, and checks each ``oasr-server`` and ``oasr`` command
against the flags the programs define.  The definitions are read from source
(the clap struct and the argparse calls), so nothing is imported or built and
the check runs in the lint job.

    python scripts/check_doc_commands.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
DOCS = [
    ROOT / "README.md",
    ROOT / "CONTRIBUTING.md",
    *sorted((ROOT / "docs").glob("*.md")),
    *sorted((ROOT / "examples").rglob("README.md")),
]
SHELL_LANGS = {"bash", "sh", "shell", "console", ""}
#: ``oasr <sub>`` commands that forward their flags to another parser.
FORWARDED = {"serve": "oasr-server"}
#: Subcommands whose flags are defined elsewhere (argparse modules of their own).
UNCHECKED = {"convert", "tune", "quantize", "doctor", "jit"}


def server_flags() -> Set[str]:
    """``--flags`` of ``oasr-server``, from the clap struct's ``#[arg(long ...)]`` fields."""
    text = (ROOT / "rust/crates/oasr-serve/src/config.rs").read_text(encoding="utf-8")
    flags: Set[str] = set()
    for attr, field in re.findall(r"#\[arg\(([^\]]*)\)\]\s*pub\s+(\w+)\s*:", text):
        if not re.search(r"\blong\b", attr):
            continue
        named = re.search(r'long\s*=\s*"([^"]+)"', attr)
        flags.add("--" + (named.group(1) if named else field.replace("_", "-")))
    flags.update({"--help", "--version"})
    return flags


def cli_flags() -> Set[str]:
    """``--flags`` of the ``oasr`` client subcommands, from their ``add_argument`` calls."""
    text = (ROOT / "oasr/cli.py").read_text(encoding="utf-8")
    flags = set(re.findall(r'add_argument\(\s*"(--[\w-]+)"', text))
    flags.update(re.findall(r'"(--[\w-]+)",\s*\n?\s*(?:dest|action|type|default|help)', text))
    flags.update({"--help", "--version", "-o", "-h"})
    return flags


def shell_blocks(path: Path) -> Iterator[Tuple[int, List[str]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    start, lang, block = None, "", []
    for number, line in enumerate(lines, 1):
        fence = re.match(r"^\s*```(\w*)\s*$", line)
        if fence and start is None:
            start, lang, block = number + 1, fence.group(1).lower(), []
        elif fence:
            if lang in SHELL_LANGS:
                yield start, block
            start = None
        elif start is not None:
            block.append(line)


def commands(first_line: int, block: List[str]) -> Iterator[Tuple[int, str, List[str]]]:
    """``(line, joined command, problems)`` for each command in a block."""
    number, pending, begun, problems = first_line, "", first_line, []
    for offset, raw in enumerate(block):
        number = first_line + offset
        if re.search(r"\\\s+#", raw):
            problems.append(
                "a comment follows the line-continuation backslash, which ends the command there"
            )
        line = raw.rstrip()
        if not pending:
            begun = number
        if line.endswith("\\"):
            pending += line[:-1] + " "
            continue
        yield begun, (pending + line).strip(), problems
        pending, problems = "", []
    if pending:
        yield begun, pending.strip(), problems


def check() -> List[str]:
    known: Dict[str, Set[str]] = {"oasr-server": server_flags(), "oasr": cli_flags()}
    errors: List[str] = []
    for path in DOCS:
        rel = path.relative_to(ROOT)
        for first, block in shell_blocks(path):
            for line, command, problems in commands(first, block):
                command = re.sub(r"^\$\s*", "", command)
                words = command.split("#", 1)[0].split()
                # `docker run ... image <server flags>` and `VAR=x oasr-server ...` too.
                for program in ("oasr-server", "oasr"):
                    if program in words:
                        words = words[words.index(program) :]
                        break
                else:
                    continue
                program, rest = words[0], words[1:]
                for problem in problems:
                    errors.append(f"{rel}:{line}: {problem}")
                if program == "oasr":
                    sub = next((w for w in rest if not w.startswith("-")), "")
                    if sub in UNCHECKED:
                        continue
                    program = FORWARDED.get(sub, program)
                for word in rest:
                    flag = word.split("=", 1)[0]
                    if flag.startswith("--") and flag not in known[program]:
                        errors.append(f"{rel}:{line}: {program} has no {flag} flag")
    return errors


def main() -> int:
    errors = check()
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        print(
            f"\n{len(errors)} command(s) in the documentation cannot run as written.",
            file=sys.stderr,
        )
        return 1
    print("documented commands agree with the programs' flags")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
