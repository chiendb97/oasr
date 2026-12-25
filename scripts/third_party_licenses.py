#!/usr/bin/env python3
# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Generate THIRD_PARTY_LICENSES.md -- or, with ``--check``, fail if it is stale.

The Rust half is cargo-about over the workspace (``rust/about.toml``,
``rust/about.hbs``); the C and C++ components and the derived sources are static text
in the template.  Needs ``cargo-about`` (``cargo install --locked cargo-about
--features cli``), at the version CI pins in ``.github/workflows/lint.yml``: its
output is the file.

    python scripts/third_party_licenses.py           # rewrite the file
    python scripts/third_party_licenses.py --check   # CI: exit 1 when stale
"""

from __future__ import annotations

import argparse
import difflib
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / "THIRD_PARTY_LICENSES.md"


def generate() -> str:
    manifest = str(REPO / "rust" / "Cargo.toml")
    # The one networked step.  Generation itself is --offline: license texts come
    # from the crates as published (or SPDX's canonical text), never from a
    # lookup of the crate's repository, whose answer moves with its default branch.
    subprocess.run(["cargo", "fetch", "--locked", "--manifest-path", manifest], check=True)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "licenses.md"
        subprocess.run(
            [
                "cargo",
                "about",
                "generate",
                "--offline",
                "--locked",
                "--fail",
                "--workspace",
                "--manifest-path",
                manifest,
                "--config",
                str(REPO / "rust" / "about.toml"),
                "--output-file",
                str(out),
                str(REPO / "rust" / "about.hbs"),
            ],
            check=True,
        )
        # One trailing newline, whatever the template's last `{{/each}}` leaves.
        return out.read_text(encoding="utf-8").rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if the file is stale")
    args = parser.parse_args()

    text = generate()
    if not args.check:
        OUTPUT.write_text(text, encoding="utf-8")
        print(f"wrote {OUTPUT.relative_to(REPO)}")
        return 0
    current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else ""
    if current == text:
        print(f"{OUTPUT.relative_to(REPO)} is up to date")
        return 0
    diff = difflib.unified_diff(
        current.splitlines(), text.splitlines(), "committed", "generated", lineterm="", n=1
    )
    print("\n".join(list(diff)[:80]))
    print(
        f"\n{OUTPUT.relative_to(REPO)} is stale: run `python scripts/third_party_licenses.py` "
        "and commit the result.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
