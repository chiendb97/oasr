#!/usr/bin/env python3
# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Hold the stable Python API to its record, ``ci/public-api.json``.

``oasr/_api.py`` names the stable tier and keeps the deprecations; this script
compares the tier as the code has it with the tier as it was last recorded.

    python scripts/public_api.py                # the record is current, the deprecations sound
    python scripts/public_api.py --update       # record a change that is meant
    python scripts/public_api.py --base REF     # nothing recorded at REF was broken since

A name that is gone, moved or newly required is a *break*.  ``--update``
refuses to record one, and ``--base`` to pass one, unless a ``Deprecation`` in
``oasr/_api.py`` covers it and its removal release has come.  An addition only
has to be recorded.  ``--base`` is the check a pull request cannot satisfy by
editing the record: it reads the record of the branch being merged into.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
RECORD = REPO / "ci" / "public-api.json"

COMMENT = (
    "The stable Python API (oasr/_api.py: STABLE), as data. Regenerate with "
    "`python scripts/public_api.py --update`, which refuses a removal or an "
    "incompatible change that has no Deprecation. '?' marks an optional parameter or field."
)


def load(text: str) -> Dict[str, Any]:
    return dict(json.loads(text)["names"])


def recorded_at(ref: str) -> Optional[Dict[str, Any]]:
    """The record as *ref* has it; ``None`` where it does not exist yet."""
    shown = subprocess.run(
        ["git", "show", f"{ref}:{RECORD.relative_to(REPO).as_posix()}"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    return load(shown.stdout) if shown.returncode == 0 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true", help="rewrite the record")
    parser.add_argument("--base", metavar="REF", help="compare with the record at this git ref")
    args = parser.parse_args()

    import oasr
    from oasr import _api

    version = oasr.__version__
    current = _api.surface()
    problems = _api.check_deprecations(version)

    if args.base:
        base = recorded_at(args.base)
        if base is None:
            print(f"{args.base} has no {RECORD.name}: nothing was promised there")
        else:
            breaks, _ = _api.compare(base, current)
            problems += _api.unexcused(breaks, version)
            print(f"against {args.base}: {len(breaks)} break(s), {len(problems)} not allowed")
    else:
        recorded = load(RECORD.read_text()) if RECORD.exists() else {}
        breaks, additions = _api.compare(recorded, current)
        problems += _api.unexcused(breaks, version)
        if args.update and not problems:
            payload = {"_comment": COMMENT, "names": current}
            RECORD.write_text(json.dumps(payload, indent=2) + "\n")
            print(
                f"recorded {len(current)} names ({len(additions)} addition(s), "
                f"{len(breaks)} allowed break(s))"
            )
            return 0
        if not args.update and (breaks or additions):
            for path in additions:
                print(f"  + {path}")
            for path in breaks:
                print(f"  - {path}")
            problems.append(
                f"{RECORD.relative_to(REPO)} is not the API the code has: "
                "run `python scripts/public_api.py --update`"
            )

    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    if not problems:
        print(f"the stable API agrees with its record ({len(current)} names)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
