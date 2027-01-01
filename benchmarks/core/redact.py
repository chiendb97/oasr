# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""API keys stay out of result files.

A record says how its numbers were measured: the ``OASR_*`` variables, the command
line, the backend's options, the command a server was started with.  A key can be
given in any of them, and a record is made to be shared.  The writers therefore
pass the whole record through :func:`redact`, so a field added later is covered.

Nothing here imports torch: ``asrbench`` must not (see ``asrbench.environment``).
"""

from __future__ import annotations

import re
from typing import Any

REDACTED = "<redacted>"

#: ``OASR_API_KEY``, ``--api-key``, ``api_key`` -- and not ``api_key_env``, which
#: names a variable.  ``OASR_API_KEY`` is the only credential OASR has:
#: ``test_benchmark_redact.py`` fails on another one that is not covered here.
_NAME = r"[\w-]*api[-_]?key"
_IS_NAME = re.compile(_NAME, re.IGNORECASE)
#: One argument that is all key: ``--api-key=...``, ``api_key=...`` (after ``-o``).
_ASSIGNED = re.compile(rf"((?:--option=)?{_NAME}=).+", re.IGNORECASE | re.DOTALL)
#: A key inside a longer one: ``server_args=["--api-key", "..."]``.
_INSIDE = re.compile(
    r"""(api[-_]key["']?\s*[=:,]\s*|--api-key\s+)("[^"]*"|'[^']*'|[^\s,"'\]}]+)""",
    re.IGNORECASE,
)


def redact(record: Any) -> Any:
    """A copy of *record*, a JSON-like value, with every API key in it replaced."""
    if isinstance(record, dict):
        return {
            name: (
                REDACTED
                if isinstance(name, str) and _IS_NAME.fullmatch(name) and value not in (None, "")
                else redact(value)
            )
            for name, value in record.items()
        }
    if isinstance(record, (list, tuple)):
        out, flag = [], False
        for value in record:
            out.append(REDACTED if flag else redact(value))
            # `--api-key` alone: the next argument is the key.
            flag = isinstance(value, str) and value[:2] == "--" and bool(_IS_NAME.fullmatch(value))
        return out
    if isinstance(record, str):
        if _ASSIGNED.fullmatch(record):
            return _ASSIGNED.sub(rf"\g<1>{REDACTED}", record)
        return _INSIDE.sub(rf"\g<1>{REDACTED}", record)
    return record
