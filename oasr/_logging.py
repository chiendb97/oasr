# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Where Python's log records go when the Rust front-end owns the process.

``oasr-server`` configures ``tracing`` for its own crates and, until this
module, nothing for Python: the engine's INFO lines were dropped and its
warnings reached stderr bare.  A cold start compiles kernels for minutes, and
the log showed nothing between "loading ASREngine" and ready.

:func:`configure_server_logging` gives the root logger one handler that writes
to the stream the front-end writes to, at the level and in the format its own
``--log-level`` / ``--log-format`` flags ask for, so a log aggregator sees one
series of lines.  It does nothing when the embedding application has already
configured logging.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from typing import Optional, Sequence

__all__ = ["configure_server_logging", "configure_cli_logging"]

_LEVELS = {
    "trace": logging.DEBUG,
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warn": logging.WARNING,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}


def _flag(argv: Sequence[str], name: str) -> Optional[str]:
    """The value of ``--name value`` or ``--name=value`` in *argv*, last one wins."""
    value = None
    for i, arg in enumerate(argv):
        if arg == name and i + 1 < len(argv):
            value = argv[i + 1]
        elif arg.startswith(name + "="):
            value = arg.split("=", 1)[1]
    return value


class _Utc(logging.Formatter):
    """``tracing``'s timestamp: UTC, microseconds, a trailing ``Z``."""

    def formatTime(self, record: logging.LogRecord, datefmt: Optional[str] = None) -> str:
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
        return f"{stamp}.{int(record.msecs * 1000):06d}Z"


class _Json(_Utc):
    """One object per line, in the shape ``tracing``'s JSON formatter writes."""

    def format(self, record: logging.LogRecord) -> str:
        fields = {"message": record.getMessage()}
        if record.exc_info:
            fields["exception"] = self.formatException(record.exc_info)
        return json.dumps(
            {
                "timestamp": self.formatTime(record),
                "level": record.levelname,
                "fields": fields,
                "target": record.name,
            },
            ensure_ascii=False,
        )


def configure_server_logging(argv: Sequence[str]) -> None:
    """Send Python's log records to the server's log, as ``oasr-server``'s flags say."""
    root = logging.getLogger()
    if root.handlers:
        return  # the embedding application has its own configuration
    # ``--log-level`` may be a tracing filter (``oasr=debug,info``); take the
    # plain level when it is one, INFO otherwise.
    level = _LEVELS.get((_flag(argv, "--log-level") or "info").strip().lower(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    if (_flag(argv, "--log-format") or "text").strip().lower() == "json":
        handler.setFormatter(_Json())
    else:
        handler.setFormatter(_Utc("%(asctime)s %(levelname)5s %(name)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel(level)


def configure_cli_logging() -> None:
    """For ``oasr transcribe --ckpt-dir``: warnings, and kernel-compile progress, on stderr.

    The transcript is the command's stdout.  The only INFO worth a terminal's
    attention is the JIT's: a first run compiles for minutes and would
    otherwise look hung.
    """
    root = logging.getLogger()
    if root.handlers:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(handler)
    root.setLevel(logging.WARNING)
    logging.getLogger("oasr.jit").setLevel(logging.INFO)
