"""Console-script entry point for the Rust ``oasr-server`` front-end.

``pip install`` compiles the Rust serving core into the :mod:`oasr._core`
extension module via setuptools-rust (see ``pyproject.toml``'s
``[[tool.setuptools-rust.ext-modules]]``).  This thin wrapper forwards the
process ``argv`` into it so ``oasr-server ...`` on the ``PATH`` behaves like the
old standalone binary — same flags, same HTTP/gRPC servers, just shipped inside
the wheel instead of a separately-built executable.

``oasr-server --gpus`` starts its replicas as ``python -m oasr._server_cli``
with this interpreter, so the module must stay runnable that way.
"""

import sys
from typing import Sequence


def main() -> None:
    try:
        from oasr._core import serve
    except ImportError as exc:  # pragma: no cover - surfaced only on broken installs
        raise SystemExit(
            "oasr._core is not available — the Rust serving extension was not built. "
            "Reinstall with a Rust toolchain present (e.g. `pip install -e .`)."
        ) from exc

    _prepare(sys.argv)
    # Pass the full argv (including the program name at index 0); the Rust side
    # parses it with clap exactly as the standalone binary does.  `serve` blocks
    # until SIGINT/SIGTERM, then returns.  It raises when the server could not
    # start or its engine can no longer serve: one line and a failure status,
    # which is what a supervisor restarts on, rather than a traceback into
    # this wrapper.
    try:
        serve(sys.argv)
    except RuntimeError as exc:
        raise SystemExit(f"oasr-server: {exc}") from None


def _prepare(argv: Sequence[str]) -> None:
    """What the Rust front-end does not do for the Python half of the process.

    Python's log records join the server's log, so the engine's start-up is
    visible, and the toolchain the JIT needs is checked before the engine finds
    out one piece at a time.  A ``--help`` or ``--version`` run is left alone.
    """
    if any(a in ("-h", "--help", "-V", "--version") for a in argv[1:]):
        return
    import logging

    from oasr._logging import configure_server_logging
    from oasr.doctor import FAIL, run_checks

    configure_server_logging(argv)
    log = logging.getLogger("oasr.server")
    for check in run_checks(gpu=False):
        if check.status == "ok":
            continue
        report = log.error if check.status == FAIL else log.warning
        report("%s: %s%s", check.name, check.detail, f" (fix: {check.fix})" if check.fix else "")


if __name__ == "__main__":
    main()
