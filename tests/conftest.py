#!/usr/bin/env python3
"""
Pytest configuration and shared fixtures for OASR tests.

Two things beyond the usual fixtures live here, both aimed at making a green
run mean something (see ``tests/assets.py`` and ``docs/ci.md``):

``--strict-assets``
    Turn "skipped because the checkpoint was not on this box" into a failure.
    Assets a runner genuinely cannot have are named with
    ``--allow-missing-asset NAME`` so the gap is visible in the workflow file.

``--min-passed N``
    Fail the session if fewer than *N* tests passed.  A CUDA guard added to the
    wrong scope, or an import that quietly turns a module into skips, otherwise
    shrinks coverage without turning anything red.

``--test-timeout SECONDS``
    End the run, with every thread's stack, when one test runs longer than this
    (an hour by default).  A test hung in a CUDA call cannot be interrupted from
    Python; it used to hold the job until the runner's own limit.

``--max-other-skips N``
    Fail the session if more than *N* tests skipped for a reason other than a
    missing asset or a missing GPU.  Those two are counted by their own gates;
    the ``other skips:`` lines at the end of every run list the rest.
"""

import faulthandler
import os
import sys

# A developer's own tuning results (the user tier of ``oasr.tune.database``,
# ``~/.cache/oasr/tune``) override the shipped rule tables, so a test that pins
# what the shipped table selects would observe whatever that box last tuned.
# Set before anything imports ``oasr``: the tiers are read on first lookup.
# Tests that exercise the user tier point it at a temp dir explicitly.
os.environ.setdefault("OASR_TUNE_USER_DB", "off")

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, "python")

# `tests/` has no __init__.py, so make the sibling helper importable by name
# both here and from the test modules themselves.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import assets  # noqa: E402  — needs the sys.path line above


def pytest_addoption(parser):
    """Register custom command-line options."""
    parser.addoption(
        "--ckpt-dir",
        action="store",
        default="",
        help="Path to WeNet checkpoint dir (overrides $CKPT_DIR)",
    )
    parser.addoption(
        "--audio-path",
        action="store",
        default="",
        help="Path to a test audio file (overrides $AUDIO_PATH)",
    )
    parser.addoption(
        "--lang-dir",
        action="store",
        default="",
        help="Path to a pre-built language directory (overrides $LANG_DIR)",
    )
    parser.addoption(
        "--wav-dir",
        action="store",
        default="",
        help="Directory of test WAV files (overrides $WAV_DIR)",
    )
    parser.addoption(
        "--strict-assets",
        action="store_true",
        default=os.environ.get("OASR_TEST_STRICT_ASSETS", "") == "1",
        help=(
            "Fail instead of skipping when a declared external asset "
            "(checkpoint / audio / reference graph) is missing"
        ),
    )
    parser.addoption(
        "--allow-missing-asset",
        action="append",
        default=[],
        metavar="NAME",
        help=(
            "Under --strict-assets, permit this asset to be absent "
            "(repeatable; NAME is the env var, e.g. WENET_REF_DIR)"
        ),
    )
    parser.addoption(
        "--min-passed",
        action="store",
        type=int,
        default=0,
        help="Fail the session if fewer than N tests passed (coverage floor)",
    )
    parser.addoption(
        "--test-timeout",
        action="store",
        type=float,
        default=float(os.environ.get("OASR_TEST_TIMEOUT", "3600")),
        metavar="SECONDS",
        help=(
            "End the run, with every thread's stack, when one test runs longer than "
            "this (default 3600, or $OASR_TEST_TIMEOUT; 0 disables).  A test hung in "
            "a CUDA call otherwise holds the job until the runner's own limit"
        ),
    )
    parser.addoption(
        "--max-other-skips",
        action="store",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Fail the session if more than N tests skipped for a reason other than "
            "a missing asset or a missing GPU (see the `other skips:` summary line)"
        ),
    )


# CLI option -> the env var tests/assets.py reads.  Writing the option back into
# the environment keeps one source of truth: everything resolves through
# ``assets.resolve`` regardless of how the path was supplied.
_OPTION_ENV = {
    "--ckpt-dir": "CKPT_DIR",
    "--audio-path": "AUDIO_PATH",
    "--lang-dir": "LANG_DIR",
    "--wav-dir": "WAV_DIR",
}


def pytest_configure(config):
    """Register custom markers and wire up the asset gate."""
    config.addinivalue_line("markers", "cuda: mark test as requiring CUDA")
    config.addinivalue_line("markers", "slow: mark test as slow-running")
    config.addinivalue_line(
        "markers",
        "requires_assets(*names): skip (or, under --strict-assets, fail) unless "
        "every named asset from tests/assets.py is present",
    )

    for opt, env in _OPTION_ENV.items():
        value = config.getoption(opt)
        if value:
            os.environ[env] = value

    assets.configure(
        strict=config.getoption("--strict-assets"),
        allow_missing=config.getoption("--allow-missing-asset"),
    )

    # The watchdog writes here: the real stderr, duplicated now, because pytest
    # replaces fd 2 while it captures and a hang is exactly when that capture
    # is never shown.
    if config.getoption("--test-timeout") > 0:
        try:
            _WATCHDOG["out"] = os.fdopen(os.dup(sys.__stderr__.fileno()), "w")
        except (OSError, ValueError, AttributeError):  # no real stderr (an embedder)
            _WATCHDOG["out"] = None


def pytest_report_header(config):
    """Say up front what the run can and cannot check."""
    del config
    missing = [name for name in assets.ASSETS if not assets.present(name)]
    mode = "strict" if assets.STATE.strict else "skip"
    head = (
        f"oasr assets: {len(assets.ASSETS) - len(missing)} present, "
        f"{len(missing)} missing ({mode} mode)"
    )
    if not missing:
        return [head]
    return [head, "  missing: " + ", ".join(sorted(missing))]


def pytest_runtest_setup(item):
    """Honour ``@pytest.mark.cuda`` and ``@pytest.mark.requires_assets(...)``."""
    # `cuda` used to be registered and then ignored: gating came from whether a
    # test happened to request the `device` fixture, so a test inside a
    # `@pytest.mark.cuda` class that did not take `device` ran anyway.  One such
    # test (`TestCtcStateCacheManager::test_get_unallocated_raises`) reached
    # `GpuStreamingDecoder`, which JIT-compiles, and died on a runner with no
    # nvcc.  The marker now means what it says.
    if not torch.cuda.is_available() and next(item.iter_markers(name="cuda"), None) is not None:
        pytest.skip("CUDA not available")

    for mark in item.iter_markers(name="requires_assets"):
        if mark.args:
            assets.require(*mark.args)


#: Where the per-test watchdog writes (``--test-timeout``); set in ``pytest_configure``.
_WATCHDOG: dict = {"out": None}


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """Bound one test's wall time (``--test-timeout``).

    A hung test is usually hung in a CUDA call, with the GIL held or a device
    that will never answer, so nothing written in Python can interrupt it and a
    signal is not delivered until the call returns.  ``faulthandler``'s watchdog
    is a C thread: it dumps every thread's stack, which names the test and the
    call it is stuck in, and ends the process.  The run fails in an hour, with
    evidence, instead of at the runner's limit with none.
    """
    del nextitem
    timeout = item.config.getoption("--test-timeout")
    out = _WATCHDOG["out"]
    armed = timeout > 0 and out is not None
    if armed:
        faulthandler.dump_traceback_later(timeout, exit=True, file=out)
    try:
        yield
    finally:
        if armed:
            faulthandler.cancel_dump_traceback_later()


#: Passed-test tally for the ``--min-passed`` floor.  Counted here rather than
#: read off the terminal reporter so the floor also works under ``-p no:terminal``.
_PASSED = {"n": 0}
#: Skips that are neither a missing asset nor a missing GPU, by reason.  Those
#: two are counted and reported by their own gates; what is left is every
#: ``pytest.skip`` and ``importorskip`` nothing else accounts for, which is
#: where a test that quietly stopped running hides.
_OTHER_SKIPS: dict = {}


def _skip_reason(report) -> str:
    longrepr = report.longrepr
    if isinstance(longrepr, tuple) and len(longrepr) == 3:
        return str(longrepr[2]).removeprefix("Skipped: ")
    return str(longrepr)


def pytest_runtest_logreport(report):
    if report.when == "call" and report.passed:
        _PASSED["n"] += 1
    if report.skipped and not hasattr(report, "wasxfail"):
        reason = _skip_reason(report)
        # ``assets.require`` words its skips ``<what>: ... (set $ENV)``.
        if reason == "CUDA not available" or "(set $" in reason:
            return
        _OTHER_SKIPS[reason] = _OTHER_SKIPS.get(reason, 0) + 1


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Print the asset table and the coverage-floor line."""
    del exitstatus
    write = terminalreporter.write_line
    write("")
    write("external assets:")
    for line in assets.report_lines():
        write(line)
    if assets.STATE.gated and not assets.STATE.strict:
        total = sum(assets.STATE.gated.values())
        write(
            f"  -> {total} test(s) skipped for missing or incomplete assets. "
            f"A green run does not cover them; use --strict-assets to make this fatal."
        )

    if _OTHER_SKIPS:
        total = sum(_OTHER_SKIPS.values())
        limit = config.getoption("--max-other-skips")
        over = limit is not None and total > limit
        write(
            f"other skips: {total} test(s) skipped for a reason that is neither a "
            "missing asset nor a missing GPU"
            + (f"  <-- OVER --max-other-skips {limit}" if over else ""),
            red=over,
        )
        for reason, count in sorted(_OTHER_SKIPS.items(), key=lambda kv: (-kv[1], kv[0]))[:12]:
            write(f"  {count:4d}  {reason[:140]}")
        if len(_OTHER_SKIPS) > 12:
            write(f"        ... and {len(_OTHER_SKIPS) - 12} more reason(s)")

    floor = config.getoption("--min-passed")
    if floor:
        ok = _PASSED["n"] >= floor
        write(
            f"coverage floor: {_PASSED['n']} passed, minimum {floor}"
            + ("" if ok else "  <-- BELOW FLOOR"),
            red=not ok,
        )


def pytest_sessionfinish(session, exitstatus):
    """Fail the session when fewer tests passed than ``--min-passed`` demands."""
    floor = session.config.getoption("--min-passed")
    if floor and _PASSED["n"] < floor and exitstatus == pytest.ExitCode.OK:
        print(
            f"\nERROR: only {_PASSED['n']} tests passed, below the --min-passed "
            f"floor of {floor}.  Coverage shrank — find what started skipping "
            f"rather than lowering the floor.",
            file=sys.stderr,
        )
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
    limit = session.config.getoption("--max-other-skips")
    skipped = sum(_OTHER_SKIPS.values())
    if limit is not None and skipped > limit and exitstatus == pytest.ExitCode.OK:
        print(
            f"\nERROR: {skipped} tests skipped outside the asset and GPU gates, above "
            f"--max-other-skips {limit}.  Read the `other skips:` lines: a test that "
            "skips for a reason nobody counts is a test that stopped running.",
            file=sys.stderr,
        )
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture(scope="session")
def ckpt_dir():
    """WeNet checkpoint dir; skips (or fails under --strict-assets) if absent."""
    return assets.require("CKPT_DIR")


@pytest.fixture(scope="session")
def audio_path():
    """A single test .wav; skips (or fails under --strict-assets) if absent."""
    return assets.require("AUDIO_PATH")


@pytest.fixture(scope="session")
def lang_dir():
    """Pre-built lang dir; skips (or fails under --strict-assets) if absent."""
    return assets.require("LANG_DIR")


@pytest.fixture(scope="session")
def wav_dir():
    """Directory of test .wav files; skips (or fails under --strict-assets)."""
    return assets.require("WAV_DIR")


@pytest.fixture(scope="session")
def silero_vad_dir():
    """Silero VAD weights dir; skips (or fails under --strict-assets)."""
    return assets.require("SILERO_VAD_DIR")


@pytest.fixture(scope="session")
def device():
    """Return CUDA device if available, otherwise skip."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda")


@pytest.fixture(scope="session")
def oasr_module():
    """Import and return the oasr module."""
    try:
        import oasr

        return oasr
    except ImportError as e:
        pytest.skip(f"oasr module not available: {e}")


@pytest.fixture(params=[torch.float32, torch.float16])
def dtype(request):
    """Parametrize tests with different dtypes."""
    return request.param


@pytest.fixture(params=[torch.float32, torch.float16, torch.bfloat16])
def dtype_all(request):
    """Parametrize tests with all supported dtypes."""
    if request.param == torch.bfloat16:
        if not torch.cuda.is_bf16_supported():
            pytest.skip("BF16 not supported on this device")
    return request.param


# Common test shapes
@pytest.fixture(
    params=[
        (2, 128, 256),  # Small
        (4, 256, 512),  # Medium
        (8, 512, 768),  # Large
    ]
)
def batch_seq_hidden(request):
    """Common (batch_size, seq_len, hidden_size) shapes."""
    return request.param


def get_rtol_atol(dtype):
    """Get relative and absolute tolerance based on dtype."""
    if dtype == torch.float32:
        return 1e-4, 1e-4
    elif dtype == torch.float16:
        return 1e-2, 1e-2
    elif dtype == torch.bfloat16:
        return 1e-2, 1e-2
    else:
        return 1e-3, 1e-3
