"""Every environment variable the code reads is declared, tested and dated.

``oasr/_switches.py`` is the one table.  There used to be three -- the code, a
hand-written list in ``AGENTS.md`` and whatever the docs mentioned -- and they
had drifted: five variables were documented nowhere, fourteen were named by no
test, and none of the rollback switches had a date, so an old path kept for
one release's A/B stayed for good.
"""

from __future__ import annotations

import re

import assets
import pytest
from helpers import REPO_ROOT

import oasr
from oasr import _switches
from oasr._api import version_tuple

#: Switches with two arms that no test runs both of, yet.  It may only shrink:
#: a switch that gains a test must leave it (the test below says so), and a new
#: switch is not added here but given its test.
UNTESTED = {
    # Read once by C++, into a function-local static: a second arm needs a
    # second process.
    "OASR_GEMM_WS_CACHE",
    "OASR_CUDNN_CONV_FUSED",
}

_PY_LITERAL = re.compile(r"""["'](OASR_[A-Z0-9_]+)["']""")
_CXX_GETENV = re.compile(r"""getenv\(\s*"(OASR_[A-Z0-9_]+)\"""")
_CXX_SUFFIXES = (".h", ".hpp", ".cuh", ".cu", ".cpp", ".cc", ".jinja")


def _read_by_the_package() -> dict:
    """``{name: [files]}`` for every ``OASR_*`` variable the shipped code names."""
    found: dict = {}
    for path in sorted((REPO_ROOT / "oasr").rglob("*.py")):
        if path.name == "_switches.py":
            continue
        for name in _PY_LITERAL.findall(path.read_text(encoding="utf-8")):
            found.setdefault(name, []).append(str(path.relative_to(REPO_ROOT)))
    for root in ("csrc", "include"):
        for path in sorted((REPO_ROOT / root).rglob("*")):
            if path.suffix in _CXX_SUFFIXES:
                for name in _CXX_GETENV.findall(path.read_text(encoding="utf-8", errors="replace")):
                    found.setdefault(name, []).append(str(path.relative_to(REPO_ROOT)))
    return found


@pytest.fixture(scope="module")
def table() -> dict:
    return _switches.by_name()


def test_every_variable_the_code_reads_is_declared(table: dict) -> None:
    # A test asset's name is a variable too, read by the tests and not by the package.
    known = set(table) | set(assets.ASSETS)
    undeclared = {
        name: files for name, files in _read_by_the_package().items() if name not in known
    }
    assert not undeclared, f"declare these in oasr/_switches.py: {undeclared}"


def test_every_declared_variable_is_still_read(table: dict) -> None:
    for switch in table.values():
        source = REPO_ROOT / switch.read_by
        assert source.is_file(), f"{switch.name}: {switch.read_by} does not exist"
        assert switch.name in source.read_text(encoding="utf-8", errors="replace"), (
            f"{switch.name} is declared as read by {switch.read_by}, which does not name it: "
            "remove the row, or point it at the file that reads the variable"
        )


def test_each_row_says_what_the_variable_is_for(table: dict) -> None:
    assert len(table) == len(_switches.SWITCHES), "a variable is declared twice"
    for switch in table.values():
        assert switch.kind in _switches.KINDS, switch.name
        assert len(switch.purpose) > 20, switch.name
        # One table row each: a newline or a pipe would break it.
        assert "\n" not in switch.purpose and "|" not in switch.purpose, switch.name
        assert (switch.remove_in is not None) == (
            switch.kind == "rollback"
        ), f"{switch.name}: a rollback switch names the release it goes in, and only one does"


def test_a_rollback_switch_does_not_outlive_its_release(table: dict) -> None:
    """A date that binds: at that release the old path is deleted with its
    switch, or the row is given a later date by someone who decided to."""
    now = version_tuple(oasr.__version__)
    overdue = [
        f"{s.name} (goes in {s.remove_in})"
        for s in table.values()
        if s.remove_in is not None and version_tuple(s.remove_in) <= now
    ]
    assert not overdue, f"this is {oasr.__version__}: remove the old path, or re-date: {overdue}"


def test_the_flag_a_switch_lands_in_exists(table: dict) -> None:
    for switch in table.values():
        if switch.flag is None:
            continue
        source = (REPO_ROOT / switch.read_by).read_text(encoding="utf-8")
        assert re.search(
            rf"^{re.escape(switch.flag)}\b", source, re.MULTILINE
        ), f"{switch.name}: {switch.read_by} has no module-level {switch.flag}"


def test_both_arms_of_a_switch_are_run_by_the_test_it_names(table: dict) -> None:
    for switch in table.values():
        if switch.kind not in _switches.TWO_ARMED:
            continue
        if switch.name in UNTESTED:
            assert (
                switch.tested_by is None
            ), f"{switch.name} has a test now: take it out of UNTESTED in this file"
            continue
        assert switch.tested_by, f"{switch.name} has two arms and names no test that runs both"
        test = REPO_ROOT / switch.tested_by
        assert test.is_file(), f"{switch.name}: {switch.tested_by} does not exist"
        text = test.read_text(encoding="utf-8")
        named = [token for token in (switch.name, switch.flag, switch.evidence) if token]
        assert any(
            token in text for token in named
        ), f"{switch.name}: {switch.tested_by} names none of {named}"


def test_the_untested_list_only_names_real_switches(table: dict) -> None:
    assert UNTESTED <= set(table)
    assert all(table[name].kind in _switches.TWO_ARMED for name in UNTESTED)


def test_the_reference_lists_every_variable_once(table: dict) -> None:
    reference = _switches.reference()
    for name in table:
        assert reference.count(f"| `{name}` |") == 1, name
    for page in ("AGENTS.md", "docs/environment.md"):
        text = (REPO_ROOT / page).read_text(encoding="utf-8")
        assert reference.strip() in text, f"{page} is stale: run `python scripts/gen_docs.py`"
