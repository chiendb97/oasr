# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""An API key given to a benchmark is in no file the benchmark writes."""

from __future__ import annotations

import json
import sys

import pytest
from asrbench_fixtures import run_tiny

from benchmarks.asrbench.correctness import Thresholds, run_validation
from benchmarks.asrbench.regression import Comparable, compare, load_thresholds
from benchmarks.asrbench.results import load_run, write_run_json
from benchmarks.core import env, report
from benchmarks.core.redact import REDACTED, redact

KEY = "sk-sentinel-0123456789"


@pytest.fixture
def given_everywhere(monkeypatch):
    """A key in the environment and on the command line of this process."""
    monkeypatch.setenv("OASR_API_KEY", KEY)
    monkeypatch.setattr(sys, "argv", ["asrbench", "run", "-o", f"api_key={KEY}"])


def _written(root) -> str:
    """Everything in the files under *root*, which must not be empty."""
    files = [p for p in root.rglob("*") if p.is_file()]
    assert files
    return "\n".join(p.read_text(encoding="utf-8") for p in files)


@pytest.mark.parametrize(
    "args, expected",
    [
        (["--api-key", KEY, "--dtype", "float16"], ["--api-key", REDACTED, "--dtype", "float16"]),
        ([f"--api-key={KEY}"], [f"--api-key={REDACTED}"]),
        (["-o", f"api_key={KEY}, with a comma"], ["-o", f"api_key={REDACTED}"]),
        ([f"-oapi_key={KEY}"], [f"-oapi_key={REDACTED}"]),
        ([f"--option=api_key={KEY}"], [f"--option=api_key={REDACTED}"]),
        ([f"server_args=[--api-key, {KEY}]"], [f"server_args=[--api-key, {REDACTED}]"]),
        ([f'server_args=["--api-key", "{KEY}"]'], [f'server_args=["--api-key", {REDACTED}]']),
        ([f"server_args=[--api-key={KEY}, -v]"], [f"server_args=[--api-key={REDACTED}, -v]"]),
        ([f"oasr-server --api-key {KEY} -v"], [f"oasr-server --api-key {REDACTED} -v"]),
    ],
)
def test_a_key_on_a_command_line_is_replaced(args, expected):
    assert redact(args) == expected
    assert redact(expected) == expected


def test_a_key_under_its_name_is_replaced_whatever_its_type():
    record = {"OASR_API_KEY": KEY, "options": {"api_key": 12345}, "nested": [{"api-key": KEY}]}
    assert redact(record) == {
        "OASR_API_KEY": REDACTED,
        "options": {"api_key": REDACTED},
        "nested": [{"api-key": REDACTED}],
    }


def test_nothing_else_is_touched():
    record = {
        "api_key_env": "MY_API_KEY",  # the name of a variable
        "api_key": None,
        "OASR_API_KEY": "",  # set to nothing: no key
        "argv": ["run", "-o", "api_key_env=MY_API_KEY", "--max-new-tokens", "5"],
        "command": ["oasr-server", "--api-key"],
        "result": {"key": "offline[batch=8]@w1", "first_token_ms": 12.5, "n": 3, "ok": True},
        "text": "she lost the key, and the token: a ring",
    }
    assert redact(record) == record


def test_every_credential_the_project_declares_is_covered():
    from oasr._switches import SWITCHES

    declared = [s.name for s in SWITCHES if s.kind == "client"]
    assert "OASR_API_KEY" in declared
    assert redact(dict.fromkeys(declared, KEY)) == dict.fromkeys(declared, REDACTED)


def test_a_run_directory_holds_no_key(data_root, tmp_path, given_everywhere):
    path = run_tiny(data_root, tmp_path)
    assert KEY not in _written(path)
    run = load_run(path)
    assert run.meta["environment"]["oasr_env"]["OASR_API_KEY"] == REDACTED  # that it was set
    assert run.meta["environment"]["argv"][-1] == f"api_key={REDACTED}"

    # What a server backend adds, which the mock has no options for.
    server_args = ["--api-key", KEY]
    run.meta["backend"]["options"].update(api_key=KEY, server_args=server_args)
    run.meta["backend"]["instances"]["offline"]["info"]["config"]["command"] = server_args
    write_run_json(path, run.meta, run.results)
    assert KEY not in _written(path)


def test_a_validation_holds_and_returns_no_key(data_root, tmp_path, given_everywhere):
    report_, _ = run_validation(
        "mock", {}, dataset="librispeech/test-clean", num_items=2, normalizer="none",
        data_root=data_root, out_root=tmp_path, thresholds=Thresholds(),
    )  # fmt: skip
    assert KEY not in _written(tmp_path)
    assert KEY not in json.dumps(report_)  # what `validate --json` prints
    assert report_["environment"]["oasr_env"]["OASR_API_KEY"] == REDACTED


def test_the_sidecar_of_a_csv_holds_no_key(tmp_path, monkeypatch, given_everywhere):
    monkeypatch.setattr(env, "_CACHED", None)
    out = report.Reporter(output=str(tmp_path / "r.csv"))
    out.finalize()
    assert KEY not in _written(tmp_path)
    assert (
        json.loads((tmp_path / "r.meta.json").read_text())["oasr_env"]["OASR_API_KEY"] == REDACTED
    )


def test_comparing_an_older_record_neither_prints_its_key_nor_calls_it_another_setup():
    def record(**options) -> Comparable:
        backend = {"name": "b", "options": options, "instances": {}}
        meta = {"environment": {"gpus": []}, "backend": backend}
        return Comparable(path=None, label="x", kind="run", meta=meta, results={})

    def compared(a, b) -> str:
        summary, _ = compare(a, b, load_thresholds(None), allow_config_change=True)
        return json.dumps(summary, default=str)

    old = record(api_key=KEY, server_args=["--api-key", KEY], dtype="float16")
    same = record(server_args=["--api-key", REDACTED], dtype="float16")
    other = record(server_args=["--max-batch-size", "8"], dtype="float32")
    assert "configuration differs" not in compared(old, same)
    text = compared(old, other)
    assert "configuration differs" in text and KEY not in text


@pytest.mark.parametrize("given, sent", [(f"{KEY}\n", KEY), (f" {KEY}", KEY), (12345, "12345")])
def test_white_space_around_a_key_is_dropped(given, sent):
    from benchmarks.asrbench.backends.openai_http import OpenAIHttpBackend

    headers = OpenAIHttpBackend({"base_url": "http://x", "api_key": given})._headers()
    assert headers == {"Authorization": f"Bearer {sent}"}


@pytest.mark.parametrize("bad", ["sk-\nsentinel", "sk-sentinel\u1ea1"])
def test_a_key_no_header_can_carry_is_refused_without_being_quoted(bad):
    """Each request used to fail with "Illegal header value b'Bearer ...'", into requests.jsonl."""
    from benchmarks.asrbench.backends.openai_http import OpenAIHttpBackend

    with pytest.raises(ValueError, match="API key") as refused:
        OpenAIHttpBackend({"base_url": "http://x", "api_key": bad})._headers()
    assert "sentinel" not in str(refused.value)
