# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""An installed package adds a variant on each extension axis without editing this one.

The test installs nothing: an "installed distribution" is a directory on
``sys.path`` holding the modules and a ``*.dist-info`` with an
``entry_points.txt``, which is all ``importlib.metadata`` reads.  Each check
runs in a fresh interpreter, because a registry loads its plugins once per
process and the point is what a new process finds.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from helpers import REPO_ROOT

from oasr import _plugins

#: The template a plugin author copies.  The test reads it rather than a copy,
#: so what the README promises is what is checked.
TEMPLATE = REPO_ROOT / "examples" / "plugin"
PACKAGE = "oasr_demo_plugin"

#: A module beside the template's, advertised and broken: it costs only itself.
BROKEN = "oasr_broken_plugin"

#: Axis -> what a caller asks the registry, and what it then answers (JSON).
ASKS = {
    "decode": """
        from oasr.engine.decode import get_decode_strategy_class
        answer = get_decode_strategy_class("demo_family", None).__name__
    """,
    "streaming": """
        from oasr.engine.streaming_backend import get_streaming_backend_class
        answer = get_streaming_backend_class("demo_kind").__name__
    """,
    "batching": """
        from types import SimpleNamespace
        from oasr.engine.batching import build_batching_policy
        answer = type(build_batching_policy(SimpleNamespace(schedule_policy="demo_policy"))).__name__
    """,
    "tokenizer": """
        from oasr.tokenizers import TokenizerSpec, build_tokenizer, list_tokenizers
        built = build_tokenizer(TokenizerSpec(kind="demo_tokenizer"))
        answer = [type(built).__name__, "symbol_table" in list_tokenizers()]
    """,
    "features": """
        from oasr.features import FeatureConfig, FeatureSpec, list_extractors
        spec = FeatureSpec(kind="demo_raw", sample_rate=8000)
        config = spec.to_feature_config()
        answer = [
            config.feature_type,
            config.sample_rate,
            spec.mismatches(config),
            spec.mismatches(FeatureConfig(feature_type="fbank")),
            "fbank" in list_extractors(),
        ]
    """,
    "quantization": """
        from oasr.quantization.algorithms import list_algorithms
        answer = sorted(name for name in list_algorithms() if name.startswith("demo"))
    """,
}

EXPECTED = {
    "decode": "DemoStrategy",
    "streaming": "DemoBackend",
    "batching": "DemoPolicy",
    "tokenizer": ["DemoTokenizer", True],
    "features": [
        "demo_raw",
        8000,
        [],
        ["feature_type: spec='demo_raw' config='fbank'", "sample_rate: spec=8000 config=16000"],
        True,
    ],
    "quantization": ["demo_algorithm"],
}


def _entry_points() -> dict:
    """The template's `[project.entry-points]` tables: group -> {name: module}."""
    try:
        import tomllib
    except ImportError:  # Python 3.10
        import tomli as tomllib
    project = tomllib.loads((TEMPLATE / "pyproject.toml").read_text())["project"]
    return dict(project["entry-points"])


@pytest.fixture(scope="module")
def installed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """What `pip install` leaves behind for the template: its `*.dist-info`.

    That directory is all ``importlib.metadata`` reads.  The modules are
    imported from the template itself, which the interpreter is given as well.
    """
    site = tmp_path_factory.mktemp("site")
    (site / f"{BROKEN}.py").write_text('raise RuntimeError("this plugin does not import")\n')
    info = site / "oasr_demo_plugin-0.1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: oasr-demo-plugin\nVersion: 0.1.0\n"
    )
    lines = []
    for group, entries in _entry_points().items():
        lines.append(f"[{group}]")
        lines += [f"{name} = {module}" for name, module in entries.items()]
        if group == _plugins.AXES["tokenizer"].group:
            lines.append(f"broken = {BROKEN}")
    (info / "entry_points.txt").write_text("\n".join(lines) + "\n")
    return site


def _ask(site: Path, axis: str) -> dict:
    """Run *axis*'s question in a new interpreter that has the distribution installed."""
    program = textwrap.dedent(ASKS[axis]) + textwrap.dedent(f"""
        import json, sys
        loaded = sorted(m for m in sys.modules if m.startswith("{PACKAGE}."))
        print("ANSWER " + json.dumps({{"answer": answer, "loaded": loaded}}))
    """)
    path = os.pathsep.join([str(site), str(TEMPLATE), str(REPO_ROOT)])
    env = {**os.environ, "PYTHONPATH": path}
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, env=env, timeout=300
    )
    assert done.returncode == 0, done.stderr[-2000:]
    (line,) = [ln for ln in done.stdout.splitlines() if ln.startswith("ANSWER ")]
    return {**json.loads(line[len("ANSWER ") :]), "stderr": done.stderr}


@pytest.mark.parametrize("axis", sorted(ASKS))
def test_a_registry_finds_what_an_installed_package_registered(installed: Path, axis: str) -> None:
    said = _ask(installed, axis)
    assert said["answer"] == EXPECTED[axis]
    # Its own plugin, and no other axis's: a group is loaded when it is asked for.
    assert said["loaded"] == [f"{PACKAGE}.{axis}"]


def test_the_template_declares_a_module_for_each_axis_it_ships() -> None:
    declared = _entry_points()
    groups = {entry.group: axis for axis, entry in _plugins.AXES.items()}
    assert set(declared) <= set(groups), "the template names a group OASR does not read"
    assert {groups[group] for group in declared} == set(ASKS)
    for entries in declared.values():
        for module in entries.values():
            package, _, name = module.partition(".")
            assert package == PACKAGE and (TEMPLATE / PACKAGE / f"{name}.py").is_file(), module


def test_a_plugin_that_does_not_import_costs_only_itself(installed: Path) -> None:
    said = _ask(installed, "tokenizer")
    assert said["answer"] == EXPECTED["tokenizer"]
    assert "could not load plugin 'broken'" in said["stderr"], said["stderr"]
    assert "this plugin does not import" in said["stderr"]


def test_without_a_plugin_an_unknown_name_is_still_refused_by_name() -> None:
    from oasr.features import FeatureSpec

    with pytest.raises(ValueError, match="'demo_raw' has no FeatureConfig mapping"):
        FeatureSpec(kind="demo_raw").to_feature_config()


@pytest.mark.parametrize("axis", sorted(_plugins.AXES))
def test_the_table_names_a_real_registration_call(axis: str) -> None:
    """The documentation is generated from the table: a stale path there is a dead end."""
    module, _, name = _plugins.AXES[axis].register.rpartition(".")
    assert callable(getattr(importlib.import_module(module), name))


def test_every_group_is_read_by_a_registry() -> None:
    """A group in the table that no registry loads is a promise nobody keeps."""
    sources = "\n".join(path.read_text() for path in (REPO_ROOT / "oasr").rglob("*.py"))
    for axis, entry in _plugins.AXES.items():
        loads = f'_plugins.load(_plugins.AXES["{axis}"].group)' in sources
        own = f'_ENTRY_POINT_GROUP = "{entry.group}"' in sources
        assert loads or own, f"no registry reads the {entry.group!r} group"
    assert len({entry.group for entry in _plugins.AXES.values()}) == len(_plugins.AXES)
