"""The stable Python API is the one on record, and leaves only by deprecation.

``oasr/_api.py`` names the stable tier; ``ci/public-api.json`` is that tier as
data.  ``oasr.__all__`` was 142 names, 87 of them kernels, with ``ASREngine``
absent: nothing said which of them a user could build on.  Without a record, a
renamed parameter or a dropped config field is found by whoever upgrades.
"""

from __future__ import annotations

import copy
import json
import warnings

import pytest
from helpers import REPO_ROOT

import oasr
from oasr import _api

RECORD = REPO_ROOT / "ci" / "public-api.json"


@pytest.fixture(scope="module")
def recorded() -> dict:
    return json.loads(RECORD.read_text())["names"]


@pytest.fixture(scope="module")
def current() -> dict:
    return _api.surface()


class TestTheRecord:
    def test_the_code_has_the_api_on_record(self, recorded: dict, current: dict) -> None:
        breaks, additions = _api.compare(recorded, current)
        assert not _api.unexcused(breaks, oasr.__version__), "a stable name was broken"
        assert not (
            breaks or additions
        ), "the stable API changed: `python scripts/public_api.py --update` records it" + "".join(
            f"\n  {mark} {path}"
            for mark, paths in (("-", breaks), ("+", additions))
            for path in paths
        )

    def test_the_deprecations_are_sound(self) -> None:
        assert _api.check_deprecations(oasr.__version__) == []

    def test_the_engine_is_importable_from_the_top(self) -> None:
        from oasr.engine import ASREngine, DecodingOptions, EngineConfig, RequestOutput

        assert oasr.ASREngine is ASREngine
        assert oasr.EngineConfig is EngineConfig
        assert oasr.DecodingOptions is DecodingOptions
        assert oasr.RequestOutput is RequestOutput
        for name in _api.STABLE["oasr"]:
            assert name in oasr.__all__, name
            assert name in dir(oasr), name

    def test_every_promised_member_exists(self) -> None:
        for path in _api.STABLE_MEMBERS:
            module, _, name = path.rpartition(".")
            assert name in _api.STABLE[module], f"{path} lists members of a name that is not stable"


class TestWhatCountsAsABreak:
    """``compare`` on a copy of the record with one thing changed."""

    def breaks(self, recorded: dict, edit) -> list:
        changed = copy.deepcopy(recorded)
        edit(changed)
        return _api.compare(recorded, changed)[0]

    def additions(self, recorded: dict, edit) -> list:
        changed = copy.deepcopy(recorded)
        edit(changed)
        return _api.compare(recorded, changed)

    def test_a_name_a_member_or_a_field_that_is_gone(self, recorded: dict) -> None:
        assert self.breaks(recorded, lambda r: r.pop("oasr.from_pretrained")) == [
            "oasr.from_pretrained"
        ]
        assert self.breaks(recorded, lambda r: r["oasr.ASREngine"]["members"].pop("step")) == [
            "oasr.ASREngine.step"
        ]
        assert self.breaks(
            recorded, lambda r: r["oasr.EngineConfig"]["fields"].remove("dtype?")
        ) == ["oasr.EngineConfig.dtype"]

    def test_a_parameter_that_is_gone_moved_or_newly_required(self, recorded: dict) -> None:
        feed = recorded["oasr.ASREngine"]["members"]["feed_chunk"]
        assert feed == ["request_id", "chunk", "is_last?"], "the cases below assume this shape"

        def to(params):
            return lambda r: r["oasr.ASREngine"]["members"].__setitem__("feed_chunk", params)

        path = "oasr.ASREngine.feed_chunk"
        assert self.breaks(recorded, to(["request_id", "chunk"])) == [f"{path}(is_last)"]
        assert self.breaks(recorded, to(["chunk", "request_id", "is_last?"])) == [
            f"{path}(request_id)",
            f"{path}(chunk)",
        ]
        assert self.breaks(recorded, to(["request_id", "chunk", "is_last"])) == [f"{path}(is_last)"]
        assert self.breaks(recorded, to(["request_id", "chunk", "is_last?", "mode"])) == [
            f"{path}(mode)"
        ]
        # Keyword-only is a move for anyone who passed it by position.
        assert self.breaks(recorded, to(["request_id", "chunk", "kw:is_last?"])) == [
            f"{path}(is_last)"
        ]

    def test_what_breaks_nobody_is_an_addition(self, recorded: dict) -> None:
        def grow(r):
            r["oasr.ASREngine"]["members"]["feed_chunk"] = [
                "request_id",
                "chunk",
                "is_last?",
                "kw:tag?",
            ]
            r["oasr.ASREngine"]["members"]["drain"] = []
            r["oasr.EngineConfig"]["fields"].append("new_knob?")
            r["oasr.Thing"] = {"kind": "function", "parameters": []}

        breaks, additions = self.additions(recorded, grow)
        assert breaks == []
        assert sorted(additions) == [
            "oasr.ASREngine.drain",
            "oasr.ASREngine.feed_chunk",
            "oasr.EngineConfig.new_knob",
            "oasr.Thing",
        ]

    def test_a_config_field_without_a_default_breaks_every_constructor(
        self, recorded: dict
    ) -> None:
        assert self.breaks(recorded, lambda r: r["oasr.EngineConfig"]["fields"].append("must")) == [
            "oasr.EngineConfig.must"
        ]

    def test_an_exception_that_changes_what_catches_it(self, recorded: dict) -> None:
        assert self.breaks(
            recorded, lambda r: r["oasr.EngineDeadError"]["bases"].remove("RuntimeError")
        ) == ["oasr.EngineDeadError:RuntimeError"]


class TestABreakNeedsADeprecationWhoseTimeHasCome:
    def test_an_undeprecated_break_is_refused_at_any_version(self) -> None:
        (problem,) = _api.unexcused(["oasr.ASREngine.step"], "9.0.0")
        assert "never deprecated" in problem

    def test_a_deprecated_name_may_go_once_its_release_has_come(self) -> None:
        entry = _api.deprecation("oasr.EngineConfig.long_form_overlap_seconds")
        assert _api.unexcused([entry.name], entry.removal) == []
        (problem,) = _api.unexcused([entry.name], entry.since)
        assert entry.removal in problem and entry.since in problem

    def test_a_deprecation_covers_the_parts_of_what_it_names(self, monkeypatch) -> None:
        monkeypatch.setattr(
            _api,
            "DEPRECATIONS",
            (_api.Deprecation("oasr.ASREngine.run", "0.3.0", "0.5.0", "step()"),),
        )
        assert _api.unexcused(["oasr.ASREngine.run", "oasr.ASREngine.run(x)"], "0.5.0") == []
        # ... and nothing that only starts with the same letters.
        assert len(_api.unexcused(["oasr.ASREngine.run_all"], "0.5.0")) == 1

    def test_the_waiting_period_is_two_minor_releases(self, monkeypatch) -> None:
        def problems(since: str, removal: str) -> list:
            monkeypatch.setattr(
                _api, "DEPRECATIONS", (_api.Deprecation("oasr.X", since, removal, "oasr.Y"),)
            )
            return _api.check_deprecations("0.4.0")

        assert problems("0.3.0", "0.5.0") == []
        assert "0.5.0" in problems("0.3.0", "0.4.0")[0]
        # Announced, not yet enforced: before 0.3 the next release may remove it.
        assert problems("0.1.0", "0.2.0") == []
        assert problems("0.3.0", "0.3.0") != []
        monkeypatch.setattr(
            _api, "DEPRECATIONS", (_api.Deprecation("oasr.X", "0.3.0", "0.5.0", " "),)
        )
        assert "instead" in _api.check_deprecations("0.4.0")[0]

    def test_a_deprecated_field_warns_in_the_words_of_its_record(self) -> None:
        entry = _api.deprecation("oasr.EngineConfig.long_form_overlap_seconds")
        with pytest.warns(DeprecationWarning, match="long_form_overlap_seconds") as caught:
            oasr.EngineConfig(ckpt_dir="", long_form_overlap_seconds=1.0)
        assert str(caught[0].message) == entry.message()
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            oasr.EngineConfig(ckpt_dir="")  # unset: nothing to say
        with pytest.raises(KeyError):
            _api.warn_deprecated("oasr.NeverDeprecated")
