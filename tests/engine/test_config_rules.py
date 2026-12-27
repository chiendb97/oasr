"""Every ``EngineConfig`` field is checked when the config is built.

46 of the 88 fields had no check.  A wrong value was found wherever the engine
first used it -- after the weights had loaded, or on the first request -- and
some were never found: ``use_cuda_graphs="no"`` is a non-empty string, so it
turned the graphs on.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

from oasr.engine import EngineConfig
from oasr.engine.config_rules import DTYPES, RULES, Rule, problem


def _fields() -> list:
    return [f.name for f in dataclasses.fields(EngineConfig) if not f.name.startswith("_")]


def _wrong_type(rule: Rule):
    """A value of a type *rule* does not take."""
    return {"str": 7, "bool": "yes", "mapping": [("a", 1)], "dtype": 16, "device": 0}.get(
        rule.kind, "7"
    )


class TestEveryFieldHasARule:
    def test_the_rules_are_the_fields(self) -> None:
        assert set(RULES) == set(_fields())

    def test_the_defaults_pass_their_own_rules(self) -> None:
        config = EngineConfig(ckpt_dir="")
        for name, rule in RULES.items():
            assert problem(rule, getattr(config, name)) is None, name

    @pytest.mark.parametrize("name", sorted(RULES))
    def test_a_value_of_the_wrong_type_is_refused_by_name(self, name: str) -> None:
        rule = RULES[name]
        if rule.kind == "any":
            return  # an object with checks of its own
        with pytest.raises(TypeError, match=rf"EngineConfig\.{name} must be "):
            EngineConfig(**{"ckpt_dir": "", name: _wrong_type(rule)})

    @pytest.mark.parametrize("name", sorted(RULES))
    def test_none_is_refused_where_it_means_nothing(self, name: str) -> None:
        rule = RULES[name]
        if rule.optional:
            assert problem(rule, None) is None
        else:
            with pytest.raises(TypeError, match=rf"EngineConfig\.{name} must be .*got None"):
                EngineConfig(**{"ckpt_dir": "", name: None})

    @pytest.mark.parametrize(
        "name", sorted(n for n, r in RULES.items() if r.low is not None and r.kind != "int_list")
    )
    def test_a_number_below_its_range_is_refused(self, name: str) -> None:
        rule = RULES[name]
        below = rule.low if rule.low_open else rule.low - 1
        value = int(below) if rule.kind == "int" else float(below)
        with pytest.raises(ValueError, match=rf"EngineConfig\.{name} must be "):
            EngineConfig(**{"ckpt_dir": "", name: value})


class TestWhatUsedToGetThrough:
    def test_a_string_is_not_a_switch(self) -> None:
        """``"no"`` and ``"false"`` are true to ``if``: the graphs came on."""
        for said in ("no", "false", "0", 0, 1):
            with pytest.raises(TypeError, match="use_cuda_graphs must be True or False"):
                EngineConfig(ckpt_dir="", use_cuda_graphs=said)

    def test_a_bool_is_not_a_count(self) -> None:
        with pytest.raises(TypeError, match="max_batch_size must be an integer"):
            EngineConfig(ckpt_dir="", max_batch_size=True)

    def test_a_number_in_quotes_is_refused(self) -> None:
        with pytest.raises(TypeError, match="max_batch_size .* got str '32'"):
            EngineConfig(ckpt_dir="", max_batch_size="32")
        with pytest.raises(TypeError, match="max_wait_time"):
            EngineConfig(ckpt_dir="", max_wait_time="0.2")

    def test_not_a_number_is_not_in_any_range(self) -> None:
        for name in ("max_wait_time", "gpu_memory_utilization", "rescoring_ctc_weight"):
            with pytest.raises(ValueError, match=name):
                EngineConfig(**{"ckpt_dir": "", name: float("nan")})
        with pytest.raises(ValueError, match="max_tick_ms"):
            EngineConfig(ckpt_dir="", max_tick_ms=float("inf"))

    def test_geometry_that_cannot_be(self) -> None:
        for name in (
            "chunk_size",
            "block_size_frames",
            "max_blocks_per_seq",
            "length_window_factor",
        ):
            with pytest.raises(ValueError, match=name):
                EngineConfig(**{"ckpt_dir": "", name: 0})
        with pytest.raises(ValueError, match="num_left_chunks"):
            EngineConfig(ckpt_dir="", num_left_chunks=-2)
        assert EngineConfig(ckpt_dir="", num_left_chunks=-1).num_left_chunks == -1
        with pytest.raises(ValueError, match="audio_scale"):
            EngineConfig(ckpt_dir="", audio_scale=0.0)

    def test_a_list_is_checked_through(self) -> None:
        with pytest.raises(ValueError, match="preferred_batch_size"):
            EngineConfig(ckpt_dir="", preferred_batch_size=[8, 0])
        with pytest.raises(TypeError, match="preferred_batch_size"):
            EngineConfig(ckpt_dir="", preferred_batch_size=[8, "16"])
        with pytest.raises(TypeError, match="preferred_batch_size"):
            EngineConfig(ckpt_dir="", preferred_batch_size="8,16")
        assert EngineConfig(ckpt_dir="", preferred_batch_size=(8, 16)).preferred_batch_size

    def test_a_name_that_is_not_a_choice(self) -> None:
        with pytest.raises(ValueError, match="offline_graph_capture must be 'lazy' or 'startup'"):
            EngineConfig(ckpt_dir="", offline_graph_capture="eager")


class TestWhatStillGetsThrough:
    def test_a_dtype_by_name(self) -> None:
        """As ``--dtype`` and a JSON file name it."""
        assert EngineConfig(ckpt_dir="", dtype="float16").dtype is torch.float16
        assert EngineConfig(ckpt_dir="", dtype="torch.bfloat16").dtype is torch.bfloat16
        for dtype in DTYPES:
            assert EngineConfig(ckpt_dir="", dtype=dtype).dtype is dtype
        with pytest.raises(TypeError, match="dtype must be one of float16, bfloat16, float32"):
            EngineConfig(ckpt_dir="", dtype="int8")
        with pytest.raises(ValueError, match="dtype"):
            EngineConfig(ckpt_dir="", dtype=torch.int8)

    def test_numbers_of_other_kinds(self) -> None:
        import numpy as np

        config = EngineConfig(
            ckpt_dir="",
            max_batch_size=np.int64(8),
            max_wait_time=np.float32(0.5),
            gpu_memory_utilization=1,
            max_tick_ms=0,
        )
        assert config.max_batch_size == 8 and config.gpu_memory_utilization == 1

    def test_a_device_object(self) -> None:
        assert EngineConfig(ckpt_dir="", device=torch.device("cuda:0")).device == torch.device(
            "cuda:0"
        )
        assert EngineConfig(ckpt_dir="", device="cuda:1").device == "cuda:1"

    def test_the_values_that_mean_off(self) -> None:
        config = EngineConfig(
            ckpt_dir="",
            max_tick_ms=0.0,
            partial_decode_interval=0,
            decode_kv_budget_gib=0,
            max_offline_pad_ratio=0.0,
            length_bucket_ratio=0.0,
        )
        assert config.partial_decode_interval == 0
