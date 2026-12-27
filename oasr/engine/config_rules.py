# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""What each :class:`~oasr.engine.config.EngineConfig` field may hold.

A config reaches the engine from three places: Python, a JSON file, and the
server's flags.  Until it is checked here, a wrong value is found wherever it
is first used -- after the weights have loaded, or on the first request -- and
some are never found: ``use_cuda_graphs="no"`` is a non-empty string, so it
turned the graphs *on*.  :func:`validate` runs from ``__post_init__``, so a
config that constructs is one every field of which has the type and the range
the engine reads it with.

:data:`RULES` has one entry per field, and
``tests/engine/test_config_rules.py`` fails on a field without one: a new knob
states what it accepts in the commit that adds it.  Every entry gives the type.
A range is given here unless ``__post_init__`` already checks it, with a
message that says why the bound is there (``0 disables``, ``below 1 no batch of
two qualifies``): those stay where they are, as do the checks that relate two
fields to each other.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

import torch

#: The dtypes the engine serves in.
DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@dataclass(frozen=True)
class Rule:
    """The type a field holds and, for a number, its range."""

    #: ``bool`` | ``int`` | ``float`` | ``str`` | ``int_list`` | ``mapping`` |
    #: ``dtype`` | ``device`` | ``any``
    kind: str
    #: ``None`` is allowed (and means "decide for me" wherever it is).
    optional: bool = False
    #: Inclusive bounds, unless ``low_open``.
    low: Optional[float] = None
    high: Optional[float] = None
    low_open: bool = False
    #: The only strings allowed.
    choices: Optional[Tuple[str, ...]] = None
    #: A string may not be empty.
    nonempty: bool = False

    def describe(self) -> str:
        """What the rule allows, for an error message."""
        what = {
            "bool": "True or False",
            "int": "an integer",
            "float": "a number",
            "str": "a string",
            "int_list": "a list of integers",
            "mapping": "a mapping",
            "dtype": "one of " + ", ".join(str(d).replace("torch.", "") for d in DTYPES),
            "device": "a device string such as 'cuda' or 'cuda:1'",
            "any": "anything",
        }[self.kind]
        if self.choices:
            what = "one of " + ", ".join(repr(c) for c in self.choices)
        if self.nonempty:
            what = "a non-empty string"
        bounds = []
        if self.low is not None:
            bounds.append(f"{'>' if self.low_open else '>='} {self.low:g}")
        if self.high is not None:
            bounds.append(f"<= {self.high:g}")
        if bounds:
            each = " each" if self.kind == "int_list" else ""
            what += f"{each} {' and '.join(bounds)}"
        return what + (", or None" if self.optional else "")


def _is_int(value: Any) -> bool:
    # A bool is an int to Python and a mistake here: `max_batch_size=True` is 1.
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _in_range(rule: Rule, value: float) -> bool:
    if not math.isfinite(value):
        return False
    if rule.low is not None and (value <= rule.low if rule.low_open else value < rule.low):
        return False
    return rule.high is None or value <= rule.high


def problem(rule: Rule, value: Any) -> Optional[Tuple[type, str]]:
    """Why *value* breaks *rule*: the exception to raise and "got ...", or ``None``."""
    if value is None:
        return None if rule.optional else (TypeError, "got None")
    wrong_type = (TypeError, f"got {type(value).__name__} {value!r}")
    wrong_value = (ValueError, f"got {value!r}")
    if rule.kind == "any":
        return None
    if rule.kind == "bool":
        return None if isinstance(value, bool) else wrong_type
    if rule.kind == "int":
        if not _is_int(value):
            return wrong_type
        return None if _in_range(rule, value) else wrong_value
    if rule.kind == "float":
        if not _is_number(value):
            return wrong_type
        return None if _in_range(rule, float(value)) else wrong_value
    if rule.kind == "str":
        if not isinstance(value, str):
            return wrong_type
        if rule.choices is not None and value not in rule.choices:
            return wrong_value
        return wrong_value if rule.nonempty and not value.strip() else None
    if rule.kind == "int_list":
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
            return wrong_type
        if not all(_is_int(item) for item in value):
            return wrong_type
        return None if all(_in_range(rule, item) for item in value) else wrong_value
    if rule.kind == "mapping":
        return None if isinstance(value, Mapping) else wrong_type
    if rule.kind == "dtype":
        if not isinstance(value, torch.dtype):
            return wrong_type
        return None if value in DTYPES else wrong_value
    if rule.kind == "device":
        if isinstance(value, torch.device):
            return None
        if not isinstance(value, str):
            return wrong_type
        return None if value.strip() else wrong_value
    raise AssertionError(f"unknown rule kind {rule.kind!r}")


def _switch() -> Rule:
    return Rule("bool")


def _count(low: int = 1, optional: bool = False) -> Rule:
    return Rule("int", low=low, optional=optional)


def _amount(low: float = 0.0, optional: bool = False, low_open: bool = False) -> Rule:
    return Rule("float", low=low, optional=optional, low_open=low_open)


def _widths() -> Rule:
    return Rule("int_list", low=1, optional=True)


def _text(optional: bool = True) -> Rule:
    return Rule("str", optional=optional)


#: Field -> what it may hold.  In the order ``EngineConfig`` declares them.
RULES: Mapping[str, Rule] = {
    # -- what to load, and where ------------------------------------------------
    "ckpt_dir": _text(optional=False),
    "checkpoint_name": Rule("str", nonempty=True),
    "architecture": _text(),
    "device": Rule("device"),
    "dtype": Rule("dtype"),
    "service_mode": Rule("str"),
    # -- the step loop ----------------------------------------------------------
    "overlap_admit": _switch(),
    "streaming_feature_lookahead": _switch(),
    "offline_collate_prefetch": _switch(),
    "offline_decode_overlap": _switch(),
    "gc_freeze": _switch(),
    # -- streaming geometry ------------------------------------------------------
    "chunk_size": _count(),
    # -1: unlimited history.
    "num_left_chunks": _count(low=-1),
    "finalize_silence_pad": _switch(),
    # -- batching ----------------------------------------------------------------
    "max_batch_size": _count(),
    "preferred_batch_size": Rule("int_list", optional=True),
    # 0: off.
    "length_bucket_ratio": _amount(),
    "max_offline_pad_ratio": _amount(),
    "max_offline_pad_ratio_backlogged": Rule("float", optional=True),
    "offline_backlog_requests": Rule("int"),
    "offline_backlog_pad_free_frames": Rule("int", optional=True),
    "max_batch_frames": Rule("int", optional=True),
    "max_wait_time": _amount(),
    "schedule_policy": Rule("str", nonempty=True),
    "length_window_factor": _count(),
    "streaming_cohort_admit": _switch(),
    "enable_sequence_packing": _switch(),
    "max_packed_frames": _count(),
    # -- memory ------------------------------------------------------------------
    "max_num_blocks": Rule("int", optional=True),
    "block_size_frames": _count(),
    "max_blocks_per_seq": _count(),
    "gpu_memory_utilization": Rule("float"),
    "cuda_expandable_segments": _switch(),
    "torch_num_threads": Rule("int", optional=True),
    # -- kernels and graphs --------------------------------------------------------
    "precompile_attention": _switch(),
    "precompile_attention_budget_s": _amount(),
    "use_cuda_graphs": _switch(),
    "use_feature_cuda_graphs": _switch(),
    "use_ctc_cuda_graphs": _switch(),
    "use_transducer_cuda_graphs": _switch(),
    "feature_graph_batch_buckets": _widths(),
    "streaming_graph_cache_growth": Rule("float"),
    "streaming_graph_batch_ladder": Rule("int_list", optional=True),
    "streaming_graph_pad_batch": Rule("bool", optional=True),
    "streaming_graph_max_shapes": Rule("int"),
    "use_offline_cuda_graphs": _switch(),
    "offline_graph_batch_buckets": Rule("int_list", optional=True),
    "offline_graph_frame_granularity": Rule("int"),
    "offline_graph_max_frames": Rule("int"),
    "offline_graph_max_captures": Rule("int"),
    "offline_graph_capture_after": Rule("int"),
    "offline_graph_evict": _switch(),
    "offline_graph_defer_when_backlogged": _switch(),
    "offline_graph_prewarm_batches": Rule("int_list", optional=True),
    "offline_graph_prewarm_seconds": _amount(),
    "offline_graph_capture": Rule("str"),
    "offline_graph_frame_buckets": Rule("int_list", optional=True),
    "offline_graph_max_padded_frames": Rule("int", optional=True),
    # -- front-end and detection: objects with checks of their own -----------------
    "feature_config": Rule("any", optional=True),
    "vad": Rule("any", optional=True),
    # -- decoding ------------------------------------------------------------------
    "decoder_type": Rule("str"),
    "ctc_decoder_config": Rule("any", optional=True),
    "wfst_decoder_config": Rule("any", optional=True),
    "fst_path": _text(),
    "decode_method": _text(),
    # None is read as "none set".
    "decode_options": Rule("mapping", optional=True),
    # A weight on a score: any finite number, a negative one included.
    "rescoring_ctc_weight": Rule("float"),
    "rescoring_reverse_weight": Rule("float", optional=True),
    "transducer_max_sym_per_frame": Rule("int"),
    "decode_steps_per_tick": Rule("int"),
    "max_decode_slots": Rule("int", optional=True),
    # 0: no budget, which disables the bound.
    "decode_kv_budget_gib": Rule("float", optional=True),
    "recycle_streaming_history": _switch(),
    "long_form": Rule("bool", optional=True),
    "long_form_overlap_seconds": Rule("float", optional=True),
    # 0: no deadline.
    "max_tick_ms": Rule("float"),
    "decode_admit_window_ms": Rule("float"),
    "max_new_tokens": Rule("int"),
    "llm_prompt": _text(),
    # 0 or less: no partial results.
    "partial_decode_interval": Rule("int"),
    "overlap_partial_readback": _switch(),
    "sentencepiece_model": _text(),
    "unit_table": _text(),
    # -- audio in ------------------------------------------------------------------
    "audio_scale": _amount(low_open=True),
    "max_pinned_audio_seconds": _amount(),
    "max_pinned_audio_total_seconds": _amount(),
    # -- objects with checks of their own -------------------------------------------
    "tuning": Rule("any", optional=True),
    "quantization": Rule("any", optional=True),
}


def coerce_dtype(value: Any) -> Any:
    """A dtype named as the server's ``--dtype`` names it becomes the dtype.

    ``"bfloat16"`` and ``"torch.bfloat16"`` are what a JSON file or a flag can
    say; anything else is returned as it is, for :func:`validate` to refuse.
    """
    if isinstance(value, str):
        name = value.strip().lower().replace("torch.", "")
        named = {str(d).replace("torch.", ""): d for d in DTYPES}
        return named.get(name, value)
    return value


def validate(config: Any) -> None:
    """Raise for the first field of *config* that breaks its rule.

    ``TypeError`` for a value of the wrong type, ``ValueError`` for one out of
    range; either names the field, what it accepts and what it was given.
    """
    for name, rule in RULES.items():
        found = problem(rule, getattr(config, name))
        if found is not None:
            error, got = found
            raise error(f"EngineConfig.{name} must be {rule.describe()}; {got}")
