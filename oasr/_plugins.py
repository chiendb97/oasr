# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Out-of-tree variants: one entry-point group per extension axis.

Every axis is a registry: a variant is a subclass (or a spec) registered under
a name and selected by configuration.  A package outside this repository adds
one by naming, in the axis's entry-point group, a module whose import makes the
registration::

    [project.entry-points."oasr.decode"]
    my_family = "my_package.decode"

:data:`AXES` is the list of groups.  A group is loaded the first time its
registry is asked for a name, never at ``import oasr``, and once per process.
A plugin that fails to import is warned about and skipped: it costs its own
variant, not the built-in ones.

Plain standard library: the registries import this module, never the reverse.
"""

from __future__ import annotations

import logging
import threading
from typing import Dict, NamedTuple, Set

logger = logging.getLogger(__name__)


class Axis(NamedTuple):
    """One extension axis as a plugin author meets it."""

    #: The entry-point group a plugin names its module in.
    group: str
    #: What the module calls when it is imported (a dotted path).
    register: str
    #: What then selects the variant.
    selected_by: str


#: Axis -> its group.  The checkpoint-format axis has no group of its own: a
#: converter is registered with the architecture it converts to
#: (``register_model(..., converter=...)``), so it arrives through ``model``.
AXES: Dict[str, Axis] = {
    "model": Axis(
        "oasr.models",
        "oasr.models.register_model",
        "the checkpoint's format, or `architecture=`",
    ),
    "decode": Axis(
        "oasr.decode",
        "oasr.engine.decode.register_decode_strategy",
        "`EngineConfig.decode_method`",
    ),
    "streaming": Axis(
        "oasr.streaming",
        "oasr.engine.streaming_backend.register_streaming_backend",
        "the encoder's `streaming_kind`",
    ),
    "batching": Axis(
        "oasr.batching",
        "oasr.engine.batching.register_batching_policy",
        "`EngineConfig.schedule_policy`",
    ),
    "tokenizer": Axis(
        "oasr.tokenizers",
        "oasr.tokenizers.register_tokenizer",
        "the checkpoint's `TokenizerSpec.kind`",
    ),
    "features": Axis(
        "oasr.features",
        "oasr.features.register_extractor",
        "the checkpoint's `FeatureSpec.kind` / `FeatureConfig.feature_type`",
    ),
    "vad": Axis(
        "oasr.vad",
        "oasr.vad.register_vad",
        "`VadConfig.backend`",
    ),
    "quantization": Axis(
        "oasr.quantization",
        "oasr.quantization.methods.register_quant_method",
        "the checkpoint's `QuantizationSpec`, or `EngineConfig.quantization`",
    ),
}

_loaded: Set[str] = set()
_lock = threading.RLock()


def load(group: str) -> None:
    """Import every module advertised in *group*, once per process.

    Called by a registry before it answers, so a plugin's registration is in
    place by the first lookup.  The group is marked loaded before its modules
    are imported: a plugin that asks the same registry for a name while it
    registers does not start the load again.
    """
    if group in _loaded:
        return
    with _lock:
        if group in _loaded:
            return
        _loaded.add(group)
        from importlib import metadata

        for entry in metadata.entry_points(group=group):
            try:
                entry.load()
            except Exception as exc:  # noqa: BLE001 - a bad plugin must not be fatal
                logger.warning(
                    "could not load plugin %r from entry-point group %r (%s): %s",
                    entry.name,
                    group,
                    entry.value,
                    exc,
                )


def reference() -> str:
    """The axes as a Markdown table, for the documentation."""
    rows = [
        "| Axis | Entry-point group | The module calls | Selected by |",
        "|---|---|---|---|",
    ]
    for name, axis in AXES.items():
        rows.append(f"| {name} | `{axis.group}` | `{axis.register}` | {axis.selected_by} |")
    return "\n".join(rows)
