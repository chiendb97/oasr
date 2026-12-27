# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""A decode family, registered under the name `EngineConfig.decode_method` selects.

A model is decoded by a family its `capabilities` name, so a new family comes
with a model (or a subclass of one) that lists `"demo_family"`.  The methods to
implement, and what `consumes` and `options_cls` declare, are in
docs/decoding.md.
"""

from oasr.engine.decode import DecodeStrategy, register_decode_strategy


@register_decode_strategy("demo_family")
class DemoStrategy(DecodeStrategy):
    """Replace with the family's decoding."""
