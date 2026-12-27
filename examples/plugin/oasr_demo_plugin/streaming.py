# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""A streaming runtime, selected by an encoder whose `streaming_kind` names it."""

from oasr.engine.streaming_backend import StreamingEncoderBackend, register_streaming_backend


@register_streaming_backend("demo_kind")
class DemoBackend(StreamingEncoderBackend):
    """Replace with the runtime: what state a stream holds and how a step runs."""
