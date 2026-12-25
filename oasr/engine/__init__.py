# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Offline and streaming ASR engine public API.

Requests accept waveforms; container decoding belongs at the serving or client
boundary.
"""

from .config import EngineConfig, TuningConfig
from .engine import ASREngine
from .health import EngineDeadError
from .request import DecodingOptions, Request, RequestOutput, RequestState

__all__ = [
    "EngineConfig",
    "TuningConfig",
    "ASREngine",
    "EngineDeadError",
    "DecodingOptions",
    "Request",
    "RequestOutput",
    "RequestState",
]
