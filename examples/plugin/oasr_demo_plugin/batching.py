# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""A batching policy, selected by `EngineConfig(schedule_policy="demo_policy")`."""

from oasr.engine.batching import register_batching_policy
from oasr.engine.batching.policies import FcfsPolicy


@register_batching_policy("demo_policy")
class DemoPolicy(FcfsPolicy):
    """First come, first served, under another name: override what should differ."""
