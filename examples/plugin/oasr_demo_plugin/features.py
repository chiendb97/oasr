# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""A feature frontend: here, the waveform itself, one "feature" per sample.

`config_from_spec` is the step from a checkpoint's `FeatureSpec(kind="demo_raw")`
to the `FeatureConfig` the extractor runs under.  Without it the kind is legal
in a config written by hand and unknown to a checkpoint.
"""

from typing import Tuple

import torch

from oasr.features import ExtractorSpec, FeatureConfig, FeatureSpec, register_extractor


def raw(
    waveforms: torch.Tensor, lengths: torch.Tensor, config: FeatureConfig
) -> Tuple[torch.Tensor, torch.Tensor]:
    """`(B, T)` samples to `(B, T, 1)` features; every sample is a frame."""
    return waveforms.unsqueeze(-1), lengths


def config_from_spec(spec: FeatureSpec) -> FeatureConfig:
    return FeatureConfig(feature_type="demo_raw", sample_rate=spec.sample_rate)


register_extractor(ExtractorSpec(kind="demo_raw", fn=raw, config_from_spec=config_from_spec))
