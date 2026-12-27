# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""A calibration algorithm, named by a recipe `oasr quantize` runs.

The same group carries quantization methods (`register_quant_method`) and
kernel lanes (`register_lane`).
"""

from oasr.quantization.algorithms import QuantAlgorithm, register_quant_algorithm


@register_quant_algorithm("demo_algorithm")
class DemoAlgorithm(QuantAlgorithm):
    """Replace with the transformation of the model and its spec."""

    def apply(self, *args, **kwargs):
        raise NotImplementedError("the template's algorithm does nothing")
