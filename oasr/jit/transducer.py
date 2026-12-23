# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""JIT generator for the transducer decode kernels."""

from . import env
from .core import JitSpec, gen_jit_spec


def gen_transducer_module() -> JitSpec:
    """Generate the JIT spec for the stateless-predictor decode kernels."""
    return gen_jit_spec(
        "transducer",
        [
            env.OASR_CSRC_DIR / "transducer.cu",
            env.OASR_CSRC_DIR / "transducer_jit_binding.cu",
        ],
    )


def gen_transducer_lstm_module() -> JitSpec:
    """Generate the JIT spec for the fused greedy decode with an LSTM predictor.

    Its own module: a model decodes with one predictor or the other, and neither
    should compile the other's kernels.
    """
    return gen_jit_spec(
        "transducer_lstm",
        [
            env.OASR_CSRC_DIR / "transducer_lstm.cu",
            env.OASR_CSRC_DIR / "transducer_lstm_jit_binding.cu",
        ],
    )
