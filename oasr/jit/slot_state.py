# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""JIT generator for the slot-state gather / scatter."""

from . import env
from .core import JitSpec, gen_jit_spec


def gen_slot_state_module() -> JitSpec:
    """Generate the slot-state JIT module (batched gather + scatter of streaming state)."""
    return gen_jit_spec(
        "slot_state",
        [
            env.OASR_CSRC_DIR / "slot_state.cu",
            env.OASR_CSRC_DIR / "slot_state_jit_binding.cu",
        ],
    )
