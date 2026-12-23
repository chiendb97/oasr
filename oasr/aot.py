# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""AOT (ahead-of-time) kernel registration.

Provides gen_all_modules() and register_default_modules() for pre-compiling
all OASR kernels, analogous to FlashInfer's aot.py.

Since tile variants are now compiled into the same module as the default
(FlashInfer-style), gen_all_modules() already includes all variants.
"""

from typing import List


def gen_all_modules() -> List:
    """Generate JIT specs for all OASR kernel families.

    Each GEMM/Conv2D module already contains ALL tile variants compiled into
    a single ``.so``, so no separate ``gen_all_gemm_variants()`` is needed.
    Fused attention is the exception to "one module per family": its cells are
    keyed by ``(dtype, head_dim)`` because those change the shared-memory
    layouts, so :func:`oasr.jit.fmha.gen_fmha_modules` contributes one spec per
    cell -- and none at all on an architecture it does not serve.  The fused
    gated MLP is keyed the same way, by ``(dtype, activation)``.

    Returns:
        List of JitSpec objects for all kernel modules.
    """
    from oasr.jit.activation import gen_activation_module
    from oasr.jit.conv import (
        gen_conv2d_module,
        gen_conv_module,
        gen_cudnn_conv2d_module,
        gen_grouped_conv2d_module,
    )
    from oasr.jit.ctc_decoder import gen_ctc_decoder_module
    from oasr.jit.features import gen_features_module
    from oasr.jit.fft import gen_fft_module
    from oasr.jit.fmha import gen_fmha_kv8_modules, gen_fmha_modules, gen_fmha_sm90_modules
    from oasr.jit.gated_mlp import gen_gated_mlp_modules
    from oasr.jit.gemm import (
        gen_bmm_module,
        gen_gemm_log_softmax_module,
        gen_gemm_module,
        gen_group_gemm_module,
    )
    from oasr.jit.kv_quant import gen_kv_quant_module
    from oasr.jit.norm import gen_norm_module
    from oasr.jit.pooling import gen_pooling_module
    from oasr.jit.quant import gen_quant_module
    from oasr.jit.recurrent import gen_recurrent_module
    from oasr.jit.recurrent_step import gen_recurrent_step_modules
    from oasr.jit.scaled_conv import gen_scaled_conv_modules
    from oasr.jit.scaled_mm import gen_scaled_mm_fp8_modules, gen_scaled_mm_module
    from oasr.jit.slot_state import gen_slot_state_module
    from oasr.jit.softmax import gen_softmax_module
    from oasr.jit.topk import gen_topk_module
    from oasr.jit.transducer import gen_transducer_lstm_module, gen_transducer_module

    # Fused attention, the fused gated MLP and the fused recurrent step are the
    # three families whose module count depends on what shipped models *use*,
    # not on the kernel: one `.so` per (dtype, head_dim) attention cell holding
    # all 12 feature variants, one per (dtype, activation) MLP cell holding all
    # six tiles in both bias modes, and one per (dtype, kind) recurrent cell
    # holding all eight tiles.  All three return an empty list on an
    # architecture their C++ lane is not compiled for, which is why they extend
    # rather than append.
    modules = [
        gen_activation_module(),
        gen_norm_module(),
        gen_pooling_module(),
        gen_slot_state_module(),
        gen_recurrent_module(),
        gen_conv_module(),
        gen_conv2d_module(),
        gen_cudnn_conv2d_module(),
        gen_grouped_conv2d_module(),
        gen_gemm_module(),
        gen_bmm_module(),
        gen_group_gemm_module(),
        gen_gemm_log_softmax_module(),
        gen_quant_module(),
        gen_kv_quant_module(),
        gen_scaled_mm_module(),
        gen_ctc_decoder_module(),
        gen_softmax_module(),
        gen_topk_module(),
        gen_fft_module(),
        gen_features_module(),
        gen_transducer_module(),
        gen_transducer_lstm_module(),
    ]
    modules += gen_scaled_mm_fp8_modules()
    modules += gen_scaled_conv_modules()
    modules += gen_fmha_modules()
    modules += gen_fmha_kv8_modules()
    modules += gen_fmha_sm90_modules()
    modules += gen_gated_mlp_modules()
    modules += gen_recurrent_step_modules()
    return modules


def register_default_modules() -> int:
    """Pre-compile and load all default kernel modules.

    Returns:
        Number of modules compiled.
    """
    specs = gen_all_modules()
    for spec in specs:
        spec.build_and_load()
    return len(specs)
