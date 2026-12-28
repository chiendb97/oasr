# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Portable kernel modules: several architectures in one binary.

A kernel module is built in one of two modes.

* **Pinned** -- ``OASR_TARGET_SM`` is defined and the binary holds one
  ``-gencode`` target.  The sources instantiate that architecture alone.  This is
  what the JIT builds for the device it finds, and what an ahead-of-time build
  makes once per architecture (:mod:`oasr.aot`).  Every module can be pinned.
* **Portable** -- ``OASR_TARGET_SM`` is undefined and the binary holds a target
  per architecture of the compilation context.  A launcher written against
  ``OASR_DISPATCH_SM`` (``include/oasr/common/arch_dispatch.h``) then
  instantiates every architecture it knows and chooses one from the device at
  run time, so one binary serves an A100, an H100 and an RTX 5090.

Only the launchers written for it are portable, and this module is their list:
the dispatching entry points of the GEMM family, the dense and grouped Conv2D,
the fused recurrent layers, and the WFST decoder (whose kernels name no
architecture).  Each exports **fixed** symbols (``gemm``, not ``gemm_<tile>``)
and runs the tile its header names for the architecture; the per-tile variants
the shape heuristic and the autotuner choose between are rendered per
architecture, so they are pinned by construction.

That makes a portable module a baseline, not a replacement: the engine's
layers call the pinned modules.  A portable one stands in only where the pinned
one cannot be had -- nothing precompiled or cached matches and
``OASR_DISABLE_JIT`` forbids compiling -- and every such step is logged and
counted (:mod:`oasr.jit.fallback`).  A caller that wants one binary for several
GPU generations, and is content with the default tile, asks for it by name:
:func:`load` hands it the module.

A binary runs only on the architectures it lists.  ``a``-suffixed targets
(``sm_90a``, ``sm_120a``) are not forward compatible, and a newer generation
does not run an older one's code: build for every generation the binary must
serve (``OASR_CUDA_ARCH_LIST="8.0 9.0a 12.0a"``).
"""

from __future__ import annotations

import functools
from typing import Dict, List, Optional, Tuple

from . import env
from .core import JitSpec, gen_portable_jit_spec
from .wfst_decoder import WFST_CUDA_CFLAGS, WFST_SOURCES

__all__ = [
    "PORTABLE_EXPORTS",
    "PORTABLE_SOURCES",
    "gen_portable_module",
    "gen_portable_modules",
    "load",
    "module_name",
]

#: Family -> the launcher and binding it is built from (``csrc/``).
PORTABLE_SOURCES: Dict[str, Tuple[str, ...]] = {
    "gemm": ("gemm.cu", "gemm_jit_binding.cu"),
    "group_gemm": ("group_gemm.cu", "group_gemm_jit_binding.cu"),
    "gemm_log_softmax": ("gemm_log_softmax.cu", "gemm_log_softmax_jit_binding.cu"),
    "conv2d": ("conv2d.cu", "conv2d_jit_binding.cu"),
    "recurrent": ("recurrent.cu", "recurrent_jit_binding.cu"),
    # Not a dispatching launcher: the WFST decoder has no architecture-specific
    # kernel at all, so one binary for several architectures costs it nothing.
    # It is here so a process that may not compile can decode with a graph on a
    # GPU generation no pinned provider was built for.
    "wfst_decoder": WFST_SOURCES,
}

#: Family -> the flags its sources need beyond every module's, when any.
PORTABLE_CUDA_CFLAGS: Dict[str, Tuple[str, ...]] = {"wfst_decoder": WFST_CUDA_CFLAGS}

#: Family -> the functions its module exports.  ``tests/kernels/test_aot.py``
#: holds the bindings to this, so a launcher added to one is added to the other.
PORTABLE_EXPORTS: Dict[str, Tuple[str, ...]] = {
    "gemm": ("gemm", "gemm_activation"),
    "group_gemm": ("group_gemm",),
    "gemm_log_softmax": ("gemm_log_softmax",),
    "conv2d": ("conv2d", "conv2d_activation", "grouped_conv2d", "grouped_conv2d_activation"),
    "recurrent": (
        "lstm_layer",
        "rnn_layer",
        "lstm_gemm_layer",
        "rnn_gemm_layer",
        "lstm_slot_step",
        "rnn_slot_step",
    ),
    "wfst_decoder": (
        "wfst_load_graph",
        "wfst_free_graph",
        "wfst_graph_info",
        "wfst_create_decoder",
        "wfst_free_decoder",
        "wfst_decoder_mem_stats",
        "wfst_decode_batch",
        "wfst_create_stream",
        "wfst_release_stream",
        "wfst_advance_chunk",
        "wfst_finalize_stream",
    ),
}


def module_name(family: str) -> str:
    """The portable module of *family*: ``gemm`` -> ``gemm_portable``."""
    if family not in PORTABLE_SOURCES:
        raise KeyError(
            f"{family!r} has no portable build; the families written for one are "
            f"{sorted(PORTABLE_SOURCES)}"
        )
    return f"{family}_portable"


def gen_portable_module(family: str, cuda_arch_list: Optional[str] = None) -> JitSpec:
    """The JitSpec of *family*'s portable module.

    *cuda_arch_list* names the architectures in the binary (``"8.0 9.0a"``);
    by default ``OASR_CUDA_ARCH_LIST``, else the visible devices.
    """
    name = module_name(family)
    sources = [env.OASR_CSRC_DIR / source for source in PORTABLE_SOURCES[family]]
    return gen_portable_jit_spec(
        name,
        sources,
        cuda_arch_list,
        extra_cuda_cflags=list(PORTABLE_CUDA_CFLAGS.get(family, ())),
    )


def gen_portable_modules(cuda_arch_list: Optional[str] = None) -> List[JitSpec]:
    """Every portable module's JitSpec, in :data:`PORTABLE_SOURCES` order."""
    return [gen_portable_module(family, cuda_arch_list) for family in PORTABLE_SOURCES]


@functools.cache
def load(family: str):
    """*family*'s portable module, precompiled if a provider holds it, else built here.

    The returned ``tvm_ffi.Module`` has the functions :data:`PORTABLE_EXPORTS`
    names.  The output tensor is the first argument of each, as of every
    launcher.
    """
    return gen_portable_module(family).build_and_load()
