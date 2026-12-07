# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Torch/cuBLAS GEMM runners — a backend candidate and a production dispatch target.

These mirror the OASR CUTLASS GEMM launcher contract exactly so they can be used
interchangeably by the autotuner (as a ``Tactic("torch")`` candidate) and by the
shape-aware production selector in :mod:`oasr.functionals.gemm`:

  * output tensor first, written **in place** (no new allocations — CUDA-graph safe);
  * ``B`` is the ``[N, K]`` weight (transB), so ``D = A @ Bᵀ`` (== ``F.linear``);
  * bias ``C`` is an optional ``[N]`` vector broadcast over rows;
  * ``split_k_slices`` is accepted for signature parity and ignored (cuBLAS picks
    its own internal split);
  * **outside autograd**, as a launcher is: it writes ``out`` through TVM-FFI,
    which autograd never sees, so a layer with trainable parameters called with
    grad enabled gets values and no graph.  ``out=`` on an op autograd does see
    is refused when an input requires grad ("functions with out=... arguments
    don't support automatic differentiation"), so without the ``no_grad`` below
    the same layer call raised on exactly the shapes a tuning table routes to
    ``"torch"``.  The check is inline, not a decorator: under the engine's
    inference mode it costs one ``is_grad_enabled`` call and no extra frame.

Activation IDs match :mod:`oasr.functionals.activation`: RELU=0, tanh-GELU=1, SWISH=2
(SiLU), exact-erf GELU=4.

Kept deliberately free of any ``oasr.tune`` import so the production GEMM path can
import it without pulling in the autotuner.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def torch_gemm(out, A, B, C=None, split_k_slices: int = 1) -> None:
    """``out[M,N] = A[M,K] @ B[N,K]ᵀ (+ C[N])`` — written in place into ``out``.

    With a bias, ``torch.addmm`` fuses ``C + A@Bᵀ`` into a single cuBLAS GEMM
    (the bias ``[N]`` broadcasts over rows) instead of a separate matmul + add —
    one fewer kernel launch, and CUDA-graph safe.
    """
    if torch.is_grad_enabled():  # outside autograd, as a launcher is (module doc)
        with torch.no_grad():
            torch_gemm(out, A, B, C, split_k_slices)
        return
    if C is None:
        torch.matmul(A, B.t(), out=out)
    else:
        torch.addmm(C, A, B.t(), out=out)


def torch_gemm_activation(out, A, B, C, activation_type: int, split_k_slices: int = 1) -> None:
    """``out = act(A @ Bᵀ + C)`` — written in place into ``out`` (bias fused via addmm)."""
    if torch.is_grad_enabled():  # outside autograd, as a launcher is (module doc)
        with torch.no_grad():
            torch_gemm_activation(out, A, B, C, activation_type, split_k_slices)
        return
    if C is None:
        torch.matmul(A, B.t(), out=out)
    else:
        torch.addmm(C, A, B.t(), out=out)
    if activation_type == 0:  # RELU
        torch.relu_(out)
    elif activation_type == 1:  # GELU tanh approximation
        out.copy_(F.gelu(out, approximate="tanh"))
    elif activation_type == 2:  # SWISH / SiLU (matches LinearCombinationSilu)
        F.silu(out, inplace=True)
    elif activation_type == 4:  # exact-erf GELU
        out.copy_(F.gelu(out))
    else:
        raise ValueError(f"Unsupported activation_type: {activation_type}")


def torch_bmm(out, A, B) -> None:
    """``out[b,M,N] = A[b,M,K] @ B[b,N,K]ᵀ`` — written in place into ``out``."""
    if torch.is_grad_enabled():  # outside autograd, as a launcher is (module doc)
        with torch.no_grad():
            torch_bmm(out, A, B)
        return
    torch.bmm(A, B.transpose(-1, -2), out=out)


def torch_gemm_log_softmax(out, A, B, C=None, split_k_slices: int = 1) -> None:
    """``out = log_softmax(A @ Bᵀ (+ C), dim=-1)`` — written in place into ``out``.

    The all-torch counterpart of the fused CUTLASS ``gemm_log_softmax`` (the
    CTC head).  ``torch.log_softmax`` supports ``out is input`` (element-wise
    final pass), so no intermediate buffer is allocated.
    """
    if torch.is_grad_enabled():  # outside autograd, as a launcher is (module doc)
        with torch.no_grad():
            torch_gemm_log_softmax(out, A, B, C, split_k_slices)
        return
    if C is None:
        torch.matmul(A, B.t(), out=out)
    else:
        torch.addmm(C, A, B.t(), out=out)
    torch.log_softmax(out, dim=-1, out=out)
