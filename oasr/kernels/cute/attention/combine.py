# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Split-KV combine pass (CuteDSL): the CuTeDSL Hopper kernel's partials -> ``O``.

A split ``s`` of a row wrote its keys' softmax-normalized output ``O_s`` (fp32)
and their base-2 log-sum-exp ``L_s`` (:meth:`Softmax.log_sum_exp`).  The row's
output is their mixture

    O = sum_s w_s O_s / sum_s w_s,    w_s = 2 ** (L_s - max_s L_s),

and a row whose every split is empty (``L_s = -inf``) is zero.

This is the C++ lane's ``fmha_combine_kernel`` (``fmha_combine.h``) written in
CuTe DSL, operation for operation, so the same partials give the same bits on
both lanes: one warp a row, lane ``j`` reading split ``j``'s LSE; the max by
butterfly shuffle (exact in any order); the weights ``ex2.approx`` of the
difference, handed to every lane by shuffle; ``sum_w`` accumulated over
ascending ``s`` one add at a time from zero; the weighted sum over ascending
``s`` as fused multiply-adds, four splits' partials loaded before any is
accumulated; and ``1 / sum_w`` applied once at the end.  Up to 32 splits --
the lanes' rule never asks for more than 16 (``oasr.jit.fmha.MAX_SPLITS``).

The output is written through its own strides: a head-split view of a packed
projection, or the ``(B, H_kv, G, D)`` view a packed single-query step is
computed in, needs no copy.
"""

from __future__ import annotations

from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

#: Rows a CTA combines: one warp each.
_ROWS_PER_CTA = 4
_THREADS = 32 * _ROWS_PER_CTA
#: Splits whose partials are loaded before any of them is accumulated (the C++
#: pass's ``kAhead``): their load latencies overlap; the order of the adds does
#: not change.
_AHEAD = 4
#: The most splits one pass combines: one LSE a lane.
MAX_SPLITS = 32


class FmhaCombine:
    """Combine ``(S, B, H, T_q, D)`` fp32 partials and ``(S, B, H, T_q)`` LSEs into ``O``."""

    def __init__(self, *, head_dim: int, dtype: Any):
        if head_dim % 32:
            raise ValueError(f"FmhaCombine: head_dim must be a multiple of 32, got {head_dim}")
        self._head_dim = head_dim
        self._dtype = dtype

    @cute.jit
    def __call__(
        self,
        mO: cute.Tensor,
        mOPartial: cute.Tensor,
        mLsePartial: cute.Tensor,
        stream: cuda.CUstream,
    ):
        rows = mO.shape[0] * mO.shape[1] * mO.shape[2]
        grid_x = cute.ceil_div(rows, _ROWS_PER_CTA)
        self.kernel(mO, mOPartial, mLsePartial).launch(
            grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, mO: cute.Tensor, mOPartial: cute.Tensor, mLsePartial: cute.Tensor):
        cols = self._head_dim // 32
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        row = bidx * _ROWS_PER_CTA + tidx // 32

        num_splits = mLsePartial.shape[0]
        batch = mO.shape[0]
        num_heads = mO.shape[1]
        seqlen_q = mO.shape[2]
        if row < batch * num_heads * seqlen_q:
            m = row % seqlen_q
            bh = row // seqlen_q
            bidh = bh % num_heads
            bidb = bh // num_heads

            lse = cutlass.Float32(-cutlass.Float32.inf)
            if lane < num_splits:
                lse = mLsePartial[lane, bidb, bidh, m]
            lse_max = lse
            for i in cutlass.range_constexpr(5):
                other = cute.arch.shuffle_sync_bfly(lse_max, 16 >> i)
                lse_max = other if other > lse_max else lse_max
            # Lane `j`'s weight; `shuffle_sync(w, s)` hands split `s`'s to every lane.
            w = cute.math.exp2(lse - lse_max, fastmath=True)

            sum_w = cutlass.Float32(0.0)
            if lse_max != -cutlass.Float32.inf:
                for s in cutlass.range(num_splits, unroll=1):
                    sum_w = sum_w + cute.arch.shuffle_sync(w, s)
            # Every split empty: the row saw no live key, and the answer is zero.
            inv_sum = cutlass.Float32(0.0)
            if sum_w > 0.0:
                inv_sum = cute.arch.rcp_approx(sum_w)

            acc = cute.make_rmem_tensor(cols, cutlass.Float32)
            acc.fill(0.0)
            if inv_sum > 0.0:
                vals = cute.make_rmem_tensor((_AHEAD, cols), cutlass.Float32)
                for s0 in cutlass.range(0, num_splits, _AHEAD, unroll=1):
                    for j in cutlass.range_constexpr(_AHEAD):
                        for c in cutlass.range_constexpr(cols):
                            vals[j, c] = cutlass.Float32(0.0)
                            if s0 + j < num_splits:
                                vals[j, c] = mOPartial[s0 + j, bidb, bidh, m, lane + c * 32]
                    for j in cutlass.range_constexpr(_AHEAD):
                        if s0 + j < num_splits:
                            ws = cute.arch.shuffle_sync(w, s0 + j)
                            for c in cutlass.range_constexpr(cols):
                                acc[c] = cute.math.fma(ws, vals[j, c], acc[c], ftz=True)
            for c in cutlass.range_constexpr(cols):
                mO[bidb, bidh, m, lane + c * 32] = (acc[c] * inv_sum).to(self._dtype)


__all__ = ["FmhaCombine", "MAX_SPLITS"]
