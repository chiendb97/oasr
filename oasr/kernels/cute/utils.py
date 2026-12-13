# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Generic CuteDSL utilities used by the OASR attention kernels.

Notes
-----
The module shape (a single ``utils.py`` holding row-reductions, fastdiv, the
``log2(e)``-folded softmax scale, etc.) is structurally modelled on
FlashAttention's ``flash_attn/cute/utils.py``. The implementations here are
OASR-native and only cover what the SM80 / SM120 forward pass actually uses.
"""

# PEP 563 (deferred annotations) breaks CuteDSL Constexpr detection;
# do not enable.


import cutlass
import cutlass.cute as cute

LOG2_E = 1.4426950408889634074


def compute_softmax_scale_log2(softmax_scale: cutlass.Float32) -> cutlass.Float32:
    """Pre-multiply ``softmax_scale`` by ``log2(e)``.

    Used so the online softmax can call ``exp2`` (a faster intrinsic on
    Ampere) instead of ``exp``: ``exp(x * scale) == exp2(x * scale * log2(e))``.
    """
    return softmax_scale * LOG2_E


# ---------------------------------------------------------------------------
# Warp-shuffle row reductions
# ---------------------------------------------------------------------------
# m16n8k16 lays out the accumulator so each row of the MMA-C tile is owned by
# a 4-thread quad (tid % 4 in {0,1,2,3} share the same row). The row-max /
# row-sum reductions therefore need a 2-step bfly shuffle (offsets 2 and 1).


def _quad_reduce(val, op):
    val = op(val, cute.arch.shuffle_sync_bfly(val, offset=2, mask=-1, mask_and_clamp=31))
    val = op(val, cute.arch.shuffle_sync_bfly(val, offset=1, mask=-1, mask_and_clamp=31))
    return val


def quad_reduce_max(val):
    """Two-step bfly max across a 4-thread row quad."""
    return _quad_reduce(val, lambda x, y: cute.arch.fmax(x, y))


def quad_reduce_sum(val):
    """Two-step bfly sum across a 4-thread row quad."""
    return _quad_reduce(val, lambda x, y: x + y)


# ---------------------------------------------------------------------------
# FastDiv (host-side magic-number generation)
# ---------------------------------------------------------------------------
# Generate launch-time divisors on the host so kernels replace division and
# modulo with multiply-high and shift operations.


class FastDivmod:
    """Holds the magic numbers for an unsigned 32-bit fast divmod.

    Host-side construction:
        fd = FastDivmod.make(divisor)
        # pass fd.divisor / fd.mul_hi / fd.shift into the kernel as scalars.

    Device-side use lives inline in the kernel because cute.jit's
    constexpr machinery doesn't let us return tuples through a free function.
    """

    __slots__ = ("divisor", "mul_hi", "shift")

    def __init__(self, divisor: int, mul_hi: int, shift: int):
        self.divisor = divisor
        self.mul_hi = mul_hi
        self.shift = shift

    @staticmethod
    def make(divisor: int) -> "FastDivmod":
        if divisor <= 0:
            raise ValueError(f"FastDivmod divisor must be positive, got {divisor}")
        if divisor == 1:
            return FastDivmod(1, 1, 0)
        # Classic Hacker's Delight 10-1 magic-number algorithm restricted to
        # unsigned 32-bit divisors. The kernel evaluates
        # ``q = ((n * mul_hi) >> 32) >> shift`` and ``r = n - q * divisor``.
        nc = ((1 << 32) // divisor) * divisor - 1
        for p in range(32, 64):
            if (1 << p) > nc * (divisor - (1 << p) % divisor):
                mul_hi = (((1 << p) + divisor - (1 << p) % divisor) // divisor) & 0xFFFFFFFF
                shift = p - 32
                return FastDivmod(divisor, mul_hi, shift)
        raise RuntimeError(f"FastDivmod magic generation failed for divisor={divisor}")


# ---------------------------------------------------------------------------
# Score-mod helpers
# ---------------------------------------------------------------------------


def softcap(x: cutlass.Float32, cap: cutlass.Float32) -> cutlass.Float32:
    """Apply ``c * tanh(x / c)`` score capping."""
    return cap * cute.math.tanh(x / cap, fastmath=True)


# ---------------------------------------------------------------------------
# mn-view of an MMA accumulator
# ---------------------------------------------------------------------------
# Re-layout inner column/row pairs into direct row/column indexing for softmax.


def make_acc_mn_view(acc: cute.Tensor) -> cute.Tensor:
    """Re-layout an MMA-C accumulator into per-row indexing.

    Two accumulator shapes, told apart by the rank of the value mode:

    * ``mma.sync`` (m16n8k16): ``((2, 2), MMA_M, MMA_N)`` -- a column pair and
      a row pair (8 rows apart) per atom.  Output ``((2, MMA_M), (2, MMA_N))``.
    * ``wgmma`` (m64nNk16, one warpgroup): ``((2, 2, N / 8), MMA_M, MMA_N)`` --
      the same column pair and row pair, repeated across the atom's ``N / 8``
      column groups.  Output ``((2, MMA_M), (2, N / 8, MMA_N))``.

    Either way a row is owned by one 4-thread quad, which is what the row
    reductions (:func:`quad_reduce_max` / :func:`quad_reduce_sum`) assume.
    """
    acc_layout = cute.make_layout(acc.layout.shape)
    if cutlass.const_expr(cute.rank(acc_layout.shape[0]) == 3):
        mn_layout = cute.make_layout(
            (
                (acc_layout.shape[0][1], acc_layout.shape[1]),
                (acc_layout.shape[0][0], acc_layout.shape[0][2], acc_layout.shape[2]),
            ),
            stride=(
                (acc_layout.stride[0][1], acc_layout.stride[1]),
                (acc_layout.stride[0][0], acc_layout.stride[0][2], acc_layout.stride[2]),
            ),
        )
        mn_layout = cute.composition(acc.layout, mn_layout)
        return cute.make_tensor(acc.iterator, mn_layout)
    mn_layout = cute.make_layout(
        (
            (acc_layout.shape[0][1], acc_layout.shape[1]),
            (acc_layout.shape[0][0], acc_layout.shape[2]),
        ),
        stride=(
            (acc_layout.stride[0][1], acc_layout.stride[1]),
            (acc_layout.stride[0][0], acc_layout.stride[2]),
        ),
    )
    mn_layout = cute.composition(acc.layout, mn_layout)
    return cute.make_tensor(acc.iterator, mn_layout)


# ---------------------------------------------------------------------------
# Public re-exports
# ---------------------------------------------------------------------------

__all__ = [
    "LOG2_E",
    "compute_softmax_scale_log2",
    "quad_reduce_max",
    "quad_reduce_sum",
    "FastDivmod",
    "softcap",
    "make_acc_mn_view",
]
