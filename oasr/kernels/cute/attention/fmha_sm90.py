# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""SM90 fused multi-head attention forward kernel (CuteDSL).

The CuTeDSL counterpart of the C++ Hopper lane
(``include/oasr/attention/fmha_*_sm90.h``): the same warp-specialized
TMA + ``wgmma`` design, written in Python, behind the CuTeDSL lane's own
contract (:class:`~oasr.kernels.cute.attention.base.FmhaBase`).  The C++ lane is
untouched; this is a second implementation of it, selected by naming the
CuTeDSL lane on sm_90.

Design
------

* **Warp specialization.**  Warpgroup 0 is the producer: its first warp issues
  every TMA load.  Warpgroups ``1 .. W`` are consumers, each owning 64 query
  rows of the CTA's ``64 * W``-row tile -- a ``wgmma`` m64 atom is one
  warpgroup.  Registers and occupancy are the C++ kernel's: a one-warpgroup
  tile at head dim 64 runs two CTAs an SM and no ``setmaxnreg``; wider tiles
  run one, the producer dropping to 56 / 24 / 32 registers a thread and the
  consumers rising to 256 / 240 / 160 for ``W`` = 1 / 2 / 3.
* **A persistent grid.**  As many CTAs as can be resident, each walking work
  units in a static order (m-block fastest, then head, then batch).  A causal
  unit is a pair of Q tiles of equal total work, the longest with the
  shortest.  Q is loaded once per tile onto one ``mbarrier`` waited at phase
  ``work_idx % 2``; the producer loads the next tile's Q only once every
  consumer's last QK gemm of the tile has completed (the ``QueryEmpty`` named
  barrier).
* **TMA everywhere.**  Q (one 64-row box per consumer warpgroup), K and V (one
  box per K tile, or one per page in paged mode) are loaded by TMA into
  128B-swizzled shared memory, K and V through separate
  :class:`cutlass.pipeline.PipelineTmaAsync` rings.  The output goes back the
  same way: registers -> ``stmatrix`` -> the warpgroup's slab of its own
  shared-memory buffer -> TMA store, which clips the rows past ``T_q`` as the
  loads zero-filled them.
* **Operands through their strides.**  q, k, v and o are bound layout-dynamic
  and every stride but the unit one is assumed a multiple of 8 elements (16
  bytes, what a TMA descriptor encodes; :func:`_with_tma_strides`), so a
  head-split view of a packed projection is read in place.  The host checks
  that, and copies only what breaks it
  (``oasr.functionals.attention._cute_tma_operand``).
* **Split-KV, the C++ lane's.**  Compiled with ``split=True`` the kernel also
  takes ``(S, B, H, T_q, D)`` fp32 partials and an ``(S, B, H, T_q)`` LSE, and
  the split index is the fastest coordinate of each work unit's batch.  A
  split runs the ``fmhaSplitRange`` chunk of the K tiles, then stores its rows
  normalized, with the base-2 LSE ``row_max * scale_log2 + log2(row_sum)``
  (``-inf`` for an empty row); a split with no tile -- a short stream's
  trailing ones -- stores zeros and ``-inf`` without loading anything.
  :class:`~oasr.kernels.cute.attention.combine.FmhaCombine` merges them as
  ``fmha_combine.h`` does, so at one tile and one split count the two lanes'
  outputs are equal.  The count is the caller's (the C++ lane's rule, in
  ``oasr.functionals.attention._call_cute_dsl``); causal and local calls never
  split.
* **Both gemms on ``wgmma``, overlapped.**  ``S = Q K^T`` reads both operands
  from shared memory; ``O += P V`` takes ``P`` straight from registers (an RS
  ``wgmma``).  Within a warpgroup, tile ``n``'s QK gemm is in flight while the
  previous tile's PV gemm runs, and the ``O`` rescale that tile ``n``'s softmax
  calls for is deferred until that PV gemm has retired -- the same products
  summed in the same order as without the overlap.  Two or three consumer
  warpgroups take turns issuing (ping-pong named barriers), so one's softmax
  runs under another's gemms.
* **The bias from global memory, one K tile ahead.**  Each tile's bias loads go
  out into the registers the previous tile's add has just consumed, so they
  have a softmax and two gemms to land in.  It is read through its own strides
  (a broadcast or padded bias as it is), in 32-bit column pairs where every
  stride is even.
* **OASR's numerics, shared with the Ampere-class CuTeDSL kernel.**  The
  online softmax is :class:`~oasr.kernels.cute.softmax.Softmax` and the mask
  :class:`~oasr.kernels.cute.mask.AttentionMask`, the same objects
  :class:`FmhaSm80` runs, on a ``wgmma`` accumulator
  (:func:`~oasr.kernels.cute.utils.make_acc_mn_view` reads both layouts).  So:
  subtract-first ``exp2``, a carried row max that stays ``-inf`` across a
  fully masked tile (rule 10), a fully masked row that comes back exactly zero,
  top-left causal alignment, the per-stream key window
  ``[seqstart_k, seqlen_k)``, and an additive bias added as ``bias / scale`` to
  the raw score.
* **V rows past the length are zeroed.**  TMA zero-fills only past the
  *tensor's* extent, so rows in ``[seqlen_k, T_k)`` of a dense cache -- and
  every row past the length of a paged one -- arrive holding whatever the
  buffer held.  Their scores are ``-inf`` so ``P`` is zero there, but
  ``0 * NaN`` is NaN: the consumers zero those rows of the one V stage that has
  them before the PV gemm reads it, as the C++ lane's ``clear_v_tail`` does.
* **Paged KV through TMA.**  A K/V tile is ``n_block / box`` boxes of
  ``box = min(page, n_block)`` rows, each addressing its own page through the
  block table.  Lane ``j`` of the producer warp resolves box ``j`` once per K
  tile, all the table reads in flight at once, and the tile's V -- loaded a
  step later -- reuses them (:meth:`FmhaSm90._page_boxes`).  A box at or past
  the length is pointed at the box holding the last valid row instead (the
  table only has to cover the length); its rows are masked (K) or zeroed (V).

What the warp-specialized kernel does not take -- a head dim outside
:data:`FmhaSm90.HOPPER_HEAD_DIMS`, a tile outside the Hopper set, packed
varlen (:meth:`FmhaSm80.forward_varlen`), or ``OASR_FMHA_SM90=0`` -- runs the
Ampere-class CuTeDSL mainloop this class inherits, which is valid Hopper code
(``mma.sync`` + ``cp.async``).  That is the same arrangement as the C++ lane,
whose sm_90 kernel takes what TMA can address and leaves the rest to its
Ampere-class collective.  The choice is a pure function of the compile key
(rule 11), made once in :func:`oasr.jit.attention._compiled_fmha`.
"""

# PEP 563 (deferred annotations) breaks CuteDSL Constexpr detection;
# do not enable.

from typing import Any, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as cutlass_utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import cpasync, warpgroup

from ..mask import AttentionMask
from ..softmax import Softmax
from ..utils import LOG2_E, make_acc_mn_view
from .base import FmhaBase
from .fmha_sm80 import FmhaSm80

#: Rows of one consumer warpgroup's share of the Q tile: the ``wgmma`` atom's M.
_WG_ROWS = 64
#: Threads in a warpgroup.
_WG_THREADS = 128
#: Bytes the mbarriers take at the front of shared memory: the data after them
#: starts on a 1 KB boundary.
_BARRIER_BYTES = 1024
#: Columns of one 128B swizzle atom of a 16-bit row: the widest a page box can be,
#: because a K/V stage tiles its rows before its column blocks.
_SWIZZLE_COLS = 64

# Named barriers (0 is `__syncthreads`).
#: Every consumer thread, after zeroing a V stage's tail.
_BAR_V_TAIL = 1
#: The producer warp and every consumer thread: the consumers are done reading
#: Q, so the producer may load the next tile's.
_BAR_Q_EMPTY = 2
#: One per consumer warpgroup (3 .. 5): its slab of O is staged.
_BAR_EPILOGUE = 3
#: One per consumer warpgroup (6 .. 8): its turn to issue gemms (ping-pong).
_BAR_SCHEDULER = 6


def _with_tma_strides(t: cute.Tensor) -> cute.Tensor:
    """``t`` with every stride but its unit last one promised a multiple of 8
    elements -- 16 bytes of a 16-bit type, what a TMA descriptor requires."""
    return cute.make_tensor(
        t.iterator,
        cute.make_layout(
            t.shape,
            stride=(
                cute.assume(t.stride[0], divby=8),
                cute.assume(t.stride[1], divby=8),
                cute.assume(t.stride[2], divby=8),
                1,
            ),
        ),
    )


class FmhaSm90(FmhaSm80):
    """SM90 FMHA: a warp-specialized TMA + ``wgmma`` kernel, Ampere-class otherwise.

    ``m_block_size`` is ``64 * W`` for ``W`` consumer warpgroups (64, 128 or
    192 rows); ``n_block_size`` is the K tile (64 or 128).  ``num_threads`` is
    the Ampere-class mainloop's and means nothing to the Hopper kernel, whose
    thread count is ``128 * (W + 1)``.
    """

    arch = 90

    #: Head dims the warp-specialized kernel is built for (``wgmma`` K is 16 and
    #: its N a multiple of 8, but these are the ones measured and tested).
    HOPPER_HEAD_DIMS = (64, 128)
    #: Q tiles: one, two or three consumer warpgroups.
    HOPPER_M_BLOCKS = (64, 128, 192)
    #: K tiles.
    HOPPER_N_BLOCKS = (64, 128)
    #: Depth of the K ring and of the V ring (the C++ lane's routed tiles all
    #: run two).
    HOPPER_KV_STAGES = 2
    #: Page sizes must be a whole number of these rows: a page box has to start
    #: on a swizzle-atom boundary of the 128B-swizzled K/V stage.
    HOPPER_PAGE_ROWS = 16

    def __init__(
        self,
        *,
        head_dim: int,
        dtype: Any,
        num_heads: int,
        num_kv_heads: int,
        has_bias: bool = False,
        paged: bool = False,
        block_size: int = 0,
        causal: bool = False,
        window_size_left: int = -1,
        window_size_right: int = -1,
        varlen: bool = False,
        has_seqstart: bool = False,
        m_block_size: int = 64,
        n_block_size: int = 64,
        num_threads: int = 128,
        num_stages: Optional[int] = None,
        q_in_regs: bool = False,
        bias_aligned: bool = False,
        hopper: bool = False,
        num_sms: int = 0,
        split: bool = False,
    ):
        self._hopper = bool(hopper) and self.hopper_supports(
            head_dim=head_dim,
            m_block_size=m_block_size,
            n_block_size=n_block_size,
            paged=paged,
            block_size=block_size,
            varlen=varlen,
        )
        if hopper and not self._hopper:
            raise ValueError(
                f"FmhaSm90: the warp-specialized kernel cannot serve head_dim={head_dim}, "
                f"{m_block_size}x{n_block_size}, paged={paged} (block_size={block_size}), "
                f"varlen={varlen}; ask hopper_supports() first"
            )
        if split and not self._hopper:
            raise ValueError("FmhaSm90: split-KV is the warp-specialized kernel's alone")
        if split and causal:
            raise ValueError(
                "FmhaSm90: split-KV serves unmasked calls (the C++ lane renders it for no other)"
            )
        # Split-KV: each Q tile's keys cut into `num_splits` ranges, one work
        # unit each, writing fp32 partials and their LSE for `FmhaCombine`.
        self._split = bool(split)
        if not self._hopper:
            super().__init__(
                head_dim=head_dim,
                dtype=dtype,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                has_bias=has_bias,
                paged=paged,
                block_size=block_size,
                causal=causal,
                window_size_left=window_size_left,
                window_size_right=window_size_right,
                varlen=varlen,
                has_seqstart=has_seqstart,
                m_block_size=m_block_size,
                n_block_size=n_block_size,
                num_threads=num_threads,
                num_stages=num_stages,
                q_in_regs=q_in_regs,
                bias_aligned=bias_aligned,
            )
            return
        # The warp-specialized kernel shares none of the Ampere-class mainloop's
        # state (its cp.async ring, its thread count), so only the common spec.
        FmhaBase.__init__(
            self,
            head_dim=head_dim,
            dtype=dtype,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            has_bias=has_bias,
            paged=paged,
            block_size=block_size,
            causal=causal,
            window_size_left=window_size_left,
            window_size_right=window_size_right,
            varlen=varlen,
        )
        if window_size_left >= 0 or window_size_right >= 0:
            raise ValueError("FmhaSm90: the CuTeDSL lane has no sliding window")
        self._has_seqstart = has_seqstart
        self._bias_aligned = bias_aligned
        self._m_block_size = m_block_size
        self._n_block_size = n_block_size
        self._num_wg = m_block_size // _WG_ROWS
        self._kv_stages = num_stages or self.HOPPER_KV_STAGES
        self._hopper_threads = _WG_THREADS * (self._num_wg + 1)
        # Occupancy and registers, as the C++ kernel sets them
        # (`fmha_kernel_sm90.h`).  A one-warpgroup tile at head dim 64 keeps two
        # CTAs an SM -- its K walk is short, so a second CTA is what hides one's
        # prologue and epilogue -- and two CTAs share the register file, so it
        # does not rebalance (128 each, what the launch bound gives already).
        # Wider tiles run one CTA and FlashAttention-3's split: the producer
        # warpgroup keeps the floor and hands the rest to the consumers.
        self._ctas_per_sm = 2 if (self._num_wg == 1 and head_dim <= 64) else 1
        # Causal units are pairs of Q tiles of equal total work (`kernel_sm90`).
        self._paired = causal
        self._regs_producer, self._regs_consumer = {1: (56, 256), 2: (24, 240), 3: (32, 160)}[
            self._num_wg
        ]
        # Rows per TMA box of K/V: a whole tile, or a page of one.
        self._kv_box_rows = min(block_size, n_block_size) if paged else n_block_size
        # The persistent grid's width: every CTA that can be resident at once.
        # Read once per compiled kernel.  Only how full the machine runs depends
        # on it, never a value: the kernel strides by the grid it was launched
        # with.
        self._num_sms = (
            int(num_sms) or cutlass_utils.HardwareInfo().get_device_multiprocessor_count()
        )

    # ------------------------------------------------------------------------
    # Feasibility
    # ------------------------------------------------------------------------

    @classmethod
    def hopper_smem_bytes(
        cls, *, head_dim: int, m_block_size: int, n_block_size: int, kv_stages: int
    ) -> int:
        """Shared memory of the warp-specialized kernel: the mbarriers, then Q, the
        K ring, the V ring and O, each 1 KB aligned (16-bit data: every one of
        them is a whole number of KB)."""
        q = m_block_size * head_dim
        kv = 2 * kv_stages * n_block_size * head_dim
        return (2 * q + kv) * 2 + _BARRIER_BYTES

    @classmethod
    def hopper_supports(
        cls,
        *,
        head_dim: int,
        m_block_size: int,
        n_block_size: int,
        paged: bool = False,
        block_size: int = 0,
        varlen: bool = False,
        dtype: Any = None,
    ) -> bool:
        """Can the warp-specialized kernel serve this configuration?

        ``False`` is not a refusal of the configuration -- the Ampere-class
        mainloop serves what this does not (:meth:`can_implement`) -- only of
        the Hopper kernel.
        """
        if dtype is not None and dtype not in (cutlass.Float16, cutlass.BFloat16):
            return False
        if varlen or head_dim not in cls.HOPPER_HEAD_DIMS:
            return False
        if m_block_size not in cls.HOPPER_M_BLOCKS or n_block_size not in cls.HOPPER_N_BLOCKS:
            return False
        if paged:
            if block_size <= 0 or block_size % cls.HOPPER_PAGE_ROWS:
                return False
            box = min(block_size, n_block_size)
            if n_block_size % box or block_size % box:
                return False
        need = cls.hopper_smem_bytes(
            head_dim=head_dim,
            m_block_size=m_block_size,
            n_block_size=n_block_size,
            kv_stages=cls.HOPPER_KV_STAGES,
        )
        return need <= cls._smem_capacity_in_bytes()

    @classmethod
    def can_implement(
        cls,
        dtype,
        head_dim: int,
        m_block_size: int = 64,
        n_block_size: int = 64,
        num_threads: int = 128,
        num_stages: Optional[int] = None,
        has_bias: bool = False,
        paged: bool = False,
        block_size: int = 0,
        causal: bool = False,
        window_size_left: int = -1,
        window_size_right: int = -1,
        varlen: bool = False,
        bias_aligned: bool = False,
        has_seqstart: bool = False,
        hopper: Optional[bool] = None,
        **_kwargs,
    ) -> bool:
        """The Hopper kernel's feasibility, or else the Ampere-class one's.

        ``hopper=None`` asks whether *either* kernel serves the configuration;
        ``True`` / ``False`` ask about one.
        """
        if window_size_left >= 0 or window_size_right >= 0:
            hopper = False
        if hopper is not False and cls.hopper_supports(
            head_dim=head_dim,
            m_block_size=m_block_size,
            n_block_size=n_block_size,
            paged=paged,
            block_size=block_size,
            varlen=varlen,
            dtype=dtype,
        ):
            return True
        if hopper:
            return False
        return FmhaSm80.can_implement.__func__(
            cls,
            dtype,
            head_dim,
            m_block_size=m_block_size,
            n_block_size=n_block_size,
            num_threads=num_threads,
            num_stages=num_stages,
            has_bias=has_bias,
            paged=paged,
            block_size=block_size,
            causal=causal,
            window_size_left=window_size_left,
            window_size_right=window_size_right,
            varlen=varlen,
            bias_aligned=bias_aligned,
            has_seqstart=has_seqstart,
        )

    @property
    def hopper(self) -> bool:
        """Whether this instance runs the warp-specialized kernel."""
        return self._hopper

    # ------------------------------------------------------------------------
    # Host launcher
    # ------------------------------------------------------------------------

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mBias: cute.Tensor,
        mCacheSeqlens: cute.Tensor,
        mCacheSeqStarts: cute.Tensor,
        mBlockTable: cute.Tensor,
        softmax_scale: cutlass.Float32,
        stream: cuda.CUstream,
        mOPartial: cute.Tensor,
        mLsePartial: cute.Tensor,
    ):
        """The forward pass; ``mOPartial`` / ``mLsePartial`` are split-KV's
        ``(S, B, H, T_q, D)`` / ``(S, B, H, T_q)`` fp32 outputs, ``S`` the split
        count -- zero-rank placeholders for a kernel built without ``split``."""
        if cutlass.const_expr(not self._hopper):
            FmhaSm80.__call__(
                self,
                mQ,
                mK,
                mV,
                mO,
                mBias,
                mCacheSeqlens,
                mCacheSeqStarts,
                mBlockTable,
                softmax_scale,
                stream,
            )
        else:
            self._launch_sm90(
                mQ,
                mK,
                mV,
                mO,
                mBias,
                mCacheSeqlens,
                mCacheSeqStarts,
                mBlockTable,
                softmax_scale,
                stream,
                mOPartial,
                mLsePartial,
            )

    @cute.jit
    def _launch_sm90(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mBias: cute.Tensor,
        mCacheSeqlens: cute.Tensor,
        mCacheSeqStarts: cute.Tensor,
        mBlockTable: cute.Tensor,
        softmax_scale: cutlass.Float32,
        stream: cuda.CUstream,
        mOPartial: cute.Tensor,
        mLsePartial: cute.Tensor,
    ):
        if cutlass.const_expr(
            not (mQ.element_type == mK.element_type == mV.element_type == mO.element_type)
        ):
            raise TypeError("Q/K/V/O must share dtype")
        if cutlass.const_expr(
            not (mQ.element_type == cutlass.Float16 or mQ.element_type == cutlass.BFloat16)
        ):
            raise TypeError("Only fp16 and bf16 are supported")
        dtype = mQ.element_type
        self._dtype = dtype
        D = self._head_dim
        N = self._n_block_size
        W = self._num_wg
        stages = self._kv_stages
        box = self._kv_box_rows

        # ---- Q, K, V and O through their own strides ---------------------------
        # They are compiled with dynamic strides (`_compiled_fmha`), so a
        # head-split view of a packed projection is read in place rather than
        # copied; what TMA needs of them -- every stride but the contiguous last
        # a whole 16 bytes -- is promised here and checked by the caller
        # (`oasr.functionals.attention._cute_tma_operand`).
        mQ = _with_tma_strides(mQ)
        mK = _with_tma_strides(mK)
        mV = _with_tma_strides(mV)
        mO = _with_tma_strides(mO)

        # ---- TMA views: the tiled modes first ---------------------------------
        # Q / O: (B, H, T_q, D) -> (T_q, D, H, B).
        mQv = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=[2, 3, 1, 0]))
        mOv = cute.make_tensor(mO.iterator, cute.select(mO.layout, mode=[2, 3, 1, 0]))
        if cutlass.const_expr(self._paged):
            # Pool (num_blocks, block_size, H_kv, D) -> rows (num_blocks * block_size, D, H_kv):
            # a page's rows continue the previous page's (the caller checks
            # `stride[0] == block_size * stride[1]`; any other stride is free).
            rows = mK.shape[0] * mK.shape[1]
            mKv = cute.make_tensor(
                mK.iterator,
                cute.make_layout(
                    (rows, mK.shape[3], mK.shape[2]),
                    stride=(mK.stride[1], mK.stride[3], mK.stride[2]),
                ),
            )
            # V as the PV gemm's B operand: (D, rows, H_kv), D contiguous.
            mVv = cute.make_tensor(
                mV.iterator,
                cute.make_layout(
                    (mV.shape[3], mV.shape[0] * mV.shape[1], mV.shape[2]),
                    stride=(mV.stride[3], mV.stride[1], mV.stride[2]),
                ),
            )
        else:
            # (B, H_kv, T_k, D) -> (T_k, D, H_kv, B), and V as (D, T_k, H_kv, B).
            mKv = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=[2, 3, 1, 0]))
            mVv = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=[3, 2, 1, 0]))

        q_layout = cutlass.tensor_utils.LayoutEnum.from_tensor(mQv)
        k_layout = cutlass.tensor_utils.LayoutEnum.from_tensor(mKv)
        v_layout = cutlass.tensor_utils.LayoutEnum.from_tensor(mVv)

        # ---- Tiled MMAs: one warpgroup computes 64 rows -----------------------
        tiled_mma_qk = sm90_utils.make_trivial_tiled_mma(
            dtype,
            dtype,
            q_layout.sm90_mma_major_mode(),
            k_layout.sm90_mma_major_mode(),
            cutlass.Float32,
            (1, 1, 1),
            (_WG_ROWS, N),
        )
        # The same gemm again, for its accumulating k-blocks: an atom field set
        # inside a loop does not reach past it, so each is set once, up front.
        tiled_mma_qk_acc = sm90_utils.make_trivial_tiled_mma(
            dtype,
            dtype,
            q_layout.sm90_mma_major_mode(),
            k_layout.sm90_mma_major_mode(),
            cutlass.Float32,
            (1, 1, 1),
            (_WG_ROWS, N),
        )
        tiled_mma_pv = sm90_utils.make_trivial_tiled_mma(
            dtype,
            dtype,
            cute.nvgpu.OperandMajorMode.K,
            v_layout.sm90_mma_major_mode(),
            cutlass.Float32,
            (1, 1, 1),
            (_WG_ROWS, D),
            warpgroup.OperandSource.RMEM,
        )

        # ---- Shared memory layouts --------------------------------------------
        qk_tiler = (_WG_ROWS, N, D)
        pv_tiler = (_WG_ROWS, D, N)
        sQ_layout = sm90_utils.make_smem_layout_a(q_layout, qk_tiler, dtype, W)
        sK_layout = sm90_utils.make_smem_layout_b(k_layout, qk_tiler, dtype, stages)
        sV_layout = sm90_utils.make_smem_layout_b(v_layout, pv_tiler, dtype, stages)
        sQ_stage = cute.slice_(sQ_layout, (None, None, 0))

        # ---- TMA atoms --------------------------------------------------------
        g2s = cpasync.CopyBulkTensorTileG2SOp()
        tma_atom_q, mQt = cpasync.make_tiled_tma_atom(g2s, mQv, sQ_stage, (_WG_ROWS, D))
        tma_atom_o, mOt = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), mOv, sQ_stage, (_WG_ROWS, D)
        )
        if cutlass.const_expr(self._paged):
            # One box is one page's rows of one 64-column swizzle block: a stage
            # tiles its rows first, so a box as wide as D would not land
            # contiguously in it at D = 128.
            col = _SWIZZLE_COLS
            sK_box = cute.slice_(
                sm90_utils.make_smem_layout_b(k_layout, (_WG_ROWS, box, col), dtype, 1),
                (None, None, 0),
            )
            sV_box = cute.slice_(
                sm90_utils.make_smem_layout_b(v_layout, (_WG_ROWS, col, box), dtype, 1),
                (None, None, 0),
            )
            tma_atom_k, mKt = cpasync.make_tiled_tma_atom(g2s, mKv, sK_box, (box, col))
            tma_atom_v, mVt = cpasync.make_tiled_tma_atom(g2s, mVv, sV_box, (col, box))
        else:
            tma_atom_k, mKt = cpasync.make_tiled_tma_atom(
                g2s, mKv, cute.slice_(sK_layout, (None, None, 0)), (N, D)
            )
            tma_atom_v, mVt = cpasync.make_tiled_tma_atom(
                g2s, mVv, cute.slice_(sV_layout, (None, None, 0)), (D, N)
            )

        @cute.struct
        class SharedStorage:
            q_bar: cute.struct.MemRange[cutlass.Int64, 1]
            k_bar: cute.struct.MemRange[cutlass.Int64, stages * 2]
            v_bar: cute.struct.MemRange[cutlass.Int64, stages * 2]
            sQ: cute.struct.Align[cute.struct.MemRange[dtype, cute.cosize(sQ_layout)], 1024]
            sK: cute.struct.Align[cute.struct.MemRange[dtype, cute.cosize(sK_layout)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[dtype, cute.cosize(sV_layout)], 1024]
            # O has shared memory of its own: Q's is refilled for the next tile
            # while this one's O is still being stored.
            sO: cute.struct.Align[cute.struct.MemRange[dtype, cute.cosize(sQ_layout)], 1024]

        # ---- The bias, through its own strides ---------------------------------
        # It is compiled with dynamic strides (`_compiled_fmha`: broadcast and
        # padded-row layouts pass as they are), so what `bias_aligned` promises
        # -- every stride even -- is said here, or column pairs would not load
        # as one word.
        if cutlass.const_expr(self._has_bias and self._bias_aligned):
            mBias = cute.make_tensor(
                mBias.iterator,
                cute.make_layout(
                    mBias.shape,
                    stride=(
                        cute.assume(mBias.stride[0], divby=2),
                        cute.assume(mBias.stride[1], divby=2),
                        cute.assume(mBias.stride[2], divby=2),
                        1,
                    ),
                ),
            )

        # ---- Extents ----------------------------------------------------------
        if cutlass.const_expr(self._paged):
            t_kv_logical = mBlockTable.shape[1] * self._block_size
        else:
            t_kv_logical = mK.shape[2]

        # ---- Split-KV: the partials' extent is the split count ----------------
        num_splits = cutlass.Int32(1)
        if cutlass.const_expr(self._split):
            num_splits = mLsePartial.shape[0]

        # ---- The persistent grid: as many CTAs as can be resident -------------
        _, _, total_units = self._num_units(mQ.shape[0], mQ.shape[1], mQ.shape[2], num_splits)
        grid_x = cutlass.max(cutlass.min(total_units, self._num_sms * self._ctas_per_sm), 1)

        softmax_scale_log2 = softmax_scale * LOG2_E
        self.kernel_sm90(
            tiled_mma_qk,
            tiled_mma_qk_acc,
            tiled_mma_pv,
            tma_atom_q,
            mQt,
            tma_atom_k,
            mKt,
            tma_atom_v,
            mVt,
            tma_atom_o,
            mOt,
            mBias,
            mCacheSeqlens,
            mCacheSeqStarts,
            mBlockTable,
            mOPartial,
            mLsePartial,
            num_splits,
            mQ.shape[0],
            mQ.shape[1],
            mQ.shape[2],
            t_kv_logical,
            softmax_scale,
            softmax_scale_log2,
            sQ_layout,
            sK_layout,
            sV_layout,
            SharedStorage,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[self._hopper_threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=self._ctas_per_sm,
        )

    # ------------------------------------------------------------------------
    # Device kernel
    # ------------------------------------------------------------------------

    @cute.kernel
    def kernel_sm90(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_qk_acc: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tma_atom_q: cute.CopyAtom,
        mQt: cute.Tensor,
        tma_atom_k: cute.CopyAtom,
        mKt: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        mVt: cute.Tensor,
        tma_atom_o: cute.CopyAtom,
        mOt: cute.Tensor,
        mBias: cute.Tensor,
        mCacheSeqlens: cute.Tensor,
        mCacheSeqStarts: cute.Tensor,
        mBlockTable: cute.Tensor,
        mOPartial: cute.Tensor,
        mLsePartial: cute.Tensor,
        num_splits: cutlass.Int32,
        batch: cutlass.Int32,
        num_heads: cutlass.Int32,
        seqlen_q: cutlass.Int32,
        t_kv_logical: cutlass.Int32,
        softmax_scale: cutlass.Float32,
        softmax_scale_log2: cutlass.Float32,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        SharedStorage: cutlass.Constexpr,
    ):
        """A persistent CTA: one producer warpgroup, ``W`` consumer warpgroups.

        The CTA strides through the work units (``grid`` apart), Q tile
        ``m_block`` fastest, then head, then batch, so the CTAs running at any
        moment hold neighbouring Q tiles of one head and share its K/V in L2.
        Under a causal mask a unit is a **pair** of Q tiles, ``(M - 1 - p, p)``:
        top-left causal tile ``m`` sees ``m + 1`` K tiles' worth of keys, so
        every pair costs the same and every CTA does the same work to within
        one (the C++ lane's ``FmhaStaticPersistentScheduler``).  Which CTA runs a
        tile never changes what it computes.

        Split, a unit is one Q tile *and one of its key ranges*: the split
        index is fastest within ``(batch, split)``, as in the C++ scheduler,
        and the unit writes fp32 partials for :class:`FmhaCombine` instead of
        ``O``.
        """
        D = self._head_dim
        N = self._n_block_size
        stages = self._kv_stages
        tile_bytes = N * D * self._dtype.width // 8

        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        wg_idx = warp_idx // 4

        # ---- Shared memory and pipelines --------------------------------------
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
        sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
        sO = storage.sO.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)

        # Q: one transaction barrier for the whole tile, in phase `work_idx % 2`.
        q_bar = storage.q_bar.data_ptr()
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(q_bar, 1)
        producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        kv_consumers = pipeline.CooperativeGroup(pipeline.Agent.Thread, 4 * self._num_wg)
        k_producer, k_consumer = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.k_bar.data_ptr(),
            num_stages=stages,
            producer_group=producer_group,
            consumer_group=kv_consumers,
            tx_count=tile_bytes,
            defer_sync=True,
        ).make_participants()
        v_producer, v_consumer = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.v_bar.data_ptr(),
            num_stages=stages,
            producer_group=producer_group,
            consumer_group=kv_consumers,
            tx_count=tile_bytes,
            defer_sync=True,
        ).make_participants()
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_q)
            cpasync.prefetch_descriptor(tma_atom_k)
            cpasync.prefetch_descriptor(tma_atom_v)
            cpasync.prefetch_descriptor(tma_atom_o)

        if wg_idx == 0:
            # ================= producer warpgroup ==============================
            if cutlass.const_expr(self._ctas_per_sm == 1):
                cute.arch.setmaxregister_decrease(self._regs_producer)
            if warp_idx == 0:
                self._produce(
                    tma_atom_q,
                    mQt,
                    tma_atom_k,
                    mKt,
                    tma_atom_v,
                    mVt,
                    mBlockTable,
                    mCacheSeqlens,
                    mCacheSeqStarts,
                    sQ,
                    sK,
                    sV,
                    q_bar,
                    k_producer,
                    v_producer,
                    num_splits,
                    batch,
                    num_heads,
                    seqlen_q,
                )
        else:
            # ================= consumer warpgroups =============================
            if cutlass.const_expr(self._ctas_per_sm == 1):
                cute.arch.setmaxregister_increase(self._regs_consumer)
            self._consume(
                tiled_mma_qk,
                tiled_mma_qk_acc,
                tiled_mma_pv,
                tma_atom_o,
                mOt,
                mBias,
                mCacheSeqlens,
                mCacheSeqStarts,
                mOPartial,
                mLsePartial,
                num_splits,
                sQ,
                sK,
                sV,
                sO,
                q_bar,
                k_consumer,
                v_consumer,
                tidx,
                wg_idx - 1,
                batch,
                num_heads,
                seqlen_q,
                t_kv_logical,
                softmax_scale,
                softmax_scale_log2,
            )

    @cute.jit
    def _num_units(
        self,
        batch: cutlass.Int32,
        num_heads: cutlass.Int32,
        seqlen_q: cutlass.Int32,
        num_splits: cutlass.Int32,
    ):
        """``(Q tiles per head, units per head, units)`` of the persistent schedule."""
        num_m_blocks = cute.ceil_div(seqlen_q, self._m_block_size)
        per_head = num_m_blocks
        if cutlass.const_expr(self._paired):
            per_head = (num_m_blocks + 1) // 2
        total = per_head * num_heads * batch
        if cutlass.const_expr(self._split):
            total = total * num_splits
        return num_m_blocks, per_head, total

    @cute.jit
    def _first_tile(self):
        """This CTA's first tile index (``2 * pair`` when causal tiles pair up)."""
        bidx, _, _ = cute.arch.block_idx()
        tile_idx = cutlass.Int32(bidx)
        if cutlass.const_expr(self._paired):
            tile_idx = tile_idx * 2
        return tile_idx

    @cute.jit
    def _tile_unit(self, tile_idx: cutlass.Int32):
        """The work unit a tile index belongs to."""
        unit = tile_idx
        if cutlass.const_expr(self._paired):
            unit = tile_idx // 2
        return unit

    @cute.jit
    def _tile_coords(
        self,
        tile_idx: cutlass.Int32,
        num_m_blocks: cutlass.Int32,
        per_head: cutlass.Int32,
        num_heads: cutlass.Int32,
        num_splits: cutlass.Int32,
    ):
        """``(m_block, head, batch, split)`` of a tile index.

        Unpaired, a unit is one Q tile, longest first under a causal mask.
        Paired, tile index ``2 * u`` is unit ``u``'s long tile and ``2 * u + 1``
        its short one.  Split, the split index is fastest within
        ``(batch, split)`` (the C++ scheduler's ``get_block_coord``).
        """
        unit = self._tile_unit(tile_idx)
        pos = unit % per_head
        bidh = (unit // per_head) % num_heads
        bidb = unit // per_head // num_heads
        split = cutlass.Int32(0)
        if cutlass.const_expr(self._split):
            split = bidb % num_splits
            bidb = bidb // num_splits
        m_block = pos
        if cutlass.const_expr(self._paired):
            if tile_idx % 2 == 0:
                m_block = num_m_blocks - 1 - pos
        elif cutlass.const_expr(self._causal):
            m_block = num_m_blocks - 1 - pos
        return m_block, bidh, bidb, split

    @cute.jit
    def _next_tile(
        self,
        tile_idx: cutlass.Int32,
        grid: cutlass.Int32,
        num_m_blocks: cutlass.Int32,
        per_head: cutlass.Int32,
    ):
        """The CTA's next tile index after ``tile_idx`` (the C++ scheduler's
        ``get_next_work``): the pair's short tile, unless the long one was the
        middle of an odd count and so the whole pair, else ``grid`` units on."""
        next_idx = tile_idx + grid
        if cutlass.const_expr(self._paired):
            next_idx = (tile_idx // 2 + grid) * 2
            if tile_idx % 2 == 0:
                if 2 * ((tile_idx // 2) % per_head) + 1 < num_m_blocks:
                    next_idx = tile_idx + 1
        return next_idx

    @cute.jit
    def _key_range(
        self,
        mCacheSeqlens: cute.Tensor,
        mCacheSeqStarts: cute.Tensor,
        bidb: cutlass.Int32,
        m_block: cutlass.Int32,
    ):
        """``(seqlen_k, seqstart_k, n_block_min, n_tiles)`` of one Q tile.

        Same bounds as ``FmhaSm80.kernel``: ``[seqstart_k, seqlen_k)``, clipped
        on the right by the causal diagonal of the tile's last row, never empty
        (a fully masked tile costs one pass and returns zeros).  The producer
        and the consumers both compute it, so they walk the same tiles.
        """
        N = self._n_block_size
        seqlen_k = mCacheSeqlens[bidb]
        seqstart_k = cutlass.Int32(0)
        if cutlass.const_expr(self._has_seqstart):
            seqstart_k = mCacheSeqStarts[bidb]
        n_block_max = cute.ceil_div(seqlen_k, N)
        if cutlass.const_expr(self._causal):
            n_block_causal = cute.ceil_div((m_block + 1) * self._m_block_size, N)
            if n_block_causal < n_block_max:
                n_block_max = n_block_causal
        if n_block_max < 1:
            n_block_max = cutlass.Int32(1)
        n_block_min = cutlass.Int32(0)
        if cutlass.const_expr(self._has_seqstart):
            n_block_min = seqstart_k // N
        if n_block_min > n_block_max - 1:
            n_block_min = n_block_max - 1
        if n_block_min < 0:
            n_block_min = cutlass.Int32(0)
        return seqlen_k, seqstart_k, n_block_min, n_block_max - n_block_min

    @cute.jit
    def _split_range(
        self,
        n_block_min: cutlass.Int32,
        n_tiles: cutlass.Int32,
        split: cutlass.Int32,
        num_splits: cutlass.Int32,
    ):
        """``(n_block_min, n_tiles)`` of one split of a Q tile's key range.

        ``fmhaSplitRange`` (``cutlass_fmha_configs.h``): contiguous chunks,
        ceil-sized, so the last splits may be short or empty.  An empty split
        is still a work unit -- it stores a ``-inf`` LSE and a zero partial --
        because a grid whose size depended on the per-stream lengths would not
        be capturable.  Both the producer and the consumers compute it, and
        both skip an empty split's loads, so their Q / K / V protocol stays in
        step.
        """
        per = cute.ceil_div(n_tiles, num_splits)
        n_block_max = n_block_min + n_tiles
        lo = n_block_min + split * per
        if lo > n_block_max:
            lo = n_block_max
        hi = lo + per
        if hi > n_block_max:
            hi = n_block_max
        return lo, hi - lo

    # ------------------------------------------------------------------------
    # Producer
    # ------------------------------------------------------------------------

    @cute.jit
    def _produce(
        self,
        tma_atom_q: cute.CopyAtom,
        mQt: cute.Tensor,
        tma_atom_k: cute.CopyAtom,
        mKt: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        mVt: cute.Tensor,
        mBlockTable: cute.Tensor,
        mCacheSeqlens: cute.Tensor,
        mCacheSeqStarts: cute.Tensor,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        q_bar: cute.Pointer,
        k_producer,
        v_producer,
        num_splits: cutlass.Int32,
        batch: cutlass.Int32,
        num_heads: cutlass.Int32,
        seqlen_q: cutlass.Int32,
    ):
        """One warp walks the CTA's tiles and loads each one's Q, K and V."""
        grid, _, _ = cute.arch.grid_dim()
        num_m_blocks, per_head, total = self._num_units(batch, num_heads, seqlen_q, num_splits)
        # One call site for the tile body: a pair's two tiles inlined apart
        # would double the code the SM's instruction cache has to hold.  The
        # pipeline participants carry their ring position; reassigning them is
        # what makes it loop-carried state.
        tile_idx = self._first_tile()
        while self._tile_unit(tile_idx) < total:
            m_block, bidh, bidb, split = self._tile_coords(
                tile_idx, num_m_blocks, per_head, num_heads, num_splits
            )
            seqlen_k, _, n_block_min, n_tiles = self._key_range(
                mCacheSeqlens, mCacheSeqStarts, bidb, m_block
            )
            if cutlass.const_expr(self._split):
                n_block_min, n_tiles = self._split_range(n_block_min, n_tiles, split, num_splits)
                # An empty split loads nothing; its consumers skip it alike.
                if n_tiles > 0:
                    k_producer, v_producer = self._produce_tile(
                        tma_atom_q, mQt, tma_atom_k, mKt, tma_atom_v, mVt, mBlockTable, sQ, sK,
                        sV, q_bar, k_producer, v_producer, m_block, bidh, bidb, seqlen_k,
                        n_block_min, n_tiles,
                    )  # fmt: skip
            else:
                k_producer, v_producer = self._produce_tile(
                    tma_atom_q, mQt, tma_atom_k, mKt, tma_atom_v, mVt, mBlockTable, sQ, sK, sV,
                    q_bar, k_producer, v_producer, m_block, bidh, bidb, seqlen_k, n_block_min,
                    n_tiles,
                )  # fmt: skip
            tile_idx = self._next_tile(tile_idx, grid, num_m_blocks, per_head)

    @cute.jit
    def _produce_tile(
        self,
        tma_atom_q: cute.CopyAtom,
        mQt: cute.Tensor,
        tma_atom_k: cute.CopyAtom,
        mKt: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        mVt: cute.Tensor,
        mBlockTable: cute.Tensor,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        q_bar: cute.Pointer,
        k_producer,
        v_producer,
        m_block: cutlass.Int32,
        bidh: cutlass.Int32,
        bidb: cutlass.Int32,
        seqlen_k: cutlass.Int32,
        n_block_min: cutlass.Int32,
        n_tiles: cutlass.Int32,
    ):
        """K of the highest tile, then Q, then each K with the V before it.

        The consumers walk the key tiles from the highest down; V is loaded one
        step behind K so a tile's K is in flight while the previous V lands.
        ``[n_block_min, n_block_min + n_tiles)`` is the tile's key range
        (:meth:`_key_range`), narrowed to one split when split.
        """
        D = self._head_dim
        W = self._num_wg
        kv_head = bidh // self._gqa_ratio
        n_block_max = n_block_min + n_tiles
        # Paged, each K tile's pages are resolved once, a box a lane, and its V
        # -- loaded one step later -- reuses them (the C++ producer's
        # `resolve_box`): one table read in flight per tile rather than a
        # dependent one per box, twice.
        boxes_k = self._page_boxes(mBlockTable, bidb, seqlen_k, n_block_max - 1)
        k_producer = self._load_kv(tma_atom_k, mKt, sK, k_producer, kv_head, bidb,
                                   n_block_max - 1, boxes_k, is_v=False)  # fmt: skip

        # ---- Q, once the consumers are done with the previous tile's -----------
        pipeline.NamedBarrier(
            barrier_id=_BAR_Q_EMPTY, num_threads=32 + _WG_THREADS * W
        ).arrive_and_wait()
        gQ = cute.local_tile(mQt[None, None, bidh, bidb], (_WG_ROWS, D), (None, 0))
        tQsQ, tQgQ = cpasync.tma_partition(
            tma_atom_q,
            0,
            cute.make_layout(1),
            cute.group_modes(sQ, 0, 2),
            cute.group_modes(gQ, 0, 2),
        )
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(
                q_bar, W * _WG_ROWS * D * self._dtype.width // 8
            )
        for w in cutlass.range_constexpr(W):
            cute.copy(tma_atom_q, tQgQ[None, m_block * W + w], tQsQ[None, w], tma_bar_ptr=q_bar)

        for i in cutlass.range(n_tiles - 1, unroll=1):
            n_block = n_block_max - 2 - i
            boxes_v = boxes_k
            boxes_k = self._page_boxes(mBlockTable, bidb, seqlen_k, n_block)
            k_producer = self._load_kv(tma_atom_k, mKt, sK, k_producer, kv_head, bidb, n_block,
                                       boxes_k, is_v=False)  # fmt: skip
            v_producer = self._load_kv(tma_atom_v, mVt, sV, v_producer, kv_head, bidb,
                                       n_block + 1, boxes_v, is_v=True)  # fmt: skip
        v_producer = self._load_kv(tma_atom_v, mVt, sV, v_producer, kv_head, bidb, n_block_min,
                                   boxes_k, is_v=True)  # fmt: skip
        return k_producer, v_producer

    @cute.jit
    def _page_boxes(
        self,
        mBlockTable: cute.Tensor,
        bidb: cutlass.Int32,
        seqlen_k: cutlass.Int32,
        n_block: cutlass.Int32,
    ):
        """This lane's box of K tile ``n_block`` as a pool box index (paged).

        Lane ``j`` resolves box ``j`` -- one block-table read per lane, all in
        flight at once -- and :meth:`_load_kv` hands each box's index to the
        warp by shuffle.  A box at or past the length is pointed at the box
        holding the last valid row: the table only has to cover the length.
        Dense, nothing to resolve.
        """
        pool_box = cutlass.Int32(0)
        if cutlass.const_expr(self._paged):
            box = self._kv_box_rows
            bs = self._block_size
            lane = cute.arch.lane_idx()
            row = n_block * self._n_block_size + lane * box
            if row >= seqlen_k:
                row = cutlass.max(seqlen_k - 1, 0) // box * box
            if lane < self._n_block_size // box:
                page = mBlockTable[bidb, row // bs]
                pool_box = (page * bs + row % bs) // box
        return pool_box

    @cute.jit
    def _load_kv(
        self,
        tma_atom: cute.CopyAtom,
        mXt: cute.Tensor,
        sX: cute.Tensor,
        producer,
        kv_head: cutlass.Int32,
        bidb: cutlass.Int32,
        n_block: cutlass.Int32,
        boxes: cutlass.Int32,
        is_v: cutlass.Constexpr,
    ):
        """TMA one K (``is_v=False``) or V tile into the next stage of its ring.

        ``boxes`` is this lane's pool box of the tile (:meth:`_page_boxes`;
        unused dense).
        """
        D = self._head_dim
        N = self._n_block_size
        handle = producer.acquire_and_advance()
        if cutlass.const_expr(not self._paged):
            if cutlass.const_expr(is_v):
                gX = cute.local_tile(mXt[None, None, kv_head, bidb], (D, N), (0, None))
            else:
                gX = cute.local_tile(mXt[None, None, kv_head, bidb], (N, D), (None, 0))
            tXsX, tXgX = cpasync.tma_partition(
                tma_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(sX, 0, 2),
                cute.group_modes(gX, 0, 2),
            )
            cute.copy(
                tma_atom,
                tXgX[None, n_block],
                tXsX[None, handle.index],
                tma_bar_ptr=handle.barrier,
            )
        else:
            box = self._kv_box_rows
            col = _SWIZZLE_COLS
            if cutlass.const_expr(is_v):
                # (64, box, D / 64, R / box) over (64, box, D / 64, N / box, stages)
                gX = cute.local_tile(mXt[None, None, kv_head], (col, box), (None, None))
                sX_boxes = cute.flat_divide(sX, (col, box))
            else:
                # (box, 64, R / box, D / 64) over (box, 64, N / box, D / 64, stages)
                gX = cute.local_tile(mXt[None, None, kv_head], (box, col), (None, None))
                sX_boxes = cute.flat_divide(sX, (box, col))
            tXsX, tXgX = cpasync.tma_partition(
                tma_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(sX_boxes, 0, 2),
                cute.group_modes(gX, 0, 2),
            )
            for j in cutlass.range_constexpr(N // box):
                # Box `j`'s pool index, resolved by lane `j`.
                pool_box = cute.arch.shuffle_sync(boxes, j)
                for cb in cutlass.range_constexpr(D // col):
                    if cutlass.const_expr(is_v):
                        src = tXgX[None, cb, pool_box]
                        dst = tXsX[None, cb, j, handle.index]
                    else:
                        src = tXgX[None, pool_box, cb]
                        dst = tXsX[None, j, cb, handle.index]
                    cute.copy(tma_atom, src, dst, tma_bar_ptr=handle.barrier)
        return producer

    # ------------------------------------------------------------------------
    # Consumers
    # ------------------------------------------------------------------------

    @cute.jit
    def _consume(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_qk_acc: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tma_atom_o: cute.CopyAtom,
        mOt: cute.Tensor,
        mBias: cute.Tensor,
        mCacheSeqlens: cute.Tensor,
        mCacheSeqStarts: cute.Tensor,
        mOPartial: cute.Tensor,
        mLsePartial: cute.Tensor,
        num_splits: cutlass.Int32,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        sO: cute.Tensor,
        q_bar: cute.Pointer,
        k_consumer,
        v_consumer,
        tidx: cutlass.Int32,
        wg: cutlass.Int32,
        batch: cutlass.Int32,
        num_heads: cutlass.Int32,
        seqlen_q: cutlass.Int32,
        t_kv_logical: cutlass.Int32,
        softmax_scale: cutlass.Float32,
        softmax_scale_log2: cutlass.Float32,
    ):
        """One consumer warpgroup: its 64 rows of every Q tile the CTA runs."""
        W = self._num_wg
        # Each atom's accumulate field, once: set inside a loop it would not
        # reach past it.
        tiled_mma_qk.set(warpgroup.Field.ACCUMULATE, False)
        tiled_mma_qk_acc.set(warpgroup.Field.ACCUMULATE, True)
        tiled_mma_pv.set(warpgroup.Field.ACCUMULATE, True)

        # The first Q tile may be loaded at once.
        pipeline.NamedBarrier(barrier_id=_BAR_Q_EMPTY, num_threads=32 + _WG_THREADS * W).arrive()
        if cutlass.const_expr(W >= 2):
            # Warpgroup 0 issues first: it gives its own turn the other half.
            if wg == 0:
                pipeline.NamedBarrier(
                    barrier_id=_BAR_SCHEDULER, num_threads=2 * _WG_THREADS
                ).arrive()

        grid, _, _ = cute.arch.grid_dim()
        num_m_blocks, per_head, total = self._num_units(batch, num_heads, seqlen_q, num_splits)
        # `work_idx` counts the Q tiles loaded -- the phase of Q's barrier --
        # so an empty split, which loads none, does not advance it.
        work_idx = cutlass.Int32(0)
        tile_idx = self._first_tile()
        while self._tile_unit(tile_idx) < total:
            m_block, bidh, bidb, split = self._tile_coords(
                tile_idx, num_m_blocks, per_head, num_heads, num_splits
            )
            seqlen_k, seqstart_k, n_block_min, n_tiles = self._key_range(
                mCacheSeqlens, mCacheSeqStarts, bidb, m_block
            )
            if cutlass.const_expr(self._split):
                n_block_min, n_tiles = self._split_range(n_block_min, n_tiles, split, num_splits)
                if n_tiles > 0:
                    k_consumer, v_consumer = self._consume_tile(
                        tiled_mma_qk, tiled_mma_qk_acc, tiled_mma_pv, tma_atom_o, mOt, mBias,
                        mOPartial, mLsePartial, sQ, sK, sV, sO, q_bar, k_consumer, v_consumer,
                        tidx, wg, batch, num_heads, seqlen_q, t_kv_logical, softmax_scale,
                        softmax_scale_log2, m_block, bidh, bidb, split, work_idx, seqlen_k,
                        seqstart_k, n_block_min, n_tiles,
                    )  # fmt: skip
                    work_idx = work_idx + 1
                else:
                    self._store_empty_split(
                        tiled_mma_pv, mOPartial, mLsePartial, tidx, wg, seqlen_q, m_block, bidh,
                        bidb, split,
                    )  # fmt: skip
            else:
                k_consumer, v_consumer = self._consume_tile(
                    tiled_mma_qk, tiled_mma_qk_acc, tiled_mma_pv, tma_atom_o, mOt, mBias,
                    mOPartial, mLsePartial, sQ, sK, sV, sO, q_bar, k_consumer, v_consumer, tidx,
                    wg, batch, num_heads, seqlen_q, t_kv_logical, softmax_scale,
                    softmax_scale_log2, m_block, bidh, bidb, split, work_idx, seqlen_k,
                    seqstart_k, n_block_min, n_tiles,
                )  # fmt: skip
                work_idx = work_idx + 1
            tile_idx = self._next_tile(tile_idx, grid, num_m_blocks, per_head)

        # The last O slab must be read out of shared memory before the CTA exits.
        if tidx % _WG_THREADS < 32:
            cute.arch.cp_async_bulk_wait_group(0, read=True)

    @cute.jit
    def _consume_tile(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_qk_acc: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tma_atom_o: cute.CopyAtom,
        mOt: cute.Tensor,
        mBias: cute.Tensor,
        mOPartial: cute.Tensor,
        mLsePartial: cute.Tensor,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        sO: cute.Tensor,
        q_bar: cute.Pointer,
        k_consumer,
        v_consumer,
        tidx: cutlass.Int32,
        wg: cutlass.Int32,
        batch: cutlass.Int32,
        num_heads: cutlass.Int32,
        seqlen_q: cutlass.Int32,
        t_kv_logical: cutlass.Int32,
        softmax_scale: cutlass.Float32,
        softmax_scale_log2: cutlass.Float32,
        m_block: cutlass.Int32,
        bidh: cutlass.Int32,
        bidb: cutlass.Int32,
        split: cutlass.Int32,
        work_idx: cutlass.Int32,
        seqlen_k: cutlass.Int32,
        seqstart_k: cutlass.Int32,
        n_block_min: cutlass.Int32,
        n_tiles: cutlass.Int32,
    ):
        """This warpgroup's 64 rows of Q tile ``m_block``: the K loop, then O out.

        ``[n_block_min, n_block_min + n_tiles)`` is the tile's key range, one
        split's of it when split -- never empty here.
        """
        D = self._head_dim
        N = self._n_block_size
        W = self._num_wg
        tidx_wg = tidx % _WG_THREADS
        # This warpgroup's 64-row tile index along T_q.
        row_tile = m_block * W + wg
        n_block_max = n_block_min + n_tiles
        row_min = row_tile * _WG_ROWS

        thr_mma_qk = tiled_mma_qk.get_slice(tidx_wg)
        thr_mma_pv = tiled_mma_pv.get_slice(tidx_wg)
        tSrQ = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(sQ))  # (MMA, M, K, W)
        tSrK = thr_mma_qk.make_fragment_B(thr_mma_qk.partition_B(sK))  # (MMA, N, K, stages)
        tOrV = thr_mma_pv.make_fragment_B(thr_mma_pv.partition_B(sV))  # (MMA, D, N, stages)
        acc_O = thr_mma_pv.make_fragment_C(thr_mma_pv.partition_shape_C((_WG_ROWS, D)))
        acc_O.fill(0.0)
        acc_shape_S = thr_mma_qk.partition_shape_C((_WG_ROWS, N))

        softmax = Softmax.make_from_acc_O(acc_O, softmax_scale_log2)
        softmax.init()
        inv_scale = 1.0 / softmax_scale
        mcS = cute.make_identity_tensor((batch, num_heads, seqlen_q, t_kv_logical))

        # P of the tile whose PV gemm is pending, as that gemm's A operand: for
        # a 16-bit type the score accumulator's register order already is the A
        # fragment's.
        rP = cute.make_rmem_tensor(
            self._acc_as_a_layout(
                thr_mma_qk.make_fragment_C(acc_shape_S).layout, tiled_mma_pv.tv_layout_A.shape[1]
            ),
            self._dtype,
        )
        row_scale = cute.make_rmem_tensor_like(softmax.row_max, cutlass.Float32)

        # The bias of the tile the next QK gemm computes.  Each tile's loads go
        # out as soon as the previous tile's add has consumed the registers, so
        # they have a whole step -- a softmax, two gemms -- to land in, not just
        # the QK gemm they are added to.
        rBias = None
        if cutlass.const_expr(self._has_bias):
            rBias = cute.make_rmem_tensor_like(thr_mma_qk.make_fragment_C(acc_shape_S), self._dtype)

        # ---- The highest tile: every mask applies, nothing to overlap yet ------
        n_block = n_block_max - 1
        acc_S = thr_mma_qk.make_fragment_C(acc_shape_S)
        if cutlass.const_expr(self._has_bias):
            self._load_bias(mBias, thr_mma_qk, rBias, bidb, bidh, row_tile, n_block)
        cute.arch.mbarrier_wait(q_bar, work_idx % 2)
        k_handle = k_consumer.wait_and_advance()
        warpgroup.fence()
        self._gemm_qk(tiled_mma_qk, tiled_mma_qk_acc, acc_S, tSrQ, tSrK, wg, k_handle.index)
        warpgroup.commit_group()
        warpgroup.wait_group(0)
        k_handle.release()
        self._scores(acc_S, rBias, thr_mma_qk, mcS, inv_scale, bidb, bidh, row_tile, n_block,
                     seqlen_k, seqstart_k, True)  # fmt: skip
        if cutlass.const_expr(self._has_bias):
            if n_tiles > 1:
                self._load_bias(mBias, thr_mma_qk, rBias, bidb, bidh, row_tile, n_block - 1)
        softmax.online_softmax(acc_S, acc_O, is_first=True)
        cute.make_tensor(rP.iterator, acc_S.layout).store(acc_S.load().to(self._dtype))
        # Its V stage holds rows past the length when one bounds the tile, unless
        # they are past the dense tensor too (TMA zero-filled those): zero them
        # before any PV gemm reads the stage.  `wait` does not advance, so the PV
        # gemm below takes the stage in turn.
        valid_rows = seqlen_k - n_block * N
        tail = valid_rows < N
        if cutlass.const_expr(not self._paged):
            tail = tail and seqlen_k < t_kv_logical
        if tail:
            self._clear_v_tail(sV, v_consumer.wait().index, tidx, valid_rows)

        # ---- The rest: tile n's QK gemm in flight with tile n + 1's PV gemm ----
        # (FlashAttention-3's intra-warpgroup overlap.)  The arithmetic is the
        # sequential order's: O picks up P(n+1) V(n+1) before tile n's rescale
        # multiplies it, so the result is bit-identical either way.
        for i in cutlass.range(n_tiles - 1, unroll=1):
            n_block = n_block_max - 2 - i
            need_mask = False
            if cutlass.const_expr(self._causal):
                need_mask = n_block * N + N - 1 > row_min
            if cutlass.const_expr(self._has_seqstart):
                need_mask = need_mask or n_block * N < seqstart_k
            k_consumer, v_consumer = self._overlapped_tile(
                tiled_mma_qk,
                tiled_mma_qk_acc,
                tiled_mma_pv,
                thr_mma_qk,
                tSrQ,
                tSrK,
                tOrV,
                acc_O,
                acc_shape_S,
                rP,
                row_scale,
                rBias,
                softmax,
                mcS,
                mBias,
                k_consumer,
                v_consumer,
                wg,
                row_tile,
                bidh,
                bidb,
                seqlen_k,
                seqstart_k,
                inv_scale,
                n_block,
                n_block_min,
                need_mask,
            )

        # ---- The last PV gemm ------------------------------------------------------
        # Q is no longer read: the producer may load the next tile's.
        pipeline.NamedBarrier(barrier_id=_BAR_Q_EMPTY, num_threads=32 + _WG_THREADS * W).arrive()
        v_handle = v_consumer.wait_and_advance()
        warpgroup.fence()
        self._gemm_pv(tiled_mma_pv, acc_O, rP, tOrV, v_handle.index)
        warpgroup.commit_group()
        warpgroup.wait_group(0)
        v_handle.release()

        softmax.finalize(acc_O)
        if cutlass.const_expr(self._split):
            # ---- Split epilogue: this range's normalized O and its LSE, fp32 ----
            lse = cute.make_rmem_tensor_like(softmax.row_sum, cutlass.Float32)
            softmax.log_sum_exp(lse)
            self._store_partial(thr_mma_pv, acc_O, lse, mOPartial, mLsePartial, tidx_wg,
                                seqlen_q, row_tile, bidh, bidb, split)  # fmt: skip
        else:
            # ---- Epilogue: normalize, registers -> this WG's O slab -> TMA store ---
            # Each warpgroup stores its own 64 rows alone, on a barrier of its own:
            # the ping-pong keeps the warpgroups a softmax apart, and a CTA-wide
            # barrier would make the leader wait for the follower once per tile.
            rO = cute.make_rmem_tensor_like(acc_O, self._dtype)
            rO.store(acc_O.load().to(self._dtype))
            sO_slab = sO[None, None, wg]
            epilogue_barrier = pipeline.NamedBarrier(
                barrier_id=_BAR_EPILOGUE + wg, num_threads=_WG_THREADS
            )
            # The slab's previous store must have finished reading it.
            if tidx_wg < 32:
                cute.arch.cp_async_bulk_wait_group(0, read=True)
            epilogue_barrier.arrive_and_wait()
            copy_atom_r2s = sm90_utils.sm90_get_smem_store_op(
                cutlass.tensor_utils.LayoutEnum.ROW_MAJOR,
                elem_ty_d=self._dtype,
                elem_ty_acc=cutlass.Float32,
            )
            copy_atom_c = cute.make_copy_atom(
                cute.nvgpu.warp.StMatrix8x8x16bOp(False, 4),
                self._dtype,
            )
            tiled_copy_c = cute.make_tiled_copy_C_atom(copy_atom_c, tiled_mma_pv)
            tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_c)
            thr_copy_r2s = tiled_copy_r2s.get_slice(tidx_wg)
            tRS_sO = thr_copy_r2s.partition_D(sO_slab)
            # The accumulator in the copy's value order, then in the copy's shape.
            tRS_rO_flat = tiled_copy_r2s.retile(rO)
            tRS_rO = cute.make_rmem_tensor(
                cute.make_layout(cute.shape(thr_copy_r2s.partition_S(sO_slab))), self._dtype
            )
            for i in cutlass.range_constexpr(cute.size(tRS_rO)):
                tRS_rO[i] = tRS_rO_flat[i]
            cute.copy(tiled_copy_r2s, tRS_rO, tRS_sO)
            cute.arch.fence_proxy("async.shared", space="cta")
            epilogue_barrier.arrive_and_wait()
            if tidx_wg < 32:
                gO = cute.local_tile(mOt[None, None, bidh, bidb], (_WG_ROWS, D), (None, 0))
                tOsO, tOgO = cpasync.tma_partition(
                    tma_atom_o,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sO_slab, 0, 2),
                    cute.group_modes(gO, 0, 2),
                )
                cute.copy(tma_atom_o, tOsO, tOgO[None, row_tile])
                cute.arch.cp_async_bulk_commit_group()
        return k_consumer, v_consumer

    @cute.jit
    def _store_partial(
        self,
        thr_mma_pv,
        acc_O: cute.Tensor,
        lse: cute.Tensor,
        mOPartial: cute.Tensor,
        mLsePartial: cute.Tensor,
        tidx_wg: cutlass.Int32,
        seqlen_q: cutlass.Int32,
        row_tile: cutlass.Int32,
        bidh: cutlass.Int32,
        bidb: cutlass.Int32,
        split: cutlass.Int32,
    ):
        """One split's normalized ``O`` (fp32) and LSE for this warpgroup's rows.

        From registers, rows past ``T_q`` skipped, the LSE written by the thread
        holding the row's column 0 -- the C++ epilogue's ``store_partial``.
        """
        D = self._head_dim
        cO = cute.make_identity_tensor((_WG_ROWS, D))
        tOcO = make_acc_mn_view(thr_mma_pv.partition_C(cO))
        acc_mn = make_acc_mn_view(acc_O)
        row0 = row_tile * _WG_ROWS
        for r in cutlass.range_constexpr(cute.size(acc_mn.shape[0])):
            row = row0 + tOcO[r, 0][0]
            if row < seqlen_q:
                for c in cutlass.range_constexpr(cute.size(acc_mn.shape[1])):
                    mOPartial[split, bidb, bidh, row, tOcO[r, c][1]] = acc_mn[r, c]
                if tOcO[r, 0][1] == 0:
                    mLsePartial[split, bidb, bidh, row] = lse[r]

    @cute.jit
    def _store_empty_split(
        self,
        tiled_mma_pv: cute.TiledMma,
        mOPartial: cute.Tensor,
        mLsePartial: cute.Tensor,
        tidx: cutlass.Int32,
        wg: cutlass.Int32,
        seqlen_q: cutlass.Int32,
        m_block: cutlass.Int32,
        bidh: cutlass.Int32,
        bidb: cutlass.Int32,
        split: cutlass.Int32,
    ):
        """A split with no key tile: zeros and a ``-inf`` LSE, which the
        combine weights out exactly (the C++ kernel clears its accumulator and
        stores the same)."""
        D = self._head_dim
        tidx_wg = tidx % _WG_THREADS
        thr_mma_pv = tiled_mma_pv.get_slice(tidx_wg)
        acc_O = thr_mma_pv.make_fragment_C(thr_mma_pv.partition_shape_C((_WG_ROWS, D)))
        acc_O.fill(0.0)
        softmax = Softmax.make_from_acc_O(acc_O, cutlass.Float32(1.0))
        lse = cute.make_rmem_tensor_like(softmax.row_sum, cutlass.Float32)
        lse.fill(-cutlass.Float32.inf)
        self._store_partial(thr_mma_pv, acc_O, lse, mOPartial, mLsePartial, tidx_wg, seqlen_q,
                            m_block * self._num_wg + wg, bidh, bidb, split)  # fmt: skip

    @cute.jit
    def _overlapped_tile(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_qk_acc: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        thr_mma_qk,
        tSrQ: cute.Tensor,
        tSrK: cute.Tensor,
        tOrV: cute.Tensor,
        acc_O: cute.Tensor,
        acc_shape_S,
        rP: cute.Tensor,
        row_scale: cute.Tensor,
        rBias,
        softmax: Softmax,
        mcS: cute.Tensor,
        mBias: cute.Tensor,
        k_consumer,
        v_consumer,
        wg: cutlass.Int32,
        row_tile: cutlass.Int32,
        bidh: cutlass.Int32,
        bidb: cutlass.Int32,
        seqlen_k: cutlass.Int32,
        seqstart_k: cutlass.Int32,
        inv_scale: cutlass.Float32,
        n_block: cutlass.Int32,
        n_block_min: cutlass.Int32,
        need_mask: cutlass.Boolean,
    ):
        """Key tile ``n_block``'s QK gemm in flight with the previous tile's PV gemm.

        ``rP`` holds the previous tile's ``P`` on entry and this tile's on exit.
        With two or more consumer warpgroups they take turns issuing their
        gemms (FlashAttention-3's ping-pong): while one runs its softmax another
        has the tensor cores.
        """
        W = self._num_wg
        acc_S = thr_mma_qk.make_fragment_C(acc_shape_S)
        k_handle = k_consumer.wait_and_advance()
        if cutlass.const_expr(W >= 2):
            pipeline.NamedBarrier(
                barrier_id=_BAR_SCHEDULER + wg, num_threads=2 * _WG_THREADS
            ).arrive_and_wait()
        warpgroup.fence()
        self._gemm_qk(tiled_mma_qk, tiled_mma_qk_acc, acc_S, tSrQ, tSrK, wg, k_handle.index)
        warpgroup.commit_group()
        v_handle = v_consumer.wait_and_advance()
        self._gemm_pv(tiled_mma_pv, acc_O, rP, tOrV, v_handle.index)
        warpgroup.commit_group()
        if cutlass.const_expr(W >= 2):
            # Hand the tensor cores to the next warpgroup in the ring.
            pipeline.NamedBarrier(
                barrier_id=_BAR_SCHEDULER + (wg + 1) % W, num_threads=2 * _WG_THREADS
            ).arrive()
        warpgroup.wait_group(1)
        k_handle.release()
        self._scores(acc_S, rBias, thr_mma_qk, mcS, inv_scale, bidb, bidh, row_tile, n_block,
                     seqlen_k, seqstart_k, need_mask)  # fmt: skip
        if cutlass.const_expr(self._has_bias):
            if n_block > n_block_min:
                self._load_bias(mBias, thr_mma_qk, rBias, bidb, bidh, row_tile, n_block - 1)
        softmax.online_softmax(acc_S, acc_O, is_first=False, row_scale=row_scale)
        warpgroup.wait_group(0)
        v_handle.release()
        softmax.rescale_o(acc_O, row_scale)
        cute.make_tensor(rP.iterator, acc_S.layout).store(acc_S.load().to(self._dtype))
        return k_consumer, v_consumer

    @cute.jit
    def _gemm_qk(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_qk_acc: cute.TiledMma,
        acc_S: cute.Tensor,
        tSrQ: cute.Tensor,
        tSrK: cute.Tensor,
        q_stage: cutlass.Int32,
        k_stage: cutlass.Int32,
    ):
        """Issue ``S = Q K^T`` for one key tile (not committed, not waited): the
        first k-block overwrites the accumulator, the rest add to it."""
        for k_block in cutlass.range_constexpr(cute.size(tSrQ, mode=[2])):
            cute.gemm(
                tiled_mma_qk if k_block == 0 else tiled_mma_qk_acc,
                acc_S,
                tSrQ[None, None, k_block, q_stage],
                tSrK[None, None, k_block, k_stage],
                acc_S,
            )

    @cute.jit
    def _gemm_pv(
        self,
        tiled_mma_pv: cute.TiledMma,
        acc_O: cute.Tensor,
        rP: cute.Tensor,
        tOrV: cute.Tensor,
        v_stage: cutlass.Int32,
    ):
        """Issue ``O += P V`` for one key tile (not committed, not waited).

        ``tiled_mma_pv`` accumulates: :meth:`_consume` sets that once, before any
        loop.
        """
        cute.gemm(tiled_mma_pv, acc_O, rP, tOrV[None, None, None, v_stage], acc_O)

    @cute.jit
    def _scores(
        self,
        acc_S: cute.Tensor,
        rBias,
        thr_mma_qk,
        mcS: cute.Tensor,
        inv_scale: cutlass.Float32,
        bidb: cutlass.Int32,
        bidh: cutlass.Int32,
        row_tile: cutlass.Int32,
        n_block: cutlass.Int32,
        seqlen_k: cutlass.Int32,
        seqstart_k: cutlass.Int32,
        need_mask: cutlass.Boolean,
    ):
        """The raw scores as the softmax takes them: ``+ bias / scale``, then masked."""
        N = self._n_block_size
        if cutlass.const_expr(self._has_bias):
            acc_S_mn = make_acc_mn_view(acc_S)
            rBias_mn = make_acc_mn_view(rBias)
            for r in cutlass.range_constexpr(cute.size(acc_S_mn.shape[0])):
                for c in cutlass.range_constexpr(cute.size(acc_S_mn.shape[1])):
                    acc_S_mn[r, c] = acc_S_mn[r, c] + cutlass.Float32(rBias_mn[r, c]) * inv_scale

        if need_mask:
            cS = cute.local_tile(mcS[bidb, bidh, None, None], (_WG_ROWS, N), (row_tile, n_block))
            # Built in place: a mask object carried into a run-time branch is
            # not something the DSL can stage.
            AttentionMask(
                causal=self._causal,
                window_left=-1,
                window_right=-1,
                has_seqlen_k=True,
                # Rows past T_q are clipped by the TMA store; their scores (Q
                # zero-filled) are finite, so leaving them unmasked costs nothing.
                has_seqlen_q=False,
                has_seqstart_k=self._has_seqstart,
            ).apply(
                acc_S,
                thr_mma_qk.partition_C(cS),
                seqlen_q=0,
                seqlen_k=seqlen_k,
                seqstart_k=seqstart_k,
            )

    @staticmethod
    def _acc_as_a_layout(c, a):
        """The ``wgmma`` C fragment ``((2, 2, N / 8), M, 1)`` as a k16 A fragment."""
        return cute.make_layout(
            (a, c.shape[1], (c.shape[2], cute.size(c, mode=[0]) // cute.size(a))),
            stride=(
                c.stride[0],
                c.stride[1],
                (c.stride[2], cute.size(a, mode=[2]) * c.stride[0][2]),
            ),
        )

    @cute.jit
    def _clear_v_tail(
        self,
        sV: cute.Tensor,
        stage: cutlass.Int32,
        tidx: cutlass.Int32,
        valid_rows: cutlass.Int32,
    ):
        """Zero the rows of one V stage at or past the length.

        Every consumer thread takes a strided share and they meet at a named
        barrier, so no warpgroup's PV gemm reads the stage half cleared.  Only
        the highest tile can hold such rows, and only when a length bounds it
        -- which, paged, is every call whose length is not a whole tile.  So it
        is the C++ lane's ``clear_v_tail``: only the rows past the limit, in
        16-byte chunks of 8 head-dim elements (the 128B swizzle permutes such
        chunks, never splits one) -- not every element of the stage behind a
        predicate, which cost a paged decode step ~3 us.
        """
        D = self._head_dim
        N = self._n_block_size
        chunk = 8
        chunks_per_row = D // chunk
        consumer_threads = _WG_THREADS * self._num_wg
        ctidx = tidx - _WG_THREADS
        # (D, N) -> ((8, 1), (D / 8, N)): one 16-byte chunk a column of the rest.
        sV_chunks = cute.zipped_divide(sV[None, None, stage], (chunk, 1))
        zeros = cute.make_rmem_tensor_like(sV_chunks[(None, None), (0, 0)])
        zeros.fill(0.0)
        first = valid_rows * chunks_per_row
        for c in cutlass.range(first + ctidx, N * chunks_per_row, consumer_threads, unroll=1):
            cute.autovec_copy(
                zeros, sV_chunks[(None, None), (c % chunks_per_row, c // chunks_per_row)]
            )
        cute.arch.fence_proxy("async.shared", space="cta")
        pipeline.NamedBarrier(barrier_id=1, num_threads=consumer_threads).arrive_and_wait()

    @cute.jit
    def _load_bias(
        self,
        mBias: cute.Tensor,
        thr_mma_qk,
        rBias: cute.Tensor,
        bidb: cutlass.Int32,
        bidh: cutlass.Int32,
        row_tile: cutlass.Int32,
        n_block: cutlass.Int32,
    ):
        """Issue the loads of this thread's bias entries of one ``64 x N`` tile into
        ``rBias``, straight from global (nothing waits for them here).

        Unpredicated on an interior tile: column pairs as one 32-bit load where
        every stride is even (``bias_aligned``), element by element where one is
        odd.  On an edge tile, predicated a pair at a time, or element by
        element.  Out-of-range entries read as 0 and are masked afterwards.
        """
        N = self._n_block_size
        gBias = cute.local_tile(mBias[bidb, bidh, None, None], (_WG_ROWS, N), (row_tile, n_block))
        tBias = thr_mma_qk.partition_C(gBias)
        interior = cute.elem_less((row_tile + 1) * _WG_ROWS - 1, mBias.shape[2]) and cute.elem_less(
            (n_block + 1) * N - 1, mBias.shape[3]
        )
        if cutlass.const_expr(self._bias_aligned):
            if interior:
                cute.autovec_copy(tBias, rBias)
            else:
                self._load_bias_pairs(mBias, thr_mma_qk, tBias, rBias, bidb, bidh,
                                      row_tile, n_block)  # fmt: skip
        else:
            if interior:
                # One 16-bit load an element, said explicitly: `autovec_copy`
                # would widen to whatever the compiled layout claims divides,
                # and an odd row stride must not depend on that claim.
                elem = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), self._dtype, num_bits_per_copy=16
                )
                cute.copy(elem, tBias, rBias)
            else:
                self._load_bias_predicated(mBias, thr_mma_qk, tBias, rBias, bidb, bidh,
                                           row_tile, n_block)  # fmt: skip

    @cute.jit
    def _load_bias_pairs(
        self,
        mBias: cute.Tensor,
        thr_mma_qk,
        tBias: cute.Tensor,
        rBias: cute.Tensor,
        bidb: cutlass.Int32,
        bidh: cutlass.Int32,
        row_tile: cutlass.Int32,
        n_block: cutlass.Int32,
    ):
        """An edge tile of a bias whose strides are all even: one predicate and
        one 32-bit load per column pair.

        A pair is loaded when its row is in range and its *first* column is.
        Its second column may then be the one past the last: an even row stride
        is at least the width rounded up to even, so that read stays inside the
        row (its padding, or the next row's first element) -- never outside
        the tensor -- and the column is past ``T_k``, so the mask assigns it
        ``-inf`` whatever it held.
        """
        N = self._n_block_size
        mcB = cute.make_identity_tensor(mBias.layout.shape)
        cB = cute.local_tile(mcB[bidb, bidh, None, None], (_WG_ROWS, N), (row_tile, n_block))
        tBcB = thr_mma_qk.partition_C(cB)
        tB32 = cute.recast_tensor(tBias, cutlass.Int32)
        rB32 = cute.recast_tensor(rBias, cutlass.Int32)
        rB32.fill(0)
        for i in cutlass.range_constexpr(cute.size(rB32)):
            # Pair i is elements 2i and 2i + 1: the column pair is the
            # fragment's innermost mode.
            if cute.elem_less(tBcB[2 * i][2], mBias.shape[2]) and cute.elem_less(
                tBcB[2 * i][3], mBias.shape[3]
            ):
                rB32[i] = tB32[i]

    @cute.jit
    def _load_bias_predicated(
        self,
        mBias: cute.Tensor,
        thr_mma_qk,
        tBias: cute.Tensor,
        rBias: cute.Tensor,
        bidb: cutlass.Int32,
        bidh: cutlass.Int32,
        row_tile: cutlass.Int32,
        n_block: cutlass.Int32,
    ):
        N = self._n_block_size
        mcB = cute.make_identity_tensor(mBias.layout.shape)
        cB = cute.local_tile(mcB[bidb, bidh, None, None], (_WG_ROWS, N), (row_tile, n_block))
        tBcB = thr_mma_qk.partition_C(cB)
        pred = cute.make_rmem_tensor_like(rBias, cutlass.Boolean)
        for i in cutlass.range_constexpr(cute.size(pred)):
            pred[i] = cute.elem_less(tBcB[i][2], mBias.shape[2]) and cute.elem_less(
                tBcB[i][3], mBias.shape[3]
            )
        rBias.fill(0)
        cute.basic_copy_if(pred, tBias, rBias)


__all__ = ["FmhaSm90"]
