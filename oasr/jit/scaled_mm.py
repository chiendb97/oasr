# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""JIT generator for the 8-bit scaled GEMM (``oasr.scaled_mm``).

``D = act(a_scale[m] * b_scale[n] * (A @ Bᵀ)[m, n] + bias[n])`` over 8-bit A and
B: the W8A8 GEMM of a quantized layer, with dequantization, bias and activation
in one CUTLASS 2.x epilogue visitor tree (``include/oasr/scaled_mm/``).

A family of its own rather than more ``gemm`` variants: ``gemm`` is fp16/bf16
throughout (instruction shape ``16x8x16``, float accumulator, half-only
dispatch, ``dt=half`` rule tables), and 8-bit variants there would grow every
user's cold build.  The config-space helpers are shared, at 1-byte operands.

Two operand formats, one JIT module per format and lane (so an int8 user never
compiles the fp8 variants, nor the reverse).  A *lane* is a kernel generation
with its own config space, module and tuning entries:

* The CUTLASS 2.x ``mma.sync`` lanes (:data:`LANE_ID`), one template:

  * ``int8`` -- the Sm80 int8 kernel with an exact int32 accumulator, serving
    every SM >= 80: natively on sm80/86/89/120, and on sm90/sm100 as the A/B
    arm of the native lanes below (``OASR_SCALED_MM_BACKEND=mma_sync``).
    Turing (sm75) is a declared kernel gap (``scaled-mm-int8-sm75`` in
    :data:`oasr.layers._backend.KERNEL_GAPS`).
  * ``fp8`` -- the Sm89 e4m3 kernel (Ada's instruction, which sm_120 executes
    too) with an fp32 accumulator and fast accumulation, natively on sm89/sm120.
    Below sm89 there are no fp8 tensor cores: not a gap, a scheme the GPU cannot
    run.  Its accumulator is not exact, so batch invariance rests on the config
    space instead: no tile slices K across warps and none splits K, so every
    tile sums each output in the same order and computes the same bits
    (``cutlass_scaled_mm_configs.h``).  One thing the order does not fix is
    where a K that is not whole 32-element MMA steps leaves its remainder, which
    a 64-deep and a 128-deep tile can place differently; such a K is served by
    one K depth alone (:func:`serves_shape`).

* The native CUTLASS 3.x lanes (:data:`NATIVE_LANE_ID`), the default on Hopper
  and Blackwell data-center parts: TMA, a warp-specialized persistent kernel,
  and the architecture's own MMA -- wgmma with ping-pong or cooperative
  warpgroups on sm90, tcgen05 accumulating in (double-buffered) tensor memory on
  sm100 -- so the epilogue of one tile overlaps the mainloop of the next
  (``cutlass_scaled_mm_configs_sm90.h``).  The same epilogue arithmetic and the
  same launcher signatures as the 2.x lane; the same per-lane invariant (int8:
  exact; fp8: one summation order for every tile).  int8 on sm100 is
  narrower than its family: CUTLASS enables tcgen05 ``kind::i8`` for the
  arch-specific ``sm_100a`` target only, not ``sm_100f``, so that lane is built
  for ``sm_100a`` and serves compute capability 10.0 (B200) alone; B300 keeps
  the 2.x lane.

* The native fp8 lane of Blackwell GeForce (sm120, ``sm120_fp8_tma``): the same
  TMA, warp-specialized, persistent kernel around the only MMA the architecture
  has, ``mma.sync`` -- so it does not replace the ``mma.sync`` lane, it *keeps it
  as a companion* (:data:`_COMPANION_LANE`).  Both run one instruction (16x8x32,
  e4m3 into fp32) in one K order behind one epilogue, so at a K that is a whole
  number of those 32-element steps every variant of either computes the same
  bits, and a call is served by whichever is faster at its shape: a TMA tile on
  a launch that fills the GPU (measured 0.91x the best ``mma.sync`` tile's time
  on an RTX 5090, where a tile's epilogue hides behind the other warpgroup's
  mainloop), the ``mma.sync`` tile below it, where the warp-specialized
  kernel's ~1.2 us of fixed cost is the larger share
  (:func:`_select_sm120_fp8`).  At any other K the ``mma.sync`` lane serves
  alone: the TMA kernel puts the remainder last where ``mma.sync`` puts it first
  (:data:`COMPANION_K_STEP`).  fp8 only: CUTLASS's sm120 builder takes the
  f8f6f4 instruction and nothing else, so int8 stays on the 2.x lane there.

**Unmeasured:** the native production sets of sm90 and sm100 and their shape
heuristic below are starting points chosen without Hopper or Blackwell hardware.
They are compile-checked, not tuned; a measured tuning entry (``oasr tune
build``) overrides the heuristic per shape.  The exception is small M on sm90,
measured on an H100: there the int8 lane also builds the GEMV variants and
serves M <= 2 and the narrow small-M bands with them (:data:`_NATIVE_GEMV_SM`).
The sm120 lane is measured (:data:`_NATIVE_TILES`).
"""

from __future__ import annotations

import functools
import logging
import os
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Tuple, Union

from . import env
from .core import GeneratedSource, JitSpec, _get_target_sm, gen_jit_spec
from .gemm import _SM_MAX_SMEM_BYTES, TileShape, _epilogue_covers_warp, _smem_bytes

logger = logging.getLogger(__name__)

#: The operand formats, each its own JIT module, config space and tuning family.
FORMATS = ("int8", "fp8")

#: SM families the Sm80 int8 lane runs on, and whether that lane is the
#: family's native tensor-core path (``False`` = runs, but a 3.x wgmma/tcgen05
#: int8 kernel would be faster; reported, not a gap).
SCALED_MM_LANE_BY_SM: Dict[int, bool] = {
    80: True,
    86: True,
    89: True,
    120: True,
    90: False,
    100: False,
}

#: The same for the Sm89 fp8 lane (``mma.sync`` e4m3 needs sm89+).
SCALED_MM_FP8_LANE_BY_SM: Dict[int, bool] = {
    89: True,
    120: True,
    90: False,
    100: False,
}

_LANE_BY_SM = {"int8": SCALED_MM_LANE_BY_SM, "fp8": SCALED_MM_FP8_LANE_BY_SM}

#: The native CUTLASS 3.x lane of each ``(SM family, format)``.
NATIVE_LANE_ID: Dict[Tuple[int, str], str] = {
    (90, "int8"): "sm90_int8_wgmma",
    (90, "fp8"): "sm90_fp8_wgmma",
    (100, "int8"): "sm100_int8_umma",
    (100, "fp8"): "sm100_fp8_umma",
    (120, "fp8"): "sm120_fp8_tma",
}

_NATIVE_LANE_KEY = {lane: key for key, lane in NATIVE_LANE_ID.items()}

#: A native lane that keeps its family's ``mma.sync`` lane beside it instead of
#: replacing it: ``{native lane: the mma.sync lane it also serves with}``.
#:
#: Only where the two compute the **same bits**, which is what lets one call go
#: to either: on sm120 the TMA kernel and the 2.x kernel issue the same
#: ``mma.sync`` (16x8x32, e4m3 -> fp32) in the same K order and share the
#: epilogue's arithmetic (``tests/kernels/test_scaled_mm_native.py`` compares
#: every variant of one with every variant of the other, byte for byte).  Not on
#: sm90 or sm100: wgmma and tcgen05 accumulate differently from ``mma.sync``, so
#: there a mix per shape would make a row's value depend on the batch it came in.
_COMPANION_LANE: Dict[str, str] = {
    "sm120_fp8_tma": "sm89_fp8_mma",
}

#: The K elements one fp8 ``mma.sync`` adds to the fp32 accumulator (16x8x32).
#:
#: An fp8 sum's rounding depends on which elements share a step, so "every tile
#: sums in K order" holds only for tiles that also cut K into the *same* steps.
#: At a K of whole steps every kernel does.  At ``K % 32 == 16`` -- the operand
#: contract is ``K % 16`` -- the remainder has to go somewhere, and where it goes
#: differs:
#:
#: * a 2.x tile takes it **first**: its leading K tile holds ``K % block_k``
#:   elements, so the steps after it start at that offset.  A 64-deep and a
#:   128-deep tile then agree when the two remainders are the same number
#:   (``K % 128 < 64``) and differ when they are not: 13 to 68 of 67 M outputs
#:   in the last bit at K = 80, 112, 208, 240 and 336, measured, and none at
#:   K = 16, 48, 144, 176, 272, 304;
#: * the sm120 TMA kernel takes it **last**, so it differs from every 2.x tile:
#:   91 to 1417 of 67 M outputs at K = 144 to 1040.
#:
#: Rare enough to pass any tolerance and exactly the batch dependence a row must
#: not have -- M picks the tile -- so :func:`serves_shape` hands such a K to one
#: class of tile only.
COMPANION_K_STEP = 32


def _remainder_refusal(cfg: "AnyScaledMmConfig", k: int) -> Optional[str]:
    """Why *cfg* may not serve depth *k* beside the other tiles of its call, or ``None``.

    Only fp8 at a K of part MMA steps is ever refused (:data:`COMPANION_K_STEP`;
    int8 accumulates exactly).  There the tiles that serve are the ones that
    place the remainder as the lane's deepest ``mma.sync`` K tile does
    (:data:`_FP8_REMAINDER_K_TILE`): every 128-deep 2.x tile, a 64-deep one
    while ``K % 128 < 64``, and no tile of a native lane that serves beside them.
    A native lane that serves alone (sm90, sm100) has one K-tile depth, so all
    of its tiles agree and none is refused.
    """
    k = int(k)
    if isinstance(cfg, ScaledGemvConfig) or not cfg.fp8 or k % COMPANION_K_STEP == 0:
        return None
    if cfg.lane in _COMPANION_LANE:
        return f"is a native tile and K={k} is not a multiple of {COMPANION_K_STEP}"
    if is_native_lane_id(cfg.lane) or k % cfg.block_k == k % _FP8_REMAINDER_K_TILE:
        return None
    return (
        f"is {cfg.block_k} deep and K={k} leaves it another remainder than a "
        f"{_FP8_REMAINDER_K_TILE}-deep tile"
    )


def serves_shape(cfg: "AnyScaledMmConfig", k: int) -> bool:
    """Whether *cfg* may serve a GEMM of depth *k*.

    The tiles one call may be served with must compute the same bits, or a row's
    value follows the M that picked its tile.  This is the predicate that keeps
    them to such a set (:func:`_remainder_refusal`); the shape heuristic, a
    tuning entry and the tuner's candidates all ask it.
    """
    return _remainder_refusal(cfg, k) is None


#: The compute capabilities a native lane runs on, where narrower than its SM
#: family.  tcgen05 ``kind::i8`` is enabled by CUTLASS for ``sm_100a`` /
#: ``sm_101a`` / ``sm_110a`` only -- not for the ``sm_100f`` family target the
#: rest of the sm100 family builds with (``oasr.jit.core._GENCODE_TARGET``) --
#: so an int8 kernel built for the family has no int8 MMA at all, and B300
#: (10.3), which the family also covers, has none to build for.  Checked on the
#: generated PTX: ``kind::i8`` under ``sm_100a``, nothing under ``sm_100f``.
_NATIVE_CAPABILITIES: Dict[Tuple[int, str], Tuple[Tuple[int, int], ...]] = {
    (100, "int8"): ((10, 0),),
}

#: The gencode target of a native module, where it is not its family's default.
_NATIVE_GENCODE: Dict[Tuple[int, str], str] = {
    (100, "int8"): "100a",
}

#: N alignment of the quantizing (8-bit-output) launch: the native lanes store D
#: through TMA, whose rows are 16-byte aligned -- 16 one-byte elements.
NATIVE_QUANT_N_ALIGNMENT = 16

#: The epilogue's thread map partitions fp32 compute fragments, four per
#: access (``CutlassScaledMmKernel::kEpilogueElementsPerAccess``), so the
#: warp-coverage rule is evaluated at 32-bit elements, not the 16-bit output.
_EPILOGUE_ELEMENT_BITS = 32

#: Operand alignment: 16-byte int8 loads on K, 16-byte output stores on N.
K_ALIGNMENT = 16
N_ALIGNMENT = 8


@dataclass(frozen=True)
class ScaledMmConfig:
    """One CUTLASS 2.x 8-bit tile configuration."""

    block_m: int
    block_n: int
    block_k: int
    warp_m: int
    warp_n: int
    warp_k: int
    stages: int
    #: Stream-K decomposition: K iterations spread over every SM, int32 partials
    #: reduced through a workspace -- an exact integer sum, so the same bits as
    #: the data-parallel kernel.  Compile-time (a different kernel); the fp
    #: output only (a quantizing producer has a short K).  int8 only.
    stream_k: bool = False
    #: fp8 e4m3 operands (the Sm89 lane) instead of int8.
    fp8: bool = False

    @property
    def fmt(self) -> str:
        """The operand format, ``"int8"`` or ``"fp8"``."""
        return "fp8" if self.fp8 else "int8"

    @property
    def compile_name(self) -> str:
        return (
            f"b{self.block_m}x{self.block_n}x{self.block_k}_"
            f"w{self.warp_m}x{self.warp_n}x{self.warp_k}_s{self.stages}"
            + ("_sk" if self.stream_k else "")
            + ("_e4m3" if self.fp8 else "")
        )

    @property
    def tile(self) -> TileShape:
        return TileShape(
            self.block_m, self.block_n, self.block_k, self.warp_m, self.warp_n, self.warp_k
        )

    @property
    def lane(self) -> str:
        """The lane this config belongs to (its format's ``mma.sync`` lane)."""
        return LANE_ID[self.fmt]

    #: SMs one output tile occupies (the shape heuristic's wave arithmetic).
    sms_per_tile = 1


#: Native schedules and their C++ (``oasr::scaled_mm::NativeSchedule``) names.
_NATIVE_SCHEDULES = {
    90: {"pingpong": "kPingpong", "cooperative": "kCooperative"},
    100: {"1sm": "k1Sm", "2sm": "k2Sm"},
    120: {"pingpong": "kPingpong"},
}

_SCHEDULE_TAG = {"pingpong": "pp", "cooperative": "coop", "1sm": "1sm", "2sm": "2sm"}


@dataclass(frozen=True)
class NativeScaledMmConfig:
    """One native (CUTLASS 3.x) 8-bit tile configuration on sm90, sm100 or sm120.

    ``block_m`` is the MMA tile's M -- for the 2-SM sm100 schedule the CTA pair's
    combined extent.  ``schedule``: ``pingpong`` / ``cooperative`` (sm90),
    ``1sm`` / ``2sm`` (sm100), ``pingpong`` (sm120).  Data-parallel only: no
    Stream-K, no split-K.
    """

    sm: int
    block_m: int
    block_n: int
    cluster_m: int = 1
    cluster_n: int = 1
    schedule: str = "pingpong"
    block_k: int = 128
    #: fp8 e4m3 operands instead of int8.
    fp8: bool = False

    #: No Stream-K variant exists (the 2.x config's field, for one interface).
    stream_k = False

    @property
    def fmt(self) -> str:
        """The operand format, ``"int8"`` or ``"fp8"``."""
        return "fp8" if self.fp8 else "int8"

    @property
    def lane(self) -> str:
        return NATIVE_LANE_ID[(self.sm, self.fmt)]

    @property
    def compile_name(self) -> str:
        return (
            f"sm{self.sm}_b{self.block_m}x{self.block_n}x{self.block_k}_"
            f"c{self.cluster_m}x{self.cluster_n}_{_SCHEDULE_TAG[self.schedule]}"
            + ("_e4m3" if self.fp8 else "")
        )

    @property
    def cpp_schedule(self) -> str:
        """The ``NativeSchedule`` enumerator the rendered translation unit names."""
        return _NATIVE_SCHEDULES[self.sm][self.schedule]

    @property
    def sms_per_tile(self) -> int:
        return 2 if self.schedule == "2sm" else 1


@dataclass(frozen=True)
class ScaledGemvConfig:
    """An int8 lane's small-M variant (``include/oasr/scaled_mm/scaled_gemv.cuh``).

    ``rows`` x ``cols`` outputs per CTA, ``warps`` warps splitting K: the grid is
    ``N / cols`` CTAs however small M is, where a tiled kernel's output tiles
    number ``N / 64`` and each walks all of K.  ``dp4a`` into an exact int32 and the
    tiled epilogue's own functors, so it computes the tiled kernel's bits; it is
    one more production variant of the lane, picked by M (:func:`_select_int8`)
    or by a tuning entry.  int8 only: an fp8 accumulator's bits depend on order.

    ``sm`` names the lane it is built into: ``0`` for the ``mma.sync`` lane, else
    the SM family of a native int8 lane that carries it too
    (:data:`_NATIVE_GEMV_SM`).  The kernel is the same either way -- CUDA cores,
    no tensor-core generation -- but a lane's variants live in its own module
    and its own tuning entries, under names no other lane exports.
    """

    rows: int
    cols: int
    warps: int
    sm: int = 0

    #: Not a split of the tiled kernel's: no Stream-K variant, no fp8 one.
    stream_k = False
    fp8 = False
    sms_per_tile = 1

    @property
    def fmt(self) -> str:
        return "int8"

    @property
    def lane(self) -> str:
        return NATIVE_LANE_ID[(self.sm, "int8")] if self.sm else LANE_ID["int8"]

    @property
    def compile_name(self) -> str:
        prefix = f"sm{self.sm}_" if self.sm else ""
        return f"{prefix}gemv_r{self.rows}_c{self.cols}_w{self.warps}"

    # The shape the heuristic's CTA arithmetic reads (``_ctas``).
    @property
    def block_m(self) -> int:
        return self.rows

    @property
    def block_n(self) -> int:
        return self.cols


#: Any generation's config.
AnyScaledMmConfig = Union[ScaledMmConfig, NativeScaledMmConfig, ScaledGemvConfig]


#: The int8 data-parallel tiles.  A Conformer-width GEMM has K = 256: two to four
#: K tiles, so a CTA's pipeline prologue and its dequant/activation epilogue are
#: most of its life, and only a second CTA resident on the same SM overlaps them
#: with tensor-core work.  The shallow-K tiles are therefore sized for two or more
#: CTAs per SM (4 warps, <= 48 KiB of shared memory); the deep-K and the sparse
#: launch -- fewer CTAs than SMs, where a second CTA is never there -- take a
#: deeper pipeline instead.
_T16 = ScaledMmConfig(16, 64, 128, 16, 64, 64, 5)
_T64 = ScaledMmConfig(64, 64, 64, 32, 32, 64, 4)
_T64_DEEP_K = ScaledMmConfig(64, 64, 128, 32, 32, 128, 4)
_T64X128 = ScaledMmConfig(64, 128, 64, 32, 64, 64, 4)
_T128 = ScaledMmConfig(128, 128, 64, 64, 64, 64, 3)
_T128_SPARSE = ScaledMmConfig(128, 128, 64, 64, 64, 64, 4)
_T128X256 = ScaledMmConfig(128, 256, 64, 64, 64, 64, 3)

#: The data-parallel production set.  Each one also exports the int8-output
#: (quantizing) launcher.  Chosen from a sweep of 25 tiles over 23 shapes of five
#: architectures (U2++, Nemotron, whisper-tiny, whisper-large, Qwen2-7B; M = 1 to
#: 16384; the tuner's protocol, ``oasr.tune.build_scaled_mm.measure_case``) on an
#: RTX 5090, 2026-10-23: the best of these seven is within 0.6 % (geomean) of the
#: best of all 25.  The set it replaced was sized for one CTA per SM (3-5 stages):
#: on the Conformer widths above M = 256 its best tile was 1.13x slower than this
#: set's (geomean; up to 1.39x).
_PRODUCTION: Tuple[ScaledMmConfig, ...] = (
    _T16,
    _T64,
    _T64_DEEP_K,
    _T64X128,
    _T128,
    _T128_SPARSE,
    _T128X256,
)


@dataclass(frozen=True)
class _Rung:
    """One step of the int8 shape heuristic (:data:`_INT8_LADDER`)."""

    tile: ScaledMmConfig
    #: The rung serves when its tile launches at least this many CTAs per SM.
    min_ctas_per_sm: float
    #: The K range the rung serves, ``[min_k, max_k)``.
    min_k: int = 0
    max_k: Optional[int] = None
    #: Served instead when the tile's CTAs do not cover every SM once: with one
    #: CTA per SM, a deeper pipeline beats the second CTA that is never there.
    sparse: Optional[ScaledMmConfig] = None
    #: Skip the rung when its one-CTA-per-SM waves cost more than the next rung's
    #: two-per-SM tile would (:func:`_wide_tile_loses_the_tail`).
    wave_check: bool = False


#: The int8 shape heuristic, largest tile first: the first rung whose tile is less
#: than twice as tall as M (a taller one computes mostly padding rows) and launches
#: at least ``min_ctas_per_sm x num_sms`` CTAs serves, else :data:`_T16`.  The
#: thresholds are fitted to the sweep above; every leave-one-architecture-out fold
#: refits the same values.  Regret against the best of all 25 tiles: 0.9 % geomean,
#: worst 1.23x (the previous half-wave rule over the previous set: 5.4 %, worst
#: 1.47x; on the Conformer widths 0.5 % vs 7.4 %).
_INT8_LADDER: Tuple[_Rung, ...] = (
    _Rung(_T128X256, 0.5, min_k=2048, wave_check=True),
    _Rung(_T128, 0.5, sparse=_T128_SPARSE),
    _Rung(_T64X128, 0.5),
    _Rung(_T64_DEEP_K, 0.2, min_k=1024),
    _Rung(_T64, 0.25, max_k=1024),
)

#: The small-M (GEMV) variants of the int8 lane, :class:`ScaledGemvConfig`.  At a
#: decode step or a streaming chunk of an utterance or two the tiled kernel is
#: latency-bound: ``_T16`` launches ``N / 64`` CTAs, each walking all of K, so a
#: 512-wide layer reads its weight on 8 SMs.  Measured on an RTX 5090
#: (2026-12-01, graph-captured, the weight cold in L2; 14 shapes of the shipped
#: decoders -- Whisper-tiny / large-v3, Paraformer, Qwen2-7B -- at M = 1..16):
#: 1.03-2.2x the tiled kernel at M <= 2 on every shape, the same weight bandwidth
#: (~1.6 TB/s) on the largest, and ahead at M <= 16 while N is narrow.
_GEMV_R1 = ScaledGemvConfig(1, 4, 4)
_GEMV_R1_DEEP = ScaledGemvConfig(1, 4, 8)
_GEMV_R2 = ScaledGemvConfig(2, 4, 8)
_GEMV_R4 = ScaledGemvConfig(4, 4, 8)
_GEMV_R4_WIDE = ScaledGemvConfig(4, 8, 8)
_GEMV_PRODUCTION: Tuple[ScaledGemvConfig, ...] = (
    _GEMV_R1,
    _GEMV_R1_DEEP,
    _GEMV_R2,
    _GEMV_R4,
    _GEMV_R4_WIDE,
)

#: Above this M the tiled kernel's 16-row tile is no longer mostly padding.
_GEMV_MAX_M = 16

#: The deepest K the GEMV's exact int32 dot product serves (``scaled_gemv.cuh``'s
#: ``kMaxK``: ``128 * 128 * K < 2**31`` at a multiple of 16).
_GEMV_MAX_K = 131056

#: ``OASR_SCALED_MM_GEMV=0`` (read once at import) keeps the shape heuristic off
#: the GEMV variants -- the A/B and rollback switch.  Numerics are unchanged
#: either way (every variant computes the same bits); a tuning entry that names a
#: GEMV variant still serves it.
_GEMV_ENABLED = os.environ.get("OASR_SCALED_MM_GEMV", "1").strip().lower() not in (
    "0",
    "off",
    "false",
    "no",
)


def _gemv_pick(m: int, n: int, k: int, num_sms: int) -> Optional[ScaledGemvConfig]:
    """The GEMV variant for ``[m, k] @ [n, k]ᵀ``, or ``None`` where the tiled kernel wins.

    The tiled kernel's grid at this M is ``ceil(m / 16) * n / 64`` CTAs; the GEMV
    wins while that lights a small part of the GPU (its weight is read by a few
    SMs, each walking K), and the deeper K is, the longer that walk -- while the
    GEMV's own cost grows with M (its rows re-read the weight from L2, its
    reduction is per output).  Fitted to the sweep above; at M <= 2 it is never
    slower.  A tuning entry overrides it per shape.
    """
    if not _GEMV_ENABLED or m > _GEMV_MAX_M or k > _GEMV_MAX_K:
        return None
    tiled = -(-m // 16) * -(-n // 64)  # _T16's CTAs at this M
    deep = k >= 4 * n
    if m <= 2:
        eligible = True
    elif m <= 4:
        eligible = 7 * tiled <= num_sms or deep
    elif m <= 8:
        eligible = 21 * tiled <= num_sms or (7 * tiled <= num_sms and deep)
    else:
        eligible = 21 * tiled <= num_sms and deep
    if not eligible:
        return None
    if m <= 2:
        return _GEMV_R1_DEEP if k >= 1024 else _GEMV_R1
    if m <= 4:
        if n * k >= 1 << 21:
            return _GEMV_R2
        return _GEMV_R1_DEEP if k >= 1024 else _GEMV_R1
    if m <= 8:
        if n * k >= 1 << 22:
            return _GEMV_R4_WIDE
        return _GEMV_R2 if k >= 1024 else _GEMV_R1
    return _GEMV_R4


#: The native int8 lanes that also build the GEMV variants (with ``sm`` set) and
#: serve small M with them.  wgmma's smallest tile is 64 rows, so at a decode step
#: or a one-utterance chunk it computes mostly padding, and the warp-specialized
#: TMA kernel has a fixed cost of ~3.6 us where the GEMV takes ~2.  Measured on an
#: H100 SXM (2026-12-05; graph-captured, the weight cold in L2; 18 Conformer,
#: Whisper and Qwen2-7B layer shapes, M = 1..16), :func:`_native_gemv_pick`
#: against the 64-row ping-pong tile the native heuristic takes there: 0.56x its
#: time at M = 1 (worst 0.85x), 0.62x at M = 2 (worst 0.87x), and 0.53-0.63x
#: where the bands take it at M = 3..16 (worst 0.68x) -- e.g. a 4096 x 11008
#: projection at M = 1 in 17 us instead of 27.  Every variant computes the native
#: kernel's bits.  sm100 is not measured: it keeps its native tiles at every M.
_NATIVE_GEMV_SM = frozenset({90})


def _native_gemv_pick(m: int, n: int, k: int, num_sms: int) -> Optional[ScaledGemvConfig]:
    """The GEMV variant a native int8 lane serves ``[m, k] @ [n, k]ᵀ`` with, or ``None``.

    :func:`_gemv_pick`'s bands, refit at M <= 2 on the H100: its 8-warp single-row
    variant (``_GEMV_R1_DEEP``, taken from K = 1024) lost to wgmma by up to 1.48x
    on a wide layer (N >= 5120) at M = 2, where each row's CTAs read the weight
    again.  One row takes the 4-warp ``_GEMV_R1``, two take ``_GEMV_R2``, which
    reads the weight once for both; neither lost on any shape.
    """
    pick = _gemv_pick(m, n, k, num_sms)
    if pick is None or m > 2:
        return pick
    return _GEMV_R1 if m == 1 else _GEMV_R2


#: The Stream-K variants.  Exact (the partials are int32), so a Stream-K choice
#: never changes a bit -- but it is a *measured* choice only: the shape heuristic
#: (:func:`select_config`) never picks one, a tuning entry may.  Measured on an
#: RTX 5090 against the best data-parallel tile (graph-captured, 2026-10-20):
#: 0.35-0.69x on every Conformer shape (K <= 2048 is 16 int8 K-tiles, too short
#: to amortise the barrier memset and the partial-tile fixup), 0.5-0.9x at
#: K = 4864-8192, parity at K = 16384 and 1.09-1.16x only at a 7B-size
#: down-projection (N=896, K=18944, M >= 256).  These two tiles were the best
#: Stream-K arm at small and at large M respectively; 32x64x128 and 64x128x128
#: never were.
_STREAMK_PRODUCTION: Tuple[ScaledMmConfig, ...] = (
    ScaledMmConfig(64, 64, 128, 64, 64, 64, 5, stream_k=True),
    ScaledMmConfig(128, 128, 64, 64, 64, 64, 5, stream_k=True),
)


#: The K-tile depth whose remainder placement serves an fp8 K of part MMA steps
#: (:func:`_remainder_refusal`): the deepest of the set below.  The 128-deep
#: tiles and not the 64-deep ones, because the three of them include the
#: small-M tiles: measured at such K against what the unrestricted heuristic
#: picked (42 points, N = 256-4096, RTX 5090, 2026-12-28), they cost nothing up
#: to M = 64, 1.03x at 256, 1.16x at 1024 and 1.3-1.4x from 4096 (worst 1.58x) --
#: their largest tile is 64 x 64 -- where the five 64-deep tiles would cost a
#: decode step 1.4x, and latency is what a streaming server is judged by.  No
#: shipped architecture has such a layer, so today the price is paid by none.
_FP8_REMAINDER_K_TILE = 128

#: The fp8 production set (fast accumulation, ``block_k == warp_k``: no K is
#: sliced across warps, so every tile sums in the same order -- see the module
#: docstring -- and, at a K of part MMA steps, only the tiles that also place
#: its remainder alike serve it: :func:`serves_shape`).  Chosen from a sweep of
#: 16 such tiles over 18 shapes (Conformer,
#: Whisper-large, Nemotron, Qwen2-7B; M from 1 to 16384) on an RTX 5090,
#: graph-captured, 2026-10-21: these eight are within 0.9 % of the best of all
#: sixteen at every point, and the shape heuristic below picks within 5 % of the
#: best of these eight on geometric mean (worst 1.56x at one mid-M point; a
#: tuning entry corrects such a shape).  Unlike int8, the 128-wide tiles rarely
#: win: at fp8's half-rate fp32 accumulation (GeForce) the 64x64 tile keeps
#: more CTAs per SM and is often fastest even at M = 16384.  No Stream-K.
_FP8_PRODUCTION: Tuple[ScaledMmConfig, ...] = (
    ScaledMmConfig(16, 64, 128, 16, 16, 128, 4, fp8=True),
    ScaledMmConfig(32, 64, 128, 16, 32, 128, 4, fp8=True),
    ScaledMmConfig(64, 64, 64, 32, 32, 64, 6, fp8=True),
    ScaledMmConfig(64, 64, 128, 32, 32, 128, 4, fp8=True),
    ScaledMmConfig(64, 128, 64, 32, 64, 64, 5, fp8=True),
    ScaledMmConfig(128, 64, 64, 64, 32, 64, 5, fp8=True),
    ScaledMmConfig(128, 128, 64, 64, 64, 64, 4, fp8=True),
    ScaledMmConfig(128, 256, 64, 64, 64, 64, 3, fp8=True),
)


def _buildable(cfg: Union[ScaledMmConfig, ScaledGemvConfig], sm: int) -> bool:
    if isinstance(cfg, ScaledGemvConfig):
        return not cfg.fp8  # dp4a and a few KiB of shared memory: every SM the lane serves
    limit = _SM_MAX_SMEM_BYTES.get(sm, 100 * 1024)
    if _smem_bytes(cfg.block_m, cfg.block_n, cfg.block_k, cfg.stages, dtype_bytes=1) > limit:
        return False
    if cfg.fp8 and (cfg.block_k != cfg.warp_k or cfg.stream_k):
        return False  # the summation order would depend on the tile
    return _epilogue_covers_warp(cfg.tile, element_bits=_EPILOGUE_ELEMENT_BITS)


#: The native production tiles, ``(block_m, block_n, cluster_m, cluster_n,
#: schedule)``, shared by both formats (``block_k`` is 128 throughout: one
#: 128-byte swizzle row of 8-bit operands, and on sm90 fp8 a divisor of the
#: 128-element promotion interval, so every tile sums in the same order).
#:
#: sm90: ping-pong at 64 rows, where most ASR GEMMs live (a decode step, a
#: streaming chunk, a short utterance) and the epilogue is a large share of a
#: shallow-K tile's life -- the other warpgroup's mainloop hides it; ping-pong at
#: 128 rows with a 2x1 cluster (TMA multicasts B to both CTAs) for mid M; and two
#: cooperative tiles for large M and N.  sm100: 1-SM tcgen05 tiles up to 128
#: rows, and 2-SM (CTA-pair) tiles of 256 rows for large M, each SM then loading
#: half of B.  **Not measured on either architecture** (see the module docstring).
#:
#: sm120 (fp8 only): two ping-pong tiles, **measured**.  Seventeen native
#: candidates -- 16 to 256 rows, 64 to 256 columns, ping-pong and cooperative, 64-
#: and 128-deep K tiles -- against the eight ``mma.sync`` tiles on 23 layer shapes
#: of five architectures (U2++, Whisper-tiny and -large, Nemotron, Qwen2-7B) at
#: M = 1 to 16384, with the tuner's protocol, on an RTX 5090 (2026-12-27).  A
#: native tile wins only on a large launch (:func:`_select_sm120_fp8`), and
#: there the better of these two is within 2 % of the best of all seventeen
#: (0.1 % geomean): cooperative, the 64-deep K tiles and the tiles under 64 rows
#: were never ahead.  Below that the ``mma.sync`` tiles serve
#: (:data:`_COMPANION_LANE`), so the lane needs no small tile of its own.
_NATIVE_TILES: Dict[int, Tuple[Tuple[int, int, int, int, str], ...]] = {
    90: (
        (64, 64, 1, 1, "pingpong"),
        (64, 128, 1, 1, "pingpong"),
        (64, 256, 1, 1, "pingpong"),
        (128, 128, 2, 1, "pingpong"),
        (128, 256, 2, 1, "cooperative"),
        (256, 128, 2, 1, "cooperative"),
    ),
    100: (
        (64, 64, 1, 1, "1sm"),
        (64, 128, 1, 1, "1sm"),
        (128, 128, 1, 1, "1sm"),
        (128, 256, 1, 1, "1sm"),
        (256, 128, 2, 1, "2sm"),
        (256, 256, 2, 1, "2sm"),
    ),
    120: (
        (64, 128, 1, 1, "pingpong"),
        (128, 128, 1, 1, "pingpong"),
    ),
}


def _native_buildable(cfg: NativeScaledMmConfig) -> bool:
    """Whether CUTLASS builds *cfg* -- ``CutlassScaledMmConfigNative``'s asserts, mirrored.

    One unbuildable variant fails its whole JIT module, so nothing that would
    trip an assert is ever rendered.
    """
    if cfg.schedule not in _NATIVE_SCHEDULES.get(cfg.sm, {}):
        return False
    if cfg.sm == 120:
        return _sm120_buildable(cfg)
    if cfg.block_k != 128 or cfg.block_n % 16 or cfg.block_n > 256:
        return False
    if cfg.schedule == "pingpong":
        return cfg.block_m in (64, 128)
    if cfg.schedule == "cooperative":
        return cfg.block_m % 128 == 0
    if cfg.schedule == "1sm":
        return cfg.block_m in (64, 128)
    # 2sm: a CTA pair over an even cluster M.  The 16-bit 2-SM TMA epilogue also
    # needs N <= 128 or N % 64 == 0 (sm100_builder.inl); this space's 2-SM tiles
    # (N = 128, 256) meet it, and the check keeps a new one honest.
    return (
        cfg.block_m in (128, 256)
        and cfg.cluster_m % 2 == 0
        and (cfg.block_n <= 128 or cfg.block_n % 64 == 0)
    )


#: Shared memory of an sm120 CTA (``cutlass::arch::sm120_smem_capacity_bytes``).
_SM120_SMEM_BYTES = 101376

#: What the sm120 predicate leaves of it for the epilogue: two 64 x 32 output
#: sub-tiles and the broadcast leaves' rows, 11 KiB at the widest tile.
_SM120_EPILOGUE_BYTES = 16 * 1024


def _sm120_buildable(cfg: NativeScaledMmConfig) -> bool:
    """``_native_buildable`` for sm120: the config's asserts and the builder's stage count.

    fp8, no cluster, a ping-pong tile of 64 or 128 rows with N in the epilogue's
    32-column sub-tiles.  And the mainloop asserts two pipeline stages of A and
    B in what the epilogue leaves of shared memory, which is what refuses
    128 x 256: 48 KiB of operands a stage, where 64 x 256 (40) and 128 x 128
    (32) fit two.
    """
    if not cfg.fp8 or (cfg.cluster_m, cfg.cluster_n) != (1, 1) or cfg.block_k != 128:
        return False
    if cfg.block_m not in (64, 128) or cfg.block_n % 32 or not 32 <= cfg.block_n <= 256:
        return False
    stage = (cfg.block_m + cfg.block_n) * cfg.block_k
    return 2 * stage + _SM120_EPILOGUE_BYTES <= _SM120_SMEM_BYTES


def _check_fmt(fmt: str) -> str:
    if fmt not in FORMATS:
        raise ValueError(f"scaled_mm operand format must be one of {FORMATS}, got {fmt!r}")
    return fmt


def lane_available(sm: int, fmt: str = "int8") -> bool:
    """Whether the *fmt* ``mma.sync`` lane serves *sm* at all."""
    return sm in _LANE_BY_SM[_check_fmt(fmt)]


def is_native_lane(sm: int, fmt: str = "int8") -> bool:
    """Whether the *fmt* ``mma.sync`` lane is *sm*'s native tensor-core path."""
    return _LANE_BY_SM[_check_fmt(fmt)].get(sm, False)


def _device_capability() -> Tuple[int, int]:
    """This process's compute capability (``OASR_CUDA_ARCH_LIST`` wins, as for the build)."""
    from .core import _get_cuda_arch

    major, minor = _get_cuda_arch()
    return int(major), int(minor)


def native_lane_available(sm: int, fmt: str = "int8") -> bool:
    """Whether *sm*'s native *fmt* lane exists and runs on this device.

    A family without one (everything but 90, 100 and, for fp8, 120) says no, and
    so does any family this device is not (nothing native runs here, so the
    default stays ``mma.sync``); so does int8 on an sm100-family device other
    than compute capability 10.0 (:data:`_NATIVE_CAPABILITIES`).
    """
    from .core import sm_family

    key = (int(sm), _check_fmt(fmt))
    if key not in NATIVE_LANE_ID:
        return False
    cap = _device_capability()
    if sm_family(*cap) != key[0]:
        return False
    caps = _NATIVE_CAPABILITIES.get(key)
    return caps is None or cap in caps


def default_lane(sm: int | None = None, fmt: str = "int8") -> str:
    """The lane an unqualified call runs on *sm*: the native one where it runs, else ``mma.sync``."""
    sm = _get_target_sm() if sm is None else int(sm)
    if native_lane_available(sm, fmt):
        return NATIVE_LANE_ID[(sm, fmt)]
    return LANE_ID[_check_fmt(fmt)]


def is_native_lane_id(lane: str) -> bool:
    """Whether *lane* names a native (CUTLASS 3.x) lane."""
    return lane in _NATIVE_LANE_KEY


def lane_format(lane: str) -> str:
    """The operand format a lane id serves."""
    if lane in _NATIVE_LANE_KEY:
        return _NATIVE_LANE_KEY[lane][1]
    for fmt, mma_lane in LANE_ID.items():
        if lane == mma_lane:
            return fmt
    raise ValueError(f"unknown scaled_mm lane {lane!r}")


def _resolve_lane(sm: int, fmt: str, lane: Optional[str]) -> str:
    """*lane*, or *sm*'s default, after checking it serves *fmt* on *sm*'s family.

    Naming a lane does not consult the device (a config space is a function of
    the family alone -- what rendering and the tests need); only the *default*
    asks whether the native lane runs here.
    """
    if lane is None:
        return default_lane(sm, fmt)
    if lane_format(lane) != fmt:
        raise ValueError(f"lane {lane!r} serves {lane_format(lane)}, not {fmt}")
    if lane in _NATIVE_LANE_KEY and _NATIVE_LANE_KEY[lane][0] != sm:
        raise ValueError(f"lane {lane!r} is sm{_NATIVE_LANE_KEY[lane][0]}'s, not sm{sm}'s")
    return lane


def companion_lane(lane: str) -> Optional[str]:
    """The ``mma.sync`` lane *lane* also serves with (:data:`_COMPANION_LANE`), or ``None``."""
    return _COMPANION_LANE.get(lane)


def served_lanes(sm: int | None = None, fmt: str = "int8") -> List[str]:
    """The lanes an unqualified *fmt* call on *sm* is served from: the default, then its companion.

    One lane everywhere but sm120 fp8, whose two each hold a module a server
    loads -- what an ahead-of-time build and a tuning prebuild must both compile.
    """
    sm = _get_target_sm() if sm is None else int(sm)
    lane = default_lane(sm, fmt)
    companion = _COMPANION_LANE.get(lane)
    return [lane] if companion is None else [lane, companion]


def quant_n_alignment(lane: str) -> int:
    """N alignment the fused quantizing launch of *lane* needs (the functional unfuses below it)."""
    return NATIVE_QUANT_N_ALIGNMENT if is_native_lane_id(lane) else N_ALIGNMENT


@functools.lru_cache(maxsize=None)
def _production_configs(sm: int, fmt: str, lane: str) -> Tuple[AnyScaledMmConfig, ...]:
    if is_native_lane_id(lane):
        native = tuple(
            NativeScaledMmConfig(sm, bm, bn, cm, cn, schedule, fp8=fmt == "fp8")
            for bm, bn, cm, cn, schedule in _NATIVE_TILES[sm]
        )
        gemv: Tuple[ScaledGemvConfig, ...] = ()
        if fmt == "int8" and sm in _NATIVE_GEMV_SM:
            gemv = tuple(replace(cfg, sm=sm) for cfg in _GEMV_PRODUCTION)
        return tuple(cfg for cfg in native if _native_buildable(cfg)) + gemv
    space: Tuple[Union[ScaledMmConfig, ScaledGemvConfig], ...] = (
        _FP8_PRODUCTION if fmt == "fp8" else _PRODUCTION + _GEMV_PRODUCTION + _STREAMK_PRODUCTION
    )
    return tuple(cfg for cfg in space if _buildable(cfg, sm))


def get_production_configs(
    sm: int | None = None, fmt: str = "int8", lane: Optional[str] = None
) -> Dict[str, AnyScaledMmConfig]:
    """``{compile_name: config}`` for every *fmt* production variant of *lane* on *sm*.

    *lane* defaults to :func:`default_lane` -- the native lane on a Hopper or
    Blackwell device (fp8 only on Blackwell GeForce), the ``mma.sync`` lane
    elsewhere.  A native lane with a companion is served from more than this
    set: :func:`selectable_configs`.
    """
    sm = _get_target_sm() if sm is None else int(sm)
    fmt = _check_fmt(fmt)
    lane = _resolve_lane(sm, fmt, lane)
    return {cfg.compile_name: cfg for cfg in _production_configs(sm, fmt, lane)}


def selectable_configs(
    sm: int | None = None, fmt: str = "int8", lane: Optional[str] = None
) -> Dict[str, AnyScaledMmConfig]:
    """``{compile_name: config}`` of every variant a call on *lane* may be served with.

    The lane's own production set (:func:`get_production_configs`, what its JIT
    module holds) and, where it keeps one, its companion lane's
    (:data:`_COMPANION_LANE`) -- the candidates the shape heuristic and a tuning
    entry choose among, and the ones a tuning build measures.  Each config still
    names the lane whose module exports it (``cfg.lane``).
    """
    sm = _get_target_sm() if sm is None else int(sm)
    fmt = _check_fmt(fmt)
    lane = _resolve_lane(sm, fmt, lane)
    configs = dict(get_production_configs(sm, fmt, lane))
    companion = _COMPANION_LANE.get(lane)
    if companion is not None:
        configs.update(get_production_configs(sm, fmt, companion))
    return configs


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    import torch

    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _ctas(m: int, n: int, cfg: AnyScaledMmConfig) -> int:
    return -(-m // cfg.block_m) * -(-n // cfg.block_n)


def _wide_tile_loses_the_tail(m: int, n: int, num_sms: int) -> bool:
    """Whether 128x256's waves cost more than 128x128's at this M and N.

    In units of one 128x128 tile at a whole SM: a 128x256 tile (one CTA per SM)
    is two units and every wave is paid in full; 128x128 runs two CTAs per SM,
    so a full wave is two units and a tail of at most one CTA per SM only one.
    188 tiles of 128x256 on 170 SMs are two waves -- four units -- where the same
    output in 376 tiles of 128x128 is three: 1.20-1.23x measured (U2++ ``w_2`` at
    M = 24000, Nemotron's at M = 6000), and the same shape of loss is the
    previous sweep's two worst 128x256 picks (1.12x, 1.15x).  A tie keeps the
    wider tile, whose operand reuse is worth more.
    """
    wide = 2 * -(-(-(-m // 128) * -(-n // 256)) // num_sms)
    tiles = -(-m // 128) * -(-n // 128)
    full, rem = divmod(tiles, 2 * num_sms)
    narrow = 2 * full + (0 if rem == 0 else (1 if rem <= num_sms else 2))
    return wide > narrow


def _select_int8(
    m: int, n: int, k: int, num_sms: int, built: Dict[str, AnyScaledMmConfig]
) -> Union[ScaledMmConfig, ScaledGemvConfig]:
    gemv = _gemv_pick(m, n, k, num_sms)
    if gemv is not None and gemv.compile_name in built:
        return gemv
    for rung in _INT8_LADDER:
        if k < rung.min_k or (rung.max_k is not None and k >= rung.max_k):
            continue
        if 2 * m <= rung.tile.block_m:
            continue
        ctas = _ctas(m, n, rung.tile)
        if ctas < rung.min_ctas_per_sm * num_sms:
            continue
        if rung.wave_check and _wide_tile_loses_the_tail(m, n, num_sms):
            continue
        pick = rung.sparse if rung.sparse is not None and ctas < num_sms else rung.tile
        if pick.compile_name in built:
            return pick
    return _T16


def _select_native(
    m: int, n: int, num_sms: int, built: Dict[str, AnyScaledMmConfig]
) -> AnyScaledMmConfig:
    """The native lanes' shape heuristic -- a starting point, **not fitted** to measurements.

    The largest tile (by area, then height) that is not mostly padding rows -- a
    tile above 64 rows at least twice as tall as M is skipped -- and that still
    launches half a wave (the fp8 ``mma.sync`` rule; a 2-SM tile occupies two
    SMs); else the smallest.  A measured tuning entry overrides it per shape; the
    int8 ``mma.sync`` ladder above is the model of what a fitted rule looks like.
    Only tensor-core tiles: a GEMV variant the lane also builds is
    :func:`_native_gemv_pick`'s to choose.
    """
    tiles = [c for c in built.values() if isinstance(c, NativeScaledMmConfig)]
    by_size = sorted(tiles, key=lambda c: (c.block_m * c.block_n, c.block_m), reverse=True)
    for cfg in by_size:
        if cfg.block_m > 64 and 2 * m <= cfg.block_m:
            continue
        if 2 * _ctas(m, n, cfg) * cfg.sms_per_tile >= num_sms:
            return cfg
    return by_size[-1]


#: The deepest K an sm120 TMA tile serves.  Its gain is the epilogue it hides
#: behind the other warpgroup's mainloop, a share of the tile's life that shrinks
#: as K grows: 14-18 % at K = 256-384, 9 % at 1024, 6 % at 1280, 3-5 % at
#: 3584-4096.  Past that it was measured on two layers only -- parity at K = 5120
#: (0.99-1.01x the best ``mma.sync`` tile) and 2.5 % at 18944 -- which is not
#: enough to carry the rule there.
_SM120_MAX_K = 4096

#: From this K the 128 x 128 tile is the larger launch's; at K = 256 it lost to
#: 64 x 128 at every M (a 128-row tile's epilogue is twice what the other
#: warpgroup's two K iterations cover).
_SM120_TALL_TILE_MIN_K = 384


def _select_sm120_fp8(
    m: int, n: int, k: int, num_sms: int, built: Dict[str, AnyScaledMmConfig]
) -> Optional[NativeScaledMmConfig]:
    """The sm120 TMA tile for ``[m, k] @ [n, k]ᵀ``, or ``None`` where ``mma.sync`` serves.

    A TMA tile is the persistent kernel's: an SM takes one output tile after
    another, and from the second on a tile's epilogue runs under the next one's
    mainloop.  That pays once every SM has several tiles to chain -- measured
    from 4.5 CTAs of the 64 x 128 tile per SM, 6.3 M outputs on the 170 SMs of an
    RTX 5090 -- and not before, where the warp-specialized launch's ~1.2 us of
    fixed cost is the larger share: the best of seventeen TMA candidates, 16-row
    tiles among them, took 1.3x the ``mma.sync`` tile's time at M <= 64 and 1.07x
    at M = 1024.  On the 57 measured points this serves, its pick is 0.91x the
    best ``mma.sync`` tile (geomean; never above 1.00x) and 0.85x the
    ``mma.sync`` heuristic's; a tuning entry decides a shape it gets wrong,
    either way, since both lanes' tiles are its to name.
    """
    tiles = sorted(
        (c for c in built.values() if isinstance(c, NativeScaledMmConfig)),
        key=lambda c: c.block_m * c.block_n,
    )
    wide, tall = tiles[0], tiles[-1]
    if not serves_shape(wide, k):
        return None  # the two lanes would round this K differently
    if k > _SM120_MAX_K or 2 * _ctas(m, n, wide) < 9 * num_sms:
        return None
    if k >= _SM120_TALL_TILE_MIN_K and _ctas(m, n, tall) >= 5 * num_sms:
        return tall
    return wide


@functools.lru_cache(maxsize=4096)
def _select(
    m: int, n: int, k: int, sm: int, num_sms: int, fmt: str = "int8", lane: Optional[str] = None
) -> AnyScaledMmConfig:
    lane = _resolve_lane(sm, fmt, lane)
    built = get_production_configs(sm, fmt, lane)
    if is_native_lane_id(lane):
        if fmt == "int8" and sm in _NATIVE_GEMV_SM:
            gemv = _native_gemv_pick(m, n, k, num_sms)
            if gemv is not None:
                return built[replace(gemv, sm=sm).compile_name]
        companion = _COMPANION_LANE.get(lane)
        if companion is not None:
            native = _select_sm120_fp8(m, n, k, num_sms, built)
            return native if native is not None else _select(m, n, k, sm, num_sms, fmt, companion)
        return _select_native(m, n, num_sms, built)
    if fmt == "int8":
        return _select_int8(m, n, k, num_sms, built)
    # fp8: the largest data-parallel tile that still launches half a wave of CTAs,
    # among the tiles that may serve this K beside each other (all of them when K
    # is whole MMA steps or leaves every tile one remainder).
    by_area = sorted(
        (c for c in built.values() if not c.stream_k and serves_shape(c, k)),
        key=lambda c: c.block_m * c.block_n,
        reverse=True,
    )
    for cfg in by_area:
        if 2 * _ctas(m, n, cfg) >= num_sms:
            return cfg
    return by_area[-1]


@functools.lru_cache(maxsize=1)
def _process_sm() -> int:
    """The SM family this process compiles the 8-bit modules for (resolved once).

    One family per process, as ``gen_scaled_mm_module`` renders one: re-asking
    the device on every call cost ~5.7 us, most of a selection.
    """
    return _get_target_sm()


@functools.lru_cache(maxsize=1)
def _process_num_sms() -> int:
    """The SM count the heuristic sizes its wave against when the caller names none."""
    import torch

    return _num_sms(torch.cuda.current_device())


def _heuristic(
    op: str, m: int, n: int, k: int, sm: int, num_sms: int, lane: str
) -> AnyScaledMmConfig:
    """The shape heuristic's pick for *op* on *lane*: what the tuning sentinel resolves to.

    :func:`_select`, except a quantizing launch a native tile could not store
    on a lane that keeps a companion: the 8-bit TMA store needs ``N % 16``,
    the companion's launcher fuses the quantize at ``N % 8``, and a native tile
    would run the unfused pair there -- a second launch and an fp round trip
    of the output through global memory.
    """
    fmt = op_format(op)
    cfg = _select(m, n, k, sm, num_sms, fmt, lane)
    companion = _COMPANION_LANE.get(lane)
    if companion is not None and is_quant_op(op) and n % quant_n_alignment(cfg.lane):
        return _select(m, n, k, sm, num_sms, fmt, companion)
    return cfg


def heuristic_config(
    m: int,
    n: int,
    k: int,
    sm: int | None = None,
    num_sms: int | None = None,
    fmt: str = "int8",
    lane: Optional[str] = None,
    op: Optional[str] = None,
) -> AnyScaledMmConfig:
    """The shape heuristic's pick, ignoring the tuning DB (what a build measures against).

    *op* names the launch where it matters (``scaled_mm_quant`` /
    ``scaled_mm_fp8_quant``: see :func:`_heuristic`); the fp-output one otherwise.
    """
    sm = _process_sm() if sm is None else int(sm)
    num_sms = _process_num_sms() if num_sms is None else int(num_sms)
    fmt = _check_fmt(fmt)
    if op is None:
        op = FORMAT_OPS[fmt][0]
    elif op_format(op) != fmt:
        raise ValueError(f"op {op!r} is a {op_format(op)} launch, not {fmt}")
    return _heuristic(op, int(m), int(n), int(k), sm, num_sms, _resolve_lane(sm, fmt, lane))


def select_config(
    m: int,
    n: int,
    k: int,
    sm: int | None = None,
    num_sms: int | None = None,
    fmt: str = "int8",
    lane: Optional[str] = None,
) -> AnyScaledMmConfig:
    """The *fmt* production variant of *lane* for a ``[m, k] @ [n, k]ᵀ`` problem.

    A measured tuning entry first (``scaled_mm|op=scaled_mm|N=..|K=..``, user tier
    then system tier, M rounded *up* to a region; see :func:`covering_tier`), else
    the shape heuristic -- never Stream-K (see ``_STREAMK_PRODUCTION``), which only
    a measured entry can name.  For int8 that is :data:`_INT8_LADDER` (the largest
    tile that fills enough of the GPU for its K, within 1 % of the best of 25
    tiles on five architectures' shapes); for fp8 the largest data-parallel tile
    that still launches at least half a wave of CTAs, else the smallest; for a
    native lane :func:`_select_native`, after the small-M GEMV where the lane
    builds one (:func:`_native_gemv_pick`); for sm120's, which keeps the fp8
    ``mma.sync`` lane as its companion, a TMA tile on a large launch and the
    ``mma.sync`` pick below it (:func:`_select_sm120_fp8`).  *lane* defaults to
    :func:`default_lane`; an entry naming a config of a lane that is neither it
    nor its companion is warned about once and skipped.

    A function of shape, device and the tuning-DB snapshot alone — never of
    capture state (AGENTS.md rule 11) — so an eager call and a graph replay of a
    shape run one kernel.  Memoised per ``(epoch, shape)``: the per-call cost is
    one dict lookup.
    """
    op = FORMAT_OPS[fmt][0]
    key = (_epoch(), op, m, n, k, sm, num_sms, lane)
    cfg = _MEMO.get(key)
    if cfg is None:
        cfg = _memoise(key, op, m, n, k, sm, num_sms, lane)
    return cfg


def select_quant_config(
    m: int,
    n: int,
    k: int,
    sm: int | None = None,
    num_sms: int | None = None,
    fmt: str = "int8",
    lane: Optional[str] = None,
) -> AnyScaledMmConfig:
    """The variant for a quantizing (8-bit-output) launch: data-parallel only.

    The producer of a GEMM chain (the FFN's ``w_1``) has a short K and a wide N,
    which is the data-parallel kernel's home; Stream-K is not built for it, so a
    tuning entry that names a Stream-K tile for ``op=scaled_mm_quant`` is warned
    about once and skipped.  Otherwise as :func:`select_config`, under its own
    signature key (the quantizing epilogue is measured separately).
    """
    op = FORMAT_OPS[fmt][1]
    key = (_epoch(), op, m, n, k, sm, num_sms, lane)
    cfg = _MEMO.get(key)
    if cfg is None:
        cfg = _memoise(key, op, m, n, k, sm, num_sms, lane)
    return cfg


def scaled_mm_func_name(cfg: AnyScaledMmConfig) -> str:
    """The TVM-FFI export name of a variant's fp16/bf16-output launcher."""
    return f"scaled_mm_{cfg.compile_name}"


def scaled_mm_quant_func_name(cfg: AnyScaledMmConfig) -> str:
    """The TVM-FFI export name of a data-parallel variant's 8-bit-output launcher."""
    if cfg.stream_k:
        raise ValueError(f"{cfg.compile_name}: Stream-K variants have no quantizing launcher")
    return f"scaled_mm_q8_{cfg.compile_name}"


#: The CUTLASS 2.x ``mma.sync`` lane of each format.  A tuning file records the
#: lane it was measured on (:func:`default_lane` when built); its entries name
#: configs of that lane, which another lane skips.
LANE_ID = {"int8": "sm80_int8_mma", "fp8": "sm89_fp8_mma"}

#: The int8 ``mma.sync`` lane's id.
SCALED_MM_LANE = LANE_ID["int8"]

#: The tuning-DB family a format's measured selections live in: one file per
#: format, each measured on its own lane.
TUNING_FAMILY = {"int8": "scaled_mm", "fp8": "scaled_mm_fp8"}

#: Per format, the census / tuning ops: the fp-output GEMM and its 8-bit-output
#: (quantizing) twin -- different epilogues, measured separately.
FORMAT_OPS = {
    "int8": ("scaled_mm", "scaled_mm_quant"),
    "fp8": ("scaled_mm_fp8", "scaled_mm_fp8_quant"),
}

_OP_FORMAT = {op: fmt for fmt, ops in FORMAT_OPS.items() for op in ops}


def op_format(op: str) -> str:
    """The operand format of a census / tuning op (``"int8"`` or ``"fp8"``)."""
    try:
        return _OP_FORMAT[op]
    except KeyError:
        raise ValueError(f"not a scaled_mm op: {op!r}") from None


def op_family(op: str) -> str:
    """The tuning-DB family a census / tuning op's entries live in."""
    return TUNING_FAMILY[op_format(op)]


def is_quant_op(op: str) -> bool:
    """Whether *op* is a quantizing (8-bit-output) launch."""
    return FORMAT_OPS[op_format(op)][1] == op


def config_id(cfg: AnyScaledMmConfig) -> str:
    """The id a tuning file stores a config under (its compile name)."""
    return cfg.compile_name


def config_to_params(cfg: AnyScaledMmConfig) -> Dict[str, object]:
    """A config as the explicit parameter dict a tuning file stores."""
    if isinstance(cfg, ScaledGemvConfig):
        return {
            "kind": "gemv",
            "lane": cfg.lane,
            "rows": cfg.rows,
            "cols": cfg.cols,
            "warps": cfg.warps,
        }
    if isinstance(cfg, NativeScaledMmConfig):
        return {
            "kind": "cutlass",
            "lane": cfg.lane,
            "tile": [cfg.block_m, cfg.block_n, cfg.block_k],
            "cluster": [cfg.cluster_m, cfg.cluster_n],
            "schedule": cfg.schedule,
        }
    return {
        "kind": "cutlass",
        "lane": LANE_ID[cfg.fmt],
        "tile": [cfg.block_m, cfg.block_n, cfg.block_k],
        "warp": [cfg.warp_m, cfg.warp_n, cfg.warp_k],
        "stages": cfg.stages,
        "stream_k": bool(cfg.stream_k),
    }


def config_from_params(params: Dict[str, object]) -> AnyScaledMmConfig:
    """Inverse of :func:`config_to_params`."""
    lanes = {lane: fmt for fmt, lane in LANE_ID.items()}
    lane = params.get("lane")
    if params.get("kind") == "gemv":
        gemv_lanes = {LANE_ID["int8"]: 0}
        gemv_lanes.update({NATIVE_LANE_ID[(sm, "int8")]: sm for sm in sorted(_NATIVE_GEMV_SM)})
        if lane not in gemv_lanes:
            raise ValueError(f"a gemv config belongs to one of {sorted(gemv_lanes)}: {params}")
        return ScaledGemvConfig(
            rows=int(params["rows"]),  # type: ignore[call-overload]
            cols=int(params["cols"]),  # type: ignore[call-overload]
            warps=int(params["warps"]),  # type: ignore[call-overload]
            sm=gemv_lanes[str(lane)],
        )
    if params.get("kind") == "cutlass" and lane in _NATIVE_LANE_KEY:
        sm, fmt = _NATIVE_LANE_KEY[str(lane)]
        tile = [int(v) for v in params["tile"]]  # type: ignore[attr-defined]
        cluster = [int(v) for v in params["cluster"]]  # type: ignore[attr-defined]
        return NativeScaledMmConfig(
            sm=sm,
            block_m=tile[0],
            block_n=tile[1],
            block_k=tile[2],
            cluster_m=cluster[0],
            cluster_n=cluster[1],
            schedule=str(params["schedule"]),
            fp8=fmt == "fp8",
        )
    if params.get("kind") != "cutlass" or lane not in lanes:
        known = sorted(lanes) + sorted(_NATIVE_LANE_KEY)
        raise ValueError(f"not a scaled_mm config ({known}): {params}")
    tile = [int(v) for v in params["tile"]]  # type: ignore[attr-defined]
    warp = [int(v) for v in params["warp"]]  # type: ignore[attr-defined]
    return ScaledMmConfig(
        block_m=tile[0],
        block_n=tile[1],
        block_k=tile[2],
        warp_m=warp[0],
        warp_n=warp[1],
        warp_k=warp[2],
        stages=int(params["stages"]),  # type: ignore[call-overload]
        stream_k=bool(params.get("stream_k", False)),
        fp8=lanes[str(params["lane"])] == "fp8",
    )


# =============================================================================
# The tuning-DB tier (oasr.tune.database): measured selections, then the heuristic
# =============================================================================
#
# ``oasr/tune/db/sm<family>/scaled_mm.json`` (system) and the user tier's file of
# the same name hold measured int8 selections keyed ``scaled_mm|op=<op>|N=<n>|K=<k>``,
# with M as the regions' dynamic axis, rounded *up* exactly as the GEMM family's
# are; ``scaled_mm_fp8.json`` holds the fp8 ones (``scaled_mm_fp8|op=scaled_mm_fp8...``).
# Every variant of a format computes the same bits (int8: an exact int32
# accumulator, Stream-K reducing int32 partials; fp8: one summation order for
# every tile), so an entry can only change speed, never a value.
#
# A region names a production config, or the ``"heuristic"`` sentinel: "measured,
# and the shape heuristic's own pick was the best within the noise here".  The
# build writes the sentinel rather than freezing the tile the heuristic happened
# to pick on the measuring card, so the entry follows the heuristic (and its SM
# count) wherever it is the right answer, and a signature where it always was is
# still *covered* -- what ``tuning.strict`` and ``ASREngine.tuning_report`` ask.

#: Every op a scaled_mm tuning file of either format keys.
SCALED_MM_OPS = FORMAT_OPS["int8"] + FORMAT_OPS["fp8"]

#: The config id (and ``{"kind": ...}``) of the "use the shape heuristic" sentinel.
HEURISTIC_ID = "heuristic"


def scaled_mm_sig_key(op: str, n: int, k: int) -> str:
    """The tuning-DB key of a scaled_mm static signature (in *op*'s format's family)."""
    from oasr.tune.database import sig_key

    return sig_key(op_family(op), op=op, N=int(n), K=int(k))


def choice_to_params(choice) -> Dict[str, object]:
    """A choice (a config or :data:`HEURISTIC_ID`) as a tuning file's parameter dict."""
    if choice == HEURISTIC_ID:
        return {"kind": HEURISTIC_ID}
    return config_to_params(choice)


def choice_from_params(params: Dict[str, object]):
    """Inverse of :func:`choice_to_params`: a :class:`ScaledMmConfig` or :data:`HEURISTIC_ID`."""
    if params.get("kind") == HEURISTIC_ID:
        return HEURISTIC_ID
    return config_from_params(params)


def scaled_mm_impl_hash() -> str:
    """Identity of the 8-bit GEMM implementation a tuning result measured.

    The template every variant is rendered from plus the family's headers.  A
    soft validator (``oasr.tune.database``): a change marks a tuning file stale
    -- re-measure -- without discarding it.
    """
    from oasr.tune.database import hash_paths

    paths = [
        env.OASR_TEMPLATE_DIR / "scaled_mm_cutlass_template.cu.jinja",
        env.OASR_TEMPLATE_DIR / "scaled_mm_cutlass_template_sm90.cu.jinja",
        env.OASR_TEMPLATE_DIR / "scaled_gemv_template.cu.jinja",
    ]
    family = env.OASR_INCLUDE_DIR / "oasr" / "scaled_mm"
    paths += sorted([*family.glob("*.h"), *family.glob("*.cuh")])
    return hash_paths(paths)


def _scaled_mm_soft_validators() -> Dict[str, object]:
    return {"impl_hash": scaled_mm_impl_hash()}


#: ``(region m_hi | None, config id, decoded choice | None)``; ``None`` = undecodable.
_Rule = Tuple[Optional[int], str, object]

#: ``(epoch, sm, family) -> [(tier, {(op, N, K): [rule, ...]}), ...]``, highest tier first.
_TIER_VIEWS: Dict[
    Tuple[int, int, str], List[Tuple[str, Dict[Tuple[str, int, int], List[_Rule]]]]
] = {}

#: ``(epoch, op, m, n, k, sm arg, num_sms arg, lane arg) -> config``: the per-call path.
_MEMO: Dict[tuple, AnyScaledMmConfig] = {}

#: A long-form or varlen workload has many distinct M; rebuilding one entry is
#: microseconds, so dropping the whole table on overflow beats tracking recency.
_MEMO_MAX = 8192

#: ``(tier, op, N, K, config id, sm)`` already warned about (unusable entry).
_UNUSABLE_WARNED: set = set()


def _decode(params: Optional[Dict[str, object]]):
    if params is None:
        return None
    try:
        return choice_from_params(params)
    except (KeyError, TypeError, ValueError):
        return None


def _table_from_file(tf, family: str) -> Dict[Tuple[str, int, int], List[_Rule]]:
    from oasr.tune.database import parse_sig_key

    table: Dict[Tuple[str, int, int], List[_Rule]] = {}
    decoded: Dict[str, object] = {}
    for key, entry in tf.entries.items():
        key_family, fields = parse_sig_key(key)
        op = fields.get("op")
        if (
            key_family != family
            or op not in SCALED_MM_OPS
            or op_family(op) != family
            or not entry.regions
        ):
            continue
        try:
            n, k = int(fields["N"]), int(fields["K"])
        except (KeyError, ValueError):
            continue
        rules: List[_Rule] = []
        for m_hi, cid in entry.regions:
            if cid not in decoded:
                decoded[cid] = _decode(tf.configs.get(cid))
            rules.append((m_hi, cid, decoded[cid]))
        table[(str(op), n, k)] = rules
    return table


def _tier_views(
    sm: int, family: str = "scaled_mm"
) -> List[Tuple[str, Dict[Tuple[str, int, int], List[_Rule]]]]:
    """The decoded user and system tables of *family* for arch family *sm*, this epoch."""
    from oasr.tune import database

    epoch = database.epoch()
    key = (epoch, int(sm), family)
    views = _TIER_VIEWS.get(key)
    if views is not None:
        return views
    views = [
        (tier, _table_from_file(tf, family)) for tier, tf in database.tiers(family, sm).ordered()
    ]
    for stale in [k for k in _TIER_VIEWS if k[0] != epoch]:
        del _TIER_VIEWS[stale]  # only the current epoch is ever consulted
    _TIER_VIEWS[key] = views
    return views


def _region(rules: List[_Rule], m: int) -> Optional[_Rule]:
    for rule in rules:
        if rule[0] is None or m <= rule[0]:
            return rule
    return None


def _unusable_reason(
    op: str, choice, sm: int, lane: Optional[str] = None, k: Optional[int] = None
) -> Optional[str]:
    """Why *choice* cannot be dispatched for *op* on *sm*'s *lane* (``None``: it can).

    *k* is the signature's depth where the caller has one: at an fp8 K of part
    MMA steps only the tiles that place its remainder alike serve
    (:func:`serves_shape`).
    """
    if choice == HEURISTIC_ID:
        return None
    if not isinstance(choice, (ScaledMmConfig, NativeScaledMmConfig, ScaledGemvConfig)):
        return "cannot be decoded as a scaled_mm config"
    fmt = op_format(op)
    if choice.fmt != fmt:
        return f"is a {choice.fmt} config, not {fmt}"
    lane = _resolve_lane(sm, fmt, lane)
    if choice.lane != lane and choice.lane != _COMPANION_LANE.get(lane):
        return f"belongs to lane {choice.lane}, not {lane}"
    if get_production_configs(sm, fmt, choice.lane).get(choice.compile_name) != choice:
        return f"is not in sm{sm}'s {choice.lane} production set"
    if is_quant_op(op) and choice.stream_k:
        return "is Stream-K, which the quantizing launcher does not build"
    return None if k is None else _remainder_refusal(choice, k)


def _note_unusable(tier: str, op: str, n: int, k: int, cid: str, reason: str, sm: int) -> None:
    """An entry named a config this process cannot serve: say so once, then fall through.

    Serving it would raise ``AttributeError: Module has no function`` at
    dispatch; skipping it silently would hide a tuning file that no longer
    matches the build.
    """
    wkey = (tier, op, n, k, cid, sm)
    if wkey in _UNUSABLE_WARNED:
        return
    _UNUSABLE_WARNED.add(wkey)
    logger.warning(
        "scaled_mm %s-tier entry for %s N=%d K=%d names %s, which %s; falling through",
        tier,
        op,
        n,
        k,
        cid,
        reason,
    )


def _lookup(op: str, m: int, n: int, k: int, sm: int, lane: Optional[str] = None):
    """``(tier, choice)`` of the first tier whose entry serves this shape on *lane*, or ``None``."""
    for tier, table in _tier_views(sm, op_family(op)):
        rules = table.get((op, n, k))
        if not rules:
            continue
        rule = _region(rules, m)
        if rule is None:  # above every bounded region: never measured there
            continue
        _, cid, choice = rule
        reason = _unusable_reason(op, choice, sm, lane, k)
        if reason is None:
            return tier, choice
        _note_unusable(tier, op, n, k, cid, reason, sm)
    return None


def _resolve(
    op: str, m: int, n: int, k: int, sm: int, num_sms: int, lane: str
) -> AnyScaledMmConfig:
    from oasr.tune.database import record_tier

    family = op_family(op)
    hit = _lookup(op, m, n, k, sm, lane)
    if hit is not None:
        tier, choice = hit
        record_tier(family, op, tier)
        if isinstance(choice, (ScaledMmConfig, NativeScaledMmConfig, ScaledGemvConfig)):
            return choice
    else:
        record_tier(family, op, "heuristic")
    return _heuristic(op, m, n, k, sm, num_sms, lane)  # no entry, or its heuristic sentinel


def _memoise(key: tuple, op: str, m, n, k, sm, num_sms, lane) -> AnyScaledMmConfig:
    sm_ = _process_sm() if sm is None else int(sm)
    num_sms_ = _process_num_sms() if num_sms is None else int(num_sms)
    lane_ = _resolve_lane(sm_, op_format(op), lane)
    cfg = _resolve(op, int(m), int(n), int(k), sm_, num_sms_, lane_)
    if len(_MEMO) >= _MEMO_MAX:
        _MEMO.clear()
    _MEMO[key] = cfg  # keyed by the epoch read *before* resolving: a racing reload strands it
    return cfg


def covering_tier(
    op: str, M: int, N: int, K: int, sm: int | None = None, lane: Optional[str] = None
) -> Optional[str]:
    """The tuning tier (``"user"`` / ``"system"``) that serves this shape, or ``None``.

    Covered means an entry exists for ``(op, N, K)``, one of its regions contains
    M, and the config it names can be dispatched here (a production config, or
    the heuristic sentinel) -- exactly what :func:`select_config` /
    :func:`select_quant_config` would serve from measured data.
    """
    if op not in SCALED_MM_OPS:
        return None
    sm = _process_sm() if sm is None else int(sm)
    hit = _lookup(op, int(M), int(N), int(K), sm, lane)
    return None if hit is None else hit[0]


def signature_tier(
    op: str, N: int, K: int, sm: int | None = None, lane: Optional[str] = None
) -> Optional[str]:
    """The highest tier with a servable entry for ``(op, N, K)`` at *some* M, or ``None``.

    What a per-layer report asks: a layer has a signature but no single M.
    """
    if op not in SCALED_MM_OPS:
        return None
    sm = _process_sm() if sm is None else int(sm)
    for tier, table in _tier_views(sm, op_family(op)):
        rules = table.get((op, int(N), int(K)))
        if rules and any(
            _unusable_reason(op, choice, sm, lane, int(K)) is None for _, _, choice in rules
        ):
            return tier
    return None


def _on_tuning_reload() -> None:
    _TIER_VIEWS.clear()
    _MEMO.clear()


def _register_with_tuning_db() -> Callable[[], int]:
    from oasr.tune import database

    for family in TUNING_FAMILY.values():
        database.register_soft_validator(family, _scaled_mm_soft_validators)
    database.register_reload_hook(_on_tuning_reload)
    return database.epoch


#: ``oasr.tune.database.epoch``, bound once: the per-call path runs no import statement.
_epoch: Callable[[], int] = _register_with_tuning_db()


def _render_variants(configs: Dict[str, AnyScaledMmConfig]) -> List:
    from .templates import render_template

    sm = _get_target_sm()
    paths = []
    for name, cfg in configs.items():
        if isinstance(cfg, NativeScaledMmConfig):
            paths.append(_render_native_variant(cfg))
            continue
        if isinstance(cfg, ScaledGemvConfig):
            paths.append(_render_gemv_variant(cfg, sm))
            continue
        variant = f"scaled_mm_sm{sm}_{name}"
        rendered = render_template(
            "scaled_mm_cutlass_template.cu.jinja",
            op_name=variant,
            config_type="CutlassScaledMmFp8Config" if cfg.fp8 else "CutlassScaledMmConfig",
            fp8=cfg.fp8,
            func_name=scaled_mm_func_name(cfg),
            tile_m=cfg.block_m,
            tile_n=cfg.block_n,
            tile_k=cfg.block_k,
            warp_m=cfg.warp_m,
            warp_n=cfg.warp_n,
            warp_k=cfg.warp_k,
            stages=cfg.stages,
            stream_k=cfg.stream_k,
            quant_func_name=None if cfg.stream_k else scaled_mm_quant_func_name(cfg),
            sm_version=sm,
        )
        paths.append(GeneratedSource(f"{variant}.cu", rendered))
    return paths


def _render_gemv_variant(cfg: ScaledGemvConfig, sm: int) -> GeneratedSource:
    from .templates import render_template

    variant = f"scaled_mm_{cfg.compile_name}" if cfg.sm else f"scaled_mm_sm{sm}_{cfg.compile_name}"
    rendered = render_template(
        "scaled_gemv_template.cu.jinja",
        op_name=variant,
        rows=cfg.rows,
        cols=cfg.cols,
        warps=cfg.warps,
        func_name=scaled_mm_func_name(cfg),
        quant_func_name=scaled_mm_quant_func_name(cfg),
        sm_version=sm,
    )
    return GeneratedSource(f"{variant}.cu", rendered)


def _render_native_variant(cfg: NativeScaledMmConfig) -> GeneratedSource:
    from .templates import render_template

    variant = f"scaled_mm_{cfg.compile_name}"
    rendered = render_template(
        "scaled_mm_cutlass_template_sm90.cu.jinja",
        op_name=variant,
        fp8=cfg.fp8,
        func_name=scaled_mm_func_name(cfg),
        quant_func_name=scaled_mm_quant_func_name(cfg),
        tile_m=cfg.block_m,
        tile_n=cfg.block_n,
        tile_k=cfg.block_k,
        cluster_m=cfg.cluster_m,
        cluster_n=cfg.cluster_n,
        schedule=cfg.cpp_schedule,
        sm_version=cfg.sm,
    )
    return GeneratedSource(f"{variant}.cu", rendered)


#: The JIT module of each format's ``mma.sync`` lane.
MODULE_NAME = {"int8": "scaled_mm", "fp8": "scaled_mm_fp8"}

#: The JIT module of each native lane.
NATIVE_MODULE_NAME = {
    "sm90_int8_wgmma": "scaled_mm_sm90",
    "sm90_fp8_wgmma": "scaled_mm_fp8_sm90",
    "sm100_int8_umma": "scaled_mm_sm100",
    "sm100_fp8_umma": "scaled_mm_fp8_sm100",
    "sm120_fp8_tma": "scaled_mm_fp8_sm120",
}


def module_name(fmt: str = "int8", lane: Optional[str] = None) -> str:
    """The JIT module that holds *lane*'s *fmt* variants (default: this device's lane)."""
    lane = _resolve_lane(_get_target_sm(), _check_fmt(fmt), lane)
    return NATIVE_MODULE_NAME[lane] if is_native_lane_id(lane) else MODULE_NAME[fmt]


def gen_scaled_mm_module(fmt: str = "int8", lane: Optional[str] = None) -> JitSpec:
    """JIT spec for every production *fmt* scaled-GEMM variant of *lane*, one TU each.

    *lane* defaults to :func:`default_lane`.  A native module is its own JIT
    module, so its variants and the ``mma.sync`` ones never share a library
    (CUTLASS's one-time statics are GNU-unique across ``.so`` files).  int8 on
    sm100 is built for ``sm_100a`` rather than the family target
    (:data:`_NATIVE_GENCODE`).
    """
    sm = _get_target_sm()
    fmt = _check_fmt(fmt)
    lane = _resolve_lane(sm, fmt, lane)
    sources = _render_variants(get_production_configs(sm, fmt, lane))
    gencode = _NATIVE_GENCODE.get(_NATIVE_LANE_KEY[lane]) if is_native_lane_id(lane) else None
    return gen_jit_spec(module_name(fmt, lane), sources, gencode_target=gencode)


def gen_scaled_mm_modules(fmt: str = "int8") -> List[JitSpec]:
    """The modules an unqualified *fmt* call is served from on this device (:func:`served_lanes`)."""
    return [gen_scaled_mm_module(fmt, lane) for lane in served_lanes(fmt=fmt)]


def gen_scaled_mm_fp8_modules() -> List[JitSpec]:
    """The fp8 modules a server loads (for the AOT list): none on an SM with no fp8 lane.

    The default lane's, and its companion lane's where it keeps one: on sm120 a
    call is served from either.
    """
    return gen_scaled_mm_modules("fp8") if lane_available(_get_target_sm(), "fp8") else []
