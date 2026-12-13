# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""The C++ CUTLASS/CuTe lane for fused multi-head attention.

Unlike :mod:`oasr.jit.attention` -- which wraps ``cutlass.cute.compile()`` for
the CuTeDSL kernel -- this is the repo's ordinary C++ JIT pipeline: Jinja
renders one translation unit per feature variant, ninja builds them into one
``.so`` per *cell*, and the result is cached on disk in ``~/.cache/oasr/jit``.

``oasr.jit.attention`` stays the arbiter that answers "which backend?"; this
module is one of the answers, and never imports it back.

Cells and variants
------------------
A **cell** is ``(target_sm, dtype, padded_head_dim)`` -- the axes that change
the shared-memory layouts, the swizzle and the MMA k-count, i.e. the ones a
single ``.so`` cannot span.  Inside a cell the **variants** are

    3 (none / causal / local) x 2 (bias) x 2 (dense / paged) = 12

and all of them go into that one module, because nvcc parallelises across
translation units but not within one (the reasoning is written out at
``oasr/jit/gemm.py:1000``).  Measured on this box: one variant compiles in
31-34 s, and 12 of them are a single ninja wave on 64 cores.  So a cell costs
about one variant's wall time, once, and then covers every shape that cell will
ever be asked for.  Beside them: four split-KV variants (``mask="none"``), and on
the architectures in :data:`DECODE_KERNEL_SM` the two (dense / paged) of the
CUDA-core single-query decode kernel (``include/oasr/attention/fmha_decode.h``),
which compile in seconds.

Everything else is deliberately **runtime**, not a compile-time axis:
``num_heads`` / ``num_kv_heads``, the page size, the window bounds, the
per-stream ``cache_seqlens`` and ``cache_seqstarts``, whether the input is
packed, and whether the bias is vectorisable.  Each of those would have
multiplied the variant count for a compare or two of saving.

The tile is not an axis at all: ``fmhaResolveTile`` is ``constexpr`` in
``include/oasr/attention/cutlass_fmha_configs.h``, so the kernel derives it and
:func:`resolve_config` below only *mirrors* it for routing.  The two are pinned
equal by ``tests/kernels/test_fmha_cpp.py``, against the C++ answer exported as
``fmha_resolved_config`` -- a mirror nobody checks is a mirror that drifts.
"""

from __future__ import annotations

import functools
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from . import arch_facts, env
from .core import GeneratedSource, JitSpec, _get_target_sm, gen_jit_spec
from .templates import render_template

__all__ = [
    "FmhaTile",
    "resolve_config",
    "config_supported",
    "gen_fmha_module",
    "gen_fmha_modules",
    "get_fmha_fn",
    "num_splits",
    "split_range",
    "fmha_coverage_report",
    "variant_symbol",
    "DECODE_KERNEL_SM",
    "decode_supported",
    "decode_num_splits",
    "clamp_decode_splits",
    "get_fmha_decode_fn",
    "resolve_config_kv8",
    "kv8_config_supported",
    "gen_fmha_kv8_module",
    "gen_fmha_kv8_modules",
    "get_fmha_kv8_fn",
    "SM90_HEAD_DIMS",
    "Sm90Tile",
    "sm90_tile",
    "sm90_cell_supported",
    "sm90_fit_bias",
    "sm90_lane_enabled",
    "sm90_tile_for",
    "sm90_ctas_per_sm",
    "sm90_clamp_splits",
    "sm90_single_query_splits",
    "sm90_splits",
    "sm90_variant_symbol",
    "gen_fmha_sm90_module",
    "gen_fmha_sm90_modules",
    "SM90_ROUTED_TILES",
    "SM90_TUNED_TILES",
    "sm90_shipped_tiles",
    "get_fmha_sm90_fn",
]

#: Architectures this lane compiles for.  sm_90 runs the same Ampere-class
#: collective (mma.sync and cp.async are both available on Hopper) under its own
#: shared-memory budget; it is here because it was measured against SDPA on an
#: H100 (:data:`oasr.jit.attention.CXX_PREFERRED_SM`).  sm_100 would run it too
#: but has no such measurement, and the right answer on both parts is a
#: wgmma/TMA (tcgen05) mainloop of their own.  The omission is counted in
#: :func:`fmha_coverage_report`, not hidden.
SUPPORTED_SM: Tuple[int, ...] = (80, 86, 89, 90, 120)

#: Opt-in shared memory per architecture, mirrored once for every C++ CuTe
#: family in :mod:`oasr.jit.arch_facts` (``oasr::smemCapacityForSm``).
_SMEM_CAPACITY = arch_facts.SMEM_CAPACITY
_MAX_STAGES = 3
_N_BLOCK_LADDER = (64, 32, 16)
_BLOCK_M = 64
_NUM_WARPS = 4

_DTYPES = {"float16": "cutlass::half_t", "bfloat16": "cutlass::bfloat16_t"}
_MASK_MODES = ("none", "causal", "local")

#: Dense and paged KV.  `page_size` is a *runtime* value inside each variant --
#: the loader walks a partial page -- so this axis is two entries, not one per
#: page size a caller might choose.
_PAGED_MODES: Tuple[bool, ...] = (False, True)

#: Split-KV (flash-decoding) is rendered for ``mask="none"`` only -- see the
#: header comment in ``csrc/templates/fmha_split_template.cu.jinja``.  Four
#: extra translation units per cell, which keeps a cell inside one ninja wave.
_SPLIT_MASK_MODES = ("none",)

#: Mirrors ``oasr::attention::kFmhaMaxSplits`` / ``kFmhaMinBlocksPerSplit``.
MAX_SPLITS = 16
MIN_BLOCKS_PER_SPLIT = 2
#: Mirrors ``kFmhaMinBlocksForSplit`` / ``kFmhaSplitMaxUtilPct`` /
#: ``kFmhaSplitDepthPerCta`` -- all *measured*, with the tables that produced
#: them in the C++ header.  They were re-derived after the combine pass was
#: rewritten: the old floor of 32 was measuring a combine that ran at 0.02
#: waves, not an intrinsic cost of splitting.
MIN_BLOCKS_FOR_SPLIT = 6
SPLIT_MAX_UTIL_PCT = 60
SPLIT_DEPTH_PER_CTA = 30

#: Architectures where a single-query decode step runs the CUDA-core decode
#: kernel (``include/oasr/attention/fmha_decode.h``) instead of the MMA
#: mainloop.  It merges its splits through a thread-block cluster, so it needs
#: sm_90+.  Measured on sm_120 (1.02-1.54x the MMA path's decode step with L2
#: rotated, up to 3.2x L2-warm) and on sm_90 (H100 80GB HBM3: 128 fp16 steps --
#: 6x64, 20x64, 32x128 and 28/4x128 heads, batch 1-64, T_k 128-4096, dense and
#: 16-frame pages, L2 flushed, arms interleaved -- 0.87x the MMA path's time in
#: geometric mean, 0.48x at best (long GQA caches), faster on 114 of 128; the
#: rest are 13-70 us steps at most 1.22x, short caches at head_dim 64).
#: Another joins when the same measurement has been made on it.
DECODE_KERNEL_SM: Tuple[int, ...] = (90, 120)
#: Mirrors ``kFmhaDecodeMaxSplits`` / ``kFmhaDecodeMaxHeadDim``.
DECODE_MAX_SPLITS = 8
DECODE_MAX_HEAD_DIM = 256
#: The decode split rule (:func:`decode_num_splits`), fitted on sm_120 over 284
#: shapes (6x64, 20x64 and 32x128 heads, batch 1-64, T_k 128-4096, full and
#: ragged rows, L2 rotated) against the best measured split: 0.6 % geomean
#: regret, 7 % worst.  Split while the unsplit grid fills less than this share
#: of the SMs ...
DECODE_FILL_PCT = 75
#: ... and the key range is at least this long ...
DECODE_MIN_KEYS_FOR_SPLIT = 384
#: ... giving every split at least this many keys.
DECODE_MIN_KEYS_PER_SPLIT = 128

_ARCH_UNDERSERVED: "Counter[int]" = Counter()
_REFUSED: "Counter[str]" = Counter()


@dataclass(frozen=True)
class FmhaTile:
    """What ``fmhaResolveTile`` chose, or ``valid=False`` if nothing fits."""

    valid: bool
    block_m: int
    block_n: int
    num_warps: int
    num_stages: int
    q_in_regs: bool
    smem_bytes: int


def padded_head_dim(head_dim: int) -> int:
    """Head dim rounded to the m16n8k16 k-stride, as the layouts allocate it."""
    return (head_dim + 31) // 32 * 32


#: Mirrors ``oasr::attention::fmhaSmemBudget`` (``oasr::smemBudgetForSm``).
smem_budget = arch_facts.smem_budget


def _smem_bytes(block_m: int, block_n: int, d_q: int, d_v: int, stages: int, elem: int) -> int:
    q = block_m * d_q * elem
    k = block_n * d_q * stages * elem
    v = block_n * d_v * stages * elem
    o = block_m * d_v * elem
    mainloop = q + k + v
    pad = max(0, o - v - k)
    return max(mainloop + pad, o)


@functools.lru_cache(maxsize=None)
def resolve_config(sm: int, elem_bits: int, head_dim: int) -> FmhaTile:
    """Mirror of ``oasr::attention::fmhaResolveTile``.

    Answers for *any* architecture from values alone -- no device, no compile.
    Pinned field-for-field against the C++ original by
    ``tests/kernels/test_fmha_cpp.py::TestTileSelectionAgrees``.
    """
    budget = smem_budget(sm)
    elem = elem_bits // 8
    d = padded_head_dim(head_dim)
    if budget <= 0 or head_dim <= 0 or elem <= 0:
        return FmhaTile(False, 0, 0, 0, 0, False, 0)
    for block_n in _N_BLOCK_LADDER:
        for stages in range(_MAX_STAGES, 0, -1):
            need = _smem_bytes(_BLOCK_M, block_n, d, d, stages, elem)
            if need <= budget:
                return FmhaTile(True, _BLOCK_M, block_n, _NUM_WARPS, stages, False, need)
    return FmhaTile(False, 0, 0, 0, 0, False, 0)


#: fp8 elements per 128-bit cp.async; mirrors ``kFmhaKv8ElemsPerLoad``.
KV8_ELEMS_PER_LOAD = 16


def _kv8_smem_bytes(block_m: int, block_n: int, d: int, stages: int, elem: int) -> int:
    """Mirror of ``oasr::attention::fmhaSmemBytesKv8`` (``head_dim_v == head_dim``)."""
    q = block_m * d * elem
    k8 = block_n * d * stages
    v8 = block_n * d * stages
    tile = block_n * d * elem
    scales = 2 * stages * block_n * 4
    o = block_m * d * elem
    mainloop = q + k8 + v8 + tile + scales
    pad = max(0, o - v8 - k8)
    return max(mainloop + pad, o)


def _kv8_covers(block_n: int, d: int, num_threads: int) -> bool:
    """Mirror of ``oasr::attention::fmhaKv8Covers``."""
    if d % KV8_ELEMS_PER_LOAD:
        return False
    per_row = d // KV8_ELEMS_PER_LOAD
    if num_threads % per_row:
        return False
    rows = num_threads // per_row
    return rows > 0 and block_n % rows == 0


@functools.lru_cache(maxsize=None)
def resolve_config_kv8(sm: int, elem_bits: int, head_dim: int) -> FmhaTile:
    """Mirror of ``oasr::attention::fmhaResolveTileKv8`` -- the fp8-KV variants' tile.

    Pinned against the C++ original by ``tests/kernels/test_fmha_kv8.py``.
    """
    budget = smem_budget(sm)
    elem = elem_bits // 8
    d = padded_head_dim(head_dim)
    if budget <= 0 or head_dim <= 0 or elem <= 0:
        return FmhaTile(False, 0, 0, 0, 0, False, 0)
    for block_n in _N_BLOCK_LADDER:
        if not _kv8_covers(block_n, d, _NUM_WARPS * 32):
            continue
        for stages in range(_MAX_STAGES, 0, -1):
            need = _kv8_smem_bytes(_BLOCK_M, block_n, d, stages, elem)
            if need <= budget:
                return FmhaTile(True, _BLOCK_M, block_n, _NUM_WARPS, stages, False, need)
    return FmhaTile(False, 0, 0, 0, 0, False, 0)


def kv8_config_supported(
    *,
    sm: int,
    dtype_str: str,
    head_dim: int,
    paged: bool = False,
    causal: bool = False,
    local: bool = False,
    has_bias: bool = False,
) -> bool:
    """Can the fp8-KV variants serve this shape?

    They are rendered for unmasked, bias-free reads of a cache -- an AR decode
    step and an AED's cross-attention -- dense or paged.  A causal, windowed or
    biased read over fp8 K/V has no caller (a prefill attends its own fresh
    K/V in the served dtype) and is refused here by name rather than routed
    anywhere else; :func:`kv8_refusal` says why.
    """
    return (
        kv8_refusal(
            sm=sm,
            dtype_str=dtype_str,
            head_dim=head_dim,
            paged=paged,
            causal=causal,
            local=local,
            has_bias=has_bias,
        )
        is None
    )


def kv8_refusal(
    *,
    sm: int,
    dtype_str: str,
    head_dim: int,
    paged: bool = False,
    causal: bool = False,
    local: bool = False,
    has_bias: bool = False,
) -> Optional[str]:
    """Why the fp8-KV variants cannot serve a shape, or ``None`` when they can."""
    del paged  # dense and paged are both rendered
    if dtype_str not in _DTYPES:
        return f"the query dtype must be float16 or bfloat16, got {dtype_str}"
    if sm not in SUPPORTED_SM:
        return f"the C++ attention lane is compiled for {SUPPORTED_SM}, not sm_{sm}"
    if causal or local:
        return "a causal or windowed read of an fp8 KV cache is not rendered"
    if has_bias:
        return "an additive bias over an fp8 KV cache is not rendered"
    if head_dim % KV8_ELEMS_PER_LOAD:
        return (
            f"head_dim {head_dim} is not a multiple of {KV8_ELEMS_PER_LOAD} (one fp8 128-bit load)"
        )
    if not resolve_config_kv8(sm, 16, head_dim).valid:
        return (
            f"no fp8-KV tile fits sm_{sm} at head_dim {head_dim} "
            f"(padded {padded_head_dim(head_dim)}: the gather covers padded 32/64/128/256)"
        )
    return None


def config_supported(
    *,
    sm: int,
    dtype_str: str,
    head_dim: int,
    paged: bool = False,
    causal: bool = False,
    local: bool = False,
) -> bool:
    """Can this lane serve the shape?  Asked before anything is built.

    Two questions, and either "no" is a "no": does a tile fit the architecture's
    shared memory, and is the variant one this lane actually renders?  Answering
    only the first would route a caller to a symbol that does not exist.
    """
    if dtype_str not in _DTYPES:
        return False
    if sm not in SUPPORTED_SM:
        if sm in _SMEM_CAPACITY:
            _ARCH_UNDERSERVED[sm] += 1
        return False
    if head_dim % 8 != 0:
        _REFUSED["head_dim not a multiple of the 128-bit load width"] += 1
        return False
    if causal and local:
        return False
    if paged not in _PAGED_MODES:
        _REFUSED["paged KV (phase 2)"] += 1
        return False
    tile = resolve_config(sm, 16, head_dim)
    if not tile.valid:
        _REFUSED[f"head_dim {head_dim} overflows sm_{sm}'s shared memory"] += 1
        return False
    return True


_ceildiv = arch_facts.ceil_div  # mirrors ``oasr::tileCeilDiv``


def _split_eligible(s: int, n_blocks: int) -> bool:
    """Mirror of ``oasr::attention::fmhaSplitEligible``.

    With 16 K tiles a 5-way split hands out ``ceil(16/5) = 4`` tiles just as a
    4-way one does, so the fifth CTA set removes no work from the critical path
    and is pure combine cost.
    """
    return s <= 1 or _ceildiv(n_blocks, s) != _ceildiv(n_blocks, s - 1)


def num_splits(cta_count: int, n_blocks: int, num_sms: int) -> int:
    """Mirror of ``oasr::attention::fmhaNumSplits``.

    A pure function of ``(shape, SM count)`` and **nothing else** -- in
    particular not of CUDA-graph capture state (``AGENTS.md`` rule 11).
    Splitting changes the order the fp32 partials are summed, so an answer that
    differed under capture would make a replayed graph produce different
    numbers than eager, and a one-ulp difference in attention has changed a
    decoded token in this repo before.

    Pinned against the C++ original by ``tests/kernels/test_fmha_cpp.py``.
    """
    if cta_count <= 0 or n_blocks <= 0 or num_sms <= 0:
        return 1
    if n_blocks < MIN_BLOCKS_FOR_SPLIT:
        return 1
    # Utilisation of the unsplit grid, ``waves / ceil(waves)``.  Not raw CTA
    # count: on 170 SMs, 128 CTAs is one 75 %-full wave and splitting loses,
    # while 192 CTAs is a full wave plus a 13 %-full one and splitting wins.
    if 100 * cta_count > SPLIT_MAX_UTIL_PCT * num_sms * _ceildiv(cta_count, num_sms):
        return 1
    if n_blocks * num_sms < SPLIT_DEPTH_PER_CTA * cta_count:
        return 1
    hi = min(MAX_SPLITS, num_sms, n_blocks // MIN_BLOCKS_PER_SPLIT)
    if hi < 2:
        return 1

    # Integer arithmetic, matching the C++ original exactly: the efficiency
    # test is a ratio, and evaluating it in float here and in double there can
    # land the two on opposite sides of a tie.
    def _ab(s: int) -> Tuple[int, int]:
        a = cta_count * s
        return a, num_sms * _ceildiv(a, num_sms)

    am, bm = _ab(1)
    for s in range(2, hi + 1):
        if not _split_eligible(s, n_blocks):
            continue
        a, b = _ab(s)
        if a * bm > am * b:
            am, bm = a, b
    for s in range(1, hi + 1):
        if not _split_eligible(s, n_blocks):
            continue
        a, b = _ab(s)
        if 100 * a * bm >= 85 * am * b:
            return s
    return 1


def split_range(n_block_min: int, n_block_max: int, split_idx: int, splits: int):
    """Mirror of ``oasr::attention::fmhaSplitRange``."""
    total = n_block_max - n_block_min
    if total <= 0 or splits <= 1:
        return (n_block_min, n_block_max)
    per = -(-total // splits)
    lo = min(n_block_min + split_idx * per, n_block_max)
    return (lo, min(lo + per, n_block_max))


def _decode_buildable(sm: int, dtype_str: str, head_dim: int) -> bool:
    """Can this cell carry the decode kernel at all (its cluster merge needs sm_90+)?

    Deliberately separate from :func:`decode_supported`: what a cell *contains*
    must not depend on what is *routed*, or a cell built while routing is off (a
    test naming the MMA path) is cached without the decode symbols, and every
    later decode call in the process fails to find them.
    """
    return (
        sm >= 90
        and sm in SUPPORTED_SM
        and dtype_str in _DTYPES
        and head_dim % 8 == 0
        and padded_head_dim(head_dim) <= DECODE_MAX_HEAD_DIM
    )


def decode_supported(*, sm: int, dtype_str: str, head_dim: int) -> bool:
    """Does a single-query decode step of this shape take the decode kernel?

    The caller has established the rest: one query row, no bias, no mask but the
    key window (``oasr.functionals.attention._call_cxx``).
    """
    return sm in DECODE_KERNEL_SM and _decode_buildable(sm, dtype_str, head_dim)


def decode_num_splits(cta_count: int, t_k: int, num_sms: int) -> int:
    """How many ways the decode kernel cuts a step's key range.

    ``cta_count`` is ``batch * num_heads`` (one CTA per query head and row),
    ``t_k`` the key extent of the call's *shape* -- the table width for a paged
    call -- never the per-row lengths, which are data.  A pure function of shape
    and SM count, never of CUDA-graph capture state (``AGENTS.md`` rule 11): the
    split count fixes the order the partials are merged in.

    Split while the unsplit grid fills less than ``DECODE_FILL_PCT`` % of the
    SMs and the range is at least ``DECODE_MIN_KEYS_FOR_SPLIT`` keys, to the
    count that fills that share, each split at least
    ``DECODE_MIN_KEYS_PER_SPLIT`` keys, at most ``DECODE_MAX_SPLITS``.  Integer
    arithmetic, so the answer is exact.
    """
    if cta_count <= 0 or num_sms <= 0 or t_k < DECODE_MIN_KEYS_FOR_SPLIT:
        return 1
    if 100 * cta_count >= DECODE_FILL_PCT * num_sms:
        return 1
    want = -(-(DECODE_FILL_PCT * num_sms) // (100 * cta_count))
    return max(1, min(want, t_k // DECODE_MIN_KEYS_PER_SPLIT, DECODE_MAX_SPLITS))


def clamp_decode_splits(splits: int, t_k: int) -> int:
    """A requested decode split count cut to what this key range can use.

    A measured setting (an ``fmha`` table's ``cxx_s{n}``) means the same thing
    on both of the lane's kernels: at most ``n`` splits, each at least
    ``DECODE_MIN_KEYS_PER_SPLIT`` keys -- the MMA path's two-K-tile floor -- and
    no more than the cluster holds.
    """
    return max(1, min(int(splits), DECODE_MAX_SPLITS, t_k // DECODE_MIN_KEYS_PER_SPLIT))


def _mask_mode(causal: bool, local: bool) -> str:
    if local:
        return "local"
    return "causal" if causal else "none"


def variant_symbol(
    sm: int,
    dtype_str: str,
    head_dim: int,
    mask: str,
    has_bias: bool,
    paged: bool,
    varlen: bool = False,
    split: bool = False,
    decode: bool = False,
) -> str:
    """The exported name of one variant.

    Produced by exactly one function so the renderer and the loader cannot
    disagree about it.  ``varlen`` is a *suffix*, not a variant axis: packed and
    dense inputs run the same instantiation and differ only in the arguments
    the launcher builds, so the cell cost is unchanged.
    """
    d = padded_head_dim(head_dim)
    sym = (
        f"fmha_sm{sm}_{dtype_str}_d{d}_{mask}"
        f"_{'bias' if has_bias else 'nobias'}_{'paged' if paged else 'dense'}"
    )
    if decode:
        return f"fmha_sm{sm}_{dtype_str}_d{d}_decode_{'paged' if paged else 'dense'}"
    if split:
        return f"{sym}_split"
    return f"{sym}_varlen" if varlen else sym


def cell_name(sm: int, dtype_str: str, head_dim: int) -> str:
    return f"fmha_sm{sm}_{dtype_str}_d{padded_head_dim(head_dim)}"


def _variants() -> List[Tuple[str, bool, bool]]:
    return [
        (mask, has_bias, paged)
        for mask in _MASK_MODES
        for has_bias in (False, True)
        for paged in _PAGED_MODES
    ]


def _split_variants() -> List[Tuple[str, bool, bool]]:
    return [
        (mask, has_bias, paged)
        for mask in _SPLIT_MASK_MODES
        for has_bias in (False, True)
        for paged in _PAGED_MODES
    ]


@functools.lru_cache(maxsize=None)
def gen_fmha_module(sm: int, dtype_str: str, head_dim: int) -> JitSpec:
    """Render and describe one cell's translation units."""
    if dtype_str not in _DTYPES:
        raise ValueError(f"fmha: unsupported dtype {dtype_str!r}")
    d = padded_head_dim(head_dim)
    tile = resolve_config(sm, 16, head_dim)
    if not tile.valid:
        raise RuntimeError(
            f"fmha: no (K tile, ring depth) fits sm_{sm}'s {smem_budget(sm)} B of shared "
            f"memory at head_dim {head_dim} (padded {d})"
        )
    name = cell_name(sm, dtype_str, head_dim)
    sources: List = []
    for mask, has_bias, paged in _variants():
        func = variant_symbol(sm, dtype_str, head_dim, mask, has_bias, paged)
        rendered = render_template(
            "fmha_template.cu.jinja",
            func_name=func,
            sm_version=sm,
            dtype=dtype_str,
            cutlass_dtype=_DTYPES[dtype_str],
            head_dim=d,
            is_causal=(mask == "causal"),
            is_local=(mask == "local"),
            has_bias=has_bias,
            paged_kv=paged,
            hopper_ws=False,
        )
        sources.append(GeneratedSource(f"{func}.cu", rendered))
    for mask, has_bias, paged in _split_variants():
        func = variant_symbol(sm, dtype_str, head_dim, mask, has_bias, paged, split=True)
        rendered = render_template(
            "fmha_split_template.cu.jinja",
            func_name=func,
            sm_version=sm,
            dtype=dtype_str,
            cutlass_dtype=_DTYPES[dtype_str],
            head_dim=d,
            has_bias=has_bias,
            paged_kv=paged,
            hopper_ws=False,
        )
        sources.append(GeneratedSource(f"{func}.cu", rendered))
    if _decode_buildable(sm, dtype_str, head_dim):
        for paged in _PAGED_MODES:
            func = variant_symbol(sm, dtype_str, head_dim, "none", False, paged, decode=True)
            rendered = render_template(
                "fmha_decode_template.cu.jinja",
                func_name=func,
                sm_version=sm,
                dtype=dtype_str,
                cutlass_dtype=_DTYPES[dtype_str],
                head_dim=d,
                paged_kv=paged,
            )
            sources.append(GeneratedSource(f"{func}.cu", rendered))
    sources.append(env.OASR_CSRC_DIR / "fmha_jit_binding.cu")
    return gen_jit_spec(name, sources)


def gen_fmha_modules(cells: Optional[List[Tuple[str, int]]] = None) -> List[JitSpec]:
    """Specs for the AOT set: the ``(dtype, head_dim)`` cells shipped models reach.

    head_dim 64 covers Conformer, Zipformer's attention consumers and Whisper;
    128 covers Paraformer's SANM and the Qwen2-Audio decoder.
    """
    if cells is None:
        cells = [(dt, d) for dt in ("float16", "bfloat16") for d in (64, 128)]
    sm = _get_target_sm()
    if sm not in SUPPORTED_SM:
        return []
    return [gen_fmha_module(sm, dt, d) for dt, d in cells]


def kv8_variant_symbol(
    sm: int, dtype_str: str, head_dim: int, paged: bool, split: bool = False
) -> str:
    """The exported name of one fp8-KV variant."""
    d = padded_head_dim(head_dim)
    sym = f"fmha_kv8_sm{sm}_{dtype_str}_d{d}_{'paged' if paged else 'dense'}"
    return f"{sym}_split" if split else sym


def kv8_cell_name(sm: int, dtype_str: str, head_dim: int) -> str:
    return f"fmha_kv8_sm{sm}_{dtype_str}_d{padded_head_dim(head_dim)}"


@functools.lru_cache(maxsize=None)
def gen_fmha_kv8_module(sm: int, dtype_str: str, head_dim: int) -> JitSpec:
    """Render one fp8-KV cell: dense / paged x unsplit / split, four TUs.

    Its own ``.so`` rather than four more TUs in the served-dtype cell, so a
    process that never asks for fp8 KV never compiles it.  The two cells
    instantiate no template in common except the split combine, which has no
    one-time state for the loader to merge across libraries.
    """
    if dtype_str not in _DTYPES:
        raise ValueError(f"fmha_kv8: unsupported dtype {dtype_str!r}")
    d = padded_head_dim(head_dim)
    if not resolve_config_kv8(sm, 16, head_dim).valid:
        raise RuntimeError(f"fmha_kv8: no fp8-KV tile fits sm_{sm} at head_dim {head_dim}")
    sources: List = []
    for paged in _PAGED_MODES:
        for split in (False, True):
            func = kv8_variant_symbol(sm, dtype_str, head_dim, paged, split)
            rendered = render_template(
                "fmha_kv8_template.cu.jinja",
                func_name=func,
                sm_version=sm,
                dtype=dtype_str,
                cutlass_dtype=_DTYPES[dtype_str],
                head_dim=d,
                paged_kv=paged,
                split=split,
            )
            sources.append(GeneratedSource(f"{func}.cu", rendered))
    sources.append(env.OASR_CSRC_DIR / "fmha_jit_binding.cu")
    return gen_jit_spec(kv8_cell_name(sm, dtype_str, head_dim), sources)


def gen_fmha_kv8_modules(cells: Optional[List[Tuple[str, int]]] = None) -> List[JitSpec]:
    """AOT specs for the fp8-KV cells the shipped AR decoders read.

    head_dim 64 is Whisper's decoder (fp16), 128 the Qwen2-Audio LM (bf16); both
    dtypes of both, like :func:`gen_fmha_modules`.
    """
    if cells is None:
        cells = [(dt, d) for dt in ("float16", "bfloat16") for d in (64, 128)]
    sm = _get_target_sm()
    if sm not in SUPPORTED_SM:
        return []
    return [gen_fmha_kv8_module(sm, dt, d) for dt, d in cells]


@functools.lru_cache(maxsize=None)
def _kv8_cell_module(sm: int, dtype_str: str, head_dim: int):
    return gen_fmha_kv8_module(sm, dtype_str, head_dim).build_and_load()


def get_fmha_kv8_fn(
    *,
    dtype_str: str,
    head_dim: int,
    paged: bool = False,
    split: bool = False,
    sm: Optional[int] = None,
):
    """The bound launcher for one fp8-KV variant, building its cell on first use."""
    sm = _get_target_sm() if sm is None else sm
    module = _kv8_cell_module(sm, dtype_str, head_dim)
    return getattr(module, kv8_variant_symbol(sm, dtype_str, head_dim, paged, split))


@functools.lru_cache(maxsize=None)
def _cell_module(sm: int, dtype_str: str, head_dim: int):
    return gen_fmha_module(sm, dtype_str, head_dim).build_and_load()


@functools.lru_cache(maxsize=None)
def _cell_available(sm: int, dtype_str: str, head_dim: int) -> bool:
    """Did this cell build?

    Separate from :func:`_cell_module` because ``functools.lru_cache`` does not
    memoise exceptions -- a failing build behind a cached getter would re-invoke
    ninja on *every* call.
    """
    try:
        _cell_module(sm, dtype_str, head_dim)
        return True
    except Exception:  # noqa: BLE001 -- the caller decides whether to fall back
        _REFUSED[f"cell {cell_name(sm, dtype_str, head_dim)} failed to build"] += 1
        return False


def get_fmha_fn(
    *,
    dtype_str: str,
    head_dim: int,
    causal: bool = False,
    local: bool = False,
    has_bias: bool = False,
    paged: bool = False,
    varlen: bool = False,
    split: bool = False,
    sm: Optional[int] = None,
):
    """The bound launcher for one variant, building its cell on first use."""
    if varlen and paged:
        raise ValueError("fmha: packed inputs and a paged KV pool are mutually exclusive")
    if split and (varlen or causal or local):
        raise ValueError(
            "fmha: split-KV is rendered for unmasked dense/paged attention only "
            "(a top-left causal or windowed decode step has no long K range to split)"
        )
    sm = _get_target_sm() if sm is None else sm
    mask = _mask_mode(causal, local)
    module = _cell_module(sm, dtype_str, head_dim)
    return getattr(
        module, variant_symbol(sm, dtype_str, head_dim, mask, has_bias, paged, varlen, split)
    )


def get_fmha_decode_fn(
    *,
    dtype_str: str,
    head_dim: int,
    paged: bool = False,
    sm: Optional[int] = None,
):
    """The bound launcher of the decode kernel, building its cell on first use."""
    sm = _get_target_sm() if sm is None else sm
    if not _decode_buildable(sm, dtype_str, head_dim):
        raise ValueError(f"fmha: no decode kernel for sm_{sm} / {dtype_str} / head_dim {head_dim}")
    module = _cell_module(sm, dtype_str, head_dim)
    return getattr(
        module, variant_symbol(sm, dtype_str, head_dim, "none", False, paged, decode=True)
    )


# ---------------------------------------------------------------------------
# The Hopper lane (sm_90a): TMA + wgmma, warp-specialised, persistent
# ---------------------------------------------------------------------------
#
# A second cell beside the Ampere-class one on sm_90, not a replacement: it
# serves what TMA can address (head dims 64 and 128, 16-byte aligned bases and
# strides, pages of a multiple of 16 rows) and the Ampere-class cell keeps the
# rest -- packed varlen, an fp8 KV cache, other head dims.  The variant axes are
# the same 12 + 4 (split) as there; the decode kernel is not rendered here, it
# stays in the Ampere-class cell.  ``include/oasr/attention/
# fmha_launch_template_sm90.h`` holds the kernel side.

#: Padded head dims the Hopper lane is built for.
SM90_HEAD_DIMS: Tuple[int, ...] = (64, 128)
#: Rows per TMA box of a paged load: a page must hold a whole number of them.
SM90_PAGE_BOX_ROWS = 16


@dataclass(frozen=True)
class Sm90Tile:
    """Mirror of ``oasr::attention::fmhaSm90Tile``."""

    block_m: int
    block_n: int
    stages: int


def sm90_tile(head_dim: int) -> Sm90Tile:
    """The Hopper lane's tile for a head dim (padded)."""
    d = padded_head_dim(head_dim)
    return Sm90Tile(192, 128, 2) if d <= 64 else Sm90Tile(128, 128, 2)


def sm90_fit_bias(tile: Sm90Tile, head_dim: int, has_bias: bool) -> Sm90Tile:
    """Mirror of ``oasr::attention::fmhaSm90FitBias``: the tile a bias variant runs.

    At most 128 rows (the bias tile in registers spills three consumer
    warpgroups), and 64 key columns where the bias stages beside K would
    overflow shared memory.
    """
    if not has_bias:
        return tile
    m = min(tile.block_m, 128)
    d = padded_head_dim(head_dim)
    smem = (2 * m * d + 2 * tile.stages * tile.block_n * d + tile.stages * m * tile.block_n) * 2
    n = tile.block_n if smem + 2048 <= 227 * 1024 else 64
    return Sm90Tile(m, n, tile.stages)


def sm90_ctas_per_sm(head_dim: int, tile: Sm90Tile) -> int:
    """Mirror of the Hopper kernel's resident CTAs an SM (``kCtasPerSm``).

    Two for a one-warpgroup (64-row) tile at head dim 64
    (``FmhaKernelSm90::MinBlocksPerMultiprocessor``); one otherwise.  The
    persistent grid is this many CTAs an SM.
    """
    return 2 if tile.block_m == 64 and padded_head_dim(head_dim) <= 64 else 1


def sm90_single_query_splits(
    *, cta_count: int, T_k: int, head_dim: int, tile: Sm90Tile, num_sms: int
) -> int:
    """How many ways the Hopper lane cuts a single-query step's K range.

    :func:`num_splits`, with the machine counted in the persistent grid's CTA
    slots (``num_sms * sm90_ctas_per_sm``) rather than in SMs.  A head-dim-64
    single-query step runs two 64-row CTAs an SM, so 80-96 unsplit CTAs fill
    a third of the slots, not the 60-73 % of the SMs that made the SM-counted
    rule leave them unsplit: measured on H100 (paged, 16-row pages, bf16; 339
    shapes: 6, 8 and 20 heads at 64, 32 at 128, and 32/8, 28/4, 32/16
    grouped, batch 1-64, ``T_k`` 128-8192) that cost up to 1.25x against the
    CUDA-core decode kernel; counted in slots, the Hopper lane is 0.91x that
    kernel's time in geometric mean over the MHA shapes (1.15x worst, a 7.6 us
    step) and 0.49x over the grouped ones.

    ``cta_count`` is ``batch * kv_heads * m_blocks`` -- a grouped call's query
    heads are packed into the rows of one tile (``_call_cxx``).  A pure
    function of shape and SM count (rule 11).
    """
    n_blocks = -(-T_k // tile.block_n)
    return num_splits(cta_count, n_blocks, num_sms * sm90_ctas_per_sm(head_dim, tile))


def sm90_tile_for(
    head_dim: int,
    *,
    T_q: int,
    T_k: int,
    has_bias: bool,
    causal: bool,
    local: bool,
    batch_heads: int,
    num_sms: int,
) -> Sm90Tile:
    """The Hopper lane's tile for one call: a pure function of its shape.

    ``batch_heads`` is ``B * H`` (the query heads, packed or not) and
    ``num_sms`` the device's SM count: the rule counts the grid in waves.
    Measured on H100 (``docs/kernels.md`` § The Hopper lane):

    * 64 x 64 -- one consumer warpgroup, two CTAs an SM at head dim 64 -- for
      a bias (streaming and offline U2++, Nemotron) and a short query (a
      streaming chunk, a cross-attention, a packed decode step);
    * 64 x 64 for an unmasked call whose 64-row grid fits one wave of CTA
      slots and whose keys are no longer than 2048: under a wave, a bigger tile
      leaves SMs idle, and only a longer K walk earns them back by splitting
      (1.3-1.6x on few-head prefill at ``T_q`` 200-1500);
    * 64 x 64 for a causal or windowed head dim 64 longer than one 128-row
      tile (1.1-1.5x over 128 x 64: two CTAs an SM interleave their masked
      tiles); 128 x 64 for one up to 128 rows;
    * for a causal head dim 128, 64 x 64 while its equal-work tile pairs fit
      one wave, else 128 x 64 (two consumer warpgroups; 1.2-1.3x once the
      grid is full); a windowed one keeps 64 x 64;
    * unmasked head dim 64: 192 x 128 (three consumer warpgroups) for a long
      sequence -- split over its keys under one wave -- or, past one wave,
      128 x 128 where that needs no more waves (the 192-row grid's last would
      run part-empty); 128 x 64 below 257 rows;
    * unmasked head dim 128: 128 x 128 for long keys, 128 x 64 below 513.

    A causal or windowed call never takes a K tile wider than a bias call's
    64 columns, so a mask passed as a parameter and the same mask passed as an
    ``-inf`` bias walk the same K tiles and agree bit for bit
    (``test_fmha_cpp.py::TestMaskedInteriorSplit``).

    Never a function of anything but the shape and the SM count (rule 11):
    eager and a replayed graph pick the same kernel.

    It is also what an sm_90 ``fmha`` tuning file's ``auto`` stands for, and
    this file is hashed into that file's ``impl_hash``
    (``oasr.jit.attention_select.impl_hash``): change the rule and a table
    measured against the old one reports stale.  A tuned region overrides it
    per signature with a tile from :data:`SM90_TUNED_TILES`.
    """
    d = padded_head_dim(head_dim)
    small = Sm90Tile(64, 64, 2)
    if has_bias or T_q <= 64:
        return small
    sms = max(int(num_sms), 1)
    bh = max(int(batch_heads), 1)
    if causal or local:
        if d <= 64:
            return small if T_q > 128 else Sm90Tile(128, 64, 2)
        if local:
            return small
        # Causal tiles are scheduled in equal-work pairs, one CTA a pair.
        pairs = bh * _ceildiv(_ceildiv(T_q, 64), 2)
        return small if pairs <= sms else Sm90Tile(128, 64, 2)
    if T_k <= _SM90_ONE_WAVE_MAX_KEYS and bh * _ceildiv(T_q, 64) <= sms * sm90_ctas_per_sm(
        head_dim, small
    ):
        return small
    if d <= 64:
        if T_q <= 256:
            return Sm90Tile(128, 64, 2)
        # Under one wave the keys are split to fill the machine (`sm90_splits`),
        # which the bigger tile does at less cost; past it, take 128 rows where
        # they need no more waves than 192 (whose last would run part-empty).
        waves_192 = _ceildiv(bh * _ceildiv(T_q, 192), sms)
        waves_128 = _ceildiv(bh * _ceildiv(T_q, 128), sms)
        if waves_192 > 1 and waves_128 <= waves_192:
            return Sm90Tile(128, 128, 2)
        return Sm90Tile(192, 128, 2)
    return Sm90Tile(128, 128, 2) if T_k > 512 else Sm90Tile(128, 64, 2)


#: The longest key range for which an under-filled unmasked grid takes the
#: 64 x 64 tile: past it, a bigger tile split over the keys
#: (:func:`sm90_splits`) fills the machine at less cost.
_SM90_ONE_WAVE_MAX_KEYS = 2048


def sm90_splits(*, batch_heads: int, T_q: int, T_k: int, tile: Sm90Tile, num_sms: int) -> int:
    """How many ways the Hopper lane cuts an unmasked prefill's keys (1: not at all).

    :func:`num_splits` applied to the tile the Hopper kernel actually runs --
    not the Ampere-class tile the C++ lane's own count assumes, whose 64-row
    grid is up to three times the Hopper one's, so it left a 192-row grid at a
    quarter of a wave unsplit (head dim 64, one head, 6000 frames: 70.5 us
    there, 27.3 us split four ways).  Counted in SMs, as the rule was
    calibrated: counting the two CTA slots of a 64-row head-dim-64 tile split
    short key ranges that ran faster whole.
    """
    n_blocks = _ceildiv(T_k, tile.block_n)
    if n_blocks < SM90_MIN_BLOCKS_FOR_SPLIT:
        return 1
    return num_splits(batch_heads * _ceildiv(T_q, tile.block_m), n_blocks, num_sms)


#: The fewest K tiles a Hopper prefill splits (:func:`sm90_splits`): below it
#: the split variant's fp32 partials and their merge cost more than the idle
#: SMs they fill (a 384-key call at 64 x 64 ran 1.1-1.3x slower split three
#: ways than whole).  Twice the C++ lane's :data:`MIN_BLOCKS_FOR_SPLIT`.
SM90_MIN_BLOCKS_FOR_SPLIT = 12


def sm90_clamp_splits(splits: int, *, T_k: int, tile: Sm90Tile) -> int:
    """A measured split count cut to what the Hopper tile's K range can use."""
    n_blocks = _ceildiv(T_k, tile.block_n)
    return max(1, min(int(splits), MAX_SPLITS, n_blocks // MIN_BLOCKS_PER_SPLIT))


@functools.lru_cache(maxsize=1)
def sm90_lane_enabled() -> bool:
    """``OASR_FMHA_SM90``: ``0`` keeps sm_90 on the Ampere-class collective.

    Read once: like every ``OASR_*`` A/B switch it is set before the process
    starts.  Clear with ``sm90_lane_enabled.cache_clear()`` in a test.
    """
    import os

    value = os.environ.get("OASR_FMHA_SM90", "auto").strip().lower()
    if value not in ("auto", "1", "0"):
        raise ValueError(f"OASR_FMHA_SM90 must be auto, 1 or 0; got {value!r}")
    return value != "0"


def sm90_cell_supported(*, sm: int, dtype_str: str, head_dim: int) -> bool:
    """Is there a Hopper-lane cell for this (sm, dtype, head dim)?"""
    return sm == 90 and dtype_str in _DTYPES and padded_head_dim(head_dim) in SM90_HEAD_DIMS


def sm90_variant_symbol(
    dtype_str: str,
    head_dim: int,
    mask: str,
    has_bias: bool,
    paged: bool,
    split: bool = False,
) -> str:
    """The exported name of one Hopper-lane variant."""
    d = padded_head_dim(head_dim)
    sym = (
        f"fmha_ws_sm90_{dtype_str}_d{d}_{mask}"
        f"_{'bias' if has_bias else 'nobias'}_{'paged' if paged else 'dense'}"
    )
    return f"{sym}_split" if split else sym


def sm90_cell_name(dtype_str: str, head_dim: int) -> str:
    return f"fmha_ws_sm90_{dtype_str}_d{padded_head_dim(head_dim)}"


@functools.lru_cache(maxsize=None)
def gen_fmha_sm90_module(
    dtype_str: str,
    head_dim: int,
    tile: Optional[Tuple[int, int, int]] = None,
    defines: Tuple[str, ...] = (),
) -> JitSpec:
    """Render and describe the Hopper lane's cell for one (dtype, head dim).

    ``tile`` pins ``(block_m, block_n, stages)`` for a sweep; the cell name
    carries it, so a pinned cell never shadows the shipped one.
    """
    if not sm90_cell_supported(sm=90, dtype_str=dtype_str, head_dim=head_dim):
        raise ValueError(
            f"fmha: no Hopper-lane cell for {dtype_str} / head_dim {head_dim} "
            f"(padded head dims {SM90_HEAD_DIMS})"
        )
    d = padded_head_dim(head_dim)
    sources: List = []
    for mask, has_bias, paged in _variants():
        func = sm90_variant_symbol(dtype_str, head_dim, mask, has_bias, paged)
        rendered = render_template(
            "fmha_template.cu.jinja",
            func_name=func,
            sm_version=90,
            dtype=dtype_str,
            cutlass_dtype=_DTYPES[dtype_str],
            head_dim=d,
            is_causal=(mask == "causal"),
            is_local=(mask == "local"),
            has_bias=has_bias,
            paged_kv=paged,
            hopper_ws=True,
            sm90_tile=tile,
        )
        sources.append(GeneratedSource(f"{func}.cu", rendered))
    for mask, has_bias, paged in _split_variants():
        func = sm90_variant_symbol(dtype_str, head_dim, mask, has_bias, paged, split=True)
        rendered = render_template(
            "fmha_split_template.cu.jinja",
            func_name=func,
            sm_version=90,
            dtype=dtype_str,
            cutlass_dtype=_DTYPES[dtype_str],
            head_dim=d,
            has_bias=has_bias,
            paged_kv=paged,
            hopper_ws=True,
            sm90_tile=tile,
        )
        sources.append(GeneratedSource(f"{func}.cu", rendered))
    name = sm90_cell_name(dtype_str, head_dim)
    if tile is not None:
        name += "_m{}n{}s{}".format(*tile)
    for define in defines:  # experiment switches: part of the name, so never shadowing
        name += "_" + "".join(ch if ch.isalnum() else "_" for ch in define)
    return gen_jit_spec(name, sources, extra_cuda_cflags=[f"-D{x}" for x in defines])


#: Every tile ``sm90_tile_for`` can pick, per head dim: what an AOT build
#: compiles, so no routed call JIT-compiles a cell on first use.
SM90_ROUTED_TILES = {
    64: ((64, 64, 2), (128, 64, 2), (192, 128, 2), (128, 128, 2)),
    128: ((64, 64, 2), (128, 64, 2), (128, 128, 2)),
}

#: The tiles ``oasr tune build --family fmha`` measures for the Hopper lane, per
#: head dim: one to three consumer warpgroups (64 / 128 / 192 rows) by 64 or 128
#: key columns, two K/V stages -- the combinations that fit shared memory and
#: whose unmasked variants keep their registers (ptxas, CUDA 13.0).  Left out:
#: head dim 64 at 64 x 128, whose single warpgroup runs two CTAs an SM at 128
#: registers and spills 240-296 bytes in every variant; and head dim 128 at
#: three warpgroups, which would hold a 64 x 128 fp32 output accumulator each at
#: the 160 registers a three-warpgroup split leaves.  Two kept tiles spill in
#: their masked variants only -- head dim 128 at 64 x 128 (causal, window:
#: 1008 bytes) and head dim 64 at 128 x 128 (window: ~890 bytes) -- and are
#: measured like any other.  A superset of :data:`SM90_ROUTED_TILES`.
SM90_TUNED_TILES: Dict[int, Tuple[Tuple[int, int, int], ...]] = {
    64: ((64, 64, 2), (128, 64, 2), (128, 128, 2), (192, 64, 2), (192, 128, 2)),
    128: ((64, 64, 2), (64, 128, 2), (128, 64, 2), (128, 128, 2)),
}


def sm90_shipped_tiles() -> Dict[int, set]:
    """``{head dim: {tile}}`` the shipped sm_90 ``fmha`` tuning file names.

    Read from the file, not hand-listed, so an AOT build compiles exactly the
    cells a tuned dispatch can reach and a rebuilt table cannot leave one out.
    """
    import json

    from oasr.tune import database

    out: Dict[int, set] = {}
    path = database.system_dir() / "sm90" / "fmha.json"
    if not path.exists():
        return out
    data = json.loads(path.read_text())
    configs = data.get("configs", {})
    for key, entry in data.get("entries", {}).items():
        _, fields = database.parse_sig_key(key)
        d = padded_head_dim(int(fields.get("D", 0)))
        for _, cid in entry.get("regions", []):
            tile = configs.get(cid, {}).get("tile")
            if tile and d in SM90_HEAD_DIMS and tuple(tile) in SM90_TUNED_TILES[d]:
                out.setdefault(d, set()).add(tuple(tile))
    return out


def gen_fmha_sm90_modules(cells: Optional[List[Tuple[str, int]]] = None) -> List[JitSpec]:
    """AOT specs for the Hopper lane: one cell per routed tile and per tile the
    shipped tuning file names; empty unless the build targets sm_90."""
    if _get_target_sm() != 90:
        return []
    if cells is None:
        cells = [(dt, d) for dt in ("float16", "bfloat16") for d in SM90_HEAD_DIMS]
    shipped = sm90_shipped_tiles()
    specs = []
    for dt, d in cells:
        tiles = list(SM90_ROUTED_TILES[d])
        tiles += sorted(t for t in shipped.get(d, ()) if t not in tiles)
        specs += [gen_fmha_sm90_module(dt, d, tile) for tile in tiles]
    return specs


@functools.lru_cache(maxsize=None)
def _sm90_cell_module(
    dtype_str: str,
    head_dim: int,
    tile: Optional[Tuple[int, int, int]] = None,
    defines: Tuple[str, ...] = (),
):
    return gen_fmha_sm90_module(
        dtype_str, padded_head_dim(head_dim), tile, defines
    ).build_and_load()


@functools.lru_cache(maxsize=None)
def sm90_cell_available(dtype_str: str, head_dim: int) -> bool:
    """Did the Hopper cell build?  (Not memoised by the module getter: see
    :func:`_cell_available`.)"""
    try:
        _sm90_cell_module(dtype_str, head_dim)
        return True
    except Exception:  # noqa: BLE001 -- the caller falls back to the Ampere-class cell
        _REFUSED[f"cell {sm90_cell_name(dtype_str, head_dim)} failed to build"] += 1
        return False


def get_fmha_sm90_fn(
    *,
    dtype_str: str,
    head_dim: int,
    causal: bool = False,
    local: bool = False,
    has_bias: bool = False,
    paged: bool = False,
    split: bool = False,
    tile: Optional[Tuple[int, int, int]] = None,
    defines: Tuple[str, ...] = (),
):
    """The bound launcher of one Hopper-lane variant, building its cell on first use.

    ``tile`` and ``defines`` pin an experiment cell (a tile sweep, an A/B
    switch); the shipped routing never passes them.
    """
    if split and (causal or local):
        raise ValueError("fmha: split-KV is rendered for unmasked attention only")
    mask = _mask_mode(causal, local)
    module = _sm90_cell_module(dtype_str, padded_head_dim(head_dim), tile, tuple(defines))
    return getattr(module, sm90_variant_symbol(dtype_str, head_dim, mask, has_bias, paged, split))


def fmha_coverage_report() -> List[str]:
    """What this lane declined, and why.

    Neither a missing kernel (``KERNEL_GAPS``) nor a measured performance choice
    (``take_policy``), so it needs its own channel -- the same shape
    ``oasr.jit.gemm.rule_miss_report`` and ``oasr.jit.measured.extrapolations``
    already use.  An architecture that silently gets SDPA is worth a line.
    """
    lines: List[str] = []
    if _ARCH_UNDERSERVED:
        lines.append("fused attention has no C++ kernel for these architectures:")
        for sm, hits in sorted(_ARCH_UNDERSERVED.items()):
            lines.append(
                f"  sm_{sm}: {hits} request(s) -> SDPA. The Ampere-class collective would "
                f"run there; it is not routed to because nothing has measured it against "
                f"SDPA on that part."
            )
    if _REFUSED:
        lines.append("fused attention configs refused by the C++ lane:")
        for why, hits in sorted(_REFUSED.items()):
            lines.append(f"  {hits}x {why}")
    from oasr.functionals.attention_external import refusal_report

    return lines + refusal_report()


def reset_coverage() -> None:
    from oasr.functionals.attention_external import reset_refusals

    _ARCH_UNDERSERVED.clear()
    _REFUSED.clear()
    reset_refusals()


def clear_caches() -> None:
    """Drop every memoised answer.  Called by ``set_backend_mode``."""
    resolve_config.cache_clear()
    gen_fmha_module.cache_clear()
    _cell_module.cache_clear()
    _cell_available.cache_clear()
    resolve_config_kv8.cache_clear()
    gen_fmha_kv8_module.cache_clear()
    _kv8_cell_module.cache_clear()
    gen_fmha_sm90_module.cache_clear()
    _sm90_cell_module.cache_clear()
    sm90_cell_available.cache_clear()
