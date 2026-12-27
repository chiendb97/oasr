# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Functional attention API with fused and library backends.

The signature supports full, dense-cache, and paged-cache attention. It also
normalizes layouts, tile-pads bias, and optionally skips validation for trusted
hot-path callers.
"""

from __future__ import annotations

import functools
import threading
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F

from oasr.api_logging import oasr_api
from oasr.jit import attention as _jit_attention
from oasr.jit.attention import (
    fmha_backend_for,
    fmha_config_supported,
    fmha_cxx_supports,
    fmha_decode_backend,
    fmha_kv8_backend,
    fmha_kv8_refusal,
    get_compiled_fmha,
    select_backend,
)
from oasr.jit.attention_select import AttnChoice as _AttnChoice, tuned_choice as _tuned_choice
from oasr.jit.errors import JitDisabledError

from . import attention_external as _attn_ext

__all__ = ["fmha", "fmha_varlen"]


# ---------------------------------------------------------------------------
# Hot-path imports (hoisted to module scope)
# ---------------------------------------------------------------------------
# Hoist optional compiler imports out of the hot path. Missing dependencies
# leave the library backend available.

try:
    import cuda.bindings.driver as _cuda_driver
    import cutlass as _cutlass

    _CUstream = _cuda_driver.CUstream
    _Float32 = _cutlass.Float32
    _Int32 = _cutlass.Int32
except Exception:
    _cuda_driver = None
    _cutlass = None
    _CUstream = None
    _Float32 = None
    _Int32 = None

# The stream handle every compiled CuTeDSL callable needs.  Spelling it
# ``_CUstream(torch.cuda.current_stream().cuda_stream)`` cost 4.06 us of the
# 26.4 us it takes to issue one FMHA call -- 15% -- because
# ``torch.cuda.current_stream()`` builds a Python ``Stream`` object to return one
# integer.  ``oasr.jit.cute_runtime`` reads the raw pointer through the C
# accessor and caches the wrapper; see the module docstring for why the handle
# must be read *inside* a graph capture.
from oasr.jit.cute_runtime import current_stream as _current_stream

# ---------------------------------------------------------------------------
# Module-scope caches for per-call constants
# ---------------------------------------------------------------------------

# Typed dummy tensors satisfy optional kernel arguments without dereferencing.
_dummy_bias_cache: dict = {}
_dummy_block_table_cache: dict = {}
_dummy_bias_offsets_cache: dict = {}
_dummy_partial_cache: dict = {}

# Must match the kernel tile. Paged bias reads full tiles, so padding is required
# to keep every read in bounds, especially with graph-pool allocations.
#: The largest element index an int32 offset can hold.
_INT32_MAX = 2**31 - 1

_KERNEL_M_BLOCK = 64
_KERNEL_N_BLOCK = 64

#: ``(m_block, n_block, num_threads)`` of the CuTeDSL kernel when no tuning
#: entry names another (``get_compiled_fmha``'s defaults).
_CUTE_DEFAULT_TILE = (64, 64, 128)


def _get_dummy_bias(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Return a process-cached zero-rank torch tensor for the no-bias path."""
    key = (dtype, device.index if device.index is not None else 0)
    t = _dummy_bias_cache.get(key)
    if t is None:
        t = torch.empty((), dtype=dtype, device=device)
        _dummy_bias_cache[key] = t
    return t


def _get_dummy_block_table(device: torch.device) -> torch.Tensor:
    """Return the cached zero-rank int32 dummy block_table torch tensor."""
    idx = device.index if device.index is not None else 0
    t = _dummy_block_table_cache.get(idx)
    if t is None:
        t = torch.empty((), dtype=torch.int32, device=device)
        _dummy_block_table_cache[idx] = t
    return t


def _get_dummy_bias_offsets(device: torch.device) -> torch.Tensor:
    """Return the cached zero-rank int64 stand-in for absent ``bias_offsets``.

    int64 because the varlen kernel is compiled against int64 offsets, and the
    stand-in has to be of the type it was compiled with.
    """
    idx = device.index if device.index is not None else 0
    t = _dummy_bias_offsets_cache.get(idx)
    if t is None:
        t = torch.empty((), dtype=torch.int64, device=device)
        _dummy_bias_offsets_cache[idx] = t
    return t


def _get_offline_seqlens(B: int, T_k: int, device: torch.device) -> torch.Tensor:
    """Return a ``(B,)`` int32 tensor filled with ``T_k``, owned by this call.

    Allocated per call, never shared.  A process-wide buffer filled in place
    costs the same one launch, but a captured graph records both the fill and the
    kernel's read at its address: replaced when a wider batch arrived, it was
    freed under every earlier capture, whose replays then wrote ``T_k`` into
    memory that belonged to another tensor; shared, it let two streams overwrite
    each other's lengths between the fill and the read.  Per call, it is an
    ordinary allocation on the calling stream -- from the capture's private pool
    under capture.
    """
    return torch.full((B,), T_k, dtype=torch.int32, device=device)


def _canonical_strides(shape) -> tuple:
    """Row-major (C-order) strides for ``shape`` — what ``torch.empty(shape)`` produces."""
    strides = []
    s = 1
    for d in reversed(shape):
        strides.append(s)
        s *= d
    return tuple(reversed(strides))


def _ensure_canonical(t: torch.Tensor) -> torch.Tensor:
    """Return a view of ``t`` with strictly row-major C-order strides.

    ``torch.Tensor.is_contiguous()`` reports True when any size-1 dim is
    present even if that dim's stride is non-canonical (it leaves the
    pre-transpose stride untouched). cute's
    ``mark_compact_shape_dynamic`` rejects that mismatch with
    "stride_order is not consistent with the layout", so we can't just
    rely on ``is_contiguous()``. When the memory layout is already
    row-major (``is_contiguous()`` True) we fix the metadata with
    ``as_strided`` for free; otherwise we materialise via ``.contiguous()``.
    """
    canonical = _canonical_strides(t.shape)
    if t.stride() == canonical:
        return t
    if t.is_contiguous():
        return t.as_strided(t.shape, canonical)
    return t.contiguous()


# ---------------------------------------------------------------------------
# SDPA reference path (fallback)
# ---------------------------------------------------------------------------


def _length_to_pad_bias(
    cache_seqlens: torch.Tensor,
    T_kv: int,
    dtype: torch.dtype,
    cache_seqstarts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build (B, 1, 1, T_kv) additive mask: 0 in ``[start, len)``, -inf outside.

    ``cache_seqstarts`` is the left-padding half of the same window: without it
    the valid region is ``[0, len)`` (right padding), with it ``[start, len)``.
    """
    arange = torch.arange(T_kv, device=cache_seqlens.device)
    keep = arange.unsqueeze(0) < cache_seqlens.unsqueeze(1)
    if cache_seqstarts is not None:
        keep = keep & (arange.unsqueeze(0) >= cache_seqstarts.unsqueeze(1))
    return torch.where(keep, 0.0, float("-inf")).to(dtype).unsqueeze(1).unsqueeze(1)


def gather_paged_kv(
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
) -> tuple:
    """Gather paged K/V into dense ``(B, H_kv, T_kv_logical, D)`` for SDPA.

    Public because the layer waist needs it too: :class:`oasr.layers.Attention`
    routes a paged call the kernel cannot compile (an unsupported head_dim, say)
    through SDPA, and SDPA has no notion of a block table.  The copy is the cost
    of the fallback and is exactly what the paged kernel exists to avoid.
    """
    B = block_table.size(0)
    block_size = k_pool.size(1)
    H_kv = k_pool.size(2)
    D = k_pool.size(3)
    num_blocks_per_seq = block_table.size(1)

    block_ids = block_table.long()
    k_full = (
        k_pool[block_ids].reshape(B, num_blocks_per_seq * block_size, H_kv, D).permute(0, 2, 1, 3)
    )
    v_full = (
        v_pool[block_ids].reshape(B, num_blocks_per_seq * block_size, H_kv, D).permute(0, 2, 1, 3)
    )
    return k_full, v_full


def _sdpa_varlen_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    attn_bias: Optional[torch.Tensor],
    bias_offsets: Optional[torch.Tensor],
    out: torch.Tensor,
    causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
    window_chunk: int = 1,
    bias_by_row: bool = False,
) -> torch.Tensor:
    """Varlen (sequence-packed) attention reference via per-segment SDPA.

    Packed layout: ``q`` is ``(total_q, H, D)``, ``k``/``v`` are
    ``(total_k, H_kv, D)``; ``cu_seqlens_*`` are ``(S+1,)`` prefix sums.  Each
    segment attends only to itself.  ``attn_bias`` (when present) is either the
    packed block-diagonal bias -- a flat buffer whose segment ``s`` block is
    ``(H, T_q_s, T_k_s)`` row-major at ``bias_offsets[s]`` -- or, without
    ``bias_offsets``, a per-segment ``(S, H, rows, cols)`` one indexed by each
    segment's local rows and columns (already pre-scaled, SDPA semantics); with
    ``bias_by_row`` its first axis is the packed query row a segment starts at.
    Writes into ``out`` ``(total_q, H, D)`` and returns it.
    """
    H = q.size(1)
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    bo = bias_offsets.tolist() if bias_offsets is not None else None
    for s in range(len(cu_q) - 1):
        qa, qb = cu_q[s], cu_q[s + 1]
        ka, kb = cu_k[s], cu_k[s + 1]
        if qb == qa:
            continue
        # (T, heads, D) -> (1, heads, T, D)
        qs = q[qa:qb].transpose(0, 1).unsqueeze(0)
        ks = k[ka:kb].transpose(0, 1).unsqueeze(0)
        vs = v[ka:kb].transpose(0, 1).unsqueeze(0)
        if attn_bias is not None and bo is not None:
            bias_s = attn_bias[bo[s] : bo[s + 1]].view(1, H, qb - qa, kb - ka)
            # `bias_offsets` is an *element* offset into a flat buffer, so a
            # segment's block can start on any 2-byte boundary.  Torch's
            # memory-efficient SDPA backend reads `attn_mask` in 16-byte vectors
            # and faults outright on a slice that is merely 2-byte aligned --
            # it does not fall back.  Copying to a fresh allocation is the only
            # way to give it one it accepts, and this is the reference path, so
            # the copy costs nothing that matters.
            if bias_s.data_ptr() % 16 != 0:
                bias_s = bias_s.clone()
        elif attn_bias is not None:
            plane = qa if bias_by_row else s
            bias_s = attn_bias[plane : plane + 1, :, : qb - qa, : kb - ka]
        else:
            bias_s = None
        out_s = _sdpa_reference(
            qs,
            ks,
            vs,
            softmax_scale,
            bias_s,
            None,
            causal,
            None,
            window_left,
            window_right,
            window_chunk,
        )
        out[qa:qb] = out_s.squeeze(0).transpose(0, 1)
    return out


def _window_disallowed(
    T_q: int,
    T_kv: int,
    window_left: int,
    window_right: int,
    device: torch.device,
    window_chunk: int = 1,
    window_offset: int = 0,
) -> Optional[torch.Tensor]:
    """``(T_q, T_kv)`` bool mask of positions a per-row key window forbids.

    Top-left aligned, matching the kernel (`include/oasr/attention/fmha_window.h`)
    and torch's ``is_causal``: query row ``r`` may attend to key columns
    ``[r - window_left, r + window_right]``, or, in chunks, to what
    :func:`fmha` says its chunk sees.  A **negative** bound means unbounded on
    that side, so ``(-1, 0)`` is plain causal and ``(-1, -1)`` is no window at
    all.
    """
    if window_left < 0 and window_right < 0:
        return None
    rows = torch.arange(T_q, device=device).view(T_q, 1)
    first = rows - rows % window_chunk + window_offset  # each row's chunk's first frame
    cols = torch.arange(T_kv, device=device).view(1, T_kv)
    disallowed = torch.zeros(T_q, T_kv, dtype=torch.bool, device=device)
    if window_right >= 0:
        disallowed |= cols > first + window_chunk - 1 + window_right
    if window_left >= 0:
        disallowed |= cols < first - window_left
    return disallowed


# Every CUDA call through :func:`sdpa` is issued under this lock.  torch's
# cuDNN SDPA switch is process-global, and one process issues SDPA from
# several threads: ``--engine-workers N`` runs N engines on N dispatcher
# threads, and torch releases the GIL inside the op.  Unserialized, a
# multi-query call on one thread that lands while another thread's
# single-query call has the switch off loses cuDNN for that call only, so
# which kernel it runs, and its bits, depend on timing.  torch picks the
# backend while the call is issued, so the lock covers host work, never the
# kernel.
_sdpa_issue_lock = threading.Lock()


def sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: Optional[torch.Tensor] = None,
    is_causal: bool = False,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """``F.scaled_dot_product_attention``, never on cuDNN for a single query.

    Every SDPA call in the package goes through here.  On sm_90, torch 2.12
    gives cuDNN every masked call it can take.  cuDNN's single-query
    (``T_q == 1``) path is **not run-to-run reproducible** there: on identical
    inputs it returns results one ulp apart.  Measured on an H100 at bf16, B 64,
    32 heads x 128, 600 keys: 27-30 of 30 calls differed from the first, on an
    idle GPU as on a busy one.  A decode step is exactly that call.  One ulp is
    enough to flip a greedy token on a logit tie, so Qwen2-Audio transcribed
    the same audio differently from one run to the next, with nothing else
    varying.  The memory-efficient and math backends returned identical bits at
    every shape.  Multi-query calls (prefill, every encoder) were reproducible
    on cuDNN at every shape measured, so those keep torch's choice.

    ``torch.backends.cudnn.deterministic`` does not change that (25-29 of 30
    still differed), and ``torch.use_deterministic_algorithms(True)`` takes
    cuDNN out of SDPA altogether, so torch's own deterministic mode makes the
    same call, only for every call.

    It is also the faster choice for an eager decode, although cuDNN's kernel
    is faster per call: the memory-efficient one takes 1.3-1.9x its GPU time at
    decode self-attention shapes, and 5.7x at a masked 1500-key
    cross-attention.  cuDNN builds an execution plan the first time it sees a
    shape: 38-41 ms a shape, measured, and up to 92 ms for the first in a
    process, against under 0.3 ms for the memory-efficient kernel.  A decode
    step's key length grows by one every step, so an eager decode meets a new
    shape on nearly every step: Whisper-tiny on H100 ran 1.53x faster without
    it.  A graphed decode (bounded shapes, plans built at capture) pays only
    the slower kernel: 2 % on Qwen2-Audio.

    The switch is torch's own process-global flag.  ``sdpa_kernel`` sets the
    same flag, but it costs ~19 us of Python per call against ~1.2 us for this
    whole function, and a decode step pays it once per layer.  Because the flag is
    global, every CUDA call made here is issued under one lock
    (``_sdpa_issue_lock``): no call through this function sees the flag as
    another thread's call left it.  SDPA issued on another thread *outside*
    this function can still meet the flag off during a single-query call.
    The rule is a property of the call (its query length), never of CUDA-graph
    capture state, so a captured step replays the kernel an eager step runs
    (AGENTS.md rule 11).
    """
    if not q.is_cuda:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
        )
    with _sdpa_issue_lock:
        cudnn_off = q.size(-2) == 1 and torch.backends.cuda.cudnn_sdp_enabled()
        if cudnn_off:
            torch.backends.cuda.enable_cudnn_sdp(False)
        try:
            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                is_causal=is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
            )
        finally:
            if cudnn_off:
                torch.backends.cuda.enable_cudnn_sdp(True)


def _sdpa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    attn_bias: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    causal: bool = False,
    cache_seqstarts: Optional[torch.Tensor] = None,
    window_left: int = -1,
    window_right: int = -1,
    window_chunk: int = 1,
    window_offset: int = 0,
) -> torch.Tensor:
    """Functional SDPA path producing the same result as the cute kernel."""
    B, H, T_q, D = q.shape
    H_kv = k.size(1)
    T_kv = k.size(2)
    if H_kv != H:
        if H % H_kv != 0:
            raise ValueError(f"H ({H}) must be divisible by H_kv ({H_kv})")
        n_repeat = H // H_kv
        k = k.repeat_interleave(n_repeat, dim=1)
        v = v.repeat_interleave(n_repeat, dim=1)
    full_mask, causal = _sdpa_mask(
        q,
        T_kv,
        attn_bias,
        cache_seqlens,
        causal,
        cache_seqstarts,
        window_left,
        window_right,
        window_chunk,
        window_offset,
    )
    return sdpa(q, k, v, attn_mask=full_mask, is_causal=causal, scale=softmax_scale)


def _sdpa_mask(
    q: torch.Tensor,
    T_kv: int,
    attn_bias: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    causal: bool,
    cache_seqstarts: Optional[torch.Tensor],
    window_left: int,
    window_right: int,
    window_chunk: int = 1,
    window_offset: int = 0,
) -> Tuple[Optional[torch.Tensor], bool]:
    """``(attn_mask, is_causal)`` that make SDPA compute :func:`fmha`'s semantics.

    Shared by the reference and the cuDNN lane
    (:mod:`oasr.functionals.attention_external`), so the two cannot disagree on
    what a bias, a length, a left pad, a causal diagonal or a window means.
    """
    B, _, T_q, _ = q.shape

    # ``attn_bias`` may be padded along the T_q / T_k axes (callers pad up
    # to the cute kernel's (M_BLOCK, N_BLOCK) tile size so the kernel's
    # unpredicated bias-tile reads stay in-bounds under CUDA Graph capture).
    # SDPA wants ``(B, H, T_q, T_kv)`` exactly, so trim back here.
    if attn_bias is not None and (attn_bias.size(-2) != T_q or attn_bias.size(-1) != T_kv):
        attn_bias = attn_bias[..., :T_q, :T_kv]

    if attn_bias is not None and cache_seqlens is not None:
        pad = _length_to_pad_bias(cache_seqlens, T_kv, q.dtype, cache_seqstarts)
        full_mask = attn_bias + pad
    elif attn_bias is not None:
        full_mask = attn_bias
    elif cache_seqlens is not None:
        full_mask = _length_to_pad_bias(cache_seqlens, T_kv, q.dtype, cache_seqstarts)
    else:
        full_mask = None

    window = _window_disallowed(
        T_q, T_kv, window_left, window_right, q.device, window_chunk, window_offset
    )
    if window is not None:
        # A window subsumes `is_causal` -- `(-1, 0)` *is* the triangle -- so
        # fold everything into one explicit mask rather than asking SDPA for
        # both, which it refuses.
        if causal:
            window = window | torch.ones(T_q, T_kv, dtype=torch.bool, device=q.device).triu(1)
            causal = False
        if full_mask is None:
            full_mask = torch.zeros(1, 1, T_q, T_kv, dtype=q.dtype, device=q.device)
        full_mask = full_mask.expand(B, full_mask.size(1), T_q, T_kv).clone()
        full_mask.masked_fill_(window.view(1, 1, T_q, T_kv), float("-inf"))

    if causal and full_mask is not None:
        # SDPA refuses ``is_causal`` alongside an explicit mask, so fold the
        # triangle in — the kernel composes the two the same way (both masks are
        # applied, either one is enough to zero the entry).  A length/start mask
        # is ``(B, 1, 1, T_kv)``, so broadcast to the full grid before writing
        # the triangle into it.
        upper = torch.ones(T_q, T_kv, dtype=torch.bool, device=q.device).triu(1)
        full_mask = full_mask.expand(B, full_mask.size(1), T_q, T_kv).clone()
        full_mask.masked_fill_(upper.view(1, 1, T_q, T_kv), float("-inf"))
        causal = False

    return full_mask, causal


# ---------------------------------------------------------------------------
# Validation (single-pass; only run when validate=True)
# ---------------------------------------------------------------------------


#: Every lane ``fmha(..., backend=...)`` takes by name.
_BACKENDS = ("sdpa", "cute", "cxx") + _attn_ext.LANES


def _unpack_choice(
    choice: _AttnChoice,
) -> Tuple[str, Optional[tuple], Optional[int], Optional[tuple]]:
    """``(lane, CuTeDSL tile, split-KV, Hopper tile)`` of a measured or named choice."""
    if choice.lane == "cute":
        # Split-KV means something only to the CuTeDSL Hopper kernel; the
        # Ampere-class one runs the choice unsplit.
        return (
            choice.lane,
            (choice.m_block, choice.n_block, choice.threads),
            choice.splits,
            None,
        )
    if choice.lane == "cxx":
        return choice.lane, None, choice.splits, (tuple(choice.tile) or None)
    return choice.lane, None, None, None


#: The fused lanes an unnamed call found it cannot have in this process, and
#: why.  Only the C++ lane is ever in it: its modules are a few cells that do
#: not depend on a model, so one of them missing means the provider was built
#: without the lane, and asking again per call would cost a spec each time.  A
#: CuTeDSL kernel is one specialization of many, so its absence says nothing
#: about the next one's.
_LANE_OUT: dict = {}

#: Attention geometries whose CuTeDSL kernel an unnamed call found missing, and
#: the lane that served instead.  Keyed by what a model fixes -- head dim,
#: dtype, head counts, layout, masks -- and not by the tile, so one missing
#: specialization sends that geometry's calls to the stand-in lane directly:
#: looking the kernel up again on every call, to be refused again, measured
#: three times the cost of the call it was for.  The stand-in is a fused lane
#: serving the same call, so what a present tile of that geometry loses by
#: going with it is the difference between two kernels, not a kernel.
_CUTE_OUT: dict = {}


def forget_step_downs() -> None:
    """Ask every lane again (tests, a provider installed since)."""
    _LANE_OUT.clear()
    _CUTE_OUT.clear()


def _lane_behind(
    passed: str, *, D: int, dtype_str: str, paged: bool, causal: bool, windowed: bool
) -> str:
    """The lane an unnamed call takes when *passed* cannot be had (:mod:`oasr.jit.fallback`).

    The other fused lane when it serves this call -- its masks, its layout,
    its head dim -- else SDPA, which serves every call.  From the CuTeDSL lane
    that is the C++ one wherever it implements the configuration.  From the
    C++ lane it is the CuTeDSL one only on an architecture whose ``auto`` is
    that lane: where ``auto`` is the C++ lane (sm_90) the CuTeDSL kernel runs
    when it is named and not otherwise, a rule a missing module does not
    change.  A pure function of the call and of what this process can load,
    never of capture state (rule 11).
    """
    if passed == "cute":
        if "cxx" not in _LANE_OUT and fmha_cxx_supports(
            head_dim=D, dtype_str=dtype_str, paged=paged, causal=causal, local=windowed
        ):
            return "cxx"
        return "sdpa"
    if (
        not windowed
        and select_backend() == "cute"
        and fmha_config_supported(head_dim=D, dtype_str=dtype_str, paged=paged, causal=causal)
    ):
        return "cute"
    return "sdpa"


def _step_down(passed: str, exc: JitDisabledError, behind: str) -> None:
    """Record that an unnamed call left *passed* for *behind*, and why."""
    from oasr.jit import fallback

    why = str(fallback.unavailable(exc))
    if passed == "cxx":
        _LANE_OUT[passed] = why
    note = "torch scaled-dot-product attention" if behind == "sdpa" else ""
    fallback.record("attention", behind, [(passed, why)], note)


def _untuned_backend(
    q: torch.Tensor, *, D: int, paged: bool, causal: bool, windowed: bool, has_bias: bool
) -> str:
    """The lane an untuned, unnamed call runs: what a table's ``"auto"`` stands for.

    ``fmha_backend_for`` degrades to a lane that can serve the call rather than
    raising; a *named* backend skips this deliberately.
    ``oasr.jit.attention_select._routed_lane`` is the same rule.
    """
    half = q.dtype in (torch.float16, torch.bfloat16)
    dtype_str = "float16" if q.dtype is torch.float16 else "bfloat16"
    if windowed and half:
        return fmha_backend_for(
            head_dim=D, dtype_str=dtype_str, paged=paged, causal=causal, local=windowed
        )
    if half and q.size(2) == 1 and not has_bias and not causal:
        # A decode step: the lane that splits its keys, where measured
        # (`fmha_decode_backend`).
        return fmha_decode_backend(head_dim=D, dtype_str=dtype_str, paged=paged)
    backend = select_backend()
    if backend == "cxx" and half:
        # `auto` resolved to the C++ lane (`CXX_PREFERRED_SM`), which has no
        # second fused lane behind it: a head dim it cannot tile degrades to
        # SDPA here instead of raising in the launcher.  A *named* `cxx` still
        # requires it.
        backend = fmha_backend_for(head_dim=D, dtype_str=dtype_str, paged=paged, causal=causal)
    return backend


def _validate_inputs(
    q,
    k,
    v,
    attn_bias,
    cache_seqlens,
    block_table,
    out,
    paged: bool,
    B: int,
    H: int,
    T_q: int,
    D: int,
    H_kv: int,
    T_k: int,
):
    """Single walk over Q/K/V/bias/seqlens/block_table/out shapes + dtypes."""
    if q.dim() != 4:
        raise ValueError(f"q must be (B, H, T_q, D), got shape {tuple(q.shape)}")

    if paged:
        if k.dim() != 4 or v.dim() != 4:
            raise ValueError(
                f"paged k/v must be (num_blocks, block_size, H_kv, D); "
                f"got {tuple(k.shape)} / {tuple(v.shape)}"
            )
        if k.shape != v.shape:
            raise ValueError(f"k and v must have identical shape: {k.shape} vs {v.shape}")
        if k.size(3) != D:
            raise ValueError(
                f"paged k head_dim mismatch with q: q={tuple(q.shape)}, " f"k={tuple(k.shape)}"
            )
        if cache_seqlens is None:
            raise ValueError("paged mode requires cache_seqlens")
        if block_table.dim() != 2 or block_table.size(0) != B:
            raise ValueError(
                f"block_table must be (B, max_blocks_per_seq) = ({B}, ...); "
                f"got {tuple(block_table.shape)}"
            )
    else:
        if k.dim() != 4 or v.dim() != 4:
            raise ValueError(
                f"k/v must be (B, H_kv, T_k, D); got {tuple(k.shape)} / {tuple(v.shape)}"
            )
        if k.shape != v.shape:
            raise ValueError(f"k and v must have identical shape: {k.shape} vs {v.shape}")
        if k.size(0) != B or k.size(3) != D:
            raise ValueError(f"k batch/D mismatch with q: q={tuple(q.shape)}, k={tuple(k.shape)}")

    if H % H_kv != 0:
        raise ValueError(f"H ({H}) must be divisible by H_kv ({H_kv})")

    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q, k, v must share dtype")

    if attn_bias is not None:
        bs = attn_bias.shape
        # Any padded extent is accepted: a caller may pad up to the CuTeDSL
        # kernel's (M_BLOCK, N_BLOCK) tile itself.  A paged bias's key axis is
        # not checked.  It is the caller's logical extent, which only the
        # per-stream lengths bound, and `T_k` here is the table's width cut to
        # it in whole K tiles, so it can exceed the bias without anything wrong.
        if len(bs) != 4 or bs[0] != B or bs[1] != H or bs[2] < T_q or (not paged and bs[3] < T_k):
            raise ValueError(
                f"attn_bias must be (B, H, ≥T_q, ≥T_k) = ({B}, {H}, ≥{T_q}, ≥{T_k}); "
                f"got {tuple(attn_bias.shape)}"
            )

    if cache_seqlens is not None and (cache_seqlens.dim() != 1 or cache_seqlens.size(0) != B):
        raise ValueError(f"cache_seqlens must be (B,) = ({B},); got {tuple(cache_seqlens.shape)}")

    if out is not None and (out.shape != q.shape or out.dtype != q.dtype):
        raise ValueError(
            f"out must match q in shape/dtype; "
            f"out={tuple(out.shape)}/{out.dtype} q={tuple(q.shape)}/{q.dtype}"
        )


# ---------------------------------------------------------------------------
# Public functional API
# ---------------------------------------------------------------------------


@oasr_api
def fmha(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: float,
    attn_bias: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    cache_seqstarts: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
    out: Optional[torch.Tensor] = None,
    validate: bool = True,
    backend: Union[str, _AttnChoice, None] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    window_chunk: int = 1,
    window_offset: int = 0,
) -> torch.Tensor:
    """Fused multi-head attention.

    Parameters
    ----------
    q : Tensor
        ``(B, H, T_q, D)`` query, fp16 or bf16 for the cute path.
    k, v : Tensor
        Contiguous mode: ``(B, H_kv, T_k, D)``.
        Paged mode    : ``(num_blocks, block_size, H_kv, D)``.
    softmax_scale : float
        Softmax scale (typically ``1/sqrt(D)``).
    attn_bias : Tensor, optional
        ``(B, H, T_q, T_k_max)`` additive bias (Transformer-XL matrix_bd, etc.).
        Treated as a post-scale logit (SDPA semantics).
    cache_seqlens : Tensor, optional
        ``(B,)`` int32. Per-stream valid k-length — the *end* of the window.

        **Precondition:** ``v`` must be finite everywhere the kernel can read,
        which is up to the K tile boundary above ``cache_seqlens`` — not just up
        to ``cache_seqlens`` itself. Columns past the length are correctly given
        zero softmax weight, and *finite* stale data there is provably inert
        (verified for magnitudes up to 1e4, which is what makes it safe to hand
        over a recycled paged pool or a padded feature batch). ``NaN``/``Inf``
        are not: the weight is zero but ``0 * NaN`` is ``NaN``, and it enters
        through the ``P @ V`` matmul where no mask can intercept it. So a
        capacity-preallocated cache must be **zero-initialized**, never
        ``empty``. Upstream FlashAttention removes the precondition instead, by
        predicating the K/V load against the sequence length rather than the
        tensor bounds; doing the same here would be the way to retire it.
    cache_seqstarts : Tensor, optional
        ``(B,)`` int32. Per-stream first valid k-index — the *start* of the
        window, i.e. **left** padding.  Requires ``cache_seqlens``; together
        they mask everything outside ``[start, len)``.  This is the form a
        left-padded batched prompt needs (HF's masked-generate convention),
        which a length vector alone cannot express.
    block_table : Tensor, optional
        ``(B, max_blocks_per_seq)`` int32. When provided, k/v are paged.
    causal : bool, default False
        Mask ``k_col > q_row`` — a **top-left**-aligned causal diagonal, which
        is what ``torch``'s ``is_causal`` also does, so the two agree.  Only
        meaningful when ``T_q == T_k``: with a shorter query the top-left
        diagonal is not the "attend everything up to me" a decode step wants.
        Composes with ``cache_seqlens`` (both masks are applied).
    window_left, window_right : int, default -1
        Per-row sliding window, also top-left aligned: query row ``r`` attends
        to key columns ``[r - window_left, r + window_right]``.  ``-1`` is
        unbounded on that side, so ``(-1, -1)`` is no window and ``(w, 0)`` is
        a causal window of width ``w``.  Composes with ``cache_seqlens`` /
        ``cache_seqstarts``, which bound the *stream* rather than the row.

        Served by the ``cxx`` backend and by ``sdpa``.  The CuTeDSL kernel has
        no argument for it, so naming ``backend="cute"`` with a window raises;
        under ``auto`` the call is routed to a lane that can serve it.
    window_chunk, window_offset : int, default 1 and 0
        A window that moves in chunks: with ``c = r - r % window_chunk`` the
        first row of row ``r``'s chunk, ``r`` attends to ``[c - window_left,
        c + window_chunk - 1 + window_right]``, as every row of its chunk does
        (NeMo's ``chunked_limited`` mask).  ``window_offset`` is added to both
        ends: the key column of query row 0's own frame, which is the cached
        length when the queries are a chunk behind a KV cache.  Both qualify a
        window and mean nothing without one.
    out : Tensor, optional
        Pre-allocated ``(B, H, T_q, D)`` output.
    validate : bool, default True
        When False, skip shape/dtype validation. Caller takes responsibility
        for input correctness. Used by the engine hot path to shave a few
        microseconds per call.
    backend : str or AttnChoice, optional
        ``"cxx"``, ``"cute"`` or ``"sdpa"``, or a lane *with* its configuration
        (:class:`oasr.jit.attention_select.AttnChoice`: a CuTeDSL tile, a C++
        split-KV count).  Naming one **requires** it: an unserviceable request
        raises instead of falling back.  ``None`` takes the measured selection
        when an ``fmha`` tuning file covers the shape and
        ``OASR_ATTN_BACKEND=auto``, else the process-wide routing.
    k_scale, v_scale : Tensor, optional
        **FP8 KV.**  When ``k``/``v`` are ``float8_e4m3fn`` (a quantized KV
        cache, :mod:`oasr.functionals.kv_quant`), their fp32 per-(token,
        kv-head) scales, shaped like ``k``/``v`` without the head dim.  The
        cache is dequantized inside the kernel's tile loop -- the C++ lane's
        fp8 variants -- and never materialised in the served dtype.  Served
        for unmasked, bias-free reads (an AR decode step, cross-attention),
        dense or paged; anything else raises naming what is missing
        (:func:`oasr.jit.attention.fmha_kv8_refusal`).  CPU, fp32 queries and
        ``backend="sdpa"`` dequantize and run the reference instead -- the
        parity oracle, not a serving path.

    Returns
    -------
    out : Tensor
        ``(B, H, T_q, D)``.
    """
    if k.dtype == torch.float8_e4m3fn or v.dtype == torch.float8_e4m3fn:
        if isinstance(backend, _AttnChoice):
            raise ValueError(
                "fmha: an AttnChoice configures a served-dtype lane; an fp8 KV cache takes "
                "a lane name (backend='cxx' or 'sdpa')"
            )
        return _fmha_kv8(
            q,
            k,
            v,
            k_scale,
            v_scale,
            softmax_scale=softmax_scale,
            attn_bias=attn_bias,
            cache_seqlens=cache_seqlens,
            cache_seqstarts=cache_seqstarts,
            block_table=block_table,
            causal=causal,
            window_left=window_left,
            window_right=window_right,
            window_chunk=window_chunk,
            window_offset=window_offset,
            out=out,
            validate=validate,
            backend=backend,
        )
    if k_scale is not None or v_scale is not None:
        raise ValueError("k_scale / v_scale are for an fp8 (float8_e4m3fn) KV cache")

    # Fast unpack -- avoid per-attribute size() calls.
    B, H, T_q, D = q.shape
    paged = block_table is not None
    if paged:
        assert block_table is not None  # narrowing for the type checker
        H_kv = k.size(2)
        block_size = k.size(1)
        # The extent the CuTeDSL lane's padded inputs have, without padding
        # them: only that lane needs the padding (`_pad_paged_inputs`, at its
        # call), and the C++ split decision sees this number.
        T_k = _paged_table_width(attn_bias, block_table, block_size=block_size) * block_size
    else:
        H_kv = k.size(1)
        T_k = k.size(2)
        block_size = 0

    if validate:
        _validate_inputs(
            q,
            k,
            v,
            attn_bias,
            cache_seqlens,
            block_table,
            out,
            paged,
            B,
            H,
            T_q,
            D,
            H_kv,
            T_k,
        )
        # Convenience dtype coercions; only run when validating.
        if attn_bias is not None and attn_bias.dtype != q.dtype:
            attn_bias = attn_bias.to(q.dtype)
        if cache_seqlens is not None and cache_seqlens.dtype != torch.int32:
            cache_seqlens = cache_seqlens.to(torch.int32)
        if cache_seqstarts is not None:
            if cache_seqlens is None:
                raise ValueError("cache_seqstarts requires cache_seqlens (it bounds the window)")
            if cache_seqstarts.dim() != 1 or cache_seqstarts.size(0) != B:
                raise ValueError(
                    f"cache_seqstarts must be (B,) = ({B},); got {tuple(cache_seqstarts.shape)}"
                )
            if cache_seqstarts.dtype != torch.int32:
                cache_seqstarts = cache_seqstarts.to(torch.int32)
        if block_table is not None and block_table.dtype != torch.int32:
            block_table = block_table.to(torch.int32)
        if window_chunk < 1 or window_offset < 0:
            raise ValueError(
                "window_chunk must be positive and window_offset a key column; "
                f"got {window_chunk} and {window_offset}"
            )

    if out is None:
        # ``empty_like(q)`` preserves q's memory format: when q came from a
        # transpose (non-canonical strides) the output buffer would inherit
        # those strides, and ``_call_cute_dsl``'s ``_ensure_canonical`` would
        # then copy into a fresh canonical buffer that the cute kernel writes
        # to — leaving the caller's ``out`` reference uninitialised. Allocate
        # the output directly in canonical contiguous_format so the kernel
        # writes land in the tensor we hand back.
        out = torch.empty(
            q.shape,
            dtype=q.dtype,
            device=q.device,
            memory_format=torch.contiguous_format,
        )

    # ---- Backend dispatch ---------------------------------------------------
    # An explicit `backend=` overrides the process-wide selection *without*
    # touching it.  `set_backend_mode` clears the CuTeDSL compile cache, so an
    # in-process A/B driven through the global re-compiles that kernel on every
    # flip; this argument is what makes a parametrised test fixture or an
    # interleaved benchmark arm affordable.
    windowed = window_left >= 0 or window_right >= 0
    half = q.dtype in (torch.float16, torch.bfloat16)
    # Nobody named a lane, here or for the process: the only case in which a
    # lane that cannot be had gives way to the next (`oasr.jit.fallback`).
    unnamed = backend is None and _jit_attention._BACKEND_MODE == "auto"
    # The measured choice's lane configuration, when a tuning file names one.
    tile: Optional[tuple] = None
    splits: Optional[int] = None
    sm90_tile: Optional[tuple] = None
    tuned = False

    if backend is None:
        # Nobody named one, so the shape gets a say.  First the measured
        # selection (`oasr.jit.attention_select`): one global read when no
        # `fmha` tuning file is loaded, and never consulted when
        # OASR_ATTN_BACKEND names a lane -- naming one means requiring it.
        choice = None
        if half and _jit_attention._BACKEND_MODE == "auto":
            choice = _tuned_choice(
                "float16" if q.dtype is torch.float16 else "bfloat16",
                D,
                H,
                H_kv,
                "window" if windowed else ("causal" if causal else "none"),
                attn_bias is not None,
                block_size,
                cache_seqstarts is not None,
                B,
                T_q,
                T_k,
                attn_bias is not None and attn_bias.size(-1) % 2 == 0,
            )
        if choice is not None:
            tuned = True
            backend, tile, splits, sm90_tile = _unpack_choice(choice)
        else:
            backend = _untuned_backend(
                q,
                D=D,
                paged=paged,
                causal=causal,
                windowed=windowed,
                has_bias=attn_bias is not None,
            )
    elif isinstance(backend, _AttnChoice):
        # A lane *and* its configuration, named: what the tuner's arms and the
        # tests call.  Required like a named lane -- there is no fallback.
        backend, tile, splits, sm90_tile = _unpack_choice(backend)
    elif backend not in _BACKENDS:
        raise ValueError(f"fmha: unknown backend {backend!r}; expected one of {_BACKENDS}")

    if backend in _attn_ext.LANES and half:
        # An external library (`oasr.functionals.attention_external`), named or
        # chosen by an `--allow-external` tuning file.  It serves the call only
        # where it computes fmha's semantics exactly; named, a refusal raises,
        # and tuned, the call runs as untuned -- a function of the call's
        # shapes and optional arguments, never of capture state (rule 11).
        why: Optional[str] = None
        if windowed and (window_chunk != 1 or window_offset):
            why = "a window that moves in chunks or starts at an offset is this package's own"
        else:
            why = _attn_ext.run(
                backend,
                q,
                k,
                v,
                out,
                softmax_scale=softmax_scale,
                attn_bias=attn_bias,
                cache_seqlens=cache_seqlens,
                cache_seqstarts=cache_seqstarts,
                block_table=block_table,
                causal=causal,
                window_left=window_left,
                window_right=window_right,
            )
        if why is None:
            return out
        if not tuned:
            raise NotImplementedError(f"fmha: backend {backend!r} cannot serve this call: {why}")
        _attn_ext.note_refusal(backend, why)
        backend = _untuned_backend(
            q, D=D, paged=paged, causal=causal, windowed=windowed, has_bias=attn_bias is not None
        )

    if backend == "cxx" and half and unnamed and "cxx" in _LANE_OUT:
        # Found missing earlier in this process: the lane behind it, without
        # asking for the module again.
        backend = _lane_behind(
            "cxx",
            D=D,
            dtype_str="float16" if q.dtype is torch.float16 else "bfloat16",
            paged=paged,
            causal=causal,
            windowed=windowed,
        )
        tile = splits = sm90_tile = None
    if backend == "cxx" and half:
        try:
            return _call_cxx(
                q,
                k,
                v,
                out,
                B=B,
                H=H,
                T_q=T_q,
                D=D,
                H_kv=H_kv,
                T_k=T_k,
                paged=paged,
                softmax_scale=softmax_scale,
                attn_bias=attn_bias,
                cache_seqlens=cache_seqlens,
                cache_seqstarts=cache_seqstarts,
                block_table=block_table,
                causal=causal,
                window_left=window_left,
                window_right=window_right,
                window_chunk=window_chunk,
                window_offset=window_offset,
                splits=splits,
                sm90_tile=sm90_tile,
            )
        except JitDisabledError as exc:
            # The lane's module is not precompiled and may not be compiled.  A
            # named lane is required, so that is the answer; an unnamed call
            # takes the next lane that serves it.  Nothing was launched.
            if not unnamed:
                raise
            backend = _lane_behind(
                "cxx",
                D=D,
                dtype_str="float16" if q.dtype is torch.float16 else "bfloat16",
                paged=paged,
                causal=causal,
                windowed=windowed,
            )
            _step_down("cxx", exc, backend)
            tile = splits = sm90_tile = None

    # The CuTeDSL kernel has no per-row sliding window -- its `local` axis is
    # the per-stream `[seqstart_k, seqlen_k)` pair, which is a different thing.
    # Naming a backend means requiring it, so say so rather than quietly
    # computing something else.  Only where that kernel would run, though: an
    # fp32 call takes the reference below whatever the lane, and on a part whose
    # `auto` is this lane (sm_120) refusing it here failed a windowed fp32 call
    # that every other architecture served.
    if windowed and backend == "cute" and half:
        raise NotImplementedError(
            "fmha: the CuTeDSL backend has no sliding window; use backend='cxx' "
            "(or 'sdpa'), or express the window as an -inf attn_bias"
        )

    if backend == "sdpa" or q.dtype not in (torch.float16, torch.bfloat16):
        if block_table is not None:
            k_dense, v_dense = gather_paged_kv(k, v, block_table)
            # The gathered key axis is a whole number of pages and the bias is
            # the caller's logical extent, which bounds the lengths anyway.
            if attn_bias is not None and attn_bias.size(-1) < k_dense.size(2):
                k_dense = k_dense[:, :, : attn_bias.size(-1)]
                v_dense = v_dense[:, :, : attn_bias.size(-1)]
        else:
            k_dense, v_dense = k, v
        out.copy_(
            _sdpa_reference(
                q,
                k_dense,
                v_dense,
                softmax_scale,
                attn_bias,
                cache_seqlens,
                causal,
                cache_seqstarts,
                window_left,
                window_right,
                window_chunk,
                window_offset,
            )
        )
        return out

    # What the caller passed: the paged padding below is this lane's alone.
    caller_bias, caller_table = attn_bias, block_table
    if _CUTE_OUT and unnamed:
        # This geometry's kernel was found missing earlier: its stand-in lane,
        # without looking the kernel up to be refused again.
        stood_in = _CUTE_OUT.get(
            (D, q.dtype, H, H_kv, paged, block_size, attn_bias is not None, causal, windowed)
        )
        if stood_in is not None:
            served: torch.Tensor = fmha(
                q,
                k,
                v,
                softmax_scale=softmax_scale,
                attn_bias=attn_bias,
                cache_seqlens=cache_seqlens,
                cache_seqstarts=cache_seqstarts,
                block_table=block_table,
                causal=causal,
                window_left=window_left,
                window_right=window_right,
                out=out,
                validate=False,
                backend=stood_in,
                k_scale=k_scale,
                v_scale=v_scale,
                window_chunk=window_chunk,
                window_offset=window_offset,
            )
            return served
    if block_table is not None:
        m_tile, n_tile, _ = tile if tile is not None else _CUTE_DEFAULT_TILE
        # The CuTeDSL lane's warp-specialized kernel predicates its bias reads
        # and resolves each TMA box's page against the stream's length, so it
        # needs neither half of the padding -- and the cut, which floors to whole
        # pages, would drop the last page of one larger than a K tile, a page the
        # Ampere-class kernel cannot take and this one can.  Untuned, the tile
        # `_call_cute_dsl` picks runs on it exactly when 64 x 64 would.
        if not _cute_hopper_runs(
            D=D, paged=True, block_size=block_size, m_block=int(m_tile), n_block=int(n_tile)
        ):
            attn_bias, block_table = _pad_paged_inputs(
                attn_bias, block_table, block_size=block_size
            )
    try:
        return _call_cute_dsl(
            q,
            k,
            v,
            out,
            B=B,
            H=H,
            T_q=T_q,
            D=D,
            H_kv=H_kv,
            T_k=T_k,
            paged=paged,
            block_size=block_size,
            softmax_scale=softmax_scale,
            attn_bias=attn_bias,
            cache_seqlens=cache_seqlens,
            cache_seqstarts=cache_seqstarts,
            block_table=block_table,
            causal=causal,
            tile=tile,
            splits=splits,
        )
    except JitDisabledError as exc:
        # This specialization is not precompiled and may not be compiled.  As
        # for the C++ lane above: a named lane is required, an unnamed call
        # takes the next one.  The kernel is looked up before anything is
        # launched, so `out` is untouched.
        if not unnamed:
            raise
        behind = _lane_behind(
            "cute",
            D=D,
            dtype_str="float16" if q.dtype is torch.float16 else "bfloat16",
            paged=paged,
            causal=causal,
            windowed=windowed,
        )
        again = functools.partial(
            fmha,
            q,
            k,
            v,
            softmax_scale=softmax_scale,
            attn_bias=caller_bias,
            cache_seqlens=cache_seqlens,
            cache_seqstarts=cache_seqstarts,
            block_table=caller_table,
            causal=causal,
            window_left=window_left,
            window_right=window_right,
            out=out,
            validate=False,
            k_scale=k_scale,
            v_scale=v_scale,
            window_chunk=window_chunk,
            window_offset=window_offset,
        )
        geometry = (
            D,
            q.dtype,
            H,
            H_kv,
            paged,
            block_size,
            caller_bias is not None,
            causal,
            windowed,
        )
        if behind == "cxx":
            try:
                result: torch.Tensor = again(backend="cxx")
            except JitDisabledError as second:
                # Neither fused lane can be had: the reference serves the call.
                _step_down("cxx", second, "sdpa")
                behind = "sdpa"
            else:
                _step_down("cute", exc, "cxx")
                _CUTE_OUT[geometry] = "cxx"
                return result
        _step_down("cute", exc, behind)
        reference: torch.Tensor = again(backend="sdpa")
        _CUTE_OUT[geometry] = "sdpa"
        return reference


# ---------------------------------------------------------------------------
# Variable-length (sequence-packed) attention
# ---------------------------------------------------------------------------


def _validate_varlen_inputs(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    attn_bias,
    bias_offsets,
    out,
    max_seqlen_q: int = 0,
    max_seqlen_k: int = 0,
    bias_by_row: bool = False,
) -> None:
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        raise ValueError(
            "varlen q/k/v must be packed 3-D (total, H, D); got "
            f"{tuple(q.shape)} / {tuple(k.shape)} / {tuple(v.shape)}"
        )
    if k.shape != v.shape:
        raise ValueError(f"k and v must match: {tuple(k.shape)} vs {tuple(v.shape)}")
    if q.size(2) != k.size(2):
        raise ValueError("q and k head_dim must match")
    H, H_kv = q.size(1), k.size(1)
    if H % H_kv != 0:
        raise ValueError(f"H ({H}) must be divisible by H_kv ({H_kv})")
    for name, cu in (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_k", cu_seqlens_k)):
        if cu.dim() != 1 or cu.numel() < 2:
            raise ValueError(f"{name} must be 1-D with >= 2 entries")
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError("cu_seqlens_q and cu_seqlens_k must have equal length")
    if bias_offsets is not None and attn_bias is None:
        raise ValueError("bias_offsets locates a packed attn_bias; there is none")
    if bias_by_row and (attn_bias is None or bias_offsets is not None):
        raise ValueError("bias_by_row describes a strided attn_bias, without bias_offsets")
    if attn_bias is not None and bias_offsets is None:
        # Per segment, read through its strides: (S, H, >= T_q_s, >= T_k_s); or per
        # packed query row, of which each segment reads its first row's plane.
        S = q.size(0) if bias_by_row else cu_seqlens_q.numel() - 1
        if (
            attn_bias.dim() != 4
            or attn_bias.size(0) != S
            or attn_bias.size(1) != H
            or attn_bias.size(2) < max_seqlen_q
            or attn_bias.size(3) < max_seqlen_k
        ):
            raise ValueError(
                "attn_bias without bias_offsets is a per-segment bias (per packed query row "
                "with bias_by_row), (S, H, >= max_seqlen_q, "
                f">= max_seqlen_k) = ({S}, {H}, >={max_seqlen_q}, >={max_seqlen_k}); got "
                f"{tuple(attn_bias.shape)}"
            )
    if bias_offsets is not None and (
        bias_offsets.dtype not in (torch.int64, torch.int32)
        or bias_offsets.dim() != 1
        or bias_offsets.numel() != cu_seqlens_q.numel()
    ):
        raise ValueError(
            "bias_offsets must be a 1-D int64 tensor with one entry per segment plus one, "
            f"like cu_seqlens; got {bias_offsets.dtype} {tuple(bias_offsets.shape)}"
        )
    if out is not None and (out.shape != q.shape or out.dtype != q.dtype):
        raise ValueError("out must match q in shape/dtype")


@oasr_api
def fmha_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: float,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    attn_bias: Optional[torch.Tensor] = None,
    bias_offsets: Optional[torch.Tensor] = None,
    causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
    window_chunk: int = 1,
    bias_by_row: bool = False,
    out: Optional[torch.Tensor] = None,
    validate: bool = True,
    backend: Optional[str] = None,
) -> torch.Tensor:
    """Variable-length (sequence-packed) fused multi-head attention.

    Parameters
    ----------
    q : Tensor
        ``(total_q, H, D)`` packed query (segments concatenated, no batch dim).
    k, v : Tensor
        ``(total_k, H_kv, D)`` packed key/value.
    softmax_scale : float
        Softmax scale (typically ``1/sqrt(D)``).
    cu_seqlens_q, cu_seqlens_k : Tensor
        ``(S+1,)`` int32 prefix sums of per-segment lengths.  Segment ``s``
        spans ``[cu[s], cu[s+1])`` and attends only to itself.
    max_seqlen_q, max_seqlen_k : int
        Host-side max segment lengths (size the kernel tile loop / pos-emb).
    attn_bias : Tensor, optional
        Additive bias (pre-scaled, SDPA semantics), in one of two forms.  With
        ``bias_offsets``, the packed block-diagonal one: a flat buffer whose
        segment-``s`` block is ``(H, T_q_s, T_k_s)`` row-major at
        ``bias_offsets[s]``.  Without, a per-segment ``(S, H, >= max_seqlen_q,
        >= max_seqlen_k)`` bias read through its strides, indexed by each
        segment's *local* query row and key column -- so a broadcast view, one
        per-key row for every segment (``row.expand(S, H, T_q, T_k)``), costs
        one row's memory and the kernel reads one row per K tile.  The
        per-segment form runs on the C++ lane (``auto`` routes it there) and
        SDPA; the CuTeDSL varlen kernel takes the packed form only.
    bias_offsets : Tensor, optional
        ``(S+1,)`` int64 prefix sum of ``H * T_q_s * T_k_s`` block sizes (int32
        is accepted and widened).  64-bit because the buffer outgrows an int32
        index at 256 segments of 1024 frames and 8 heads.  The CuTeDSL varlen
        kernel addresses the buffer itself with 32-bit indices, so a packed
        bias of more than ``2**31 - 1`` elements runs on the C++ lane under
        ``auto`` and raises under ``backend="cute"``.
    causal : bool
        Top-left causal masking *within* each segment.  ``cxx`` only -- the
        CuTeDSL varlen kernel has no causal path and raises rather than
        silently returning the unmasked answer.
    window_left, window_right : int
        Sliding window within each segment; ``-1`` is unbounded on that side.
        ``cxx`` only, same reasoning.
    window_chunk : int
        Query rows that share a window, as in :func:`fmha`; chunks are counted
        from each segment's first row.
    bias_by_row : bool
        The strided bias has a plane per packed query *row*, ``(total_q, H, >=
        max_seqlen_q, >= max_seqlen_k)``, and segment ``s`` reads the one at
        ``cu_seqlens_q[s]``.  For a bias that is a view of scores computed once
        per packed row -- Nemotron's relative shift -- whose planes start where
        their segment does.  Same lanes as the per-segment form.
    out : Tensor, optional
        Pre-allocated ``(total_q, H, D)`` output.
    backend : str, optional
        ``"cxx"``, ``"cute"`` or ``"sdpa"``.  ``None`` takes the process-wide
        selection.  Naming one **requires** it: an unserviceable request raises
        instead of falling back, which is what ``fmha`` already does.

    Returns
    -------
    out : Tensor
        ``(total_q, H, D)``.
    """
    if validate:
        _validate_varlen_inputs(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            attn_bias,
            bias_offsets,
            out,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            bias_by_row=bias_by_row,
        )
        if window_chunk < 1:
            raise ValueError(f"window_chunk must be at least 1, got {window_chunk}")
        if attn_bias is not None and attn_bias.dtype != q.dtype:
            attn_bias = attn_bias.to(q.dtype)
        if cu_seqlens_q.dtype != torch.int32:
            cu_seqlens_q = cu_seqlens_q.to(torch.int32)
        if cu_seqlens_k.dtype != torch.int32:
            cu_seqlens_k = cu_seqlens_k.to(torch.int32)

    if out is None:
        out = torch.empty(
            q.shape,
            dtype=q.dtype,
            device=q.device,
            memory_format=torch.contiguous_format,
        )

    # An explicit `backend=` is a requirement, not a preference.  Until now
    # this function *silently* fell back to SDPA where `fmha` raises, so a
    # `backend="cute"` varlen call could report success having run no kernel at
    # all -- which is exactly the shape of failure `KERNEL_GAPS` exists to make
    # visible.
    explicit = backend is not None
    fused_dtype = q.dtype in (torch.float16, torch.bfloat16)
    windowed = window_left >= 0 or window_right >= 0
    # A per-segment bias (no `bias_offsets`) is served by the C++ lane and
    # SDPA; the CuTeDSL varlen kernel reads the packed form only.
    segment_bias = attn_bias is not None and bias_offsets is None
    # The CuTeDSL varlen kernel indexes the packed bias with 32-bit offsets
    # (its host binding refuses a longer buffer); the C++ lane's are 64-bit.
    bias_elems = attn_bias.numel() if attn_bias is not None and not segment_bias else 0
    wide_bias = bias_elems > _INT32_MAX

    if backend is None:
        # Nobody named one, so the *shape* gets a say, exactly as in `fmha`:
        # causal and windowed varlen exist on the C++ lane only, as does a
        # packed bias past int32, and under `auto` a caller asking for one
        # should be routed to a lane that can serve it rather than told no.
        # A named backend skips this -- naming one means requiring it.
        # No fused lane takes another dtype (fp32, the parity oracles' and the
        # CPU's): the reference serves it, masked or not.
        backend = select_backend() if fused_dtype else "sdpa"
        if (causal or windowed or wide_bias or segment_bias) and backend != "cxx" and fused_dtype:
            # `fmha_backend_for` is the dense arbiter and would answer "cute"
            # here: the CuTeDSL kernel *does* do causal -- just not in its
            # separate varlen kernel, which has no mask argument at all.  So
            # ask the C++ lane directly rather than through a question that is
            # about a different kernel.
            backend = (
                "cxx"
                if fmha_cxx_supports(
                    head_dim=q.size(2),
                    dtype_str="float16" if q.dtype is torch.float16 else "bfloat16",
                    causal=causal,
                    local=windowed,
                )
                else "sdpa"
            )
        elif (
            backend == "cxx"
            and fused_dtype
            and _jit_attention._BACKEND_MODE == "auto"
            and not fmha_cxx_supports(
                head_dim=q.size(2),
                dtype_str="float16" if q.dtype is torch.float16 else "bfloat16",
                causal=causal,
                local=windowed,
            )
        ):
            # `auto` resolved to the C++ lane (`CXX_PREFERRED_SM`) and it cannot
            # tile this head dim; there is no other fused lane on that SM.
            backend = "sdpa"
    elif backend not in ("sdpa", "cute", "cxx"):
        raise ValueError(f"fmha_varlen: unknown backend {backend!r}")

    if backend == "cxx" and fused_dtype:
        return _call_cxx_varlen(
            q,
            k,
            v,
            out,
            softmax_scale=softmax_scale,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            attn_bias=attn_bias,
            bias_offsets=bias_offsets,
            causal=causal,
            window_left=window_left,
            window_right=window_right,
            window_chunk=window_chunk,
            bias_by_row=bias_by_row,
        )

    if (causal or windowed) and backend != "sdpa":
        raise NotImplementedError(
            "fmha_varlen: causal and sliding-window masking are served by the "
            "C++ backend only; use backend='cxx' or backend='sdpa'"
        )

    if segment_bias and backend == "cute" and fused_dtype:
        raise NotImplementedError(
            "fmha_varlen: the CuTeDSL varlen kernel takes a packed block-diagonal bias "
            "(with bias_offsets) only; a per-segment (S, H, rows, cols) bias runs on "
            "backend='cxx' or backend='sdpa'"
        )

    if wide_bias and backend == "cute" and fused_dtype:
        raise NotImplementedError(
            f"fmha_varlen: the CuTeDSL varlen kernel indexes a packed bias with 32-bit "
            f"offsets, and this one has {bias_elems} elements; use backend='cxx' "
            f"or backend='sdpa'"
        )

    if backend == "cute" and fused_dtype and _varlen_cute_available() and not (causal or windowed):
        return _call_cute_dsl_varlen(
            q,
            k,
            v,
            out,
            softmax_scale=softmax_scale,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            attn_bias=attn_bias,
            bias_offsets=bias_offsets,
        )

    if explicit and backend != "sdpa":
        raise NotImplementedError(
            f"fmha_varlen: backend {backend!r} cannot serve dtype {q.dtype} "
            f"(fused paths are fp16/bf16 only)"
            if not fused_dtype
            else f"fmha_varlen: backend {backend!r} is not available in this build"
        )

    return _sdpa_varlen_reference(
        q,
        k,
        v,
        softmax_scale,
        cu_seqlens_q,
        cu_seqlens_k,
        attn_bias,
        bias_offsets,
        out,
        causal=causal,
        window_left=window_left,
        window_right=window_right,
        window_chunk=window_chunk,
        bias_by_row=bias_by_row,
    )


def _varlen_cute_available() -> bool:
    """Whether the CuteDSL varlen kernel path is wired."""
    return _Int32 is not None


def _call_cute_dsl_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    softmax_scale: float,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    attn_bias: Optional[torch.Tensor],
    bias_offsets: Optional[torch.Tensor],
) -> torch.Tensor:
    """Invoke the compiled CuteDSL varlen kernel on packed inputs.

    Single launch over the whole pack: grid ``(ceil(max_seqlen_q/M), S, H)``;
    each CTA builds per-segment ``(1, heads, seqlen, D)`` views via
    ``domain_offset`` so the dense mainloop + helpers run unchanged with zero
    attention padding and no host-side scatter.
    """
    from oasr.jit.attention import get_compiled_fmha_varlen

    H, D = q.size(1), q.size(2)
    H_kv = k.size(1)
    dtype_str = "float16" if q.dtype is torch.float16 else "bfloat16"
    has_bias = attn_bias is not None

    fn = get_compiled_fmha_varlen(
        head_dim=D,
        dtype_str=dtype_str,
        num_heads=H,
        num_kv_heads=H_kv,
        has_bias=has_bias,
        bias_aligned=False,
    )

    q_t = _ensure_canonical(q)
    k_t = _ensure_canonical(k)
    v_t = _ensure_canonical(v)
    o_t = _ensure_canonical(out)
    cu_q = _ensure_canonical(cu_seqlens_q)
    cu_k = _ensure_canonical(cu_seqlens_k)

    if has_bias:
        bias_t = _ensure_canonical(attn_bias)
        if bias_offsets.dtype != torch.int64:
            bias_offsets = bias_offsets.to(torch.int64)
        bias_off_t = _ensure_canonical(bias_offsets)
    else:
        bias_t = _get_dummy_bias(q.dtype, q.device)
        bias_off_t = _get_dummy_bias_offsets(q.device)

    stream = _current_stream()
    fn(
        q_t,
        k_t,
        v_t,
        o_t,
        bias_t,
        bias_off_t,
        cu_q,
        cu_k,
        _Int32(int(max_seqlen_q)),
        _Float32(float(softmax_scale)),
        stream,
    )
    if o_t.data_ptr() != out.data_ptr():
        out.copy_(o_t)
    return out


# ---------------------------------------------------------------------------
# CuteDSL kernel invocation
# ---------------------------------------------------------------------------


def _round_up(n: int, tile: int) -> int:
    return -(-n // tile) * tile


def _paged_table_width(
    attn_bias: Optional[torch.Tensor],
    block_table: torch.Tensor,
    *,
    block_size: int,
) -> int:
    """How many block-table columns :func:`_pad_paged_inputs` leaves.

    The table squared to whole K tiles, then cut to the bias's key axis rounded
    up to a K tile, when there is a bias.  A number, so the C++ lane, which
    needs neither, can size its split decision without the copies.  There it
    feeds only that heuristic (the kernel walks each stream's own length), and
    it is the number the split decision has always seen.
    """
    blocks_per_tile = max(1, _KERNEL_N_BLOCK // max(1, block_size))
    width = _round_up(block_table.size(1), blocks_per_tile)
    if attn_bias is not None:
        width = min(width, _round_up(attn_bias.size(-1), _KERNEL_N_BLOCK) // block_size)
    return width


def _pad_paged_inputs(
    attn_bias: Optional[torch.Tensor],
    block_table: torch.Tensor,
    *,
    block_size: int,
) -> tuple:
    """Pad ``attn_bias`` and square ``block_table`` up to the CuTeDSL kernel's tile.

    For the CuTeDSL lane only.  The C++ lane predicates its page-id read against
    the table's width and its bias read against the bias's own extents
    (``include/oasr/attention/fmha_paged_kv.h``, ``fmha_bias.h``); handed the
    padded bias, it read a whole 64-row tile per streaming chunk of 8 or 16
    query rows.  And the cut below is exact only for a page that divides the K
    tile, which the CuTeDSL lane requires and the others do not: at 13- or
    48-frame pages it dropped a page of real keys from the C++ lane's and the
    SDPA reference's walks.

    Two separate requirements, both about tiles the kernel walks whole.

    **The block table**, with or without a bias.  A paged K tile spans
    ``N_BLOCK // block_size`` pool blocks and the loader indexes them
    *unpredicated* — tile row ``r`` reads
    ``block_table[b, n_block * blocks_per_tile + r // block_size]``.  A table
    whose width is not a multiple of ``blocks_per_tile`` therefore has its last
    tile read past the tensor, and what comes back is not a page id but whatever
    followed it in memory, which the very next line dereferences as one
    (``cudaErrorIllegalAddress``).  Widening with a copy of the last mapped page
    costs nothing real: those columns sit past every row's ``cache_seqlens``, so
    the kernel gives them zero softmax weight, and a page from the pool is finite
    — the one thing masked columns must be.  It only bites when a page is smaller
    than a K tile: ``block_size >= N_BLOCK`` walks one page per tile and can
    never overrun, which is why the encoder's chunk-sized pages never showed it
    and the decoder's 16-token ones do immediately.

    **The bias**, when there is one.  The kernel reads the full
    ``(M_BLOCK, N_BLOCK)`` bias tile without per-row predication, so the bias must
    be padded up to those multiples or an OOB tile read can land in an unmapped
    segment under CUDA Graph capture.  The block table is then trimmed to match so
    the ``ceil(T_kv / N_BLOCK)`` walk only indexes rows we populated — still a
    whole number of tiles, so the widening above is preserved.
    """
    width = _paged_table_width(attn_bias, block_table, block_size=block_size)
    if width > block_table.size(1):
        tail = block_table[:, -1:].expand(-1, width - block_table.size(1))
        block_table = torch.cat([block_table, tail], dim=1)
    elif width < block_table.size(1):
        block_table = block_table[:, :width]

    if attn_bias is None:
        return attn_bias, block_table

    T_q = attn_bias.size(-2)
    T_kv = attn_bias.size(-1)
    T_q_padded = _round_up(T_q, _KERNEL_M_BLOCK)
    T_kv_padded = _round_up(T_kv, _KERNEL_N_BLOCK)

    if T_q_padded > T_q or T_kv_padded > T_kv:
        B, H = attn_bias.shape[:2]
        padded = torch.zeros(
            B,
            H,
            T_q_padded,
            T_kv_padded,
            dtype=attn_bias.dtype,
            device=attn_bias.device,
        )
        padded[:, :, :T_q, :T_kv] = attn_bias
        attn_bias = padded

    return attn_bias, block_table


def _needs_stride_copy(t: torch.Tensor) -> bool:
    """Does the C++ lane have to copy this bias?

    Only one condition: the last dimension must be contiguous, because
    ``StrideBias``'s innermost mode is a compile-time 1.  A bias is read in
    32-bit pairs only where its base and strides allow (``bias_vectorizable``)
    and element by element elsewhere, so its alignment is free.
    """
    return t.stride(-1) != 1


#: The C++ lane moves q, k, v and the output in 128-bit vectors: 16 bytes, which
#: for the 16-bit dtypes it serves (fp16 / bf16, the fp8 lane's query included)
#: is 8 elements.
_VECTOR_BYTES = 16
_VECTOR_ELEMS = 8


def _needs_operand_copy(t: torch.Tensor) -> bool:
    """Does the C++ lane have to copy this q, k, v or output tensor?

    When the 128-bit loads and stores cannot address it: the last dimension
    must be contiguous (``StrideQKV``'s innermost mode is a compile-time 1),
    the base 16-byte aligned, and the stride of every other axis longer than
    one a whole vector -- the launcher refuses anything else, because the
    kernel would stop on a sticky ``misaligned address``.  Everything else --
    head-split views, permuted-but-dense layouts, a capacity buffer's stride
    gap on the *time* axis -- is runtime strides and passes through untouched.
    That is the whole of lever L1: measured on real call-site strides, the
    CuTeDSL path's canonical-stride copy costs 1.24-2.15x of the call
    (`.artifacts/fmha_cpp_validation.md` § L1).

    It runs on every call to the lane, for four tensors, so it is written for
    the case that passes: one ``stride()``, one ``data_ptr()``, and the strides
    OR-ed together; only a stride off the grid pays for looking at the sizes.
    """
    strides = t.stride()
    if strides[-1] != 1 or t.data_ptr() % _VECTOR_BYTES:
        return True
    bits = 0
    for s in strides[:-1]:
        bits |= s
    if not bits % _VECTOR_ELEMS:
        return False
    return any(n > 1 and s % _VECTOR_ELEMS for n, s in zip(t.shape, strides[:-1]))


def _addressable(t: torch.Tensor) -> torch.Tensor:
    """``t`` as the C++ lane can address it, copied only if it has to be.

    A ``clone``, not ``.contiguous()``: a contiguous tensor whose base is off a
    16-byte boundary comes back from ``.contiguous()`` as itself.
    """
    if _needs_operand_copy(t):
        return t.clone(memory_format=torch.contiguous_format)
    return t


def _fmha_kv8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_scale: Optional[torch.Tensor],
    v_scale: Optional[torch.Tensor],
    *,
    softmax_scale: float,
    attn_bias: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    cache_seqstarts: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    causal: bool,
    window_left: int,
    window_right: int,
    window_chunk: int,
    window_offset: int,
    out: Optional[torch.Tensor],
    validate: bool,
    backend: Optional[str],
) -> torch.Tensor:
    """:func:`fmha` over an fp8 KV cache.

    Routed by a declared rule (``oasr.jit.attention.fmha_kv8_backend``), not by
    the dense arbiter: only the C++ lane reads fp8, so the fp8 variants serve the
    call whichever lane the process prefers for served-dtype attention, a shape
    they do not render raises with the reason, and the reference (dequantize,
    then SDPA) runs only where a reference is what was asked for -- CPU, an fp32
    query, ``backend="sdpa"`` or ``OASR_ATTN_BACKEND=sdpa``.
    """
    paged = block_table is not None
    if k.dtype != torch.float8_e4m3fn or v.dtype != torch.float8_e4m3fn:
        raise ValueError("an fp8 KV cache needs both k and v in float8_e4m3fn")
    if k_scale is None or v_scale is None:
        raise ValueError("an fp8 KV cache needs k_scale and v_scale")
    if validate:
        if k.shape != v.shape or k_scale.shape != k.shape[:-1] or v_scale.shape != v.shape[:-1]:
            raise ValueError(
                "fp8 k/v must share a shape and each scale must be its tensor's shape without "
                f"the head dim; got k={tuple(k.shape)} v={tuple(v.shape)} "
                f"k_scale={tuple(k_scale.shape)} v_scale={tuple(v_scale.shape)}"
            )
        if k_scale.dtype != torch.float32 or v_scale.dtype != torch.float32:
            raise ValueError("fp8 KV scales must be float32")
        if paged and cache_seqlens is None:
            raise ValueError("paged mode requires cache_seqlens")
        if cache_seqstarts is not None and cache_seqlens is None:
            raise ValueError("cache_seqstarts requires cache_seqlens (it bounds the window)")
        if cache_seqlens is not None and cache_seqlens.dtype != torch.int32:
            cache_seqlens = cache_seqlens.to(torch.int32)
        if cache_seqstarts is not None and cache_seqstarts.dtype != torch.int32:
            cache_seqstarts = cache_seqstarts.to(torch.int32)
        if block_table is not None and block_table.dtype != torch.int32:
            block_table = block_table.to(torch.int32)

    served = q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)
    if backend is None:
        backend = fmha_kv8_backend() if served else "sdpa"
    elif backend not in ("sdpa", "cute", "cxx"):
        raise ValueError(f"fmha: unknown backend {backend!r}")
    if backend == "cute":
        raise NotImplementedError(
            "fmha: the CuTeDSL backend cannot read an fp8 KV cache; the fp8 variants are "
            "the C++ lane's (backend='cxx'), and backend='sdpa' is the dequantizing reference"
        )
    if backend == "sdpa" or not served:
        from oasr.functionals.kv_quant import QuantizedKv

        ref_dtype = q.dtype if q.dtype.is_floating_point else torch.float32
        reference: torch.Tensor = fmha(
            q,
            QuantizedKv(k, k_scale).dequantize(ref_dtype),
            QuantizedKv(v, v_scale).dequantize(ref_dtype),
            softmax_scale=softmax_scale,
            attn_bias=attn_bias,
            cache_seqlens=cache_seqlens,
            cache_seqstarts=cache_seqstarts,
            block_table=block_table,
            causal=causal,
            window_left=window_left,
            window_right=window_right,
            window_chunk=window_chunk,
            window_offset=window_offset,
            out=out,
            validate=validate,
            backend="sdpa",
        )
        return reference

    B, H, T_q, D = q.shape
    local = window_left >= 0 or window_right >= 0
    dtype_str = "float16" if q.dtype is torch.float16 else "bfloat16"
    why = fmha_kv8_refusal(
        head_dim=D,
        dtype_str=dtype_str,
        paged=paged,
        causal=causal,
        local=local,
        has_bias=attn_bias is not None,
    )
    if why is not None:
        raise NotImplementedError(f"fmha: fp8 KV cannot be served: {why}")

    if paged:
        assert block_table is not None
        block_size = k.size(1)
        # The split decision sees the K extent the served-dtype path sees, so
        # both decide alike for one cache; the table itself is passed as-is,
        # because the C++ loader predicates the page-id read.
        T_k = _paged_table_width(None, block_table, block_size=block_size) * block_size
    else:
        T_k = k.size(2)

    if out is None:
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    out_target = out
    if _needs_operand_copy(out):
        out = torch.empty(out.shape, dtype=out.dtype, device=out.device)
    q = _addressable(q)

    from oasr.jit.fmha import get_fmha_kv8_fn

    splits = _split_count(B=B, H=H, T_q=T_q, T_k=T_k, D=D, causal=False, local=False, kv8=True)
    if splits > 1:
        # Caller-owned workspace, for the reason `_call_cxx` gives (rule 11).
        o_partial = torch.empty((splits, B, H, T_q, D), dtype=torch.float32, device=q.device)
        lse_partial = torch.empty((splits, B, H, T_q), dtype=torch.float32, device=q.device)
        get_fmha_kv8_fn(dtype_str=dtype_str, head_dim=D, paged=paged, split=True)(
            out,
            o_partial,
            lse_partial,
            q,
            k,
            v,
            k_scale,
            v_scale,
            cache_seqlens,
            cache_seqstarts,
            block_table,
            int(splits),
            float(softmax_scale),
        )
    else:
        get_fmha_kv8_fn(dtype_str=dtype_str, head_dim=D, paged=paged)(
            out,
            q,
            k,
            v,
            k_scale,
            v_scale,
            cache_seqlens,
            cache_seqstarts,
            block_table,
            float(softmax_scale),
        )
    if out_target is not out:
        out_target.copy_(out)
    return out_target


@functools.cache
def _multiprocessor_count() -> int:
    """SMs on the current device -- the other half of the split decision.

    Cached, and read once: it is a property of the machine, so re-querying it
    per call would only add a driver round trip to the hot path.
    """
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _split_count(
    *, B: int, H: int, T_q: int, T_k: int, D: int, causal: bool, local: bool, kv8: bool = False
) -> int:
    """How many ways to cut the K range, or 1 for the ordinary kernel.

    Mirrors ``oasr::attention::fmhaNumSplits``, and is pinned equal to it by
    ``tests/kernels/test_fmha_cpp.py``.  Split variants are rendered for
    unmasked dense and paged attention only, so a causal or windowed call falls
    through to the single-CTA path whatever its shape -- see the header of
    ``csrc/templates/fmha_split_template.cu.jinja`` for why that is a
    property of the mask rather than a gap.
    """
    if causal or local:
        return 1
    from oasr.jit.fmha import num_splits, resolve_config, resolve_config_kv8

    tile = (resolve_config_kv8 if kv8 else resolve_config)(_target_sm(), 16, D)
    if not tile.valid:
        return 1
    m_blocks = -(-T_q // tile.block_m)
    n_blocks = -(-T_k // tile.block_n)
    # SMs, not SMs x resident CTAs.  FlashAttention-2 feeds its rule ``2 x SMs``
    # and an occupancy-aware count reads as the obvious generalisation, but it
    # was measured and is worse here: at head_dim 32 (three 28 KB CTAs per SM on
    # an RTX 5090) the slot count made the rule split 7 -> 16 ways and ran
    # 0.895x geomean over 40 decode/streaming shapes (0.57x-1.31x).  This rule's
    # thresholds were calibrated against the SM count; re-calibrate them before
    # changing what they are compared against.
    return num_splits(B * H * m_blocks, n_blocks, _multiprocessor_count())


def _clamp_splits(splits: int, *, T_k: int, D: int, causal: bool, local: bool) -> int:
    """A requested split count cut to what this K range can use (1: do not split).

    Split variants are rendered for unmasked attention only, and every split
    needs at least ``MIN_BLOCKS_PER_SPLIT`` K tiles -- the bound the lane's own
    rule (``fmhaNumSplits``) observes, so a measured setting applied across a
    region never hands a split an empty range.
    """
    if causal or local:
        return 1
    from oasr.jit.fmha import MAX_SPLITS, MIN_BLOCKS_PER_SPLIT, resolve_config

    tile = resolve_config(_target_sm(), 16, D)
    if not tile.valid:
        return 1
    n_blocks = -(-T_k // tile.block_n)
    return max(1, min(int(splits), MAX_SPLITS, n_blocks // MIN_BLOCKS_PER_SPLIT))


@functools.cache
def _target_sm() -> int:
    from oasr.jit.core import _get_target_sm

    return _get_target_sm()


def _call_cxx(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    B: int,
    H: int,
    T_q: int,
    D: int,
    H_kv: int,
    T_k: int,
    paged: bool,
    softmax_scale: float,
    attn_bias: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    cache_seqstarts: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    causal: bool,
    window_left: int = -1,
    window_right: int = -1,
    window_chunk: int = 1,
    window_offset: int = 0,
    splits: Optional[int] = None,
    sm90_tile: Optional[tuple] = None,
) -> torch.Tensor:
    """Invoke the C++ CUTLASS/CuTe kernel.

    Deliberately shorter than :func:`_call_cute_dsl`: there are no DLPack
    descriptors to build, no dummy tensors to stand in for absent optionals, no
    synthesized full-length ``cache_seqlens`` buffer, and no canonical-stride
    copy.  A TVM-FFI call takes the torch tensors as they are and is
    CUDA-graph-capturable for the same reason every other OASR launcher is.

    ``splits`` is a measured split-KV setting (``oasr.jit.attention_select``):
    ``None`` or 0 takes the lane's own rule, 1 never splits, ``s`` splits up to
    ``s`` ways -- fewer when the K range is too short to give each split
    ``MIN_BLOCKS_PER_SPLIT`` tiles, a pure function of the shape again.

    ``sm90_tile`` is a measured Hopper-kernel tile ``(block_m, block_n,
    stages)``: on sm_90 it replaces ``sm90_tile_for``'s rule for a call the
    Hopper kernel serves, and means nothing to a call it does not (a decode
    step, a view TMA cannot address), which runs as an untuned one would.
    """
    from oasr.jit.fmha import get_fmha_fn

    dtype_str = "float16" if q.dtype is torch.float16 else "bfloat16"
    local = window_left >= 0 or window_right >= 0

    # The layouts the kernel cannot address.  Rare enough to be worth a copy
    # rather than a refusal, and named so they show up in a profile.
    q, k, v = _addressable(q), _addressable(k), _addressable(v)
    if attn_bias is not None and _needs_stride_copy(attn_bias):
        attn_bias = attn_bias.contiguous()

    out_target = out
    if _needs_operand_copy(out):
        out = torch.empty(out.shape, dtype=out.dtype, device=out.device)

    # --- sm_90: a single-query step on the Hopper lane ----------------------
    # One query row, no bias, no mask but the key window.  A grouped call's
    # query heads are packed into the rows of one tile -- `(B, H, 1, D)` viewed
    # as `(B, H_kv, H / H_kv, D)`, a prefill of `H / H_kv` rows over the KV
    # heads -- so each K/V row is read once for the group, by wgmma, where the
    # decode kernel below reads it once per query head on CUDA cores.  Measured
    # (`sm90_single_query_splits`): 0.49x the decode kernel's time grouped,
    # 0.91x ungrouped.  What TMA cannot address keeps the decode kernel.
    if T_q == 1 and attn_bias is None and not causal and not local:
        packed = _sm90_pack_single_query(
            q, k, v, out, B=B, H=H, H_kv=H_kv, D=D, dtype_str=dtype_str, paged=paged
        )
        if packed is not None:
            from oasr.jit.fmha import (
                Sm90Tile,
                sm90_clamp_splits,
                sm90_single_query_splits,
                sm90_tile_for,
            )

            q_rows, out_rows = packed
            rows = H // H_kv
            tile = (
                Sm90Tile(*sm90_tile)
                if sm90_tile is not None
                else sm90_tile_for(
                    D,
                    T_q=rows,
                    T_k=T_k,
                    has_bias=False,
                    causal=False,
                    local=False,
                    batch_heads=B * H_kv,
                    num_sms=_multiprocessor_count(),
                )
            )
            if splits:
                n = sm90_clamp_splits(splits, T_k=T_k, tile=tile)
            else:
                n = sm90_single_query_splits(
                    cta_count=B * H_kv * -(-rows // tile.block_m),
                    T_k=T_k,
                    head_dim=D,
                    tile=tile,
                    num_sms=_multiprocessor_count(),
                )
            _call_sm90(
                q_rows,
                k,
                v,
                out_rows,
                dtype_str=dtype_str,
                D=D,
                T_q=rows,
                T_k=T_k,
                paged=paged,
                softmax_scale=softmax_scale,
                attn_bias=None,
                cache_seqlens=cache_seqlens,
                cache_seqstarts=cache_seqstarts,
                block_table=block_table,
                causal=False,
                local=False,
                window_left=-1,
                window_right=-1,
                splits=n,
                tile=(tile.block_m, tile.block_n, tile.stages),
            )
            if out_target is not out:
                out_target.copy_(out)
            return out_target

    # --- a single-query decode step: the CUDA-core decode kernel ------------
    # One query row, no bias, no mask but the key window -- where the kernel is
    # built (`decode_supported`: sm_90+ for its cluster merge, measured on
    # sm_120) and, on sm_90, where the Hopper lane above cannot address it.
    # Its split count is a pure function of shape and SM count, like the MMA
    # path's (rule 11); a measured `cxx_s{n}` caps it the same way.
    if T_q == 1 and attn_bias is None and not causal and not local:
        from oasr.jit.fmha import (
            clamp_decode_splits,
            decode_num_splits,
            decode_supported,
            get_fmha_decode_fn,
        )

        if decode_supported(sm=_target_sm(), dtype_str=dtype_str, head_dim=D):
            if not splits:
                n = decode_num_splits(B * H, T_k, _multiprocessor_count())
            else:
                n = clamp_decode_splits(splits, T_k)
            get_fmha_decode_fn(dtype_str=dtype_str, head_dim=D, paged=paged)(
                out,
                q,
                k,
                v,
                cache_seqlens,
                cache_seqstarts,
                block_table,
                int(n),
                float(softmax_scale),
            )
            if out_target is not out:
                out_target.copy_(out)
            return out_target

    # --- sm_90: the warp-specialized wgmma/TMA lane ------------------------
    # Same semantics and arguments as the Ampere-class collective below; it
    # takes every call TMA can address (`_sm90_lane_serves`), with its tile
    # chosen from the shape and the SM count alone (`sm90_tile_for`, rule 11),
    # and its key range split by that tile's grid (`sm90_splits`), not the
    # Ampere-class one the C++ lane's own count assumes.
    if _sm90_lane_serves(q, k, v, out, D=D, dtype_str=dtype_str, paged=paged):
        from oasr.jit.fmha import Sm90Tile, sm90_clamp_splits, sm90_splits, sm90_tile_for

        masked_call = causal or local
        tile = (
            Sm90Tile(*sm90_tile)
            if sm90_tile is not None
            else sm90_tile_for(
                D,
                T_q=T_q,
                T_k=T_k,
                has_bias=attn_bias is not None,
                causal=causal and not local,
                local=local,
                batch_heads=B * H,
                num_sms=_multiprocessor_count(),
            )
        )
        if masked_call:
            splits = 1  # split variants are rendered for unmasked attention only
        elif not splits:
            splits = sm90_splits(
                batch_heads=B * H, T_q=T_q, T_k=T_k, tile=tile, num_sms=_multiprocessor_count()
            )
        elif splits > 1:
            splits = sm90_clamp_splits(splits, T_k=T_k, tile=tile)
        _call_sm90(
            q,
            k,
            v,
            out,
            dtype_str=dtype_str,
            D=D,
            T_q=T_q,
            T_k=T_k,
            paged=paged,
            softmax_scale=softmax_scale,
            attn_bias=attn_bias,
            cache_seqlens=cache_seqlens,
            cache_seqstarts=cache_seqstarts,
            block_table=block_table,
            causal=causal and not local,
            local=local,
            window_left=window_left,
            window_right=window_right,
            window_chunk=window_chunk,
            window_offset=window_offset,
            splits=splits,
            tile=(tile.block_m, tile.block_n, tile.stages),
        )
        if out_target is not out:
            out_target.copy_(out)
        return out_target

    # --- split-KV (flash decoding) ---------------------------------------
    # Worth it exactly when the unsplit grid cannot fill the machine, which at
    # these shapes means a decode step: `B*H*m_blocks` CTAs against 170 SMs.
    # `_split_count` is a pure function of shape and SM count -- never of
    # capture state (rule 11) -- so eager and a replayed graph take the same
    # path and therefore sum the partials in the same order.
    if not splits:
        splits = _split_count(B=B, H=H, T_q=T_q, T_k=T_k, D=D, causal=causal, local=local)
    elif splits > 1:
        splits = _clamp_splits(splits, T_k=T_k, D=D, causal=causal, local=local)

    if splits > 1:
        fn = get_fmha_fn(
            dtype_str=dtype_str,
            head_dim=D,
            has_bias=attn_bias is not None,
            paged=paged,
            split=True,
        )
        # Allocated here, from torch's caching allocator, and not by the
        # launcher: `oasr::getCachedWorkspace` branches on
        # `cudaStreamIsCapturing` and hands back null during capture. Torch's
        # allocator serves a capture from the graph-private pool, so this is
        # the graph-safe half of the same job.
        o_partial = torch.empty((splits, B, H, T_q, D), dtype=torch.float32, device=q.device)
        lse_partial = torch.empty((splits, B, H, T_q), dtype=torch.float32, device=q.device)
        fn(
            out,
            o_partial,
            lse_partial,
            q,
            k,
            v,
            attn_bias,
            cache_seqlens,
            cache_seqstarts,
            block_table,
            int(splits),
            float(softmax_scale),
            int(window_left),
            int(window_right),
        )
        if out_target is not out:
            out_target.copy_(out)
        return out_target

    fn = get_fmha_fn(
        dtype_str=dtype_str,
        head_dim=D,
        causal=causal and not local,
        local=local,
        has_bias=attn_bias is not None,
        paged=paged,
    )
    fn(
        out,
        q,
        k,
        v,
        attn_bias,
        cache_seqlens,
        cache_seqstarts,
        block_table,
        float(softmax_scale),
        int(window_left),
        int(window_right),
        int(window_chunk),
        int(window_offset),
    )
    if out_target is not out:
        out_target.copy_(out)
    return out_target


def _sm90_lane_serves(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    D: int,
    dtype_str: str,
    paged: bool,
) -> bool:
    """Does the Hopper lane take this call?

    sm_90, head dim 64 or 128, ``OASR_FMHA_SM90`` not ``0``, and what TMA can
    address: 16-byte aligned bases and strides for q, k, v and the output, and
    pages of a multiple of 16 rows.  The launcher's own check
    (``fmhaSm90Addressable``) is the same rule; it refuses rather than falls
    back, so asking first is what keeps a misaligned view on the Ampere-class
    collective instead of raising.  The bias needs nothing: an unaligned one is
    read from global memory instead of through TMA.
    """
    from oasr.jit.fmha import sm90_cell_supported, sm90_lane_enabled

    if D not in (64, 128) or not sm90_lane_enabled():
        return False
    if not sm90_cell_supported(sm=_target_sm(), dtype_str=dtype_str, head_dim=D):
        return False
    for t in (q, k, v, out):
        if t.data_ptr() % _VECTOR_BYTES:
            return False
        if any((st * t.element_size()) % _VECTOR_BYTES for st in t.stride()[:-1]):
            return False
    return not paged or k.size(1) % 16 == 0


def _sm90_pack_single_query(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    B: int,
    H: int,
    H_kv: int,
    D: int,
    dtype_str: str,
    paged: bool,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """A single-query step as the Hopper lane's rows, or ``None`` if it cannot take it.

    ``q`` and ``out`` are ``(B, H, 1, D)``; the views returned are
    ``(B, H_kv, H / H_kv, D)``: each KV head's query heads become the rows of
    one unmasked prefill, which computes the same thing because nothing but
    the key window masks a decode step and every row sees the same keys.
    Dropping the length-1 query axis and splitting the head axis is always a
    view, never a copy.  ``None`` when the lane does not serve the views
    (``_sm90_lane_serves``: not sm_90, a head dim it is not built for, or
    something TMA cannot address).
    """
    if B <= 0 or H_kv <= 0 or H % H_kv:
        return None
    try:
        q_rows = q.view(B, H_kv, H // H_kv, D)
        out_rows = out.view(B, H_kv, H // H_kv, D)
    except RuntimeError:
        return None
    if not _sm90_lane_serves(q_rows, k, v, out_rows, D=D, dtype_str=dtype_str, paged=paged):
        return None
    return q_rows, out_rows


#: Columns a re-staged bias row is padded to: 16 bytes of a 16-bit dtype.
_SM90_BIAS_ROW = 8


def _sm90_bias_rows(bias: torch.Tensor) -> torch.Tensor:
    """Re-stage a bias whose rows start on odd 2-byte boundaries into 16-byte rows.

    Such a bias (an odd row stride) cannot ride the Hopper lane's TMA stage and
    is read element by element instead, which on H100 cost 117 us against 23 us
    for the same values in aligned rows (U2++ offline, ``B = 64``, ``T = 249``).
    One copy into rows padded to ``_SM90_BIAS_ROW`` columns costs a read and a
    write of the bias and wins every time the rows are odd; rows that are only
    4-byte aligned already load in pairs, and there the copy measured slower,
    so those are left alone.  Broadcast (stride-0) dimensions stay broadcast.
    The padding columns lie outside the view handed on, so the kernel never
    reads them (TMA zero-fills past the view's extent).

    A pure function of the layout, never of capture state (rule 11); the
    buffer comes from torch's allocator, so a captured graph owns it.
    """
    if bias.stride(-2) % 2 == 0 or bias.size(-2) <= 1:
        return bias
    index = tuple(slice(0, 1) if st == 0 else slice(None) for st in bias.stride()[:-2])
    base = bias[index]
    width = base.size(-1)
    padded = -(-width // _SM90_BIAS_ROW) * _SM90_BIAS_ROW
    staged = torch.empty(*base.shape[:-1], padded, dtype=base.dtype, device=base.device)
    staged = staged[..., :width]
    staged.copy_(base)
    return staged.expand(bias.shape)


def _call_sm90(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    dtype_str: str,
    D: int,
    T_q: int,
    T_k: int,
    paged: bool,
    softmax_scale: float,
    attn_bias: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    cache_seqstarts: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    causal: bool,
    local: bool,
    window_left: int,
    window_right: int,
    splits: int,
    tile: Optional[tuple] = None,
    window_chunk: int = 1,
    window_offset: int = 0,
) -> None:
    """Invoke the Hopper lane (``include/oasr/attention/fmha_kernel_sm90.h``).

    ``tile`` is a measured ``(block_m, block_n, stages)``; ``None`` takes the
    lane's rule (``sm90_tile_for``).  Either way a bias variant runs it fitted
    (``sm90_fit_bias``, in the launcher).
    """
    from oasr.jit.fmha import Sm90Tile, get_fmha_sm90_fn, sm90_tile_for

    if attn_bias is not None:
        attn_bias = _sm90_bias_rows(attn_bias)

    if tile is None:
        rule = sm90_tile_for(
            D,
            T_q=T_q,
            T_k=T_k,
            has_bias=attn_bias is not None,
            causal=causal,
            local=local,
            batch_heads=q.size(0) * q.size(1),
            num_sms=_multiprocessor_count(),
        )
    else:
        rule = Sm90Tile(*tile)
    fn = get_fmha_sm90_fn(
        dtype_str=dtype_str,
        head_dim=D,
        causal=causal,
        local=local,
        has_bias=attn_bias is not None,
        paged=paged,
        split=splits > 1,
        tile=(rule.block_m, rule.block_n, rule.stages),
    )
    if splits > 1:
        # Graph-safe workspace from torch's allocator, as for the Ampere lane.
        B, H = q.size(0), q.size(1)
        o_partial = torch.empty((splits, B, H, T_q, D), dtype=torch.float32, device=q.device)
        lse_partial = torch.empty((splits, B, H, T_q), dtype=torch.float32, device=q.device)
        fn(
            out,
            o_partial,
            lse_partial,
            q,
            k,
            v,
            attn_bias,
            cache_seqlens,
            cache_seqstarts,
            block_table,
            int(splits),
            float(softmax_scale),
            int(window_left),
            int(window_right),
        )
        return
    fn(
        out,
        q,
        k,
        v,
        attn_bias,
        cache_seqlens,
        cache_seqstarts,
        block_table,
        float(softmax_scale),
        int(window_left),
        int(window_right),
        int(window_chunk),
        int(window_offset),
    )


def _call_cxx_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    softmax_scale: float,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    attn_bias: Optional[torch.Tensor],
    bias_offsets: Optional[torch.Tensor],
    causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
    window_chunk: int = 1,
    bias_by_row: bool = False,
) -> torch.Tensor:
    """Invoke the C++ kernel on packed inputs.

    The *same* compiled variant the dense path uses: a packed tensor is a dense
    one with a zero batch stride and a per-segment row offset, so only the
    arguments differ.  That is why causal, sliding-window and GQA come free here
    while the CuTeDSL lane needs a second kernel for varlen and still has none
    of the three.
    """
    from oasr.jit.fmha import get_fmha_fn

    dtype_str = "float16" if q.dtype is torch.float16 else "bfloat16"
    local = window_left >= 0 or window_right >= 0
    D = q.size(2)

    q, k, v = _addressable(q), _addressable(k), _addressable(v)
    if attn_bias is not None:
        if bias_offsets is not None:
            # A packed bias is one flat buffer, read without its strides.
            if not attn_bias.is_contiguous():
                attn_bias = attn_bias.contiguous()
        elif _needs_stride_copy(attn_bias):
            # A per-segment one is read through them, broadcasts included.
            attn_bias = attn_bias.contiguous()
    if bias_offsets is not None and bias_offsets.dtype != torch.int64:
        bias_offsets = bias_offsets.to(torch.int64)
    if cu_seqlens_q.dtype != torch.int32:
        cu_seqlens_q = cu_seqlens_q.to(torch.int32)
    if cu_seqlens_k.dtype != torch.int32:
        cu_seqlens_k = cu_seqlens_k.to(torch.int32)

    out_target = out
    if _needs_operand_copy(out):
        out = torch.empty(out.shape, dtype=out.dtype, device=out.device)

    fn = get_fmha_fn(
        dtype_str=dtype_str,
        head_dim=D,
        causal=causal and not local,
        local=local,
        has_bias=attn_bias is not None,
        paged=False,
        varlen=True,
    )
    fn(
        out,
        q,
        k,
        v,
        attn_bias,
        bias_offsets,
        cu_seqlens_q,
        cu_seqlens_k,
        int(max_seqlen_q),
        int(max_seqlen_k),
        float(softmax_scale),
        int(window_left),
        int(window_right),
        int(window_chunk),
        bool(bias_by_row),
    )
    if out_target is not out:
        out_target.copy_(out)
    return out_target


@functools.lru_cache(maxsize=None)
def _hopper_kernel_takes(D: int, m_block: int, n_block: int, paged: bool, block_size: int) -> bool:
    """``FmhaSm90.hopper_supports``, memoised: it is asked on every call."""
    from oasr.kernels.cute.attention.fmha_sm90 import FmhaSm90

    return FmhaSm90.hopper_supports(
        head_dim=D,
        m_block_size=m_block,
        n_block_size=n_block,
        paged=paged,
        block_size=block_size,
    )


def _cute_hopper_runs(
    *, D: int, paged: bool, block_size: int, m_block: int = 64, n_block: int = 64
) -> bool:
    """Does the CuTeDSL lane's warp-specialized kernel run this tile, else its
    Ampere-class mainloop?  The question ``_compiled_fmha`` asks: sm_90 with
    ``OASR_FMHA_SM90`` not ``0`` (``cute_hopper_enabled``), and a head dim, tile
    and page size the kernel is built for.  At the default ``64 x 64`` it is
    whether the lane takes the call at all, before a tile is chosen."""
    from oasr.jit.attention import cute_hopper_enabled

    return cute_hopper_enabled() and _hopper_kernel_takes(D, m_block, n_block, paged, block_size)


@functools.lru_cache(maxsize=4096)
def _cute_hopper_tile(
    D: int,
    T_q: int,
    T_k: int,
    batch_heads: int,
    has_bias: bool,
    causal: bool,
    paged: bool,
    block_size: int,
    num_sms: int,
) -> tuple:
    """The CuTeDSL tile of an untuned call on sm_90.

    ``sm90_tile_for`` -- the C++ Hopper kernel's rule, a pure function of the
    shape and the SM count (rule 11) -- picks ``(block_m, block_n)``, with one
    measured exception: an unbiased causal call longer than one 128-row tile
    takes 128 x 64.  The rule's 64 x 64 there leans on the C++ kernel's
    one-warpgroup efficiency, which this kernel does not match: over causal
    sweeps on H100 (``T`` 256-4096, ``B * H`` 16-512) 128 x 64 was 1.05-1.45x
    faster here at both head dims.  The K tile stays 64 wide, as the rule
    keeps every masked one, so a causal mask and the same mask passed as an
    ``-inf`` bias still walk the same K tiles and agree bit for bit (128 x 128
    was a further 1.1-1.2x at head dim 128, and would break that).  A tile the
    warp-specialized kernel is not built for falls to the lane's default.  The
    thread count is the Ampere-class mainloop's and means nothing to the
    Hopper kernel.
    """
    from oasr.jit.fmha import sm90_tile_for

    if causal and not has_bias and T_q > 128 and D in (64, 128):
        block_m, block_n = 128, 64
    else:
        rule = sm90_tile_for(
            D,
            T_q=T_q,
            T_k=T_k,
            has_bias=has_bias,
            causal=causal,
            local=False,
            batch_heads=batch_heads,
            num_sms=num_sms,
        )
        block_m, block_n = rule.block_m, rule.block_n
    if _hopper_kernel_takes(D, block_m, block_n, paged, block_size):
        return (block_m, block_n, _CUTE_DEFAULT_TILE[2])
    return _CUTE_DEFAULT_TILE


def _cute_tma_operand(t: torch.Tensor, *, paged: bool = False, output: bool = False):
    """``t`` as the CuTeDSL Hopper kernel's TMA can address it -- a view when it can.

    TMA wants the last dimension contiguous, a 16-byte aligned base, and every
    other stride a whole 16 bytes (8 elements of a 16-bit type).  A head-split
    view of a packed projection -- the Conformer's q, its fused 768-wide k / v,
    the AED decoder's cross-attention memory -- passes untouched; the canonical
    copy the Ampere-class kernel needs (``_ensure_canonical``) cost the U2++
    rescoring forward 61 ms of device time a 400-utterance pass.

    A length-1 axis may carry any stride (``torch`` leaves the pre-transpose one
    there), which a descriptor would still have to encode: it is rewritten,
    for free, as the next axis's extent.  A zero stride on a longer axis -- a
    broadcast -- is copied: the descriptor is not asked to encode one.  A paged
    pool must keep its pages' rows consecutive (``stride[0] == block_size *
    stride[1]``), which the kernel's row view of it assumes.

    ``output``: the buffer is written, never read, so a copy is a fresh
    canonical tensor (the caller copies the result back), not a clone.
    """
    strides = list(t.stride())
    ok = strides[-1] == 1 and t.data_ptr() % _VECTOR_BYTES == 0
    if ok and paged and t.dim() == 4:
        ok = strides[0] == t.size(1) * strides[1]
    rewritten = False
    for i in range(t.dim() - 2, -1, -1):
        if not ok:
            break
        if t.size(i) == 1:
            if strides[i] % _VECTOR_ELEMS:
                strides[i] = strides[i + 1] * t.size(i + 1)
                rewritten = True
        elif strides[i] == 0 or strides[i] % _VECTOR_ELEMS:
            ok = False
    if not ok:
        if output:
            return torch.empty(t.shape, dtype=t.dtype, device=t.device)
        return t.clone(memory_format=torch.contiguous_format)
    return t.as_strided(t.shape, strides) if rewritten else t


def _get_dummy_partial(device: torch.device) -> torch.Tensor:
    """The cached zero-rank fp32 stand-in for split-KV's partials when a
    CuTeDSL Hopper-class variant does not split (``cute_takes_partials``)."""
    idx = device.index if device.index is not None else 0
    t = _dummy_partial_cache.get(idx)
    if t is None:
        t = torch.empty((), dtype=torch.float32, device=device)
        _dummy_partial_cache[idx] = t
    return t


def _call_cute_dsl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    B: int,
    H: int,
    T_q: int,
    D: int,
    H_kv: int,
    T_k: int,
    paged: bool,
    block_size: int,
    softmax_scale: float,
    attn_bias: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    causal: bool = False,
    cache_seqstarts: Optional[torch.Tensor] = None,
    tile: Optional[tuple] = None,
    splits: Optional[int] = None,
    resolved_splits: Optional[int] = None,
) -> torch.Tensor:
    """Invoke the TVM-FFI compiled CuteDSL kernel with raw torch tensors.

    ``tile`` is a measured ``(m_block, n_block, num_threads)``
    (``oasr.jit.attention_select``); ``None`` is the kernel's default 64x64 on
    four warps.

    ``splits`` is split-KV, which only the warp-specialized sm_90 kernel has,
    with the C++ lane's contract: ``None`` or 0 takes the lane's rule, 1 never
    splits, ``s`` splits up to ``s`` ways (fewer when the key range is too
    short).  The rule *is* the C++ Hopper lane's -- ``sm90_single_query_splits``
    for a single-query step, ``sm90_splits`` for an unmasked prefill, none under
    a causal mask -- so at one tile and one split count the two lanes compute
    the same partials and combine them the same way, bit for bit.  A pure
    function of shape and SM count (rule 11).  ``resolved_splits`` is the count
    a packed single-query step already derived, passed down as final.

    ``oasr/jit/attention.py`` builds the callable with
    ``cute.compile(..., options="--enable-tvm-ffi")`` and
    ``from_dlpack(..., enable_tvm_ffi=True)``, so the compiled ``fn``
    accepts torch tensors directly -- no per-call DLPack wrappers needed.
    This is the same pattern Flash Attention's ``flash_attn/cute`` uses;
    it is the only kernel-side call pattern that is safe to capture into
    a ``torch.cuda.CUDAGraph`` and replay across mutating chunks (the
    legacy per-call wrapper produced fresh Python capsule objects whose
    ownership was freed between replays, causing in-graph
    ``CUDA_ERROR_ILLEGAL_ADDRESS``).
    """
    from oasr.jit.attention import cute_takes_partials, get_compiled_fmha_combine
    from oasr.jit.fmha import Sm90Tile, sm90_clamp_splits, sm90_single_query_splits, sm90_splits

    dtype_str = "float16" if q.dtype is torch.float16 else "bfloat16"
    device = q.device
    num_sms = _multiprocessor_count()

    hopper = _cute_hopper_runs(D=D, paged=paged, block_size=block_size)
    if (
        hopper
        and resolved_splits is None
        and T_q == 1
        and attn_bias is None
        and not causal
        and H % H_kv == 0
    ):
        # A single-query step on the CuTeDSL Hopper kernel, its query heads
        # packed per KV head exactly as the C++ lane packs them
        # (`_sm90_pack_single_query`): `(B, H, 1, D)` viewed as
        # `(B, H_kv, H / H_kv, D)` is an unmasked prefill over the KV heads,
        # which reads each K/V row once per group instead of once per query
        # head, in one 64-row tile.  Nothing but the per-stream key window
        # masks such a step, and every packed row sees the same keys.  Its
        # keys are split by the C++ lane's single-query rule, which counts the
        # machine in CTA slots: a decode batch's tail -- a few streams left --
        # runs 6-60 CTAs over a 1500-frame Whisper memory otherwise (1.7-2.5x
        # the C++ lane's device time there).  A named tile is the packed call's,
        # as `sm90_tile` is for the C++ lane.
        group = H // H_kv
        packed = False
        rows: Optional[Tuple[torch.Tensor, torch.Tensor]]
        try:
            rows = (q.view(B, H_kv, group, D), out.view(B, H_kv, group, D))
        except RuntimeError:
            rows = None
        if rows is not None:
            # One query head per KV head is already the packed layout: resolve
            # the count here rather than re-enter for an identity view.
            packed = group > 1
            m_rows, n_cols, _ = (
                tile
                if tile is not None
                else _cute_hopper_tile(
                    D, group, T_k, B * H_kv, False, False, paged, block_size, num_sms
                )
            )
            step_tile = Sm90Tile(int(m_rows), int(n_cols), 2)
            if not splits:
                n_splits = sm90_single_query_splits(
                    cta_count=B * H_kv * -(-group // step_tile.block_m),
                    T_k=T_k,
                    head_dim=D,
                    tile=step_tile,
                    num_sms=num_sms,
                )
            else:
                n_splits = sm90_clamp_splits(splits, T_k=T_k, tile=step_tile)
            resolved_splits = n_splits
        if rows is not None and packed:
            _call_cute_dsl(
                rows[0],
                k,
                v,
                rows[1],
                B=B,
                H=H_kv,
                T_q=group,
                D=D,
                H_kv=H_kv,
                T_k=T_k,
                paged=paged,
                block_size=block_size,
                softmax_scale=softmax_scale,
                attn_bias=None,
                cache_seqlens=cache_seqlens,
                block_table=block_table,
                causal=False,
                cache_seqstarts=cache_seqstarts,
                tile=tile,
                resolved_splits=resolved_splits,
            )
            return out
    if tile is None and hopper:
        tile = _cute_hopper_tile(
            D,
            T_q,
            T_k,
            B * H,
            attn_bias is not None,
            causal,
            paged,
            block_size,
            num_sms,
        )

    m_block, n_block, num_threads = tile if tile is not None else _CUTE_DEFAULT_TILE
    hopper = hopper and _cute_hopper_runs(
        D=D, paged=paged, block_size=block_size, m_block=int(m_block), n_block=int(n_block)
    )

    # Split-KV: the warp-specialized kernel's, by the C++ Hopper lane's rule.
    n_splits = 1
    if hopper and not causal:
        hopper_tile = Sm90Tile(int(m_block), int(n_block), 2)
        if resolved_splits is not None:
            n_splits = int(resolved_splits)
        elif not splits:
            n_splits = sm90_splits(
                batch_heads=B * H, T_q=T_q, T_k=T_k, tile=hopper_tile, num_sms=num_sms
            )
        elif splits > 1:
            n_splits = sm90_clamp_splits(splits, T_k=T_k, tile=hopper_tile)

    # When bias is present, prefer the vectorized rmem-load path. The
    # ``bias_aligned`` flag tells the kernel that the bias trailing-axis
    # stride (= T_k * 2 B for fp16/bf16) is divisible by 4 B so a b32
    # col-pair load is always safe. Falls back to a slower predicated path
    # for odd T_k (e.g. real-world ASR T_k = 33/249 audio frames).
    bias_aligned = attn_bias is not None and (attn_bias.size(-1) % 2 == 0)
    bias_t = None
    if attn_bias is not None and hopper and attn_bias.stride(-1) == 1:
        # The warp-specialized kernel reads the bias through its own strides
        # (`_compiled_fmha`): a broadcast or padded bias is handed on as it is,
        # and `bias_aligned` says whether column pairs load as one word.  An
        # odd-width one is *not* re-staged as for the C++ lane
        # (`_sm90_bias_rows`): this kernel reads its interior tiles
        # unpredicated, element by element, which measured faster than the
        # copy (H100, U2++ offline B = 64, T = 249: 62 us against 75 with it).
        # A pure function of the layout (rule 11).
        bias_t = attn_bias
        bias_aligned = bias_t.data_ptr() % 4 == 0 and all(
            st % 2 == 0 for st in bias_t.stride()[:-1]
        )

    fn = get_compiled_fmha(
        head_dim=D,
        dtype_str=dtype_str,
        num_heads=H,
        num_kv_heads=H_kv,
        has_bias=(attn_bias is not None),
        paged=paged,
        block_size=block_size,
        m_block=int(m_block),
        n_block=int(n_block),
        num_threads=int(num_threads),
        bias_aligned=bias_aligned,
        causal=causal,
        has_seqstart=(cache_seqstarts is not None),
        split=n_splits > 1,
    )

    if hopper:
        # Read through their own strides (`_cute_tma_operand`): a view is not copied.
        q_t = _cute_tma_operand(q)
        k_t = _cute_tma_operand(k, paged=paged)
        v_t = _cute_tma_operand(v, paged=paged)
        o_t = _cute_tma_operand(out, output=True)
    else:
        # Q/K/V/O must have strictly canonical row-major strides; see
        # ``_ensure_canonical`` for why ``.is_contiguous()`` alone is unsafe.
        q_t = _ensure_canonical(q)
        k_t = _ensure_canonical(k)
        v_t = _ensure_canonical(v)
        o_t = _ensure_canonical(out)

    if bias_t is None:
        bias_t = (
            _ensure_canonical(attn_bias)
            if attn_bias is not None
            else _get_dummy_bias(q.dtype, device)
        )

    # cache_seqlens: synthesize a (B,) tensor of T_k in offline mode;
    # otherwise use the caller's tensor.
    if cache_seqlens is not None:
        seqlens_t = _ensure_canonical(cache_seqlens)
    else:
        seqlens_t = _get_offline_seqlens(B, T_k, device)

    # cache_seqstarts: a zero-rank dummy when absent — the kernel was compiled
    # with ``has_seqstart=False``, so the predicate reading it is compiled out.
    if cache_seqstarts is not None:
        seqstarts_t = _ensure_canonical(cache_seqstarts)
    else:
        seqstarts_t = _get_dummy_block_table(device)

    if block_table is not None:
        block_table_t = _ensure_canonical(block_table)
    else:
        block_table_t = _get_dummy_block_table(device)

    stream = _current_stream()
    # TVM-FFI compiled callable accepts torch tensors directly.
    args = (
        q_t,
        k_t,
        v_t,
        o_t,
        bias_t,
        seqlens_t,
        seqstarts_t,
        block_table_t,
        _Float32(float(softmax_scale)),
        stream,
    )
    if n_splits > 1:
        # Graph-safe workspace from torch's allocator, as for the C++ lane.
        o_partial = torch.empty((n_splits, B, H, T_q, D), dtype=torch.float32, device=device)
        lse_partial = torch.empty((n_splits, B, H, T_q), dtype=torch.float32, device=device)
        fn(*args, o_partial, lse_partial)
        get_compiled_fmha_combine(head_dim=D, dtype_str=dtype_str)(
            o_t, o_partial, lse_partial, stream
        )
    elif cute_takes_partials():
        dummy = _get_dummy_partial(device)
        fn(*args, dummy, dummy)
    else:
        fn(*args)
    # When ``out`` could not be written in place (a layout the kernel cannot
    # address) the kernel wrote a fresh buffer: copy the result back so the
    # caller's reference observes the output.  ``fmha``'s ``out is None`` path
    # allocates canonical-contiguous, so this guard only fires when the caller
    # hands in such a pre-allocated ``out``.
    if o_t.data_ptr() != out.data_ptr():
        out.copy_(o_t)
    return out
