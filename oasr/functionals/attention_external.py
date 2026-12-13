# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""External attention libraries as :func:`~oasr.functionals.attention.fmha` lanes.

Three libraries beside torch's own SDPA pick (the ``sdpa`` lane):

* ``cudnn`` -- SDPA's cuDNN backend, forced.  Takes every mask :func:`fmha`
  can express, as the one tensor the reference builds (``_sdpa_mask``), and a
  paged K/V gathered dense first.
* ``fa3`` -- FlashAttention-3 (``flash_attn_3``, sm_90): the Hopper kernel OASR's
  own was measured against.  Called through its registered op, so the output
  lands in the caller's buffer and the call is graph-capturable.
* ``flashinfer`` -- FlashInfer's batch prefill (its Hopper kernels on sm_90).
  A dense ``(B, H_kv, T_k, D)`` K/V *is* an HND paged cache with one page a
  row, so it is passed as one, with no copy.

None of them is a dependency.  Each is selected only where it is asked for:
``fmha(..., backend="fa3")`` (required: a call it cannot serve raises), or a
tuning file built with ``oasr tune build --family fmha --allow-external``
(:mod:`oasr.jit.attention_select`), where a region naming one is served only
in a process that can import it and falls through to the next tier elsewhere.

Semantics
---------
A lane serves a call only where it computes exactly what :func:`fmha` means.
Two facts decide most refusals:

* **Bias.** FlashAttention-3 and FlashInfer have no additive bias.
* **The causal / window diagonal.** :func:`fmha`'s is top-left aligned (query
  row ``r`` against key column ``c``, as torch's ``is_causal``); both libraries
  align it bottom-right, to each row's *valid* key length.  The two agree only
  when ``T_q == T_k`` and nothing shortens a row -- no ``cache_seqlens``, no
  page table -- which is the only masked call they are given.

An unmasked call with per-row lengths and left padding is FlashAttention-3's
``seqused_k`` / ``leftpad_k`` exactly, empty rows included (zeros, as the fused
lanes write).  FlashInfer plans every batch on the host from its row lengths,
so it takes only calls whose lengths are the tensor extents.

Two costs a steady-state measurement cannot see, and why a region naming one
of these is opt-in:

* cuDNN builds an execution plan the first time it meets a shape -- 38-41 ms,
  measured on H100 (``oasr.functionals.attention.sdpa``) -- so an eager stream
  of new key lengths pays it per call.  A graphed shape pays it at capture.
* FlashInfer plans one wrapper per shape (0.7 ms on the host) and keeps it, with
  its 8 MiB device and 8 MiB pinned plan buffers, for the life of the process:
  a captured graph reads the plan at the address it was captured with, so it
  is never freed (AGENTS.md: a tensor a graph reads must outlive it).

cuDNN's single-query path is refused outright: on sm_90 it is not run-to-run
reproducible (``oasr.functionals.attention.sdpa``), and a decode step is
exactly that call.

Every refusal is a function of the call's shapes, strides and which optional
tensors it passes -- never of device data or CUDA-graph capture state
(AGENTS.md rule 11).
"""

from __future__ import annotations

import functools
import importlib.metadata
import logging
import threading
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger("oasr.functionals.attention")

__all__ = [
    "LANES",
    "unavailable",
    "versions",
    "static_refusal",
    "call_refusal",
    "run",
    "note_refusal",
    "refusal_report",
    "reset_refusals",
]

#: The external lanes this module serves (``sdpa`` is the functional's own).
LANES = ("cudnn", "fa3", "flashinfer")

#: Head dims each library is built for: FlashInfer's prefill kernels, and the
#: range FlashAttention-3 and cuDNN take (a multiple of 8 up to 256; a build
#: that left some out refuses at launch, which the tuner records per arm).
_FLASHINFER_HEAD_DIMS = (64, 128, 256)

#: ``{(lane, reason): calls}`` a tuned region sent here and the lane refused.
_REFUSED: "Counter[Tuple[str, str]]" = Counter()


# =============================================================================
# Availability
# =============================================================================


def _device_sm() -> Optional[int]:
    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


@functools.lru_cache(maxsize=1)
def _fa3_op():
    """FlashAttention-3's forward op (``torch.ops.flash_attn_3.fwd``).

    The op, not ``flash_attn_interface``'s Python wrapper: the wrapper is a
    ``torch.library`` custom op that refuses to return a caller's ``out``
    buffer, and this lane writes into the caller's buffer.
    """
    try:
        import flash_attn_3._C  # noqa: F401 -- registers torch.ops.flash_attn_3
    except ImportError:
        import flash_attn_interface  # noqa: F401 -- older layouts load the op here
    return torch.ops.flash_attn_3.fwd


@functools.lru_cache(maxsize=None)
def unavailable(lane: str) -> Optional[str]:
    """Why *lane* cannot run in this process, or ``None`` when it can."""
    sm = _device_sm()
    if sm is None:
        return "no CUDA device"
    if lane == "cudnn":
        version = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        if version is None or version < 90000:
            return f"cuDNN SDPA needs cuDNN 9 (found {version})"
        return None
    if lane == "fa3":
        if sm != 90:
            return f"FlashAttention-3 is built for sm_90, not sm_{sm}"
        try:
            _fa3_op()
        except Exception as exc:  # noqa: BLE001 -- any import failure means "not here"
            return f"FlashAttention-3 is not importable ({type(exc).__name__}: {exc})"
        return None
    if lane == "flashinfer":
        try:
            import flashinfer  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            return f"FlashInfer is not importable ({type(exc).__name__}: {exc})"
        return None
    return f"{lane!r} is not an external attention lane"


def _dist_version(*names: str) -> str:
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "unknown"


def versions(lane: str) -> Dict[str, Any]:
    """The library versions a measurement of *lane* depends on (soft validators)."""
    if lane == "cudnn":
        return {"torch": torch.__version__, "cudnn": torch.backends.cudnn.version()}
    if lane == "fa3":
        try:
            import flash_attn_3

            version = str(getattr(flash_attn_3, "__version__", "") or "")
        except ImportError:
            version = ""
        return {"flash_attn_3": version or _dist_version("flash_attn_3", "flash-attn-3")}
    if lane == "flashinfer":
        import flashinfer

        return {"flashinfer": str(getattr(flashinfer, "__version__", "unknown"))}
    return {}


# =============================================================================
# Servability
# =============================================================================


def _head_dim_refusal(lane: str, head_dim: int) -> Optional[str]:
    if lane == "flashinfer":
        if head_dim not in _FLASHINFER_HEAD_DIMS:
            return f"FlashInfer's prefill is built for head dims {_FLASHINFER_HEAD_DIMS}"
        return None
    if head_dim % 8 or head_dim > 256:
        return "head dim must be a multiple of 8 up to 256"
    return None


_BOTTOM_RIGHT = (
    "{lib} aligns its causal / window diagonal bottom-right to each row's valid length; "
    "fmha's is top-left, and they agree only when T_q == T_k on a dense K/V with no "
    "per-row length"
)


def static_refusal(lane: str, shape: Any) -> Optional[str]:
    """Why *lane* cannot serve a tuning signature (an ``AttnShape``), or ``None``.

    What a signature fixes.  Whether a call passes ``cache_seqlens`` is not in
    it, so :func:`call_refusal` decides that per call.
    """
    why = _head_dim_refusal(lane, int(shape.head_dim))
    if why is not None:
        return why
    masked = shape.mask in ("causal", "window")
    if lane == "cudnn":
        if shape.t_q == 1:
            return "cuDNN's single-query path is not run-to-run reproducible on sm_90"
        return None
    lib = {"fa3": "FlashAttention-3", "flashinfer": "FlashInfer"}[lane]
    if shape.bias:
        return f"{lib} has no additive bias"
    if masked and (shape.t_q != shape.t_k or shape.paged):
        return _BOTTOM_RIGHT.format(lib=lib)
    if lane == "flashinfer":
        if shape.paged or shape.seqstart:
            return "FlashInfer plans per-row lengths on the host: only full-length dense rows"
        if shape.mask == "window":
            return "FlashInfer's window is one-sided"
    return None


def _tma_addressable(t: torch.Tensor) -> bool:
    if t.stride(-1) != 1 or t.data_ptr() % 16:
        return False
    return all((st * t.element_size()) % 16 == 0 for st in t.stride()[:-1])


def call_refusal(
    lane: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    attn_bias: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    cache_seqstarts: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    causal: bool,
    window_left: int,
    window_right: int,
) -> Optional[str]:
    """Why *lane* cannot serve this call, or ``None`` -- from host-visible facts only."""
    why = unavailable(lane)
    if why is not None:
        return why
    if not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype:
        return "fp16 / bf16 CUDA operands only"
    B, H, T_q, D = q.shape
    why = _head_dim_refusal(lane, D)
    if why is not None:
        return why
    if lane == "cudnn":
        if T_q == 1:
            return "cuDNN's single-query path is not run-to-run reproducible on sm_90"
        return None  # the rest is cuDNN's own check, on the operands it will see (`_run_cudnn`)
    lib = {"fa3": "FlashAttention-3", "flashinfer": "FlashInfer"}[lane]
    if attn_bias is not None:
        return f"{lib} has no additive bias"
    paged = block_table is not None
    T_k = k.size(2) if not paged else -1
    windowed = window_left >= 0 or window_right >= 0
    if (causal or windowed) and (paged or cache_seqlens is not None or T_q != T_k):
        return _BOTTOM_RIGHT.format(lib=lib)
    if lane == "fa3":
        if not all(_tma_addressable(t) for t in (q, k, v, out)):
            return "FlashAttention-3's TMA loads need 16-byte aligned bases and strides"
        return None
    if paged or cache_seqlens is not None or cache_seqstarts is not None:
        return "FlashInfer plans per-row lengths on the host: only full-length dense rows"
    if windowed:
        return "FlashInfer's window is one-sided"
    if not (k.is_contiguous() and v.is_contiguous()):
        return "FlashInfer reads a dense K/V as one contiguous HND page a row"
    return None


# =============================================================================
# The lanes
# =============================================================================


def _run_fa3(q, k, v, out, *, scale, cache_seqlens, cache_seqstarts, block_table, causal, wl, wr):
    # FlashAttention-3 is `(B, T, H, D)`: fmha's `(B, H, T, D)` transposed is
    # that layout as a view, the output included.  A paged pool is already its
    # `(num_pages, page_size, H_kv, D)`.
    paged = block_table is not None
    _fa3_op()(
        q.transpose(1, 2),
        k if paged else k.transpose(1, 2),
        v if paged else v.transpose(1, 2),
        out=out.transpose(1, 2),
        seqused_k=cache_seqlens,
        page_table=block_table,
        leftpad_k=cache_seqstarts,
        softmax_scale=float(scale),
        is_causal=bool(causal),
        window_size_left=int(wl),
        window_size_right=int(wr),
        num_splits=0,  # its own split heuristic, from the shapes on the host
    )


#: Per-shape FlashInfer wrappers, planned once and never freed (see the module doc).
_FI_WRAPPERS: Dict[tuple, Any] = {}
#: One float workspace per device, shared: runs on a stream are ordered.
_FI_WORKSPACE: Dict[int, torch.Tensor] = {}
_FI_WORKSPACE_BYTES = 128 << 20
_FI_LOCK = threading.Lock()


def _flashinfer_wrapper(q: torch.Tensor, k: torch.Tensor, causal: bool, scale: float):
    import flashinfer

    B, H, T_q, D = q.shape
    H_kv, T_k = k.size(1), k.size(2)
    dev = q.device.index if q.device.index is not None else torch.cuda.current_device()
    key = (dev, q.dtype, B, H, H_kv, T_q, T_k, D, bool(causal), float(scale))
    w = _FI_WRAPPERS.get(key)
    if w is not None:
        return w
    with _FI_LOCK:
        w = _FI_WRAPPERS.get(key)
        if w is not None:
            return w
        ws = _FI_WORKSPACE.get(dev)
        if ws is None:
            ws = torch.empty(_FI_WORKSPACE_BYTES, dtype=torch.uint8, device=q.device)
            _FI_WORKSPACE[dev] = ws
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="HND")
        # One page a row, `T_k` rows a page: the dense K/V's own layout.
        w.plan(
            torch.arange(B + 1, dtype=torch.int32) * T_q,
            torch.arange(B + 1, dtype=torch.int32),
            torch.arange(B, dtype=torch.int32),
            torch.full((B,), T_k, dtype=torch.int32),
            H,
            H_kv,
            D,
            T_k,
            causal=bool(causal),
            sm_scale=float(scale),
            q_data_type=q.dtype,
            kv_data_type=k.dtype,
        )
        _FI_WRAPPERS[key] = w
        return w


def _run_flashinfer(q, k, v, out, *, scale, causal):
    B, H, T_q, D = q.shape
    w = _flashinfer_wrapper(q, k, causal, scale)
    if T_q == 1 and q.is_contiguous() and out.is_contiguous():
        # A decode step: `(B, H, 1, D)` is FlashInfer's `(B, H, D)` already.
        w.run(q[:, :, 0], (k, v), out=out[:, :, 0])
        return
    # FlashInfer's query and output are `(total rows, H, D)`; fmha's rows run
    # inside each head, so both are transposed copies.
    o = w.run(q.transpose(1, 2).reshape(B * T_q, H, D), (k, v))
    out.copy_(o.view(B, T_q, H, D).transpose(1, 2))


def _run_cudnn(
    q, k, v, out, *, scale, attn_bias, cache_seqlens, cache_seqstarts, block_table, causal, wl, wr
) -> Optional[str]:
    from oasr.functionals.attention import _sdpa_issue_lock, _sdpa_mask, gather_paged_kv

    if block_table is not None:
        k, v = gather_paged_kv(k, v, block_table)
        if attn_bias is not None and attn_bias.size(-1) < k.size(2):
            k, v = k[:, :, : attn_bias.size(-1)], v[:, :, : attn_bias.size(-1)]
    mask, is_causal = _sdpa_mask(
        q, k.size(2), attn_bias, cache_seqlens, causal, cache_seqstarts, wl, wr
    )
    gqa = q.size(1) != k.size(1)
    params = torch.backends.cuda.SDPAParams(q, k, v, mask, 0.0, is_causal, gqa)
    if not torch.backends.cuda.can_use_cudnn_attention(params, False):
        return "cuDNN's SDPA refuses these operands (torch.backends.cuda.can_use_cudnn_attention)"
    # Only cuDNN enabled for the call: torch's flags are process-global, so set
    # and restore them under the lock every SDPA call in the package takes.
    flags = (
        (torch.backends.cuda.flash_sdp_enabled, torch.backends.cuda.enable_flash_sdp),
        (
            torch.backends.cuda.mem_efficient_sdp_enabled,
            torch.backends.cuda.enable_mem_efficient_sdp,
        ),
        (torch.backends.cuda.math_sdp_enabled, torch.backends.cuda.enable_math_sdp),
        (torch.backends.cuda.cudnn_sdp_enabled, torch.backends.cuda.enable_cudnn_sdp),
    )
    with _sdpa_issue_lock:
        saved = [get() for get, _ in flags]
        try:
            for (_, put), on in zip(flags, (False, False, False, True)):
                put(on)
            o = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=is_causal, scale=scale, enable_gqa=gqa
            )
        finally:
            for (_, put), on in zip(flags, saved):
                put(on)
    out.copy_(o)
    return None


def run(
    lane: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    softmax_scale: float,
    attn_bias: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    cache_seqstarts: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
) -> Optional[str]:
    """Serve one :func:`fmha` call on *lane*, writing *out*.

    Returns ``None`` when served, else why not -- and then nothing was written.
    """
    why = call_refusal(
        lane,
        q,
        k,
        v,
        out,
        attn_bias=attn_bias,
        cache_seqlens=cache_seqlens,
        cache_seqstarts=cache_seqstarts,
        block_table=block_table,
        causal=causal,
        window_left=window_left,
        window_right=window_right,
    )
    if why is not None:
        return why
    if lane == "fa3":
        _run_fa3(
            q,
            k,
            v,
            out,
            scale=softmax_scale,
            cache_seqlens=cache_seqlens,
            cache_seqstarts=cache_seqstarts,
            block_table=block_table,
            causal=causal,
            wl=window_left,
            wr=window_right,
        )
        return None
    if lane == "flashinfer":
        _run_flashinfer(q, k, v, out, scale=softmax_scale, causal=causal)
        return None
    return _run_cudnn(
        q,
        k,
        v,
        out,
        scale=softmax_scale,
        attn_bias=attn_bias,
        cache_seqlens=cache_seqlens,
        cache_seqstarts=cache_seqstarts,
        block_table=block_table,
        causal=causal,
        wl=window_left,
        wr=window_right,
    )


# =============================================================================
# Accounting
# =============================================================================


def note_refusal(lane: str, reason: str) -> None:
    """Count a call a tuned region sent to *lane* and the lane refused; warn once."""
    key = (lane, reason)
    if key not in _REFUSED:
        logger.warning(
            "fmha: a tuned region names %s, which refused a call (%s); it runs as untuned",
            lane,
            reason,
        )
    _REFUSED[key] += 1


def refusal_report() -> List[str]:
    """What the external lanes refused under a tuned region, and why."""
    if not _REFUSED:
        return []
    lines = ["external attention lanes refused calls a tuning file sent them:"]
    for (lane, why), hits in sorted(_REFUSED.items()):
        lines.append(f"  {hits}x {lane}: {why}")
    return lines


def reset_refusals() -> None:
    _REFUSED.clear()
