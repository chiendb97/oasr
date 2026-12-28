# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""JIT dispatch + compile cache for the OASR fused-attention kernels.

This module is the bridge between the public functional API (``oasr.fmha``)
and the two fused lanes: the per-arch CuteDSL kernels under
``oasr.kernels.cute.attention``, which it compiles, and the C++ CUTLASS/CuTe
kernels, which :mod:`oasr.jit.fmha` builds.

A CuteDSL kernel does **not** use the Ninja-based C++ pipeline: it is pure
Python, compiled via ``cutlass.cute.compile()`` and kept as an object in the JIT
cache for later processes (:mod:`oasr.jit.cute_dsl`).  We hold one loaded
callable per unique configuration tuple and reuse it across invocations.

Backend selection is gated by ``OASR_ATTN_BACKEND``:

* ``sdpa`` -- always-on fallback; never calls into a fused kernel (use this when
  CuteDSL is unavailable or you want to bypass the fused lanes for debugging).
* ``cute`` / ``cxx`` -- require the CuteDSL / the C++ kernel; raise on a GPU or
  a shape it does not serve.
* ``auto`` (default) -- the lane a measured ``fmha`` tuning entry names for the
  shape (:mod:`oasr.jit.attention_select`).  A shape no entry covers takes the
  C++ lane on sm_90 and the CuteDSL one on sm_80 / 86 / 89 / 120; a call that
  lane cannot serve degrades to another (:func:`fmha_backend_for`), and a
  single-query decode step on sm_120 goes to the C++ lane
  (:func:`fmha_decode_backend`).  Any other arch, or a CuteDSL import that fails
  (with a warning), runs PyTorch SDPA.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Any, NamedTuple, Optional, Tuple

logger = logging.getLogger("oasr.jit.attention")

# ---------------------------------------------------------------------------
# Backend mode
# ---------------------------------------------------------------------------

_BACKEND_ENV = "OASR_ATTN_BACKEND"
#: ``cute`` keeps meaning the CuTeDSL kernel: it is the spelling in AGENTS.md,
#: docs/kernels.md and every recorded A/B command in `.artifacts/fmha_tuning.md`,
#: so repointing it would silently change what those measurements measured.
#: The C++ CUTLASS/CuTe lane is ``cxx``.
_VALID_BACKENDS = ("sdpa", "cute", "cxx", "auto")
_BACKEND_ALIASES = {"cutedsl": "cute", "cpp": "cxx", "cutlass": "cxx"}


def _read_backend_mode() -> str:
    mode = os.environ.get(_BACKEND_ENV, "auto").lower()
    mode = _BACKEND_ALIASES.get(mode, mode)
    if mode not in _VALID_BACKENDS:
        logger.warning(
            "%s=%r is invalid; valid choices are %s. Falling back to 'auto'.",
            _BACKEND_ENV,
            mode,
            _VALID_BACKENDS,
        )
        mode = "auto"
    return mode


_BACKEND_MODE = _read_backend_mode()

# Resolved at module load (or first call from a test that flipped the env)
# so the steady-state ``select_backend()`` call is a bare attribute read,
# not a functools.cache dict lookup.
_RESOLVED_BACKEND: Optional[str] = None


def get_backend_mode() -> str:
    """Return the backend mode (``sdpa`` / ``cute`` / ``cxx`` / ``auto``)."""
    return _BACKEND_MODE


def set_backend_mode(mode: str) -> None:
    """Override the backend mode for the rest of the process. Mostly useful in tests.

    Note this drops the loaded kernels, so flipping modes in a loop loads them
    again every time (and under ``OASR_CUTE_PERSIST=0`` compiles the CuTeDSL
    ones again).  For an in-process A/B -- a parametrised fixture, a
    differential test, an interleaved benchmark arm -- pass ``backend=`` to
    :func:`oasr.fmha` instead and leave the global alone.
    """
    global _BACKEND_MODE, _RESOLVED_BACKEND
    mode = _BACKEND_ALIASES.get(mode, mode)
    if mode not in _VALID_BACKENDS:
        raise ValueError(f"invalid backend mode {mode!r}; valid: {_VALID_BACKENDS}")
    _BACKEND_MODE = mode
    _RESOLVED_BACKEND = None  # force re-probe on next select_backend()
    # Clear the per-config compile cache when switching modes so re-tests see the change.
    _compiled_fmha.cache_clear()
    _capability_probe.cache_clear()
    cute_hopper_enabled.cache_clear()
    fmha_config_supported.cache_clear()
    fmha_backend_for.cache_clear()
    fmha_decode_backend.cache_clear()
    fmha_cxx_supports.cache_clear()
    fmha_kv8_refusal.cache_clear()
    try:
        from oasr.jit import fmha as _fmha_cxx

        _fmha_cxx.clear_caches()
    except ImportError:  # the C++ lane is optional; the arbiter must still import
        pass


# ---------------------------------------------------------------------------
# Capability probe
# ---------------------------------------------------------------------------


#: Oldest verified CuTeDSL release. Reject older APIs before compilation so a
#: dependency mismatch is not reported as a kernel failure.
MIN_CUTEDSL_VERSION = (4, 9, 0)


def _version_tuple(text: str) -> Tuple[int, ...]:
    parts: list = []
    for chunk in text.split("."):
        digits = ""
        for ch in chunk:
            if not ch.isdigit():
                break
            digits += ch
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _check_cutedsl_version() -> None:
    """Raise if the installed CuTeDSL predates :data:`MIN_CUTEDSL_VERSION`.

    Called from the capability probe, so ``auto`` degrades to SDPA with a
    warning naming the version and ``cute`` re-raises — the same handling as a
    missing CuTeDSL install, which is what a too-old one amounts to.
    """
    import cutlass

    raw = getattr(cutlass, "__version__", "")
    found = _version_tuple(raw)
    # An unparseable version is not evidence of anything; let the kernels try.
    if found and found < MIN_CUTEDSL_VERSION:
        want = ".".join(str(p) for p in MIN_CUTEDSL_VERSION)
        raise RuntimeError(
            f"CuTeDSL {raw} is older than the minimum this build targets "
            f"({want}). Upgrade with `pip install -U 'nvidia-cutlass-dsl>={want},<5'`, "
            f"or set OASR_ATTN_BACKEND=sdpa to use the PyTorch fallback."
        )


#: The SMs the CuTeDSL attention kernel has an arch class for
#: (``oasr.kernels.cute.attention.base.pick_arch_cls``).  sm_90's runs a
#: warp-specialized TMA/wgmma kernel (``FmhaSm90``); the others the Ampere-class
#: ``mma.sync`` mainloop.
CUTE_SM: Tuple[int, ...] = (80, 86, 89, 90, 120)

#: Architectures where ``auto`` makes the C++ lane the process's fused lane
#: (:func:`_capability_probe`) whether or not a CuTeDSL lane is built there --
#: on sm_90 there is one, but the measurement below is the C++ lane's, so naming
#: ``cute`` is how a process runs the CuTeDSL Hopper kernel.  A call it cannot
#: serve still degrades to SDPA under ``auto`` (:func:`fmha_backend_for`), and
#: the layers keep their policy of sending unmasked and causal-only attention to
#: SDPA, so what this moves is masked, biased and length-bounded attention --
#: the calls SDPA can only serve by materializing the mask.  Measured on an
#: H100 80GB HBM3 (sm_90, torch 2.12 + CUDA 13), the attention benchmark's 13
#: subroutines at their default shapes in fp16 and bf16 (182 points, arms
#: interleaved, L2 flushed, every row within refcheck): the C++ lane took 0.72x
#: SDPA's time in geometric mean -- 0.55x windowed, 0.76x causal, 0.74x
#: length-bounded, 0.85x biased, 0.81x paged, 0.03x varlen.  SDPA wins only the
#: large unmasked shape (1500 x 1500, 1.35x), which the layers already send to
#: SDPA by policy (``fmha-unmasked``); among masked shapes the worst point is a
#: paged GQA bias at 1.24x.  Another architecture joins this set when the same
#: sweep has been run on it.
CXX_PREFERRED_SM = frozenset({90})


def fused_lane_built_for(sm: int) -> bool:
    """Whether *any* fused attention lane -- CuTeDSL or C++ -- exists for *sm*.

    ``False`` on data-center Blackwell today: everything there runs SDPA, which
    ``oasr.layers`` declares as the ``fmha-arch`` gap rather than blaming the
    shape it happened to be asked about.  Hopper runs the C++ lane
    (:data:`CXX_PREFERRED_SM`).
    """
    from oasr.jit import fmha as _fmha_cxx

    return sm in CUTE_SM or sm in _fmha_cxx.SUPPORTED_SM


@functools.cache
def _capability_probe() -> Tuple[Optional[Tuple[int, int]], Optional[str]]:
    """Detect (major, minor) compute capability and which backend is usable.

    Returns ``((major, minor), backend)`` where ``backend`` is one of
    ``"cute"`` / ``"cxx"`` / ``"sdpa"``.  The first element is ``None`` if no
    CUDA device is visible.

    ``auto`` resolution order is ``cxx`` on an architecture in
    :data:`CXX_PREFERRED_SM` (sm_90, whose CuTeDSL Hopper kernel runs when
    named), else ``cute``, then ``sdpa``.  Elsewhere the C++ lane is not the
    process preference: ``auto`` reaches it per call -- from a measured
    ``fmha`` tuning entry, for a call the CuTeDSL kernel cannot serve
    (:func:`fmha_backend_for`), and for a single-query decode step on an
    architecture where a sweep showed it faster (:func:`fmha_decode_backend`).
    Flipping a default on an unmeasured kernel is what this repo's own routing
    notes warn about, which is why :data:`CXX_PREFERRED_SM` names its
    measurement.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return None, "sdpa"
        # Not ``torch.cuda.get_device_capability()``: this runs at import, and
        # that call creates a CUDA context in whichever process imported us.
        from oasr.compilation_context import current_device_capability

        cap = current_device_capability()
        if cap is None:
            return None, "sdpa"
    except Exception:
        return None, "sdpa"

    if _BACKEND_MODE == "sdpa":
        return cap, "sdpa"

    sm = cap[0] * 10 + cap[1]

    if _BACKEND_MODE == "cxx":
        from oasr.jit import fmha as _fmha_cxx

        if sm not in _fmha_cxx.SUPPORTED_SM:
            raise NotImplementedError(
                f"OASR_ATTN_BACKEND=cxx but the C++ CuTe attention lane is compiled for "
                f"{_fmha_cxx.SUPPORTED_SM} only, not sm{sm}. "
                f"Set OASR_ATTN_BACKEND=auto to fall back."
            )
        return cap, "cxx"

    if _BACKEND_MODE == "auto" and sm in CXX_PREFERRED_SM:
        # The measured lane first, ahead of a CuTeDSL one built for the same SM.
        from oasr.jit import fmha as _fmha_cxx

        if sm in _fmha_cxx.SUPPORTED_SM:
            return cap, "cxx"

    cute_supported = sm in CUTE_SM
    if cute_supported:
        # Try importing the per-arch backend; if CuteDSL isn't installed or
        # the subclass import explodes, log + degrade to SDPA in 'auto',
        # re-raise in 'cute'.
        try:
            from oasr.kernels.cute.attention.base import pick_arch_cls

            _check_cutedsl_version()
            pick_arch_cls(*cap)
        except Exception as exc:
            if _BACKEND_MODE == "cute":
                raise
            logger.warning(
                "OASR CuteDSL attention requested but CuteDSL import failed (%s); "
                "falling back to PyTorch SDPA.",
                exc,
            )
            return cap, "sdpa"
        return cap, "cute"

    if _BACKEND_MODE == "cute":
        raise NotImplementedError(
            f"OASR_ATTN_BACKEND=cute but no CuteDSL kernel exists for "
            f"sm{cap[0]}{cap[1]} (supported: sm_80 / sm_86 / sm_89 / sm_90 / sm_120). "
            f"Set OASR_ATTN_BACKEND=auto to fall back to SDPA."
        )
    if sm in CXX_PREFERRED_SM:
        from oasr.jit import fmha as _fmha_cxx

        if sm in _fmha_cxx.SUPPORTED_SM:
            return cap, "cxx"
    return cap, "sdpa"


def select_backend() -> str:
    """Return ``"cute"``, ``"cxx"`` or ``"sdpa"`` based on the active mode + GPU.

    Cached at module scope after the first call so the hot path is a bare
    global read instead of a ``functools.cache`` dict lookup. Cleared by
    :func:`set_backend_mode`.
    """
    global _RESOLVED_BACKEND
    if _RESOLVED_BACKEND is None:
        _RESOLVED_BACKEND = _capability_probe()[1]
    return _RESOLVED_BACKEND


# Resolve eagerly at module load if CUDA is sitting there ready to go --
# this moves the one-time probe cost out of the first ``fmha()`` call.
try:
    import torch as _torch_probe

    if _torch_probe.cuda.is_available():
        _RESOLVED_BACKEND = _capability_probe()[1]
    del _torch_probe
except Exception:
    # torch not importable on this host; leave _RESOLVED_BACKEND=None so
    # the first call lazily probes.
    pass


# ---------------------------------------------------------------------------
# Compile cache
# ---------------------------------------------------------------------------


#: :func:`_compiled_fmha`'s key, in order: the whole specialization of one kernel.
_FMHA_KEY = (
    "arch",
    "head_dim",
    "dtype_str",
    "num_heads",
    "num_kv_heads",
    "has_bias",
    "paged",
    "block_size",
    "m_block",
    "n_block",
    "num_threads",
    "bias_aligned",
    "causal",
    "has_seqstart",
    "hopper",
    "split",
)
_FMHA_FLAGS = ("has_bias", "paged", "bias_aligned", "causal", "has_seqstart", "hopper", "split")


def _fmha_spec(*key: Any):
    """The persistent-cache spec of one configuration (:mod:`oasr.jit.cute_dsl`).

    *key* is :func:`_compiled_fmha`'s, positionally and in full; the flags are
    normalised to ``bool`` so a truthy spelling names the same object.
    """
    from . import cute_dsl

    params = dict(zip(_FMHA_KEY, key))
    params["arch"] = [int(v) for v in params["arch"]]
    for flag in _FMHA_FLAGS:
        params[flag] = bool(params[flag])
    flags = "".join(f"_{flag}" for flag in _FMHA_FLAGS if params[flag])
    label = (
        f"fmha_{params['dtype_str']}_d{params['head_dim']}"
        f"_h{params['num_heads']}x{params['num_kv_heads']}"
        f"_{params['m_block']}x{params['n_block']}{flags}"
    )
    return cute_dsl.CuteDslJitSpec(
        "fmha", label, params, functools.partial(_compile_fmha, *key), sources=(__file__,)
    )


@functools.cache
def _compiled_fmha(
    arch: Tuple[int, int],
    head_dim: int,
    dtype_str: str,  # "float16" or "bfloat16"
    num_heads: int,
    num_kv_heads: int,
    has_bias: bool,
    paged: bool,
    block_size: int,
    m_block: int,
    n_block: int,
    num_threads: int,
    bias_aligned: bool = False,
    causal: bool = False,
    has_seqstart: bool = False,
    hopper: bool = False,
    split: bool = False,
):
    """Return a compiled CuteDSL callable for the given configuration.

    Cache space is small in practice (a handful of variants per process), so
    ``functools.cache`` is sufficient.

    ``hopper`` lets an arch class with a warp-specialized kernel
    (``FmhaSm90.hopper_supports``) run it for the tile; the class's Ampere-class
    mainloop serves a tile it does not take.  A pure function of the key.

    An arch class with that kernel (:func:`cute_takes_partials`) is compiled
    with two more arguments, split-KV's fp32 partials and their LSE; ``split``
    builds the variant that writes them (the split count is their extent, a run
    time value), and every other variant takes zero-rank placeholders.  The
    warp-specialized kernel reads q, k, v and the output through their own
    strides -- only the caller's TMA rule binds them -- where every other
    variant needs them row-major.

    The kernel itself comes through the persistent cache: a precompiled
    object, the JIT cache's, or a compile (:func:`_compile_fmha`) whose result
    is kept for the next process.
    """
    # Runs only on an in-process cache miss: remember the signature this tile is for, so
    # :func:`precompile_fmha_variants` can compile its siblings ahead of traffic.
    _SEEN_SIGNATURES.add(
        _Signature(
            head_dim, dtype_str, num_heads, num_kv_heads, has_bias, paged, block_size,
            causal, has_seqstart,
        )  # fmt: skip
    )
    return _fmha_spec(
        arch, head_dim, dtype_str, num_heads, num_kv_heads, has_bias, paged, block_size,
        m_block, n_block, num_threads, bias_aligned, causal, has_seqstart, hopper, split,
    ).build_and_load()  # fmt: skip


def _compile_fmha(
    arch: Tuple[int, int],
    head_dim: int,
    dtype_str: str,
    num_heads: int,
    num_kv_heads: int,
    has_bias: bool,
    paged: bool,
    block_size: int,
    m_block: int,
    n_block: int,
    num_threads: int,
    bias_aligned: bool = False,
    causal: bool = False,
    has_seqstart: bool = False,
    hopper: bool = False,
    split: bool = False,
    **compile_options: Any,
):
    """Compile one configuration (see :func:`_compiled_fmha` for the arguments).

    *compile_options* are :func:`oasr.jit.cute_dsl.compile_options`.
    """
    import cutlass
    import cutlass.cute as cute
    import torch
    from cutlass.cute.runtime import from_dlpack

    if dtype_str == "float16":
        cute_dtype = cutlass.Float16
        torch_dtype = torch.float16
    elif dtype_str == "bfloat16":
        cute_dtype = cutlass.BFloat16
        torch_dtype = torch.bfloat16
    else:
        raise ValueError(f"unsupported dtype {dtype_str!r} (need float16 or bfloat16)")

    from oasr.kernels.cute.attention.base import pick_arch_cls

    cls = pick_arch_cls(*arch)
    hopper_kw = {}
    if hasattr(cls, "hopper_supports"):
        hopper = bool(hopper) and cls.hopper_supports(
            head_dim=head_dim,
            m_block_size=m_block,
            n_block_size=n_block,
            paged=paged,
            block_size=block_size,
            dtype=cute_dtype,
        )
        hopper_kw = {"hopper": hopper, "split": bool(split) and hopper}
    else:
        hopper = False
    if split and not hopper:
        raise RuntimeError(
            f"{cls.__name__}: split-KV is the warp-specialized kernel's alone "
            f"(head_dim={head_dim}, {m_block}x{n_block}, paged={paged})"
        )
    num_stages_eff = 0
    if not hopper:
        # Resolve the tile before validating/building: a head_dim whose
        # requested 64-wide K tile cannot fit any ring depth gets a narrower
        # one rather than being refused (``select_tile``).  The cache key keeps
        # the *requested* n_block, which is fine — the resolution is a pure
        # function of the key.  The warp-specialized kernel sizes its own ring.
        n_block_eff, num_stages_eff = cls.select_tile(
            head_dim=head_dim,
            m_block_size=m_block,
            n_block_size=n_block,
            paged=paged,
            block_size=block_size,
        )
        if num_stages_eff:
            n_block = n_block_eff
    if not cls.can_implement(
        dtype=cute_dtype,
        head_dim=head_dim,
        m_block_size=m_block,
        n_block_size=n_block,
        num_threads=num_threads,
        has_bias=has_bias,
        paged=paged,
        block_size=block_size,
        bias_aligned=bias_aligned,
        causal=causal,
        has_seqstart=has_seqstart,
        **{k: v for k, v in hopper_kw.items() if k == "hopper"},
    ):
        raise RuntimeError(
            f"{cls.__name__}.can_implement returned False for "
            f"head_dim={head_dim}, m_block={m_block}, n_block={n_block}, "
            f"num_threads={num_threads}, has_bias={has_bias}, "
            f"paged={paged}, block_size={block_size}, "
            f"bias_aligned={bias_aligned}"
        )
    inst = cls(
        head_dim=head_dim,
        dtype=cute_dtype,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        has_bias=has_bias,
        paged=paged,
        block_size=block_size,
        m_block_size=m_block,
        n_block_size=n_block,
        num_threads=num_threads,
        bias_aligned=bias_aligned,
        causal=causal,
        has_seqstart=has_seqstart,
        num_stages=num_stages_eff or None,
        **hopper_kw,
    )

    # Build dummy descriptor tensors for cute.compile — shapes only matter for
    # rank/dtype/dynamic-leading-dim signalling; values are unused.
    B, H, T_q, T_k_dense = 1, num_heads, max(m_block, 8), max(n_block, 16)
    H_kv = num_kv_heads
    device = "cuda"
    q = torch.empty(B, H, T_q, head_dim, dtype=torch_dtype, device=device)
    o = torch.empty(B, H, T_q, head_dim, dtype=torch_dtype, device=device)

    if paged:
        # Paged K/V is a per-layer pool view: (num_blocks, block_size, H_kv, D).
        # T_k_max is the logical kv extent; for the bias/length-mask shape we
        # use ``max_blocks_per_seq * block_size``.
        max_blocks_per_seq = max(n_block // block_size, 1)
        num_blocks = max(max_blocks_per_seq, 2)
        k = torch.empty(num_blocks, block_size, H_kv, head_dim, dtype=torch_dtype, device=device)
        v = torch.empty(num_blocks, block_size, H_kv, head_dim, dtype=torch_dtype, device=device)
        T_k_logical = max_blocks_per_seq * block_size
    else:
        k = torch.empty(B, H_kv, T_k_dense, head_dim, dtype=torch_dtype, device=device)
        v = torch.empty(B, H_kv, T_k_dense, head_dim, dtype=torch_dtype, device=device)
        T_k_logical = T_k_dense

    # The compiler needs a 16-byte head-dimension alignment guarantee for
    # asynchronous copies. TVM-FFI mode also keeps graph-replayed tensor
    # descriptors alive instead of creating per-call DLPack wrappers.
    elem_bits = 16 if dtype_str == "float16" else 16  # bf16 is also 16b
    align_div = 128 // elem_bits

    def _wrap(t: torch.Tensor) -> "cute.Tensor":
        return (
            from_dlpack(t, assumed_align=16, enable_tvm_ffi=True)
            .mark_layout_dynamic(leading_dim=t.dim() - 1)
            .mark_compact_shape_dynamic(
                mode=t.dim() - 1,
                stride_order=t.dim_order(),
                divisibility=align_div,
            )
        )

    def _wrap_strided(t: torch.Tensor) -> "cute.Tensor":
        # Strides read at run time, the last one 1: the kernel states what TMA
        # needs of the rest (`_with_tma_strides`), and the caller checks it.
        return from_dlpack(t, assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(
            leading_dim=t.dim() - 1
        )

    wrap_operand = _wrap_strided if hopper else _wrap
    mQ = wrap_operand(q)
    mK = wrap_operand(k)
    mV = wrap_operand(v)
    mO = wrap_operand(o)
    if has_bias and hopper:
        # The warp-specialized kernel reads the bias through its strides, not
        # through strides derived from its shape: a broadcast (stride-0)
        # dimension stays a broadcast, and padded rows keep their padding.
        # `bias_aligned` is then about those strides (every one even, the base
        # 4-byte aligned: column pairs load as one word).
        bias = torch.empty(B, H, T_q, T_k_logical, dtype=torch_dtype, device=device)
        mBias = from_dlpack(
            bias, assumed_align=4 if bias_aligned else 2, enable_tvm_ffi=True
        ).mark_layout_dynamic(leading_dim=3)
    elif has_bias:
        bias = torch.empty(B, H, T_q, T_k_logical, dtype=torch_dtype, device=device)
        mBias = _wrap(bias)
    else:
        # Zero-rank dummy: cute.rank(mBias) > 0 in the kernel == False.
        mBias = from_dlpack(
            torch.empty((), dtype=torch_dtype, device=device),
            assumed_align=16,
            enable_tvm_ffi=True,
        )

    seqlens = torch.zeros(B, dtype=torch.int32, device=device)
    mCacheSeqlens = from_dlpack(seqlens, assumed_align=4, enable_tvm_ffi=True).mark_layout_dynamic(
        leading_dim=0
    )

    if has_seqstart:
        seqstarts = torch.zeros(B, dtype=torch.int32, device=device)
        mCacheSeqStarts = from_dlpack(
            seqstarts, assumed_align=4, enable_tvm_ffi=True
        ).mark_layout_dynamic(leading_dim=0)
    else:
        # Zero-rank dummy; the mask predicate that reads it is compiled out.
        mCacheSeqStarts = from_dlpack(
            torch.empty((), dtype=torch.int32, device=device),
            assumed_align=4,
            enable_tvm_ffi=True,
        )

    if paged:
        block_table = torch.zeros(
            B,
            max(n_block // block_size, 1),
            dtype=torch.int32,
            device=device,
        )
        mBlockTable = from_dlpack(
            block_table, assumed_align=4, enable_tvm_ffi=True
        ).mark_layout_dynamic(leading_dim=block_table.dim() - 1)
    else:
        # Zero-rank dummy when paged=False; kernel never reads it.
        mBlockTable = from_dlpack(
            torch.empty((), dtype=torch.int32, device=device),
            assumed_align=4,
            enable_tvm_ffi=True,
        )

    import cuda.bindings.driver as cuda_driver

    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)

    partials: tuple = ()
    if _takes_partials(cls):
        if split:
            o_partial = torch.empty(2, B, H, T_q, head_dim, dtype=torch.float32, device=device)
            lse_partial = torch.empty(2, B, H, T_q, dtype=torch.float32, device=device)
            partials = (
                from_dlpack(o_partial, assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(
                    leading_dim=4
                ),
                from_dlpack(lse_partial, assumed_align=4, enable_tvm_ffi=True).mark_layout_dynamic(
                    leading_dim=3
                ),
            )
        else:
            partials = tuple(
                from_dlpack(
                    torch.empty((), dtype=torch.float32, device=device),
                    assumed_align=4,
                    enable_tvm_ffi=True,
                )
                for _ in range(2)
            )

    softmax_scale = cutlass.Float32(1.0 / (head_dim**0.5))
    return cute.compile(
        inst,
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
        *partials,
        **compile_options,
    )


def _takes_partials(cls: Any) -> bool:
    """Is *cls* compiled with split-KV's two partial arguments?  The arch
    classes with a warp-specialized kernel (``FmhaSm90``) are, whether or not
    the variant splits."""
    return hasattr(cls, "hopper_supports")


@functools.cache
def cute_takes_partials() -> bool:
    """Does this GPU's CuTeDSL arch class take split-KV's partial arguments?

    What :func:`oasr.functionals.attention._call_cute_dsl` asks before calling
    a compiled variant: such a class's every variant has them.
    """
    cap = _capability_probe()[0]
    if cap is None:
        return False
    from oasr.kernels.cute.attention.base import pick_arch_cls

    return _takes_partials(pick_arch_cls(*cap))


def _combine_spec(head_dim: int, dtype_str: str):
    from . import cute_dsl

    return cute_dsl.CuteDslJitSpec(
        "fmha",
        f"combine_{dtype_str}_d{head_dim}",
        {"kernel": "combine", "head_dim": int(head_dim), "dtype_str": dtype_str},
        functools.partial(_compile_fmha_combine, head_dim, dtype_str),
        sources=(__file__,),
    )


@functools.cache
def get_compiled_fmha_combine(*, head_dim: int, dtype_str: str):
    """The CuTeDSL split-KV combine pass (:class:`FmhaCombine`), one per
    ``(head_dim, dtype)``: ``fn(out, o_partial, lse_partial, stream)``, the
    output through its own strides.  Through the persistent cache."""
    return _combine_spec(head_dim, dtype_str).build_and_load()


def _compile_fmha_combine(head_dim: int, dtype_str: str, **compile_options: Any):
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import torch
    from cutlass.cute.runtime import from_dlpack

    from oasr.kernels.cute.attention.combine import FmhaCombine

    names = {"float16": ("Float16", torch.float16), "bfloat16": ("BFloat16", torch.bfloat16)}
    if dtype_str not in names:
        raise ValueError(f"unsupported dtype {dtype_str!r} (need float16 or bfloat16)")
    cute_name, torch_dtype = names[dtype_str]
    cute_dtype = getattr(cutlass, cute_name)
    device = "cuda"
    out = torch.empty(1, 1, 1, head_dim, dtype=torch_dtype, device=device)
    o_partial = torch.empty(2, 1, 1, 1, head_dim, dtype=torch.float32, device=device)
    lse_partial = torch.empty(2, 1, 1, 1, dtype=torch.float32, device=device)
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        FmhaCombine(head_dim=head_dim, dtype=cute_dtype),
        from_dlpack(out, assumed_align=2, enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=3),
        from_dlpack(o_partial, assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(
            leading_dim=4
        ),
        from_dlpack(lse_partial, assumed_align=4, enable_tvm_ffi=True).mark_layout_dynamic(
            leading_dim=3
        ),
        stream,
        **compile_options,
    )


def _fmha_spec_from_params(params):
    """Rebuild any of the family's three kernels from a recorded identity."""
    kind = params.get("kernel")
    if kind == "combine":
        return _combine_spec(params["head_dim"], params["dtype_str"])
    if kind == "varlen":
        key = [params[name] for name in _VARLEN_KEY]
        key[0] = tuple(key[0])
        return _varlen_spec(*key)
    key = [params[name] for name in _FMHA_KEY]
    key[0] = tuple(key[0])
    return _fmha_spec(*key)


def _register_family() -> None:
    from . import cute_dsl

    cute_dsl.register_family("fmha", _fmha_spec_from_params)


_register_family()


@functools.cache
def fmha_config_supported(
    *,
    head_dim: int,
    dtype_str: str,
    has_bias: bool = False,
    paged: bool = False,
    block_size: int = 0,
    m_block: int = 64,
    n_block: int = 64,
    num_threads: int = 128,
    bias_aligned: bool = False,
    causal: bool = False,
    local: bool = False,
) -> bool:
    """Would :func:`get_compiled_fmha` accept this configuration?

    ``get_compiled_fmha`` *raises* on a shape the arch class cannot implement
    — head_dim 128 on sm_120, for instance — which is the right contract for a
    caller that asked for the kernel by name (``OASR_ATTN_BACKEND=cute`` means
    "require it").  A caller that is merely *choosing* a backend needs to ask
    first, so :class:`oasr.layers.Attention` uses this and quietly stays on
    SDPA for shapes the kernel does not cover.  Answered from the arch class's
    own ``can_implement``, so it cannot go stale as the kernel gains shapes.
    """
    cap = _capability_probe()[0]
    if cap is None:
        return False
    backend = select_backend()
    if backend == "cxx":
        # Answer for the backend that will actually run.  The waist asks this
        # *before* building anything, so it has to reflect the lane the call
        # will take, not whichever lane happens to be older.
        from oasr.jit import fmha as _fmha_cxx

        return _fmha_cxx.config_supported(
            sm=cap[0] * 10 + cap[1],
            dtype_str=dtype_str,
            head_dim=head_dim,
            paged=paged,
            causal=causal,
            local=local,
        )
    if backend != "cute":
        return False
    if local:
        # The CuTeDSL kernel's `local` axis is the per-stream
        # `[seqstart_k, seqlen_k)` pair, not a per-row sliding window.  There is
        # no argument to pass one, so it cannot serve this at any shape.
        return False
    try:
        import cutlass

        from oasr.kernels.cute.attention.base import pick_arch_cls

        # CuteDSL ships no stubs, so its dtype singletons are invisible to mypy.
        f16 = cutlass.Float16  # type: ignore[attr-defined]
        bf16 = cutlass.BFloat16  # type: ignore[attr-defined]
        cute_dtype = f16 if dtype_str == "float16" else bf16
        return bool(
            pick_arch_cls(*cap).can_implement(
                dtype=cute_dtype,
                head_dim=head_dim,
                m_block_size=m_block,
                n_block_size=n_block,
                num_threads=num_threads,
                has_bias=has_bias,
                paged=paged,
                block_size=block_size,
                bias_aligned=bias_aligned,
                causal=causal,
            )
        )
    except Exception:  # CuteDSL missing / probe failed -> SDPA is the answer
        return False


@functools.cache
def fmha_cxx_supports(
    *,
    head_dim: int,
    dtype_str: str,
    paged: bool = False,
    causal: bool = False,
    local: bool = False,
) -> bool:
    """Can the **C++** lane serve this shape, whichever lane is preferred?

    :func:`fmha_config_supported` answers for the *selected* backend, which is
    the right question when routing a call that has already chosen one.  This
    is the other question -- "is there a lane that can do this at all?" -- and
    it is what a degrade path needs, because the lane it is degrading *from*
    is by definition the one that said no.
    """
    cap = _capability_probe()[0]
    if cap is None:
        return False
    try:
        from oasr.jit import fmha as _fmha_cxx
    except ImportError:  # the C++ lane is optional
        return False
    return _fmha_cxx.config_supported(
        sm=cap[0] * 10 + cap[1],
        dtype_str=dtype_str,
        head_dim=head_dim,
        paged=paged,
        causal=causal,
        local=local,
    )


@functools.cache
def fmha_backend_for(
    *,
    head_dim: int,
    dtype_str: str,
    paged: bool = False,
    causal: bool = False,
    local: bool = False,
) -> str:
    """Which backend will actually run this configuration under ``auto``.

    :func:`select_backend` answers "which lane is preferred in this process",
    which is a *mode* question and cannot see the shape.  This answers the
    remaining one: whether the preferred lane can serve *this* call, and what
    to degrade to when it cannot.

    The case that forced it into existence is the sliding window.  It is a
    capability the C++ lane has and the CuTeDSL one structurally does not, so
    under ``OASR_ATTN_BACKEND=auto`` -- which still resolves to ``cute`` --
    a windowed call would otherwise raise on a machine that has a perfectly
    good kernel for it two lanes over.  Naming a backend explicitly still means
    requiring it; this function is only consulted when nobody named one.

    On an architecture where ``auto`` resolved to the C++ lane
    (:data:`CXX_PREFERRED_SM`) a shape it cannot serve degrades straight to
    SDPA: sm_90's CuTeDSL lane runs where it is named, and ``auto`` does not
    reach it until a measurement says it should.  A process that *named*
    ``cxx`` keeps requiring it.
    """
    backend = select_backend()
    if backend == "sdpa":
        return backend
    if backend == "cxx":
        if _BACKEND_MODE != "auto" or fmha_cxx_supports(
            head_dim=head_dim, dtype_str=dtype_str, paged=paged, causal=causal, local=local
        ):
            return "cxx"
        return "sdpa"
    if fmha_config_supported(
        head_dim=head_dim,
        dtype_str=dtype_str,
        paged=paged,
        causal=causal,
        local=local,
    ):
        return backend
    # The preferred lane declined.  Try the other fused one before SDPA.
    if fmha_cxx_supports(
        head_dim=head_dim, dtype_str=dtype_str, paged=paged, causal=causal, local=local
    ):
        return "cxx"
    return "sdpa"


#: Architectures where an untuned single-query decode step prefers the C++ lane
#: (:func:`fmha_decode_backend`), each by a measured sweep, never by analogy.
#: On sm120 (RTX 5090), over 725 points -- 6x64 fp16, 20x64 fp16 and 32x128 bf16
#: heads, batch 1-64, key extent 64-2048, paged and dense, rows full-length,
#: ragged or left-padded, L2 rotated -- the CuTeDSL default tile was 1.22x the
#: faster lane's time in geometric mean and up to 4.6x (small batch over a long
#: cache, where only the C++ lane splits the keys), and the C++ lane 1.010x, at
#: worst 1.14x on a 2-us step.  Another architecture joins this set when the same
#: sweep has been run on it.
DECODE_PREFERS_CXX_SM = frozenset({120})


@functools.cache
def fmha_decode_backend(*, head_dim: int, dtype_str: str, paged: bool) -> str:
    """Which lane an untuned single-query decode step runs under ``auto``.

    A decode step -- one query row per sequence, no bias, no mask but the key
    window (``cache_seqlens``, and ``cache_seqstarts`` for a left-padded
    prefill) -- is memory-bound and, at small batch, short of CTAs.  The C++ lane
    splits its keys across CTAs (``oasr.jit.fmha.num_splits``) and the CuTeDSL
    one does not, so on an architecture in :data:`DECODE_PREFERS_CXX_SM` the
    step goes to the C++ lane wherever it can serve it.  A measured ``fmha``
    tuning entry still overrides this, and so does naming a lane
    (``OASR_ATTN_BACKEND=cute`` keeps meaning the CuTeDSL kernel everywhere).
    """
    backend = select_backend()
    if _BACKEND_MODE == "auto" and backend == "cxx":
        # The C++ lane is this architecture's fused lane (CXX_PREFERRED_SM):
        # serve the step there when it can, else SDPA.
        return fmha_backend_for(head_dim=head_dim, dtype_str=dtype_str, paged=paged)
    if _BACKEND_MODE != "auto" or backend != "cute":
        return backend
    cap = _capability_probe()[0]
    if cap is None or cap[0] * 10 + cap[1] not in DECODE_PREFERS_CXX_SM:
        return backend
    if fmha_cxx_supports(head_dim=head_dim, dtype_str=dtype_str, paged=paged):
        return "cxx"
    return backend


# ---------------------------------------------------------------------------
# FP8 KV cache
# ---------------------------------------------------------------------------


def fmha_kv8_backend() -> str:
    """Which lane reads an **fp8 KV cache** -- a declared rule, not a preference.

    Only the C++ lane has fp8-KV variants (``oasr.jit.fmha.gen_fmha_kv8_module``),
    so an fp8 read goes there whichever lane the process prefers for
    served-dtype attention: under ``auto`` (which resolves to ``cute`` for
    served-dtype calls) and under ``cxx``.  The two process modes that *name*
    another lane keep their meaning: ``sdpa`` forces the reference, which
    dequantizes the cache and runs SDPA (a debugging A/B, not a serving path --
    the engine refuses ``kv_cache="fp8_e4m3"`` under it); ``cute`` requires a lane
    that cannot read fp8, so it raises.  Shape support is a separate question,
    :func:`fmha_kv8_refusal`.
    """
    mode = get_backend_mode()
    if mode == "sdpa":
        return "sdpa"
    if mode == "cute":
        raise NotImplementedError(
            "OASR_ATTN_BACKEND=cute requires the CuTeDSL attention lane, which cannot read "
            "an fp8 KV cache; the fp8 variants are the C++ lane's (OASR_ATTN_BACKEND=auto "
            "or cxx)"
        )
    return "cxx"


@functools.cache
def fmha_kv8_refusal(
    *,
    head_dim: int,
    dtype_str: str,
    paged: bool = False,
    causal: bool = False,
    local: bool = False,
    has_bias: bool = False,
) -> Optional[str]:
    """Why an fp8-KV read of this shape cannot be served on this device, or ``None``.

    The reason is the error a caller sees (``oasr.fmha`` raises it) and the one
    the engine names when it refuses ``quantization.kv_cache`` at construction:
    a missing variant is declared, never routed around (``AGENTS.md`` rule 3).
    """
    cap = _capability_probe()[0]
    if cap is None:
        return "no CUDA device is visible"
    try:
        from oasr.jit import fmha as _fmha_cxx
    except ImportError:  # pragma: no cover - the C++ lane is optional
        return "the C++ attention lane is not available in this build"
    return _fmha_cxx.kv8_refusal(
        sm=cap[0] * 10 + cap[1],
        dtype_str=dtype_str,
        head_dim=head_dim,
        paged=paged,
        causal=causal,
        local=local,
        has_bias=has_bias,
    )


class _Signature(NamedTuple):
    """An attention call's compile key minus the tile and the bias alignment."""

    head_dim: int
    dtype_str: str
    num_heads: int
    num_kv_heads: int
    has_bias: bool
    paged: bool
    block_size: int
    causal: bool
    has_seqstart: bool


#: Every signature a CuTeDSL variant has been compiled for in this process.
_SEEN_SIGNATURES: "set[_Signature]" = set()

#: The tile an untabled call runs (``oasr.functionals.attention._CUTE_DEFAULT_TILE``).
_DEFAULT_TILE = (64, 64, 128)


def _table_tiles(sig: _Signature, sm: int) -> "set[Tuple[int, int, int, bool]]":
    """Every CuTeDSL ``(m, n, threads, bias_aligned)`` the tuning table can pick for *sig*.

    Over every batch bucket, query class and key-length region the table holds
    for the signature: whichever of them traffic reaches, its tile is in here.
    """
    from oasr.tune.database import parse_sig_key

    from .attention_select import FAMILY, OP, _tier_views

    want = {
        "D": str(sig.head_dim),
        "H": str(sig.num_heads),
        "Hkv": str(sig.num_kv_heads),
        "mask": "causal" if sig.causal else "none",
        "bias": str(int(sig.has_bias)),
        "kv": f"paged{sig.block_size}" if sig.paged else "dense",
        "ss": str(int(sig.has_seqstart)),
    }
    tiles: "set[Tuple[int, int, int, bool]]" = set()
    for _tier, table in _tier_views(sm):
        for key, rules in table.items():
            family, fields = parse_sig_key(key)
            if family != FAMILY or fields.get("op") != OP:
                continue
            if any(str(fields.get(k)) != v for k, v in want.items()):
                continue
            aligned = bool(sig.has_bias) and str(fields.get("ba")) == "1"
            for _t_hi, _cid, choice in rules:
                if getattr(choice, "lane", None) == "cute":
                    tiles.add((choice.m_block, choice.n_block, choice.threads, aligned))
    return tiles


def precompile_fmha_variants(
    signatures: "Optional[Any]" = None, *, budget_s: Optional[float] = None
) -> Tuple[int, int]:
    """Compile, ahead of traffic, every CuTeDSL variant these signatures can route to.

    A variant compiles on first use: about 1.3 s of MLIR generation and
    compilation, on whichever live request first needs it.  Measured: a U2++
    batch with a 25 s utterance took 1,194 ms where its repeats took 9 ms, and
    Whisper's first request spent 2.1-2.2 s of 2.6 s here.  Which variant a call
    needs depends on the tile the tuning table picks for its batch, query and key
    length, and on the parity of its key length (``bias_aligned``) -- so it is
    reached by traffic, not by the one start-up forward.

    ``signatures`` defaults to every signature compiled so far in this process
    (so call it after a forward per attention site has run).  ``budget_s``
    bounds the time spent; the remaining variants then compile on first use as
    before.  Returns ``(compiled, failed)``.
    """
    import time

    cap, backend = _capability_probe()
    # Only the CuTeDSL lane compiles per variant.  Where it is not this GPU's
    # attention backend -- Hopper and data-center Blackwell (the ``fmha-arch``
    # gap), or a pinned ``cxx`` / ``sdpa`` -- there is nothing to precompile, and
    # trying would count every variant as a failure.
    if cap is None or backend != "cute":
        return 0, 0
    sm = cap[0] * 10 + cap[1]
    sigs = list(_SEEN_SIGNATURES if signatures is None else signatures)
    t0 = time.perf_counter()
    compiled = failed = 0
    for sig in sigs:
        variants = set(_table_tiles(sig, sm))
        for aligned in (False, True) if sig.has_bias else (False,):
            variants.add((*_DEFAULT_TILE, aligned))
        for m_block, n_block, threads, aligned in sorted(variants):
            if budget_s is not None and time.perf_counter() - t0 > budget_s:
                logger.info(
                    "attention precompile stopped at its %.0f s budget; the rest compile on use",
                    budget_s,
                )
                return compiled, failed
            before = _compiled_fmha.cache_info().currsize
            try:
                get_compiled_fmha(
                    head_dim=sig.head_dim,
                    dtype_str=sig.dtype_str,
                    num_heads=sig.num_heads,
                    num_kv_heads=sig.num_kv_heads,
                    has_bias=sig.has_bias,
                    paged=sig.paged,
                    block_size=sig.block_size,
                    m_block=m_block,
                    n_block=n_block,
                    num_threads=threads,
                    bias_aligned=aligned,
                    causal=sig.causal,
                    has_seqstart=sig.has_seqstart,
                )
            except Exception as exc:  # noqa: BLE001 -- a refused tile is not a start-up error
                failed += 1
                logger.debug(
                    "attention variant %s not precompiled: %s", (sig, m_block, n_block), exc
                )
                continue
            compiled += _compiled_fmha.cache_info().currsize - before
    return compiled, failed


def get_compiled_fmha(
    *,
    head_dim: int,
    dtype_str: str,
    num_heads: int,
    num_kv_heads: int,
    has_bias: bool,
    paged: bool,
    block_size: int = 0,
    m_block: int = 64,
    n_block: int = 64,
    num_threads: int = 128,
    bias_aligned: bool = False,
    causal: bool = False,
    has_seqstart: bool = False,
    split: bool = False,
):
    """Public accessor — returns a compiled CuteDSL callable, compiling on first call.

    ``split`` asks for the warp-specialized kernel's split-KV variant (sm_90).
    """
    cap = _capability_probe()[0]
    if cap is None:
        raise RuntimeError("no CUDA device available")
    return _compiled_fmha(
        cap,
        head_dim,
        dtype_str,
        num_heads,
        num_kv_heads,
        has_bias,
        paged,
        block_size,
        m_block,
        n_block,
        num_threads,
        bias_aligned,
        causal,
        has_seqstart,
        cute_hopper_enabled(),
        split,
    )


@functools.cache
def cute_hopper_enabled() -> bool:
    """Does the CuTeDSL lane run its warp-specialized kernel on this GPU?

    sm_90 only, and ``OASR_FMHA_SM90`` -- the switch the C++ lane's Hopper kernel
    answers to -- not ``0``: one switch keeps both lanes on their Ampere-class
    mainloops for an A/B.  Read once, like every ``OASR_*`` switch; tests that
    flip it clear this cache and ``oasr.jit.fmha.sm90_lane_enabled``'s.
    """
    cap = _capability_probe()[0]
    if cap is None or cap[0] * 10 + cap[1] != 90:
        return False
    from oasr.jit.fmha import sm90_lane_enabled

    return sm90_lane_enabled()


# ---------------------------------------------------------------------------
# Variable-length (sequence-packed) compile cache
# ---------------------------------------------------------------------------


_VARLEN_KEY = (
    "arch",
    "head_dim",
    "dtype_str",
    "num_heads",
    "num_kv_heads",
    "has_bias",
    "m_block",
    "n_block",
    "num_threads",
    "bias_aligned",
)


def _varlen_spec(*key: Any):
    from . import cute_dsl

    params = dict(zip(_VARLEN_KEY, key), kernel="varlen")
    params["arch"] = [int(v) for v in params["arch"]]
    for flag in ("has_bias", "bias_aligned"):
        params[flag] = bool(params[flag])
    flags = "".join(f"_{flag}" for flag in ("has_bias", "bias_aligned") if params[flag])
    label = (
        f"varlen_{params['dtype_str']}_d{params['head_dim']}"
        f"_h{params['num_heads']}x{params['num_kv_heads']}"
        f"_{params['m_block']}x{params['n_block']}{flags}"
    )
    return cute_dsl.CuteDslJitSpec(
        "fmha", label, params, functools.partial(_compile_fmha_varlen, *key), sources=(__file__,)
    )


@functools.cache
def _compiled_fmha_varlen(
    arch: Tuple[int, int],
    head_dim: int,
    dtype_str: str,
    num_heads: int,
    num_kv_heads: int,
    has_bias: bool,
    m_block: int,
    n_block: int,
    num_threads: int,
    bias_aligned: bool = False,
):
    """``FmhaSm80.forward_varlen`` for packed ``(total, H, D)`` inputs, through
    the persistent cache (:func:`_compile_fmha_varlen` compiles it)."""
    return _varlen_spec(
        arch, head_dim, dtype_str, num_heads, num_kv_heads, has_bias,
        m_block, n_block, num_threads, bias_aligned,
    ).build_and_load()  # fmt: skip


def _compile_fmha_varlen(
    arch: Tuple[int, int],
    head_dim: int,
    dtype_str: str,
    num_heads: int,
    num_kv_heads: int,
    has_bias: bool,
    m_block: int,
    n_block: int,
    num_threads: int,
    bias_aligned: bool = False,
    **compile_options: Any,
):
    """Compile ``FmhaSm80.forward_varlen`` for packed ``(total, H, D)`` inputs.

    Dummy descriptors signal rank/dtype/dynamic-dim only.  The varlen kernel
    consumes packed q/k/v + ``cu_seqlens_q/k`` (+ a packed block-diagonal bias
    and its ``bias_offsets`` when ``has_bias``) and writes a packed output.
    """
    import cutlass
    import cutlass.cute as cute
    import torch
    from cutlass.cute.runtime import from_dlpack

    if dtype_str == "float16":
        cute_dtype = cutlass.Float16
        torch_dtype = torch.float16
    elif dtype_str == "bfloat16":
        cute_dtype = cutlass.BFloat16
        torch_dtype = torch.bfloat16
    else:
        raise ValueError(f"unsupported dtype {dtype_str!r}")

    from oasr.kernels.cute.attention.base import pick_arch_cls

    cls = pick_arch_cls(*arch)
    if not cls.can_implement(
        dtype=cute_dtype,
        head_dim=head_dim,
        m_block_size=m_block,
        n_block_size=n_block,
        num_threads=num_threads,
        has_bias=has_bias,
        paged=False,
        varlen=True,
        bias_aligned=bias_aligned,
    ):
        raise RuntimeError("FmhaSm80.can_implement(varlen=True) returned False")
    inst = cls(
        head_dim=head_dim,
        dtype=cute_dtype,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        has_bias=has_bias,
        paged=False,
        varlen=True,
        m_block_size=m_block,
        n_block_size=n_block,
        num_threads=num_threads,
        bias_aligned=bias_aligned,
    )

    device = "cuda"
    H, H_kv = num_heads, num_kv_heads
    S = 2
    total_q = max(m_block, 8) * S
    total_k = max(n_block, 16) * S
    q = torch.empty(total_q, H, head_dim, dtype=torch_dtype, device=device)
    o = torch.empty(total_q, H, head_dim, dtype=torch_dtype, device=device)
    k = torch.empty(total_k, H_kv, head_dim, dtype=torch_dtype, device=device)
    v = torch.empty(total_k, H_kv, head_dim, dtype=torch_dtype, device=device)

    elem_bits = 16
    align_div = 128 // elem_bits

    def _wrap(t: torch.Tensor) -> "cute.Tensor":
        return (
            from_dlpack(t, assumed_align=16, enable_tvm_ffi=True)
            .mark_layout_dynamic(leading_dim=t.dim() - 1)
            .mark_compact_shape_dynamic(
                mode=t.dim() - 1,
                stride_order=t.dim_order(),
                divisibility=align_div,
            )
        )

    mQ, mK, mV, mO = _wrap(q), _wrap(k), _wrap(v), _wrap(o)

    if has_bias:
        bias = torch.empty(H * total_q * total_k, dtype=torch_dtype, device=device)
        mBias = from_dlpack(bias, assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(
            leading_dim=0
        )
        # int64, the packed layout's own type: a packed bias outgrows an int32
        # index long before memory runs out.  The buffer itself is still
        # addressed with 32-bit indices here -- the binding refuses one past
        # int32 -- so the kernel narrows each offset it reads, and
        # `fmha_varlen` sends a longer buffer to the C++ lane.
        bias_off = torch.zeros(S + 1, dtype=torch.int64, device=device)
        mBiasOff = from_dlpack(bias_off, assumed_align=8, enable_tvm_ffi=True).mark_layout_dynamic(
            leading_dim=0
        )
    else:
        mBias = from_dlpack(
            torch.empty((), dtype=torch_dtype, device=device),
            assumed_align=16,
            enable_tvm_ffi=True,
        )
        mBiasOff = from_dlpack(
            torch.empty((), dtype=torch.int64, device=device),
            assumed_align=8,
            enable_tvm_ffi=True,
        )

    cu_q = torch.zeros(S + 1, dtype=torch.int32, device=device)
    cu_k = torch.zeros(S + 1, dtype=torch.int32, device=device)
    mCuQ = from_dlpack(cu_q, assumed_align=4, enable_tvm_ffi=True).mark_layout_dynamic(
        leading_dim=0
    )
    mCuK = from_dlpack(cu_k, assumed_align=4, enable_tvm_ffi=True).mark_layout_dynamic(
        leading_dim=0
    )

    import cuda.bindings.driver as cuda_driver

    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    softmax_scale = cutlass.Float32(1.0 / (head_dim**0.5))
    max_seqlen_q = cutlass.Int32(max(m_block, 8))

    return cute.compile(
        inst.forward_varlen,
        mQ,
        mK,
        mV,
        mO,
        mBias,
        mBiasOff,
        mCuQ,
        mCuK,
        max_seqlen_q,
        softmax_scale,
        stream,
        **compile_options,
    )


def get_compiled_fmha_varlen(
    *,
    head_dim: int,
    dtype_str: str,
    num_heads: int,
    num_kv_heads: int,
    has_bias: bool,
    m_block: int = 64,
    n_block: int = 64,
    num_threads: int = 128,
    bias_aligned: bool = False,
):
    """Public accessor for the compiled varlen kernel."""
    cap = _capability_probe()[0]
    if cap is None:
        raise RuntimeError("no CUDA device available")
    return _compiled_fmha_varlen(
        cap,
        head_dim,
        dtype_str,
        num_heads,
        num_kv_heads,
        has_bias,
        m_block,
        n_block,
        num_threads,
        bias_aligned,
    )


# ---------------------------------------------------------------------------
# Warmup helper
# ---------------------------------------------------------------------------


def warmup_fmha(
    *,
    n_head: int,
    n_kv_head: int,
    head_dim: int,
    max_batch_size: int,  # noqa: ARG001 -- reserved for future use
    chunk_size: int,  # noqa: ARG001
    max_attention_key_size: int,  # noqa: ARG001
    device: Any,  # noqa: ARG001
    dtype: Any,
) -> None:
    """Eagerly populate the compile cache for a given Conformer config.

    Skips silently on archs other than SM120 or when the active backend is
    ``sdpa``.
    """
    if select_backend() != "cute":
        return
    import torch

    dtype_str = (
        "float16" if dtype == torch.float16 else ("bfloat16" if dtype == torch.bfloat16 else None)
    )
    if dtype_str is None:
        return
    for has_bias in (False, True):
        try:
            get_compiled_fmha(
                head_dim=head_dim,
                dtype_str=dtype_str,
                num_heads=n_head,
                num_kv_heads=n_kv_head,
                has_bias=has_bias,
                paged=False,
            )
        except Exception as exc:
            logger.warning("warmup_fmha (has_bias=%s) failed: %s", has_bias, exc)
