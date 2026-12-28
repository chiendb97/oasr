# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Which backend an :mod:`oasr.layers` module computes on.

OASR targets **GPU inference**.  ``oasr`` is the backend; PyTorch is an
*optional backend you select*, not a safety net the framework slides into.
The difference is not cosmetic: a layer that quietly routes an unsupported
shape to ``F.linear`` makes a missing kernel invisible, and an invisible gap
never gets closed.  Everything here exists to keep gaps visible.

Two tiers, and they are not the same thing:

**Out of scope.**  CPU tensors and fp32.  The framework does not target them —
they exist so the upstream parity oracles and the CPU test suite can run at
all — so the torch backend serves them.  Reported once per process, never an
error, and not a gap: there is nothing to close.

**In scope, unimplemented.**  A CUDA fp16/bf16 shape an OASR kernel refuses.
That is a **kernel gap**.  It must be declared in :data:`KERNEL_GAPS`, naming
what is missing and which layer has to fix it, or the module *raises* rather
than degrading.  Declared gaps are counted and printable
(:func:`format_gap_report`), and ``tests/models/test_layer_waist.py`` asserts the
declared set only shrinks.

Separately from both, a few calls go to torch because the kernel is measurably
**slower**, not because it cannot run — see :data:`GEMM_MIN_ROWS` and the
attention table in ``oasr/layers/attention/core.py``.  Those are performance
policy, counted under their own heading so they are never mistaken for gaps.
Each one is also a standing argument for kernel work.

``OASR_LAYERS_BACKEND`` selects the backend for the process:

``oasr`` (default)
    OASR kernels.  Out-of-scope inputs use torch; an undeclared in-scope
    refusal raises.
``torch``
    The optional backend, selected deliberately: never calls a kernel.  Used
    by the CPU parity oracles and as the A/B for "is this the kernels' fault".
"""

from __future__ import annotations

import importlib
import logging
import os
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterator, Optional

import torch

logger = logging.getLogger(__name__)

#: dtypes the CUTLASS GEMM kernels accept.
GEMM_DTYPES = (torch.float16, torch.bfloat16)
#: dtypes the handwritten norm kernels accept.
NORM_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
#: dtypes the framework actually serves.  fp32 is out of scope (oracles only).
SERVED_DTYPES = (torch.float16, torch.bfloat16)
#: CUTLASS 2.x alignment-8 iterators: both GEMM free dimensions must divide by 8.
GEMM_ALIGNMENT = 8

#: GEMM row floor for the default tiled kernel. Exact shape rules may override
#: this performance policy; dispatch must remain independent of capture state.
GEMM_MIN_ROWS = 128

#: SM families whose dense (``groups == 1``), non-pointwise Conv2d with at least
#: ``CONV2D_CUDNN_MIN_IN_CHANNELS`` input channels runs through cuDNN
#: (``F.conv2d`` on channels-last views of the NHWC tensors: no copy) instead
#: of the CUTLASS implicit GEMM.  Measured on H100, cuDNN won every such shape
#: the served architectures run -- U2++'s 256 -> 256 stride-2 layer at batch
#: 1/16/64 and 20 s (1.33-1.41x) and Zipformer's 8 -> 32 and 32 -> 128 embed
#: layers (6.2x and 2.1x).  Pointwise ones are GEMMs and stay tuned there; the
#: narrow stems (fewer input channels) have their own routing in
#: ``oasr.functionals.conv``.  Another family joins when it has been measured.
CONV2D_CUDNN_SMS = frozenset({90})
CONV2D_CUDNN_MIN_IN_CHANNELS = 8

#: Work floor for fused causal-plus-window attention. Below it, fixed launch
#: overhead outweighs avoiding the library path's materialized mask.
FMHA_CAUSAL_WINDOW_MIN_MACS = 1 << 30


@dataclass(frozen=True)
class KernelGap:
    """A shape OASR has no kernel for, on hardware and in a dtype it serves."""

    #: Stable slug, used as the counter key and in the conformance test.
    id: str
    #: What the kernels cannot do.
    what: str
    #: Where it has to be fixed, and how.  Not "why we gave up".
    fix: str


#: Every in-scope shape currently served by torch because no kernel exists.
#:
#: This list is the project's honest kernel-coverage debt.  Adding an entry is
#: a deliberate act that shows up in review; removing one is the goal.  A
#: refusal with no entry here raises instead of silently degrading.
KERNEL_GAPS: Dict[str, KernelGap] = {
    g.id: g
    for g in (
        KernelGap(
            id="fmha-head-dim",
            what=(
                "a head_dim so large that even the narrowest K tile at the "
                "shallowest ring overflows shared memory: >384 on a 99 KB arch "
                "(sm_86 / sm_89 / sm_120), >640 on sm_80's 163 KB"
            ),
            fix=(
                "kernel: an M tile below 64, which is the axis select_tile "
                "cannot search (can_implement needs (m_block * 2) % num_threads "
                "== 0). head_dim 128 used to land here and no longer does — the "
                "ring depth is sized to the budget of the arch actually running "
                "(FmhaSm80.select_num_stages via pick_arch_cls's per-SM class), "
                "which is what stranded Paraformer's d_k=128 SANM attention on "
                "SDPA. The boundary is per-arch because the budget is; quoting "
                "one number for all of them is what hid sm_86/sm_89 being "
                "budgeted with sm_80's. No in-tree model reaches either limit"
            ),
        ),
        KernelGap(
            id="fmha-arch",
            what=(
                "fused attention on an SM no attention lane is built for: the "
                "CuTeDSL and C++ CuTe kernels both cover sm_80 / sm_86 / sm_89 / "
                "sm_90 / sm_120 (each with a warp-specialized TMA + wgmma kernel "
                "on Hopper), so data-center Blackwell (sm_100) runs every masked "
                "attention call -- padding, windows, biases -- on SDPA, the mask "
                "materialized"
            ),
            fix=(
                "kernel: a Blackwell attention lane (TMA with tcgen05), or the C++ "
                "lane's mma.sync kernel built for sm_100 (SUPPORTED_SM in "
                "oasr/jit/fmha.py) once it is measured against SDPA's flash and "
                "cuDNN paths there, as sm_90 was (CXX_PREFERRED_SM). It used to "
                "be counted as fmha-head-dim, blaming shared memory"
            ),
        ),
        KernelGap(
            id="transducer-beam-topk",
            what=(
                "a transducer beam-search frame outside the fused selection "
                "kernel's scope: a vocabulary over 1024 -- past torch's warp "
                "log-softmax, whose reduction order the kernel reproduces so its "
                "scores are bit-identical -- or a beam over 32, its k x k "
                "shared-memory candidate grid"
            ),
            fix=(
                "kernel: a block-level log-softmax pass for V > 1024 (torch's "
                "cunn_SoftMaxForward order, or a stated departure from it) and a "
                "two-level candidate merge for wider beams. No in-tree model "
                "reaches either: the icefall transducer's vocabulary is 500, "
                "beams are 4-10, and Nemotron's recurrent predictor refuses beam "
                "search outright"
            ),
        ),
        KernelGap(
            id="fmha-paged-config",
            what=(
                "a paged attention config the arch class refuses: a head_dim off "
                "the paged loader's 32-element MMA k-stride (it skips per-element "
                "head-dim predication), or a page size no K tile is a multiple of"
            ),
            fix=(
                "kernel: predicate the paged loader's head-dim reads, which is "
                "what the dense path already does, and allow a page size that "
                "does not divide n_block by walking a partial page. Reached only "
                "by tiny test configs today — every shipped decoder's head_dim is "
                "64 or 128 and the pool's page size is a power of two — so the "
                "fallback here is a gather plus SDPA, correct but a full copy of "
                "the pages the paged path exists to avoid"
            ),
        ),
        KernelGap(
            id="scaled-mm-int8-sm75",
            what=(
                "a W8A8 int8 quantized layer on Turing (sm75): the int8 scaled GEMM "
                "is the CUTLASS 2.x Sm80 mma.sync kernel (16x8x32), which sm75 "
                "cannot run"
            ),
            fix=(
                "kernel: an Sm75 instantiation of include/oasr/scaled_mm/ with the "
                "8x8x16 int8 MMA atom and its own config space in "
                "oasr/jit/scaled_mm.py.  Until then a quantized checkpoint on sm75 "
                "runs the torch reference of the pinned numerics -- correct, slow"
            ),
        ),
        KernelGap(
            id="scaled-conv-int8-sm75",
            what=(
                "a quantized int8 convolution on Turing (sm75): the int8 implicit-GEMM "
                "convolution is the CUTLASS 2.x Sm80 mma.sync kernel (16x8x32), which "
                "sm75 cannot run"
            ),
            fix=(
                "kernel: an Sm75 instantiation of include/oasr/scaled_conv/ with the "
                "8x8x16 int8 MMA atom.  Until then a quantized convolution on sm75 runs "
                "the torch reference of the pinned numerics -- correct, slow"
            ),
        ),
    )
}

_VALID_MODES = ("oasr", "torch")

_MODE: Optional[str] = None
#: gap id -> times taken this process.
_GAP_HITS: Counter = Counter()
#: policy reason -> times taken this process.
_POLICY_HITS: Counter = Counter()
#: out-of-scope reason -> times taken (reported once each).
_OUT_OF_SCOPE: Counter = Counter()


def layers_backend() -> str:
    """Resolved ``OASR_LAYERS_BACKEND`` (cached after the first read)."""
    global _MODE
    if _MODE is None:
        mode = os.environ.get("OASR_LAYERS_BACKEND", "oasr").strip().lower()
        if mode not in _VALID_MODES:
            raise ValueError(
                f"OASR_LAYERS_BACKEND={mode!r} is not one of {_VALID_MODES}. "
                "(There is no 'auto': torch is a backend you select, not a fallback.)"
            )
        _MODE = mode
    return _MODE


def set_layers_backend(mode: str) -> None:
    """Select the backend for this process (tests, benchmarks, A/B switches)."""
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
    global _MODE
    _MODE = mode


@contextmanager
def layers_backend_override(mode: str) -> Iterator[None]:
    """Scoped :func:`set_layers_backend`."""
    previous = layers_backend()
    set_layers_backend(mode)
    try:
        yield
    finally:
        set_layers_backend(previous)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def gap_hits() -> Dict[str, int]:
    """Declared kernel gaps taken this process, by id."""
    return dict(_GAP_HITS)


def policy_hits() -> Dict[str, int]:
    """Torch calls made on *performance* grounds, by reason."""
    return dict(_POLICY_HITS)


def reset_backend_stats() -> None:
    """Clear the counters (per-test isolation, per-benchmark accounting).

    Includes the GEMM rule-miss table, both shape-aware heuristics'
    untuned-architecture counters and the tuned-table extrapolation record, so
    ``reset`` → run → report stays one call for everything
    :func:`format_gap_report` prints.
    """
    _GAP_HITS.clear()
    _POLICY_HITS.clear()
    _OUT_OF_SCOPE.clear()
    try:
        from oasr.jit.gemm import reset_rule_misses

        reset_rule_misses()
    except Exception:  # noqa: BLE001
        pass
    try:
        from oasr.jit.conv import reset_heuristic_stats

        reset_heuristic_stats()
    except Exception:  # noqa: BLE001
        pass
    try:
        from oasr.jit.measured import reset_extrapolations

        reset_extrapolations()
    except Exception:  # noqa: BLE001
        pass


def format_gap_report() -> str:
    """Human-readable summary of what did not reach a kernel — or reached an
    untuned one — and why.

    Deliberately separates the categories, because the action differs for each.
    A gap is debt; a policy hit is a decision; an out-of-scope hit is neither. A
    shape with no rule wants that shape tuned and an architecture with no table
    wants a sweep. And a table measured on another GPU is none of those: it was
    tuned, carefully, somewhere else.
    """
    lines = [f"oasr.layers backend: {layers_backend()}"]
    if _GAP_HITS:
        lines.append("  kernel gaps taken (missing kernels — debt):")
        for gid, n in sorted(_GAP_HITS.items()):
            lines.append(f"    {gid:<20} x{n:<8} {KERNEL_GAPS[gid].what}")
            lines.append(f"    {'':<20}  {'':<8} fix at → {KERNEL_GAPS[gid].fix}")
    if _POLICY_HITS:
        lines.append("  torch chosen on performance grounds (measured, not missing):")
        for reason, n in sorted(_POLICY_HITS.items()):
            lines.append(f"    {reason:<20} x{n}")
    if _OUT_OF_SCOPE:
        lines.append("  out of scope for a GPU inference framework:")
        for reason, n in sorted(_OUT_OF_SCOPE.items()):
            lines.append(f"    {reason:<20} x{n}")
    if not (_GAP_HITS or _POLICY_HITS or _OUT_OF_SCOPE):
        lines.append("  every call reached an OASR kernel")
    # A GEMM that reached a kernel can still have reached an *untuned* one, which
    # is a third thing: not debt, not a decision, just nobody having measured this
    # model's widths.  Imported lazily — ``oasr.jit.gemm`` is deliberately kept off
    # the layers import path (see the note at the top of ``oasr/functionals/gemm.py``).
    try:
        from oasr.jit.gemm import rule_misses

        misses = rule_misses()
    except Exception:  # noqa: BLE001 — diagnostics must never break the caller
        misses = {}
    if misses:
        lines.append(
            "  GEMM shapes with no tuned rule (ran on the cost model's pick or the fallback tile):"
        )
        for (op, N, K), (calls, m_lo, m_hi) in sorted(misses.items(), key=lambda kv: -kv[1][0]):
            span = f"{m_lo}" if m_lo == m_hi else f"{m_lo}..{m_hi}"
            lines.append(f"    {op:<18} N={N:<6} K={K:<6} x{calls:<7} M={span}")
        lines.append(
            "    tune with → oasr tune export-misses + oasr tune build "
            "(or scripts/tune_asr_gemm.py)"
        )
    # Which tier of the tuning DB served the shapes that *were* resolved: the
    # user tier (this machine's own tuning), the shipped one, the cost model
    # (an uncovered width), or the untuned default.
    try:
        from oasr.tune.database import tier_counts

        tiers = tier_counts()
    except Exception:  # noqa: BLE001 — diagnostics must never break the caller
        tiers = {}
    if tiers:
        by_tier: Dict[str, int] = {}
        for (_family, _op, tier), n in tiers.items():
            by_tier[tier] = by_tier.get(tier, 0) + n
        parts = ", ".join(
            f"{t}={by_tier[t]}" for t in ("user", "system", "model", "default") if by_tier.get(t)
        )
        lines.append(f"  tuned-kernel selection by tier (distinct shapes): {parts}")
    # A family that reached a kernel, but not its first choice: where compiling
    # is forbidden and the tuned module is not precompiled, the next backend
    # that computes the same function serves (``oasr.jit.fallback``).  Not a
    # missing kernel and not a decision -- a deployment built without it.
    try:
        from oasr.jit import fallback

        standing_in = fallback.fallbacks()
    except Exception:  # noqa: BLE001 — diagnostics must never break the caller
        standing_in = []
    if standing_in:
        lines.append(
            "  kernel families on a stand-in (first choice not precompiled, JIT disabled):"
        )
        for entry in standing_in:
            note = f" -- {entry.note}" if entry.note else ""
            passed = ", ".join(name for name, _why in entry.skipped)
            lines.append(f"    {entry.family:<18} {entry.chosen}{note} (instead of {passed})")
        lines.append("    build the tuned modules with → python -m oasr.aot --out-dir DIR")
    # And a fourth thing, one level up from an untuned *width*: an untuned
    # *architecture*, where the table is not consulted at all and every shape
    # takes the fallback tile.  It reads as silence in every other counter --
    # nothing was missing, nothing was chosen, no rule was missed -- which is
    # why it is stated here rather than left to whoever notices the table is
    # named for one SM.
    inactive: Dict[str, Dict[int, int]] = {}
    for label, module in (("GEMM", "oasr.jit.gemm"), ("Conv1D", "oasr.jit.conv")):
        try:
            mod = importlib.import_module(module)
            counts = mod.heuristic_inactive()
        except Exception:  # noqa: BLE001 — diagnostics must never break the caller
            continue
        if counts:
            inactive[label] = counts
    if inactive:
        lines.append("  shape-aware tables not tuned for this GPU (every shape used the default):")
        for label, counts in inactive.items():
            for sm, calls in sorted(counts.items()):
                lines.append(f"    {label:<18} sm{sm:<5} x{calls}")
        lines.append(
            "    tune this card with → oasr tune census + oasr tune build "
            "(or scripts/tune_asr_gemm.py)"
        )
    # And a fifth: a table that *was* tuned, on somebody else's GPU.  A fixed
    # (hidden, batch) cut-off encodes a crossover between a weight-streaming
    # kernel and a library GEMM, and that crossover is a function of SM count and
    # memory bandwidth -- an A30, an A100, an L40S and a 5090 put it in four
    # places.  The routing still uses it, because which side wins at each extreme
    # is a property of the algorithm; what is unknown off the measured card is
    # where the two meet.  Saying "extrapolated" is the difference between a
    # number somebody can re-measure and a number nobody knows to question.
    try:
        from oasr.jit.measured import extrapolations

        extrapolated = extrapolations()
    except Exception:  # noqa: BLE001 — diagnostics must never break the caller
        extrapolated = {}
    if extrapolated:
        lines.append("  routing tables measured on another GPU (applied as an extrapolation):")
        for table, where in sorted(extrapolated.items()):
            lines.append(f"    {table}")
            lines.append(f"    {'':<4}{where}")
    return "\n".join(lines)


def out_of_scope(reason: str) -> bool:
    """CPU / fp32: served by torch because the framework does not target them."""
    first = _OUT_OF_SCOPE[reason] == 0
    _OUT_OF_SCOPE[reason] += 1
    if first:
        logger.info(
            "oasr.layers: %s — using the torch backend (OASR targets GPU fp16/bf16 "
            "inference; this path exists for the CPU parity oracles).",
            reason,
        )
    return False


def take_gap(gap_id: str, detail: str) -> bool:
    """Record a declared kernel gap, or raise if it is not declared.

    Returning ``False`` (use torch) is only legitimate for a gap somebody has
    written down. An undeclared refusal is a bug or an unfinished kernel, and
    it should stop the run rather than quietly cost throughput forever.
    """
    gap = KERNEL_GAPS.get(gap_id)
    if gap is None:
        raise RuntimeError(
            f"no OASR kernel for this call ({detail}) and no declared gap "
            f"{gap_id!r}. Fix it at the kernel or model layer, or — if it "
            f"genuinely cannot be fixed yet — add a KernelGap to "
            f"oasr/layers/_backend.py saying where it must be fixed."
        )
    first = _GAP_HITS[gap_id] == 0
    _GAP_HITS[gap_id] += 1
    if first:
        logger.warning(
            "oasr.layers: kernel gap %r taken (%s) — %s. Fix at → %s",
            gap_id,
            detail,
            gap.what,
            gap.fix,
        )
    return False


def take_policy(reason: str) -> bool:
    _POLICY_HITS[reason] += 1
    return False


# ---------------------------------------------------------------------------
# Per-family backend decisions
# ---------------------------------------------------------------------------


def use_gemm_kernel(x: torch.Tensor, in_features: int, out_features: int) -> bool:
    """Should this projection go through ``oasr.gemm``?"""
    if layers_backend() == "torch":
        return False
    if not x.is_cuda:
        return out_of_scope("CPU tensor")
    if x.dtype not in SERVED_DTYPES:
        return out_of_scope(f"dtype {x.dtype}")

    if in_features % GEMM_ALIGNMENT or out_features % GEMM_ALIGNMENT:
        # Not declared as a gap: every in-tree case is fixable at the model
        # layer by padding the projection, which the WeNet CTC head has done
        # since day one.  So this raises, and the fix is to pad.
        return take_gap(
            "gemm-unaligned",
            f"Linear({in_features} -> {out_features}) is not "
            f"{GEMM_ALIGNMENT}-aligned on both axes; pad the projection "
            f"(see oasr/models/conformer/convert.py for the CTC-head precedent)",
        )

    if x.numel() // in_features < GEMM_MIN_ROWS:
        return take_policy("gemm-below-row-floor")
    return True


def use_gemm_log_softmax_kernel(x: torch.Tensor) -> bool:
    """Should the fused CTC projection (``Linear`` -> ``log_softmax``) take its kernel?

    Only CPU / fp32 / the torch override leave it: the kernel serves fp16 and bf16
    on CUDA at every row count (no row floor -- streaming chunks are a few rows and
    have always taken it), and an unaligned vocabulary is refused by the kernel
    itself, since every in-tree head is padded.  fp32 on CUDA is how calibration
    runs the fp32 master, so it must reach torch rather than the fp16-only kernel.
    """
    if layers_backend() == "torch":
        return False
    if not x.is_cuda:
        return out_of_scope("CPU tensor")
    if x.dtype not in SERVED_DTYPES:
        return out_of_scope(f"dtype {x.dtype}")
    return True


def is_row_dense(x: torch.Tensor) -> bool:
    """Do ``x``'s trailing-dim rows tile its memory exactly, in some order?

    The real precondition of a row-wise kernel walking ``base + row * row_len``
    — see ``IsRowDense`` in ``csrc/tvm_ffi_utils.h``, which this mirrors.  It
    accepts a *permuted* dense view (Zipformer's ``(T, B, C)`` transpose) and
    rejects a padded one (``x[..., :32]`` of a wider buffer), where plain
    ``is_contiguous()`` refuses both.
    """
    if x.dim() < 1 or x.stride(-1) != 1:
        return False
    span = 1
    for extent, stride in zip(x.shape, x.stride()):
        if extent > 1 and stride <= 0:
            return False
        span += (extent - 1) * stride
    return span == x.numel()


def use_norm_kernel(x: torch.Tensor) -> bool:
    """Should this normalization go through the OASR norm kernels?"""
    if layers_backend() == "torch":
        return False
    if not x.is_cuda:
        return out_of_scope("CPU tensor")
    if x.dtype not in NORM_DTYPES:
        return out_of_scope(f"dtype {x.dtype}")
    if not is_row_dense(x):
        # A padded row stride is not a kernel gap: the rows do not tile memory,
        # so there is nothing for a row-wise kernel to walk.  ``torch.empty_like``
        # does not preserve such strides either, so the output rows would not
        # line up with the input's even if it did.
        return take_policy("norm-rows-not-dense")
    return True


def use_softmax_kernel(x: torch.Tensor) -> bool:
    """Should this softmax go through the OASR softmax kernel?

    Row-wise over the last dimension, so it has the norm kernels' scope
    (``DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16`` in ``csrc/softmax.cu`` covers
    fp32/fp16/bf16) and the norm kernels' layout requirement: rows that tile
    memory (:func:`is_row_dense`).  A contiguous last dimension alone used to
    pass a padded row stride, which the kernel read at the wrong offsets.

    Its own gate rather than a reuse of :func:`use_norm_kernel` so a softmax
    that falls back is counted as a softmax, not filed under a norm reason.
    """
    if layers_backend() == "torch":
        return False
    if not x.is_cuda:
        return out_of_scope("CPU tensor")
    if x.dtype not in NORM_DTYPES:
        return out_of_scope(f"dtype {x.dtype}")
    if not is_row_dense(x):
        return take_policy("softmax-rows-not-dense")
    return True


def use_masked_softmax_kernel(x: torch.Tensor) -> bool:
    """Should this bias + mask + softmax go through ``oasr.masked_softmax``?

    Only the out-of-scope gate, and no :func:`is_row_dense` walk: the kernel
    requires a *contiguous* input and its launcher says so, and this is on
    Zipformer's per-layer path, which is host-issue-bound (the walk is ~1 us).
    The kernel dispatches fp32 as well (``NORM_DTYPES``).
    """
    if layers_backend() == "torch":
        return False
    if not x.is_cuda:
        return out_of_scope("CPU tensor")
    if x.dtype not in NORM_DTYPES:
        return out_of_scope(f"dtype {x.dtype}")
    return True


def use_bmm_kernel(x: torch.Tensor) -> bool:
    """Should this batched product go through ``oasr.bmm``?

    Only the out-of-scope gate: the general BMM lane takes any N and K, either
    memory layout for B and broadcasting batch axes, so there is no shape to
    refuse; it serves fp16 and bf16 only (fp32 raises in the launcher).
    """
    if layers_backend() == "torch":
        return False
    if not x.is_cuda:
        return out_of_scope("CPU tensor")
    if x.dtype not in SERVED_DTYPES:
        return out_of_scope(f"dtype {x.dtype}")
    return True


def use_conv2d_kernel(
    x: torch.Tensor, in_channels: int, groups: int, kernel_size: tuple[int, int]
) -> bool:
    """Should this Conv2d go through ``oasr.conv2d``?

    :func:`use_conv_kernel`'s scope gate, then the measured cuDNN policy
    (:data:`CONV2D_CUDNN_SMS`).  A pure function of the shape and the device
    (rule 11).
    """
    if not use_conv_kernel(x):
        return False
    if (
        groups == 1
        and in_channels >= CONV2D_CUDNN_MIN_IN_CHANNELS
        and tuple(kernel_size) != (1, 1)
        and _sm_family() in CONV2D_CUDNN_SMS
    ):
        return take_policy("conv2d-cudnn-faster")
    return True


def _sm_family() -> int:
    from oasr.jit.core import _get_target_sm

    return _get_target_sm()


def use_conv_kernel(x: torch.Tensor) -> bool:
    """Should this convolution / activation go through an OASR kernel?

    Deliberately **only** the out-of-scope gate — CPU tensors and dtypes the
    handwritten kernels do not dispatch (``DISPATCH_DLPACK_HALF_DTYPE`` in
    ``csrc/conv.cu`` / ``csrc/conv2d.cu`` / ``csrc/activation.cu`` covers fp16
    and bf16 only).  No alignment rule and no row floor: those belong to the
    launchers, which already raise with a message naming the fix, and adding
    them here would silently reroute calls that work today.

    This exists because ``oasr.layers.conv`` used to have no torch path at all:
    every class called its kernel unconditionally, so a conv-front-end
    architecture could not be built *and run* on CPU, which is what every fp32
    parity oracle in this repo needs.  The waist's contract is that each layer
    owns both paths (see the module docstring); conv was the exception.
    """
    if layers_backend() == "torch":
        return False
    if not x.is_cuda:
        return out_of_scope("CPU tensor")
    if x.dtype not in SERVED_DTYPES:
        return out_of_scope(f"dtype {x.dtype}")
    return True


def use_pooling_kernel(x: torch.Tensor) -> bool:
    """Should pooling run through the OASR kernel?

    The norm kernels' dtype scope, not convolution's: ``csrc/pooling.cu``
    dispatches through ``DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16``, which covers
    fp32 as well as fp16/bf16.  It used to refuse fp32 anyway, which sent to
    torch a call the kernel serves *and* serves faster — measured 1.03x to
    3.05x on this box across the shapes the waist sees.  A dtype the kernel
    handles is not out of scope; excluding it only hid the kernel from the one
    dtype the per-frame detectors work in.

    The direct kernel covers every argument combination accepted by the waist,
    so an in-scope refusal is an error rather than a torch fallback.
    """
    if layers_backend() == "torch":
        return False
    if not x.is_cuda:
        return out_of_scope("CPU tensor")
    if x.dtype not in NORM_DTYPES:
        return out_of_scope(f"dtype {x.dtype}")
    return True


def use_recurrent_kernel(x: torch.Tensor) -> bool:
    """Should an LSTM/RNN run through the fused recurrent kernels?

    The recurrent family covers every positive unidirectional shape in CUDA
    FP16/BF16.  CPU/fp32 remains the formula-level parity path; an in-scope
    refusal is therefore an error, not a silent framework fallback.
    """
    if layers_backend() == "torch":
        return False
    if not x.is_cuda:
        return out_of_scope("CPU tensor")
    if x.dtype not in SERVED_DTYPES:
        return out_of_scope(f"dtype {x.dtype}")
    return True


def use_gated_mlp_kernel(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    *,
    activation: str,
    has_bias: bool = False,
) -> bool:
    """Should a gated MLP fuse gate + up + activation + multiply into one kernel?

    Declining is **never** a kernel gap.  The alternative is the two-GEMM path,
    which is itself fully kernel-backed (``oasr.gemm_activation`` for the gate,
    ``oasr.gemm`` for the up, and one elementwise multiply); what the fusion
    removes is four passes over an ``(M, N)`` intermediate and two launches, not
    a hole in coverage.  So an out-of-band or unsupported shape is a *policy*
    hit under its own reason, and the measurements behind the band live in
    :mod:`oasr.jit.mlp`.
    """
    if layers_backend() == "torch":
        return False
    if not x.is_cuda:
        return out_of_scope("CPU tensor")
    if x.dtype not in SERVED_DTYPES:
        return out_of_scope(f"dtype {x.dtype}")
    from oasr.jit.mlp import get_gated_mlp_mode

    if get_gated_mlp_mode() == "off":
        # The rollback switch, not a judgement about this shape.  Counting it
        # would make an A/B run look like a table of declines.
        return False
    from oasr.functionals.mlp import gated_mlp_available

    if gated_mlp_available(x, w_gate, activation=activation, has_bias=has_bias):
        return True
    return take_policy("gated-mlp-unfused")


def use_fmha_kernel() -> bool:
    """Is the OASR attention kernel selectable at all?"""
    return layers_backend() != "torch"


__all__ = [
    "GEMM_ALIGNMENT",
    "GEMM_DTYPES",
    "GEMM_MIN_ROWS",
    "KERNEL_GAPS",
    "KernelGap",
    "NORM_DTYPES",
    "SERVED_DTYPES",
    "format_gap_report",
    "gap_hits",
    "is_row_dense",
    "layers_backend",
    "layers_backend_override",
    "policy_hits",
    "reset_backend_stats",
    "set_layers_backend",
    "out_of_scope",
    "take_gap",
    "take_policy",
    "use_conv2d_kernel",
    "use_conv_kernel",
    "use_fmha_kernel",
    "use_gated_mlp_kernel",
    "use_gemm_kernel",
    "use_gemm_log_softmax_kernel",
    "use_norm_kernel",
    "use_pooling_kernel",
    "use_softmax_kernel",
    "use_recurrent_kernel",
]
