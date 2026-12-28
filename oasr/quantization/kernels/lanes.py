# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Which kernel serves a quantized GEMM on this GPU.

A lane declares what it can run — :meth:`ScaledMMLane.is_supported` (the
device) and :meth:`ScaledMMLane.can_implement` (the scheme and shape) — the way
vLLM's ``ScaledMMLinearKernel`` s do, and :func:`choose_lane` picks one once per
layer at bind time.  A scheme no lane serves on this device is either a declared
kernel gap (``oasr.layers._backend.KERNEL_GAPS``, counted, then the torch
reference) or a refusal — never a silent reroute (AGENTS.md rule 3).

``OASR_SCALED_MM_BACKEND`` (``auto`` | ``cutlass`` | ``mma_sync`` | ``torch``),
read once on first use, is the A/B switch: naming a backend requires it.
``auto`` considers only the lanes that are a default
(:attr:`ScaledMMLane.in_auto`): the torch lanes are baselines and A/B arms,
reachable by naming ``torch`` and never as a fallback, so a layer the CUTLASS
lanes cannot serve is a declared gap or a refusal at bind -- which is what the
report then says.  ``cutlass`` is every CUTLASS lane, the native CUTLASS 3.x one
first where it runs (sm90, sm100, and fp8 on sm120); ``mma_sync`` only the
CUTLASS 2.x ``mma.sync`` lanes -- the A/B arm that measures what a native lane
buys on Hopper and Blackwell.
"""

from __future__ import annotations

import functools
import os
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, List, Optional, Tuple, Type

import torch
import torch.nn.functional as F

import oasr.functionals.scaled_mm as _smm

# Called through the module, not a name bound at import, so a shape census
# (``oasr.tune.capture``) that patches ``oasr.functionals.scaled_mm`` sees the call.
from oasr import _plugins

if TYPE_CHECKING:  # pragma: no cover
    from ..spec import QuantScheme

_BACKENDS = ("auto", "cutlass", "mma_sync", "torch")


@functools.lru_cache(maxsize=1)
def _backend() -> str:
    """``OASR_SCALED_MM_BACKEND``, read once -- on first use, not at import.

    Every model file imports this package (``oasr.quantization.layout``), so a
    value refused at import would stop a full-precision model from loading; it
    is refused where it would take effect, the first quantized layer's bind.
    """
    value = os.environ.get("OASR_SCALED_MM_BACKEND", "auto").strip().lower()
    if value not in _BACKENDS:
        raise ValueError(f"OASR_SCALED_MM_BACKEND={value!r}; expected one of {_BACKENDS}")
    return value


def w8a8_format(scheme: "QuantScheme") -> Optional[str]:
    """``"int8"`` / ``"fp8"`` for a W8A8 scheme the scaled GEMMs serve, else ``None``.

    Per-channel symmetric 8-bit weights x 8-bit activations of the same type, with
    a per-token dynamic or one static per-tensor activation scale.
    """
    w, a = scheme.weights, scheme.input_activations
    if (
        a is None
        or w.num_bits != 8
        or a.num_bits != 8
        or w.type != a.type
        or w.granularity != "channel"
        or not (w.symmetric and a.symmetric)
    ):
        return None
    if not (
        (a.granularity == "token" and a.dynamic) or (a.granularity == "tensor" and not a.dynamic)
    ):
        return None
    return "int8" if w.type == "int" else "fp8"


def _is_int8_w8a8(scheme: "QuantScheme") -> bool:
    """int8 per-channel W x int8 A: per-token dynamic, or one static per-tensor scale."""
    return w8a8_format(scheme) == "int8"


def _is_fp8_w8a8(scheme: "QuantScheme") -> bool:
    """e4m3 per-channel W x e4m3 A: per-token dynamic, or one static per-tensor scale."""
    return w8a8_format(scheme) == "fp8"


class ScaledMMLane(ABC):
    """One way of running ``act(a_scale ⊗ b_scale · (a @ bᵀ) + bias)``."""

    name: ClassVar[str]
    backend: ClassVar[str]
    #: Whether ``OASR_SCALED_MM_BACKEND=auto`` may pick this lane.  ``False`` for a
    #: baseline / A/B arm, reachable only by naming its backend.
    in_auto: ClassVar[bool] = True
    #: The kernel generation of a CUTLASS lane: ``"native"`` (3.x) or
    #: ``"mma_sync"`` (2.x), which ``OASR_SCALED_MM_BACKEND=mma_sync`` selects.
    kernel: ClassVar[str] = ""

    @classmethod
    @abstractmethod
    def is_supported(cls, sm: int) -> Tuple[bool, str]:
        """Whether this lane runs on an SM family, and why not."""

    @classmethod
    @abstractmethod
    def can_implement(
        cls, scheme: "QuantScheme", n: int, k: int, out_dtype: torch.dtype
    ) -> Tuple[bool, str]:
        """Whether this lane runs *scheme* at ``[*, k] @ [n, k]ᵀ``, and why not."""

    @classmethod
    def is_native(cls, sm: int) -> bool:
        """Whether this lane is the SM's native tensor-core path (for the report)."""
        return True

    @abstractmethod
    def run(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        a_scale: torch.Tensor,
        b_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
        activation: Optional[str],
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """The GEMM: 8-bit ``a`` ``[..., K]``, 8-bit ``b`` ``[N, K]``; returns ``[..., N]``.

        ``a_scale`` holds one scale per row of *a*, or one per-tensor scale.
        """

    def run_quant(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        a_scale: torch.Tensor,
        b_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
        activation: Optional[str],
        out_mul: torch.Tensor,
        round_dtype: torch.dtype,
    ) -> torch.Tensor:
        """The GEMM, its output quantized for a static-scale consumer (``[..., N]``).

        In the operands' format.  ``quantize_static(run(...), out_mul)`` by default
        -- bit-identical to a lane that fuses it.
        """
        from oasr.functionals.quant import quantize_static

        q: torch.Tensor = quantize_static(
            self.run(a, b, a_scale, b_scale, bias, activation, round_dtype),
            out_mul,
            dtype=a.dtype,
        )
        return q


class CutlassSm80Int8Lane(ScaledMMLane):
    """CUTLASS 2.x int8 ``mma.sync`` with the EVT dequant epilogue (``oasr.scaled_mm``)."""

    name = "cutlass_sm80_int8"
    backend = "cutlass"
    kernel = "mma_sync"

    @classmethod
    def is_supported(cls, sm: int) -> Tuple[bool, str]:
        from oasr.jit.scaled_mm import lane_available

        if lane_available(sm):
            return True, ""
        return False, f"no int8 mma.sync lane is built for sm{sm}"

    @classmethod
    def is_native(cls, sm: int) -> bool:
        from oasr.jit.scaled_mm import is_native_lane

        return is_native_lane(sm)

    @classmethod
    def can_implement(
        cls, scheme: "QuantScheme", n: int, k: int, out_dtype: torch.dtype
    ) -> Tuple[bool, str]:
        from oasr.jit.scaled_mm import K_ALIGNMENT, N_ALIGNMENT

        if not _is_int8_w8a8(scheme):
            return False, "serves int8 per-channel W x int8 A (per-token dynamic or static) only"
        if out_dtype not in (torch.float16, torch.bfloat16):
            return False, f"output dtype {out_dtype} (fp16/bf16 only)"
        if k % K_ALIGNMENT or n % N_ALIGNMENT:
            return False, f"N={n} K={k}: needs K % {K_ALIGNMENT} == 0 and N % {N_ALIGNMENT} == 0"
        return True, ""

    # The lane is named, not left to the device default, which on sm90 / sm100 is
    # the native lane.
    def run(self, a, b, a_scale, b_scale, bias, activation, out_dtype):
        return _smm.scaled_mm(
            a, b, a_scale, b_scale, bias, activation, out_dtype=out_dtype, lane=_MMA_LANE["int8"]
        )

    def run_quant(self, a, b, a_scale, b_scale, bias, activation, out_mul, round_dtype):
        # One launch: the epilogue quantizes for the consumer.
        return _smm.scaled_mm_quant(
            a, b, a_scale, b_scale, bias, activation, out_mul, round_dtype, lane=_MMA_LANE["int8"]
        )


_TORCH_ACTIVATION = {
    None: lambda y: y,
    "relu": F.relu,
    "gelu_tanh": lambda y: F.gelu(y, approximate="tanh"),
    "swish": F.silu,
    "silu": F.silu,
    "gelu": F.gelu,
}


class TorchIntMMLane(ScaledMMLane):
    """``torch._int_mm`` (cuBLASLt int8) plus a torch dequant epilogue.

    A baseline and A/B arm, never picked by ``auto``: the epilogue is four extra
    elementwise launches and an int32 round trip through global memory.
    ``_int_mm`` refuses M <= 16, so small M is padded with zero rows.
    """

    name = "torch_int_mm"
    backend = "torch"
    in_auto = False

    @classmethod
    def is_supported(cls, sm: int) -> Tuple[bool, str]:
        return (sm >= 75), ("" if sm >= 75 else f"sm{sm} has no int8 tensor cores")

    @classmethod
    def can_implement(
        cls, scheme: "QuantScheme", n: int, k: int, out_dtype: torch.dtype
    ) -> Tuple[bool, str]:
        if not _is_int8_w8a8(scheme):
            return False, "serves int8 per-channel W x int8 A (per-token dynamic or static) only"
        if k % 8 or n % 8:
            return False, f"N={n} K={k}: torch._int_mm needs both 8-aligned"
        return True, ""

    def run(self, a, b, a_scale, b_scale, bias, activation, out_dtype):
        k = a.shape[-1]
        a2 = a.reshape(-1, k)
        m = a2.shape[0]
        if m <= 16:
            a2 = torch.cat([a2, a2.new_zeros(17 - m, k)])
        acc = torch._int_mm(a2, b.t())[:m]
        y = acc.float() * b_scale.reshape(1, -1) * a_scale.reshape(-1, 1)
        if bias is not None:
            y = y + bias.float()
        y = _TORCH_ACTIVATION[activation](y)
        return y.to(out_dtype).reshape(*a.shape[:-1], b.shape[0])


class CutlassSm89Fp8Lane(ScaledMMLane):
    """CUTLASS 2.x fp8 e4m3 ``mma.sync`` (Ada's, run by sm_120 too) with the same EVT epilogue.

    An fp32 accumulator with one summation order for every tile, so the lane is
    batch-invariant (``oasr/jit/scaled_mm.py``).  Below sm89 there are no fp8
    tensor cores: :meth:`is_supported` says so, and the method refuses the scheme.
    """

    name = "cutlass_sm89_fp8"
    backend = "cutlass"
    kernel = "mma_sync"

    @classmethod
    def is_supported(cls, sm: int) -> Tuple[bool, str]:
        from oasr.jit.scaled_mm import lane_available

        if lane_available(sm, "fp8"):
            return True, ""
        return False, f"no fp8 mma.sync lane is built for sm{sm} (fp8 tensor cores need sm89+)"

    @classmethod
    def is_native(cls, sm: int) -> bool:
        from oasr.jit.scaled_mm import is_native_lane

        return is_native_lane(sm, "fp8")

    @classmethod
    def can_implement(
        cls, scheme: "QuantScheme", n: int, k: int, out_dtype: torch.dtype
    ) -> Tuple[bool, str]:
        from oasr.jit.scaled_mm import K_ALIGNMENT, N_ALIGNMENT

        if not _is_fp8_w8a8(scheme):
            return False, "serves e4m3 per-channel W x e4m3 A (per-token dynamic or static) only"
        if out_dtype not in (torch.float16, torch.bfloat16):
            return False, f"output dtype {out_dtype} (fp16/bf16 only)"
        if k % K_ALIGNMENT or n % N_ALIGNMENT:
            return False, f"N={n} K={k}: needs K % {K_ALIGNMENT} == 0 and N % {N_ALIGNMENT} == 0"
        return True, ""

    def run(self, a, b, a_scale, b_scale, bias, activation, out_dtype):
        return _smm.scaled_mm(
            a, b, a_scale, b_scale, bias, activation, out_dtype=out_dtype, lane=_MMA_LANE["fp8"]
        )

    def run_quant(self, a, b, a_scale, b_scale, bias, activation, out_mul, round_dtype):
        return _smm.scaled_mm_quant(
            a, b, a_scale, b_scale, bias, activation, out_mul, round_dtype, lane=_MMA_LANE["fp8"]
        )


class _CutlassNativeLane(ScaledMMLane):
    """A native CUTLASS 3.x lane (``oasr.jit.scaled_mm``, ``NATIVE_LANE_ID``).

    TMA, a warp-specialized persistent kernel and the architecture's own MMA:
    wgmma with ping-pong / cooperative warpgroups on sm90, tcgen05 with a
    double-buffered tensor-memory accumulator on sm100, ``mma.sync`` under
    ping-pong warpgroups on sm120 -- one tile's epilogue overlaps the next
    tile's mainloop.  The epilogue arithmetic, the launcher signatures and the
    per-format invariant (int8 exact; fp8 one summation order for every tile)
    are the ``mma.sync`` lane's.
    """

    backend = "cutlass"
    kernel = "native"
    sm: ClassVar[int]
    fmt: ClassVar[str]
    #: ``oasr.jit.scaled_mm.NATIVE_LANE_ID[(sm, fmt)]``, spelled out so the
    #: per-call path runs no import (a test pins the two together).
    lane: ClassVar[str]
    #: Why the lane does not run on a device of its own family.
    unavailable: ClassVar[str] = "no native {fmt} kernel runs on this sm{sm}-family device"

    @classmethod
    def is_supported(cls, sm: int) -> Tuple[bool, str]:
        from oasr.jit.scaled_mm import native_lane_available

        if sm != cls.sm:
            return False, f"the native lane of sm{cls.sm}, not sm{sm}"
        if native_lane_available(sm, cls.fmt):
            return True, ""
        return False, cls.unavailable.format(fmt=cls.fmt, sm=sm)

    @classmethod
    def can_implement(
        cls, scheme: "QuantScheme", n: int, k: int, out_dtype: torch.dtype
    ) -> Tuple[bool, str]:
        from oasr.jit.scaled_mm import K_ALIGNMENT, N_ALIGNMENT

        if w8a8_format(scheme) != cls.fmt:
            return False, f"serves {cls.fmt} per-channel W x {cls.fmt} A (per-token or static) only"
        if out_dtype not in (torch.float16, torch.bfloat16):
            return False, f"output dtype {out_dtype} (fp16/bf16 only)"
        if k % K_ALIGNMENT or n % N_ALIGNMENT:
            return False, f"N={n} K={k}: needs K % {K_ALIGNMENT} == 0 and N % {N_ALIGNMENT} == 0"
        return True, ""

    def run(self, a, b, a_scale, b_scale, bias, activation, out_dtype):
        return _smm.scaled_mm(
            a, b, a_scale, b_scale, bias, activation, out_dtype=out_dtype, lane=self.lane
        )

    def run_quant(self, a, b, a_scale, b_scale, bias, activation, out_mul, round_dtype):
        # One launch where N % 16 == 0 (the 8-bit TMA store); the functional
        # computes the bit-identical unfused pair otherwise.
        return _smm.scaled_mm_quant(
            a, b, a_scale, b_scale, bias, activation, out_mul, round_dtype, lane=self.lane
        )


class CutlassSm90Int8Lane(_CutlassNativeLane):
    """Hopper int8: wgmma s8 -> int32 (exact)."""

    name = "cutlass_sm90_int8"
    sm = 90
    fmt = "int8"
    lane = "sm90_int8_wgmma"


class CutlassSm90Fp8Lane(_CutlassNativeLane):
    """Hopper fp8 e4m3: wgmma with the accumulator promoted to fp32 every 128 K."""

    name = "cutlass_sm90_fp8"
    sm = 90
    fmt = "fp8"
    lane = "sm90_fp8_wgmma"


class CutlassSm100Int8Lane(_CutlassNativeLane):
    """Blackwell data-center int8: tcgen05 ``kind::i8`` -> int32 (exact); B200 (10.0) only."""

    name = "cutlass_sm100_int8"
    sm = 100
    fmt = "int8"
    lane = "sm100_int8_umma"
    unavailable = (
        "no native {fmt} kernel runs on this sm{sm}-family device "
        "(tcgen05 int8 needs compute capability 10.0: CUTLASS enables it for sm_100a only)"
    )


class CutlassSm100Fp8Lane(_CutlassNativeLane):
    """Blackwell data-center fp8 e4m3: tcgen05 ``kind::f8f6f4`` -> fp32 tensor memory."""

    name = "cutlass_sm100_fp8"
    sm = 100
    fmt = "fp8"
    lane = "sm100_fp8_umma"


class CutlassSm120Fp8Lane(_CutlassNativeLane):
    """Blackwell GeForce fp8 e4m3: the TMA kernel on a large launch, ``mma.sync`` below it.

    The lane keeps the 2.x fp8 lane as its companion
    (``oasr.jit.scaled_mm._COMPANION_LANE``): both issue one ``mma.sync`` in one
    K order, so they compute the same bits, and each call goes to whichever is
    faster at its shape.  No int8 twin: CUTLASS's sm120 builder is f8f6f4 only.
    """

    name = "cutlass_sm120_fp8"
    sm = 120
    fmt = "fp8"
    lane = "sm120_fp8_tma"


class TorchScaledMMLane(ScaledMMLane):
    """``torch._scaled_mm`` (cuBLASLt fp8) plus a torch dequant epilogue.

    A baseline and A/B arm, never picked by ``auto``.  The GEMM runs with unit per-tensor
    scales and an fp32 output -- the plain fp32 sum of the e4m3 products -- and
    the per-token x per-channel dequant, bias and activation follow in torch.
    cuBLASLt's *rowwise* scaling is not used: on this torch build
    (2.12 / CUDA 13.2, RTX 5090) it accepts an fp16 output and returns values
    ~64 off on unit scales, silently, so a lane built on it would be wrong.
    Not batch-invariant: cuBLASLt picks its algorithm per M.
    """

    name = "torch_scaled_mm"
    backend = "torch"
    in_auto = False

    @classmethod
    def is_supported(cls, sm: int) -> Tuple[bool, str]:
        return (sm >= 89), ("" if sm >= 89 else f"sm{sm} has no fp8 tensor cores")

    @classmethod
    def can_implement(
        cls, scheme: "QuantScheme", n: int, k: int, out_dtype: torch.dtype
    ) -> Tuple[bool, str]:
        if not _is_fp8_w8a8(scheme):
            return False, "serves e4m3 per-channel W x e4m3 A (per-token dynamic or static) only"
        if k % 16 or n % 16:
            return False, f"N={n} K={k}: torch._scaled_mm needs both 16-aligned"
        return True, ""

    def run(self, a, b, a_scale, b_scale, bias, activation, out_dtype):
        k = a.shape[-1]
        a2 = a.reshape(-1, k)
        one = _unit_scale(a.device)
        acc = torch._scaled_mm(a2, b.t(), scale_a=one, scale_b=one, out_dtype=torch.float32)
        y = acc * b_scale.reshape(1, -1) * a_scale.reshape(-1, 1)
        if bias is not None:
            y = y + bias.float()
        y = _TORCH_ACTIVATION[activation](y)
        return y.to(out_dtype).reshape(*a.shape[:-1], b.shape[0])


_UNIT_SCALES: dict = {}


def _unit_scale(device: torch.device) -> torch.Tensor:
    """A cached fp32 scalar ``1.0`` on *device* (one allocation per device, capture-safe)."""
    one = _UNIT_SCALES.get(device)
    if one is None:
        one = _UNIT_SCALES[device] = torch.ones((), dtype=torch.float32, device=device)
    return one


#: The ``mma.sync`` lane ids the 2.x lane classes name: ``oasr.jit.scaled_mm.LANE_ID``,
#: spelled out so the per-call path runs no import (a test pins the two together).
_MMA_LANE = {"int8": "sm80_int8_mma", "fp8": "sm89_fp8_mma"}

#: Priority order: a native lane before the ``mma.sync`` lane it replaces.
_LANES: List[Type[ScaledMMLane]] = [
    CutlassSm90Int8Lane,
    CutlassSm90Fp8Lane,
    CutlassSm100Int8Lane,
    CutlassSm100Fp8Lane,
    CutlassSm120Fp8Lane,
    CutlassSm80Int8Lane,
    CutlassSm89Fp8Lane,
    TorchIntMMLane,
    TorchScaledMMLane,
]


def register_lane(cls: Type[ScaledMMLane], *, first: bool = False) -> Type[ScaledMMLane]:
    """Add a lane (e.g. a native 3.x kernel) to the candidates."""
    if first:
        _LANES.insert(0, cls)
    else:
        _LANES.append(cls)
    return cls


def choose_lane(
    scheme: "QuantScheme", n: int, k: int, out_dtype: torch.dtype, sm: int
) -> Tuple[Optional[ScaledMMLane], str]:
    """``(lane, note)``: the first lane that serves this layer, else ``(None, why)``.

    With ``OASR_SCALED_MM_BACKEND`` naming a backend, only that backend's lanes
    are candidates (``mma_sync``: the CUTLASS 2.x lanes), and the caller must
    refuse rather than fall back; with ``auto``, only the default lanes
    (``in_auto``) -- never a torch A/B arm.
    """
    _plugins.load(_plugins.AXES["quantization"].group)
    backend = _backend()
    reasons = []
    for cls in _LANES:
        if not _selected_by(cls, backend):
            continue
        ok, why = cls.is_supported(sm)
        if ok:
            ok, why = cls.can_implement(scheme, n, k, out_dtype)
        if ok:
            note = "native" if cls.is_native(sm) else f"non-native lane on sm{sm}"
            return cls(), note
        reasons.append(f"{cls.name}: {why}")
    return None, "; ".join(reasons) or f"no lane for backend {backend!r}"


def _selected_by(cls: Type[ScaledMMLane], backend: str) -> bool:
    """Whether ``OASR_SCALED_MM_BACKEND=backend`` makes *cls* a candidate."""
    if backend == "auto":
        return cls.in_auto
    if backend == "mma_sync":
        return cls.backend == "cutlass" and cls.kernel == "mma_sync"
    return cls.backend == backend


def forced_backend() -> Optional[str]:
    """The backend ``OASR_SCALED_MM_BACKEND`` names, or ``None`` for ``auto``."""
    backend = _backend()
    return None if backend == "auto" else backend


class CutlassSm80Int8ConvLane:
    """CUTLASS 2.x int8 implicit-GEMM convolution (``oasr.scaled_conv2d``).

    Not a :class:`ScaledMMLane`: a convolution's operands are an NHWC activation
    and a KRSC filter, not two matrices.  The one convolution lane; torch has no
    int8 convolution, so ``OASR_SCALED_MM_BACKEND=torch`` runs a quantized
    convolution on its reference (the same numerics, in fp64).
    """

    name = "cutlass_sm80_int8_conv"
    backend = "cutlass"

    @classmethod
    def is_supported(cls, sm: int) -> Tuple[bool, str]:
        from oasr.jit.scaled_conv import lane_available

        if lane_available(sm):
            return True, ""
        return False, f"no int8 implicit-GEMM convolution lane is built for sm{sm}"

    @classmethod
    def is_native(cls, sm: int) -> bool:
        from oasr.jit.scaled_conv import is_native_lane

        return is_native_lane(sm)

    def run1d(self, q, weight, scale, bias, activation, padding, stride, dilation, out_dtype):
        from oasr.functionals.scaled_conv import scaled_conv1d

        return scaled_conv1d(
            q, weight, scale, bias, activation, padding, stride, dilation, out_dtype=out_dtype
        )

    def run2d(self, q, weight, scale, bias, activation, padding, stride, dilation, out_dtype):
        from oasr.functionals.scaled_conv import scaled_conv2d

        return scaled_conv2d(
            q, weight, scale, bias, activation, padding, stride, dilation, out_dtype=out_dtype
        )


def choose_conv_lane(sm: int) -> Tuple[Optional[CutlassSm80Int8ConvLane], str]:
    """``(lane, note)`` for a quantized convolution on *sm*, else ``(None, why)``."""
    if _backend() == "torch":
        return None, "reference (OASR_SCALED_MM_BACKEND=torch: torch has no int8 convolution)"
    ok, why = CutlassSm80Int8ConvLane.is_supported(sm)
    if not ok:
        return None, why
    note = "native" if CutlassSm80Int8ConvLane.is_native(sm) else f"non-native lane on sm{sm}"
    return CutlassSm80Int8ConvLane(), note
