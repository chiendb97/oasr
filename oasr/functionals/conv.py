# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Functional API for convolution operations."""

import functools
import logging
from typing import Callable, List, Optional, cast

import torch

import oasr.jit.conv as _jit_conv
from oasr.api_logging import oasr_api
from oasr.jit.errors import VariantUnsupportedError

logger = logging.getLogger("oasr.functionals.conv")


def _padding_pair(padding: int | tuple[int, int]) -> tuple[int, int]:
    """Normalize one axis's padding specification to ``(left, right)``."""
    if isinstance(padding, int):
        pair = (padding, padding)
    elif isinstance(padding, tuple) and len(padding) == 2:
        pair = padding
    else:
        raise TypeError(f"padding must be an int or a (left, right) tuple, got {padding!r}")
    if not all(isinstance(pad, int) and pad >= 0 for pad in pair):
        raise ValueError(f"padding entries must be non-negative integers, got {padding!r}")
    return pair


def _grouped_only_operands(
    pad_h: int | tuple[int, int],
    pad_w: int | tuple[int, int],
    lengths: Optional[torch.Tensor],
    groups: int,
) -> tuple[int, int, tuple[int, int], Optional[torch.Tensor]]:
    """``(leading pad_h, leading pad_w, trailing pads, int32 lengths)`` of a Conv2D call.

    The dense backends take one pad per axis and whole images; only the grouped
    kernels take a trailing pad of its own and per-image heights.
    """
    (top, bottom), (left, right) = _padding_pair(pad_h), _padding_pair(pad_w)
    if groups == 1 and (lengths is not None or (top, left) != (bottom, right)):
        raise ValueError(
            "a dense conv2d (groups=1) takes symmetric padding and no lengths, got "
            f"pad_h={pad_h}, pad_w={pad_w}" + ("" if lengths is None else " and lengths")
        )
    if lengths is not None and lengths.dtype != torch.int32:
        lengths = lengths.to(torch.int32)
    return top, left, (bottom, right), lengths


@functools.cache
def _get_conv_module():
    from oasr.jit.conv import gen_conv_module

    return gen_conv_module().build_and_load()


@functools.cache
def _get_conv2d_module():
    """The dense Conv2D variants: the pinned module, else the portable one under their names.

    Only where the pinned module cannot be had (:mod:`oasr.jit.fallback`).  The
    portable module has the two Conv2D launchers and no ``conv1d_*`` one, so a
    Conv1d routed through this kernel is refused by name there.
    """
    from oasr.jit import fallback
    from oasr.jit.conv import gen_conv2d_module

    return fallback.load_module(
        "conv2d",
        gen_conv2d_module(),
        adapt=lambda module: fallback.PortableVariants(
            module,
            {"conv2d_": "conv2d"},
            refused={"conv1d_": "the Conv1d launchers of this kernel have no portable build"},
        ),
    )


@functools.cache
def _get_cudnn_conv2d_module():
    from oasr.jit.conv import gen_cudnn_conv2d_module

    return gen_cudnn_conv2d_module().build_and_load()


@functools.cache
def _get_grouped_conv2d_module():
    from oasr.jit import fallback
    from oasr.jit.conv import gen_grouped_conv2d_module

    # The portable Conv2D module carries these two launchers as well.
    return fallback.load_module("grouped_conv2d", gen_grouped_conv2d_module())


def _is_pointwise_conv2d(
    input: torch.Tensor,
    filter: torch.Tensor,
    pad_h: int,
    pad_w: int,
    stride_h: int,
    stride_w: int,
    dilation_h: int,
    dilation_w: int,
    groups: int,
) -> bool:
    """Whether NHWC Conv2D is exactly a dense GEMM over its channel axis."""
    return (
        groups == 1
        and filter.shape[1:3] == (1, 1)
        and pad_h == 0
        and pad_w == 0
        and stride_h == 1
        and stride_w == 1
        and dilation_h == 1
        and dilation_w == 1
        and input.shape[-1] % 8 == 0
        and filter.shape[0] % 8 == 0
    )


@functools.cache
def _conv2d_fn(out_channels: int):
    """The un-tuned CUTLASS Conv2D launcher for a layer with ``out_channels`` outputs."""
    cfg = _jit_conv.select_default_conv2d_config(out_channels, _target_sm())
    return getattr(_get_conv2d_module(), _jit_conv.conv2d_func_name(cfg))


@functools.cache
def _conv2d_activation_fn(out_channels: int):
    """:func:`_conv2d_fn`'s fused-activation twin (same tile, same selection)."""
    cfg = _jit_conv.select_default_conv2d_config(out_channels, _target_sm())
    return getattr(_get_conv2d_module(), _jit_conv.conv2d_activation_func_name(cfg))


def _default_conv1d_fn():
    from oasr.jit.conv import CONV2D_DEFAULT, conv1d_func_name

    return getattr(_get_conv2d_module(), conv1d_func_name(CONV2D_DEFAULT))


def _default_conv1d_activation_fn():
    from oasr.jit.conv import CONV2D_DEFAULT, conv1d_activation_func_name

    return getattr(_get_conv2d_module(), conv1d_activation_func_name(CONV2D_DEFAULT))


@functools.cache
def _target_sm() -> int:
    from oasr.jit.core import _get_target_sm

    return _get_target_sm()


@functools.cache
def _conv1d_fn(compile_name: str):
    return getattr(_get_conv2d_module(), f"conv1d_{compile_name}")


@functools.cache
def _conv1d_activation_fn(compile_name: str):
    return getattr(_get_conv2d_module(), f"conv1d_{compile_name}_activation")


_CONV1D_WARNED: set = set()


def _warn_conv1d_once(op: str, name: str, filter: torch.Tensor, what: str) -> None:
    key = (op, name, int(filter.shape[0]), int(filter.shape[1]), what)
    if key not in _CONV1D_WARNED:
        _CONV1D_WARNED.add(key)
        logger.warning(
            "%s: tile %s %s (K=%d, kernel=%d); using the fixed default tile",
            op,
            name,
            what,
            int(filter.shape[0]),
            int(filter.shape[1]),
        )


def _conv1d_tile(op: str, name: str, resolve: Callable, filter: torch.Tensor):
    """The compiled launcher for tile *name*, or ``None`` (warned once) when the
    module was not built with it -- a rule naming a tile the module lacks."""
    try:
        return resolve(name)
    except AttributeError:
        _warn_conv1d_once(op, name, filter, "is not compiled")
        return None


def _dispatch_conv1d(
    out: torch.Tensor,
    input: torch.Tensor,
    filter: torch.Tensor,
    bias: Optional[torch.Tensor],
    padding: int,
    stride: int,
    dilation: int,
) -> None:
    """Run the measured shape-specific tile, retaining a safe fixed fallback.

    The fallback is for a tile that cannot serve the shape: one the module was
    not compiled with, or one whose ``can_implement`` refuses the problem
    (``VariantUnsupportedError``, raised before anything launches).  Every other
    failure propagates; catching it relaunched the default over a CUDA error.
    """
    choice = _jit_conv.select_default_conv1d_config(
        input.shape[0],
        input.shape[1],
        input.shape[2],
        filter.shape[0],
        filter.shape[1],
        padding,
        stride,
        dilation,
        input.dtype,
        _target_sm(),
    )
    fn = _conv1d_tile("conv1d", choice.compile_name, _conv1d_fn, filter)
    if fn is not None:
        try:
            fn(out, input, filter, bias, padding, stride, dilation)
            return
        except VariantUnsupportedError:
            _warn_conv1d_once("conv1d", choice.compile_name, filter, "refuses this shape")
    _default_conv1d_fn()(out, input, filter, bias, padding, stride, dilation)


def _dispatch_conv1d_activation(
    out: torch.Tensor,
    input: torch.Tensor,
    filter: torch.Tensor,
    bias: Optional[torch.Tensor],
    activation_type: int,
    padding: int,
    stride: int,
    dilation: int,
) -> None:
    """Run a measured fused-activation tile, retaining a safe fixed fallback
    (the same one as :func:`_dispatch_conv1d`)."""
    choice = _jit_conv.select_default_conv1d_activation_config(
        input.shape[0],
        input.shape[1],
        input.shape[2],
        filter.shape[0],
        filter.shape[1],
        padding,
        stride,
        dilation,
        input.dtype,
        _target_sm(),
    )
    op = "conv1d_activation"
    fn = _conv1d_tile(op, choice.compile_name, _conv1d_activation_fn, filter)
    if fn is not None:
        try:
            fn(out, input, filter, bias, activation_type, padding, stride, dilation)
            return
        except VariantUnsupportedError:
            _warn_conv1d_once(op, choice.compile_name, filter, "refuses this shape")
    _default_conv1d_activation_fn()(
        out, input, filter, bias, activation_type, padding, stride, dilation
    )


# IC threshold below which cuDNN is used instead of CUTLASS.
# CUTLASS implicit GEMM uses scalar alignment (=1) for all IC values, but
# cuDNN can pick better algorithms for small input-channel counts.
_CUDNN_IC_THRESHOLD = 8

#: SM families on which a dense convolution with at most
#: ``_SMALL_CHANNEL_MAX_TAPS`` input taps (``IC * R * S``) takes the in-tree
#: direct kernels instead of cuDNN: a one-channel 3x3 window -- the stem every
#: in-tree subsampling front end opens with -- up to
#: ``_SMALL_CHANNEL_3X3_MAX_K`` output channels (``smallChannelConv2d3x3Kernel``),
#: any other window up to ``_SMALL_CHANNEL_MAX_K`` (``smallChannelConv2dKernel``).
#: Data, not a rule, measured on H100 in fp16: the 3x3 kernel ran U2++'s
#: 1 -> 256 stem in 0.29-0.47x of cuDNN's time at every shape from one row of
#: 2.6 s to 64 rows of 16 s, Nemotron's 1 -> 256 in 0.31x and Zipformer's 1 -> 8
#: in 0.22x.  The general schedule lost to cuDNN on the wide stems (+11 % at
#: batch 16), hence its narrower bound; 3x3 widths past 256 were not measured.
#: Measured on sm_90 only; another family joins when it has been measured there.
_SMALL_CHANNEL_SMS = frozenset({90})
_SMALL_CHANNEL_MAX_TAPS = 9  # SmallChannelConv2d::kMaxTaps
_SMALL_CHANNEL_MAX_K = 8
_SMALL_CHANNEL_3X3_MAX_K = 256
_SMALL_CHANNEL_VEC = 8  # SmallChannelConv2d::kVec


def _small_channel_eligible(
    input: torch.Tensor, filter: torch.Tensor, out: torch.Tensor, groups: int = 1
) -> bool:
    """Does ``smallChannelConv2dKernel`` serve this convolution, and is it chosen here?

    The launcher's own ``smallChannelConv2dServes`` plus the measured-SM gate and
    the grouped launcher's contiguity checks.  Anything else keeps cuDNN.
    """
    K, R, S, IC = filter.shape
    max_k = _SMALL_CHANNEL_3X3_MAX_K if (IC, R, S) == (1, 3, 3) else _SMALL_CHANNEL_MAX_K
    return (
        groups == 1
        and _target_sm() in _SMALL_CHANNEL_SMS
        and input.dtype in (torch.float16, torch.bfloat16)
        and IC * R * S <= _SMALL_CHANNEL_MAX_TAPS
        and K % _SMALL_CHANNEL_VEC == 0
        and K <= max_k
        and out.data_ptr() % 16 == 0
        and input.is_contiguous()
        and out.is_contiguous()
        and filter.is_contiguous()
        and 0 < out.numel() // K <= 2**31 - 1
    )


#: The most one launch may address in any one tensor.  CUTLASS's implicit-GEMM
#: convolutions (Conv2D, and Conv1D as a height-one Conv2D) use 32-bit **byte**
#: offsets, and past them refuse the problem; the in-tree grouped and depthwise
#: kernels used 32-bit *element* offsets and wrapped instead -- an illegal
#: address, or a silently wrong tail of the batch.  2 GiB is the tighter of the
#: two.  Splitting the batch dimension is exact because convolution rows are
#: independent, so every entry point below runs an oversized batch as several
#: launches over slices of the same tensors (:func:`_row_slices`).
_MAX_LAUNCH_TENSOR_BYTES = 2**31 - 1


def _row_slices(op: str, *tensors: Optional[torch.Tensor]) -> Optional[List[slice]]:
    """Leading-dimension slices each small enough for one launch, or ``None`` if one fits.

    Every tensor shares the leading (batch) dimension; ``None`` entries are
    skipped.  ``stride(0)`` rather than a shape product, so a non-contiguous
    batch dimension is measured as it is actually addressed.  A single row too
    large to address raises: no split along the batch can help it, and
    launching it anyway either fails opaquely or writes out of bounds.
    """
    present = [t for t in tensors if t is not None]
    rows = int(present[0].shape[0])
    per_row = max(t.stride(0) * t.element_size() for t in present)
    if per_row <= 0 or rows * per_row <= _MAX_LAUNCH_TENSOR_BYTES:
        return None
    if per_row > _MAX_LAUNCH_TENSOR_BYTES:
        shapes = ", ".join(str(tuple(t.shape)) for t in present)
        raise ValueError(
            f"{op}: one batch row spans {per_row / 2**30:.2f} GiB, more than a single "
            f"convolution launch can address (2 GiB per tensor); tensors {shapes}. "
            "Shorten the input along time (long-form windowing) rather than the batch."
        )
    step = _MAX_LAUNCH_TENSOR_BYTES // per_row
    return [slice(start, min(start + step, rows)) for start in range(0, rows, step)]


def _conv1d_output_length(
    seq_len: int, kernel_size: int, padding: int, stride: int, dilation: int
) -> int:
    if padding < 0:
        raise ValueError(f"padding must be non-negative, got {padding}")
    if stride <= 0 or dilation <= 0:
        raise ValueError(f"stride and dilation must be positive, got {stride=} {dilation=}")
    out_len = (seq_len + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    if out_len <= 0:
        raise ValueError(
            f"Conv1D output length must be positive, got {out_len} from "
            f"T={seq_len}, kernel={kernel_size}, padding={padding}, "
            f"stride={stride}, dilation={dilation}"
        )
    return out_len


@oasr_api
def conv1d(
    input: torch.Tensor,
    filter: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    padding: int = 0,
    stride: int = 1,
    dilation: int = 1,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dense cross-channel 1D convolution in packed BTC layout.

    The CUTLASS path specializes the NHWC implicit-GEMM convolution to a
    height-one problem, so neither the activation nor the KSC filter is
    transposed or materialized.  cuDNN remains an autotuning candidate and
    serves channel counts that do not meet CUTLASS's alignment requirement.

    Args:
        input: Input ``[batch, seq_len, in_channels]``.
        filter: Filter ``[out_channels, kernel_size, in_channels]`` (KSC).
        bias: Optional bias ``[out_channels]``.
        padding: Symmetric temporal padding.
        stride: Temporal stride.
        dilation: Temporal dilation.
        out: Optional pre-allocated ``[batch, out_len, out_channels]`` tensor.
    """
    if input.ndim != 3 or filter.ndim != 3:
        raise ValueError(
            f"conv1d expects 3D BTC input and KSC filter, got {input.ndim}D and {filter.ndim}D"
        )
    batch, seq_len, in_channels = input.shape
    out_channels, kernel_size, filter_channels = filter.shape
    if filter_channels != in_channels:
        raise ValueError(
            f"conv1d channel mismatch: input has {in_channels}, filter has {filter_channels}"
        )
    out_len = _conv1d_output_length(seq_len, kernel_size, padding, stride, dilation)
    if out is None:
        out = torch.empty(batch, out_len, out_channels, device=input.device, dtype=input.dtype)

    slices = _row_slices("conv1d", input, out)  # a height-one Conv2D: same limit
    if slices is not None:
        for rows in slices:
            conv1d(input[rows], filter, bias, padding, stride, dilation, out=out[rows])
        return out

    from oasr.tune import is_tuning_enabled

    if is_tuning_enabled() and in_channels % 8 == 0 and out_channels % 8 == 0:
        from oasr.tune import get_tuner
        from oasr.tune.autotuner import OpKey

        get_tuner().dispatch(
            op_key=OpKey("conv", "conv1d"),
            shape_sig=(
                batch,
                seq_len,
                in_channels,
                out_channels,
                kernel_size,
                padding,
                stride,
                dilation,
            ),
            dtype=input.dtype,
            device=input.device,
            runner_args=(out, input, filter, bias, padding, stride, dilation),
        )
    elif in_channels % 8 or out_channels % 8:
        _get_cudnn_conv2d_module().cudnn_conv1d(out, input, filter, bias, padding, stride, dilation)
    else:
        _dispatch_conv1d(out, input, filter, bias, padding, stride, dilation)
    return out


@oasr_api
def conv1d_activation(
    input: torch.Tensor,
    filter: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation_type: int = 2,
    padding: int = 0,
    stride: int = 1,
    dilation: int = 1,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dense BTC Conv1D with a fused ReLU, GELU-tanh, or SiLU epilogue."""
    if input.ndim != 3 or filter.ndim != 3:
        raise ValueError(
            "conv1d_activation expects 3D BTC input and KSC filter, "
            f"got {input.ndim}D and {filter.ndim}D"
        )
    batch, seq_len, in_channels = input.shape
    out_channels, kernel_size, filter_channels = filter.shape
    if filter_channels != in_channels:
        raise ValueError(
            "conv1d_activation channel mismatch: "
            f"input has {in_channels}, filter has {filter_channels}"
        )
    out_len = _conv1d_output_length(seq_len, kernel_size, padding, stride, dilation)
    if out is None:
        out = torch.empty(batch, out_len, out_channels, device=input.device, dtype=input.dtype)

    slices = _row_slices("conv1d_activation", input, out)
    if slices is not None:
        for rows in slices:
            conv1d_activation(
                input[rows],
                filter,
                bias,
                activation_type,
                padding,
                stride,
                dilation,
                out=out[rows],
            )
        return out

    from oasr.tune import is_tuning_enabled

    if is_tuning_enabled() and in_channels % 8 == 0 and out_channels % 8 == 0:
        from oasr.tune import get_tuner
        from oasr.tune.autotuner import OpKey

        get_tuner().dispatch(
            op_key=OpKey("conv", "conv1d_activation"),
            shape_sig=(
                batch,
                seq_len,
                in_channels,
                out_channels,
                kernel_size,
                padding,
                stride,
                dilation,
            ),
            dtype=input.dtype,
            device=input.device,
            runner_args=(
                out,
                input,
                filter,
                bias,
                activation_type,
                padding,
                stride,
                dilation,
            ),
        )
    elif in_channels % 8 or out_channels % 8:
        _get_cudnn_conv2d_module().cudnn_conv1d_activation(
            out, input, filter, bias, activation_type, padding, stride, dilation
        )
    else:
        _dispatch_conv1d_activation(
            out, input, filter, bias, activation_type, padding, stride, dilation
        )
    return out


@oasr_api
def depthwise_conv1d(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    padding: int | tuple[int, int] = 0,
    out: Optional[torch.Tensor] = None,
    *,
    mask: Optional[torch.Tensor] = None,
    add_input: bool = False,
) -> torch.Tensor:
    """Depthwise separable 1D convolution with optional fused FSMN masking.

    Args:
        input: Input [batch, seq_len, channels].
        weight: Weight ``[kernel_size, channels]`` or ``[kernel_size, 1, channels]``.
        bias: Optional bias [channels].
        padding: Symmetric padding size or ``(left, right)`` asymmetric padding.
        out: Optional pre-allocated output tensor.
        mask: Optional ``[batch, seq_len, 1]`` bool or input-dtype mask.  The
            kernel applies it before convolution and to the output.
        add_input: Add the (masked, when supplied) input before applying the
            output mask.  This is Paraformer's FSMN residual contract.

    Returns:
        Output ``[batch, out_len, channels]`` where
        ``out_len = seq_len + left + right - kernel_size + 1``.
    """
    padding_left, padding_right = _padding_pair(padding)
    if out is None:
        kernel_size = weight.shape[0]
        out_len = input.shape[1] + padding_left + padding_right - kernel_size + 1
        if out_len <= 0:
            raise ValueError(f"depthwise_conv1d has invalid output length {out_len}")
        out = torch.empty(
            input.shape[0],
            out_len,
            input.shape[2],
            device=input.device,
            dtype=input.dtype,
        )
    slices = _row_slices("depthwise_conv1d", input, out, mask)
    if slices is not None:
        for rows in slices:
            depthwise_conv1d(
                input[rows],
                weight,
                bias,
                (padding_left, padding_right),
                out=out[rows],
                mask=None if mask is None else mask[rows],
                add_input=add_input,
            )
        return out
    _get_conv_module().depthwise_conv1d(
        out,
        input,
        weight,
        bias,
        padding_left,
        padding_right,
        mask,
        add_input,
    )
    return out


@oasr_api
def depthwise_conv1d_varlen(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    padding: int | tuple[int, int] = 0,
    out: Optional[torch.Tensor] = None,
    *,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    fill: Optional[torch.Tensor] = None,
    seq_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Depthwise 1D convolution over sequence-packed segments, each convolved alone.

    Args:
        input: ``[total, channels]``, the segments back to back.
        weight: Weight ``[kernel_size, channels]`` or ``[kernel_size, 1, channels]``.
        bias: Optional bias ``[channels]``.
        padding: ``(left, right)`` taps, or one int for both.  They must sum to
            ``kernel_size - 1``: the convolution is length-preserving, which is
            what lets the output keep the input's packing.
        out: Optional pre-allocated ``[total, channels]`` output.
        cu_seqlens: ``(segments + 1,)`` int32 boundaries: segment ``s`` is rows
            ``[cu_seqlens[s], cu_seqlens[s + 1])``.  Rows outside every segment
            are not written.
        max_seqlen: Host-side bound on the longest segment; positions past it
            are not written.  Unused with ``seq_ids``.
        fill: Optional ``[channels]`` value that a tap before a segment's first
            row reads (zero when ``None``); a tap past its last row reads zero.
        seq_ids: Optional ``[total]`` int32 segment of each row.  The launch is
            then one block per row instead of one per segment and position up
            to ``max_seqlen``, so its only extent is the row count -- what a
            CUDA graph captured at a row capacity needs, with no idle block per
            empty segment slot.  A row whose id names no segment, or one it
            does not lie in, is written as zero.  The values are the same either way.

    Returns:
        Output ``[total, channels]``.  Per segment it is, bit for bit,
        :func:`depthwise_conv1d` over the segment alone with ``left`` rows of
        ``fill`` prepended and ``padding=(0, right)``.
    """
    padding_left, padding_right = _padding_pair(padding)
    if out is None:
        out = torch.empty(input.shape, device=input.device, dtype=input.dtype)
    _get_conv_module().depthwise_conv1d_varlen(
        out,
        input,
        weight,
        bias,
        fill,
        cu_seqlens,
        seq_ids,
        int(max_seqlen),
        padding_left,
        padding_right,
    )
    return out


@oasr_api
def conv2d(
    input: torch.Tensor,
    filter: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    pad_h: int | tuple[int, int] = 0,
    pad_w: int | tuple[int, int] = 0,
    stride_h: int = 1,
    stride_w: int = 1,
    dilation_h: int = 1,
    dilation_w: int = 1,
    out: Optional[torch.Tensor] = None,
    groups: int = 1,
    lengths: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """2D convolution (NHWC layout).

    Uses cuDNN when IC < 8 (better algorithm selection for small channel counts),
    CUTLASS Implicit GEMM otherwise.

    When autotuning is enabled (``oasr.tune.autotune``), the autotuner selects
    the fastest backend by profiling.

    Args:
        input: Input [N, H, W, IC].
        filter: Filter [K, R, S, IC / groups].
        bias: Optional per-channel bias [K].
        pad_h, pad_w: Padding of each axis: symmetric, or ``(before, after)``
            when ``groups > 1``.
        stride_h, stride_w: Convolution stride.
        dilation_h, dilation_w: Dilation.
        out: Optional pre-allocated output tensor.
        groups: Number of channel groups. ``groups == IC == K`` is depthwise.
        lengths: Optional ``[N]`` valid heights, ``groups > 1`` only: rows of
            ``input[n]`` at or past ``lengths[n]`` read as zero.

    Returns:
        Output [N, P, Q, K].
    """
    pad_h, pad_w, trailing, lengths = _grouped_only_operands(pad_h, pad_w, lengths, groups)
    IC = input.shape[3]
    K = filter.shape[0]
    if groups <= 0 or IC % groups or K % groups:
        raise ValueError(f"groups={groups} must divide input channels={IC} and output channels={K}")
    if filter.shape[3] != IC // groups:
        raise ValueError(
            "conv2d filter must have shape [K,R,S,IC/groups], got trailing "
            f"dimension {filter.shape[3]} for IC/groups={IC // groups}"
        )
    if out is None:
        N = input.shape[0]
        H, W = input.shape[1], input.shape[2]
        K, R, S = filter.shape[0], filter.shape[1], filter.shape[2]
        P = (H + pad_h + trailing[0] - dilation_h * (R - 1) - 1) // stride_h + 1
        Q = (W + pad_w + trailing[1] - dilation_w * (S - 1) - 1) // stride_w + 1
        out = torch.empty(N, P, Q, K, device=input.device, dtype=input.dtype)

    if _is_pointwise_conv2d(
        input,
        filter,
        pad_h,
        pad_w,
        stride_h,
        stride_w,
        dilation_h,
        dilation_w,
        groups,
    ):
        from oasr.functionals.gemm import _dispatch_gemm, gemm
        from oasr.tune import is_tuning_enabled

        if is_tuning_enabled():
            return cast(torch.Tensor, gemm(input, filter.reshape(K, IC), bias, out=out))
        _dispatch_gemm(out, input, filter.reshape(K, IC), bias, K, IC, input.numel() // IC)
        return out

    # As in conv2d_activation: a batch too wide for one launch runs as several.
    slices = _row_slices("conv2d", input, out)
    if slices is not None:
        for rows in slices:
            conv2d(
                input[rows],
                filter,
                bias,
                pad_h=(pad_h, trailing[0]),
                pad_w=(pad_w, trailing[1]),
                stride_h=stride_h,
                stride_w=stride_w,
                dilation_h=dilation_h,
                dilation_w=dilation_w,
                out=out[rows],
                groups=groups,
                lengths=None if lengths is None else lengths[rows],
            )
        return out

    if groups != 1:
        _get_grouped_conv2d_module().grouped_conv2d(
            out,
            input,
            filter,
            bias,
            pad_h,
            pad_w,
            stride_h,
            stride_w,
            dilation_h,
            dilation_w,
            groups,
            *trailing,
            lengths,
        )
        return out

    from oasr.tune import is_tuning_enabled

    if is_tuning_enabled():
        from oasr.tune import get_tuner
        from oasr.tune.autotuner import OpKey

        N, H, W, _IC = input.shape
        K, R, S, _ = filter.shape
        get_tuner().dispatch(
            op_key=OpKey("conv", "conv2d"),
            shape_sig=(
                N,
                H,
                W,
                _IC,
                K,
                R,
                S,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
                dilation_h,
                dilation_w,
            ),
            dtype=input.dtype,
            device=input.device,
            runner_args=(
                out,
                input,
                filter,
                bias,
                pad_h,
                pad_w,
                stride_h,
                stride_w,
                dilation_h,
                dilation_w,
            ),
        )
        return out

    if IC < _CUDNN_IC_THRESHOLD and _small_channel_eligible(input, filter, out):
        _get_grouped_conv2d_module().grouped_conv2d(
            out,
            input,
            filter,
            bias,
            pad_h,
            pad_w,
            stride_h,
            stride_w,
            dilation_h,
            dilation_w,
            1,
            *trailing,
            None,
        )
    elif IC < _CUDNN_IC_THRESHOLD:
        _get_cudnn_conv2d_module().cudnn_conv2d(
            out, input, filter, bias, pad_h, pad_w, stride_h, stride_w, dilation_h, dilation_w
        )
    else:
        _conv2d_fn(K)(
            out, input, filter, bias, pad_h, pad_w, stride_h, stride_w, dilation_h, dilation_w
        )
    return out


@oasr_api
def depthwise_conv1d_silu(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    padding: int | tuple[int, int] = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused depthwise 1D convolution + SiLU with symmetric or asymmetric padding."""
    padding_left, padding_right = _padding_pair(padding)
    if out is None:
        kernel_size = weight.shape[0]
        out_len = input.shape[1] + padding_left + padding_right - kernel_size + 1
        if out_len <= 0:
            raise ValueError(f"depthwise_conv1d_silu has invalid output length {out_len}")
        out = torch.empty(
            input.shape[0],
            out_len,
            input.shape[2],
            device=input.device,
            dtype=input.dtype,
        )
    slices = _row_slices("depthwise_conv1d_silu", input, out)
    if slices is not None:
        for rows in slices:
            depthwise_conv1d_silu(
                input[rows], weight, bias, (padding_left, padding_right), out=out[rows]
            )
        return out
    _get_conv_module().depthwise_conv1d_silu(out, input, weight, bias, padding_left, padding_right)
    return out


@oasr_api
def causal_conv1d(
    input: torch.Tensor,
    state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Causal 1D convolution with state management (streaming).

    Args:
        input: The chunk, ``[B, L, C]``. A non-contiguous one is materialized once.
        state: The previous ``K - 1`` positions, ``[B, K - 1, C]``, contiguous.
            Updated in place to the last ``K - 1`` positions of ``[state | input]``.
        weight: Depthwise weight ``[C, 1, K]``.
        bias: Optional ``[C]``.
        out: Optional contiguous ``[B, L, C]`` output; must not share memory
            with ``input`` or ``state``.

    Returns:
        The convolution of ``[state | input]``, one output per input position.
    """
    input = input.contiguous()
    if out is None:
        out = torch.empty_like(input)
    _get_conv_module().causal_conv1d(out, input, state, weight, bias)
    return out


@oasr_api
def conv2d_activation(
    input: torch.Tensor,
    filter: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation_type: int = 2,
    pad_h: int | tuple[int, int] = 0,
    pad_w: int | tuple[int, int] = 0,
    stride_h: int = 1,
    stride_w: int = 1,
    dilation_h: int = 1,
    dilation_w: int = 1,
    out: Optional[torch.Tensor] = None,
    groups: int = 1,
    lengths: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """2D convolution with fused activation (NHWC layout).

    Uses cuDNN when IC < 8, CUTLASS Implicit GEMM otherwise.
    When autotuning is enabled, the autotuner selects the fastest backend.
    The other arguments are :func:`conv2d`'s.
    """
    pad_h, pad_w, trailing, lengths = _grouped_only_operands(pad_h, pad_w, lengths, groups)
    IC = input.shape[3]
    K = filter.shape[0]
    if groups <= 0 or IC % groups or K % groups:
        raise ValueError(f"groups={groups} must divide input channels={IC} and output channels={K}")
    if filter.shape[3] != IC // groups:
        raise ValueError(
            "conv2d_activation filter must have shape [K,R,S,IC/groups], got trailing "
            f"dimension {filter.shape[3]} for IC/groups={IC // groups}"
        )
    if out is None:
        N = input.shape[0]
        H, W = input.shape[1], input.shape[2]
        K, R, S = filter.shape[0], filter.shape[1], filter.shape[2]
        P = (H + pad_h + trailing[0] - dilation_h * (R - 1) - 1) // stride_h + 1
        Q = (W + pad_w + trailing[1] - dilation_w * (S - 1) - 1) // stride_w + 1
        out = torch.empty(N, P, Q, K, device=input.device, dtype=input.dtype)

    if _is_pointwise_conv2d(
        input,
        filter,
        pad_h,
        pad_w,
        stride_h,
        stride_w,
        dilation_h,
        dilation_w,
        groups,
    ):
        from oasr.functionals.gemm import _dispatch_gemm_activation, gemm_activation
        from oasr.tune import is_tuning_enabled

        if is_tuning_enabled():
            return cast(
                torch.Tensor,
                gemm_activation(
                    input,
                    filter.reshape(K, IC),
                    bias,
                    activation_type=activation_type,
                    out=out,
                ),
            )
        _dispatch_gemm_activation(
            out,
            input,
            filter.reshape(K, IC),
            bias,
            activation_type,
            K,
            IC,
            input.numel() // IC,
        )
        return out

    # A batch too wide for one launch runs as several over slices of the same
    # tensors.  Checked before the tuner so a tuning run measures the shape that
    # will actually be launched.
    slices = _row_slices("conv2d_activation", input, out)
    if slices is not None:
        for rows in slices:
            conv2d_activation(
                input[rows],
                filter,
                bias,
                activation_type=activation_type,
                pad_h=(pad_h, trailing[0]),
                pad_w=(pad_w, trailing[1]),
                stride_h=stride_h,
                stride_w=stride_w,
                dilation_h=dilation_h,
                dilation_w=dilation_w,
                out=out[rows],
                groups=groups,
                lengths=None if lengths is None else lengths[rows],
            )
        return out

    if groups != 1:
        _get_grouped_conv2d_module().grouped_conv2d_activation(
            out,
            input,
            filter,
            bias,
            activation_type,
            pad_h,
            pad_w,
            stride_h,
            stride_w,
            dilation_h,
            dilation_w,
            groups,
            *trailing,
            lengths,
        )
        return out

    from oasr.tune import is_tuning_enabled

    if is_tuning_enabled():
        from oasr.tune import get_tuner
        from oasr.tune.autotuner import OpKey

        N, H, W, _IC = input.shape
        K, R, S, _ = filter.shape
        get_tuner().dispatch(
            op_key=OpKey("conv", "conv2d_activation"),
            shape_sig=(
                N,
                H,
                W,
                _IC,
                K,
                R,
                S,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
                dilation_h,
                dilation_w,
            ),
            dtype=input.dtype,
            device=input.device,
            runner_args=(
                out,
                input,
                filter,
                bias,
                activation_type,
                pad_h,
                pad_w,
                stride_h,
                stride_w,
                dilation_h,
                dilation_w,
            ),
        )
        return out

    if IC < _CUDNN_IC_THRESHOLD and _small_channel_eligible(input, filter, out):
        _get_grouped_conv2d_module().grouped_conv2d_activation(
            out,
            input,
            filter,
            bias,
            activation_type,
            pad_h,
            pad_w,
            stride_h,
            stride_w,
            dilation_h,
            dilation_w,
            1,
            *trailing,
            None,
        )
    elif IC < _CUDNN_IC_THRESHOLD:
        _get_cudnn_conv2d_module().cudnn_conv2d_activation(
            out,
            input,
            filter,
            bias,
            activation_type,
            pad_h,
            pad_w,
            stride_h,
            stride_w,
            dilation_h,
            dilation_w,
        )
    else:
        _conv2d_activation_fn(K)(
            out,
            input,
            filter,
            bias,
            activation_type,
            pad_h,
            pad_w,
            stride_h,
            stride_w,
            dilation_h,
            dilation_w,
        )
    return out
