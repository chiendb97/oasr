# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Convolution kernel wrappers (PyTorch-style interface).

These classes live under ``oasr.layers`` to mirror structures like
`vllm.model_executor.layers` while providing a thin, torch.nn-like API.

Like every other member of the waist, each class here owns **two** paths and
picks per call via :func:`oasr.layers._backend.use_conv_kernel`: the OASR kernel
on CUDA fp16/bf16, ``torch.nn.functional`` otherwise.  The torch path is what
lets a convolutional front-end run under the fp32 CPU parity oracles — the
evidence every model in this repo is verified with — and it is why the layouts
below are translated rather than assumed:

* :class:`Conv2d` is **NHWC** with a KRSC weight (what the CUTLASS implicit GEMM
  wants), so the fallback permutes both into ``F.conv2d``'s NCHW/KCRS and back;
* :class:`Conv1d` is ``(B, T, C)`` with an ``(out, K, in)`` KSC weight, so the
  kernel path stays in the residual stream's layout and the fallback translates
  to ``F.conv1d``;
* :class:`DepthwiseConv1d` is ``(B, T, C)`` with a ``(K, 1, C)`` weight, so the
  fallback permutes into ``F.conv1d``'s ``(B, C, T)`` / ``(C, 1, K)``;
* :class:`PointwiseConv1d` is a 1x1 convolution, i.e. a GEMM over the channel
  axis, so the fallback is ``F.linear`` on the squeezed weight.

Grouped and depthwise :class:`Conv2d` calls use the direct NHWC kernel; dense
1x1 calls use the layout-equivalent GEMM fast path.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

import oasr
from oasr.functionals.conv import _padding_pair

from ._backend import use_conv2d_kernel, use_conv_kernel
from ._quantizable import QuantizableConv, QuantizableGemm

#: Torch equivalent of each fused-epilogue activation id.  ``gelu`` maps to the
#: **tanh** approximation because that is what the CUDA epilogue implements
#: (``include/oasr/common/math.h``); using ``F.gelu``'s exact-erf default here
#: would make the two paths of :class:`Conv2dActivation` disagree, which is the
#: one thing this fallback must not do.
_TORCH_CONV_ACTIVATION = {
    "relu": F.relu,
    "swish": F.silu,
    "silu": F.silu,
    "gelu": lambda x: F.gelu(x, approximate="tanh"),
}

_TORCH_CONV1D_ACTIVATION: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "relu": F.relu,
    "swish": F.silu,
    "silu": F.silu,
    "gelu_tanh": lambda x: F.gelu(x, approximate="tanh"),
}

_FUSED_CONV1D_ACTIVATION = {
    "relu": "relu",
    "swish": "swish",
    "silu": "silu",
    "gelu_tanh": "gelu",
}

#: Each conv activation name as a quantized layer spells it (``LinearActivation``'s
#: names: ``gelu`` is exact erf, ``gelu_tanh`` the tanh form the conv epilogues use).
_QUANT_ACTIVATION = {
    "relu": "relu",
    "swish": "swish",
    "silu": "swish",
    "gelu": "gelu_tanh",
    "gelu_tanh": "gelu_tanh",
}

#: One :class:`Conv2d` call's ``(pad_h, pad_w)``; a grouped convolution also takes
#: either as ``(before, after)``.
Conv2dPadding = tuple[int | tuple[int, int], int | tuple[int, int]]


class Conv1d(QuantizableConv, nn.Module):
    """Dense cross-channel convolution over packed ``(B, T, C)`` tensors.

    The kernel stores weights as KSC ``(out_channels, kernel_size,
    in_channels)`` so both activations and filters are directly consumable by
    the height-one CUTLASS implicit-GEMM convolution.  Standard PyTorch
    ``(out, in, kernel)`` checkpoint tensors are transposed once by the load
    hook, never once per request.  Quantizable (``quant_kind = "conv1d"``).
    """

    quant_kind = "conv1d"

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        padding: int = 0,
        stride: int = 1,
        dilation: int = 1,
        bias: bool = True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if in_channels <= 0 or out_channels <= 0 or kernel_size <= 0:
            raise ValueError(
                "in_channels, out_channels, and kernel_size must be positive, got "
                f"{in_channels}, {out_channels}, {kernel_size}"
            )
        if padding < 0 or stride <= 0 or dilation <= 0:
            raise ValueError(
                f"padding must be non-negative and stride/dilation positive, got "
                f"{padding=}, {stride=}, {dilation=}"
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.in_features = in_channels
        self.out_features = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.dilation = dilation

        self.weight = nn.Parameter(
            torch.empty(out_channels, kernel_size, in_channels, device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.weight.view(out_channels, -1), a=math.sqrt(5))
        if bias:
            fan_in = in_channels * kernel_size
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            self.bias = nn.Parameter(torch.empty(out_channels, device=device, dtype=dtype))
            nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.register_parameter("bias", None)

    def _torch_forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = F.conv1d(
            x.transpose(1, 2),
            self.weight.permute(0, 2, 1),
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
        )
        return out.transpose(1, 2).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x: (B, T, in_channels) -> (B, T_out, out_channels)``."""
        if self.quant_method is not None:
            return self.quant_method.apply(self, x)
        if not use_conv_kernel(x):
            return self._torch_forward(x)
        out: torch.Tensor = oasr.conv1d(
            x,
            self.weight,
            self.bias,
            padding=self.padding,
            stride=self.stride,
            dilation=self.dilation,
        )
        return out

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Load standard ``nn.Conv1d`` OIK weights into native KSC layout."""
        weight_key = prefix + "weight"
        if weight_key in state_dict:
            w = state_dict[weight_key]
            if (
                isinstance(w, torch.Tensor)
                and w.ndim == 3
                and w.shape == (self.out_channels, self.in_channels, self.kernel_size)
                and w.shape != self.weight.shape
            ):
                state_dict[weight_key] = w.permute(0, 2, 1).contiguous()

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
            f"stride={self.stride}, padding={self.padding}, dilation={self.dilation}, "
            f"bias={self.bias is not None}"
        )


class Conv1dActivation(Conv1d):
    """Dense BTC Conv1D with a fused activation epilogue.

    Exact-erf ``gelu`` is deliberately not accepted.  The shared OASR GELU
    epilogue is the tanh approximation, so callers must opt into it explicitly
    as ``gelu_tanh``; Whisper and Qwen2-Audio keep their exact ``F.gelu`` as a
    separate operation.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        padding: int = 0,
        stride: int = 1,
        dilation: int = 1,
        bias: bool = True,
        activation_type: str = "swish",
        device=None,
        dtype=None,
    ):
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            stride=stride,
            dilation=dilation,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        if activation_type not in _FUSED_CONV1D_ACTIVATION:
            raise ValueError(
                f"activation_type={activation_type!r} is not fusable; "
                f"expected one of {sorted(_FUSED_CONV1D_ACTIVATION)}"
            )
        self.activation_name = activation_type
        self.activation = oasr.get_activation_type_id(_FUSED_CONV1D_ACTIVATION[activation_type])
        self.fused_activation = _QUANT_ACTIVATION[activation_type]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quant_method is not None:
            return self.quant_method.apply(self, x)
        if not use_conv_kernel(x):
            return _TORCH_CONV1D_ACTIVATION[self.activation_name](self._torch_forward(x))
        out: torch.Tensor = oasr.conv1d_activation(
            x,
            self.weight,
            self.bias,
            self.activation,
            padding=self.padding,
            stride=self.stride,
            dilation=self.dilation,
        )
        return out

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, activation={self.activation_name}"


class DepthwiseConv1d(nn.Module):
    """BTC depthwise convolution with asymmetric padding and fused FSMN masking."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        padding: int | tuple[int, int] = 0,
        bias: bool = True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if channels <= 0 or kernel_size <= 0:
            raise ValueError(
                f"channels and kernel_size must be positive, got {channels=}, {kernel_size=}"
            )
        padding_pair = (padding, padding) if isinstance(padding, int) else tuple(padding)
        if len(padding_pair) != 2 or any(
            not isinstance(pad, int) or pad < 0 for pad in padding_pair
        ):
            raise ValueError(f"padding must be an int or non-negative (left, right), got {padding}")
        self.channels = channels
        self.kernel_size = kernel_size
        self.padding = padding_pair

        self.weight = nn.Parameter(
            torch.empty(kernel_size, 1, channels, device=device, dtype=dtype)
        )
        torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if bias:
            fan_in = kernel_size
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            self.bias = nn.Parameter(torch.empty(channels, device=device, dtype=dtype))
            torch.nn.init.uniform_(self.bias, -bound, bound)
        else:
            # ``register_parameter``, not a plain ``None`` attribute:
            # ``load_state_dict`` reports an unexpected key either way, but only
            # the registered form keeps ``named_parameters()`` honest (pinned by
            # ``tests/models/test_layer_waist.py::test_bias_free_layers_register_bias_as_none``).
            self.register_parameter("bias", None)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        add_input: bool = False,
        padding: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Apply depthwise convolution, optionally fusing the FSMN masked residual.

        With ``mask`` and ``add_input=True`` this computes exactly
        ``(conv(x * mask) + x * mask) * mask`` in one CUDA kernel.

        ``padding`` overrides the constructed ``(left, right)`` padding for this
        call -- a causal conv pads its left context offline but reads it from a
        cache when streaming, and the override spares either path a padded copy.

        The kernel path requires contiguous operands and **asserts** rather than
        copying: a model that reaches here with a strided view is doing a
        transient copy either way, and the copy belongs at the call site that
        created the view, where its cost is visible.  ``csrc/conv.cu``'s
        ``check_depthwise_conv1d`` enforces the same contract one layer down;
        these asserts only fire earlier and name the fix.
        """
        padding = self.padding if padding is None else padding
        if use_conv_kernel(x):
            # A last-dim slice of a fused QKV projection is the case that gets
            # here: last-dim contiguous, row stride a multiple of the channel
            # count.  See ``oasr/models/paraformer/modules.py``, which calls
            # ``.contiguous()`` for exactly this reason.
            assert x.is_contiguous(), (
                f"DepthwiseConv1d needs a contiguous input on the kernel path, got "
                f"shape={tuple(x.shape)} strides={x.stride()}; call .contiguous() at "
                f"the call site (a last-dim slice of a fused projection is the usual cause)"
            )
            assert mask is None or mask.is_contiguous(), (
                f"DepthwiseConv1d needs a contiguous mask on the kernel path, got "
                f"shape={tuple(mask.shape)} strides={mask.stride()}"  # type: ignore[union-attr]
                f"; call .contiguous() at the call site"
            )
            return oasr.depthwise_conv1d(
                x,
                self.weight,
                self.bias,
                padding,
                mask=mask,
                add_input=add_input,
            )
        masked = x if mask is None else x * mask
        # (K, 1, C) -> (C, 1, K); (B, T, C) -> (B, C, T) and back.
        out: torch.Tensor = F.conv1d(
            F.pad(masked.transpose(1, 2), padding),
            self.weight.permute(2, 1, 0),
            self.bias,
            groups=self.channels,
        )
        out = out.transpose(1, 2).contiguous()
        if add_input:
            if out.shape != masked.shape:
                raise ValueError("add_input requires a length-preserving depthwise convolution")
            out = out + masked
        if mask is not None:
            if out.shape[:2] != mask.shape[:2]:
                raise ValueError("masking requires a length-preserving depthwise convolution")
            out = out * mask
        return out

    def forward_varlen(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        fill: torch.Tensor | None = None,
        padding: tuple[int, int] | None = None,
        seq_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Convolve each segment of sequence-packed rows as if it were alone.

        ``x`` is ``(total, C)``, segment ``s`` being rows ``[cu_seqlens[s],
        cu_seqlens[s + 1])`` (int32; ``max_seqlen`` is a host bound on the
        longest).  A tap before a segment's first row reads ``fill`` (``(C,)``,
        zero when ``None``) and one past its last reads zero: per segment,
        :meth:`forward` over it with ``left`` rows of ``fill`` prepended.  That
        is a causal convolution whose left context is not zero -- the Conformer
        pads its convolution module's input, ahead of a biased projection.

        ``padding`` overrides the constructed padding, as in :meth:`forward`,
        and must be length-preserving (``left + right == kernel_size - 1``): the
        output keeps the input's packing.  Rows outside every segment are not
        written.

        ``seq_ids`` (``(total,)`` int32, each row's segment) launches the kernel
        one block per row, so its only extent is the row count: a CUDA graph
        captured at a row capacity then runs no idle block per empty segment
        slot (see :func:`oasr.depthwise_conv1d_varlen`).  The values are the
        same; a row outside every segment is then zero.
        """
        left, right = self.padding if padding is None else padding
        if left + right != self.kernel_size - 1:
            raise ValueError(
                f"forward_varlen is length-preserving: padding ({left}, {right}) must sum "
                f"to kernel_size - 1 = {self.kernel_size - 1}"
            )
        if use_conv_kernel(x):
            assert x.is_contiguous(), (
                f"DepthwiseConv1d.forward_varlen needs a contiguous input on the kernel path, "
                f"got shape={tuple(x.shape)} strides={x.stride()}"
            )
            return oasr.depthwise_conv1d_varlen(
                x,
                self.weight,
                self.bias,
                (left, right),
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                fill=fill,
                seq_ids=seq_ids,
            )
        # The reference: one dense call per segment, its left context prepended.
        out = torch.empty_like(x) if seq_ids is None else torch.zeros_like(x)
        bounds = cu_seqlens.tolist()
        for start, end in zip(bounds[:-1], bounds[1:]):
            if end == start:
                continue
            segment = x[start:end].unsqueeze(0)
            if fill is not None and left > 0:
                context = fill.view(1, 1, -1).expand(1, left, -1)
                segment = torch.cat((context, segment), dim=1)
                out[start:end] = self.forward(segment, padding=(0, right))[0]
            else:
                out[start:end] = self.forward(segment, padding=(left, right))[0]
        return out

    def extra_repr(self) -> str:
        return (
            f"{self.channels}, kernel_size={self.kernel_size}, padding={self.padding}, "
            f"bias={self.bias is not None}"
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Support loading WeNet Conv1d depthwise weights.

        WeNet depthwise conv uses PyTorch Conv1d layout [C, 1, K].
        OASR depthwise kernel expects [K, 1, C], so transpose on load.
        """
        weight_key = prefix + "weight"
        if weight_key in state_dict:
            w = state_dict[weight_key]
            # Detect WeNet-style layout and convert to OASR layout.
            if (
                isinstance(w, torch.Tensor)
                and w.ndim == 3
                and w.shape[1] == 1
                and w.shape[0] == self.channels
                and w.shape[2] == self.kernel_size
                and w.shape != self.weight.shape
            ):
                state_dict[weight_key] = w.permute(2, 1, 0).contiguous()

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )


class PointwiseConv1d(QuantizableGemm, nn.Module):
    """Wrapper for pointwise (1x1) convolution kernel."""

    quant_kind = "pointwise_conv"

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation_type: str | None = None,
        bias: bool = True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.in_features = in_channels
        self.out_features = out_channels
        self.activation_name = activation_type
        self.activation = (
            None if activation_type is None else oasr.get_activation_type_id(activation_type)
        )
        # This layer spells the activation as the kernel does ("gelu" is the tanh
        # form); the quantized path takes LinearActivation's spelling.
        self.fused_activation = "gelu_tanh" if activation_type == "gelu" else activation_type

        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, 1, device=device, dtype=dtype)
        )
        torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if bias:
            fan_in = in_channels
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            self.bias = nn.Parameter(torch.empty(out_channels, device=device, dtype=dtype))
            torch.nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.register_parameter("bias", None)

    def gemm_weight(self) -> torch.Tensor:
        """``[out_channels, in_channels]``: the ``[N, K, 1]`` filter as a GEMM weight."""
        return self.weight.squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quant_method is not None:
            return self.quant_method.apply(self, x)
        # weight: [out_channels, in_channels, 1] -> [out_channels, in_channels]
        # oasr.gemm accepts batched A (e.g. [batch, seq_len, in_channels]) and
        # preserves the leading dimensions in the output, so no manual reshape
        # is needed here.  This also picks up GEMM autotuning automatically.
        weight = self.weight.squeeze(-1)
        if not use_conv_kernel(x):
            dense: torch.Tensor = F.linear(x, weight, self.bias)
            if self.activation is None:
                return dense
            return _TORCH_CONV_ACTIVATION[str(self.activation_name)](dense)
        fused: torch.Tensor = (
            oasr.gemm_activation(x, weight, self.bias, self.activation)
            if self.activation is not None
            else oasr.gemm(x, weight, self.bias)
        )
        return fused


class Conv2d(QuantizableConv, nn.Module):
    """2D convolution backed by CUTLASS Ampere Tensor Core Implicit GEMM.

    Tensors use NHWC layout throughout:
      - input  [N, H, W, in_channels]
      - weight [out_channels, kernel_h, kernel_w, in_channels / groups]  (KRSC)
      - output [N, P, Q, out_channels]

    Alignment requirement (CUTLASS 128-bit loads):
      ``in_channels % 8 == 0``  and  ``out_channels % 8 == 0``.

    Supports FP16 and BF16 dtypes on the kernel path; anything else takes
    ``F.conv2d`` (see the module docstring).

    Grouped convolutions use a direct NHWC CUDA kernel.  Dense 1x1 convolutions
    are GEMMs over the channel axis and dispatch through the GEMM family.
    Quantizable (``quant_kind = "conv2d"``) when dense and int8-aligned.
    """

    quant_kind = "conv2d"

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        stride: int | tuple[int, int] = 1,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        kernel_h, kernel_w = (
            (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        )
        pad_h, pad_w = (padding, padding) if isinstance(padding, int) else tuple(padding)
        stride_h, stride_w = (stride, stride) if isinstance(stride, int) else tuple(stride)
        dilation_h, dilation_w = (
            (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
        )
        if groups < 1 or in_channels % groups or out_channels % groups:
            raise ValueError(
                f"groups={groups} must divide in_channels={in_channels} and "
                f"out_channels={out_channels}"
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.in_features = in_channels
        self.out_features = out_channels
        self.kernel_size = (kernel_h, kernel_w)
        self.padding = (pad_h, pad_w)
        self.stride = (stride_h, stride_w)
        self.dilation = (dilation_h, dilation_w)
        self.groups = groups

        # Weight stored as [K, R, S, IC/groups] (KRSC) for NHWC implicit GEMM.
        self.weight = nn.Parameter(
            torch.empty(
                out_channels,
                kernel_h,
                kernel_w,
                in_channels // groups,
                device=device,
                dtype=dtype,
            )
        )
        # Kaiming uniform with fan_in = IC/groups * R * S.
        # Viewing as [K, IC*R*S, 1] gives the correct fan_in to nn.init.
        nn.init.kaiming_uniform_(self.weight.view(out_channels, -1, 1), a=math.sqrt(5))

        if bias:
            fan_in = (in_channels // groups) * kernel_h * kernel_w
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            self.bias = nn.Parameter(torch.empty(out_channels, device=device, dtype=dtype))
            nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.register_parameter("bias", None)

    def _use_kernel(self, x: torch.Tensor) -> bool:
        return use_conv2d_kernel(x, self.in_channels, self.groups, self.kernel_size)

    def _torch_forward(
        self,
        x: torch.Tensor,
        padding: Conv2dPadding | None = None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """NHWC/KRSC → ``F.conv2d``'s NCHW/KCRS and back."""
        if lengths is not None:
            keep = torch.arange(x.size(1), device=x.device) < lengths.unsqueeze(1)
            x = x * keep[:, :, None, None]
        pad_h, pad_w = self.padding if padding is None else padding
        if not (isinstance(pad_h, int) and isinstance(pad_w, int)):
            x = F.pad(x, (0, 0, *_padding_pair(pad_w), *_padding_pair(pad_h)))
            pad_h = pad_w = 0
        out: torch.Tensor = F.conv2d(
            x.permute(0, 3, 1, 2),
            self.weight.permute(0, 3, 1, 2),
            self.bias,
            stride=self.stride,
            padding=(pad_h, pad_w),
            dilation=self.dilation,
            groups=self.groups,
        )
        return out.permute(0, 2, 3, 1).contiguous()

    def forward(
        self,
        x: torch.Tensor,
        *,
        padding: Conv2dPadding | None = None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: [N, H, W, in_channels] -> [N, P, Q, out_channels].

        ``padding`` overrides the constructed one for this call.  A grouped
        convolution also takes ``lengths`` ([N]): rows of ``x[n]`` at or past
        ``lengths[n]`` read as zero.  With a ``(before, after)`` padding, that is a
        masked and padded copy of the activation the caller need not make.
        """
        if self.quant_method is not None:
            return self._quantized_forward(x, padding, lengths)
        if not self._use_kernel(x):
            return self._torch_forward(x, padding, lengths)
        pad_h, pad_w = self.padding if padding is None else padding
        out: torch.Tensor = oasr.conv2d(
            x,
            self.weight,
            self.bias,
            pad_h,
            pad_w,
            self.stride[0],
            self.stride[1],
            self.dilation[0],
            self.dilation[1],
            groups=self.groups,
            lengths=lengths,
        )
        return out

    def _quantized_forward(
        self, x: torch.Tensor, padding: Conv2dPadding | None, lengths: torch.Tensor | None
    ) -> torch.Tensor:
        assert self.quant_method is not None
        if lengths is not None:
            raise ValueError("a quantized Conv2d is dense, and a dense one takes no lengths")
        return self.quant_method.apply(self, x, padding=padding)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Support loading standard PyTorch Conv2d weights.

        PyTorch nn.Conv2d stores weights as [K, IC/groups, R, S] (NCHW).
        OASR Conv2d expects [K, R, S, IC/groups] (NHWC), so permute on load.
        """
        weight_key = prefix + "weight"
        if weight_key in state_dict:
            w = state_dict[weight_key]
            if (
                isinstance(w, torch.Tensor)
                and w.ndim == 4
                and w.shape[0] == self.out_channels
                and w.shape[1] == self.in_channels // self.groups
                and w.shape[2:] == self.kernel_size
            ):
                # [K, IC, R, S] -> [K, R, S, IC]
                state_dict[weight_key] = w.permute(0, 2, 3, 1).contiguous()

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
            f"stride={self.stride}, padding={self.padding}, groups={self.groups}, "
            f"bias={self.bias is not None}"
        )


class Conv2dActivation(Conv2d):
    """2D convolution with fused activation backed by CUTLASS Ampere Tensor Core.

    Computes ``output = activation(conv2d(input, weight) + bias)``.
    Same NHWC layout, alignment requirements, grouped kernel and torch
    fallback as :class:`Conv2d`, which it subclasses — the two used to carry
    identical ``__init__`` and ``_load_from_state_dict`` bodies, and the layout
    translation the fallback needs is worth having in exactly one place.

    Supported activations: ``"relu"``, ``"gelu"``, ``"swish"`` / ``"silu"``.
    Note ``"gelu"`` is the **tanh** approximation on both paths, matching the
    CUDA epilogue.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        stride: int | tuple[int, int] = 1,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        activation_type: str = "swish",
        device=None,
        dtype=None,
    ):
        super().__init__(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        if activation_type not in _TORCH_CONV_ACTIVATION:
            raise ValueError(
                f"activation_type={activation_type!r} has no torch counterpart; "
                f"expected one of {sorted(_TORCH_CONV_ACTIVATION)}"
            )
        self.activation_name = activation_type
        self.activation = oasr.get_activation_type_id(activation_type)
        self.fused_activation = _QUANT_ACTIVATION[activation_type]

    def forward(
        self,
        x: torch.Tensor,
        *,
        padding: Conv2dPadding | None = None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: [N, H, W, in_channels] -> [N, P, Q, out_channels].

        ``padding`` and ``lengths`` as :meth:`Conv2d.forward` takes them.
        """
        if self.quant_method is not None:
            return self._quantized_forward(x, padding, lengths)
        if not self._use_kernel(x):
            return _TORCH_CONV_ACTIVATION[self.activation_name](
                self._torch_forward(x, padding, lengths)
            )
        pad_h, pad_w = self.padding if padding is None else padding
        out: torch.Tensor = oasr.conv2d_activation(
            x,
            self.weight,
            self.bias,
            self.activation,
            pad_h,
            pad_w,
            self.stride[0],
            self.stride[1],
            self.dilation[0],
            self.dilation[1],
            groups=self.groups,
            lengths=lengths,
        )
        return out

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, activation={self.activation_name}"


class Glu(nn.Module):
    """Gated linear unit over the last dimension: ``x[..., :C] * sigmoid(x[..., C:])``.

    Carries no parameters — it exists so a model can reach the ``oasr.glu``
    kernel *and* still run on CPU/fp32 without the call site re-deriving the
    backend decision.  ``F.glu(x, dim=-1)`` is the same function.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return glu(x)


def glu(x: torch.Tensor) -> torch.Tensor:
    """The function form of :class:`Glu`, for a caller that gates inline."""
    if use_conv_kernel(x):
        gated: torch.Tensor = oasr.glu(x)
        return gated
    return F.glu(x, dim=-1)


__all__ = [
    "Conv1d",
    "Conv1dActivation",
    "Conv2d",
    "Conv2dActivation",
    "DepthwiseConv1d",
    "Glu",
    "PointwiseConv1d",
]
