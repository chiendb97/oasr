# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Conformer model: encoder, layers, and submodules (WeNet algorithm, vLLM-style layout)."""

from __future__ import annotations

import dataclasses
import logging
import math
import os
from typing import List, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import nn

from oasr.cache.paged_kv import PagedKVCache, flat_write_index
from oasr.cache.slot_cnn import SlotCnnCache
from oasr.layers.attention.attention import RelPositionMultiHeadedAttention, _identity
from oasr.layers.conv import Conv2dActivation, DepthwiseConv1d, Glu, PointwiseConv1d
from oasr.layers.linear import Linear, LinearActivation
from oasr.layers.norm import GlobalCMVN, LayerNorm, RMSNorm
from oasr.quantization.layout import GemmChain, QuantLayout, SmoothGroup
from oasr.utils import get_norm, get_norm_activation

from ..base import BaseAsrModel, BaseEncoder, LoadReport, pad_output_projection
from ..decoders.transformer_decoder import BiTransformerDecoder
from ..heads.ctc import CTCHead
from .config import ConformerEncoderConfig, ConformerModelConfig
from .packing import (
    PackedCapacity,
    PackedExtent,
    PackedLayout,
    layout_from_extent,
    packed_capacity,
    packed_extent,
)

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


# Rollback / A-B-parity switch for the fused add+LayerNorm encoder-layer path
# (folds each pre-norm residual-add + scale into the following LayerNorm via
# ``oasr.add_layer_norm_residual``).  Decode-identical to the per-op path; set
# ``OASR_FUSED_ADDNORM=0`` before process start to force the legacy per-op
# residual adds.  Read once at import so it is stable across CUDA-graph capture.
_FUSED_ADDNORM_ENABLED = os.environ.get("OASR_FUSED_ADDNORM", "1") != "0"


def mask_to_bias(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    assert mask.dtype == torch.bool
    assert dtype in [torch.float32, torch.bfloat16, torch.float16]
    mask = mask.to(dtype)
    # A finite floor, which fp16 promptly overflows back to -inf -- harmless
    # either way: the mask is exact for both, and the fused kernel's inaccuracy
    # with an infinite bias is fixed (see oasr/kernels/cute/softmax.py).
    mask = (1.0 - mask) * -1.0e10
    return mask


def make_pad_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """(B,) lengths -> (B, max_len) bool, True where valid (not padded)."""
    row = torch.arange(max_len, device=lengths.device, dtype=lengths.dtype)
    return row.unsqueeze(0) < lengths.unsqueeze(1)


# Backwards-compatible alias; the CTC head now lives in oasr.models.heads.ctc.
CTC = CTCHead

#: The attention mask a packed forward passes and never reads: a packed row
#: has no padding, and its segments are kept apart by ``cu_seqlens``.
_NO_MASK = torch.zeros((0, 0, 0))


# -----------------------------------------------------------------------------
# Position-wise feed-forward
# -----------------------------------------------------------------------------


class PositionwiseFeedForward(nn.Module):
    """Position-wise feed-forward module: Linear -> activation -> Linear (WeNet)."""

    def __init__(
        self,
        idim: int,
        hidden_units: int,
        activation_type: str,
        bias: bool = True,
    ):
        super().__init__()

        self.w_1 = LinearActivation(idim, hidden_units, bias=bias, activation_type=activation_type)
        self.w_2 = Linear(hidden_units, idim, bias=bias)

    def forward(self, xs: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.w_2(self.w_1(xs))
        return out


# -----------------------------------------------------------------------------
# Convolution module
# -----------------------------------------------------------------------------


class ConvolutionModule(nn.Module):
    """Convolution module: pointwise -> GLU -> depthwise -> norm -> activation -> pointwise (WeNet)."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 15,
        activation_type: str = "swish",
        norm: str = "batch_norm",
        causal: bool = False,
        bias: bool = True,
        norm_eps: float = 1e-5,
        conv_inner_factor: int = 2,
    ):
        super().__init__()
        self.pointwise_conv1 = PointwiseConv1d(
            channels,
            conv_inner_factor * channels,
            bias=bias,
        )
        # The waist GLU: the ``oasr.glu`` kernel on CUDA fp16/bf16, ``F.glu``
        # elsewhere — so the module also runs on CPU.  Parameterless.
        self.glu = Glu()
        if causal:
            padding = 0
            self.lorder = kernel_size - 1
        else:
            assert (kernel_size - 1) % 2 == 0, "kernel_size should be odd for non-causal"
            padding = (kernel_size - 1) // 2
            self.lorder = 0

        inner_channels = conv_inner_factor * channels // 2
        self.depthwise_conv = DepthwiseConv1d(
            inner_channels,
            kernel_size,
            padding=padding,
            bias=bias,
        )

        assert norm in ("batch_norm", "layer_norm", "rms_norm")

        self.norm_activation = get_norm_activation(norm)(
            inner_channels, eps=norm_eps, activation=activation_type
        )

        self.pointwise_conv2 = PointwiseConv1d(inner_channels, channels, bias=bias)

        # The packed forward's causal left context (see :meth:`_left_context`):
        # derived from the weights, never saved.
        self._left_cache: Optional[Tuple[tuple, torch.Tensor]] = None
        self._retired_left_contexts: List[torch.Tensor] = []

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
        # Remap old "norm.*" keys to "norm_activation.*"
        old_prefix = prefix + "norm."
        new_prefix = prefix + "norm_activation."
        keys_to_remap = [k for k in state_dict if k.startswith(old_prefix)]
        for old_key in keys_to_remap:
            state_dict[new_prefix + old_key[len(old_prefix) :]] = state_dict.pop(old_key)
        # Drop parameterless activation module keys (e.g. from nn.SiLU)
        act_prefix = prefix + "activation."
        for k in [k for k in state_dict if k.startswith(act_prefix)]:
            state_dict.pop(k)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(
        self,
        x: torch.Tensor,
        mask_pad: torch.Tensor = torch.ones((0, 0, 0), dtype=torch.bool),
        cache: torch.Tensor = torch.zeros((0, 0, 0)),
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, C], mask_pad: [B, 1, T]
        # Stay in [B, T, C] throughout; reshape mask for broadcasting
        if mask_pad.size(2) > 0:
            # [B, 1, T] -> [B, T, 1] to broadcast over C dimension
            mask_btc = mask_pad.transpose(1, 2)
            x = x.masked_fill(~mask_btc, 0.0)
        if self.lorder > 0:
            if cache.size(2) == 0:
                # Pad along T dimension: (0, 0) for C, (lorder, 0) for T
                x = nn.functional.pad(x, (0, 0, self.lorder, 0), mode="constant", value=0.0)
            else:
                # cache is [B, T, C], same layout as x
                assert cache.size(0) == x.size(0) and cache.size(2) == x.size(2)
                x = torch.cat((cache, x), dim=1)
            # A view: ``x`` is rebound below, never written, and the paged
            # encoder copies every layer's tail in one ``stack``, so a copy here
            # was a second pass (a kernel per layer, per chunk).
            new_cache = x[:, -self.lorder :, :]
        else:
            new_cache = torch.zeros((0, 0, 0), dtype=x.dtype, device=x.device)
        x = self.pointwise_conv1(x)
        x = self.glu(x)
        x = self.depthwise_conv(x)
        x = self.norm_activation(x)
        x = self.pointwise_conv2(x)
        if mask_pad.size(2) > 0:
            x = x.masked_fill(~mask_btc, 0.0)
        return x, new_cache

    def forward_packed(
        self,
        x: torch.Tensor,
        layout: PackedLayout,
    ) -> torch.Tensor:
        """The convolution module over a packed row ``(1, N, C)``, each segment alone.

        Every step but the depthwise convolution is per frame.  That one is the
        varlen kernel over ``layout.cu_seqlens``, which gives each segment the
        context :meth:`forward` gives a row of its own:

        * **causal** (``lorder > 0``): :meth:`forward` pads the module's *input*
          with ``lorder`` zero frames, ahead of the biased ``pointwise_conv1``
          and the GLU, so the depthwise convolution reads ``GLU(pw1(0))`` before
          the first frame, not zero -- :meth:`_left_context`;
        * **non-causal**: the depthwise convolution's own zero padding, on both
          sides.  That is a row alone; a padded batch differs, as WeNet's does,
          by reading its padded frames on a shorter row's right.
        """
        y = self.glu(self.pointwise_conv1(x))
        if self.lorder > 0:
            fill: Optional[torch.Tensor] = self._left_context(x)
            padding = (self.lorder, 0)
        else:
            fill, padding = None, self.depthwise_conv.padding
        y = self.depthwise_conv.forward_varlen(
            y[0],
            layout.cu_seqlens,
            layout.max_seg_len,
            fill=fill,
            padding=padding,
            seq_ids=layout.seq_ids,
        )
        return self.pointwise_conv2(self.norm_activation(y.unsqueeze(0)))

    def _left_context(self, like: torch.Tensor) -> torch.Tensor:
        """What a causal depthwise convolution reads before a segment: ``(C_inner,)``.

        ``GLU(pointwise_conv1(0))``, computed by the module's own layers on one
        zero frame -- exactly what :meth:`forward` computes for each frame of
        its left padding, quantized or not.  It depends on the weights alone,
        so it is kept, keyed on ``pointwise_conv1``'s tensors (identity and
        version) and ``like``'s dtype and device; one it replaces is kept too,
        because a graph captured earlier reads it by address.  A build inside a
        CUDA-graph capture raises: it would run only when the graph replays.
        """
        key = (like.dtype, like.device) + tuple(
            _identity(t)
            for t in (*self.pointwise_conv1.parameters(), *self.pointwise_conv1.buffers())
        )
        cached = self._left_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        if like.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "ConvolutionModule: the causal left context is built outside a CUDA-graph "
                "capture; run one eager packed forward before capturing"
            )
        with torch.no_grad():
            zero = like.new_zeros(1, 1, like.size(-1))
            fill = self.glu(self.pointwise_conv1(zero)).reshape(-1).contiguous()
        if cached is not None:
            self._retired_left_contexts.append(cached[1])
        self._left_cache = (key, fill)
        return fill


# -----------------------------------------------------------------------------
# Positional encoding and subsampling
# -----------------------------------------------------------------------------


class RelPositionalEncoding(nn.Module):
    """Relative positional encoding module (WeNet). Returns (x * xscale, pos_emb).

    The ``max_len``-row table is a cache of the sinusoid, not a limit of the
    weights: a position past it is computed from the same formula, which is what
    WeNet would return with a larger ``max_len``.  Reading past the table instead
    is a shape error offline (above 200 s at 40 ms frames) and an out-of-bounds
    gather in streaming, where a stream's position keeps growing once its history
    is bounded or recycled -- a device-side assert that takes the CUDA context,
    and every other stream, with it.  Positions inside the table still come from
    it, so their values are unchanged.
    """

    pe: torch.Tensor
    div_term_bits: torch.Tensor

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        self.d_model = d_model
        self.xscale = math.sqrt(d_model)
        self.max_len = max_len
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))
        # The table's own fp32 frequencies, for the rows past it.  Held as their
        # int32 bit pattern so the model's ``.to(dtype=float16)`` leaves them
        # alone (it casts floating buffers only), and taken from the CPU ``exp``
        # that built the table: a device ``exp`` is an ulp off, and at position
        # 10^4 an ulp of frequency is 10^-3 of amplitude.
        self.register_buffer("div_term_bits", div_term.view(torch.int32), persistent=False)
        # Whether per-stream positions may pass the table; see ``bound_offsets``.
        self._offsets_may_pass_table = True
        # Tables ``_extend_table`` replaced, never freed; see there.
        self._retired_tables: List[torch.Tensor] = []

    def bound_offsets(self, limit: Optional[int]) -> None:
        """Declare that per-stream positions stay below ``limit`` (``None``: no bound).

        Positions past the table have to be computed, and with per-stream device
        offsets the host cannot see which ones are, so every row is computed and
        then discarded where the table has it -- several times a gather's cost.
        A streaming runtime that keeps each stream's whole history knows its
        positions never pass ``cache + chunk``, and declaring that keeps the
        plain gather.  Call it before any graph is captured: a captured graph
        replays the path it was recorded with, and this may replace the table.

        A bound past the table extends the table to it, once, from the same
        sinusoid.  The gather clamps its index, so declaring a bound the table
        did not cover read every position past it as the table's last row:
        silently wrong, and reachable whenever a stream can cache more than
        ``max_len`` frames (8192 at the default block-table width, 5000 rows in
        WeNet's table).
        """
        if limit is not None and int(limit) > self.pe.size(1):
            self._extend_table(int(limit))
        self._offsets_may_pass_table = limit is None

    def _extend_table(self, rows: int) -> None:
        """Grow ``pe`` to ``rows`` rows, leaving the existing rows untouched.

        The new rows are built the way ``__init__`` built the table: on the CPU,
        in fp32, from the table's own frequencies, then cast to the table's dtype.
        The old table is kept alive rather than freed: a graph captured by an
        earlier runtime on this model still reads it by address.
        """
        start = self.pe.size(1)
        div_term = self.div_term_bits.view(torch.float32).cpu()
        position = torch.arange(start, rows, dtype=torch.float32).unsqueeze(1)
        extra = torch.zeros(rows - start, self.d_model)
        extra[:, 0::2] = torch.sin(position * div_term)
        extra[:, 1::2] = torch.cos(position * div_term)
        extra = extra.to(device=self.pe.device, dtype=self.pe.dtype).unsqueeze(0)
        self._retired_tables.append(self.pe)
        self.pe = torch.cat([self.pe, extra], dim=1)
        self.max_len = rows

    def forward(
        self, x: torch.Tensor, offset: Union[int, torch.Tensor] = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x * self.xscale
        return x, self.position_encoding(offset, x.size(1))

    def position_encoding(self, offset: Union[int, torch.Tensor], size: int) -> torch.Tensor:
        rows = self.pe.size(1)
        if isinstance(offset, int):
            end = offset + size
            if end <= rows:
                return self.pe[:, offset:end]
            # A host-side length: only the rows past the table are computed.
            start = max(offset, rows)
            beyond = self._sinusoid(torch.arange(start, end, device=self.pe.device))
            if start == offset:
                return beyond.unsqueeze(0)
            return torch.cat([self.pe[:, offset:], beyond.unsqueeze(0)], dim=1)
        index = offset.unsqueeze(1) + torch.arange(0, size, device=offset.device)
        if not self._offsets_may_pass_table:
            return torch.nn.functional.embedding(index.clamp(0, rows - 1), self.pe[0])
        # Per-stream device offsets with no declared bound: the largest index is
        # not known on the host, and asking would be a sync a captured graph
        # cannot contain, so every row is computed both ways and the table wins
        # wherever it has the row.
        index = index.clamp(min=0)
        inside = torch.nn.functional.embedding(index.clamp(max=rows - 1), self.pe[0])
        return torch.where((index < rows).unsqueeze(-1), inside, self._sinusoid(index))

    def _sinusoid(self, positions: torch.Tensor) -> torch.Tensor:
        """Table rows for arbitrary integer ``positions``: ``(*positions.shape, d_model)``.

        The phase is formed in fp32 -- as the table is -- and only the result is
        cast: in fp16 it would be ``position * 2^-11`` off, radians at these
        positions.
        """
        div_term = self.div_term_bits.view(torch.float32)
        phase = positions.to(torch.float32).unsqueeze(-1) * div_term
        rows = torch.stack([phase.sin(), phase.cos()], dim=-1).flatten(-2)
        return rows.to(self.pe.dtype)


# Conv2D ``(kernel, stride)`` pairs apply to time and frequency. Rate 1 is the
# linear-only path; the first convolution has one input channel.
_SUBSAMPLING_CONV_SPECS = {
    1: (),
    2: ((3, 2),),
    4: ((3, 2), (3, 2)),
    6: ((3, 2), (5, 3)),
    8: ((3, 2), (3, 2), (3, 2)),
}


class Conv2dSubsampling(nn.Module):
    """Conv2d subsampling + linear + positional encoding (WeNet).

    Stacks ``Conv2d -> ReLU`` blocks (fused via CUTLASS in NHWC layout) to
    subsample the time axis by ``subsampling_rate`` (1/2/4/6/8), flattens the
    surviving frequency bins into the channel axis, and projects to ``odim``
    with an optional ``LayerNorm``.  ``subsampling_rate == 1`` is the
    no-convolution (linear-only) case.

    The convolution stack, the embed-linear input dimension, the temporal
    ``right_context`` and the per-layer mask stride are all derived from
    :data:`_SUBSAMPLING_CONV_SPECS`, so the WeNet variants differ only by their
    spec.  Named subclasses (:class:`Conv2dSubsampling2`,
    :class:`Conv2dSubsampling4`, ...) pin the rate.
    """

    # v2 = ``self.out[0].weight`` columns reordered from WeNet's ``(C, F)``
    # c-major flatten to NHWC's natural ``(F, C)`` f-major flatten so the
    # forward path can skip ``permute(0, 1, 3, 2).contiguous()``.
    _version = 2

    def __init__(
        self,
        idim: int,
        odim: int,
        subsampling_rate: int = 4,
        embed_layer_norm: bool = True,
    ):
        super().__init__()
        if subsampling_rate not in _SUBSAMPLING_CONV_SPECS:
            raise NotImplementedError(
                f"subsampling_rate={subsampling_rate} "
                f"(supported: {sorted(_SUBSAMPLING_CONV_SPECS)})"
            )
        self.pos_enc = RelPositionalEncoding(
            odim,
            max_len=5000,
        )

        self.subsampling_rate = subsampling_rate
        self._conv_specs = _SUBSAMPLING_CONV_SPECS[subsampling_rate]

        # Each convolution fuses ReLU; time and frequency share kernel and stride.
        convs: List[nn.Module] = []
        in_ch = 1
        freq = idim
        for kernel, stride in self._conv_specs:
            convs.append(
                Conv2dActivation(in_ch, odim, kernel, stride=stride, activation_type="relu")
            )
            in_ch = odim
            freq = (freq - kernel) // stride + 1
        self.convs = nn.ModuleList(convs)
        self.linear_dim = odim * freq if convs else idim

        layers = [Linear(self.linear_dim, odim)]
        if embed_layer_norm:
            layers.append(LayerNorm(odim, eps=1e-5))
        self.out = nn.Sequential(*layers)

        # right_context = sum_l (kernel_l - 1) * (product of strides before l).
        right_context = 0
        rate = 1
        for kernel, stride in self._conv_specs:
            right_context += (kernel - 1) * rate
            rate *= stride
        self.right_context = right_context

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
        """Remap legacy keys and reorder the embed-linear weight.

        * Conv keys: WeNet stores the conv stack as an ``nn.Sequential``
          (``conv.0``, ``conv.2``, ... with ReLU at the odd indices); older
          OASR checkpoints used per-conv attributes (``conv1``, ``conv2``,
          ...).  Both map onto this module's ``convs.{i}`` ModuleList.
          (Conv2dActivation's own ``_load_from_state_dict`` handles the
          ``[K, IC, R, S] → [K, R, S, IC]`` weight permutation.)
        * Linear key: WeNet's 6x/8x subsamplers use a bare ``linear`` rather
          than the 4x ``out.0``; remap it onto ``out.0``.
        * v1 → v2: the embed linear ``self.out[0].weight`` was trained
          against a ``(C, F)`` c-major flatten of the NHWC conv output.
          We now flatten in NHWC-natural ``(F, C)`` order at runtime, so
          we permute the weight's input axis on load.  Driven by
          ``local_metadata['version']`` (``< 2`` ⇒ legacy).
        """
        remap = {}
        for i in range(len(self.convs)):
            for suffix in ("weight", "bias"):
                # WeNet Sequential index (ReLU occupies the odd indices).
                remap[prefix + f"conv.{2 * i}.{suffix}"] = prefix + f"convs.{i}.{suffix}"
                # Legacy OASR per-conv attribute name (1-based).
                remap[prefix + f"conv{i + 1}.{suffix}"] = prefix + f"convs.{i}.{suffix}"
        for suffix in ("weight", "bias"):
            remap[prefix + f"linear.{suffix}"] = prefix + f"out.0.{suffix}"
        for old_key, new_key in remap.items():
            if old_key in state_dict:
                state_dict[new_key] = state_dict.pop(old_key)

        version = local_metadata.get("version", 1)
        if version < 2 and len(self.convs) > 0:
            out_w_key = prefix + "out.0.weight"
            if out_w_key in state_dict:
                w = state_dict[out_w_key]  # (odim, C*F)
                odim, in_dim = w.shape
                C = self.out[0].out_features  # conv output channels
                assert in_dim % C == 0, (
                    f"Conv2dSubsampling.out[0].weight in_dim={in_dim} not " f"divisible by C={C}"
                )
                F = in_dim // C
                # Old col index: c*F + f  →  new col index: f*C + c.
                state_dict[out_w_key] = (
                    w.view(odim, C, F).transpose(1, 2).reshape(odim, F * C).contiguous()
                )

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        offset: Union[int, torch.Tensor] = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.subsample(x)
        # Subsample the time mask the same way each conv subsamples the time
        # axis: a kernel-k stride-s conv keeps frames ``k-1::s``.
        for kernel, stride in self._conv_specs:
            x_mask = x_mask[:, :, kernel - 1 :: stride]
        x, pos_emb = self.pos_enc(x, offset)
        return x, pos_emb, x_mask

    def subsample(self, x: torch.Tensor) -> torch.Tensor:
        """The convolutions and the projection, ``(B, T, idim) -> (B, T', odim)``.

        :meth:`forward` without the mask and the positional encoding.  Each
        convolution is valid (unpadded) in time, so an output frame reads only
        the input frames under its window: ``right_context + 1`` of them,
        starting at ``subsampling_rate`` times its index.  That is what lets a
        packed forward run several utterances through it as one row.
        """
        if len(self.convs) > 0:
            x = x.unsqueeze(-1)  # [N, T, F, 1] NHWC
            for conv in self.convs:
                x = conv(x)  # [N, T', F', odim] NHWC (fused ReLU)
            b, t, f, c = x.size()
            # NHWC-natural flatten: inner index is (f, c).  The embed
            # linear's input axis is permuted at load time to match.
            x = x.reshape(b, t, f * c)
        return self.out(x)

    def output_frames(self, frames: int) -> int:
        """Output frames for ``frames`` valid input frames, on the host.

        The length :meth:`forward`'s subsampled mask gives a row whose first
        ``frames`` frames are valid: the outputs whose whole window is.
        """
        for kernel, stride in self._conv_specs:
            frames = max(0, (frames - kernel) // stride + 1)
        return frames


class Conv2dSubsampling2(Conv2dSubsampling):
    """Conv2d subsampling to 1/2 length (single 3x3 stride-2 conv)."""

    def __init__(self, idim: int, odim: int, embed_layer_norm: bool = True):
        super().__init__(idim, odim, subsampling_rate=2, embed_layer_norm=embed_layer_norm)


class Conv2dSubsampling4(Conv2dSubsampling):
    """Conv2d subsampling to 1/4 length (WeNet Conv2dSubsampling4)."""

    def __init__(self, idim: int, odim: int, embed_layer_norm: bool = True):
        super().__init__(idim, odim, subsampling_rate=4, embed_layer_norm=embed_layer_norm)


class Conv2dSubsampling6(Conv2dSubsampling):
    """Conv2d subsampling to 1/6 length (WeNet Conv2dSubsampling6)."""

    def __init__(self, idim: int, odim: int, embed_layer_norm: bool = True):
        super().__init__(idim, odim, subsampling_rate=6, embed_layer_norm=embed_layer_norm)


class Conv2dSubsampling8(Conv2dSubsampling):
    """Conv2d subsampling to 1/8 length (WeNet Conv2dSubsampling8)."""

    def __init__(self, idim: int, odim: int, embed_layer_norm: bool = True):
        super().__init__(idim, odim, subsampling_rate=8, embed_layer_norm=embed_layer_norm)


# WeNet ``input_layer`` strings -> subsampling class.  ``"conv2d"`` is the 4x
# default; the rate-suffixed names select the matching subsampler.
_INPUT_LAYER_SUBSAMPLING = {
    "conv2d2": Conv2dSubsampling2,
    "conv2d": Conv2dSubsampling4,
    "conv2d4": Conv2dSubsampling4,
    "conv2d6": Conv2dSubsampling6,
    "conv2d8": Conv2dSubsampling8,
}


# -----------------------------------------------------------------------------
# Encoder layer
# -----------------------------------------------------------------------------


class ConformerEncoderLayer(nn.Module):
    """Conformer encoder layer: macaron FFN -> MHA (rel_pos) -> conv -> FFN (WeNet)."""

    def __init__(
        self,
        size: int,
        normalize_before: bool = True,
        layer_norm_type: str = "layer_norm",
        norm_eps: float = 1e-5,
        activation_type: str = "swish",
        macaron_style: bool = False,
        linear_units: int = 2048,
        use_cnn_module: bool = False,
        cnn_module_kernel: int = 15,
        cnn_module_norm: str = "layer_norm",
        causal: bool = False,
        conv_bias: bool = True,
        conv_norm_eps: float = 1e-5,
        conv_inner_factor: int = 2,
        attention_heads: int = 4,
        n_kv_head: int = 4,
        head_dim: int = 64,
    ):
        super().__init__()
        self.size = size
        self.normalize_before = normalize_before
        self.norm_ff = get_norm(layer_norm_type)(size, eps=norm_eps)
        self.norm_mha = get_norm(layer_norm_type)(size, eps=norm_eps)

        # Always define optional submodules so that forward can safely
        # check for None regardless of the configuration flags.
        self.feed_forward = PositionwiseFeedForward(
            size,
            linear_units,
            activation_type=activation_type,
            bias=True,
        )
        self.feed_forward_macaron: Optional[PositionwiseFeedForward]
        self.norm_ff_macaron: Optional[nn.Module]
        if macaron_style:
            self.feed_forward_macaron = PositionwiseFeedForward(
                size,
                linear_units,
                activation_type=activation_type,
                bias=True,
            )

            self.norm_ff_macaron = get_norm(layer_norm_type)(size, eps=norm_eps)
            self.ff_scale = 0.5
        else:
            self.feed_forward_macaron = None
            self.norm_ff_macaron = None
            self.ff_scale = 1.0

        self.self_attn = RelPositionMultiHeadedAttention(
            attention_heads,
            size,
            query_bias=True,
            key_bias=True,
            value_bias=True,
            n_kv_head=n_kv_head,
            head_dim=head_dim,
        )

        self.conv_module: Optional[ConvolutionModule]
        self.norm_conv: Optional[nn.Module]
        self.norm_final: Optional[nn.Module]
        if use_cnn_module:
            self.conv_module = ConvolutionModule(
                size,
                cnn_module_kernel,
                activation_type=activation_type,
                norm=cnn_module_norm,
                causal=causal,
                bias=conv_bias,
                norm_eps=conv_norm_eps,
                conv_inner_factor=conv_inner_factor,
            )

            # The block's pre-norm, like every other one here: WeNet builds it
            # from ``layer_norm_type``.  ``cnn_module_norm`` is the norm *inside*
            # the conv module, after the depthwise conv.  Building this one from
            # it made a ``BatchNorm1d`` of any checkpoint whose yaml omits
            # ``cnn_module_norm`` (WeNet's default is ``batch_norm``): the
            # LayerNorm weights loaded into it and its statistics stayed at init.
            self.norm_conv = get_norm(layer_norm_type)(size, eps=norm_eps)
            self.norm_final = get_norm(layer_norm_type)(size, eps=norm_eps)
        else:
            self.conv_module = None
            self.norm_conv = None
            self.norm_final = None

        # Eligibility for the fused add+LayerNorm fast path: the standard
        # pre-norm macaron+conv Conformer block where every norm folded into is
        # a :class:`~oasr.layers.norm.LayerNorm` (so ``add_layer_norm_residual``
        # applies).  Other configs (post-norm, no macaron/conv, rms/batch norm)
        # use the original per-op path unchanged.
        self._fused_addnorm = (
            _FUSED_ADDNORM_ENABLED
            and self.normalize_before
            and self.feed_forward_macaron is not None
            and self.conv_module is not None
            and all(
                isinstance(n, LayerNorm)
                for n in (self.norm_mha, self.norm_conv, self.norm_ff, self.norm_final)
            )
        )

    def _forward_fused(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        pos_emb: torch.Tensor,
        mask_pad: torch.Tensor,
        att_cache: Union[PagedKVCache, None],
        cnn_cache: torch.Tensor,
        key_lengths: Optional[torch.Tensor] = None,
        layout: Optional[PackedLayout] = None,
    ) -> Tuple[torch.Tensor, Union[PagedKVCache, None], torch.Tensor]:
        """Pre-norm macaron+conv forward with each residual-add folded into the
        following LayerNorm (``LayerNorm.forward_add_residual``: the fused
        ``oasr.add_layer_norm_residual`` kernel on CUDA, its reference elsewhere).

        Bit-identical to :meth:`forward`'s general path: the fused kernel
        computes ``s = residual + ff_scale * sublayer`` and ``LayerNorm(s)`` in
        one launch, returning ``s`` as the carried residual.  Removes the four
        standalone residual adds and the two macaron/FFN scale-muls per layer.
        """
        # Macaron FFN: the first norm has no preceding residual-add to fold, so
        # it stays standalone; its add folds into ``norm_mha``.
        residual = x
        x = self.norm_ff_macaron(x)
        mac_out = self.feed_forward_macaron(x)
        x, residual = self.norm_mha.forward_add_residual(mac_out, residual, self.ff_scale)
        # Self-attention: add folds into ``norm_conv``.
        x_att, new_att_cache = self.self_attn(
            x, mask, pos_emb, att_cache, layout=layout, key_lengths=key_lengths
        )
        x, residual = self.norm_conv.forward_add_residual(x_att, residual, 1.0)
        # Convolution: add folds into ``norm_ff``.
        x_conv, new_cnn_cache = self._convolve(x, mask_pad, cnn_cache, layout)
        x, residual = self.norm_ff.forward_add_residual(x_conv, residual, 1.0)
        # FFN: add folds into ``norm_final`` (the carried residual is no longer
        # needed, so the sum output is discarded).
        ff_out = self.feed_forward(x)
        x, _ = self.norm_final.forward_add_residual(ff_out, residual, self.ff_scale)
        return x, new_att_cache, new_cnn_cache

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        pos_emb: torch.Tensor,
        mask_pad: torch.Tensor = torch.ones((0, 0, 0), dtype=torch.bool),
        att_cache: Union[PagedKVCache, None] = None,
        cnn_cache: torch.Tensor = torch.zeros(0, 0, 0),
        key_lengths: Optional[torch.Tensor] = None,
        layout: Optional[PackedLayout] = None,
    ) -> Tuple[torch.Tensor, Union[PagedKVCache, None], torch.Tensor]:
        """``key_lengths`` (``(B,)`` int32), when the caller knows them, is the
        padding ``mask`` describes, as lengths: offline attention then masks by
        length (see :meth:`RelPositionMultiHeadedAttention.forward`).

        ``layout`` makes ``x`` a packed row (see :meth:`forward_packed`): the
        attention and the convolution then keep each segment to itself, and
        every other step is per frame, the one a padded batch takes."""
        if self._fused_addnorm:
            return self._forward_fused(
                x, mask, pos_emb, mask_pad, att_cache, cnn_cache, key_lengths, layout
            )
        if self.feed_forward_macaron is not None:
            residual = x
            if self.normalize_before:
                x = self.norm_ff_macaron(x)
            x = residual + self.ff_scale * self.feed_forward_macaron(x)
            if not self.normalize_before:
                x = self.norm_ff_macaron(x)
        residual = x
        if self.normalize_before:
            x = self.norm_mha(x)
        x_att, new_att_cache = self.self_attn(
            x, mask, pos_emb, att_cache, layout=layout, key_lengths=key_lengths
        )
        x = residual + x_att
        if not self.normalize_before:
            x = self.norm_mha(x)
        new_cnn_cache = torch.zeros((0, 0, 0), dtype=x.dtype, device=x.device)
        if self.conv_module is not None:
            residual = x
            if self.normalize_before:
                x = self.norm_conv(x)
            x, new_cnn_cache = self._convolve(x, mask_pad, cnn_cache, layout)
            x = residual + x
            if not self.normalize_before:
                x = self.norm_conv(x)
        residual = x
        if self.normalize_before:
            x = self.norm_ff(x)
        x = residual + self.ff_scale * self.feed_forward(x)
        if not self.normalize_before:
            x = self.norm_ff(x)
        if self.conv_module is not None:
            x = self.norm_final(x)
        return x, new_att_cache, new_cnn_cache

    def _convolve(
        self,
        x: torch.Tensor,
        mask_pad: torch.Tensor,
        cnn_cache: torch.Tensor,
        layout: Optional[PackedLayout],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The convolution module, padded or (``layout``) packed; a packed row has no cache."""
        assert self.conv_module is not None
        if layout is None:
            return self.conv_module(x, mask_pad, cnn_cache)
        return self.conv_module.forward_packed(x, layout), cnn_cache

    def forward_packed(
        self,
        x: torch.Tensor,
        pos_emb: torch.Tensor,
        layout: PackedLayout,
    ) -> torch.Tensor:
        """The layer over a packed row ``(1, N, D)``: :meth:`forward` with ``layout``.

        ``pos_emb`` is the positional table's first ``layout.max_seg_len`` rows:
        a segment's positions start at 0, as a row of its own does.
        """
        x, _, _ = self.forward(x, _NO_MASK, pos_emb, layout=layout)
        return x


# -----------------------------------------------------------------------------
# Encoder
# -----------------------------------------------------------------------------


class ConformerEncoder(BaseEncoder):
    """Conformer encoder module."""

    supports_packing = True
    supports_paged_streaming = True
    paged_shared_positions = True

    def __init__(
        self,
        config: ConformerEncoderConfig,
        global_cmvn: Optional[GlobalCMVN] = None,
    ):
        super().__init__()
        self.global_cmvn = global_cmvn
        # What *these weights* can do, not what the class implements: a
        # checkpoint trained without chunked attention is offline-only, and the
        # engine says so at construction instead of streaming it badly.
        self.supports_paged_streaming = bool(config.chunk_trained)
        self._output_size = config.output_size
        # Depthwise-conv left-context kernel for streaming; 1 == no CNN cache.
        self._conv_kernel_size = config.cnn_module_kernel if config.use_cnn_module else 1
        subsampling_cls = _INPUT_LAYER_SUBSAMPLING.get(config.input_layer)
        if subsampling_cls is None:
            raise NotImplementedError(f"input_layer={config.input_layer}")
        # The embed always builds WeNet's ``RelPositionalEncoding``.
        if config.pos_enc_layer_type != "rel_pos":
            raise NotImplementedError(f"pos_enc_layer_type={config.pos_enc_layer_type}")
        self.embed = subsampling_cls(
            config.input_size,
            config.output_size,
            embed_layer_norm=config.embed_layer_norm,
        )
        self.normalize_before = config.normalize_before
        self.final_norm = config.final_norm
        self.after_norm = get_norm(config.layer_norm_type)(config.output_size, eps=config.norm_eps)

        self.encoders = nn.ModuleList(
            [
                ConformerEncoderLayer(
                    config.output_size,
                    normalize_before=config.normalize_before,
                    layer_norm_type=config.layer_norm_type,
                    norm_eps=config.norm_eps,
                    activation_type=config.activation_type,
                    macaron_style=config.macaron_style,
                    linear_units=config.linear_units,
                    use_cnn_module=config.use_cnn_module,
                    cnn_module_kernel=config.cnn_module_kernel,
                    cnn_module_norm=config.cnn_module_norm,
                    causal=config.causal,
                    conv_bias=config.conv_bias,
                    conv_norm_eps=config.conv_norm_eps,
                    conv_inner_factor=config.conv_inner_factor,
                    attention_heads=config.attention_heads,
                    n_kv_head=config.n_kv_head,
                    head_dim=config.head_dim,
                )
                for _ in range(config.num_blocks)
            ]
        )
        # Offline, every layer's ``pos_emb`` is a prefix of the embed's table,
        # so the weights-only half of each one's folded rel-pos term is built
        # once from it (``RelPositionMultiHeadedAttention.bind_position_table``).
        for layer in self.encoders:
            attn = layer.self_attn
            assert isinstance(attn, RelPositionMultiHeadedAttention)
            attn.bind_position_table(self._position_table)
        # The packed forward folds the rel-pos term into the keys, which takes a
        # key head per query head: a grouped-query configuration does not pack.
        self.supports_packing = all(
            layer.self_attn.h_kv == layer.self_attn.h for layer in self.encoders
        )

    def _position_table(self) -> torch.Tensor:
        """The table every layer's offline ``pos_emb`` is a prefix of (see ``__init__``)."""
        return self.embed.pos_enc.pe

    def forward(
        self,
        xs: torch.Tensor,
        xs_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.global_cmvn is not None:
            xs = self.global_cmvn(xs)
        T = xs.size(1)
        masks = make_pad_mask(xs_lens, T).unsqueeze(1)
        xs, pos_emb, masks = self.embed(xs, masks)
        attn_masks = mask_to_bias(masks, xs.dtype)
        # The padding as lengths (``make_pad_mask`` builds a prefix mask, and
        # subsampling keeps it one): attention masks by length rather than
        # adding the bias over every (B, H, T, T) score.
        key_lengths = masks.sum(dim=-1, dtype=torch.int32).view(-1)
        for layer in self.encoders:
            xs, _, _ = layer(xs, attn_masks, pos_emb, masks, key_lengths=key_lengths)
        if self.normalize_before and self.final_norm:
            xs = self.after_norm(xs)
        return xs, masks

    def forward_packed(
        self,
        xs: torch.Tensor,
        xs_lens: torch.Tensor,
        host_lens: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """:meth:`forward` without computing a single padded frame.

        The batch's utterances run as one gapless row (:mod:`.packing`): the
        stem over one input row of them, each starting at a multiple of the
        subsampling rate, then every layer over the ``N`` encoder frames they
        give, with each utterance kept to itself where frames mix.  Returns
        what :meth:`forward` does -- the ``(B, T_out, D)`` hidden, zero past
        each row's length, and the ``(B, 1, T_out)`` mask -- so the head and the
        decoders are unchanged.

        Each utterance gets the per-frame steps a padded row gets, the rel-pos
        term folded at its own positions (as the padded forward's is), and the
        convolution's context at its edges, and reads no other utterance's
        frames.  The values differ from a padded batch's by rounding only -- a
        kernel may be chosen by the row count -- and by a non-causal
        convolution's right edge, which a padded batch reads from its padding
        (see :meth:`ConvolutionModule.forward_packed`).

        ``host_lens`` are ``xs_lens`` on the host, when the caller has them:
        the layout is then built without reading the device.  Without them
        ``xs_lens`` is read back, which waits for all the work queued before it.

        This runs at the batch's own extents.  The engine's packed CUDA graphs
        run :meth:`forward_packed_row` at a fixed capacity instead
        (:class:`~oasr.engine.packed_graph.PackedOfflineGraphs`).
        """
        B, T_in = xs.size(0), xs.size(1)
        if host_lens is None:
            host_lens = [int(t) for t in xs_lens.tolist()]
        layout = self.packed_layout(self.packed_extent(host_lens, T_in), xs.device)
        if layout.num_tokens:
            hidden = layout.unpack(self.forward_packed_row(layout.pack(xs), layout))
        else:
            hidden = xs.new_zeros(B, layout.out_width, self._output_size)
        masks = make_pad_mask(layout.out_lengths, layout.out_width).unsqueeze(1)
        return hidden, masks

    def packed_extent(self, lengths: Sequence[int], input_width: int) -> PackedExtent:
        """The packed shape of rows of ``lengths`` input frames, on the host."""
        embed = self.embed
        return packed_extent(
            lengths, input_width, embed.subsampling_rate, embed.output_frames, embed._conv_specs
        )

    def packed_capacity(self, tokens: int, rows: int, seg_len: int) -> PackedCapacity:
        """Fixed extents for ``tokens`` packed tokens from at most ``rows`` batch rows,
        each segment at most ``seg_len`` tokens long (see :func:`.packing.packed_capacity`)."""
        embed = self.embed
        return packed_capacity(tokens, rows, seg_len, embed.subsampling_rate, embed.output_frames)

    def packed_layout(
        self,
        extent: PackedExtent,
        device: torch.device,
        capacity: Optional[PackedCapacity] = None,
        into: Optional[torch.Tensor] = None,
    ) -> PackedLayout:
        """Lay ``extent`` out, at its own extents or at ``capacity``
        (:func:`.packing.layout_from_extent`)."""
        return layout_from_extent(extent, device, capacity, into)

    def forward_packed_row(self, x: torch.Tensor, layout: PackedLayout) -> torch.Tensor:
        """The encoder over one packed input row: ``(1, F, idim) -> (1, N, D)``.

        ``x`` holds the segments' input frames where ``layout`` puts them
        (``layout.input_index``); every one of the ``layout.num_tokens`` output
        rows is a token of some segment, the batch's first.  The extents are
        the layout's host integers and its index tensors' sizes, never a device
        value, so at a fixed capacity this is what a CUDA graph captures.
        """
        if self.global_cmvn is not None:
            x = self.global_cmvn(x)
        embed = self.embed
        x = embed.subsample(x)[0].index_select(0, layout.stem_index).unsqueeze(0)
        # ``embed.pos_enc(x)`` would build positions for the whole row; a
        # segment's start at 0, so the table's first ``max_seg_len`` serve.
        x = x * embed.pos_enc.xscale
        pos_emb = embed.pos_enc.position_encoding(0, layout.max_seg_len)
        for layer in self.encoders:
            x = layer.forward_packed(x, pos_emb, layout)
        if self.normalize_before and self.final_norm:
            x = self.after_norm(x)
        return x

    # ------------------------------------------------------------------
    # Properties (introspect model dims without importing config)
    # ------------------------------------------------------------------

    @property
    def num_encoder_layers(self) -> int:
        """Number of conformer encoder layers."""
        return len(self.encoders)

    @property
    def n_kv_head(self) -> int:
        """Number of KV attention heads per layer."""
        return self.encoders[0].self_attn.h_kv  # type: ignore[attr-defined]

    @property
    def head_dim(self) -> int:
        """Per-head key/value dimension."""
        return self.encoders[0].self_attn.d_k  # type: ignore[attr-defined]

    @property
    def output_size(self) -> int:
        """Encoder hidden dimension."""
        return self._output_size

    @property
    def conv_kernel_size(self) -> int:
        """Depthwise-conv kernel for streaming left-context; 1 == no CNN cache."""
        return self._conv_kernel_size

    @property
    def subsampling_rate(self) -> int:
        """Total temporal subsampling factor from the input subsampling module."""
        return self.embed.subsampling_rate

    @property
    def right_context(self) -> int:
        """Future input frames the subsampling needs beyond one chunk window."""
        return self.embed.right_context

    # ------------------------------------------------------------------
    # Paged-cache forward
    # ------------------------------------------------------------------

    def forward_chunk_paged(
        self,
        xs: torch.Tensor,
        offset: Union[int, torch.Tensor],
        att_caches: List[PagedKVCache],
        cnn_cache: SlotCnnCache,
        att_mask: torch.Tensor = torch.zeros((0, 0, 0)),
        cache_t1: int = -1,
        *,
        shared_positions: bool = False,
    ) -> torch.Tensor:
        """Forward one chunk using paged KV and slot-indexed CNN caches.

        Both cache families are written **in-place** during this call:

        * K/V for the current chunk are written into the shared block pool by
          :class:`~oasr.layers.attention.RelPositionMultiHeadedAttention` (via
          :meth:`~oasr.cache.PagedKVCache.write_kv_chunk`).
        * CNN left-context is gathered from ``cnn_cache.buffer[slot_ids]`` at
          the top of the encoder and scattered back at the end, so the
          persistent ``CnnCacheManager`` buffer is updated in place.

        The caller is responsible for allocating the next physical KV block
        **before** this call (via ``AttentionCacheManager.prepare_chunk*``)
        and for updating ``cache_seqlens`` **after**.

        Parameters
        ----------
        xs : Tensor
            Chunk input ``(B, chunk_input_frames, mel_dim)``.  ``B`` is the
            number of streams batched in this call.
        offset : int or Tensor
            Encoder-output frame offset(s).  ``int`` is the legacy
            homogeneous case (every stream at the same offset); a 1-D
            ``int Tensor`` of shape ``(B,)`` enables the heterogeneous
            cohort-relaxed batched forward (each stream has its own
            offset and pos_emb).
        att_caches : list[PagedKVCache]
            One :class:`~oasr.layers.attention.PagedKVCache` per encoder
            layer. All items share the **same** ``block_table`` and
            ``cache_seqlens`` tensors; only ``k_cache`` / ``v_cache``
            differ per layer.
        cnn_cache : SlotCnnCache
            Descriptor over the persistent CNN buffer plus the ``(B,)`` int64
            ``slot_ids`` for this batch. The encoder gathers the per-stream
            left-context at the top and scatters the new tails back into the
            buffer at the bottom.
        att_mask : Tensor
            Unused with paged attention (per-stream length is enforced by
            the FlexAttention block-mask built from ``cache.cache_seqlens``).
            Kept for signature compatibility.
        cache_t1 : int
            Maximum cached frames across the batch as a host-side int.
            Required (must be ``>= 0``): sizes the rel-pos embedding
            without a D2H sync on ``cache_seqlens``.
        shared_positions : bool
            The caller's guarantee that every row's keys start at position 0
            (``offset == cache_seqlens``: no stream has evicted history).  One
            ``(1, T_kv, D)`` position table then serves the batch, and each
            layer scores it with one per-head GEMM rather than copying it per
            stream.  The embed still receives ``offset``.

        Returns
        -------
        xs : Tensor
            Encoder output ``(B, chunk_size, hidden_dim)``.
        """
        del att_mask  # paged path uses cache.cache_seqlens for masking

        B = xs.size(0)
        tmp_masks = torch.ones(B, xs.size(1), device=xs.device, dtype=torch.bool).unsqueeze(1)
        if self.global_cmvn is not None:
            xs = self.global_cmvn(xs)
        xs, _, _ = self.embed(xs, tmp_masks, offset)

        chunk_size = xs.size(1)
        assert cache_t1 >= 0, (
            "forward_chunk_paged requires cache_t1 (max cached frames across "
            "the batch) to be provided host-side; the engine tracks each "
            "stream's offset already, so passing -1 would force a D2H sync."
        )
        attention_key_size = cache_t1 + chunk_size

        # Per-stream pos_emb: positions begin at ``offset - cache_seqlens``
        # for each stream, which is non-zero only when the cache has been
        # evicted.  When ``offset`` is an int we know all streams share
        # the same offset → the broadcast (1, T_pos, D) form is used, and so
        # it is when the caller vouches that no stream has evicted any.
        pos_start: Union[int, torch.Tensor]
        if shared_positions:
            pos_start = 0
        elif isinstance(offset, int):
            pos_start = offset - cache_t1
        else:
            # offset: Tensor (B,) on GPU. cache_seqlens: Tensor (B,).
            pos_start = offset - att_caches[0].cache_seqlens.to(offset.dtype)
        pos_emb = self.embed.pos_enc.position_encoding(
            offset=pos_start,
            size=attention_key_size,
        )

        # Every layer writes its chunk at ``cache_seqlens`` through the same
        # block table, so the pool addresses are computed once, not per layer.
        # Inside a captured graph a kernel is ~2-3 us however small, and these
        # were ten of them per layer.
        if att_caches:
            first = att_caches[0]
            write_index = flat_write_index(
                first.block_table, first.cache_seqlens, chunk_size, first.block_size
            )
            # And so are the key lengths each layer attends over.
            key_lens = first.cache_seqlens + chunk_size
            att_caches = [
                dataclasses.replace(c, write_index=write_index, key_lens=key_lens)
                for c in att_caches
            ]

        # Gather the per-stream left-context once at the top, then scatter
        # the per-layer tails back at the end. One batched index_select +
        # one batched index_copy_ per chunk, regardless of layer count.
        cnn_in = cnn_cache.gather()  # (L, B, K-1, H)
        new_cnn_layers: List[torch.Tensor] = []
        for i, layer in enumerate(self.encoders):
            xs, _, new_cnn = layer(
                xs,
                # Padding mask is unused inside the paged self-attn path; pass
                # a zero-dim placeholder.
                torch.zeros((0, 0, 0), dtype=xs.dtype, device=xs.device),
                pos_emb,
                att_cache=att_caches[i],
                cnn_cache=cnn_in[i],
            )
            new_cnn_layers.append(new_cnn)
        cnn_cache.scatter(torch.stack(new_cnn_layers, dim=0))

        if self.normalize_before and self.final_norm:
            xs = self.after_norm(xs)

        return xs


class ConformerModel(BaseAsrModel):
    """Conformer model: encoder + CTC head.

    The offline (:meth:`forward_offline`), sequence-packing
    (:meth:`forward_offline_packed`) and streaming
    (:meth:`forward_chunk_paged`) entry points the engine calls are inherited
    from :class:`~oasr.models.base.BaseAsrModel`; this class only supplies the
    Conformer-specific construction and weight loading.
    """

    def __init__(
        self,
        config: Optional[ConformerModelConfig] = None,
        global_cmvn: Optional[GlobalCMVN] = None,
    ):
        super().__init__()
        self.config = config
        self.encoder = ConformerEncoder(config.encoder, global_cmvn=global_cmvn)
        # Registered under ``ctc`` (not ``head``) so WeNet checkpoint keys
        # ``ctc.ctc_lo.*`` map directly; ``head`` is exposed as a property.
        self.ctc = CTCHead(
            config.vocab_size,
            config.encoder.output_size,
        )
        # U2++ attention-decoder branch (optional; ``decoder.left_decoder.*``
        # checkpoint keys map 1:1).  Used by the ``ctc_aed_rescoring`` decode
        # strategy; CTC stays the default decode path either way.
        if config.decoder is not None:
            self.decoder = BiTransformerDecoder(config.decoder)

    @property
    def head(self) -> CTCHead:
        """The decode-side head (alias for ``self.ctc``)."""
        return self.ctc

    @property
    def default_decode_type(self) -> str:
        """CTC is always the production default; the AED branch (when present)
        is the opt-in ``ctc_aed_rescoring`` capability, never the default."""
        return "ctc"

    @property
    def capabilities(self) -> frozenset:
        if getattr(self, "decoder", None) is not None:
            return frozenset({"ctc", "ctc_aed_rescoring"})
        return frozenset({"ctc"})

    @classmethod
    def from_config(
        cls,
        config: ConformerModelConfig,
        *,
        global_cmvn: Optional[GlobalCMVN] = None,
    ) -> "ConformerModel":
        """Build a (random-weight) ConformerModel from its config."""
        return cls(config, global_cmvn=global_cmvn)

    def forward(
        self,
        input_features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states, _ = self.encoder(input_features, lengths)
        probs = self.ctc(hidden_states)
        return probs

    # Positional-encoding table is rebuilt from config; absent from checkpoints
    # and skipped by the native format.
    _computed_buffer_suffixes = ("pos_enc.pe",)

    def quantization_layout(self) -> QuantLayout:
        """Per block: which norm feeds which GEMM, and how SmoothQuant absorbs ``s``.

        Pre-norm blocks (``normalize_before``) with affine norms fold into the norm
        (``norm_affine``): macaron FFN ``w_1``, the fused QKV, the conv module's
        first pointwise conv (only commuting ops — a zero mask, zero pad and a
        cache ``cat`` of same-domain values — sit between ``norm_conv`` and it;
        the CNN cache then holds smoothed values, which only this encoder reads)
        and FFN ``w_1``.  V folds into ``linear_out`` through attention
        (``v_to_o``).  ``w_2`` (after swish) and ``pointwise_conv2`` (after the
        conv norm and swish) have no producer that can absorb ``s``: they carry a
        runtime smoother.  The subsampling's output projection, ``linear_pos`` (its
        input is the sinusoidal table) and the CTC head stay full precision.  Its
        convolutions are not dense GEMMs: they are quantized only when
        ``module_types`` asks for ``conv2d`` (``oasr quantize --module-types``),
        and then only the dense, int8-aligned one -- the one-channel stem has no
        int8 kernel and is skipped.

        What the forward lets run fused: the pre-norms of the two FFNs and of
        attention feed their GEMM and nothing else (attention reads only its
        input's shape before ``linear_qkv``), so they may emit int8 directly;
        ``norm_conv`` may not (the mask, pad and cache ``cat`` come first).  Each
        FFN is a chain: ``w_1``'s activated output is ``w_2``'s input and nothing
        else's.  The fp subsampling and positional projections are pinned
        batch-invariant when the model is quantized.

        The U2++ attention decoder, when loaded, declares its own groups
        (:meth:`~oasr.models.decoders.transformer_decoder.TransformerDecoder.
        quantization_layout`; its vocabulary heads stay full precision).  Its
        cross-attention ``linear_k`` / ``linear_v`` read the encoder output, which
        the full-precision CTC head reads too: folding their smoothing into
        ``after_norm`` would have to fold it into the CTC head as well, moving
        the production CTC path's rounding for a rescoring-only gain, so that
        group is smoothed at run time instead (one multiply in the quantize).
        """
        groups: List[SmoothGroup] = []
        chains: List[GemmChain] = []
        for i, layer in enumerate(self.encoder.encoders):
            p = f"encoder.encoders.{i}"

            def norm_group(
                norm_name: str, consumer: str, fuse: bool, layer=layer, p=p
            ) -> SmoothGroup:
                norm = getattr(layer, norm_name)
                if layer.normalize_before and isinstance(norm, (LayerNorm, RMSNorm)):
                    return SmoothGroup(f"{p}.{norm_name}", (consumer,), "norm_affine", fuse)
                return SmoothGroup(None, (consumer,), "runtime")

            if layer.feed_forward_macaron is not None:
                ffn = f"{p}.feed_forward_macaron"
                groups.append(norm_group("norm_ff_macaron", f"{ffn}.w_1", True))
                groups.append(SmoothGroup(None, (f"{ffn}.w_2",), "runtime"))
                chains.append(GemmChain(f"{ffn}.w_1", f"{ffn}.w_2"))
            attn = layer.self_attn
            groups.append(norm_group("norm_mha", f"{p}.self_attn.linear_qkv", True))
            q_dim, k_dim, v_dim = attn._qkv_split
            groups.append(
                SmoothGroup(
                    f"{p}.self_attn.linear_qkv",
                    (f"{p}.self_attn.linear_out",),
                    "v_to_o",
                    v_rows=(q_dim + k_dim, q_dim + k_dim + v_dim),
                    heads=(attn.h, attn.h_kv, attn.d_k),
                )
            )
            if layer.conv_module is not None:
                groups.append(norm_group("norm_conv", f"{p}.conv_module.pointwise_conv1", False))
                groups.append(SmoothGroup(None, (f"{p}.conv_module.pointwise_conv2",), "runtime"))
            groups.append(norm_group("norm_ff", f"{p}.feed_forward.w_1", True))
            groups.append(SmoothGroup(None, (f"{p}.feed_forward.w_2",), "runtime"))
            chains.append(GemmChain(f"{p}.feed_forward.w_1", f"{p}.feed_forward.w_2"))
        keep: Tuple[str, ...] = ("encoder.embed.out.*", "*.linear_pos", "ctc.*")
        decoder = getattr(self, "decoder", None)
        if isinstance(decoder, BiTransformerDecoder):
            dec = decoder.quantization_layout("decoder")
            groups.extend(dec.groups)
            chains.extend(dec.chains)
            keep += dec.keep_full_precision
            groups.append(SmoothGroup(None, decoder.cross_attention_inputs("decoder"), "runtime"))
        return QuantLayout(
            groups=tuple(groups),
            keep_full_precision=keep,
            chains=tuple(chains),
            # The fp GEMMs ahead of int8 layers, whose tuned kernels (cuBLAS,
            # split-K, Stream-K) depend on M -- which the int8 rounding after them
            # amplifies into flipped words: the subsampling projection (M = B x T),
            # and the positional projection (M = the padded length, so it depends
            # on which utterances share the batch).
            batch_invariant=("encoder.embed.out.0", "*.linear_pos"),
        )

    def calibration_forward(
        self, features: torch.Tensor, lengths: torch.Tensor, *, tokenizer=None
    ) -> None:
        """Encoder; with the U2++ decoder, one rescoring pass over the CTC best path.

        The decoder is driven the way ``ctc_aed_rescoring`` drives it -- teacher
        forced over a CTC hypothesis, both directions -- with the greedy CTC path
        (blank 0, repeats collapsed) as the one hypothesis.
        """
        del tokenizer
        hidden, out_lengths = self.encode_offline(features, lengths)
        decoder = getattr(self, "decoder", None)
        if not isinstance(decoder, BiTransformerDecoder):
            return
        from ..decoders.transformer_decoder import add_sos_eos, reverse_pad_list

        cfg = decoder.config
        best = self.ctc(hidden).argmax(dim=-1)  # (B, T)
        hyps = []
        for b in range(best.size(0)):
            path = best[b, : int(out_lengths[b])].tolist()
            hyps.append([t for i, t in enumerate(path) if t != 0 and (i == 0 or t != path[i - 1])])
        width = max(1, max(len(h) for h in hyps))
        ys = torch.full((len(hyps), width), -1, dtype=torch.long)
        for b, h in enumerate(hyps):
            if h:
                ys[b, : len(h)] = torch.tensor(h).clamp_max(cfg.vocab_size - 1)
        ys = ys.to(hidden.device)
        ys_lens = (ys != -1).sum(dim=1)
        # WeNet's convention when a config leaves them unset: sos = eos = vocab - 1.
        sos = cfg.sos_id if cfg.sos_id >= 0 else cfg.vocab_size - 1
        eos = cfg.eos_id if cfg.eos_id >= 0 else cfg.vocab_size - 1
        ys_in, _ = add_sos_eos(ys, sos, eos, -1)
        r_ys_in = None
        if decoder.has_reverse:
            r_ys_in, _ = add_sos_eos(reverse_pad_list(ys, ys_lens, -1), sos, eos, -1)
        decoder(hidden, out_lengths, ys_in, ys_lens + 1, r_ys_in)

    def load_weights(
        self,
        state_dict: Mapping[str, torch.Tensor],
        *,
        strict: bool = False,
    ) -> LoadReport:
        """Load a WeNet-format state-dict into this model.

        Keeps the ``encoder.*`` parameters, the ``ctc.ctc_lo.*`` projection
        (widened to this model's 8-aligned vocab by
        :func:`~oasr.models.base.pad_output_projection` when the checkpoint's
        vocab is smaller), and — when this model was built with an AED decoder
        branch (``config.decoder``) — the U2++ ``decoder.*`` weights, mapped
        1:1 (a plain-``transformer`` checkpoint's ``decoder.decoders.*`` keys
        are remapped into ``decoder.left_decoder.*``).  In-module reshaping
        (fused QKV, Conv2d reorder) is handled by the layers'
        ``_load_from_state_dict`` hooks.  ``encoder.embed.pos_enc.pe`` is a
        computed buffer and is expected to be absent from the checkpoint.
        Every non-consumed checkpoint key lands in ``LoadReport.dropped``
        (e.g. ``decoder.*`` on a model configured without the AED branch).
        """
        ctc_keys = ("ctc.ctc_lo.weight", "ctc.ctc_lo.bias")
        load_decoder = getattr(self, "decoder", None) is not None
        sd = {k: v for k, v in state_dict.items() if k.startswith("encoder.")}
        if load_decoder:
            for k, v in state_dict.items():
                if not k.startswith("decoder."):
                    continue
                # WeNet's plain ``transformer`` decoder registers layers as
                # ``decoder.decoders.*``; ours always nests the forward branch
                # under ``left_decoder`` (the bitransformer layout).
                if k.startswith(("decoder.left_decoder.", "decoder.right_decoder.")):
                    sd[k] = v
                else:
                    sd["decoder.left_decoder." + k[len("decoder.") :]] = v
            # The AED branch's output projections are allocated at an aligned
            # width (the raw U2++ vocabulary, 5002, is not 8-aligned and so has
            # no CUTLASS kernel), so widen the checkpoint's to match.  The
            # target is read off the module rather than recomputed from the
            # config, like the CTC head below — it cannot drift from what was
            # actually allocated.
            for branch in ("left_decoder", "right_decoder"):
                sub = getattr(self.decoder, branch, None)
                if sub is not None:
                    pad_output_projection(
                        sd,
                        f"decoder.{branch}.output_layer.",
                        sub.output_layer.weight.shape[0],
                    )
        dropped = [
            k
            for k in state_dict
            if not k.startswith("encoder.")
            and k not in ctc_keys
            and not (load_decoder and k.startswith("decoder."))
        ]

        if "ctc.ctc_lo.weight" in state_dict and "ctc.ctc_lo.bias" in state_dict:
            sd["ctc.ctc_lo.weight"] = state_dict["ctc.ctc_lo.weight"]
            sd["ctc.ctc_lo.bias"] = state_dict["ctc.ctc_lo.bias"]
            # Padding classes get a PAD_LOGIT bias, not 0: at 0 a padding class
            # beats every real one on a frame whose real logits are all negative,
            # and takes probability mass from them on every other frame.
            pad_output_projection(sd, "ctc.ctc_lo.", self.ctc.ctc_lo.weight.shape[0])
        else:
            # An attention-only WeNet checkpoint (no CTC branch) used to die here
            # with a bare KeyError.  Name the missing capability instead — the
            # CTC head stays randomly initialised, and the registry's LoadReport
            # accounting surfaces it via ``missing``.
            raise ValueError(
                "this checkpoint has no CTC branch (`ctc.ctc_lo.*` absent), so it "
                "cannot be loaded as a CTC Conformer. Top-level key prefixes "
                f"present: {sorted({k.split('.')[0] for k in state_dict})}. "
                "Load an attention-only checkpoint with the architecture that "
                "matches its objective."
            )

        missing, unexpected = self.load_state_dict(sd, strict=strict)
        report = LoadReport.build(
            sd, missing, unexpected, dropped, expected_missing={"encoder.embed.pos_enc.pe"}
        )
        if report.missing:
            logger.warning("Unexpected missing keys: %s", report.missing)
        if unexpected:
            logger.warning("Unexpected keys in checkpoint: %s", unexpected)
        return report
