# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Causal 8x depthwise-separable subsampling for the Nemotron encoder.

Stages stay in NHWC; checkpoint projection weights are permuted at load time to
match its flattened ``(frequency, channel)`` order. Invalid time positions are
re-zeroed after every biased convolution so padding cannot become signal.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from oasr.cache.state import StreamStateSpec
from oasr.layers import Conv2d, Conv2dActivation, Linear

from .config import NemotronEncoderConfig

if TYPE_CHECKING:
    from oasr.cache.state import SlotTensor

#: Prefix the per-stage streaming caches are declared and read back under.
SUBSAMPLE_STATE = "subsample"


def _mask_time(x: torch.Tensor, lengths: Optional[torch.Tensor]) -> torch.Tensor:
    """Zero NHWC frames at or past each row's valid length."""
    if lengths is None:
        return x
    keep = torch.arange(x.size(1), device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
    return x * keep[:, :, None, None]


class _CausalPad:
    """Padding geometry shared by every stage: causal in time, both-sides in freq."""

    def __init__(self, kernel: int, stride: int) -> None:
        self.kernel = kernel
        self.stride = stride
        #: ``(left, right)`` on the time axis — NeMo's ``CausalConv2D``.
        self.time = (kernel - 1, stride - 1)
        #: ``(left, right)`` on the frequency axis.
        self.freq = (kernel - 1, stride - 1)

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Pad NHWC ``(B, T, F, C)``: ``F.pad`` counts dims from the last."""
        return F.pad(x, (0, 0, self.freq[0], self.freq[1], self.time[0], self.time[1]))

    def apply_masked(self, x: torch.Tensor, lengths: Optional[torch.Tensor]) -> torch.Tensor:
        """``apply(_mask_time(x, lengths))`` in one pass over ``x``.

        The mask's product is written straight into the interior of the padded
        buffer and only the thin borders are zeroed: the two-step form wrote the
        masked activation and then copied all of it again into ``F.pad``'s
        output -- 2.3 ms of a 64 x 16 s batch's stem output (1.7 GB) on H100.
        The same values: each element is the same ``x * keep`` product.
        """
        b, t, f, c = x.shape
        (tl, tr), (fl, fr) = self.time, self.freq
        out = x.new_empty((b, tl + t + tr, fl + f + fr, c))
        out[:, :tl].zero_()
        out[:, tl + t :].zero_()
        out[:, tl : tl + t, :fl].zero_()
        out[:, tl : tl + t, fl + f :].zero_()
        interior = out[:, tl : tl + t, fl : fl + f]
        if lengths is None:
            interior.copy_(x)
        else:
            keep = torch.arange(t, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
            torch.mul(x, keep[:, :, None, None], out=interior)
        return out

    def apply_freq(self, x: torch.Tensor) -> torch.Tensor:
        """Frequency padding only — the streaming path supplies time context itself."""
        return F.pad(x, (0, 0, self.freq[0], self.freq[1]))

    def out_length(self, lengths: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if lengths is None:
            return None
        return (lengths + self.time[0] + self.time[1] - self.kernel) // self.stride + 1

    # -- streaming ------------------------------------------------------------
    @property
    def stream_left(self) -> int:
        """Cached input frames a streaming chunk needs on its left: ``kernel - 1``.

        **Not** upstream's ``kernel - stride``.  With ``stride > 1`` the number of
        already-seen frames the next output needs is
        ``S - stride * n + kernel - 1`` where ``S`` is the frames seen so far and
        ``n`` the outputs already produced; for ``S`` a multiple of ``stride`` —
        which every chunk is, since the engine's window is a multiple of the total
        subsampling factor — that is exactly ``kernel - 1``, with no first-chunk
        special case.  Upstream keeps ``kernel - stride`` in steady state and adds
        the missing ``stride - 1`` zeros to the *first* chunk only, which shifts
        the stride grid from chunk two onward: measured against its own offline
        pass at ``kernel 3 / stride 2``, chunk 1 matches bit-exactly and everything
        after it diverges by ~3 absolute.  The rule here is bit-exact at every
        chunk length that is a multiple of the stride (verified 2, 4, 8, 16, 32) and
        wrong at every length that is not — which is what
        :meth:`NemotronEncoder.streaming_geometry` enforces up front.
        """
        return self.kernel - 1

    def stream_out_length(self, length: int) -> int:
        """Output frames from ``length`` input frames plus :attr:`stream_left`."""
        return (length + self.stream_left - self.kernel) // self.stride + 1


class NemotronSubsampling(nn.Module):
    """``(B, T, n_mels)`` mel → ``(B, T // 8 + k, hidden_size)`` embeddings."""

    def __init__(self, config: NemotronEncoderConfig) -> None:
        super().__init__()
        channels = config.subsampling_conv_channels
        kernel = config.subsampling_conv_kernel_size
        stride = config.subsampling_conv_stride
        self._pad = _CausalPad(kernel, stride)

        # ReLU folds into the stem's epilogue: the per-stage mask multiplies by
        # 0/1 and ``relu(0) == 0``, so masking before or after the activation is
        # the same function and the fusion is free.
        self.conv_in = Conv2dActivation(
            1, channels, kernel_size=kernel, stride=stride, activation_type="relu"
        )
        self.layers = nn.ModuleList(
            _SubsamplingStage(channels, kernel, stride)
            for _ in range(config.num_subsampling_layers - 1)
        )
        self.linear = Linear(config.subsampling_out_hidden_size, config.hidden_size)

    def forward(
        self, features: torch.Tensor, lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """``features (B, T, n_mels)`` → ``(embeddings (B, T', hidden), lengths)``."""
        x = features.unsqueeze(-1)  # (B, T, F, 1) NHWC, no copy
        x = self.conv_in(self._pad.apply(x))
        lengths = self._pad.out_length(lengths)
        for stage in self.layers:
            # Each stage's input is the previous one's output, masked, then padded.
            x = stage(self._pad.apply_masked(x, lengths))
            lengths = self._pad.out_length(lengths)
        x = _mask_time(x, lengths)
        b, t, f, c = x.shape
        return self.linear(x.reshape(b, t, f * c)), lengths

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    def state_specs(self, num_mel_bins: int, channels: int) -> List[StreamStateSpec]:
        """One :class:`StreamStateSpec` per stage: its last ``kernel - 1`` inputs.

        Shapes are NHWC ``(kernel - 1, freq_bins, channels)`` and are declared
        *pre*-frequency-padding — the freq pad is per-frame zeros on both edges, so
        caching before it and re-padding on the way in is identical arithmetic over
        a smaller buffer.  ``slot_axis = 0`` because there is no layer axis to sit
        in front of: each stage owns its own tensor.
        """
        kernel = self._pad.kernel
        stride = self._pad.stride
        total_pad = (kernel - 1) + (stride - 1)
        specs: List[StreamStateSpec] = []
        bins, chans = num_mel_bins, 1
        for i in range(len(self.layers) + 1):
            specs.append(
                StreamStateSpec(
                    name=f"{SUBSAMPLE_STATE}.{i}",
                    shape=(self._pad.stream_left, bins, chans),
                    slot_axis=0,
                )
            )
            bins = (bins + total_pad - kernel) // stride + 1
            chans = channels
        return specs

    def forward_chunk(
        self, features: torch.Tensor, states: Mapping[str, "SlotTensor"]
    ) -> torch.Tensor:
        """Streaming counterpart of :meth:`forward` — ``(B, T, n_mels)`` → ``(B, T/8, hidden)``.

        Each stage prepends its cached tail instead of zero-padding the time axis,
        then stores this chunk's last ``kernel - 1`` raw input frames.  There is no
        right pad: the ``stride - 1`` frames an offline pass appends belong to the
        end of the utterance, and in a stream they arrive with the next chunk.

        No per-stage length masking either — every row of a streaming chunk is real
        audio for its whole width, which is why the offline path needs the masks and
        this one does not.
        """
        x = features.unsqueeze(-1)  # (B, T, F, 1) NHWC, no copy
        x = self.conv_in(self._stage_input(x, states, 0))  # ReLU fused in the stem
        for i, stage in enumerate(self.layers, start=1):
            x = stage(self._stage_input(x, states, i))
        b, t, f, c = x.shape
        out: torch.Tensor = self.linear(x.reshape(b, t, f * c))
        return out

    def _stage_input(
        self, x: torch.Tensor, states: Mapping[str, "SlotTensor"], stage: int
    ) -> torch.Tensor:
        """Prepend stage ``stage``'s cached tail, store the new one, pad frequency."""
        view = states[f"{SUBSAMPLE_STATE}.{stage}"]
        left = self._pad.stream_left
        cached = view.gather().to(dtype=x.dtype)
        padded = torch.cat([cached, x], dim=1)
        # The new tail comes from the *concatenation*, so a chunk shorter than
        # ``left`` carries part of the old cache forward rather than losing it.
        view.scatter(padded[:, -left:].to(dtype=view.buffer.dtype))
        return self._pad.apply_freq(padded)

    def flatten_order(self) -> Tuple[int, int]:
        """``(channels, freq_bins)`` of the pre-projection flatten.

        Exposed so ``load_weights`` can convert upstream's ``(c, f)`` column
        order into this module's ``(f, c)`` one without re-deriving the shapes.
        """
        channels = self.conv_in.out_channels
        return channels, self.linear.in_features // channels


class _SubsamplingStage(nn.Module):
    """Depthwise stride-2 Conv2d + GEMM-backed 1x1 Conv2d (NHWC)."""

    def __init__(self, channels: int, kernel: int, stride: int) -> None:
        super().__init__()
        self.depthwise_conv = Conv2d(
            channels, channels, kernel_size=kernel, stride=stride, groups=channels
        )
        # ReLU is immediately after this pointwise projection in both offline
        # and streaming paths, so reuse the existing fused Conv2D epilogue.
        self.pointwise_conv = Conv2dActivation(
            channels, channels, kernel_size=1, activation_type="relu"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.pointwise_conv(self.depthwise_conv(x))
        return out


__all__: List[str] = ["SUBSAMPLE_STATE", "NemotronSubsampling"]
