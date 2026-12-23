# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""A transducer whose greedy-decode arithmetic is exact, for bit-level oracles.

The fused greedy-decode kernel and the strategy's op-by-op loop cannot agree bit
for bit on arbitrary weights: the kernel's GEMVs accumulate in a different order
than the library GEMMs the loop calls.  These builders choose data that makes
every sum exact instead -- integer encoder frames, weights in ``{-1, 0, 1}``, an
identity ``encoder_proj`` -- so the joiner input is ``act(integer)``: for
``tanh`` one of a handful of half-precision values, all multiples of ``2**-8``;
for ReLU an integer.  Every partial sum in either path is then exactly
representable in fp32, any accumulation order gives the same logits, and a test
can demand identical tokens, frames and final predictor state.

An LSTM predictor leaves no such data -- its sigmoids and tanhs round -- so
:class:`ScriptedRnnt` takes the other way to an oracle that needs no decode: a
model whose transcript is written into its input, by margins no rounding reaches.

Both the kernel tests (``tests/kernels``) and the decode-strategy tests
(``tests/decoders``) build on it, which is why it lives here.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Iterator, List, Optional, Sequence, Tuple

import torch

__all__ = [
    "BLANK",
    "DEC_DIM",
    "JOINER_DIM",
    "VOCAB",
    "ScriptedRnnt",
    "exact_projections",
    "exact_transducer",
    "integer_frames",
    "transducer_strategy",
]

JOINER_DIM = DEC_DIM = 64
VOCAB = 37
BLANK = 0


def _relu_joiner_cls():
    from oasr.layers import Relu
    from oasr.models.decoders.base import AdditiveJoinerTensors
    from oasr.models.transducer import TransducerJoiner

    class ReluJoiner(TransducerJoiner):
        """The icefall joiner with ReLU in place of tanh -- the kernel's other activation."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.tanh = Relu()

        def additive_tensors(self) -> AdditiveJoinerTensors:
            t = super().additive_tensors()
            return AdditiveJoinerTensors(
                output_weight=t.output_weight,
                output_bias=t.output_bias,
                vocab_size=t.vocab_size,
                activation="relu",
                decoder_proj_weight=t.decoder_proj_weight,
                decoder_proj_bias=t.decoder_proj_bias,
            )

    return ReluJoiner


def _ternary(shape, gen: torch.Generator) -> torch.Tensor:
    return torch.randint(-1, 2, shape, generator=gen).float()


def exact_transducer(
    dtype: torch.dtype,
    *,
    context: int = 2,
    group: int = 4,
    activation: str = "tanh",
    seed: int = 0,
    blank_bias: Optional[float] = None,
    device: str = "cuda",
    joiner_dim: int = JOINER_DIM,
    dec_dim: int = DEC_DIM,
    vocab: int = VOCAB,
):
    """A :class:`~oasr.models.transducer.TransducerModel` with exact decode arithmetic.

    ``blank_bias`` makes blanks common enough that rows both emit and advance,
    which is what exercises the bookkeeping; its default is sized to the
    activation (``tanh`` bounds the joiner input to [-1, 1], ReLU does not, and
    its logits run about twice as large on this data).

    The dimensions default to the small model every test shares; larger ones
    stay exact while every partial sum fits fp32's 24 bits (a joiner dim of a
    few thousand), which is what lets a test reach a kernel's multi-pass and
    shared-memory boundaries.
    """
    from oasr.models.transducer import StatelessDecoder, TransducerJoiner, TransducerModel

    if blank_bias is None:
        blank_bias = 10.0 if activation == "tanh" else 22.0
    gen = torch.Generator().manual_seed(seed)
    decoder = StatelessDecoder(
        vocab, dec_dim, blank_id=BLANK, context_size=context, conv_group_size=group
    )
    joiner_cls = _relu_joiner_cls() if activation == "relu" else TransducerJoiner
    joiner = joiner_cls(joiner_dim, dec_dim, joiner_dim, vocab)
    with torch.no_grad():
        # Blank's row stays nonzero, as icefall's Zipformer predictors learn it: a
        # zero row would make the start window's -1 slots indistinguishable from
        # blank ones, and an oracle could not see which one a kernel embedded.
        decoder.embedding.weight.copy_(_ternary(decoder.embedding.weight.shape, gen))
        if context > 1:
            decoder.conv.weight.copy_(_ternary(decoder.conv.weight.shape, gen))
        joiner.encoder_proj.weight.copy_(torch.eye(joiner_dim))
        joiner.encoder_proj.bias.zero_()
        joiner.decoder_proj.weight.copy_(_ternary(joiner.decoder_proj.weight.shape, gen))
        joiner.decoder_proj.bias.copy_(_ternary(joiner.decoder_proj.bias.shape, gen))
        joiner.output_linear.weight.copy_(_ternary(joiner.output_linear.weight.shape, gen))
        joiner.output_linear.bias.copy_(_ternary(joiner.output_linear.bias.shape, gen) / 4)
        joiner.output_linear.bias[BLANK] += blank_bias
    model = TransducerModel(torch.nn.Identity(), decoder, joiner, blank_id=BLANK)
    return model.to(device=device, dtype=dtype).eval()


@contextmanager
def exact_projections(model) -> Iterator[None]:
    """The joiner's output head and decoder projection in float64, rounded once.

    Exact data is not enough for an oracle built on the library GEMMs: at some
    shapes they split K and round each split's partial sum to the activation
    dtype (a 1024-wide K at M = 24 lands 0.5 off; torch's cuBLAS path allows
    the same reduced-precision reduction by default).  Inside this block the two
    projections a decode step runs are what one fp32 accumulator gives on this
    data, whatever the shape.
    """
    mods = (model.joiner.output_linear, model.joiner.decoder_proj)

    def exact(mod):
        def forward(x):
            y = x.double() @ mod.weight.double().t()
            if mod.bias is not None:
                y = y + mod.bias.double()
            return y.to(x.dtype)

        return forward

    for mod in mods:
        mod.forward = exact(mod)
    try:
        yield
    finally:
        for mod in mods:
            del mod.forward


def integer_frames(
    batch: int,
    frames: int,
    dtype: torch.dtype,
    *,
    seed: int = 1,
    device: str = "cuda",
    dim: int = JOINER_DIM,
) -> torch.Tensor:
    """``(batch, frames, dim)`` encoder output with values in ``{-2..2}``."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(-2, 3, (batch, frames, dim), generator=gen).to(device=device, dtype=dtype)


class ScriptedRnnt:
    """A NeMo-style RNN-T (LSTM predictor, additive ReLU joint) that reads a script.

    A label is a random half of the joiner's dims.  A frame that carries one is 1 on
    its dims and 0 elsewhere, a silent frame 0 everywhere; a label's head row is +0.1
    on its dims and -0.1 elsewhere; blank is a constant.  The LSTM hands the last
    emitted label's dims to the decoder projection, which takes them out of the frame.
    So a frame emits its label unless that was also the last one emitted, and
    anything else is blank: 16 or more against 10 for blank and 8 for any other
    label.  Noise on every weight and frame, small against those margins, makes all of
    them count towards the state the decode carries.

    The dims default to Nemotron's, which is what reaches a kernel's multi-pass,
    streaming and shared-memory boundaries.
    """

    def __init__(
        self,
        dtype: torch.dtype,
        *,
        vocab: int = 13088,
        dim: int = 640,
        layers: int = 2,
        seed: int = 0,
        device: str = "cuda",
    ) -> None:
        from oasr.models.nemotron.predictor import NemotronRnntJoint, NemotronRnntPredictor
        from oasr.models.transducer import TransducerModel

        self.dtype, self.vocab, self.dim, self.layers = dtype, vocab, dim, layers
        self.blank = vocab - 1
        self._gen = torch.Generator(device=device).manual_seed(seed)
        self.device = torch.device(device)
        # (V, J) in {0, 1}; blank has no dims of its own.
        self.codes = (self._noise(vocab, dim, 1.0) > 0).float()
        self.codes[self.blank] = 0.0
        decoder = NemotronRnntPredictor(vocab, dim, layers, blank_id=self.blank).to(device)
        joiner = NemotronRnntJoint(dim, dim, vocab).to(device)
        eye = torch.eye(dim, device=device)
        with torch.no_grad():
            decoder.embedding.weight.copy_(2 * self.codes - 1)
            for layer in range(layers):
                # c = 0.12 c + tanh(3 x), h = tanh(c): the sign of the input, and a
                # trace of the labels before.
                ih = torch.cat([0 * eye, 0 * eye, 3 * eye, 0 * eye])
                gates = torch.tensor([6.0, -2.0, 0.0, 6.0], device=device)  # i, f, g, o
                lstm = decoder.lstm
                getattr(lstm, f"weight_ih_l{layer}").copy_(ih + self._noise(4 * dim, dim, 0.02))
                getattr(lstm, f"weight_hh_l{layer}").copy_(self._noise(4 * dim, dim, 0.02))
                getattr(lstm, f"bias_ih_l{layer}").copy_(gates.repeat_interleave(dim))
                getattr(lstm, f"bias_hh_l{layer}").copy_(self._noise(4 * dim, 1, 0.02)[:, 0])
            # h is +-0.76: -1.5 on the last label's dims, 0 elsewhere.
            joiner.decoder_proj.weight.copy_(-eye + self._noise(dim, dim, 0.002))
            joiner.decoder_proj.bias.fill_(-0.75)
            joiner.encoder_proj.weight.copy_(eye)
            joiner.encoder_proj.bias.zero_()
            head = 0.1 * (2 * self.codes - 1) + self._noise(vocab, dim, 0.002)
            head[self.blank] = 0.0
            joiner.head.weight[:vocab].copy_(head)
            joiner.head.bias[:vocab] = 0.0
            joiner.head.bias[self.blank] = 10.0
        model = TransducerModel(torch.nn.Identity(), decoder, joiner, blank_id=self.blank)
        self.model = model.to(device=device, dtype=dtype).eval()

    def _noise(self, rows: int, cols: int, scale: float) -> torch.Tensor:
        return scale * torch.randn(rows, cols, generator=self._gen, device=self.device)

    def script(self, batch: int, frames: int, density: float = 0.25) -> torch.Tensor:
        """``(batch, frames)`` labels, -1 where silent; now and then a label repeats."""
        kw: Any = {"generator": self._gen, "device": self.device}
        labels = torch.randint(0, self.blank, (batch, frames), **kw)
        again = torch.rand(batch, frames, **kw) < 0.2
        labels = torch.where(again, labels[:, :1], labels)
        return labels.masked_fill(torch.rand(batch, frames, **kw) >= density, -1)

    def frames(self, script: torch.Tensor) -> torch.Tensor:
        """The encoder output that carries ``script``: ``(batch, frames, dim)``."""
        said = (script >= 0).unsqueeze(-1)
        enc = self.codes[script.clamp(min=0)] * said
        noise = 0.05 * torch.randn(enc.shape, generator=self._gen, device=self.device)
        return (enc + noise).to(self.dtype)

    @staticmethod
    def transcript(
        script: torch.Tensor, lengths: Sequence[int]
    ) -> Tuple[List[List[int]], List[List[int]]]:
        """``(tokens, frames)`` of every row's emissions, read off the script."""
        tokens: List[List[int]] = []
        frames: List[List[int]] = []
        for row, n in zip(script.tolist(), lengths):
            tokens.append([])
            frames.append([])
            for t, label in enumerate(row[: max(0, n)]):
                if label >= 0 and tokens[-1][-1:] != [label]:
                    tokens[-1].append(label)
                    frames[-1].append(t)
        return tokens, frames


def transducer_strategy(model, *, max_sym: int = 3, partial_interval: int = 1, **options: Any):
    """A :class:`~oasr.engine.decode.transducer.TransducerDecodeStrategy` over ``model``.

    No CUDA graphs (the config carries no ``use_cuda_graphs``), so the op-by-op
    loop it falls back to is the eager one -- the oracle the fused kernel is held
    to.  ``options`` are decode options (``fused=False`` and so on).
    """
    from oasr.engine.decode import Detokenizer
    from oasr.engine.decode.transducer import TransducerDecodeStrategy

    cfg = SimpleNamespace(
        transducer_max_sym_per_frame=max_sym,
        partial_decode_interval=partial_interval,
        decode_options=dict(options),
    )
    return TransducerDecodeStrategy(cfg, Detokenizer(None, None), model)
