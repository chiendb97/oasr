# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Transducer decode kernels -- ``oasr/functionals/transducer.py``.

``greedy``: three arms decode the same batch on the same model:

* ``cuda``  -- :func:`oasr.transducer_greedy_decode`, the fused one-launch kernel;
* ``graph`` -- the strategy's op-by-op loop replayed from CUDA graphs, 16 steps per
  replay (what served transducer decode before the kernel);
* ``torch`` -- the same loop eager.

Each arm returns its hypotheses as a ``(B, max_len)`` tensor padded with ``-1``,
so ``--refcheck`` compares tokens exactly.  The weights are random, which makes
bit-agreement likely but not guaranteed -- a GEMV's accumulation order can move a
logit by an ulp, and that only matters at a near-tie -- so the ``cuda`` arm is
informational there; ``tests/kernels/test_transducer_greedy.py`` holds the kernel
to exact agreement on data chosen to make every sum exact.

The blank bias is calibrated so that about four steps in five are blank at the
starting state, which is close to what a real BPE transducer does (~0.2 emissions
per encoder frame); the decode's cost is its step count, so a model that emitted
everywhere or nowhere would measure a different workload.

``lstm_greedy``: the same three arms for an LSTM predictor (NeMo's RNN-T,
Nemotron's shapes by default): ``cuda`` is
:func:`oasr.transducer_lstm_greedy_decode`, one cooperative launch over every
SM; ``graph`` and ``torch`` the strategy's loop replayed from CUDA graphs and
eager.  The kernel keeps the loop's rounding points but not its accumulation
orders, so on random weights the ``cuda`` arm is informational;
``tests/kernels/test_transducer_lstm_greedy.py`` holds it to the loop's tokens.

``beam_topk``: one modified-beam-search frame's selection after the joiner --
``cuda`` is :func:`oasr.transducer_beam_topk`, ``torch`` the composition it
replaces in ``beam_search_step`` (float cast, ``log_softmax``, score add,
``topk``, the parent/label split, the window reorder and the masks).  Each arm
returns the new scores, which the kernel reproduces bit for bit.

``beam_decode``: a whole chunk of modified beam search --

* ``cuda``  -- :func:`oasr.transducer_beam_decode`, one launch for every frame
  (a cluster pair per utterance while the batch leaves an SM for each);
* ``graph`` -- the per-frame step replayed from CUDA graphs, 16 frames per
  replay, its selection fused (what served beam search before the kernel);
* ``torch`` -- the per-frame step eager, its selection the torch composition.

Each arm returns the beam's final scores.  ``graph`` and ``torch`` agree bit for
bit (the fused selection is exact); the ``cuda`` arm's GEMVs round differently
from the library GEMMs on random weights, so it is informational --
``tests/kernels/test_transducer_beam_decode.py`` holds it to exact agreement on
data chosen to make every sum exact.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace
from typing import Any, Callable, Dict, List

import torch

from benchmarks.core.driver import Work, params_of

SUBROUTINES = ["greedy", "lstm_greedy", "beam_topk", "beam_decode"]

#: Shapes of the icefall Zipformer transducer (joiner/decoder 512, BPE-500,
#: context 2, group 4).  ``frames`` 250 is a ~10 s utterance at 25 Hz; 16 is a
#: streaming chunk.
DEFAULT_CONFIGS: Dict[str, list] = {
    "greedy": [
        {"batch": 1, "frames": 250, "joiner": 512, "decoder": 512, "vocab": 500},
        {"batch": 16, "frames": 250, "joiner": 512, "decoder": 512, "vocab": 500},
        {"batch": 64, "frames": 250, "joiner": 512, "decoder": 512, "vocab": 500},
        {"batch": 64, "frames": 16, "joiner": 512, "decoder": 512, "vocab": 500},
    ],
    # Nemotron's predictor (2-layer LSTM, hidden 640) and joint (640 -> 13088):
    # ~7 s utterances at 12.5 Hz, up to the rows one launch decodes, and a
    # streaming tick.
    "lstm_greedy": [
        {"batch": 1, "frames": 90, "joiner": 640, "decoder": 640, "vocab": 13088},
        {"batch": 4, "frames": 90, "joiner": 640, "decoder": 640, "vocab": 13088},
        {"batch": 16, "frames": 90, "joiner": 640, "decoder": 640, "vocab": 13088},
        {"batch": 64, "frames": 90, "joiner": 640, "decoder": 640, "vocab": 13088},
        {"batch": 16, "frames": 4, "joiner": 640, "decoder": 640, "vocab": 13088},
        {"batch": 64, "frames": 4, "joiner": 640, "decoder": 640, "vocab": 13088},
    ],
    # A chunk of the icefall transducer's beam search: a ~10 s utterance, a
    # small batch, and a streaming chunk.
    "beam_decode": [
        {"batch": 64, "frames": 256, "joiner": 512, "decoder": 512, "vocab": 500, "beam": 4},
        {"batch": 64, "frames": 256, "joiner": 512, "decoder": 512, "vocab": 500, "beam": 8},
        {"batch": 16, "frames": 256, "joiner": 512, "decoder": 512, "vocab": 500, "beam": 4},
        {"batch": 64, "frames": 16, "joiner": 512, "decoder": 512, "vocab": 500, "beam": 4},
    ],
    # One frame of the icefall transducer's beam (BPE-500, context 2).
    "beam_topk": [
        {"batch": 64, "beam": 4, "vocab": 500, "context": 2},
        {"batch": 64, "beam": 8, "vocab": 500, "context": 2},
        {"batch": 256, "beam": 8, "vocab": 500, "context": 2},
    ],
}

REF_BACKEND = "torch"
TOLERANCES = {
    "greedy": (0.0, 0.0),
    "lstm_greedy": (0.0, 0.0),
    "beam_topk": (0.0, 0.0),
    "beam_decode": (0.0, 0.0),
}
NON_GATING_BACKENDS = frozenset({"cuda"})

_CONTEXT = 2
_GROUP = 4
_MAX_SYM = 10


def parse_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--batch", type=int, default=None, help="Rows decoded together")
    parser.add_argument("--frames", type=int, default=None, help="Encoder frames per row")
    parser.add_argument("--joiner", type=int, default=None, help="Joiner dim")
    parser.add_argument("--decoder", type=int, default=None, help="Predictor dim")
    parser.add_argument("--vocab", type=int, default=None, help="Vocabulary size")
    parser.add_argument("--beam", type=int, default=None, help="Beam size (beam_*)")
    parser.add_argument("--context", type=int, default=None, help="Label window (beam_topk)")


def resolve_configs(args: argparse.Namespace, subroutine: str) -> list:
    if subroutine == "beam_topk":
        beam_dims = (args.batch, args.beam, args.vocab, args.context)
        if all(v is not None for v in beam_dims):
            b, k, v, c = beam_dims
            return [{"batch": b, "beam": k, "vocab": v, "context": c}]
        return DEFAULT_CONFIGS[subroutine]
    if subroutine == "beam_decode":
        dims = (args.batch, args.frames, args.joiner, args.decoder, args.vocab, args.beam)
        if all(v is not None for v in dims):
            keys = ("batch", "frames", "joiner", "decoder", "vocab", "beam")
            return [dict(zip(keys, dims))]
        return DEFAULT_CONFIGS[subroutine]
    dims = (args.batch, args.frames, args.joiner, args.decoder, args.vocab)
    if all(v is not None for v in dims):
        b, t, j, d, v = dims
        return [{"batch": b, "frames": t, "joiner": j, "decoder": d, "vocab": v}]
    return DEFAULT_CONFIGS[subroutine]


def _model(cfg: dict, dtype: torch.dtype):
    from oasr.models.transducer import StatelessDecoder, TransducerJoiner, TransducerModel

    torch.manual_seed(0)
    decoder = StatelessDecoder(
        cfg["vocab"], cfg["decoder"], blank_id=0, context_size=_CONTEXT, conv_group_size=_GROUP
    )
    joiner = TransducerJoiner(cfg["joiner"], cfg["decoder"], cfg["joiner"], cfg["vocab"])
    model = TransducerModel(torch.nn.Identity(), decoder, joiner, blank_id=0)
    return model.to(device="cuda", dtype=dtype).eval()


def _calibrate_blank(model, enc: torch.Tensor) -> None:
    """Bias blank so it wins ~80% of steps (see the module docstring).

    Measured over random label windows, not just the start state: a random-weight
    predictor drifts once it has emitted, and a bias tuned on the start state
    alone let rows emit at the per-frame cap for the rest of the utterance --
    past the kernel's emission buffer, which then (correctly) re-decoded the batch
    on the loop and the arm measured the wrong path.
    """
    joiner, decoder = model.joiner, model.decoder
    gen = torch.Generator(device=enc.device).manual_seed(1)
    with torch.no_grad():
        b, t = enc.size(0), enc.size(1)
        windows = torch.randint(
            1, decoder.vocab_size, (b * t, decoder.context_size), generator=gen, device=enc.device
        )
        dec_proj = joiner.decoder_proj(decoder.predict(windows)).view(b, t, -1)
        logits = joiner(joiner.encoder_proj(enc), dec_proj, project_input=False).float()
        margin = logits[..., 1:].amax(-1) - logits[..., 0]
        joiner.output_linear.bias[0] += torch.quantile(margin.flatten(), 0.8).to(
            joiner.output_linear.bias.dtype
        )


def _padded(hyps: List[List[int]]) -> torch.Tensor:
    width = max([len(h) for h in hyps] + [1])
    out = torch.full((len(hyps), width), -1, dtype=torch.int32)
    for b, h in enumerate(hyps):
        out[b, : len(h)] = torch.tensor(h, dtype=torch.int32)
    return out


def _strategy(model, **cfg: Any):
    from oasr.engine.decode import Detokenizer
    from oasr.engine.decode.transducer import TransducerDecodeStrategy

    config = SimpleNamespace(transducer_max_sym_per_frame=_MAX_SYM, **cfg)
    return TransducerDecodeStrategy(config, Detokenizer(None, None), model)


def _beam_topk_fns(cfg: dict, dtype: torch.dtype) -> Dict[str, Callable[[], Any]]:
    import oasr

    B, k, V, ctx = cfg["batch"], cfg["beam"], cfg["vocab"], cfg["context"]
    gen = torch.Generator(device="cuda").manual_seed(0)
    # The joiner slices a padded projection, so the rows are strided.
    pad = (V + 7) // 8 * 8 + 8
    logits = (torch.randn(B * k, pad, device="cuda", generator=gen) * 3).to(dtype)[:, :V]
    scores = torch.randn(B, k, device="cuda", generator=gen) * 5
    context = torch.randint(0, V, (B, k, ctx), device="cuda", generator=gen)
    active = torch.ones(B, dtype=torch.bool, device="cuda")
    stay = torch.arange(k, device="cuda").expand(B, k)
    blank = 0

    def fused() -> torch.Tensor:
        return oasr.transducer_beam_topk(logits, scores, context, active, blank)[1]

    def composed() -> torch.Tensor:
        log_probs = torch.log_softmax(logits.float(), dim=-1).view(B, k, V)
        total = scores.unsqueeze(-1) + log_probs
        top_scores, top_idx = total.view(B, k * V).topk(k, dim=-1)
        parent = torch.div(top_idx, V, rounding_mode="floor")
        label = top_idx - parent * V
        windows = context.gather(1, parent.unsqueeze(-1).expand(B, k, ctx))
        shifted = torch.cat([windows[:, :, 1:], label.unsqueeze(-1)], dim=2)
        windows = torch.where((label == blank).unsqueeze(-1), windows, shifted)
        keep = active.view(B, 1)
        torch.where(keep.unsqueeze(-1), windows, context)
        torch.where(keep, parent, stay)
        torch.where(keep, label, torch.full_like(label, blank))
        return torch.where(keep, top_scores, scores)

    return {"cuda": fused, "torch": composed}


def _beam_decode_fns(cfg: dict, dtype: torch.dtype) -> Dict[str, Callable[[], Any]]:
    from oasr.engine.beam_graph import BeamLoopGraphCache
    from oasr.engine.decode.transducer_beam import beam_search_history, init_beam_state
    from oasr.functionals.transducer import transducer_beam_decode

    model = _model(cfg, dtype)
    enc = torch.randn(cfg["batch"], cfg["frames"], cfg["joiner"], device="cuda", dtype=dtype)
    _calibrate_blank(model, enc)
    B, k = cfg["batch"], cfg["beam"]
    lengths = torch.full((B,), cfg["frames"], dtype=torch.long, device="cuda")
    beam = init_beam_state(model.decoder, B, k, enc.device)
    with torch.no_grad():
        enc_proj = model.joiner.encoder_proj(enc)
    weights = _strategy(model)._fused_surface()
    if weights is None or not weights.supports_beam(enc_proj, k):
        raise ValueError(f"the fused beam search cannot take this shape: {cfg}")
    graphs = BeamLoopGraphCache(model, unroll=16, fused=True)

    def fused() -> torch.Tensor:
        return transducer_beam_decode(enc_proj, lengths, beam.context, beam.scores, weights)[1]

    def graphed() -> torch.Tensor:
        with torch.no_grad():
            res = graphs.run(enc_proj, lengths, beam.context, beam.scores)
        if res is None:
            raise RuntimeError(f"the graph arm did not replay: {graphs.stats()}")
        return res[1]

    def eager() -> torch.Tensor:
        with torch.no_grad():
            return beam_search_history(
                model, enc_proj, lengths, beam.context, beam.scores, fused=False
            )[1]

    return {"cuda": fused, "graph": graphed, "torch": eager}


def _lstm_model(cfg: dict, dtype: torch.dtype):
    from oasr.models.nemotron.predictor import NemotronRnntJoint, NemotronRnntPredictor
    from oasr.models.transducer import TransducerModel

    torch.manual_seed(0)
    vocab = cfg["vocab"]
    decoder = NemotronRnntPredictor(vocab, cfg["decoder"], num_layers=2, blank_id=vocab - 1)
    joiner = NemotronRnntJoint(cfg["joiner"], cfg["decoder"], vocab)
    model = TransducerModel(torch.nn.Identity(), decoder, joiner, blank_id=vocab - 1)
    with torch.no_grad():
        # Spread the logits: at the default init they sit within ~0.2 of each
        # other across 13k tokens, every step is a near-tie, and the arms'
        # trajectories part at the first ulp of difference.
        joiner.head.weight.mul_(30.0)
    return model.to(device="cuda", dtype=dtype).eval()


def _calibrate_lstm_blank(model, enc: torch.Tensor) -> None:
    """Bias blank so it wins ~7 steps in 10, measured over states the predictor
    reaches after 0..15 random emissions -- the start state alone let a drifting
    random-weight LSTM emit at the per-frame cap (see :func:`_calibrate_blank`)."""
    enc = enc[: max(1, 360 // enc.size(1))]  # 360 frames' logits are 300 MB already
    joiner, decoder = model.joiner, model.decoder
    gen = torch.Generator(device=enc.device).manual_seed(1)
    blank = int(model.blank_id)
    with torch.no_grad():
        B = enc.size(0)
        state = decoder.init_state(B, enc.device)
        projs = []
        emit = torch.ones(B, dtype=torch.bool, device=enc.device)
        for _ in range(16):
            projs.append(joiner.decoder_proj(decoder.predict(state)))
            tok = torch.randint(0, blank, (B,), generator=gen, device=enc.device)
            state = decoder.advance(state, tok, emit)
        dec_proj = torch.stack(projs, dim=1)  # (B, S, J)
        enc_proj = joiner.encoder_proj(enc)  # (B, T, J)
        logits = joiner(
            enc_proj[:, :, None], dec_proj[:, None], project_input=False
        ).float()  # (B, T, S, V)
        others = torch.cat([logits[..., :blank], logits[..., blank + 1 :]], dim=-1)
        margin = others.amax(-1) - logits[..., blank]
        joiner.head.bias[blank] += torch.quantile(margin.flatten().float(), 0.7).to(
            joiner.head.bias.dtype
        )


def _lstm_greedy_fns(cfg: dict, dtype: torch.dtype) -> Dict[str, Callable[[], Any]]:
    model = _lstm_model(cfg, dtype)
    enc = torch.randn(cfg["batch"], cfg["frames"], cfg["joiner"], device="cuda", dtype=dtype)
    _calibrate_lstm_blank(model, enc)
    lengths = torch.full((cfg["batch"],), cfg["frames"], dtype=torch.long, device="cuda")
    # A random predictor does not move past the token it just emitted, so a frame that
    # emits at all emits up to the cap.  At the default ten that is two tokens a frame, and
    # more in a row than the kernel's buffer holds; at two it is ~0.6, as on read speech.
    cap = {"max_sym_per_frame": 2}
    eager = _strategy(model, decode_options={"fused": False, **cap})
    graphed = _strategy(
        model,
        use_cuda_graphs=True,
        use_transducer_cuda_graphs=True,
        decode_options={"fused": False, **cap},
    )
    fused = _strategy(model, decode_options=cap)

    def run(strat) -> torch.Tensor:
        state, dec_proj = strat._init_state(cfg["batch"], enc.device)
        with torch.no_grad():
            hyps, _, _, _ = strat._greedy_loop(enc, lengths, state, dec_proj)
        return _padded(hyps)

    def run_fused() -> torch.Tensor:
        before = dict(fused.fused_stats)
        out = run(fused)
        if fused.fused_stats["hits"] == before["hits"] or (
            fused.fused_stats["overflows"] != before["overflows"]
        ):
            raise RuntimeError(f"fused LSTM decode did not serve this batch: {fused.fused_stats}")
        return out

    return {"cuda": run_fused, "graph": lambda: run(graphed), "torch": lambda: run(eager)}


def build_fns(
    subroutine: str, cfg: dict, dtype: torch.dtype, args: argparse.Namespace
) -> Dict[str, Callable[[], Any]]:
    if dtype not in (torch.float16, torch.bfloat16):
        # The strategy would quietly run its loop in the ``cuda`` arm instead.
        raise ValueError("the fused transducer decode is half precision only (--dtype)")
    if subroutine == "beam_topk":
        return _beam_topk_fns(cfg, dtype)
    if subroutine == "beam_decode":
        return _beam_decode_fns(cfg, dtype)
    if subroutine == "lstm_greedy":
        return _lstm_greedy_fns(cfg, dtype)
    model = _model(cfg, dtype)
    enc = torch.randn(cfg["batch"], cfg["frames"], cfg["joiner"], device="cuda", dtype=dtype)
    _calibrate_blank(model, enc)
    lengths = torch.full((cfg["batch"],), cfg["frames"], dtype=torch.long, device="cuda")

    eager = _strategy(model, decode_options={"fused": False})
    graphed = _strategy(
        model,
        use_cuda_graphs=True,
        use_transducer_cuda_graphs=True,
        decode_options={"fused": False},
    )
    fused = _strategy(model)

    def run(strat) -> torch.Tensor:
        state, dec_proj = strat._init_state(cfg["batch"], enc.device)
        with torch.no_grad():
            hyps, _, _, _ = strat._greedy_loop(enc, lengths, state, dec_proj)
        return _padded(hyps)

    def run_fused() -> torch.Tensor:
        before = dict(fused.fused_stats)
        out = run(fused)
        # The strategy falls back to its loop rather than fail; a benchmark arm
        # that did so would report the loop's time under the kernel's name.
        if fused.fused_stats["hits"] == before["hits"] or (
            fused.fused_stats["overflows"] != before["overflows"]
        ):
            raise RuntimeError(f"fused decode did not serve this batch: {fused.fused_stats}")
        return out

    return {"cuda": run_fused, "graph": lambda: run(graphed), "torch": lambda: run(eager)}


def describe(subroutine: str, cfg: dict, dtype: torch.dtype) -> Work:
    if subroutine == "beam_topk":
        b, k, v, c = cfg["batch"], cfg["beam"], cfg["vocab"], cfg["context"]
        # The kernel reads the logits once; everything else is (B, k)-sized.
        return Work(
            shape=f"B={b} k={k} V={v} ctx={c}",
            params=params_of(cfg),
            bytes=b * k * v * torch.finfo(dtype).bits // 8,
        )
    b, t, j, d, v = cfg["batch"], cfg["frames"], cfg["joiner"], cfg["decoder"], cfg["vocab"]
    # A step is latency-bound, not FLOP- or byte-bound (the joiner head is
    # re-read every step); report the shape only.
    beam = f" k={cfg['beam']}" if subroutine == "beam_decode" else ""
    return Work(shape=f"B={b} T={t}{beam} J={j} D={d} V={v}", params=params_of(cfg))
