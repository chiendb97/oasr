# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""``oasr.transducer_lstm_greedy_decode`` (``include/oasr/transducer/lstm_greedy.cuh``).

One oracle is :class:`~oasr.engine.decode.transducer.TransducerDecodeStrategy`'s
op-by-op loop on a tiny NeMo-style model (an LSTM predictor and an additive ReLU
joint).  The kernel keeps every rounding point of that loop but not the library
kernels' accumulation orders, so the two agree to the bit only where every sum is
exact.  They are held to agreement where it matters instead: the head's weights
are scaled until no decision sits near a tie, so **tokens and frames must be
identical**, and the carried state is compared within rounding.  The other needs no
decode at all: :class:`helpers.transducer.ScriptedRnnt`, at Nemotron's own dims,
transcribes a script.

What the kernel owns outright is exact.  A dot product is accumulated in a fixed
order, so a row's result does not depend on the rows that share its batch, on how
many CTAs ran it, on how many frames a round evaluates or on what shared memory
holds -- which is what lets one GPU run every other GPU's plan, and the code of another
architecture, and demand the same bits -- and decoding in chunks carries the state bit
for bit.
"""

from __future__ import annotations

import time

import pytest
import torch
from helpers.transducer import ScriptedRnnt, transducer_strategy
from torch import nn

import oasr.functionals.transducer as transducer_fn
from oasr.functionals.transducer import (
    LSTM_GREEDY_MAX_ROWS,
    LSTM_GREEDY_MAX_VOCAB,
    LstmGreedyResult,
    LstmGreedyWeights,
    lstm_greedy_plan,
    transducer_lstm_greedy_decode,
)
from oasr.jit.arch_facts import DRIVER_SMEM_RESERVE
from oasr.jit.core import _get_target_sm
from oasr.jit.transducer import gen_transducer_lstm_module

pytestmark = pytest.mark.cuda

VOCAB, ENC, HIDDEN, LAYERS, BLANK = 37, 24, 32, 2, 0

#: GPUs of every architecture OASR serves: SMs, and the shared memory a block may ask
#: for.  A launch's plan is a function of these two and the model's sizes.
GPUS = {
    "sm75-T4": (40, 64 * 1024),
    "sm80-A100": (108, 166912),
    "sm86-A10G": (80, 101376),
    "sm89-L4": (58, 101376),
    "sm89-L40S": (142, 101376),
    "sm90-H100": (132, 232448),
    "sm100-B200": (148, 232448),
    "sm120-RTX5090": (170, 101376),
    "sm120-PRO6000": (188, 101376),
}
#: What of it the kernel's own arrays take, with a little to spare.
STATIC_SMEM = 6656


def _model(dtype, *, seed=7, layers=LAYERS, blank_bias=None):
    """A tiny NeMo-style transducer whose logits are far apart (scale 6)."""
    from oasr.models.nemotron.predictor import NemotronRnntJoint, NemotronRnntPredictor
    from oasr.models.transducer import TransducerModel

    torch.manual_seed(seed)
    decoder = NemotronRnntPredictor(
        vocab_size=VOCAB, hidden_size=HIDDEN, num_layers=layers, blank_id=BLANK
    )
    joiner = NemotronRnntJoint(ENC, HIDDEN, VOCAB)
    with torch.no_grad():
        joiner.head.weight.mul_(6.0)
        # Blank a little ahead, so rows both emit and advance.
        joiner.head.bias[BLANK] += 4.0 if blank_bias is None else blank_bias
    model = TransducerModel(nn.Identity(), decoder, joiner, blank_id=BLANK).eval()
    return model.to(device="cuda", dtype=dtype)


def _weights(model) -> LstmGreedyWeights:
    pred = model.decoder.recurrent_tensors()
    join = model.joiner.additive_tensors()
    return LstmGreedyWeights.prepare(
        embedding=pred.embedding,
        weight_ih=pred.weight_ih,
        weight_hh=pred.weight_hh,
        bias_ih=pred.bias_ih,
        bias_hh=pred.bias_hh,
        decoder_proj_weight=join.decoder_proj_weight,
        decoder_proj_bias=join.decoder_proj_bias,
        output_weight=join.output_weight,
        output_bias=join.output_bias,
        vocab=join.vocab_size,
        blank=pred.blank_id,
    )


def _enc(B, T, dtype, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(B, T, ENC, device="cuda", generator=g).to(dtype)


def _loop(model, enc, lengths, max_sym=3):
    """The op-by-op loop: (hyps, frames, (out, h, c), dec_proj)."""
    strat = transducer_strategy(model, max_sym=max_sym, fused=False)
    state, dec_proj = strat._init_state(enc.size(0), enc.device)
    with torch.no_grad():
        hyps, marks, state, dec_proj = strat._greedy_loop(enc, lengths, state, dec_proj, track=True)
    return hyps, [[f for f, _ in row] for row in marks], state, dec_proj


def _fused(model, enc, lengths, max_sym=3, **kwargs) -> LstmGreedyResult:
    strat = transducer_strategy(model, max_sym=max_sym, fused=False)
    (_out, h, c), dec_proj = strat._init_state(enc.size(0), enc.device)
    with torch.no_grad():
        res = transducer_lstm_greedy_decode(
            model.joiner.encoder_proj(enc),
            lengths,
            h,
            c,
            dec_proj,
            _weights(model),
            max_sym=max_sym,
            **kwargs,
        )
    torch.cuda.synchronize()
    return res


def _rows(res: LstmGreedyResult):
    counts = res.counts.tolist()
    hyps = [res.tokens[b, :n].tolist() for b, n in enumerate(counts)]
    frames = [res.frames[b, :n].tolist() for b, n in enumerate(counts)]
    return hyps, frames


@pytest.fixture(params=[torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def half(request) -> torch.dtype:
    if request.param == torch.bfloat16 and torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("this GPU's tensor cores have no bf16")
    return request.param


def _dynamic_smem(gpu: str) -> int:
    return GPUS[gpu][1] - DRIVER_SMEM_RESERVE - STATIC_SMEM


def _decode(model, enc, lengths, **kwargs) -> LstmGreedyResult:
    """:func:`_fused` at a strategy's own cap on the symbols of a frame."""
    return _fused(model, enc, lengths, max_sym=10, **kwargs)


def _assert_identical(a: LstmGreedyResult, b: LstmGreedyResult):
    assert _rows(a) == _rows(b)
    assert torch.equal(a.counts, b.counts)
    assert torch.equal(a.h, b.h) and torch.equal(a.c, b.c)
    assert torch.equal(a.dec_proj, b.dec_proj)


class TestMatchesOpByOpLoop:
    @pytest.mark.parametrize("lengths", [[30], [30, 21], [30, 0, 12], [30, 21, 1, 30]])
    def test_tokens_frames_and_state(self, half, lengths):
        model = _model(half)
        enc = _enc(len(lengths), max(lengths), half)
        lens = torch.tensor(lengths, device="cuda")
        hyps, frames, (out, h, c), dec_proj = _loop(model, enc, lens)
        res = _fused(model, enc, lens)
        assert _rows(res) == (hyps, frames)
        # The state took the same tokens through the same rounding points; only
        # the dot products' summation order differs.
        tol = (
            {"atol": 2e-2, "rtol": 2e-2} if half == torch.bfloat16 else {"atol": 2e-3, "rtol": 2e-3}
        )
        torch.testing.assert_close(res.h, h, **tol)
        torch.testing.assert_close(res.c, c, **tol)
        torch.testing.assert_close(res.dec_proj, dec_proj, **tol)
        torch.testing.assert_close(res.h[-1], out, **tol)
        # Both branches: frames that emit and frames that do not.
        emitted = sum(len(set(f)) for f in frames)
        assert 0 < emitted < sum(lengths)

    def test_one_layer(self):
        model = _model(torch.float16, layers=1, seed=3)
        enc = _enc(2, 25, torch.float16, seed=3)
        lens = torch.tensor([25, 18], device="cuda")
        hyps, frames, _, _ = _loop(model, enc, lens)
        assert _rows(_fused(model, enc, lens)) == (hyps, frames)

    def test_max_sym_caps_emissions_per_frame(self):
        model = _model(torch.float16, blank_bias=-80.0)  # never blank
        enc = _enc(2, 9, torch.float16)
        lens = torch.tensor([9, 4], device="cuda")
        res = _fused(model, enc, lens, max_sym=3)
        assert res.counts.tolist() == [27, 12]
        hyps, frames, _, _ = _loop(model, enc, lens, max_sym=3)
        assert _rows(res) == (hyps, frames)
        for bad in (0, 2**31):
            with pytest.raises(ValueError, match="max_sym"):
                _fused(model, enc, lens, max_sym=bad)


@pytest.fixture(scope="module")
def scripted() -> ScriptedRnnt:
    return ScriptedRnnt(torch.float16)


class TestReadsItsScript:
    """Nemotron's dims, against a transcript no decode produced."""

    @pytest.mark.parametrize("batch", [1, 7, 16, 33, 64, LSTM_GREEDY_MAX_ROWS + 6])
    def test_tokens_frames_and_state(self, half, batch):
        """Any width, a wide batch in several launches; ragged, empty rows included."""
        rnnt = ScriptedRnnt(half, seed=batch)
        T = 48
        script = rnnt.script(batch, T)
        lengths = [T] + [(7 * b) % T for b in range(batch - 1)]
        enc, lens = rnnt.frames(script), torch.tensor(lengths, device="cuda")
        res = _decode(rnnt.model, enc, lens)
        assert _rows(res) == rnnt.transcript(script, lengths)
        # The labels depend on a handful of weights each, the state on all of them.
        _, _, (_out, h, c), dec_proj = _loop(rnnt.model, enc, lens, max_sym=10)
        atol = 4e-3 if half == torch.float16 else 3e-2
        torch.testing.assert_close(res.h, h, atol=atol, rtol=0)
        torch.testing.assert_close(res.c, c, atol=atol, rtol=0)
        torch.testing.assert_close(res.dec_proj, dec_proj, atol=2 * atol, rtol=0)

    def test_a_streaming_tick(self, scripted):
        """Four frames a row, state carried from tick to tick."""
        rnnt, B, T = scripted, 24, 40
        script = rnnt.script(B, T)
        enc = rnnt.frames(script)
        strat = transducer_strategy(rnnt.model, fused=False)
        (_out, h, c), dec_proj = strat._init_state(B, enc.device)
        weights, hyps = _weights(rnnt.model), [[] for _ in range(B)]
        with torch.no_grad():
            enc_proj = rnnt.model.joiner.encoder_proj(enc)
            for t in range(0, T, 4):
                part = transducer_lstm_greedy_decode(
                    enc_proj[:, t : t + 4],
                    torch.full((B,), 4, device="cuda"),
                    h,
                    c,
                    dec_proj,
                    weights,
                    max_sym=10,
                )
                for hyp, new in zip(hyps, _rows(part)[0]):
                    hyp += new
                _out, h, c = part.state
                dec_proj = part.dec_proj
        assert hyps == rnnt.transcript(script, [T] * B)[0]


class TestEveryGpusPlan:
    """A launch is planned from the GPU's SMs and shared memory, so any GPU's plan can
    be read, and (its CTAs permitting) run, on this one."""

    @pytest.mark.parametrize("track", [False, True], ids=["plain", "posteriors"])
    @pytest.mark.parametrize("batch", [1, 4, 16, LSTM_GREEDY_MAX_ROWS])
    @pytest.mark.parametrize("gpu", GPUS)
    def test_it_fits_nemotron(self, gpu, batch, track):
        sms, _ = GPUS[gpu]
        smem = _dynamic_smem(gpu)
        plan = lstm_greedy_plan(batch, 640, 2, 640, 13088, track=track, sms=sms, smem=smem)
        if gpu == "sm75-T4" and batch == LSTM_GREEDY_MAX_ROWS and track:
            # The one that does not: such a batch takes narrower launches.
            assert plan is None
            batch //= 2
            plan = lstm_greedy_plan(batch, 640, 2, 640, 13088, track=track, sms=sms, smem=smem)
        assert plan is not None
        assert plan.grid == sms
        assert plan.slots % 8 == 0 and plan.slots >= batch
        assert plan.ring >= 40 * 1024
        assert 0 <= smem - plan.smem < 1024  # nothing left unused

    @pytest.mark.parametrize("gpu", GPUS)
    def test_it_decodes_to_the_same_bits(self, scripted, gpu):
        B, T = 19, 40
        script = scripted.script(B, T)
        lengths = [T - b for b in range(B)]
        enc, lens = scripted.frames(script), torch.tensor(lengths, device="cuda")
        here = _decode(scripted.model, enc, lens)
        there = _decode(scripted.model, enc, lens, grid=GPUS[gpu][0], smem=_dynamic_smem(gpu))
        assert _rows(there) == scripted.transcript(script, lengths)
        _assert_identical(there, here)

    def test_a_batch_it_cannot_hold_takes_narrower_launches(self, scripted):
        """sm_75 with posteriors: 32 rows at most."""
        grid, smem = GPUS["sm75-T4"][0], _dynamic_smem("sm75-T4")
        weights, pins = _weights(scripted.model), (grid, 0, 0, 0, smem)
        assert [weights._launch_rows(0, n, True, pins) for n in (5, 64, 1000)] == [5, 32, 32]
        assert weights._launch_rows(0, 64, False, pins) == 64
        B, T = 64, 24
        script = scripted.script(B, T)
        enc, lens = scripted.frames(script), torch.full((B,), T, device="cuda")
        res = _decode(scripted.model, enc, lens, track=True, grid=grid, smem=smem)
        assert _rows(res) == scripted.transcript(script, [T] * B)


def _code_of(sm: int) -> int:
    """The architecture whose code ``sm`` shares.  Turing's MMA is 8 wide and its loads are
    plain; the others differ in how a pass is cut among the warps, by their MMA rate."""
    return {75: 75, 80: 80, 90: 80}.get(sm, 86)


class TestEveryArchitecturesCode:
    """A plan can be read and run on any GPU; what is decided at compile time cannot, so
    the module is built once more as each other architecture has it, for this GPU."""

    @pytest.fixture(scope="class", params=[75, 80, 86], ids=["sm75", "sm80-90", "sm86-89-100-120"])
    def code(self, request):
        """``(the architecture, its module)``: some 20 s to build, once a JIT key."""
        own = _get_target_sm()
        if request.param == _code_of(own):
            return request.param, transducer_fn._get_transducer_lstm_module()
        if own == 75:
            pytest.skip("Turing has no 16-wide instruction to run the others' code with")
        spec = gen_transducer_lstm_module()
        spec.extra_cuda_cflags.append(f"-DOASR_LSTM_TARGET_SM={request.param}")
        return request.param, spec.build_and_load()

    @pytest.mark.parametrize("slots", [0, 128], ids=["slots-planned", "slots-128"])
    def test_every_cut_of_a_pass(self, code, slots, monkeypatch):
        """A pass is 1 to 8 blocks of weights by 1 to 8 tiles of columns (16 with 128 slots,
        which no plan asks for), each cut among the warps in its own way.  The grid sets
        the blocks; rows that emit at every frame and end one by one, the tiles."""
        monkeypatch.setattr(transducer_fn, "_get_transducer_lstm_module", lambda: code[1])
        rnnt, B = ScriptedRnnt(torch.float16, vocab=2048), LSTM_GREEDY_MAX_ROWS
        if not _weights(rnnt.model)._launch_rows(0, 1, False, (0, 0, slots, 0, 0)):
            pytest.skip(f"{slots} slots do not fit this GPU's shared memory")
        script = torch.arange(B * B, device="cuda").view(B, B) % rnnt.blank
        lengths = list(range(1, B + 1))
        enc, lens = rnnt.frames(script), torch.tensor(lengths, device="cuda")
        plain, scored = (_decode(rnnt.model, enc, lens, track=t) for t in (False, True))
        assert _rows(plain) == rnnt.transcript(script, lengths)
        said = torch.arange(plain.tokens.size(1), device="cuda") < plain.counts[:, None]
        for blocks in range(1, 9):
            pins = {"grid": -(-rnnt.vocab // (16 * blocks)), "slots": slots}
            _assert_identical(_decode(rnnt.model, enc, lens, **pins), plain)
            if not slots:  # with posteriors, 100 KB does not hold 128 at every grid
                got = _decode(rnnt.model, enc, lens, track=True, **pins)
                _assert_identical(got, plain)
                torch.testing.assert_close(got.probs[said], scored.probs[said], rtol=1e-5, atol=0)

    @pytest.mark.parametrize("batch", [1, 19, LSTM_GREEDY_MAX_ROWS])
    def test_it_decodes_under_the_plans_of_its_gpus(self, scripted, code, batch, monkeypatch):
        sm, module = code
        T = 40
        script = scripted.script(batch, T)
        lengths = [T - b % 31 for b in range(batch)]
        enc, lens = scripted.frames(script), torch.tensor(lengths, device="cuda")
        own = _decode(scripted.model, enc, lens)
        monkeypatch.setattr(transducer_fn, "_get_transducer_lstm_module", lambda: module)
        first = _decode(scripted.model, enc, lens)
        for gpu, (sms, _smem) in GPUS.items():
            if _code_of(int(gpu[2:].split("-")[0])) == sm:
                got = _decode(scripted.model, enc, lens, grid=sms, smem=_dynamic_smem(gpu))
                assert _rows(got) == scripted.transcript(script, lengths), gpu
                _assert_identical(got, first)
        if sm == 75 and _get_target_sm() != 75:
            # Two 8-wide instructions round where one 16-wide does not: the state's last bits.
            assert not torch.equal(first.dec_proj, own.dec_proj)
            for a, b in ((first.h, own.h), (first.c, own.c), (first.dec_proj, own.dec_proj)):
                torch.testing.assert_close(a, b, atol=4e-3, rtol=4e-3)
        else:
            _assert_identical(first, own)


class TestWhatTheKernelOwnsIsExact:
    def test_the_grid_size_does_not_change_the_result(self):
        """Every output is one warp's dot product in a fixed order, so any grid
        -- one CTA doing everything, or CTAs left with no hidden units -- gives
        the same bits."""
        model = _model(torch.float16, seed=5)
        enc = _enc(3, 26, torch.float16, seed=5)
        lens = torch.tensor([26, 19, 7], device="cuda")
        ref = _fused(model, enc, lens, grid=1)
        for grid in (2, 5, 0):
            _assert_identical(_fused(model, enc, lens, grid=grid), ref)

    @pytest.mark.parametrize(
        "pins",
        [
            {"window": 1},
            {"window": 1, "slots": 16},  # one frame a row: the frame-by-frame loop
            {"window": 3, "slots": 40},
            {"slots": 128},
            {"ring": 40 * 1024},  # two stages of little: many passes a phase
            {"ring": 160 * 1024, "grid": 90},
            {"smem": 64 * 1024, "grid": 40},
        ],
        ids=lambda pins: "-".join(f"{k}{v}" for k, v in pins.items()),
    )
    def test_nor_does_any_other_choice_of_the_plan(self, scripted, pins):
        B, T = 14, 45
        if lstm_greedy_plan(B, 640, 2, 640, 13088, **pins) is None:
            pytest.skip("this GPU's shared memory does not hold it")
        script = scripted.script(B, T, density=0.5)
        lengths = [T - 3 * b for b in range(B)]
        enc, lens = scripted.frames(script), torch.tensor(lengths, device="cuda")
        got = _decode(scripted.model, enc, lens, **pins)
        assert _rows(got) == scripted.transcript(script, lengths)
        _assert_identical(got, _decode(scripted.model, enc, lens))

    def test_a_row_does_not_depend_on_its_batch(self, half):
        model = _model(half, seed=6)
        enc = _enc(4, 28, half, seed=6)
        lens = torch.tensor([28, 13, 20, 28], device="cuda")
        together = _fused(model, enc, lens)
        for b in range(4):
            alone = _fused(model, enc[b : b + 1], lens[b : b + 1])
            n = int(together.counts[b])
            assert torch.equal(alone.tokens[0, :n], together.tokens[b, :n])
            assert torch.equal(alone.frames[0, :n], together.frames[b, :n])
            assert torch.equal(alone.h[:, 0], together.h[:, b])
            assert torch.equal(alone.c[:, 0], together.c[:, b])
            assert torch.equal(alone.dec_proj[0], together.dec_proj[b])

    def test_nor_does_a_row_of_a_full_launch(self, scripted):
        B, T = LSTM_GREEDY_MAX_ROWS, 40
        enc = scripted.frames(scripted.script(B, T))
        lens = torch.randint(1, T + 1, (B,), device="cuda")
        together = _decode(scripted.model, enc, lens, track=True)
        for b in (0, 13, 31, 32, 63):
            alone = _decode(scripted.model, enc[b : b + 1], lens[b : b + 1], track=True)
            n = int(together.counts[b])
            assert int(alone.counts[0]) == n
            assert torch.equal(alone.tokens[0, :n], together.tokens[b, :n])
            assert torch.equal(alone.probs[0, :n], together.probs[b, :n])
            assert torch.equal(alone.h[:, 0], together.h[:, b])
            assert torch.equal(alone.c[:, 0], together.c[:, b])

    def test_chunks_carry_state_exactly(self):
        model = _model(torch.float16, seed=8)
        weights = _weights(model)
        enc = model.joiner.encoder_proj(_enc(2, 33, torch.float16, seed=8))
        strat = transducer_strategy(model, fused=False)
        (_out, h, c), dec_proj = strat._init_state(2, enc.device)
        with torch.no_grad():
            one = transducer_lstm_greedy_decode(
                enc, torch.tensor([33, 33], device="cuda"), h, c, dec_proj, weights, max_sym=3
            )
            hyps = [[], []]
            for t0, t1 in [(0, 7), (7, 8), (8, 25), (25, 33)]:
                part = transducer_lstm_greedy_decode(
                    enc[:, t0:t1].contiguous(),
                    torch.full((2,), t1 - t0, device="cuda"),
                    h,
                    c,
                    dec_proj,
                    weights,
                    max_sym=3,
                )
                for b, n in enumerate(part.counts.tolist()):
                    hyps[b] += part.tokens[b, :n].tolist()
                h, c, dec_proj = part.h, part.c, part.dec_proj
        assert hyps == _rows(one)[0]
        assert torch.equal(h, one.h) and torch.equal(c, one.c)
        assert torch.equal(dec_proj, one.dec_proj)


class TestTracking:
    def test_posteriors_match_the_loop(self):
        model = _model(torch.float16, seed=9)
        enc = _enc(2, 24, torch.float16, seed=9)
        lens = torch.tensor([24, 15], device="cuda")
        strat = transducer_strategy(model, fused=False)
        state, dec_proj = strat._init_state(2, enc.device)
        with torch.no_grad():
            _, marks, _, _ = strat._greedy_loop(enc, lens, state, dec_proj, track=True)
        res = _fused(model, enc, lens, track=True)
        assert res.probs is not None
        for b, row in enumerate(marks):
            got = res.probs[b, : len(row)].tolist()
            assert got == pytest.approx([p for _, p in row], rel=2e-2, abs=1e-4)

    @pytest.mark.parametrize("pins", [{"grid": 40}, {"slots": 24}, {"smem": 72 * 1024}])
    def test_posteriors_do_not_depend_on_the_plan(self, scripted, pins):
        """A slot's logsumexp is folded CTA by CTA, so the grid may move its last bits
        and nothing else moves any."""
        B, T = 21, 30
        enc = scripted.frames(scripted.script(B, T))
        lens = torch.full((B,), T, device="cuda")
        want = _decode(scripted.model, enc, lens, track=True)
        got = _decode(scripted.model, enc, lens, track=True, **pins)
        _assert_identical(got, want)
        for b, n in enumerate(want.counts.tolist()):
            if "grid" in pins:
                torch.testing.assert_close(got.probs[b, :n], want.probs[b, :n], rtol=1e-5, atol=0)
            else:
                assert torch.equal(got.probs[b, :n], want.probs[b, :n])


class TestLengthsAndCapacity:
    def test_lengths_are_clamped(self):
        model = _model(torch.float16, seed=10)
        enc_full = _enc(3, 20, torch.float16, seed=10)
        enc = enc_full[:, :14]
        got = _fused(model, enc, torch.tensor([30, -2, 0], device="cuda"))
        want = _fused(model, enc, torch.tensor([14, 0, 0], device="cuda"))
        _assert_identical(got, want)
        assert got.counts[1:].tolist() == [0, 0]

    def test_a_row_that_never_steps_hands_back_its_state(self):
        model = _model(torch.float16, seed=11)
        enc = _enc(2, 10, torch.float16, seed=11)
        strat = transducer_strategy(model, fused=False)
        (_out, h, c), dec_proj = strat._init_state(2, enc.device)
        res = _fused(model, enc, torch.tensor([10, 0], device="cuda"))
        assert torch.equal(res.h[:, 1], h[:, 1]) and torch.equal(res.c[:, 1], c[:, 1])
        assert torch.equal(res.dec_proj[1], dec_proj[1])

    def test_overflow_is_reported_not_silent(self):
        model = _model(torch.float16, blank_bias=-80.0)
        enc = _enc(2, 10, torch.float16)
        res = _fused(model, enc, torch.tensor([10, 2], device="cuda"), max_sym=3, capacity=8)
        assert res.counts.tolist() == [30, 6]


class TestInFlightTogether:
    def test_decodes_queued_on_several_streams(self, scripted):
        """Two engine workers decode on a stream each.  Every CTA waits for the rest of its
        grid at a barrier, so two launches holding some of the SMs each would wait for ever
        (a failure here is a hang); a cooperative launch never starts on part of the GPU."""
        script = scripted.script(16, 24)
        enc, lens = scripted.frames(script), torch.full((16,), 24, device="cuda")
        want = scripted.transcript(script, [24] * 16)[0]
        strat = transducer_strategy(scripted.model, max_sym=10)
        # Loads the module, which would let the streams run dry one after the other.
        assert strat._fused_issue(enc, lens).result()[0] == want
        streams, reads = [torch.cuda.Stream() for _ in range(3)], []
        for stream in streams:
            with torch.cuda.stream(stream):
                torch.cuda._sleep(50_000_000)  # until all of them have a queue
        with torch.no_grad():
            for _ in range(8):
                for stream in streams:
                    with torch.cuda.stream(stream):
                        reads.append(strat._fused_issue(enc, lens))
        assert all(read.result()[0] == want for read in reads)


class TestPaysForItself:
    """The strategy takes the kernel wherever it is supported, with no switch per GPU,
    so on every GPU it has to beat what it replaces.  The multi-GPU CI run is what checks
    that on the ones nobody here owns, so this prints what it measured.  A timing test,
    but not a tight one: the margin is a factor, and the best of several runs is taken."""

    @pytest.mark.parametrize("frames", [90, 4], ids=["utterances", "tick"])
    @pytest.mark.parametrize("batch", [1, 4, 16, LSTM_GREEDY_MAX_ROWS])
    def test_it_is_faster_than_the_graph_replayed_loop(self, scripted, batch, frames, capsys):
        script = scripted.script(batch, frames)
        enc, lens = scripted.frames(script), torch.full((batch,), frames, device="cuda")
        want, best = scripted.transcript(script, [frames] * batch)[0], {}
        for name in ("kernel", "loop"):
            strat = transducer_strategy(scripted.model, max_sym=10, fused=name == "kernel")
            strat._loop_graphs_enabled = True
            state, dec_proj = strat._init_state(batch, enc.device)
            took = []
            with torch.no_grad():
                for _ in range(10):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    hyps = strat._greedy_loop(enc, lens, state, dec_proj)[0]
                    took.append(1e3 * (time.perf_counter() - t0))
            assert hyps == want
            assert (strat._loop_graphs is None) == (name == "kernel")
            strat.release_graphs()
            best[name] = min(took)
        with capsys.disabled():
            print(
                f"\n  {torch.cuda.get_device_name()}, {batch} x {frames} frames: "
                f"{best['kernel']:.2f} ms, the loop {best['loop']:.2f} ms "
                f"({best['loop'] / best['kernel']:.1f}x) ",
                end="",
            )
        assert best["kernel"] < best["loop"]


class TestSupports:
    def test_scope(self):
        model = _model(torch.float16)
        w = _weights(model)
        for rows in (1, LSTM_GREEDY_MAX_ROWS, 5 * LSTM_GREEDY_MAX_ROWS):
            assert w.supports(torch.zeros(rows, 4, HIDDEN, device="cuda").half())
        assert not w.supports(torch.zeros(1, 4, HIDDEN, device="cuda"))  # fp32
        assert not w.supports(torch.zeros(1, 4, HIDDEN, device="cuda").bfloat16())
        assert not w.supports(torch.zeros(1, 4, HIDDEN + 16, device="cuda").half())
        assert not _weights(_model(torch.float32)).supports(
            torch.zeros(1, 4, HIDDEN, device="cuda")
        )

    def test_shapes_outside_the_kernels_scope_are_declined_before_any_layout(self):
        """``None``, so the strategy stops asking and keeps its loop."""
        H, V = HIDDEN, VOCAB
        ok = {
            "embedding": torch.zeros(V, H),
            "weight_ih": (torch.zeros(4 * H, H),),
            "weight_hh": (torch.zeros(4 * H, H),),
            "bias_ih": None,
            "bias_hh": None,
            "decoder_proj_weight": torch.zeros(H, H),
            "decoder_proj_bias": None,
            "output_weight": torch.zeros(V, H),
            "output_bias": None,
            "vocab": V,
            "blank": 0,
        }
        assert LstmGreedyWeights.prepare(**ok) is not None
        big = LSTM_GREEDY_MAX_VOCAB + 1
        for change in (
            {"output_weight": torch.zeros(big, H), "vocab": big},
            {"weight_ih": ok["weight_ih"] * 5, "weight_hh": ok["weight_hh"] * 5},
            {"weight_ih": (torch.zeros(4 * H, H + 16),)},  # an input that is not the hidden size
            {"decoder_proj_weight": torch.zeros(H + 8, H), "output_weight": torch.zeros(V, H + 8)},
        ):
            assert LstmGreedyWeights.prepare(**{**ok, **change}) is None

    def test_quantized_joint_declares_nothing(self):
        model = _model(torch.float16)
        model.joiner.head.quant_method = object()
        assert model.joiner.additive_tensors() is None
