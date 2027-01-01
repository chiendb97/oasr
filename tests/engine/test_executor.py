#!/usr/bin/env python3
"""``oasr/engine/executor/`` -- the offline and streaming executors.

Failure isolation used to be its own file with its own stack of fake
collaborators, testing the same two executors from the other side: one bad
request must not take down its peers. Two files, two sets of fakes, one pair
of classes.

The ``CacheConfig`` pool invariant that lived there moved to
``test_memory.py``, next to the sizing arithmetic that derives the pool.

Pure CPU, no checkpoints — every engine component is a small fake.

* ``TestIncrementalLifecycle`` / ``TestAdmissionGating`` / ``TestAbort`` /
  ``TestShutdown`` / ``TestStepBudget`` / ``TestTickBudget`` pin the
  **executor** side: bounded work per tick (step cap *and* wall-clock deadline),
  the pending-pool lifecycle, admission gating and deferral, abort, teardown.
* ``TestIncrementalArBase`` pins the **strategy** side — the shared
  :class:`~oasr.engine.decode.incremental.IncrementalArStrategy` that AED and the
  speech-LLM sit on, driven through a fake decoder so a third AR family can be
  written against a tested contract (two hooks) rather than by copying a sibling.
"""

import contextlib
import time
from collections import deque
from types import SimpleNamespace
from typing import Dict, List

import pytest
import torch

from oasr.engine import ASREngine
from oasr.engine.decode.base import DecodeStrategy
from oasr.engine.executor.offline import _MAX_SKIPPED_ADMITS, OfflineExecutor
from oasr.engine.executor.streaming import StreamingExecutor
from oasr.engine.generation import StepBudget
from oasr.engine.metrics import build_metrics
from oasr.engine.request import Request, RequestOutput, RequestState


def _fake_detok(render=lambda ids: " ".join(map(str, ids))):
    """A stand-in Detokenizer covering the *whole* contract, not just decode.

    ``IncrementalArStrategy`` decodes partials incrementally (T3), so a fake
    carrying only ``detokenize`` no longer satisfies the surface it is
    substituted for.  Implementing both here — over the same ``render`` — keeps
    the fake honest instead of narrowing the production path to whatever the
    fake happens to provide.
    """

    def incremental(new_ids, state):
        ids = state.setdefault("ids", [])
        ids.extend(int(i) for i in new_ids)
        full = render(ids)
        prev = state.get("text", "")
        state["text"] = full
        return full[len(prev) :] if full.startswith(prev) else full

    return SimpleNamespace(
        detokenize=render,
        new_state=lambda: {"ids": [], "text": ""},
        detokenize_incremental=incremental,
    )


class FakeIncrementalStrategy(DecodeStrategy):
    """Emits one token per advance step; request ``r`` finishes after
    ``target_lens[r]`` tokens.  Counts batched steps for budget assertions."""

    decode_type = "aed"
    consumes = "hidden"
    incremental = True

    def __init__(self, target_lens: Dict[str, int]):
        self.target_lens = target_lens
        self.states: Dict[str, List[int]] = {}
        self.freed: List[str] = []
        self.steps_per_tick: List[int] = []
        #: Simulated per-batched-step cost, for wall-clock budget assertions.
        self.step_delay_s: float = 0.0

    # -- incremental protocol ------------------------------------------
    def begin_offline(self, requests, enc_out, enc_lengths):
        for req in requests:
            self.states[req.request_id] = []

    def advance(self, budget: StepBudget) -> List[RequestOutput]:
        outputs: List[RequestOutput] = []
        steps = 0
        while self.states and budget.take():
            steps += 1
            if self.step_delay_s:
                time.sleep(self.step_delay_s)
            for rid in list(self.states):
                self.states[rid].append(len(self.states[rid]) + 1)
                if len(self.states[rid]) >= self.target_lens[rid]:
                    toks = self.states.pop(rid)
                    outputs.append(
                        RequestOutput(
                            request_id=rid,
                            text=" ".join(map(str, toks)),
                            tokens=[toks],
                            finished=True,
                        )
                    )
        self.steps_per_tick.append(steps)
        return outputs

    def has_pending(self) -> bool:
        return bool(self.states)

    # -- unused abstract surface ----------------------------------------
    def decode_offline(self, enc_out, enc_lengths):
        raise AssertionError("incremental strategy must not be one-shot decoded")

    def decode_streaming_batch(self, requests, enc_out_map):
        raise NotImplementedError

    def decode_streaming_chunk(self, request, enc_out):
        raise NotImplementedError

    def finalize(self, request):
        raise NotImplementedError

    def free_session(self, request):
        self.states.pop(request.request_id, None)
        self.freed.append(request.request_id)


class FakeScheduler:
    def __init__(self):
        self.waiting: List[Request] = []

    def add_request(self, req):
        self.waiting.append(req)

    def schedule_offline(self, limit=None, backlog=0):
        cap = len(self.waiting) if limit is None else max(0, int(limit))
        batch, self.waiting = self.waiting[:cap], self.waiting[cap:]
        return batch

    def split_offline_batch(self, batch):
        return [batch], None

    @property
    def num_waiting_offline(self):
        return len(self.waiting)

    def oldest_offline_wait(self):
        if not self.waiting:
            return None
        return max(r.waited_for for r in self.waiting)

    def abort_request(self, request_id):
        self.waiting = [r for r in self.waiting if r.request_id != request_id]

    def find_request(self, request_id):
        return next((r for r in self.waiting if r.request_id == request_id), None)


class FakeInputProcessor:
    def prepare_offline(self, req):
        pass

    def collate(self, chunk):
        B = len(chunk)
        return torch.zeros(B, 4, 8), torch.full((B,), 4, dtype=torch.int32)


class FakeModelRunner:
    def encode_offline(self, features, lengths):
        return torch.zeros(features.shape[0], 2, 8), lengths

    def forward_offline(self, features, lengths):
        raise AssertionError("consumes='hidden' must route to encode_offline")


class FakeOutputProcessor:
    def __init__(self, strategy):
        self.strategy = strategy

    def decode_offline(self, enc_out, enc_lengths):
        return self.strategy.decode_offline(enc_out, enc_lengths)

    def fill_nbest_texts(self, request, output):
        return None


def _make_executor(
    target_lens, *, steps_per_tick=4, slots=8, admit_window_ms=0.0, max_batch_size=32
):
    strat = FakeIncrementalStrategy(target_lens)
    ex = OfflineExecutor(
        scheduler=FakeScheduler(),
        input_processor=FakeInputProcessor(),
        model_runner=FakeModelRunner(),
        output_processor=FakeOutputProcessor(strat),
        device=torch.device("cpu"),
        decode_steps_per_tick=steps_per_tick,
        max_decode_slots=slots,
        decode_admit_window_ms=admit_window_ms,
        max_batch_size=max_batch_size,
    )
    return ex, strat


class OneShotStrategy(DecodeStrategy):
    """Frame-synchronous stand-in: decodes a whole batch in one tick, never parks."""

    decode_type = "ctc"
    consumes = "log_probs"

    def decode_offline(self, enc_out, enc_lengths):
        return [
            RequestOutput(request_id="", text="x", tokens=[[1]], finished=True)
            for _ in range(enc_out.shape[0])
        ]

    def decode_streaming_batch(self, requests, enc_out_map):
        raise NotImplementedError

    def decode_streaming_chunk(self, request, enc_out):
        raise NotImplementedError

    def finalize(self, request):
        raise NotImplementedError


class LogProbRunner(FakeModelRunner):
    def forward_offline(self, features, lengths):
        return torch.zeros(features.shape[0], 2, 5), lengths


def _stub_ctc_model():
    """Minimal object satisfying CAPABILITIES["ctc"] (head + forward_offline)."""
    return SimpleNamespace(head=lambda *a: None, forward_offline=lambda *a: None)


def _make_one_shot_executor(**kwargs):
    """Executor driving a frame-synchronous strategy (no pending pool)."""
    strat = OneShotStrategy(
        SimpleNamespace(max_new_tokens=8),
        _fake_detok(lambda ids: ""),
        _stub_ctc_model(),
    )
    ex = OfflineExecutor(
        scheduler=FakeScheduler(),
        input_processor=FakeInputProcessor(),
        model_runner=LogProbRunner(),
        output_processor=FakeOutputProcessor(strat),
        device=torch.device("cpu"),
        **kwargs,
    )
    return ex, strat


def _admit(ex, rid):
    req = Request(audio=torch.zeros(64), request_id=rid, streaming=False)
    ex.admit(req)
    return req


class TestIncrementalLifecycle:
    def test_prefill_parks_then_advance_finishes(self):
        ex, strat = _make_executor({"a": 3}, steps_per_tick=8)
        req = _admit(ex, "a")
        outs = ex.step()  # tick 1: prefill only (advance had nothing pending)
        assert outs == []
        assert req.state == RequestState.RUNNING
        assert ex.num_running() == 1 and ex.has_pending()

        outs = ex.step()  # tick 2: 3 steps finish it (budget 8)
        assert [o.request_id for o in outs if o.finished] == ["a"]
        assert outs[0].tokens == [[1, 2, 3]]
        assert req.state == RequestState.FINISHED
        assert ex.num_running() == 0 and not ex.has_pending()

    def test_budget_bounds_steps_per_tick(self):
        ex, strat = _make_executor({"a": 10}, steps_per_tick=4)
        _admit(ex, "a")
        ex.step()  # prefill
        for _ in range(2):
            assert ex.step() == []  # 4 + 4 steps, not finished yet
        outs = ex.step()  # 2 remaining steps
        assert [o.request_id for o in outs] == ["a"]
        assert strat.steps_per_tick == [4, 4, 2]

    def test_continuous_batching_across_requests(self):
        """A request admitted later joins the advance loop mid-flight.

        It joins on the *next* tick, not the one that spent its decode budget:
        prefill is unbudgeted, so stacking it on top of a full budget would make
        the real tick bound ``budget + prefill``.  See
        :class:`TestTickBudget.test_admission_deferred_when_budget_spent`.
        """
        ex, strat = _make_executor({"a": 8, "b": 2}, steps_per_tick=2)
        _admit(ex, "a")
        ex.step()  # prefill a
        ex.step()  # a: 2/8 — budget spent
        _admit(ex, "b")
        outs = ex.step()  # a: 4/8; budget spent again, so b's prefill waits
        assert outs == [] and ex.num_running() == 1

        # b joins on a later tick and then advances in the same batched loop as a.
        finals = []
        for _ in range(20):
            if not ex.has_pending():
                break
            finals.extend(o for o in ex.step() if o.finished)
        assert sorted(o.request_id for o in finals) == ["a", "b"]
        assert ex.num_running() == 0

    def test_run_drives_to_completion(self):
        """engine.run()-style loop: step until has_pending() clears."""
        ex, strat = _make_executor({"a": 5, "b": 9}, steps_per_tick=3)
        ra, rb = _admit(ex, "a"), _admit(ex, "b")
        finals = []
        for _ in range(50):
            if not ex.has_pending():
                break
            finals.extend(o for o in ex.step() if o.finished)
        assert sorted(o.request_id for o in finals) == ["a", "b"]
        assert ra.state == rb.state == RequestState.FINISHED
        assert {o.request_id: o.tokens[0] for o in finals}["b"] == list(range(1, 10))


class TestAdmissionGating:
    def test_full_slots_pause_admission(self):
        ex, strat = _make_executor({"a": 20, "b": 1}, steps_per_tick=1, slots=1)
        _admit(ex, "a")
        ex.step()  # prefill a → pool full
        _admit(ex, "b")
        outs = ex.step()  # advance a only; b must NOT be admitted (slots=1)
        assert outs == []
        assert ex.num_running() == 1 and ex.num_waiting() == 1
        assert "b" not in strat.states

    def test_slot_frees_on_finish(self):
        ex, strat = _make_executor({"a": 2, "b": 1}, steps_per_tick=4, slots=1)
        _admit(ex, "a")
        ex.step()
        _admit(ex, "b")
        outs = ex.step()  # a finishes → slot frees → b prefills same tick
        assert [o.request_id for o in outs] == ["a"]
        assert "b" in strat.states
        outs = ex.step()
        assert [o.request_id for o in outs] == ["b"]


class TestAbort:
    def test_abort_pending_frees_strategy_state(self):
        ex, strat = _make_executor({"a": 50}, steps_per_tick=1)
        req = _admit(ex, "a")
        ex.step()  # prefill
        assert ex.find_request("a") is req
        ex.abort("a")
        assert strat.freed == ["a"]
        assert req.state == RequestState.FINISHED
        assert not ex.has_pending() and ex.num_running() == 0

    def test_abort_waiting_untouched_by_pool(self):
        ex, strat = _make_executor({"a": 5})
        _admit(ex, "a")
        ex.abort("a")  # still in the scheduler queue
        assert strat.freed == []
        assert not ex.has_pending()


class TestShutdown:
    def test_shutdown_releases_pending_decode_state(self):
        """Teardown must free parked AR sessions, not leave them to the GC."""
        ex, strat = _make_executor({"a": 50, "b": 50}, steps_per_tick=1)
        ra, rb = _admit(ex, "a"), _admit(ex, "b")
        ex.step()  # prefill both; neither finishes
        assert ex.num_running() == 2

        ex.shutdown()

        assert sorted(strat.freed) == ["a", "b"]
        assert ra.state == RequestState.FINISHED and rb.state == RequestState.FINISHED
        assert ex.num_running() == 0

    def test_shutdown_is_a_noop_without_pending(self):
        ex, strat = _make_executor({"a": 1})
        ex.shutdown()
        assert strat.freed == []


class TestOneShotUnaffected:
    def test_one_shot_strategy_never_parks(self):
        ex, _ = _make_one_shot_executor()
        req = _admit(ex, "a")
        outs = ex.step()
        assert len(outs) == 1 and outs[0].finished and outs[0].request_id == "a"
        assert req.state == RequestState.FINISHED
        assert ex.num_running() == 0 and not ex.has_pending()


class TestStepBudget:
    def test_take_semantics(self):
        b = StepBudget(max_steps=2)
        assert b.take() and b.take() and not b.take()
        assert b.exhausted() and b.remaining == 0
        assert b.used == 2

    def test_no_deadline_by_default(self):
        b = StepBudget(max_steps=4)
        assert b.deadline_s is None
        assert not b.out_of_time()

    def test_deadline_stops_further_steps(self):
        """The wall-clock limit binds even when steps remain.

        A step count alone does not bound tick *time* — one decoder step is
        ~1.5 ms on whisper-tiny and ~18 ms on a 7B, so a fixed 32-step tick spans
        ~50 ms to ~580 ms across models.
        """
        b = StepBudget.for_tick(max_steps=1000, max_tick_ms=5.0)
        assert b.take()  # first step is always granted
        time.sleep(0.02)  # blow through the 5 ms deadline
        assert b.out_of_time()
        assert not b.take()
        assert b.exhausted()
        assert b.remaining > 0  # steps left; time is what ran out

    def test_first_step_always_granted(self):
        """Progress beats holding a deadline a single step cannot fit inside."""
        b = StepBudget.for_tick(max_steps=8, max_tick_ms=0.0001)
        time.sleep(0.005)
        assert b.take()
        assert not b.take()

    def test_for_tick_without_deadline(self):
        b = StepBudget.for_tick(max_steps=3, max_tick_ms=0.0)
        assert b.deadline_s is None
        assert b.take() and b.take() and b.take() and not b.take()

    def test_a_launch_of_several_steps_is_charged_each_step(self):
        """A decode loop runs several steps per graph launch.  The tick's step
        cap counts them all; the deadline is asked once per launch, as it is
        once per single step."""
        b = StepBudget(max_steps=10)
        assert b.take_up_to(4) == 4 and b.used == 4
        assert b.take_up_to(8) == 6  # capped by what is left
        assert b.take_up_to(1) == 0 and b.used == 10

    def test_a_launch_past_the_deadline_is_not_started(self):
        b = StepBudget.for_tick(max_steps=100, max_tick_ms=5.0)
        assert b.take_up_to(8) == 8  # the first launch is always granted
        time.sleep(0.02)
        assert b.take_up_to(8) == 0


class TestTickBudget:
    """Tick-level composition of the budget with admission (C1 + C4)."""

    def test_admission_deferred_when_budget_spent(self):
        ex, strat = _make_executor({"a": 100}, steps_per_tick=2, slots=8)
        _admit(ex, "a")
        ex.step()  # prefill a
        _admit(ex, "b")
        ex.step()  # spends both steps on a → b's prefill is deferred
        assert ex.num_running() == 1

    def test_admission_forced_after_repeated_skips(self):
        """A saturated decode pool must not starve admission indefinitely."""
        from oasr.engine.executor.offline import _MAX_SKIPPED_ADMITS

        ex, strat = _make_executor({"a": 10_000}, steps_per_tick=1, slots=8)
        _admit(ex, "a")
        ex.step()  # prefill a
        _admit(ex, "b")
        for _ in range(_MAX_SKIPPED_ADMITS):
            ex.step()
            assert ex.num_running() == 1, "b should still be deferred"
        ex.step()  # the forced-admission tick
        assert ex.num_running() == 2

    def test_wall_clock_budget_bounds_a_tick(self):
        """With a slow strategy the tick stops on time, not on the step count."""
        ex, strat = _make_executor({"a": 10_000}, steps_per_tick=1000, slots=8)
        strat.step_delay_s = 0.004  # ~4 ms per batched step
        ex._max_tick_ms = 20.0  # noqa: SLF001 - exercising the executor's budget
        _admit(ex, "a")
        ex.step()  # prefill
        t0 = time.perf_counter()
        ex.step()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Deadline stops *starting* steps, so the bound is deadline + one step.
        assert elapsed_ms < 20.0 + 8.0, f"tick ran {elapsed_ms:.1f}ms"
        assert strat.steps_per_tick[-1] < 1000


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ---------------------------------------------------------------------------
# Shared incremental-AR extension seam
# ---------------------------------------------------------------------------


class _FakeArDecoder:
    """Minimal batched incremental decoder surface (prefill / step / select).

    Emits token ``id = row_seed + position`` so per-row token streams are
    distinguishable and row/state alignment is checkable after compaction.
    """

    def __init__(self, vocab: int = 32):
        self.vocab = vocab
        self.select_calls: list[list[int]] = []

    def _logits(self, seeds: torch.Tensor, pos: int) -> torch.Tensor:
        out = torch.full((seeds.numel(), self.vocab), -1e4)
        for row, seed in enumerate(seeds.tolist()):
            out[row, (int(seed) + pos) % self.vocab] = 10.0
        return out

    def prefill(self, enc_out, valid_or_prompt, capacity=None):
        del capacity
        B = enc_out.size(0)
        seeds = torch.arange(1, B + 1)
        return self._logits(seeds, 0), {"seeds": seeds, "pos": 1}

    def step(self, tokens, state):
        # Logits for the *current* position, then advance — so row ``seed``
        # emits seed, seed+1, seed+2, ... with no gap.
        logits = self._logits(state["seeds"], state["pos"])
        return logits, {"seeds": state["seeds"], "pos": state["pos"] + 1}

    def select(self, state, keep):
        self.select_calls.append(keep.tolist())
        return {"seeds": state["seeds"].index_select(0, keep.cpu()), "pos": state["pos"]}


def _ar_strategy(
    *, partials: bool, eos_token: int = -1, max_new_tokens: int = 4, render=None, **decode_options
):
    """A minimal IncrementalArStrategy subclass over the fake decoder."""
    from oasr.engine.decode.incremental import IncrementalArStrategy, Prefill

    class _Strategy(IncrementalArStrategy):
        decode_type = "fake_ar"
        emit_partials = partials

        def _prefill(self, requests, enc_out, enc_lengths):
            logits, state = self._decoder().prefill(enc_out, None)
            return Prefill(
                state=state,
                logits=logits,
                max_new=[self._row_cap(r, 999) for r in requests],
            )

        def _is_eos(self, token):
            return token == eos_token

    decoder = _FakeArDecoder()
    model = SimpleNamespace(decoder=decoder)
    detok = _fake_detok() if render is None else _fake_detok(render)
    cfg = SimpleNamespace(max_new_tokens=max_new_tokens, decode_options=decode_options)
    return _Strategy(cfg, detok, model), decoder


class TestIncrementalArBase:
    """The shared base must be usable from the two required hooks alone."""

    def _requests(self, n):
        return [Request(audio=None, request_id=f"r{i}", streaming=False) for i in range(n)]

    def _drive(self, strat, reqs, steps_per_tick=8, max_ticks=20):
        strat.begin_offline(reqs, torch.zeros(len(reqs), 2, 4), torch.tensor([2] * len(reqs)))
        finals, partials = {}, {}
        for _ in range(max_ticks):
            if not strat.has_pending():
                break
            for out in strat.advance(StepBudget(max_steps=steps_per_tick)):
                if out.finished:
                    finals[out.request_id] = out
                else:
                    partials.setdefault(out.request_id, []).append(len(out.tokens[0]))
        return finals, partials

    def test_length_cap_finishes_every_row(self):
        strat, _ = _ar_strategy(partials=False, max_new_tokens=3)
        reqs = self._requests(3)
        finals, partials = self._drive(strat, reqs)
        assert sorted(finals) == ["r0", "r1", "r2"]
        assert all(len(f.tokens[0]) == 3 for f in finals.values())
        assert all(f.finish_reason == "length" for f in finals.values())
        assert partials == {}, "emit_partials=False must emit finals only"
        assert not strat.has_pending()

    def test_partials_when_enabled(self):
        strat, _ = _ar_strategy(partials=True, max_new_tokens=4)
        finals, partials = self._drive(strat, self._requests(2), steps_per_tick=1)
        assert sorted(partials) == ["r0", "r1"]
        # One partial per tick per active row, monotonically growing.
        for lens in partials.values():
            assert lens == sorted(lens) and lens[0] >= 1
        assert sorted(finals) == ["r0", "r1"]

    def test_eos_stops_a_row_without_emitting_the_token(self):
        # Row 0 emits ids 1,2,3...; make id 2 the EOS so r0 stops after one token.
        strat, _ = _ar_strategy(partials=False, eos_token=2, max_new_tokens=9)
        finals, _ = self._drive(strat, self._requests(2))
        assert finals["r0"].finish_reason == "stop"
        assert finals["r0"].tokens[0] == [1], "EOS itself must not be emitted"

    def test_rows_stay_aligned_after_compaction(self):
        """A row leaving must compact host bookkeeping and decoder state together.

        Row ``i`` emits ``i+1, i+2, ...``; with EOS = 2 the three rows retire in
        three different ways, so any row/state misalignment shows up as a wrong
        token stream rather than a crash: r1 hits EOS immediately (empty), r0 hits
        it on its second token, r2 never does and runs to the cap.
        """
        strat, decoder = _ar_strategy(partials=False, eos_token=2, max_new_tokens=4)
        finals, _ = self._drive(strat, self._requests(3))
        assert len(finals) == 3
        assert decoder.select_calls, "select must be called when a row retires"
        assert finals["r1"].tokens[0] == [] and finals["r1"].finish_reason == "stop"
        assert finals["r0"].tokens[0] == [1] and finals["r0"].finish_reason == "stop"
        assert finals["r2"].tokens[0] == [3, 4, 5, 6]
        assert finals["r2"].finish_reason == "length"

    def test_free_session_drops_one_row(self):
        strat, decoder = _ar_strategy(partials=False, max_new_tokens=50)
        reqs = self._requests(3)
        strat.begin_offline(reqs, torch.zeros(3, 2, 4), torch.tensor([2, 2, 2]))
        strat.advance(StepBudget(max_steps=1))
        strat.free_session(reqs[1])
        group = strat._groups[0]  # noqa: SLF001 - asserting internal alignment
        assert [r.request_id for r in group.requests] == ["r0", "r2"]
        assert group.last_logits.size(0) == 2
        assert decoder.select_calls[-1] == [0, 2]

    def test_a_request_cannot_raise_the_engine_cap(self):
        """Audit M5: the engine's ``max_new_tokens`` is a ceiling, not only a default.

        The pool and the admission budget give each row that many positions; a
        request asking for more reserved past its share.  It is clamped, and the
        clamp reports itself the way every cap does, as ``"length"``.  Asking
        for fewer still works.
        """
        from oasr.engine.request import DecodingOptions

        strat, _ = _ar_strategy(partials=False, max_new_tokens=3)
        more, fewer = self._requests(2)
        more.decoding = DecodingOptions(max_new_tokens=50)
        fewer.decoding = DecodingOptions(max_new_tokens=2)
        finals, _ = self._drive(strat, [more, fewer])
        assert len(finals["r0"].tokens[0]) == 3 and finals["r0"].finish_reason == "length"
        assert len(finals["r1"].tokens[0]) == 2 and finals["r1"].finish_reason == "length"

    # -- one group's failure (audit M4) --------------------------------------

    def _finals_of(self, strat, max_ticks=20):
        """Drive to completion; every request gets exactly one final."""
        finals = {}
        for _ in range(max_ticks):
            if not strat.has_pending():
                break
            for out in strat.advance(StepBudget(max_steps=8)):
                if out.finished:
                    assert out.request_id not in finals, f"two finals for {out.request_id}"
                    finals[out.request_id] = out
        assert not strat.has_pending()
        return finals

    @staticmethod
    def _fail_steps_of_width(decoder, width, exc):
        """Make the fake decoder's step raise ``exc`` for groups of ``width`` rows."""
        real = decoder.step

        def step(tokens, state):
            if state["seeds"].numel() == width:
                raise exc
            return real(tokens, state)

        decoder.step = step

    @staticmethod
    def _assert_failed(out, stage):
        assert out.finish_reason == "error" and out.error_stage == stage
        assert out.text == "" and out.tokens == [[]]

    def test_a_failing_step_fails_its_group_alone(self):
        """A group was taken off the queue before it stepped, with no ``try``.

        So a step that raised dropped the group with its KV still held, and the
        exception left ``advance`` (and ``step()``) and failed every request in
        flight through the dispatcher.  Two groups here (the fake decoder has no
        ``merge``); the two-row one fails, the one-row one runs to its cap.
        """
        strat, decoder = _ar_strategy(partials=False, max_new_tokens=3)
        strat.begin_offline(self._requests(2), torch.zeros(2, 2, 4), torch.tensor([2, 2]))
        lone = Request(audio=None, request_id="lone", streaming=False)
        strat.begin_offline([lone], torch.zeros(1, 2, 4), torch.tensor([2]))
        self._fail_steps_of_width(decoder, 2, RuntimeError("simulated kernel failure"))
        finals = self._finals_of(strat)
        assert sorted(finals) == ["lone", "r0", "r1"]
        self._assert_failed(finals["r0"], "decode_step")
        self._assert_failed(finals["r1"], "decode_step")
        assert finals["lone"].finish_reason == "length" and finals["lone"].tokens == [[1, 2, 3]]

    def test_rows_that_finished_before_the_failure_keep_their_finals(self):
        """Row 1 emits EOS on the same advance whose step then raises.

        Its final was made before the step, so it must survive with its
        reason, and the failure must not hand it a second, error, final.
        """
        strat, decoder = _ar_strategy(partials=False, eos_token=2, max_new_tokens=5)
        strat.begin_offline(self._requests(2), torch.zeros(2, 2, 4), torch.tensor([2, 2]))
        self._fail_steps_of_width(decoder, 1, RuntimeError("simulated"))
        finals = self._finals_of(strat)
        assert finals["r1"].finish_reason == "stop" and finals["r1"].tokens == [[]]
        self._assert_failed(finals["r0"], "decode_step")

    @pytest.mark.parametrize(
        "exc",
        [torch.cuda.OutOfMemoryError("simulated"), "pool"],
        ids=["device", "decoder_kv_pool"],
    )
    def test_an_allocation_that_fails_is_a_decode_oom(self, exc):
        from oasr.cache import DecoderKvExhausted

        if exc == "pool":
            exc = DecoderKvExhausted("simulated")
        strat, decoder = _ar_strategy(partials=False, max_new_tokens=3)
        strat.begin_offline(self._requests(1), torch.zeros(1, 2, 4), torch.tensor([2]))
        self._fail_steps_of_width(decoder, 1, exc)
        self._assert_failed(self._finals_of(strat)["r0"], "decode_oom")

    def test_a_failing_beam_group_fails_alone(self):
        strat, decoder = _ar_strategy(partials=False, max_new_tokens=3, beam_size=2)
        strat.begin_offline(self._requests(2), torch.zeros(2, 2, 4), torch.tensor([2, 2]))
        lone = Request(audio=None, request_id="lone", streaming=False)
        strat.begin_offline([lone], torch.zeros(1, 2, 4), torch.tensor([2]))
        # Beam rows are ``B * k``: the two-request group steps four rows.
        self._fail_steps_of_width(decoder, 4, RuntimeError("simulated"))
        finals = self._finals_of(strat)
        self._assert_failed(finals["r0"], "decode_step")
        self._assert_failed(finals["r1"], "decode_step")
        assert finals["lone"].finish_reason == "length" and len(finals["lone"].tokens[0]) == 3

    def test_a_partial_that_cannot_be_rendered_fails_its_group_alone(self):
        """Partials are rendered after the step loop, for every group it moved."""
        from oasr.engine.request import DecodingOptions

        def render(ids):
            if 2 in ids:  # row 1 of the two-row group (seed 2) emits a 2 first
                raise ValueError("simulated detokenizer failure")
            return " ".join(map(str, ids))

        strat, _ = _ar_strategy(partials=True, max_new_tokens=3, render=render)
        strat.begin_offline(self._requests(2), torch.zeros(2, 2, 4), torch.tensor([2, 2]))
        # Seed 1 emits 1, 2, 3, ...: one token, so it never renders a 2.
        lone = Request(
            audio=None,
            request_id="lone",
            streaming=False,
            decoding=DecodingOptions(max_new_tokens=1),
        )
        strat.begin_offline([lone], torch.zeros(1, 2, 4), torch.tensor([2]))
        finals = self._finals_of(strat)
        self._assert_failed(finals["r0"], "decode_step")
        self._assert_failed(finals["r1"], "decode_step")
        assert finals["lone"].finish_reason == "length"

    def test_the_executor_keeps_ticking_past_a_failed_group(self):
        """End to end: ``step()`` returns the error final and does not raise.

        Before, the exception left ``step()``: the serving dispatcher errors
        and aborts every request in flight on that, and an in-process caller
        was left with the failed group's requests parked in the executor,
        holding decode slots, because no final ever came for them.
        """
        strat, decoder = _ar_strategy(partials=False, max_new_tokens=3)
        ex = OfflineExecutor(
            scheduler=FakeScheduler(),
            input_processor=FakeInputProcessor(),
            model_runner=FakeModelRunner(),
            output_processor=FakeOutputProcessor(strat),
            device=torch.device("cpu"),
            decode_steps_per_tick=4,
            max_decode_slots=8,
            max_batch_size=2,
        )
        a, b = _admit(ex, "a"), _admit(ex, "b")
        ex.step()  # prefills a and b as one two-row group
        late = _admit(ex, "late")
        self._fail_steps_of_width(decoder, 2, RuntimeError("simulated"))
        outs = {}
        for _ in range(10):
            for out in ex.step():
                outs[out.request_id] = out
            if not ex.has_pending():
                break
        self._assert_failed(outs["a"], "decode_step")
        self._assert_failed(outs["b"], "decode_step")
        assert outs["late"].finish_reason == "length"
        assert a.state == b.state == late.state == RequestState.FINISHED
        assert ex.num_running() == 0 and not ex.has_pending()

    def test_non_applicable_surfaces_raise(self):
        strat, _ = _ar_strategy(partials=False)
        for call in (
            lambda: strat.decode_offline(torch.zeros(1, 2, 4), torch.tensor([2])),
            lambda: strat.decode_streaming_batch([], {}),
            lambda: strat.decode_streaming_chunk(None, torch.zeros(1, 2, 4)),
            lambda: strat.finalize(None),
        ):
            with pytest.raises(NotImplementedError, match="fake_ar"):
                call()


class TestArAdmissionWindow:
    """Coalescing thin arrivals into one decode batch (C2).

    An AR decoder step is weight-read bound, so its cost barely depends on how
    many rows it carries: two decode groups cost roughly twice one group of the
    same total rows.  Measured on Qwen2-Audio-7B (4 utterances, 124 tokens),
    arriving together took 922 ms vs 1614 ms arriving one per tick — identical
    work.  Groups cannot be merged afterwards (both decoder surfaces keep a
    shared scalar generation offset), so admission is where this is fixed.
    """

    def test_window_holds_a_thin_batch(self):
        ex, strat = _make_executor({"a": 4, "b": 4}, admit_window_ms=10_000.0, max_batch_size=8)
        _admit(ex, "a")
        # The window has not elapsed and the queue is far from max_batch_size,
        # so nothing is prefilled yet.
        assert ex.step() == []
        assert ex.num_running() == 0
        assert ex.num_waiting() == 1

    def test_window_releases_once_the_batch_is_wide(self):
        """Reaching max_batch_size releases immediately — no point waiting."""
        ex, strat = _make_executor({"a": 4, "b": 4}, admit_window_ms=10_000.0, max_batch_size=2)
        _admit(ex, "a")
        assert ex.step() == [] and ex.num_running() == 0  # 1 < 2, held
        _admit(ex, "b")
        ex.step()  # 2 >= 2 → prefilled together, as ONE group
        assert ex.num_running() == 2

    def test_window_releases_when_it_expires(self):
        ex, strat = _make_executor({"a": 3}, admit_window_ms=0.001, max_batch_size=8)
        _admit(ex, "a")
        time.sleep(0.005)  # blow through the 1 µs window
        ex.step()
        assert ex.num_running() == 1

    def test_disabled_by_default(self):
        """Zero window = today's behaviour: prefill the first arrival at once."""
        ex, strat = _make_executor({"a": 3}, max_batch_size=8)
        _admit(ex, "a")
        ex.step()
        assert ex.num_running() == 1

    def test_inert_for_one_shot_strategies(self):
        """A frame-synchronous strategy must never be held back by the window.

        Only label-synchronous decoding pays the per-group penalty the window
        exists to avoid; CTC / transducer / rescoring decode a batch in one shot,
        so holding them back would be pure added latency.
        """

        # A window that would stall an AR strategy indefinitely.
        ex, _ = _make_one_shot_executor(decode_admit_window_ms=10_000.0, max_batch_size=8)
        _admit(ex, "a")
        outs = ex.step()  # admitted and finalised despite the window
        assert [o.request_id for o in outs] == ["a"]


class TestDecodeSlotCap:
    """``max_decode_slots`` must be a hard cap, not a soft gate (C3).

    ``_admission_open`` only answers "is there *a* free slot".  Without a limit on
    the selection itself, a tick with one slot free still pulled a full
    ``max_batch_size`` batch and prefilled all of it — overshooting the cap by up
    to ``max_batch_size - 1`` requests' worth of preallocated decoder KV.  That is
    an OOM path, not a slowdown.
    """

    def test_batch_is_capped_at_the_free_slots(self):
        ex, strat = _make_executor({f"r{i}": 50 for i in range(6)}, slots=4, steps_per_tick=1)
        for i in range(6):
            _admit(ex, f"r{i}")
        ex.step()  # first tick: 4 slots free → prefill exactly 4
        assert ex.num_running() == 4
        assert ex.num_waiting() == 2, "the surplus must stay queued, not be prefilled"

    def test_partially_full_pool_admits_only_the_remainder(self):
        ex, strat = _make_executor({f"r{i}": 50 for i in range(5)}, slots=3, steps_per_tick=1)
        _admit(ex, "r0")
        ex.step()  # 1 in flight, 2 slots left
        for i in (1, 2, 3, 4):
            _admit(ex, f"r{i}")
        # Advance until a tick admits again (budget-spent ticks defer prefill).
        for _ in range(_MAX_SKIPPED_ADMITS + 2):
            ex.step()
            if ex.num_running() > 1:
                break
        assert ex.num_running() == 3, f"pool exceeded max_decode_slots: {ex.num_running()}"

    def test_unlimited_slots_are_bounded_by_max_batch_size_only(self):
        ex, strat = _make_executor({f"r{i}": 2 for i in range(4)}, slots=None, steps_per_tick=8)
        for i in range(4):
            _admit(ex, f"r{i}")
        ex.step()
        assert ex.num_running() == 4  # no slot cap → the whole batch prefills

    def test_one_shot_strategies_are_not_slot_limited(self):
        """A frame-synchronous family finalises within its tick and holds no slot."""
        ex, _ = _make_one_shot_executor(max_decode_slots=1)
        assert ex._admission_limit() is None  # noqa: SLF001


class TestPrefillRejection:
    """A prefill OOM must reject its own batch, not the whole tick (C3)."""

    def test_oom_during_prefill_rejects_the_batch(self):
        ex, strat = _make_executor({"a": 5, "b": 5}, steps_per_tick=4)

        def _boom(requests, enc_out, enc_lengths):
            raise torch.cuda.OutOfMemoryError("simulated")

        strat.begin_offline = _boom
        ra, rb = _admit(ex, "a"), _admit(ex, "b")
        outs = ex.step()

        assert sorted(o.request_id for o in outs) == ["a", "b"]
        assert all(o.finished and o.finish_reason == "error" and o.text == "" for o in outs)
        assert ra.state == RequestState.FINISHED and rb.state == RequestState.FINISHED
        # Nothing parked, so the next tick is clean rather than re-raising.
        assert ex.num_running() == 0 and not ex.has_pending()
        assert ex.step() == []


class TestDecodeKvByteBudget:
    """C3: admission must bound decoder-KV **bytes**, not just request count.

    A row's footprint is ``(prompt + max_new_tokens) * per-token rate`` and
    prefill preallocates all of it, so N slots of 30 s utterances cost far more
    than N slots of 2 s ones.  The slot cap alone therefore does not bound
    memory — which is an OOM path, not a slowdown.
    """

    def _executor(self, budget_gib, per_row_bytes, pending=0):
        from oasr.engine.executor.offline import OfflineExecutor

        strategy = SimpleNamespace(
            incremental=True,
            kv_bytes_per_row=lambda: per_row_bytes,
            has_pending=lambda: False,
        )
        ex = OfflineExecutor.__new__(OfflineExecutor)
        ex._op = SimpleNamespace(strategy=strategy)
        ex._max_decode_slots = None
        ex._decode_kv_budget_gib = budget_gib
        ex._pending = {f"r{i}": None for i in range(pending)}
        return ex

    def test_budget_caps_rows(self):
        gib = 1024**3
        ex = self._executor(budget_gib=1.0, per_row_bytes=gib // 4)
        assert ex._admission_limit() == 4

    def test_in_flight_rows_are_charged(self):
        gib = 1024**3
        ex = self._executor(budget_gib=1.0, per_row_bytes=gib // 4, pending=3)
        assert ex._admission_limit() == 1

    def test_a_full_budget_admits_nothing(self):
        gib = 1024**3
        ex = self._executor(budget_gib=1.0, per_row_bytes=gib // 2, pending=2)
        assert ex._admission_limit() == 0

    def test_disabled_budget_is_unlimited(self):
        ex = self._executor(budget_gib=None, per_row_bytes=1024)
        assert ex._admission_limit() is None

    def test_unmeasurable_model_is_not_throttled(self):
        """A model that declares no per-row footprint keeps slot-only behaviour.

        Guessing a footprint would silently reduce throughput on every model
        that has not declared ``decoder_cache_spec``.
        """
        ex = self._executor(budget_gib=1.0, per_row_bytes=None)
        assert ex._admission_limit() is None

    def test_the_tighter_of_slots_and_bytes_wins(self):
        gib = 1024**3
        ex = self._executor(budget_gib=1.0, per_row_bytes=gib // 8)
        ex._max_decode_slots = 3
        assert ex._admission_limit() == 3, "slot cap should bind here"
        ex._max_decode_slots = 32
        assert ex._admission_limit() == 8, "byte budget should bind here"

    def test_one_shot_families_are_unaffected(self):
        ex = self._executor(budget_gib=1.0, per_row_bytes=1024)
        ex._op.strategy.incremental = False
        assert ex._admission_limit() is None

    def test_a_spent_budget_closes_admission_while_rows_are_in_flight(self):
        """A free slot is not a free row: the byte budget has to close it too.

        ``schedule_offline`` floors any limit at one row, so an open gate with a
        limit of 0 still admitted a request the pool had no room for.
        """
        gib = 1024**3
        ex = self._executor(budget_gib=1.0, per_row_bytes=gib // 2, pending=2)
        ex._max_decode_slots = 32
        assert ex._admission_limit() == 0
        assert not ex._admission_open()

    def test_room_for_one_more_row_keeps_it_open(self):
        gib = 1024**3
        ex = self._executor(budget_gib=1.0, per_row_bytes=gib // 4, pending=3)
        ex._max_decode_slots = 32
        assert ex._admission_open()

    def test_an_idle_engine_admits_under_a_budget_below_one_row(self):
        """Nothing in flight can free a row, so waiting would hold the queue forever."""
        gib = 1024**3
        ex = self._executor(budget_gib=0.25, per_row_bytes=gib, pending=0)
        ex._max_decode_slots = 32
        assert ex._admission_limit() == 0
        assert ex._admission_open()


class _PooledStrategy(FakeIncrementalStrategy):
    """A strategy whose decoder KV is a pool of ``pool_rows`` rows.

    ``begin_offline`` refuses what does not fit, the way
    ``PagedDecoderKv.create`` does, and ``kv_bytes_per_row`` tells admission the
    same geometry.
    """

    def __init__(self, target_lens, *, pool_rows: int, per_row_bytes: int):
        super().__init__(target_lens)
        self.pool_rows = pool_rows
        self.per_row_bytes = per_row_bytes
        self.widest = 0

    def kv_bytes_per_row(self):
        return self.per_row_bytes

    def begin_offline(self, requests, enc_out, enc_lengths):
        from oasr.cache import DecoderKvExhausted

        if len(self.states) + len(requests) > self.pool_rows:
            raise DecoderKvExhausted(
                f"pool holds {self.pool_rows} rows; {len(self.states)} live, "
                f"{len(requests)} asked"
            )
        super().begin_offline(requests, enc_out, enc_lengths)
        self.widest = max(self.widest, len(self.states))


class _FlooringScheduler(FakeScheduler):
    """Selects through the real ``_batch_cap``, which floors any limit at one row.

    ``FakeScheduler`` clamps a limit of 0 to an empty batch, which hid the gap
    below: the production scheduler would have handed the executor a request.
    """

    def schedule_offline(self, limit=None, backlog=0):
        from oasr.engine.batching.policies import _batch_cap

        if not self.waiting:
            return []
        cap = _batch_cap(SimpleNamespace(max_batch_size=32), limit)
        batch, self.waiting = self.waiting[:cap], self.waiting[cap:]
        return batch


class TestTheByteBudgetGatesAdmission:
    """End to end: requests wait for a row instead of being rejected for one.

    Qwen2-Audio with ``long_form`` fanned a 900 s recording out into ~32
    windows.  The decoder-KV budget held 15 rows, and every tick that had a slot
    free admitted one more window.  The pool refused each, and the recording
    came back as an error with 2,011 words instead of a transcript.
    """

    def _run(self, *, pool_rows, n, slots=8):
        gib = 1024**3
        per_row = gib // 16
        # Long enough that rows are still generating when admission next opens:
        # a tick that spends its decode budget skips admission, up to
        # ``_MAX_SKIPPED_ADMITS`` times in a row.
        strat = _PooledStrategy(
            {f"r{i}": 4 * _MAX_SKIPPED_ADMITS + i for i in range(n)},
            pool_rows=pool_rows,
            per_row_bytes=per_row,
        )
        ex = OfflineExecutor(
            scheduler=_FlooringScheduler(),
            input_processor=FakeInputProcessor(),
            model_runner=FakeModelRunner(),
            output_processor=FakeOutputProcessor(strat),
            device=torch.device("cpu"),
            decode_steps_per_tick=1,
            max_decode_slots=slots,
            max_batch_size=32,
            decode_kv_budget_gib=pool_rows * per_row / gib,
        )
        for i in range(n):
            _admit(ex, f"r{i}")
        outs = []
        for _ in range(2000):
            outs.extend(ex.step())
            if not ex.has_pending():
                break
        return outs, strat

    def test_a_full_budget_defers_instead_of_rejecting(self):
        outs, strat = self._run(pool_rows=3, n=7)
        finals = {o.request_id: o for o in outs if o.finished}
        assert set(finals) == {f"r{i}" for i in range(7)}
        assert [r for r, o in finals.items() if o.finish_reason == "error"] == []
        assert strat.widest == 3, "admission should fill the pool, and never pass it"

    def test_slots_still_bind_below_the_budget(self):
        outs, strat = self._run(pool_rows=6, n=7, slots=2)
        assert all(o.finish_reason != "error" for o in outs if o.finished)
        assert strat.widest == 2


# ---------------------------------------------------------------------------
# Failure isolation: one bad request must not take down its peers
#
# Offline retries singly, so a poisoned request costs only itself; streaming
# fails the whole cohort, because a partially-committed streaming step risks
# a double commit. Both halves are pinned here.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# The KV-pool invariant
# ---------------------------------------------------------------------------


def _request(rid: str) -> Request:
    req = Request(request_id=rid, streaming=False)
    req.state = RequestState.RUNNING
    return req


class _Poisoned:
    """Model runner whose forward raises for one request id."""

    def __init__(self, bad_id: str, exc: Exception):
        self.bad_id = bad_id
        self.exc = exc
        self.chunks_seen: list[list[str]] = []

    def forward_offline(self, features, lengths):
        ids = list(features)  # the fake collate hands us the id list
        self.chunks_seen.append(ids)
        if self.bad_id in ids:
            raise self.exc
        return SimpleNamespace(ids=ids), lengths


def _offline_executor(runner) -> OfflineExecutor:
    """An ``OfflineExecutor`` with only what ``run()`` touches.

    ``__init__`` wants a scheduler, an input processor and a real device; the
    isolation path needs none of them.
    """
    ex = OfflineExecutor.__new__(OfflineExecutor)
    ex._scheduler = SimpleNamespace(
        split_offline_batch=lambda batch: ([batch], None),
    )
    ex._mr = runner
    ex._enable_packing = False
    ex._pending = {}
    ex._op = SimpleNamespace(
        strategy=SimpleNamespace(incremental=False, consumes="log_probs"),
        # ``requests`` rides along for the families that read per-request
        # options at decode time (word timings); this stub ignores it.
        decode_offline=lambda enc, lens, requests=None: [
            RequestOutput(request_id=i, text=f"ok-{i}", tokens=[[1]]) for i in enc.ids
        ],
        fill_nbest_texts=lambda req, out: None,
    )
    # The fake collate passes the ids straight through as "features".
    ex._collate = lambda chunk: ([r.request_id for r in chunk], torch.tensor([1] * len(chunk)))
    return ex


class TestOfflineIsolation:
    def test_one_bad_request_does_not_take_its_peers(self):
        runner = _Poisoned("bad", ValueError("out-of-range vocab id"))
        ex = _offline_executor(runner)
        batch = [_request("a"), _request("bad"), _request("c")]

        outs = {o.request_id: o for o in ex.run(batch)}

        assert set(outs) == {"a", "bad", "c"}
        assert outs["a"].text == "ok-a" and outs["c"].text == "ok-c"
        assert outs["bad"].finish_reason == "error"
        assert outs["bad"].error_stage == "offline_forward"
        assert outs["bad"].finished and outs["bad"].text == ""

    def test_the_failing_batch_is_retried_singly(self):
        """Isolation is what makes the peers survive — check the mechanism."""
        runner = _Poisoned("bad", ValueError("boom"))
        ex = _offline_executor(runner)
        ex.run([_request("a"), _request("bad"), _request("c")])

        # First the whole micro-batch, then one pass per member.
        assert runner.chunks_seen[0] == ["a", "bad", "c"]
        assert runner.chunks_seen[1:] == [["a"], ["bad"], ["c"]]

    def test_a_singleton_failure_is_not_retried(self):
        runner = _Poisoned("bad", ValueError("boom"))
        ex = _offline_executor(runner)
        outs = ex.run([_request("bad")])
        assert len(runner.chunks_seen) == 1, "a batch of one has nothing to isolate"
        assert outs[0].error_stage == "offline_forward"

    def test_an_out_of_memory_batch_is_run_again_as_two_halves_once(self):
        """It was rejected whole.  Now the half that fits is answered, and the
        half that still does not is rejected without being split again: halving
        all the way down is the row-at-a-time retry that cascades."""
        runner = _Poisoned("bad", torch.cuda.OutOfMemoryError("CUDA out of memory"))
        ex = _offline_executor(runner)
        outs = {o.request_id: o for o in ex.run([_request(i) for i in ("a", "bad", "c", "d")])}

        assert runner.chunks_seen == [["a", "bad", "c", "d"], ["a", "bad"], ["c", "d"]]
        assert outs["c"].text == "ok-c" and outs["d"].text == "ok-d"
        for rid in ("a", "bad"):
            assert outs[rid].finish_reason == "error" and outs[rid].error_stage == "offline_oom"

    def test_a_request_out_of_memory_on_its_own_is_rejected(self):
        runner = _Poisoned("bad", torch.cuda.OutOfMemoryError("CUDA out of memory"))
        ex = _offline_executor(runner)
        outs = ex.run([_request("bad")])
        assert len(runner.chunks_seen) == 1, "one row has no half to retry"
        assert outs[0].error_stage == "offline_oom"

    def test_a_half_that_fails_for_another_reason_is_isolated_as_ever(self):
        """The halves keep the ordinary contract: a bad request in one of them
        is named and its peers answered."""

        class _TooWide(_Poisoned):
            def forward_offline(self, features, lengths):
                ids = list(features)
                self.chunks_seen.append(ids)
                if len(ids) > 2:
                    raise torch.cuda.OutOfMemoryError("CUDA out of memory")
                if "bad" in ids and len(ids) > 1:
                    raise ValueError("out-of-range vocab id")
                if ids == ["bad"]:
                    raise ValueError("out-of-range vocab id")
                return SimpleNamespace(ids=ids), lengths

        runner = _TooWide("bad", ValueError("unused"))
        ex = _offline_executor(runner)
        outs = {o.request_id: o for o in ex.run([_request(i) for i in ("a", "bad", "c", "d")])}

        assert outs["a"].text == "ok-a" and outs["c"].text == "ok-c" and outs["d"].text == "ok-d"
        assert outs["bad"].error_stage == "offline_forward"

    def test_out_of_memory_while_collating_halves_from_the_waveforms(self):
        """Collation is where it ran out, so nothing was built: each half is
        collated again, and still only once."""
        runner = _Poisoned("nobody", ValueError("never raised"))
        ex = _offline_executor(runner)
        collated = []

        def collate(chunk):
            ids = [r.request_id for r in chunk]
            collated.append(ids)
            if len(ids) > 2:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return ids, torch.tensor([1] * len(ids))

        ex._collate = collate
        outs = ex.run([_request(i) for i in ("a", "b", "c", "d", "e", "f")])

        assert collated == [["a", "b", "c", "d", "e", "f"], ["a", "b", "c"], ["d", "e", "f"]]
        assert {o.error_stage for o in outs} == {"offline_oom"} and len(outs) == 6

    def test_a_healthy_batch_is_untouched(self):
        runner = _Poisoned("nobody", ValueError("never raised"))
        ex = _offline_executor(runner)
        outs = ex.run([_request("a"), _request("b")])
        assert [o.text for o in outs] == ["ok-a", "ok-b"]
        assert all(o.finish_reason is None for o in outs)
        assert len(runner.chunks_seen) == 1

    def test_a_post_collate_failure_isolates_over_the_features(self, caplog):
        """After collation the waveforms are gone, so the retry cannot re-collate.

        ``InputProcessor.collate`` releases ``request.audio`` once the GPU
        feature tensor owns the batch.  Re-running the whole micro-batch per
        request therefore dies on ``NoneType.size`` — and *that* is what every
        request in the batch got told, including the healthy ones, while the
        real cause never reached a log line.  It shipped: a conv kernel failing
        on an over-wide batch (``max_batch_size >= ~220``) returned empty
        transcripts for the entire corpus under an ``AttributeError`` about
        waveforms.  Past collate the isolation pass runs over the features
        already built, which needs no waveform.
        """
        import logging

        runner = _Poisoned("bad", ValueError("Conv2DActivation kernel failed"))
        ex = _offline_executor(runner)
        base_collate = ex._collate

        def releasing_collate(chunk):
            # Exactly the real one's hazard: refuses a second pass, because the
            # waveforms it needs were handed to the GPU on the first.
            if any(r.audio is None for r in chunk):
                raise AttributeError("'NoneType' object has no attribute 'size'")
            out = base_collate(chunk)
            for r in chunk:
                r.audio = None
            return out

        batch = [_request("a"), _request("bad"), _request("c")]
        for req in batch:
            req.audio = torch.zeros(4)
        ex._collate = releasing_collate

        with caplog.at_level(logging.WARNING, logger="oasr.engine.executor.offline"):
            outs = {o.request_id: o for o in ex.run(batch)}

        # The peers survive — under the old retry they died on the re-collate.
        assert outs["a"].text == "ok-a" and outs["c"].text == "ok-c"
        assert outs["a"].finish_reason is None and outs["c"].finish_reason is None
        assert outs["bad"].finish_reason == "error"
        assert outs["bad"].error_stage == "offline_forward"
        # The isolation pass reran the rows, not the collation.
        assert runner.chunks_seen == [["a", "bad", "c"], ["a"], ["bad"], ["c"]]
        # And the log names the real cause rather than the released waveform.
        text = "\n".join(r.getMessage() for r in caplog.records)
        assert "Conv2DActivation kernel failed" in text
        assert "NoneType" not in text


# ---------------------------------------------------------------------------
# Streaming: a failed cohort must not drain the pool
# ---------------------------------------------------------------------------


class TestOfflineOomBackoff:
    """After an out-of-memory batch, the next ones are formed narrower.

    Streaming has had this for its forward.  Offline formed the next batch at
    the width that had just failed, so a server at the edge of its memory
    rejected batch after batch.
    """

    @staticmethod
    def _executor(max_batch_size=8):
        ex = _offline_executor(_Poisoned("nobody", ValueError("never raised")))
        ex._config = SimpleNamespace(max_batch_size=max_batch_size)
        ex._max_decode_slots = None
        return ex

    def test_the_width_is_halved_and_comes_back_after_clean_batches(self):
        from oasr.engine.executor.offline import OOM_RECOVERY_BATCHES

        ex = self._executor(max_batch_size=8)
        assert ex._admission_limit() is None
        ex._note_width(8, torch.cuda.OutOfMemoryError("CUDA out of memory"))
        assert ex._admission_limit() == 4
        for _ in range(OOM_RECOVERY_BATCHES - 1):
            ex._note_width(4, None)
        assert ex._admission_limit() == 4
        ex._note_width(4, None)
        assert ex._admission_limit() is None, "back at the configured width"

    def test_a_second_failure_narrows_further_and_never_widens(self):
        ex = self._executor(max_batch_size=64)
        ex._note_width(32, torch.cuda.OutOfMemoryError("CUDA out of memory"))
        assert ex._admission_limit() == 16
        # The retried half failing at 16 rows: 8, not back up to anything.
        ex._note_width(16, torch.cuda.OutOfMemoryError("CUDA out of memory"))
        assert ex._admission_limit() == 8
        # A wider batch already in the pipeline failing late does not widen it.
        ex._note_width(32, torch.cuda.OutOfMemoryError("CUDA out of memory"))
        assert ex._admission_limit() == 8

    def test_other_failures_do_not_narrow(self):
        ex = self._executor()
        ex._note_width(8, ValueError("out-of-range vocab id"))
        assert ex._admission_limit() is None

    def test_the_scheduler_is_asked_for_the_narrower_batch(self):
        """The cap reaches the one place a batch is formed."""
        ex = self._executor(max_batch_size=8)
        asked = []

        def schedule(limit=None, backlog=0):
            asked.append(limit)
            return []

        ex._scheduler = SimpleNamespace(
            schedule_offline=schedule, split_offline_batch=lambda batch: ([batch], None)
        )
        ex._op.strategy.has_pending = lambda: False
        ex._prefetch = False
        ex._may_admit = lambda spent: True
        ex._batch_wide_enough = lambda: True
        ex._admission_open = lambda: True
        ex._offline_backlog = lambda: 0
        ex.step()
        ex._note_width(8, torch.cuda.OutOfMemoryError("CUDA out of memory"))
        ex.step()
        assert asked == [None, 4]

    def test_an_incremental_family_takes_the_smaller_of_its_limits(self):
        ex = self._executor(max_batch_size=8)
        ex._op.strategy.incremental = True
        ex._max_decode_slots = 6
        ex._rows_within_kv_budget = lambda strategy: None
        assert ex._admission_limit() == 6
        ex._note_width(8, torch.cuda.OutOfMemoryError("CUDA out of memory"))
        assert ex._admission_limit() == 4


class _Recorder:
    def __init__(self):
        self.freed: list[str] = []
        self.finished: list[str] = []

    def free_session(self, req):
        self.freed.append(("session", req.request_id))

    def free_stream(self, req):
        self.freed.append(("stream", req.request_id))

    def finish_request(self, rid):
        self.finished.append(rid)


def _streaming_executor(rec: _Recorder) -> StreamingExecutor:
    ex = StreamingExecutor.__new__(StreamingExecutor)
    ex._op = SimpleNamespace(free_session=rec.free_session)
    ex._mr = SimpleNamespace(free_stream=rec.free_stream)
    ex._scheduler = SimpleNamespace(finish_request=rec.finish_request)
    return ex


class TestStreamingIsolation:
    def test_failed_cohort_is_finalized_and_freed(self):
        rec = _Recorder()
        ex = _streaming_executor(rec)
        cohort = [_request("s1"), _request("s2")]

        outs = ex._fail_cohort(cohort, RuntimeError("BlockPool exhausted"), "streaming_forward")

        assert [o.request_id for o in outs] == ["s1", "s2"]
        assert all(o.finish_reason == "error" for o in outs)
        assert all(o.error_stage == "streaming_forward" for o in outs)
        assert all(o.finished for o in outs)
        assert all(r.state is RequestState.FINISHED for r in cohort)
        # Both caches released for both streams, and the scheduler told.
        assert set(rec.freed) == {
            ("session", "s1"),
            ("stream", "s1"),
            ("session", "s2"),
            ("stream", "s2"),
        }
        assert rec.finished == ["s1", "s2"]

    def test_a_release_that_itself_raises_does_not_abort_teardown(self):
        """Teardown runs after an unknown failure; it cannot assume clean state.

        Leaking a cache slot per failure exhausts the pool in a way that looks
        like a capacity bug rather than an error path, so every release is
        attempted regardless of the previous one.
        """
        rec = _Recorder()
        ex = _streaming_executor(rec)

        def angry_free_session(req):
            raise RuntimeError("session already gone")

        ex._op = SimpleNamespace(free_session=angry_free_session)
        cohort = [_request("s1")]

        outs = ex._fail_cohort(cohort, RuntimeError("boom"), "streaming_features")

        assert outs[0].error_stage == "streaming_features"
        assert ("stream", "s1") in rec.freed, "the second release must still run"
        assert rec.finished == ["s1"]


class TestStreamingOomBackoff:
    """An out-of-memory forward narrows the next ones instead of repeating.

    At 512 U2++ streams one OOM failed every stream in the step, and nothing
    stopped the next tick from forwarding the same width into the same wall.
    The failed cohort is still failed -- a partly applied batched commit cannot
    be retried -- but the streams behind it are forwarded at half the width,
    taking turns, and the width comes back after clean ticks.
    """

    @staticmethod
    def _executor(max_batch_size=8):
        ex = StreamingExecutor.__new__(StreamingExecutor)
        ex._config = SimpleNamespace(max_batch_size=max_batch_size)
        return ex

    def test_an_oom_halves_the_width_and_every_stream_takes_its_turn(self):
        ex = self._executor()
        ready = [_request(f"s{i}") for i in range(8)]
        assert ex._limit_width(ready) == ready
        ex._note_forward(8, torch.cuda.OutOfMemoryError("CUDA out of memory"))
        first = ex._limit_width(ready)
        second = ex._limit_width(ready)
        assert len(first) == len(second) == 4
        assert {r.request_id for r in first + second} == {r.request_id for r in ready}

    def test_other_failures_do_not_narrow(self):
        ex = self._executor()
        ex._note_forward(8, RuntimeError("BlockPool exhausted"))
        assert ex._forward_cap is None

    def test_the_width_comes_back_after_clean_ticks(self, monkeypatch):
        import oasr.engine.executor.streaming as streaming

        monkeypatch.setattr(streaming, "OOM_RECOVERY_TICKS", 2)
        ex = self._executor(max_batch_size=8)
        ex._note_forward(8, torch.cuda.OutOfMemoryError("CUDA out of memory"))
        ex._note_forward(4, torch.cuda.OutOfMemoryError("CUDA out of memory"))
        assert ex._forward_cap == 2
        for _ in range(2):
            ex._note_forward(2, None)
        assert ex._forward_cap == 4
        for _ in range(2):
            ex._note_forward(4, None)
        assert ex._forward_cap is None


class TestStreamingStepDoesNotRaise:
    """The contract C6 is actually about: a failed forward must not escape step().

    ``_fail_cohort`` above is the mechanism; this is the property.  Before the
    guard, ``RuntimeError("BlockPool exhausted")`` propagated out of
    ``ASREngine.step()`` and the dispatcher fanned it out as INTERNAL to every
    in-flight request — three such ticks and the process drained.
    """

    @staticmethod
    def _executor(rec, *, forward_raises, lookahead=False):
        ex = StreamingExecutor.__new__(StreamingExecutor)
        ready = [_request("s1"), _request("s2")]
        for r in ready:
            r.stream_id = 0

        def schedule():
            return [], list(ready)

        def forward(reqs):
            if forward_raises:
                raise RuntimeError("BlockPool exhausted: requested 1 block but 0 are free")
            return {r.request_id: torch.zeros(1) for r in reqs}

        ex._scheduler = SimpleNamespace(
            schedule_streaming=schedule, finish_request=rec.finish_request
        )
        ex._inp = SimpleNamespace(extract_streaming_batch=lambda reqs, cuda_stream=None: None)
        ex._mr = SimpleNamespace(forward_streaming_step=forward, free_stream=rec.free_stream)
        ex._op = SimpleNamespace(
            decode_streaming_batch=lambda reqs, m: [],
            finalize_streaming=lambda req: RequestOutput(req.request_id, "", [[]]),
            finalize_streaming_each=lambda reqs: [
                RequestOutput(r.request_id, "", [[]]) for r in reqs
            ],
            fill_nbest_texts=lambda req, out: None,
            free_session=rec.free_session,
        )
        ex._config = SimpleNamespace(decoding_window=1, feature_config=None)
        ex._feat_stream = None
        # Both step orders have their own forward/extract/decode sequencing and
        # therefore their own teardown ordering; the contract is the same.
        ex._lookahead = lookahead
        return ex, ready

    @pytest.mark.parametrize("lookahead", [False, True], ids=["serial", "pipelined"])
    def test_a_raising_forward_returns_error_outputs(self, monkeypatch, lookahead):
        rec = _Recorder()
        ex, ready = self._executor(rec, forward_raises=True, lookahead=lookahead)
        # Every stream has a full window and no pending audio.
        monkeypatch.setattr(Request, "has_ready_encoder_chunk", lambda self, w: True)
        monkeypatch.setattr(Request, "has_pending_audio", property(lambda self: False))

        outs = ex.step()  # must not raise

        assert {o.request_id for o in outs} == {"s1", "s2"}
        assert all(o.finish_reason == "error" for o in outs)
        assert all(o.error_stage == "streaming_forward" for o in outs)
        assert rec.finished == ["s1", "s2"]

    @pytest.mark.parametrize("lookahead", [False, True], ids=["serial", "pipelined"])
    def test_a_healthy_forward_is_unaffected(self, monkeypatch, lookahead):
        rec = _Recorder()
        ex, ready = self._executor(rec, forward_raises=False, lookahead=lookahead)
        monkeypatch.setattr(Request, "has_ready_encoder_chunk", lambda self, w: True)
        monkeypatch.setattr(Request, "has_pending_audio", property(lambda self: False))

        outs = ex.step()

        assert outs == []
        assert rec.finished == [], "no stream should be torn down on the happy path"


class TestOneStreamFailsAlone:
    """Opening, closing a turn of, and finalizing a stream fail that stream only.

    Each of the three raised straight out of ``step()``, where the dispatcher
    turns one exception into an INTERNAL error for every request in flight.
    The forward and the decode cover a cohort in one call and still fail it
    whole (``_fail_cohort`` says why); these three have a per-stream boundary.
    """

    class _Runner:
        """Encoder caches for the pool; ``bad`` cannot be given one."""

        def __init__(self, rec, bad=()):
            self.rec, self.bad = rec, set(bad)
            self.held: list[str] = []
            self.batched_calls = 0

        def allocate_streams(self, reqs):
            if len(reqs) > 1:
                self.batched_calls += 1
            for req in reqs:
                if req.request_id in self.bad:
                    raise RuntimeError("BlockPool exhausted: requested 1 block but 0 are free")
                self.held.append(req.request_id)

        def free_stream(self, req):
            if req.request_id in self.held:
                self.held.remove(req.request_id)
            self.rec.free_stream(req)

        def forward_streaming_step(self, reqs):
            return {r.request_id: torch.zeros(1) for r in reqs}

    @classmethod
    def _executor(cls, rec, *, admitted=(), running=(), bad=(), **op):
        ex = StreamingExecutor.__new__(StreamingExecutor)
        admitted, running = list(admitted), list(running)
        for i, req in enumerate(admitted + running):
            req.stream_id = i
        ex._scheduler = SimpleNamespace(
            schedule_streaming=lambda: (admitted, admitted + running),
            finish_request=rec.finish_request,
        )
        ex._inp = SimpleNamespace(extract_streaming_batch=lambda reqs, cuda_stream=None: None)
        ex._mr = cls._Runner(rec, bad)
        ex._op = SimpleNamespace(
            **{
                "create_session": lambda req: None,
                "decode_streaming_batch": lambda reqs, m: [],
                "finalize_streaming_each": lambda reqs: [
                    RequestOutput(r.request_id, f"text of {r.request_id}", [[1]]) for r in reqs
                ],
                "fill_nbest_texts": lambda req, out: None,
                "free_session": rec.free_session,
                **op,
            }
        )
        ex._config = SimpleNamespace(decoding_window=1, feature_config=None)
        ex._feat_stream = None
        ex._lookahead = False
        return ex

    @staticmethod
    def _streaming(monkeypatch, *, ending=()):
        """Every stream has a window to forward; the ones in ``ending`` have none
        and their audio has ended."""
        ending = set(ending)
        monkeypatch.setattr(
            Request, "has_ready_encoder_chunk", lambda self, w: self.request_id not in ending
        )
        monkeypatch.setattr(Request, "has_pending_audio", property(lambda self: False))
        return ending

    def test_a_stream_the_pool_cannot_hold_is_the_one_that_fails(self, monkeypatch):
        rec = _Recorder()
        new = [_request("n1"), _request("n2"), _request("n3")]
        live = [_request("s1")]
        ex = self._executor(rec, admitted=new, running=live, bad={"n2"})
        self._streaming(monkeypatch)

        outs = ex.step()  # must not raise

        assert [(o.request_id, o.error_stage) for o in outs] == [("n2", "streaming_allocate")]
        assert rec.finished == ["n2"]
        # One call for the cohort, then each stream on its own; what the first
        # call had given out was taken back before it was given again.
        assert ex._mr.batched_calls == 1
        assert sorted(ex._mr.held) == ["n1", "n3"]
        assert new[1].state is RequestState.FINISHED
        assert all(r.state is not RequestState.FINISHED for r in (new[0], new[2], live[0]))

    def test_a_stream_whose_decoder_state_cannot_be_made_fails_alone(self, monkeypatch):
        rec = _Recorder()
        new = [_request("n1"), _request("n2")]

        def create_session(req):
            if req.request_id == "n1":
                raise RuntimeError("no beam slot")

        ex = self._executor(rec, admitted=new, create_session=create_session)
        self._streaming(monkeypatch)

        outs = ex.step()

        assert [(o.request_id, o.error_stage) for o in outs] == [("n1", "streaming_allocate")]
        # Its encoder caches, which it had been given, went back with it.
        assert ex._mr.held == ["n2"] and ("stream", "n1") in rec.freed

    def test_a_stream_that_cannot_be_finalized_fails_alone(self, monkeypatch):
        rec = _Recorder()
        live = [_request("s1"), _request("s2"), _request("s3")]
        for req in live:
            req.audio_final = True

        def finalize_each(reqs):
            return [
                (
                    RuntimeError("read-back failed")
                    if r.request_id == "s2"
                    else RequestOutput(r.request_id, f"text of {r.request_id}", [[1]])
                )
                for r in reqs
            ]

        ex = self._executor(rec, running=live, finalize_streaming_each=finalize_each)
        self._streaming(monkeypatch, ending={"s1", "s2", "s3"})

        outs = {o.request_id: o for o in ex.step()}

        assert outs["s2"].finish_reason == "error"
        assert outs["s2"].error_stage == "streaming_finalize"
        assert outs["s1"].text == "text of s1" and outs["s3"].text == "text of s3"
        assert sorted(rec.finished) == ["s1", "s2", "s3"], "each left the pool once"
        assert sorted(rec.freed).count(("stream", "s2")) == 1

    def test_a_final_that_cannot_be_put_together_fails_alone(self, monkeypatch):
        rec = _Recorder()
        live = [_request("s1"), _request("s2")]
        for req in live:
            req.audio_final = True

        def fill(req, out):
            if req.request_id == "s1":
                raise ValueError("cannot detokenize")

        ex = self._executor(rec, running=live, fill_nbest_texts=fill)
        self._streaming(monkeypatch, ending={"s1", "s2"})

        outs = {o.request_id: o for o in ex.step()}

        assert outs["s1"].error_stage == "streaming_finalize"
        assert outs["s2"].text == "text of s2" and outs["s2"].finish_reason != "error"

    def test_a_release_that_raises_still_takes_the_stream_out_of_the_pool(self, monkeypatch):
        """The transcript is out; a session that will not free must not keep the
        stream in the scheduler, where it would be finalized again every tick."""
        rec = _Recorder()
        live = [_request("s1")]
        live[0].audio_final = True

        def angry(req):
            raise RuntimeError("session already gone")

        ex = self._executor(rec, running=live, free_session=angry)
        self._streaming(monkeypatch, ending={"s1"})

        outs = ex.step()

        assert [o.text for o in outs] == ["text of s1"]
        assert ("stream", "s1") in rec.freed and rec.finished == ["s1"]

    def test_a_turn_that_cannot_be_closed_fails_its_stream_alone(self, monkeypatch):
        """``vad.mode="segment"``: closing a turn finalizes the stream's decoder
        and rewinds its caches, per stream, ahead of the forward."""
        rec = _Recorder()
        live = [_request("s1"), _request("s2")]
        ex = self._executor(rec, running=live)
        ex._mr.decoding_window, ex._mr.stride = 1, 1
        ex._vad = SimpleNamespace(
            gates_encoder=True,
            needs_audio=False,
            should_encode=lambda rid, start, end: True,
            endpointed=lambda rid: None,
            close=lambda rid: None,
            advance_from_map=lambda ready, m: None,
            drain_events=lambda rid: [],
            finish=lambda rid: ([], []),
        )
        monkeypatch.setattr(StreamingExecutor, "_input_frame_seconds", property(lambda self: 0.01))

        def close_turn(req, start_s, outputs):
            if req.request_id == "s1":
                raise RuntimeError("turn close failed half way")

        ex._maybe_close_turn = close_turn
        forwarded = []
        ex._mr.forward_streaming_step = lambda reqs: forwarded.extend(
            r.request_id for r in reqs
        ) or {r.request_id: torch.zeros(1) for r in reqs}
        self._streaming(monkeypatch)

        outs = ex.step()

        assert [(o.request_id, o.error_stage) for o in outs] == [("s1", "streaming_turn")]
        assert forwarded == ["s2"], "the other stream's window was still encoded"
        assert rec.finished == ["s1"]


class TestFinalizeEach:
    """``DecodeStrategy.finalize_each``: one result per stream, a failure in its place."""

    class _Looped(OneShotStrategy):
        """On the default ``finalize_batch``, a loop of ``finalize``."""

        def __init__(self, bad=()):
            self.bad, self.calls = set(bad), []

        def finalize(self, request):
            self.calls.append(request.request_id)
            if request.request_id in self.bad:
                raise RuntimeError(f"cannot finalize {request.request_id}")
            return RequestOutput(request.request_id, "ok", [[1]])

    class _Batched(_Looped):
        """With a batched read-back of its own, which may fail as a whole."""

        batch_fails = False

        def finalize_batch(self, requests):
            if self.batch_fails:
                raise RuntimeError("the batched read-back failed")
            return [RequestOutput(r.request_id, "batched", [[1]]) for r in requests]

    def test_a_looped_family_finalizes_each_stream_once(self):
        strategy = self._Looped(bad={"b"})
        got = strategy.finalize_each([_request("a"), _request("b"), _request("c")])
        assert [type(x).__name__ for x in got] == ["RequestOutput", "RuntimeError", "RequestOutput"]
        assert strategy.calls == ["a", "b", "c"], "a stream was finalized twice"

    def test_a_batched_read_back_is_one_call_when_it_works(self):
        strategy = self._Batched()
        got = strategy.finalize_each([_request("a"), _request("b")])
        assert [x.text for x in got] == ["batched", "batched"] and strategy.calls == []

    def test_a_batched_read_back_that_fails_is_asked_again_per_stream(self):
        strategy = self._Batched(bad={"a"})
        strategy.batch_fails = True
        got = strategy.finalize_each([_request("a"), _request("b")])
        assert isinstance(got[0], RuntimeError) and got[1].text == "ok"


# ---------------------------------------------------------------------------
# Pipelined ticks: streaming feature lookahead and offline collate prefetch
#
# Both changes are reorderings, so what has to be pinned is the *order* — which
# is invisible to a transcript comparison but is the entire point.  Each test
# below fails if its stage is moved back to where it used to be.
# ---------------------------------------------------------------------------


class _OrderRecorder:
    """Records the sequence of executor stages as they are entered."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def mark(self, name):
        def _record(*args, **kwargs):
            self.seen.append(name)
            return None

        return _record


def _lookahead_executor(order: _OrderRecorder, *, lookahead: bool):
    """A ``StreamingExecutor`` wired to record stage order and nothing else."""
    ex = StreamingExecutor.__new__(StreamingExecutor)
    running = [_request("s1")]
    for r in running:
        r.stream_id = 0

    def extract(reqs, cuda_stream=None):
        order.seen.append("extract")

    def forward(reqs):
        order.seen.append("forward")
        return {r.request_id: torch.zeros(1) for r in reqs}

    def decode(reqs, m):
        order.seen.append("decode")
        return []

    ex._scheduler = SimpleNamespace(
        schedule_streaming=lambda: ([], list(running)),
        finish_request=lambda rid: None,
    )
    ex._inp = SimpleNamespace(extract_streaming_batch=extract)
    ex._mr = SimpleNamespace(forward_streaming_step=forward, free_stream=lambda r: None)
    ex._op = SimpleNamespace(
        decode_streaming_batch=decode,
        finalize_streaming=lambda req: RequestOutput(req.request_id, "", [[]]),
        finalize_streaming_each=lambda reqs: [RequestOutput(r.request_id, "", [[]]) for r in reqs],
        fill_nbest_texts=lambda req, out: None,
        free_session=lambda r: None,
    )
    ex._config = SimpleNamespace(decoding_window=1, feature_config=None)
    ex._feat_stream = None
    ex._lookahead = lookahead
    return ex, running


class TestStreamingFeatureLookahead:
    """The pack has to run *behind* the encoder, not in front of it.

    ``pad+pin`` — the per-stream concat + ``audio_scale`` + write into pinned
    staging — is host work that issues no GPU operation, and it profiled as the
    largest single block of GPU-idle in a streaming step precisely because it
    sat ahead of the forward.  Moving it between the forward and the decode is
    the fix, and the decode is the boundary that makes the placement matter: it
    ends in a device->host readback, so anything after it overlaps nothing.
    """

    @staticmethod
    def _run(lookahead, monkeypatch):
        order = _OrderRecorder()
        ex, _ = _lookahead_executor(order, lookahead=lookahead)
        monkeypatch.setattr(Request, "has_ready_encoder_chunk", lambda self, w: True)
        monkeypatch.setattr(Request, "has_pending_audio", property(lambda self: True))
        ex.step()
        return order.seen

    def test_pipelined_extracts_between_the_forward_and_the_decode(self, monkeypatch):
        assert self._run(True, monkeypatch) == ["forward", "extract", "decode"]

    def test_serial_extracts_before_the_forward(self, monkeypatch):
        assert self._run(False, monkeypatch) == ["extract", "forward", "decode"]


class TestStreamingLookaheadDrains:
    """A stream's last chunk must still be forwarded, one step later.

    Under lookahead the features a step extracts are consumed by the *next*
    step, so the finalisation check has to keep a stream alive on the strength
    of a ready encoder chunk alone — its audio deque is already empty.  Getting
    this wrong finalises the stream one chunk early and silently truncates every
    transcript's last word.
    """

    def test_a_stream_is_not_finalised_while_a_chunk_is_still_unforwarded(self, monkeypatch):
        order = _OrderRecorder()
        ex, running = _lookahead_executor(order, lookahead=True)
        req = running[0]
        req.audio_final = True
        # The state right after the extract that consumed the last chunk: no
        # audio left, one encoder window built and not yet forwarded.
        monkeypatch.setattr(Request, "has_pending_audio", property(lambda self: False))
        monkeypatch.setattr(Request, "has_ready_encoder_chunk", lambda self, w: True)

        outs = ex.step()

        assert outs == [], "a stream with an unforwarded window is not drained"
        assert req.state is not RequestState.FINISHED

        # Next step: the window has been forwarded, nothing is left.
        monkeypatch.setattr(Request, "has_ready_encoder_chunk", lambda self, w: False)
        outs = ex.step()
        assert [o.request_id for o in outs] == ["s1"]


def _prefetch_executor(order: _OrderRecorder, batches, *, prefetch: bool):
    """An ``OfflineExecutor`` wired for the pipelined tick, on CPU.

    ``batches`` is consumed one per ``schedule_offline`` call, so the fixture can
    drive several ticks and watch where each stage lands.  ``_prefetch`` selects
    the tick shape and ``_collate_stream`` stays ``None``, so the collate runs
    inline and ``_StagedBatch.ready`` is ``None`` — the ordering under test is
    the host's, and it is the same with or without the side stream.
    """
    ex = OfflineExecutor.__new__(OfflineExecutor)
    queue = list(batches)

    def schedule_offline(limit=None, backlog=0):
        order.seen.append("schedule")
        return queue.pop(0) if queue else []

    def collate(chunk):
        order.seen.append("collate")
        return [r.request_id for r in chunk], torch.tensor([1] * len(chunk))

    def forward_offline(features, lengths):
        order.seen.append("forward")
        return SimpleNamespace(ids=list(features)), lengths

    def decode_offline(enc, lens, requests=None):
        order.seen.append("decode")
        return [RequestOutput(request_id=i, text=f"ok-{i}", tokens=[[1]]) for i in enc.ids]

    ex._scheduler = SimpleNamespace(
        schedule_offline=schedule_offline,
        split_offline_batch=lambda batch: ([batch], None),
        num_waiting_offline=0,
        # As the real scheduler answers for a row it has already handed out.
        abort_request=lambda request_id: None,
    )
    ex._mr = SimpleNamespace(forward_offline=forward_offline)
    ex._enable_packing = False
    ex._pending = {}
    ex._op = SimpleNamespace(
        strategy=SimpleNamespace(
            incremental=False, consumes="log_probs", has_pending=lambda: False
        ),
        decode_offline=decode_offline,
        fill_nbest_texts=lambda req, out: None,
    )
    ex._collate = collate
    ex._prefetch = prefetch
    ex._collate_stream = None
    ex._collate_done = None
    ex._queued = deque()
    ex._staged = None
    ex._rows_behind = 0
    ex._rows_forwarding = 0
    ex._skipped_admits = 0
    ex._decode_admit_window_ms = 0.0
    ex._max_batch_size = 8
    ex._max_decode_slots = None
    ex._metrics = build_metrics(enabled=False)
    return ex


class TestOfflineCollatePrefetch:
    """The next batch has to be selected and collated *after* the forward.

    Batch selection is pure host work and the collate's GPU work cannot start
    until it finishes, so in the serial tick both sit ahead of the encoder with
    nothing queued for the GPU — ~4 ms of a ~23.5 ms step at ``max_batch_size``
    256.  Issuing them after the forward puts them in the window where the GPU
    is busy.  Issued *before* the forward, they are once again the thing the GPU
    is idle for, which is exactly the state being replaced.
    """

    @staticmethod
    def _batches():
        return [[_request("a1"), _request("a2")], [_request("b1")]]

    def test_pipelined_stages_the_next_batch_after_the_forward(self):
        order = _OrderRecorder()
        ex = _prefetch_executor(order, self._batches(), prefetch=True)

        first = ex.step()

        # Priming collates once in front of the GPU — then the second batch's
        # schedule + collate land between this batch's forward and its decode.
        assert order.seen == [
            "schedule",
            "collate",
            "forward",
            "schedule",
            "collate",
            "decode",
        ]
        assert [o.request_id for o in first] == ["a1", "a2"]

    def test_serial_collates_before_the_forward(self):
        order = _OrderRecorder()
        ex = _prefetch_executor(order, self._batches(), prefetch=False)

        ex.step()

        assert order.seen == ["schedule", "collate", "forward", "decode"]

    def test_a_staged_batch_keeps_the_engine_pending(self):
        """A drain loop asks ``has_pending``; a staged batch is invisible to the
        scheduler queue and is not parked in ``_pending``, so without it the
        loop exits one tick before running the batch it just collated."""
        order = _OrderRecorder()
        ex = _prefetch_executor(order, self._batches(), prefetch=True)

        ex.step()  # returns batch a, stages batch b

        assert ex._staged is not None
        assert ex.has_pending(), "the staged batch must keep the drain loop alive"
        assert ex.num_running() == 1

        second = ex.step()
        assert [o.request_id for o in second] == ["b1"]
        assert not ex.has_pending()

    def test_every_request_comes_back_exactly_once(self):
        """Across ticks, with the pipeline priming and draining."""
        order = _OrderRecorder()
        batches = [[_request(f"r{i}")] for i in range(5)]
        ex = _prefetch_executor(order, [list(b) for b in batches], prefetch=True)

        seen: list[str] = []
        for _ in range(8):
            seen.extend(o.request_id for o in ex.step())

        assert seen == [f"r{i}" for i in range(5)]

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA side stream")
    def test_a_failed_side_stream_collate_is_retried_after_that_stream_drains(self):
        """The isolation pass collates again, on the main stream, into the staging
        the failed collate used: ``InputProcessor`` reuses one padded device batch
        and one pinned host pack for every collate.  A side-stream collate that
        raised after queueing its zero / copy / scale writes still has them in
        flight, and they land on whatever the retry put there -- a peer's audio,
        for instance.  So the retry starts only once that stream is idle.
        """
        order = _OrderRecorder()
        ex = _prefetch_executor(order, [[_request("a"), _request("b")]], prefetch=True)
        side = torch.cuda.Stream()
        ex._collate_stream = side
        stream_idle_at_retry: list[bool] = []

        def collate(chunk):
            if len(chunk) == 2:
                # Work queued on the side stream, then a refusal on the host.
                assert torch.cuda.current_stream() == side
                torch.cuda._sleep(int(5e8))
                raise ValueError("feature kernel refused the batch")
            stream_idle_at_retry.append(side.query())
            return [r.request_id for r in chunk], torch.tensor([1] * len(chunk))

        ex._collate = collate
        outs = ex.step()

        assert sorted(o.request_id for o in outs) == ["a", "b"]
        assert all(o.finish_reason is None for o in outs), "both rows decode on retry"
        assert stream_idle_at_retry == [True, True]


class TestOfflineBacklog:
    """What the scheduler's padding guard is told the engine holds.

    The next batch is selected while this one is in its forward, and by then the
    pipeline has taken it off ``_staged`` -- counted from the queue alone, a
    closed loop's load would read as whatever happened to be waiting, not as the
    requests in flight.
    """

    def test_the_batch_in_its_forward_is_counted(self):
        order = _OrderRecorder()
        ex = _prefetch_executor(
            order, [[_request("a1"), _request("a2")], [_request("b1")]], prefetch=True
        )
        seen = []
        inner = ex._scheduler.schedule_offline

        def spy(limit=None, backlog=0):
            seen.append(backlog)
            return inner(limit=limit, backlog=backlog)

        ex._scheduler.schedule_offline = spy
        ex.upstream_waiting = 5

        ex.step()

        # Priming selects with only the front-end's intake held; the next
        # selection runs during a1 + a2's forward.
        assert seen == [5, 7]
        assert ex._rows_forwarding == 0, "reset once the forward's tick is over"

    def test_the_capture_deferral_count_is_unchanged(self):
        """The deferral asks whether a full batch waits *behind* the forward."""
        ex = OfflineExecutor.__new__(OfflineExecutor)
        ex._scheduler = SimpleNamespace(num_waiting_offline=5)
        ex._queued = deque([([_request("q1"), _request("q2")], None)])
        ex._rows_behind = 3
        ex._rows_forwarding = 4
        ex.upstream_waiting = 6
        assert ex._waiting_behind() == 16
        assert ex._offline_backlog() == 20


def _overlap_executor(order: _OrderRecorder, batches):
    """``_prefetch_executor`` with a family that can queue its decode read-back."""
    ex = _prefetch_executor(order, batches, prefetch=True)

    def decode_offline_async(enc, lens, requests=None):
        order.seen.append("issue")

        def collect():
            order.seen.append("collect")
            return [RequestOutput(request_id=i, text=f"ok-{i}", tokens=[[1]]) for i in enc.ids]

        return collect

    ex._op.decode_offline_async = decode_offline_async
    ex._decode_overlap = True
    ex._inflight = None
    return ex


class TestAbortInThePipeline:
    """An abort reaches the rows the prefetch pipeline carries across ticks.

    Those rows have left the scheduler -- selected (``_queued``), collated
    (``_staged``) or decoding (``_inflight``) -- so an abort that asked only the
    scheduler missed them, and the cancelled request was forwarded, decoded and
    returned to the caller anyway.
    """

    def test_a_staged_row_runs_with_its_batch_and_returns_nothing(self):
        order = _OrderRecorder()
        batches = [[_request("a1")], [_request("b1"), _request("b2")]]
        ex = _prefetch_executor(order, batches, prefetch=True)
        assert [o.request_id for o in ex.step()] == ["a1"]
        assert [r.request_id for r in ex._staged.chunk] == ["b1", "b2"]

        ex.abort("b1")

        assert [o.request_id for o in ex.step()] == ["b2"]
        assert not ex.has_pending()

    def test_a_queued_row_is_never_collated(self):
        order = _OrderRecorder()
        batch = [_request("a"), _request("b"), _request("c")]
        ex = _prefetch_executor(order, [batch], prefetch=True)
        ex._scheduler.split_offline_batch = lambda rows: ([[r] for r in rows], None)
        collated: list[str] = []
        inner = ex._collate

        def collate(chunk):
            collated.extend(r.request_id for r in chunk)
            return inner(chunk)

        ex._collate = collate
        assert [o.request_id for o in ex.step()] == ["a"]  # b staged, c queued
        assert [r.request_id for chunk, _ in ex._queued for r in chunk] == ["c"]

        ex.abort("c")

        seen = [o.request_id for _ in range(3) for o in ex.step()]
        assert seen == ["b"]
        assert collated == ["a", "b"], "the aborted row reached the GPU"
        assert ex.num_running() == 0 and not ex.has_pending()

    def test_a_row_whose_decode_is_in_flight_returns_nothing(self):
        order = _OrderRecorder()
        ex = _prefetch_executor(order, [[_request("a1")], [_request("b1")]], prefetch=True)
        ex._decode_overlap = True
        decode = ex._op.decode_offline
        ex._op.decode_offline_async = lambda enc, lens, chunk: (lambda: decode(enc, lens))
        assert ex.step() == []  # a1's read-back is queued behind b1's forward
        assert ex._inflight is not None

        ex.abort("a1")

        assert [o.request_id for o in ex.step()] == ["b1"]
        assert not ex.has_pending()

    def test_an_id_reused_after_the_abort_still_gets_its_output(self):
        """Withheld by identity: a new request under the aborted id is answered."""
        order = _OrderRecorder()
        first, again = _request("x"), _request("x")
        ex = _prefetch_executor(order, [[_request("a")], [first], [again]], prefetch=True)
        assert [o.request_id for o in ex.step()] == ["a"]  # first is staged

        ex.abort("x")

        assert ex.step() == []  # first runs, its output withheld; again is staged
        outs = ex.step()
        assert [o.request_id for o in outs] == ["x"] and again.output is outs[0]
        assert first.output is not None and first.output is not outs[0]


class TestOfflineDecodeOverlap:
    """A batch's read-back is collected one tick later, behind the next forward.

    The blocking read-back ends a tick with the GPU's queue empty, and the host
    tail after it — token extraction, detokenization, finalisation — ran in
    front of an idle GPU (~1.1 ms of a ~9.3 ms Conformer tick at ``B = 32``).
    Collecting it only after the next batch's forward and decode are queued
    puts that tail behind GPU work.
    """

    def test_the_previous_batch_is_collected_after_this_ones_forward(self):
        order = _OrderRecorder()
        ex = _overlap_executor(order, [[_request("a")], [_request("b")], [_request("c")]])

        first = ex.step()
        # a is issued, b is staged behind it: a stays in flight.
        assert first == []
        assert order.seen == ["schedule", "collate", "forward", "issue", "schedule", "collate"]

        order.seen.clear()
        second = ex.step()
        # b's forward and decode are queued before a is read back.
        assert order.seen[:2] == ["forward", "issue"]
        assert order.seen.index("collect") > order.seen.index("issue")
        assert [o.request_id for o in second] == ["a"]

    def test_a_batch_with_nothing_behind_it_is_collected_in_its_own_tick(self):
        """No forward can hide its tail, so holding it a tick buys nothing and
        makes an issue-only tick look idle to the serving dispatcher."""
        order = _OrderRecorder()
        ex = _overlap_executor(order, [[_request("solo")]])

        out = ex.step()

        assert [o.request_id for o in out] == ["solo"]
        assert ex._inflight is None
        assert not ex.has_pending()

    def test_an_inflight_batch_keeps_the_engine_pending(self):
        order = _OrderRecorder()
        ex = _overlap_executor(order, [[_request("a1"), _request("a2")], [_request("b1")]])

        ex.step()

        assert ex._inflight is not None
        assert ex.has_pending()
        assert ex.num_running() == 3  # two in flight, one staged

    def test_every_request_comes_back_exactly_once(self):
        order = _OrderRecorder()
        batches = [[_request(f"r{i}")] for i in range(5)]
        ex = _overlap_executor(order, [list(b) for b in batches])

        seen: list[str] = []
        for _ in range(8):
            seen.extend(o.request_id for o in ex.step())

        assert seen == [f"r{i}" for i in range(5)]
        assert not ex.has_pending()

    def test_a_failed_collect_is_isolated_to_its_own_batch(self):
        """An error surfacing at read-back belongs to the in-flight batch, not to
        the batch whose forward was issued in the same tick."""
        order = _OrderRecorder()
        ex = _overlap_executor(order, [[_request("bad")], [_request("good")]])
        issue = ex._op.decode_offline_async

        def poisoned(enc, lens, requests=None):
            collect = issue(enc, lens, requests)
            if "bad" not in enc.ids:
                return collect

            def boom():
                raise RuntimeError("read-back failed")

            return boom

        ex._op.decode_offline_async = poisoned
        seen = {}
        for _ in range(4):
            for o in ex.step():
                seen[o.request_id] = o.finish_reason
        assert seen == {"bad": "error", "good": None}


class _ClosedLoopScheduler:
    """A FIFO queue that honours ``limit`` and splits a selection into chunks of
    at most ``budget`` rows, as the packed partitioner splits one at
    ``max_packed_frames``."""

    def __init__(self, budget: int):
        self.waiting: deque = deque()
        self.budget = budget
        self.limits: list = []

    def schedule_offline(self, limit=None, backlog=0):
        self.limits.append(limit)
        n = len(self.waiting) if limit is None else min(len(self.waiting), int(limit))
        return [self.waiting.popleft() for _ in range(n)]

    def split_offline_batch(self, batch):
        size = self.budget
        return [batch[i : i + size] for i in range(0, len(batch), size)], None

    @property
    def num_waiting_offline(self):
        return len(self.waiting)

    def abort_request(self, request_id):
        return None


def _closed_loop_executor(*, packing: bool, budget: int):
    """``_overlap_executor`` over :class:`_ClosedLoopScheduler`, packed or not."""
    ex = _overlap_executor(_OrderRecorder(), [])
    sched = _ClosedLoopScheduler(budget)
    ex._scheduler = sched
    ex._enable_packing = packing
    ex._max_batch_size = 64
    ex._inp = SimpleNamespace(frame_counts_exact=False)
    ex._mr.forward_offline_packed = lambda features, lengths, host_lengths: (
        SimpleNamespace(ids=list(features)),
        lengths,
    )
    return ex, sched


def _closed_loop(ex, sched, clients: int, ticks: int):
    """Run ``clients`` closed-loop requests for ``ticks`` ticks: every request that
    comes back is replaced at once, as a client sends its next one.  Returns the
    ticks that began with nothing staged -- a drained pipeline, collating with
    the GPU idle -- and the ids that came back."""
    made = 0

    def submit():
        nonlocal made
        sched.waiting.append(_request(f"r{made}"))
        made += 1

    for _ in range(clients):
        submit()
    drained, back = [], []
    for tick in range(ticks):
        if ex._staged is None:
            drained.append(tick)
        for out in ex.step():
            back.append(out.request_id)
            submit()
    return drained, back


class TestPackedPipelineShare:
    """A packed selection takes at most its share of the load per pipeline stage.

    The pipelined tick holds a closed loop's requests in three groups that move
    up a stage each tick; a selection that takes the whole queue keeps whatever
    split they had, and the token budget's uneven split of a drained queue
    leaves a group empty, which drains the pipeline again (U2++ at 64 clients:
    17 drains in 112 ticks, 1.21x the wall).  Padded selection is left alone:
    its guards already narrow a batch by its length mix.
    """

    @staticmethod
    def _executor(load, *, overlap=True, packing=True, consumes="log_probs", packs=False):
        ex = OfflineExecutor.__new__(OfflineExecutor)
        ex._mr = SimpleNamespace(packs_offline=packs)
        ex._enable_packing = packing
        ex._decode_overlap = overlap
        ex._op = SimpleNamespace(strategy=SimpleNamespace(consumes=consumes))
        ex._scheduler = SimpleNamespace(num_waiting_offline=load)
        ex._queued = deque()
        ex._rows_behind = 0
        ex._rows_forwarding = 0
        return ex

    @pytest.mark.parametrize(
        "load,overlap,share",
        [
            (64, True, 22),  # three stages: ceil(64 / 3)
            (22, True, 8),
            (21, True, None),  # a share under 8 rows: the queue is taken whole
            (16, True, None),
            (15, False, 8),  # two stages without the decode read-back overlapped
            (14, False, None),
            (1000, True, 334),  # a backlog: max_batch_size binds first
        ],
    )
    def test_the_share_is_the_load_over_the_stages(self, load, overlap, share):
        assert self._executor(load, overlap=overlap)._pipeline_share() == share

    def test_the_load_is_everything_the_engine_holds(self):
        ex = self._executor(20)
        ex._queued = deque([([_request("q1"), _request("q2")], None)])
        ex._rows_behind = 21
        ex._rows_forwarding = 19
        ex.upstream_waiting = 4
        assert ex._pipeline_share() == 22  # ceil((20 + 2 + 21 + 19 + 4) / 3)

    @pytest.mark.parametrize(
        "packing,consumes", [(False, "log_probs"), (True, "hidden"), (True, "both")]
    )
    def test_only_a_packed_forward_takes_a_share(self, packing, consumes):
        assert self._executor(64, packing=packing, consumes=consumes)._pipeline_share() is None

    def test_a_hidden_states_family_packs_where_the_runner_does(self):
        """Nemotron: the runner knows whether the encoder packs on this GPU."""
        ex = self._executor(64, consumes="hidden", packs=True)
        assert ex._pipeline_share() == 22
        calls = []
        ex._mr.encode_offline = lambda *a: calls.append(("padded", a)) or (None, None)
        ex._mr.encode_offline_packed = lambda *a: calls.append(("packed", a)) or (None, None)
        ex._forward_for("hidden", "x", "n", ({"prompt_ids": 1},), [3])
        ex._mr.packs_offline = False
        ex._forward_for("hidden", "x", "n", ({"prompt_ids": 1},), None)
        assert calls == [
            ("packed", ("x", "n", [3], {"prompt_ids": 1})),
            ("padded", ("x", "n", {"prompt_ids": 1})),
        ]

    def test_the_share_reaches_the_scheduler_as_its_limit(self):
        ex, sched = _closed_loop_executor(packing=True, budget=64)
        sched.waiting.extend(_request(f"r{i}") for i in range(30))
        ex.step()
        # Priming sees the 30 queued; the next selection, during the first
        # forward, sees them and the 10 rows in it.
        assert sched.limits == [10, 10]
        assert [len(c) for c, _ in ex._queued] == []
        assert len(ex._staged.chunk) == 10

    @pytest.mark.parametrize("clients", [24, 48, 64])
    def test_a_packed_closed_loop_keeps_a_batch_in_every_stage(self, clients):
        ex, sched = _closed_loop_executor(packing=True, budget=46)
        drained, back = _closed_loop(ex, sched, clients, ticks=60)
        assert drained == [0], "only the first tick may start with nothing staged"
        assert len(back) == len(set(back)), "every request comes back once"
        assert len(back) >= 55 * clients // 3

    def test_without_the_share_the_budget_split_drains_it(self):
        """The same loop with the whole queue taken: 64 requests split 46 + 18,
        and the empty third group drains the pipeline every few ticks."""
        ex, sched = _closed_loop_executor(packing=True, budget=46)
        ex._pipeline_share = lambda: None
        drained, back = _closed_loop(ex, sched, 64, ticks=60)
        assert len(drained) > 10
        assert len(back) == len(set(back))


class TestOfflinePrefetchOrdering:
    """The partitioner's length sort must still be undone per micro-batch.

    ``split_offline_batch`` returns indices that are flat over the *whole*
    scheduled batch, and its chunks no longer finish in the same tick, so the
    restore has to work from each chunk's own slice.  Treating those indices as
    positions within the chunk is an ``IndexError`` waiting for the first batch
    the scheduler actually splits.
    """

    def test_scattered_indices_restore_by_rank(self):
        outs = [RequestOutput(request_id=r, text=r, tokens=[[1]]) for r in ("c", "a", "b")]
        # Length-sorted chunk whose members came 7th, 2nd and 5th in the batch.
        restored = OfflineExecutor._restore_order(outs, [7, 2, 5])
        assert [o.request_id for o in restored] == ["a", "b", "c"]

    def test_a_full_permutation_matches_the_serial_restore(self):
        outs = [RequestOutput(request_id=r, text=r, tokens=[[1]]) for r in ("c", "a", "b")]
        order = [2, 0, 1]
        restored = OfflineExecutor._restore_order(outs, order)
        expected: list = [None] * 3
        for pos, orig in enumerate(order):  # the pre-pipeline restore, verbatim
            expected[orig] = outs[pos]
        assert restored == expected


class _DeferRecorder(LogProbRunner):
    """Records each capture-deferral decision the executor hands its runner."""

    def __init__(self) -> None:
        self.deferred: list[bool] = []
        self.inside = False
        self.forwards_inside: list[bool] = []

    @contextlib.contextmanager
    def _scope(self):
        self.inside = True
        try:
            yield
        finally:
            self.inside = False

    def deferring_offline_captures(self, defer):
        self.deferred.append(bool(defer))
        return self._scope()

    def forward_offline(self, features, lengths):
        self.forwards_inside.append(self.inside)
        return super().forward_offline(features, lengths)


class _OneShotOutput(FakeOutputProcessor):
    def decode_offline(self, enc_out, enc_lengths, requests=None):
        return self.strategy.decode_offline(enc_out, enc_lengths)


class _CappedScheduler(FakeScheduler):
    """Hands out at most ``cap`` requests a tick, as the real batch cap does."""

    def __init__(self, cap):
        super().__init__()
        self.cap = cap

    def schedule_offline(self, limit=None, backlog=0):
        return super().schedule_offline(self.cap if limit is None else min(limit, self.cap))


class TestOfflineCaptureDeferral:
    """A new offline-graph capture waits while a full batch is queued behind the forward.

    A capture holds the step ~100 ms, and every waiting request with it; see
    ``oasr/engine/offline_graph.py``, "Not while a backlog waits".
    """

    @staticmethod
    def _bare(*, waiting, queued, behind=0, upstream=0, enabled=True):
        ex = OfflineExecutor.__new__(OfflineExecutor)
        ex._scheduler = SimpleNamespace(num_waiting_offline=waiting)
        ex._queued = deque(([None] * n, None) for n in queued)
        ex._rows_behind = behind
        ex.upstream_waiting = upstream
        ex._max_batch_size = 4
        ex._defer_captures = enabled
        ex._mr = _DeferRecorder()
        return ex

    @pytest.mark.parametrize(
        "waiting, queued, behind, upstream, backlogged",
        [
            (4, [], 0, 0, True),
            (3, [], 0, 0, False),
            (1, [2, 1], 0, 0, True),
            (0, [3], 0, 0, False),
            (1, [], 3, 0, True),
            (0, [], 3, 0, False),
            (0, [], 0, 4, True),
            (1, [], 0, 3, True),
            (0, [], 0, 3, False),
        ],
    )
    def test_a_full_batch_waiting_defers(self, waiting, queued, behind, upstream, backlogged):
        """The queue, the rows selected but not collated yet, the batch read back
        behind the forward, and the requests a front-end has not submitted yet
        all wait on it."""
        ex = self._bare(waiting=waiting, queued=queued, behind=behind, upstream=upstream)
        with ex._capture_deferral():
            pass
        assert ex._mr.deferred == [backlogged]

    def test_the_engine_hands_the_front_ends_count_to_its_executor(self):
        """What the serving dispatcher calls before a tick; clamped at zero."""
        engine = ASREngine.__new__(ASREngine)
        engine._executor = self._bare(waiting=0, queued=[])
        engine.set_upstream_waiting(7)
        assert engine._executor.upstream_waiting == 7
        engine.set_upstream_waiting(-3)
        assert engine._executor.upstream_waiting == 0

    def test_an_executor_nobody_told_counts_none(self):
        """In-process there is no front-end, and nothing sets the count."""
        ex = OfflineExecutor.__new__(OfflineExecutor)
        assert ex.upstream_waiting == 0

    def test_switched_off_it_never_defers(self):
        ex = self._bare(waiting=100, queued=[], enabled=False)
        with ex._capture_deferral():
            pass
        assert ex._mr.deferred == []

    def test_a_runner_without_a_graph_cache_is_left_alone(self):
        ex = self._bare(waiting=100, queued=[])
        ex._mr = LogProbRunner()
        with ex._capture_deferral():
            pass

    def test_the_forward_runs_inside_the_decision(self):
        rec = _DeferRecorder()
        strat = OneShotStrategy(
            SimpleNamespace(max_new_tokens=8), _fake_detok(lambda ids: ""), _stub_ctc_model()
        )
        ex = OfflineExecutor(
            scheduler=_CappedScheduler(2),
            input_processor=FakeInputProcessor(),
            model_runner=rec,
            output_processor=_OneShotOutput(strat),
            device=torch.device("cpu"),
            max_batch_size=2,
        )
        for i in range(5):
            _admit(ex, f"r{i}")
        done = []
        for _ in range(3):
            done += [o.request_id for o in ex.step()]
        assert sorted(done) == [f"r{i}" for i in range(5)]
        # 3 wait behind the first pair, 1 behind the second, none behind the last.
        assert rec.deferred == [True, False, False]
        assert rec.forwards_inside == [True, True, True]

    def test_the_batch_read_back_behind_the_forward_counts(self):
        """The pipeline takes the in-flight batch off ``_inflight`` before the
        forward is issued, but its read-back still waits on that forward."""
        order = _OrderRecorder()
        batches = [[_request("a1"), _request("a2"), _request("a3")], [_request("b1")], []]
        ex = _overlap_executor(order, batches)
        ex._max_batch_size = 3
        ex._defer_captures = True
        seen: list = []
        ex._mr.deferring_offline_captures = lambda defer: (
            seen.append((defer, ex._rows_behind)) or contextlib.nullcontext()
        )

        ex.step()  # a forwarded with nothing behind; b staged
        ex.step()  # b forwarded while a's three rows are read back behind it
        assert seen == [(False, 0), (True, 3)]
        assert ex._rows_behind == 0
