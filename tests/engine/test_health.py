"""A dead device is reported as a dead engine, not as one failed request after another.

The executors answer a failure per request so one bad batch does not take the
tick.  After a sticky CUDA error -- a device-side assert, an illegal address, a
lost GPU -- that isolation answers every later request with an error, for ever,
from a server that still reports ready.  The engine probes its device after any
step that failed a request, and raises once the probe fails.

It raises *before* anything is released, and keeps the failing frames alive:
PyTorch ends the process at the first page-locked tensor freed on a dead device.
"""

from __future__ import annotations

import gc
import subprocess
import sys
import textwrap
import threading
import weakref
from types import SimpleNamespace

import pytest
import torch

from oasr.engine import EngineDeadError, health
from oasr.engine.engine import ASREngine
from oasr.engine.health import DeviceProbe, failed_for_an_engine_reason, sticky_cuda_error
from oasr.engine.request import RequestOutput


def _ok(rid="ok"):
    return RequestOutput(request_id=rid, text="hello", tokens=[[1]], finished=True)


def _failed(rid="bad", stage="offline_forward"):
    return RequestOutput(
        request_id=rid,
        text="",
        tokens=[[]],
        finished=True,
        finish_reason="error",
        error_stage=stage,
    )


def _partial(rid="stream"):
    return RequestOutput(request_id=rid, text="he", tokens=[[1]], finished=False)


class _Probe:
    """A device that answers until it is told it has died."""

    def __init__(self):
        self.dead = None
        self.asked = 0

    def failure(self):
        self.asked += 1
        return self.dead


class _Executor:
    streaming = False

    def __init__(self):
        self.script = []
        self.aborted = []

    def step(self):
        item = self.script.pop(0) if self.script else []
        if isinstance(item, BaseException):
            raise item
        return item

    def num_running(self):
        return 0

    def num_waiting(self):
        return 0

    def abort(self, request_id):
        self.aborted.append(request_id)


@pytest.fixture(autouse=True)
def probe():
    """The one watched device of each test: a fake that answers until told it died.

    What is watched is the process's, so whatever other tests registered is put
    back afterwards -- and nothing these tests kill stays dead.
    """
    saved = (dict(health._probes), dict(health._dead), list(health._kept))
    health._forget_for_tests()
    fake = _Probe()
    health._probes["cpu"] = fake  # the device every engine of these tests is on
    yield fake
    health._forget_for_tests()
    health._probes.update(saved[0])
    health._dead.update(saved[1])
    health._kept.extend(saved[2])


def _engine():
    """An ``ASREngine`` with only what ``step`` touches; no checkpoint, no device."""
    eng = ASREngine.__new__(ASREngine)
    eng._lock = threading.RLock()
    eng._device = torch.device("cpu")
    eng._executor = _Executor()
    eng._vad_worker = None
    eng._overlap_admit = False
    eng._longform = None
    eng._prep = None
    eng._metrics = SimpleNamespace(enabled=False)
    eng._input_processor = SimpleNamespace(wants_pinned_trim=False)
    return eng


class TestTheStepAsksTheDevice:
    def test_a_step_that_fails_nothing_does_not_probe(self, probe):
        eng = _engine()
        eng._executor.script = [[_ok()], [], [_partial()]]
        for _ in range(3):
            eng.step()
        assert probe.asked == 0 and eng.dead_reason is None

    def test_a_failed_request_on_a_live_device_is_only_a_failed_request(self, probe):
        eng = _engine()
        eng._executor.script = [[_ok(), _failed()]]
        outputs = eng.step()
        assert [o.request_id for o in outputs] == ["ok", "bad"]
        assert probe.asked == 1 and eng.dead_reason is None

    def test_a_failed_request_on_a_dead_device_raises(self, probe):
        eng = _engine()
        probe.dead = "RuntimeError: CUDA error: device-side assert triggered"
        eng._executor.script = [[_failed()]]
        with pytest.raises(EngineDeadError, match="device-side assert triggered"):
            eng.step()
        assert "restart it" in eng.dead_reason

    def test_a_raised_step_keeps_its_own_error_while_the_device_lives(self, probe):
        eng = _engine()
        eng._executor.script = [KeyError("scheduler bug")]
        with pytest.raises(KeyError, match="scheduler bug"):
            eng.step()
        assert probe.asked == 1 and eng.dead_reason is None

    def test_a_raised_step_on_a_dead_device_is_reported_as_the_device(self, probe):
        eng = _engine()
        probe.dead = "RuntimeError: CUDA error: an illegal memory access was encountered"
        cause = RuntimeError("CUDA error: an illegal memory access was encountered")
        eng._executor.script = [cause]
        with pytest.raises(EngineDeadError) as raised:
            eng.step()
        assert raised.value.__cause__ is cause

    def test_an_engine_side_admission_failure_is_probed_on_the_next_step(self, probe):
        eng = _engine()
        row = eng._admission_failed("r1", RuntimeError("pool exhausted"))
        assert row["kind"] == "internal"
        probe.dead = "RuntimeError: CUDA error: unspecified launch failure"
        with pytest.raises(EngineDeadError):
            eng.step()  # fails nothing itself

    def test_a_request_side_admission_failure_is_not(self, probe):
        eng = _engine()
        assert "kind" not in eng._admission_failed("r1", ValueError("top_p out of range"))
        eng.step()
        assert probe.asked == 0


class TestADeadEngineRefusesEverything:
    @pytest.fixture
    def dead(self, probe):
        eng = _engine()
        probe.dead = "RuntimeError: CUDA error: device-side assert triggered"
        eng._executor.script = [[_failed()]]
        with pytest.raises(EngineDeadError):
            eng.step()
        return eng

    def test_every_later_step_raises_without_running(self, dead):
        dead._executor.script = [[_ok()]]
        with pytest.raises(EngineDeadError):
            dead.step()
        assert dead._executor.script, "a dead engine ran its executor"

    def test_single_admissions_raise(self, dead):
        with pytest.raises(EngineDeadError):
            dead.add_request(torch.zeros(16000))
        with pytest.raises(EngineDeadError):
            dead.add_streaming_request()
        with pytest.raises(EngineDeadError):
            dead.feed_chunk("r", torch.zeros(160))

    def test_bulk_admission_answers_each_spec_as_the_engines_fault(self, dead):
        rows = dead.add_requests_batch_checked([{"request_id": "a"}, {"request_id": "b"}])
        assert [r["request_id"] for r in rows] == ["a", "b"]
        assert all(r["kind"] == "internal" and "EngineDeadError" in r["error"] for r in rows)

    def test_abort_touches_nothing(self, dead):
        dead.abort_request("a")
        assert dead._executor.aborted == []

    def test_the_health_check_reports_it(self, dead):
        assert "device-side assert" in dead.health_check()


class TestTheIdleHealthCheck:
    def test_a_live_device_answers_none(self, probe):
        eng = _engine()
        assert eng.health_check() is None and probe.asked == 1

    def test_a_device_lost_between_requests_is_found(self, probe):
        eng = _engine()
        probe.dead = "RuntimeError: CUDA error: GPU is lost"
        assert "GPU is lost" in eng.health_check()
        with pytest.raises(EngineDeadError):
            eng.step()


class TestADeviceIsTheProcesss:
    """Two engine workers on one device share its CUDA context."""

    def test_a_death_one_engine_found_stops_the_other(self, probe):
        first, second = _engine(), _engine()
        probe.dead = "RuntimeError: CUDA error: device-side assert triggered"
        first._executor.script = [[_failed()]]
        with pytest.raises(EngineDeadError):
            first.step()
        second._executor.script = [[_ok()]]
        with pytest.raises(EngineDeadError):
            second.step()
        assert second._executor.script, "the second engine ran on a dead device"
        assert second.dead_reason == first.dead_reason
        second.abort_request("r")  # releases nothing either
        assert second._executor.aborted == []

    def test_no_page_locked_buffer_is_offered_on_a_dead_device(self, probe):
        eng = _engine()
        eng._input_processor = SimpleNamespace(new_audio_buffer=lambda n: torch.zeros(n))
        assert eng.new_audio_buffer(16) is not None
        probe.dead = "RuntimeError: CUDA error: GPU is lost"
        assert eng.health_check() is not None
        assert eng.new_audio_buffer(16) is None

    def test_shutdown_releases_nothing_on_a_dead_device(self, probe):
        eng = _engine()
        probe.dead = "RuntimeError: CUDA error: GPU is lost"
        eng.health_check()
        eng.shutdown()  # would raise on the fake executor's missing shutdown()

    def test_an_unwatched_engine_is_never_declared_dead(self):
        health._forget_for_tests()
        eng = _engine()
        eng._executor.script = [[_failed()]]
        assert len(eng.step()) == 1 and eng.dead_reason is None

    def test_an_engine_on_another_device_is_not_touched(self, probe):
        """A context is a device's: a fault on one GPU says nothing about the next."""
        other = _Probe()
        other.dead = "RuntimeError: CUDA error: device-side assert triggered"
        health._probes["cuda:7"] = other
        with pytest.raises(EngineDeadError):
            health.raise_if_device_died(RuntimeError("x"), "a failure", torch.device("cuda:7"))
        assert health.dead_reason(torch.device("cuda:7")) is not None

        eng = _engine()  # on the device the fixture's live probe watches
        eng._executor.script = [[_failed()], [_ok()]]
        assert len(eng.step()) == 1 and len(eng.step()) == 1
        assert eng.dead_reason is None

    def test_cuda_and_cuda_zero_are_one_device(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        assert health._key(torch.device("cuda")) == health._key("cuda:0") == "cuda:0"
        assert health._key(torch.device("cpu")) == "cpu"


class _Buffer:
    """Stands in for a page-locked tensor: the test watches whether it is freed."""


class TestNothingIsFreedOnceTheDeviceHasDied:
    """PyTorch ends the process at the first pinned tensor freed on a dead device."""

    @staticmethod
    def _fail_while_holding_a_buffer(refs):
        held = _Buffer()
        refs.append(weakref.ref(held))
        raise RuntimeError("CUDA error: device-side assert triggered")

    def _handle(self, refs):
        try:
            self._fail_while_holding_a_buffer(refs)
        except RuntimeError as exc:
            health.raise_if_device_died(exc, "a test failure")

    def test_on_a_live_device_the_failing_frame_is_released(self, probe):
        refs = []
        self._handle(refs)
        gc.collect()
        assert refs[0]() is None and probe.asked == 1

    def test_on_a_dead_device_it_is_kept_for_good(self, probe):
        refs = []
        probe.dead = "RuntimeError: CUDA error: device-side assert triggered"
        with pytest.raises(EngineDeadError) as raised:
            self._handle(refs)
        cause = raised.value.__cause__
        del raised
        gc.collect()
        assert refs[0]() is not None, "the buffer in the failing frame was freed"
        assert any(kept is cause for kept in health._kept)

    def test_every_handler_asks_before_it_touches_anything(self, probe):
        """Each is given arguments it cannot use: only the check can run first."""
        from oasr.engine.decode.incremental import IncrementalArStrategy
        from oasr.engine.executor.offline import OfflineExecutor
        from oasr.engine.executor.streaming import StreamingExecutor

        probe.dead = "RuntimeError: CUDA error: device-side assert triggered"
        exc = RuntimeError("CUDA error: device-side assert triggered")
        offline = OfflineExecutor.__new__(OfflineExecutor)
        streaming = StreamingExecutor.__new__(StreamingExecutor)
        for handle in (
            lambda: offline._isolate_failure(None, exc, None, None),
            lambda: offline.reject_prep(None, exc),
            lambda: streaming._fail_cohort(None, exc, "streaming_forward"),
            # Abstract, so called unbound: `self` is one more thing it cannot use.
            lambda: IncrementalArStrategy._fail_group(None, None, exc),
        ):
            with pytest.raises(EngineDeadError):
                handle()


class TestAWedgedStep:
    """What the dispatcher counts a run of: every request failed, the device is fine."""

    def test_every_request_failing_in_the_forward_is_the_engines(self):
        assert failed_for_an_engine_reason([_failed("a"), _failed("b", "streaming_forward")])

    @pytest.mark.parametrize("stage", ["offline_oom", "prefill_oom", "offline_prep", "vad"])
    def test_out_of_memory_and_the_requests_own_stages_are_not(self, stage):
        assert not failed_for_an_engine_reason([_failed("a"), _failed("b", stage)])

    def test_one_success_clears_it(self):
        assert not failed_for_an_engine_reason([_failed(), _ok()])

    def test_a_step_that_finished_nothing_says_nothing(self):
        assert not failed_for_an_engine_reason([])
        assert not failed_for_an_engine_reason([_partial()])

    def test_the_engine_publishes_it_per_step(self):
        eng = _engine()
        eng._executor.script = [[_failed()], [_ok()], KeyError("x")]
        eng.step()
        assert eng.last_step_failed_everything
        eng.step()
        assert not eng.last_step_failed_everything
        eng._last_step_failed_everything = True
        with pytest.raises(KeyError):
            eng.step()
        assert not eng.last_step_failed_everything  # a raise is counted as a raise


class TestNamingAStickyError:
    def test_the_documented_ones_are_named(self):
        exc = RuntimeError("CUDA error: device-side assert triggered\nCUDA kernel errors might be")
        assert sticky_cuda_error(exc) == "device-side assert triggered"

    def test_the_cause_chain_is_walked(self):
        try:
            try:
                raise RuntimeError("CUDA error: unspecified launch failure")
            except RuntimeError as inner:
                raise ValueError("capture failed") from inner
        except ValueError as outer:
            assert sticky_cuda_error(outer) == "unspecified launch failure"

    def test_out_of_memory_is_not_sticky(self):
        assert sticky_cuda_error(RuntimeError("CUDA error: out of memory")) is None
        assert sticky_cuda_error(RuntimeError("CUDA out of memory. Tried to allocate")) is None

    def test_the_words_alone_are_not_a_cuda_error(self):
        assert sticky_cuda_error(RuntimeError("unknown error in the tokenizer")) is None
        assert sticky_cuda_error(None) is None


class TestTheProbe:
    def test_a_cpu_engine_has_nothing_to_probe(self):
        assert DeviceProbe(torch.device("cpu")).failure() is None

    @pytest.mark.cuda
    def test_a_live_device_passes_and_allocates_nothing(self, device):
        if device.type != "cuda":
            pytest.skip("needs a CUDA device")
        probe = DeviceProbe(device)
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_allocated(device)
        for _ in range(5):
            assert probe.failure() is None
        assert torch.cuda.memory_allocated(device) == before

    @pytest.mark.cuda
    def test_a_real_device_side_assert_fails_it_and_out_of_memory_does_not(self, device):
        """In a child process: the assert takes the CUDA context with it.

        This is the assumption the whole design rests on -- that a sticky error
        is returned again by the next call -- checked against the driver rather
        than against a message.
        """
        if device.type != "cuda":
            pytest.skip("needs a CUDA device")
        script = textwrap.dedent("""
            import torch
            from oasr.engine.health import DeviceProbe, sticky_cuda_error

            device = torch.device("cuda")
            probe = DeviceProbe(device)
            print("live:", probe.failure())
            try:
                torch.empty(1 << 50, device=device)
            except torch.cuda.OutOfMemoryError:
                print("after-oom:", probe.failure())
            table = torch.zeros(4, device=device)
            try:
                table[torch.tensor([10], device=device)].sum().item()
            except Exception as exc:
                print("named:", sticky_cuda_error(exc))
            print("after-assert:", probe.failure())
            print("again:", probe.failure())
            """)
        done = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
        )
        out = dict(line.split(": ", 1) for line in done.stdout.splitlines() if ": " in line)
        assert out.get("live") == "None", done.stdout + done.stderr[-2000:]
        assert out.get("after-oom") == "None", done.stdout
        assert "device-side assert triggered" in out.get("after-assert", ""), done.stdout
        assert out["again"] == out["after-assert"], "the error did not stay"
        assert out.get("named") in ("device-side assert triggered", "None")
