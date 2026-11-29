# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""The capture guard keeps CUDA-graph captures and other threads' CUDA work apart.

A capture runs in ``"global"`` mode, so CUDA work from any other thread while it
is open fails *and* takes the capture down.  ``oasr-server --engine-workers 2``
was that: one worker's captures against the other worker's steps failed 299 of
800 offline requests (answered as empty transcripts) and crashed the process on
exit.  The guard is a readers-writer lock -- captures exclusive, every engine
entry point shared -- and these tests pin its contract on the CPU, then drive
two real engines on two threads.
"""

from __future__ import annotations

import os
import threading
import time

import pytest
import torch

from oasr.utils.capture_guard import CudaWorkLock, capture_guard, cuda_work

#: Long enough that a thread which *should* be blocked visibly is, short enough
#: to keep the suite fast.
_BLOCKED = 0.2


def _start(fn) -> threading.Thread:
    t = threading.Thread(target=fn, daemon=True)
    t.start()
    return t


class TestSharedHolders:
    def test_run_concurrently(self):
        """Two workers' steps must still overlap, or a second worker is pointless."""
        inside = threading.Barrier(2, timeout=5)

        def hold():
            with cuda_work():
                inside.wait()  # both inside at once, or BrokenBarrierError

        threads = [_start(hold) for _ in range(2)]
        for t in threads:
            t.join(5)
        assert not any(t.is_alive() for t in threads)

    def test_wait_for_an_open_capture(self):
        captured, entered = threading.Event(), threading.Event()
        release = threading.Event()

        def capture():
            with capture_guard():
                captured.set()
                release.wait(5)

        t = _start(capture)
        assert captured.wait(5)
        w = _start(lambda: (cuda_work().__enter__(), entered.set(), cuda_work().__exit__()))
        assert not entered.wait(_BLOCKED), "CUDA work ran inside another thread's capture"
        release.set()
        assert entered.wait(5)
        t.join(5)
        w.join(5)


class TestCapture:
    def test_waits_for_other_threads_cuda_work(self):
        holding, release, captured = threading.Event(), threading.Event(), threading.Event()

        def work():
            with cuda_work():
                holding.set()
                release.wait(5)

        t = _start(work)
        assert holding.wait(5)
        c = _start(lambda: (capture_guard().acquire(), captured.set(), capture_guard().release()))
        assert not captured.wait(_BLOCKED), "a capture opened under another thread's CUDA work"
        release.set()
        assert captured.wait(5)
        t.join(5)
        c.join(5)

    def test_upgrades_from_the_threads_own_shared_hold(self):
        """A capture is taken from inside a step, which already holds the guard shared."""
        done = threading.Event()

        def step():
            with cuda_work():
                with capture_guard():
                    with cuda_work():  # a helper the capture body calls
                        pass
                done.set()

        _start(step)
        assert done.wait(5), "upgrading from the thread's own shared hold deadlocked"

    def test_two_workers_upgrading_at_once_take_turns(self):
        """Both workers mid-step and both capturing: neither may wait for the other forever."""
        both_in = threading.Barrier(2, timeout=5)
        intervals = []
        lock = threading.Lock()

        def worker():
            with cuda_work():
                both_in.wait()
                with capture_guard():
                    start = time.monotonic()
                    time.sleep(0.05)
                    with lock:
                        intervals.append((start, time.monotonic()))

        threads = [_start(worker) for _ in range(2)]
        for t in threads:
            t.join(5)
        assert not any(t.is_alive() for t in threads), "two upgrading workers deadlocked"
        (a0, a1), (b0, b1) = sorted(intervals)
        assert a1 <= b0, "two captures were open at the same time"

    def test_a_waiting_capture_is_not_starved_by_new_work(self):
        """New shared holders queue behind a waiting capture, so busy workers cannot starve it."""
        holding, release = threading.Event(), threading.Event()
        order = []

        def long_step():
            with cuda_work():
                holding.set()
                release.wait(5)

        def capture():
            with capture_guard():
                order.append("capture")

        def late_step():
            with cuda_work():
                order.append("late step")

        t = _start(long_step)
        assert holding.wait(5)
        c = _start(capture)
        time.sleep(_BLOCKED)  # the capture is now waiting for long_step
        late = _start(late_step)
        time.sleep(_BLOCKED)
        assert order == [], "a new shared holder slipped past a waiting capture"
        release.set()
        for th in (t, c, late):
            th.join(5)
        assert order == ["capture", "late step"]

    def test_is_reentrant(self):
        with capture_guard():
            with capture_guard():
                with cuda_work():
                    pass
        with cuda_work():
            with cuda_work():
                pass

    def test_release_by_a_non_holder_raises(self):
        with pytest.raises(RuntimeError):
            capture_guard().release()
        with pytest.raises(RuntimeError):
            cuda_work().__exit__(None, None, None)


class TestCudaWorkLock:
    """The engine's lock: holding it holds the shared side of the guard."""

    def test_holder_keeps_captures_out(self):
        lock = CudaWorkLock()
        holding, release, captured = threading.Event(), threading.Event(), threading.Event()

        def entry_point():
            with lock:
                with lock:  # re-entrant, as run() -> step() needs
                    holding.set()
                    release.wait(5)

        t = _start(entry_point)
        assert holding.wait(5)
        c = _start(lambda: (capture_guard().acquire(), captured.set(), capture_guard().release()))
        assert not captured.wait(_BLOCKED)
        release.set()
        assert captured.wait(5)
        t.join(5)
        c.join(5)

    def test_waiting_for_the_engine_lock_holds_no_shared_slot(self):
        """Lock order: engine lock first, so a thread queued on it cannot keep a capture waiting."""
        lock = CudaWorkLock()
        owner_in, queued_started = threading.Event(), threading.Event()
        owner_release, captured = threading.Event(), threading.Event()

        def owner():
            with lock:
                owner_in.set()
                queued_started.wait(5)
                time.sleep(_BLOCKED)  # `queued` is now blocked on the engine lock
                with capture_guard():  # an upgrade, from inside the entry point
                    captured.set()
                owner_release.wait(5)

        def queued():
            queued_started.set()
            with lock:
                pass

        o = _start(owner)
        assert owner_in.wait(5)
        q = _start(queued)
        assert captured.wait(5), "a thread waiting for the engine lock blocked the capture"
        owner_release.set()
        o.join(5)
        q.join(5)


# --------------------------------------------------------------------------
# Two real engines on two threads
# --------------------------------------------------------------------------


@pytest.mark.cuda
@pytest.mark.slow
def test_two_engines_on_two_threads_capture_without_failing_each_other(ckpt_dir, wav_dir):
    """``--engine-workers 2`` in miniature: varied lengths keep both engines capturing.

    Without the shared side on the engine lock, each engine's first-seen-shape
    captures ran against the other's admissions and forwards: requests failed
    with ``operation not permitted when stream is capturing`` and came back
    with ``finish_reason="error"``.
    """
    import soundfile as sf

    from oasr.engine import ASREngine, EngineConfig

    files = sorted(f for f in os.listdir(wav_dir) if f.endswith(".wav"))[:48]
    waves = [torch.from_numpy(sf.read(os.path.join(wav_dir, f), dtype="float32")[0]) for f in files]
    engines = [
        ASREngine(EngineConfig(ckpt_dir=ckpt_dir, service_mode="offline", max_batch_size=8))
        for _ in range(2)
    ]
    results = [[], []]
    errors = []

    def drive(i: int) -> None:
        eng = engines[i]
        try:
            # Staggered admissions in varying group sizes, so new (B, T) shapes
            # keep being captured while the other engine is busy.
            mine = waves[i::2]
            pending = set()
            pos, group = 0, 1
            while pos < len(mine) or pending:
                if pos < len(mine):
                    for w in mine[pos : pos + group]:
                        pending.add(eng.add_request(w, streaming=False))
                    pos += group
                    group = group % 5 + 1
                for out in eng.step():
                    if out.finished:
                        pending.discard(out.request_id)
                        results[i].append(out)
        except BaseException as exc:  # surfaced on the main thread
            errors.append(exc)

    try:
        threads = [threading.Thread(target=drive, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(600)
    finally:
        for eng in engines:
            eng.shutdown()

    assert not errors, errors
    outputs = results[0] + results[1]
    assert len(outputs) == len(waves)
    failed = [o for o in outputs if o.finish_reason == "error" or not o.text.strip()]
    assert not failed, f"{len(failed)} of {len(outputs)} requests failed or came back empty"
