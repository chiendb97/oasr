# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Keep CUDA-graph capture and CUDA work on other threads apart.

``torch.cuda.graph`` captures in ``"global"`` mode, in which the driver refuses
an allocation, a pinned-memory request or a synchronisation from *any* thread
while a capture is open, and the refusal invalidates the capture as well.  So a
capture must never overlap CUDA work on another thread, and there are three
sources of it in a process:

* **A second thread of the same engine**: the offline VAD detector
  (``vad.mode="segment"`` with ``vad.device="cuda"``), whose batches failed with
  ``operation not permitted when stream is capturing`` whenever the step thread
  was capturing a first-seen shape -- and the capture was lost too.
* **Another engine in the process**: ``oasr-server --engine-workers 2`` runs two
  step threads.  With a lock held by captures only, one worker's admissions,
  pinned buffers and forwards ran straight through the other's captures:
  offline, 299 of 800 requests failed and the process segfaulted on exit.
* **Construction**: a second engine loading weights while the first captures.

The guard is a readers-writer lock.  A capture takes it **exclusively**
(:func:`capture_guard`); everything else that issues CUDA work takes it
**shared** (:func:`cuda_work`, and every :class:`CudaWorkLock` holder -- the
engine's own lock is one).  Shared holders run concurrently with each other, so
two workers' steps still overlap; only a capture waits for them, and they wait
for it.  Captures are rare (start-up and first-seen shapes) and a few tens of
milliseconds long.

A capture is taken from inside a step, which already holds the guard shared, so
an exclusive request from a shared holder is an *upgrade*: while it waits, the
thread counts as parked, and two workers upgrading at once do not wait on each
other -- one captures while the other stays parked.  A waiting capture blocks
new shared holders, so a busy worker cannot starve it.  Everything is
re-entrant per thread, in both modes.

Switching the captures to ``"thread_local"`` mode would lift the driver's
refusal without a lock, but not the hazard: work from another engine could then
run *into* an open capture (allocations, stream waits) instead of failing.
"""

from __future__ import annotations

import threading
from typing import Dict, Optional, Set

__all__ = ["CudaWorkLock", "capture_guard", "cuda_work"]


class _CaptureGuard:
    """Re-entrant readers-writer lock: captures exclusive, CUDA work shared."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        #: Shared depth per thread.
        self._shared: Dict[int, int] = {}
        #: Shared holders waiting to upgrade: they issue no CUDA work while parked.
        self._parked: Set[int] = set()
        self._owner: Optional[int] = None
        self._depth = 0
        self._waiting = 0

    # -- exclusive: a capture ------------------------------------------------

    def acquire(self) -> bool:
        me = threading.get_ident()
        with self._cond:
            if self._owner == me:
                self._depth += 1
                return True
            self._waiting += 1
            if me in self._shared:
                self._parked.add(me)
                # Another upgrader may have been waiting for this thread alone.
                self._cond.notify_all()
            try:
                while not self._free_for(me):
                    self._cond.wait()
            finally:
                self._waiting -= 1
                self._parked.discard(me)
            self._owner, self._depth = me, 1
            return True

    def release(self) -> None:
        with self._cond:
            if self._owner != threading.get_ident():
                raise RuntimeError("capture_guard released by a thread that does not hold it")
            self._depth -= 1
            if self._depth == 0:
                self._owner = None
                self._cond.notify_all()

    def _free_for(self, me: int) -> bool:
        if self._owner is not None:
            return False
        return all(t == me or t in self._parked for t in self._shared)

    def __enter__(self) -> "_CaptureGuard":
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()

    # -- shared: CUDA work ---------------------------------------------------

    def acquire_shared(self) -> None:
        me = threading.get_ident()
        with self._cond:
            depth = self._shared.get(me)
            if depth is None and self._owner != me:
                # A new holder waits behind a capture that is waiting or running.
                while self._owner is not None or self._waiting:
                    self._cond.wait()
            self._shared[me] = (depth or 0) + 1

    def release_shared(self) -> None:
        me = threading.get_ident()
        with self._cond:
            depth = self._shared.get(me)
            if depth is None:
                raise RuntimeError("cuda_work released by a thread that does not hold it")
            if depth > 1:
                self._shared[me] = depth - 1
            else:
                del self._shared[me]
                self._cond.notify_all()


class _Shared:
    """``with cuda_work():`` -- the shared side of the guard."""

    __slots__ = ("_guard",)

    def __init__(self, guard: _CaptureGuard) -> None:
        self._guard = guard

    def __enter__(self) -> None:
        self._guard.acquire_shared()

    def __exit__(self, *exc: object) -> None:
        self._guard.release_shared()


_GUARD = _CaptureGuard()
_SHARED = _Shared(_GUARD)


def capture_guard() -> _CaptureGuard:
    """Hold while a CUDA-graph capture is open: no other thread runs CUDA work."""
    return _GUARD


def cuda_work() -> _Shared:
    """Hold while issuing CUDA work off a step: it then never overlaps a capture."""
    return _SHARED


class CudaWorkLock:
    """A re-entrant lock whose holder also holds :func:`cuda_work`.

    The engine's lock, so every public entry point that can touch the GPU is
    kept out of other threads' captures without each one remembering to.  The
    engine lock comes first: a thread waiting for it holds no shared slot, so it
    cannot keep a capture waiting.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()

    def acquire(self) -> bool:
        self._lock.acquire()
        try:
            _GUARD.acquire_shared()
        except BaseException:
            self._lock.release()
            raise
        return True

    def release(self) -> None:
        _GUARD.release_shared()
        self._lock.release()

    def __enter__(self) -> "CudaWorkLock":
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
