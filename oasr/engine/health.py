# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Whether the engine's device can still run a kernel.

Some CUDA errors are *sticky*: a device-side assert, an illegal address, an
unspecified launch failure, a device that fell off the bus.  The context is gone
for the life of the process, every later call returns the same error, and the
only remedy is a new process.

The engine isolates failures per request on purpose: one bad batch must not
take the tick.  After a sticky error that isolation is exactly wrong.  Every
request from then on fails in milliseconds with an ordinary-looking error, the
engine keeps ticking, and a server that reports "ready" keeps being sent
traffic -- by least-loaded routing, *more* of it, because it answers fastest.

Recognising a sticky error from its message would be a guess at a vocabulary
that belongs to the driver.  So the engine asks the device instead:
:class:`DeviceProbe` launches one kernel on a tensor it already owns and waits
for it.  A live context runs it in tens of microseconds; a dead one returns its
error again.  The message is used to *name* what happened
(:func:`sticky_cuda_error`), never to decide it.

Nothing may be freed once a device is dead
------------------------------------------
PyTorch records a CUDA event when a page-locked host tensor is freed, and on a
dead context that call throws inside a destructor: the process is ended by
``std::terminate`` at the first pinned tensor to go out of scope, with every
client in flight cut off mid-response.  The engine frees such tensors all the
time -- a request's audio, a collate's lengths, a decode loop's read-back.

So :func:`raise_if_device_died` is the **first** statement of every handler that
turns a failure into per-request errors: on a dead device it raises before the
handler's clean-up releases anything, and it keeps the failing exception -- and
through its traceback, every frame that was unwinding and every tensor those
frames hold -- alive for the rest of the process.  From there the engine refuses
every entry point, and the server answers what is in flight and exits without
tearing anything down.  It does not always get that far: a tensor freed between
the fault and the first handler ends the process the hard way, which is still
an exit with a failure status.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, Iterable, List, Optional

import torch

__all__ = [
    "DeviceProbe",
    "EngineDeadError",
    "dead_reason",
    "failed_for_an_engine_reason",
    "raise_if_device_died",
    "sticky_cuda_error",
    "watch",
]

logger = logging.getLogger(__name__)


class EngineDeadError(RuntimeError):
    """The engine's device cannot run another kernel; the process must be replaced.

    Raised by :meth:`ASREngine.step` -- and by every entry point after it --
    once the device probe has failed.  It is not a per-request error: nothing
    the engine is asked from here on can succeed.

    A program that embeds the engine should end the process on it, and with
    ``os._exit`` rather than a normal exit: the interpreter's teardown frees the
    engine's page-locked buffers, and PyTorch aborts on the first one.
    """


#: Error strings the CUDA runtime documents as leaving the process unable to
#: use the device again ("To continue using CUDA, the process must be terminated
#: and relaunched").  Out of memory is not one of them, and neither is a
#: launcher's own argument check: both leave the context usable.
_STICKY = (
    "device-side assert triggered",
    "an illegal memory access was encountered",
    "unspecified launch failure",
    "an illegal instruction was encountered",
    "misaligned address",
    "invalid program counter",
    "hardware stack error",
    "uncorrectable ECC error encountered",
    "the launch timed out and was terminated",
    "GPU is lost",
    "unknown error",
)

#: Stages at which a request fails for a reason that is its own: its audio
#: could not be prepared, or the speech detector could not read it.
_REQUEST_STAGES = frozenset({"offline_prep", "vad"})


def failed_for_an_engine_reason(outputs: Iterable[Any]) -> bool:
    """Whether every request these outputs finished failed, and none for its own reason.

    ``True`` for a step that answered at least one request and answered all of
    them with an error from the forward or the decode.  Running out of memory
    is left out (``*_oom``): it says the batch was too large for the memory
    free at that moment, which a smaller request or a quieter co-tenant fixes.
    So are the stages a request fails for what it carries.  A run of such
    steps, with the device still answering its probe, is how a *wedged* engine
    looks from outside: a module that will not build, an exhausted pool.
    """
    finished = 0
    for out in outputs:
        if not out.finished:
            continue
        finished += 1
        if out.finish_reason != "error":
            return False
        stage = out.error_stage or ""
        if stage in _REQUEST_STAGES or stage.endswith("_oom"):
            return False
    return finished > 0


def sticky_cuda_error(exc: Optional[BaseException]) -> Optional[str]:
    """The sticky CUDA error behind ``exc``, or ``None``.

    Walks the cause chain, because a capture or a fallback usually wraps the
    launch that failed.  Used to word a log line; whether the engine is dead is
    the probe's answer, not this one's.
    """
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        text = str(exc)
        if "CUDA error" in text:
            for marker in _STICKY:
                if marker in text:
                    return marker
        exc = exc.__cause__ or exc.__context__
    return None


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()
    return f"{type(exc).__name__}: {text[0] if text else ''}".rstrip(": ")


class DeviceProbe:
    """One kernel on a tensor the probe owns, and a wait for it.

    The tensor is allocated once, at construction, so the probe never asks the
    allocator for anything: a device that is merely full still answers, and an
    out-of-memory condition cannot be mistaken for a dead one.  On a CPU engine
    there is nothing to probe and it always passes.
    """

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._cell = torch.zeros(8, device=device) if device.type == "cuda" else None

    def failure(self) -> Optional[str]:
        """``None`` when the device ran a kernel to completion; otherwise why not."""
        if self._cell is None:
            return None
        try:
            self._cell.add_(1.0)
            torch.cuda.synchronize(self._device)
        except torch.cuda.OutOfMemoryError:  # pragma: no cover - the probe allocates nothing
            return None
        except Exception as exc:  # noqa: BLE001 - any failure here is the answer
            return _first_line(exc)
        return None


# A device's CUDA context belongs to the process, not to an engine: two engine
# workers on one device share it, and a fault in one is a fault in both.  So
# what is watched, and what has died, is kept here per device rather than on an
# engine -- and an engine on another device is not touched by it.
_lock = threading.Lock()
_probes: Dict[str, DeviceProbe] = {}
_dead: Dict[str, str] = {}
#: Exceptions kept for the life of the process once a device has died; see the
#: module docstring.  Their tracebacks hold the frames that were unwinding.
_kept: List[BaseException] = []


def _key(device: Any) -> str:
    """One name per device: ``cuda`` and ``cuda:0`` are the same context."""
    device = torch.device(device)
    if device.type != "cuda":
        return str(device.type)
    index = device.index if device.index is not None else torch.cuda.current_device()
    return f"cuda:{index}"


def watch(device: torch.device) -> None:
    """Start watching ``device``.  Call while it works: the probe is built here."""
    key = _key(device)
    with _lock:
        if key not in _probes:
            _probes[key] = DeviceProbe(torch.device(device))


def dead_reason(device: Optional[Any] = None) -> Optional[str]:
    """Why ``device`` (any watched device, for ``None``) can never run a kernel again."""
    with _lock:
        if device is None:
            return next(iter(_dead.values()), None)
        return _dead.get(_key(device))


def raise_if_device_died(
    cause: Optional[BaseException] = None,
    after: str = "a failure",
    device: Optional[Any] = None,
) -> None:
    """Probe ``device``; raise :class:`EngineDeadError` if it cannot run a kernel.

    The first statement of every handler that answers a failure per request:
    see the module docstring for why it has to come before any clean-up.
    ``cause`` is the exception being handled.  It is kept alive when the device
    has died, and returns normally -- having cost one kernel -- when it has not.
    ``device=None`` asks about every watched device, for a caller that does not
    know which one it runs on.
    """
    only = None if device is None else _key(device)
    with _lock:
        reason = next((r for k, r in _dead.items() if only in (None, k)), None)
        if reason is None:
            for key, probe in _probes.items():
                if only not in (None, key):
                    continue
                failure = probe.failure()
                if failure is None:
                    continue
                reason = (
                    f"the engine's device ({key}) cannot run another kernel after {after}: "
                    f"{failure}.  The CUDA context is unusable for the life of this process; "
                    "restart it"
                )
                _dead[key] = reason
                named = sticky_cuda_error(cause)
                logger.critical("%s%s", reason, f" (first reported as: {named})" if named else "")
                break
        if reason is None:
            return
        dead = EngineDeadError(reason)
        if cause is not None:
            _kept.append(cause)
        _kept.append(dead)
    raise dead from cause


def _forget_for_tests() -> None:
    """Drop every watched device and every recorded death."""
    with _lock:
        _probes.clear()
        _dead.clear()
        _kept.clear()
