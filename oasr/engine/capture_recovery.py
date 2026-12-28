# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Undo the process-global damage an aborted CUDA-graph capture leaves behind.

Every capture cache in this package treats capture as best-effort: a forward
that reads a device value host-side (``.item()`` / ``.tolist()``) invalidates the
capture stream, and the honest response is to remember it, log it and run eager
(``offline_graph``, ``decoder_graph``, ``predictor_graph``, ``graph_cache``).
Swallowing the exception is right.  It is also not enough, because the abort does
not stay inside the cache: ``torch.cuda.graph.__exit__`` raises alongside the
body, so the two things ``capture_end`` would have done never happen.

**The allocator stays bound to the capture's private pool.**  ``__enter__`` called
``beginAllocateToPool``; without the matching ``endAllocateToPool`` *every later
allocation in the process* is served out of that pool and is never returned --
not by ``del``, not by ``gc.collect()``, not by ``torch.cuda.empty_cache()``.
Measured: a 256 MiB tensor allocated long after an unrelated abort, then freed,
stays gone.  And every later capture on that pool dies with
``beginAllocateToPool: already recording to mempool_id``, so one bad shape ends
capture for the whole process while the feature still reports itself on.

That is not hypothetical.  Nemotron's FastConformer offline forward reads a
device value host-side, so its capture aborts; the engine then allocated its KV
pool and decode buffers into the stuck pool and stranded 2.7--3.2 GiB per engine.
Six engines into ``tests/accuracy/test_accuracy.py`` the 7B speech-LLM could no longer
size its decoder KV pool, rejected most batches, and returned empty transcripts
-- a 42% WER for a checkpoint that scores 5.6% run on its own.

**The generator stays in capture mode.**  ``__enter__`` put the device's default
generator into capture mode and only ``capture_end`` takes it out, so every CUDA
RNG call afterwards fails with ``Offset increment outside graph capture
encountered unexpectedly`` -- in this engine ``torch.multinomial`` in
:mod:`oasr.engine.generation.sampling`, i.e. one unrelated capture failure turns
every sampled decode into an error, far from the edit.  This half depends on the
torch build: 2.11 leaks it, while 2.12 takes the generator out of capture mode
even when ``capture_end`` raises.  The allocator half still leaks on 2.12.  The
reset stays while builds that leak are supported, and costs one small capture
after a failure that already fell back to eager.

The two need different remedies, and the overlap between them is partial --
measured, because it decides whether either half may be dropped:

* ``_cuda_endAllocateToPool`` + ``_cuda_releasePool`` stops the diversion **and**
  hands back blocks already stranded, but leaves the generator capturing.
* A throwaway *successful* capture runs the generator epilogue, and its own
  ``__exit__`` incidentally ends the diversion -- but it cannot return bytes the
  process already allocated into the stuck pool.
* ``manual_seed`` and ``Generator.set_state`` do nothing for either.

So both are needed, in that order: release first (recovering what is already
lost), then reset the generator.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

import torch

from oasr.utils.capture_guard import capture_guard

logger = logging.getLogger(__name__)

__all__ = [
    "capture_warmup_stream",
    "recover_from_failed_capture",
    "release_after_capture_oom",
    "restore_rng_after_failed_capture",
]


def _release_pool(device: torch.device, pool: Any) -> bool:
    """Stop the allocator serving out of ``pool`` and give its blocks back."""
    if pool is None:
        return True
    index = device.index if device.index is not None else torch.cuda.current_device()
    try:
        torch._C._cuda_endAllocateToPool(index, pool)
        torch._C._cuda_releasePool(index, pool)
    except Exception as exc:  # pragma: no cover - private API, version-dependent
        logger.warning(
            "could not release the CUDA graph pool after a failed capture (%s); "
            "allocations on %s may not be returned until the process restarts",
            exc,
            device,
        )
        return False
    return True


def restore_rng_after_failed_capture(device: torch.device) -> bool:
    """Clear ``device``'s generator capture flag with one throwaway capture.

    Returns whether CUDA RNG works on ``device`` afterwards.  Uses its own pool,
    so a recovery cannot grow the pool the engine replays out of.
    """
    if device.type != "cuda":
        return True
    graph = None
    try:
        with torch.cuda.device(device):
            probe = torch.empty(1, device=device)
            graph = torch.cuda.CUDAGraph()
            with capture_guard(), torch.cuda.graph(graph):
                probe.fill_(0)
            torch.cuda.synchronize(device)
    except Exception as exc:  # pragma: no cover - the recovery itself failing
        logger.warning(
            "could not reset the CUDA generator after a failed graph capture (%s); "
            "sampled decoding on %s may raise until the process restarts",
            exc,
            device,
        )
        return False
    finally:
        if graph is not None:
            try:
                graph.reset()
            except Exception:  # pragma: no cover - teardown must not raise
                pass
    return True


def recover_from_failed_capture(device: torch.device, pool: Optional[Any] = None) -> bool:
    """Full undo for an aborted capture: the allocator first, then the generator.

    ``pool`` is the handle the aborted capture was recording into; pass it, or
    the process keeps allocating into it.  The pool is released, so the caller
    must take a fresh handle for any later capture.  Returns whether both halves
    succeeded.
    """
    if device.type != "cuda":
        return True
    freed = _release_pool(device, pool)
    return restore_rng_after_failed_capture(device) and freed


def release_after_capture_oom(
    device: torch.device, pool: Optional[Any], release: Callable[[], None]
) -> None:
    """What a capture cache owes the process once a capture ran out of memory.

    Capture OOM is a fact about the process, not about the shape: the next shape
    is no more likely to fit, and each attempt burns a warm-up forward.  So the
    cache turns itself off (the caller's flag) -- and a cache that is off never
    replays, which makes the graphs it already holds pure cost, taken from the
    eager path that now serves every shape.  ``release`` is the cache's own:
    it resets each captured graph, the only thing that frees a capture's pool.

    One function, because this policy was written per cache and drifted: the
    decoder caches released, and the greedy, beam and predictor loops kept
    their graphs for the life of the process.
    """
    recover_from_failed_capture(device, pool)
    if device.type == "cuda":
        try:
            torch.cuda.synchronize(device)  # a replay may still be running
        except Exception:  # pragma: no cover - the release below is best-effort
            logger.debug("synchronize failed after a capture OOM", exc_info=True)
    release()
    if device.type == "cuda":
        torch.cuda.empty_cache()


_WARMUP_STREAMS: dict = {}


def capture_warmup_stream(device: torch.device) -> "torch.cuda.Stream":
    """The one side stream every capture cache warms its shapes up on.

    A cache that warms each capture on a fresh ``torch.cuda.Stream()`` gets up to
    32 distinct pooled streams, and cuBLAS keeps a workspace for every stream it
    has run on — tens of MiB each on this class of GPU, allocated through the
    caching allocator and never returned.  Measured on the causal Zipformer's
    32-width streaming pre-warm: ~1 GiB of workspaces from the transducer loop
    graphs alone.  Warm-ups are serialised against the current stream on both
    sides, so one stream per device serves every cache in the process.
    """
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    stream = _WARMUP_STREAMS.get(index)
    if stream is None:
        stream = torch.cuda.Stream(device=index)
        _WARMUP_STREAMS[index] = stream
    return stream
