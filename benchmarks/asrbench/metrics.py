# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Statistics and the metric vocabulary -- every reported number is defined here.

Summaries are flat ``{"name.stat": value}`` dicts.  Flat keys make a summary a
row (CSV), a diff target (``compare``) and a plot series without a schema walk,
and :data:`METRICS` gives each family its unit, the direction that counts as
better, and one sentence of definition, so ``report`` and ``compare`` never have
to guess whether a bigger number is good.

Percentiles use the repository's one rule -- :func:`benchmarks.core.metrics.percentile`,
nearest rank over ``n - 1`` positions (numpy's ``method="nearest"``), so a p99 here
and a p99 in the engine or service harness mean the same thing.  It is restated
rather than imported because that module imports ``torch``, and ``report`` /
``compare`` must run on a laptop with neither a GPU nor torch;
``tests/benchmarks/test_asrbench_metrics.py`` pins the two to each other.
"""

from __future__ import annotations

import fnmatch
import math
import statistics
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

#: Percentiles every latency summary carries.
PERCENTILES = (50, 90, 95, 99)


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile, ``pct`` in ``[0, 100]`` (``0`` = min, ``100`` = max)."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    idx = int(round((pct / 100.0) * (len(ordered) - 1)))
    return ordered[max(0, min(idx, len(ordered) - 1))]


def min_samples_for(pct: float) -> int:
    """Samples needed before ``pct`` is distinguishable from the maximum.

    A p99 over 20 requests *is* the max; reporting it as a p99 invites reading a
    tail that was never observed.  Summaries flag such percentiles.
    """
    tail = 100.0 - pct
    return 1 if tail <= 0 else int(math.ceil(100.0 / tail))


def summarize(values: Iterable[float], prefix: str) -> Dict[str, float]:
    """``n, mean, std, min, p50, p90, p95, p99, max`` of *values* under *prefix*."""
    xs = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    out: Dict[str, float] = {f"{prefix}.n": float(len(xs))}
    if not xs:
        return out
    out[f"{prefix}.mean"] = statistics.fmean(xs)
    out[f"{prefix}.std"] = statistics.stdev(xs) if len(xs) > 1 else 0.0
    out[f"{prefix}.min"] = min(xs)
    for p in PERCENTILES:
        out[f"{prefix}.p{p}"] = percentile(xs, p)
    out[f"{prefix}.max"] = max(xs)
    return out


def summarize_reps(values: Sequence[float], prefix: str) -> Dict[str, float]:
    """Across-repetition dispersion of a per-repetition aggregate (e.g. RTFx)."""
    xs = [float(v) for v in values if v is not None]
    if not xs:
        return {}
    return {
        f"{prefix}.rep_mean": statistics.fmean(xs),
        f"{prefix}.rep_std": statistics.stdev(xs) if len(xs) > 1 else 0.0,
        f"{prefix}.rep_min": min(xs),
        f"{prefix}.rep_max": max(xs),
        f"{prefix}.reps": float(len(xs)),
    }


def rtfx(audio_s: float, wall_s: float) -> Optional[float]:
    """Audio seconds processed per wall second -- higher is faster."""
    return audio_s / wall_s if wall_s > 0 else None


def rtf(wall_s: float, audio_s: float) -> Optional[float]:
    """Wall seconds per audio second (``1 / rtfx``) -- lower is faster."""
    return wall_s / audio_s if audio_s > 0 else None


def low_sample_percentiles(summary: Mapping[str, float]) -> List[str]:
    """Percentile keys whose sample count cannot resolve them (see :func:`min_samples_for`)."""
    flagged = []
    for key, value in summary.items():
        if not key.endswith(".n"):
            continue
        prefix, n = key[:-2], int(value)
        for p in PERCENTILES:
            if f"{prefix}.p{p}" in summary and n < min_samples_for(p):
                flagged.append(f"{prefix}.p{p}")
    return sorted(flagged)


#: The OASR engine's offline counters this module reads, by their exported
#: names (``oasr/engine/metrics.py``).  Restated rather than imported: importing
#: ``oasr`` pulls in torch, and ``report`` / ``compare`` must run without it.
OFFLINE_VALID_FRAMES = "oasr_engine_offline_valid_frames_total"
OFFLINE_BATCHED_FRAMES = "oasr_engine_offline_batched_frames_total"
OFFLINE_ENCODED_FRAMES = "oasr_engine_offline_encoded_frames_total"
OFFLINE_GRAPH_REPLAYS = "oasr_engine_offline_graph_replays_total"
OFFLINE_GRAPH_FALLBACKS = "oasr_engine_offline_graph_fallbacks_total"


def offline_graph_window(
    before: Mapping[str, float],
    after: Mapping[str, float],
    fallbacks_by_reason: Optional[Mapping[str, float]] = None,
) -> Dict[str, float]:
    """Padding and graph coverage of the offline forwards between two counter readings.

    ``before`` / ``after`` map counter names to absolute totals, with the
    fallback counter summed over its reasons.  ``fallbacks_by_reason`` is the
    window's per-reason delta when the backend can see it.  Empty when no
    offline forward ran in the window.
    """

    def delta(name: str) -> float:
        return float(after.get(name, 0.0)) - float(before.get(name, 0.0))

    out: Dict[str, float] = {}
    valid, batched, encoded = (
        delta(OFFLINE_VALID_FRAMES),
        delta(OFFLINE_BATCHED_FRAMES),
        delta(OFFLINE_ENCODED_FRAMES),
    )
    if valid > 0 and batched > 0:
        out["offline_pad.length_mix"] = batched / valid
        out["offline_pad.bucket"] = encoded / batched
        out["offline_pad.total"] = encoded / valid
    replays, fallbacks = delta(OFFLINE_GRAPH_REPLAYS), delta(OFFLINE_GRAPH_FALLBACKS)
    if replays + fallbacks > 0:
        out["offline_graph.replays"] = replays
        out["offline_graph.fallbacks"] = fallbacks
        out["offline_graph.replay_ratio"] = replays / (replays + fallbacks)
        for reason, n in sorted((fallbacks_by_reason or {}).items()):
            if n > 0:
                out[f"offline_graph.fallbacks.{reason}"] = float(n)
    return out


# ---------------------------------------------------------------------------
# The vocabulary
# ---------------------------------------------------------------------------

LOWER = "lower"
HIGHER = "higher"
INFO = "info"  # descriptive -- never a regression in either direction


@dataclass(frozen=True)
class MetricDef:
    pattern: str  # fnmatch pattern over flat summary keys
    unit: str
    better: str
    description: str
    #: Sampled from the environment (the process monitor, NVML, the allocator)
    #: rather than computed from the requests.  Its absence says the sampler did
    #: not run, not that the system under test changed, so ``compare`` reports a
    #: missing telemetry metric without failing on it.
    telemetry: bool = False


METRICS: List[MetricDef] = [
    # -- request latency -----------------------------------------------------
    MetricDef(
        "latency_ms.*",
        "ms",
        LOWER,
        "End-to-end request latency: completion minus *scheduled* start (open-loop) "
        "or submission (all other benchmarks).",
    ),
    MetricDef(
        "service_ms.*",
        "ms",
        LOWER,
        "Completion minus actual submission; equals latency_ms unless the client "
        "fell behind its arrival schedule.",
    ),
    MetricDef(
        "batch_latency_ms.*",
        "ms",
        LOWER,
        "Wall time of one batch call, first submit to last result.",
    ),
    MetricDef("rtf.*", "s/s", LOWER, "Per-request real-time factor: latency / audio duration."),
    MetricDef(
        "rtfx*",
        "x",
        HIGHER,
        "Aggregate audio seconds processed per wall second over the benchmark.",
    ),
    MetricDef("throughput.req_per_s*", "req/s", HIGHER, "Completed requests per wall second."),
    MetricDef(
        "throughput.audio_s_per_s*", "s/s", HIGHER, "Audio seconds completed per wall second."
    ),
    MetricDef("init_s", "s", LOWER, "Backend initialisation (model load) wall time."),
    MetricDef(
        "first_request_ms", "ms", LOWER, "Latency of the first request after initialisation (cold)."
    ),
    MetricDef(
        "warm_request_ms", "ms", LOWER, "Latency of the same request, repeated warm, for contrast."
    ),
    # -- reliability -----------------------------------------------------------
    MetricDef("requests.*", "count", INFO, "Request counts by outcome."),
    MetricDef("sessions.*", "count", INFO, "Streaming session counts by outcome."),
    MetricDef("error_rate", "ratio", LOWER, "(failed + timeout + rejected) / total."),
    MetricDef("timeout_rate", "ratio", LOWER, "Timed-out requests / total."),
    MetricDef(
        "empty_rate",
        "ratio",
        LOWER,
        "Successful requests that returned an empty transcript -- a fast run that "
        "transcribes nothing is not fast.",
    ),
    # -- load generator health ------------------------------------------------
    MetricDef(
        "send_lag_ms.*",
        "ms",
        INFO,
        "Actual submission minus scheduled submission; large values mean the client, "
        "not the server, set the pace.",
    ),
    MetricDef("offered_rate", "req/s", INFO, "Configured open-loop arrival rate."),
    MetricDef(
        "achieved_ratio",
        "ratio",
        HIGHER,
        "Open loop: completed req/s over offered req/s.  Well below 1 means the "
        "backend could not keep up with the arrival rate (saturation).",
    ),
    MetricDef(
        "queue_wait_ms.*", "ms", LOWER, "Server-side queue wait, when the backend exposes it."
    ),
    MetricDef(
        "batch_size_observed.*", "rows", INFO, "Batch widths the backend actually formed (engine)."
    ),
    MetricDef("padding_ratio", "ratio", INFO, "Input property: padded frames / real frames - 1."),
    MetricDef(
        "engine_pad_fraction.*",
        "ratio",
        INFO,
        "OASR engine: mean padded fraction of the batches it actually formed.",
    ),
    MetricDef(
        "offline_pad.*",
        "ratio",
        INFO,
        "OASR engine, offline: frame-weighted padding over the window.  length_mix = "
        "batched / valid frames (rows of mixed length in one batch), bucket = encoded / "
        "batched (padding to a captured graph shape), total = encoded / valid.",
    ),
    MetricDef(
        "offline_graph.replay_ratio",
        "ratio",
        INFO,
        "OASR engine, offline: forwards served by a CUDA-graph replay over all forwards "
        "the graph cache saw in the window.",
    ),
    MetricDef(
        "offline_graph.*_mib",
        "MiB",
        INFO,
        "OASR engine, offline: graph memory at the window's end -- pool_mib is what "
        "the captures' shared pool added, io_mib their static input/output buffers.",
    ),
    MetricDef(
        "offline_graph.*",
        "count",
        INFO,
        "OASR engine, offline: graph replays and eager fallbacks in the window, the "
        "latter by reason when the backend can see it.",
    ),
    MetricDef(
        "server_samples_dropped",
        "count",
        INFO,
        "Server-side histogram samples dropped (buffer cap); server percentiles undercount.",
    ),
    # -- streaming --------------------------------------------------------------
    MetricDef(
        "first_partial_ms.*",
        "ms",
        LOWER,
        "First non-empty partial minus the session's audio start (includes one chunk "
        "of algorithmic delay).",
    ),
    MetricDef(
        "final_latency_ms.*",
        "ms",
        LOWER,
        "Final transcript minus end of audio (paced) or last chunk sent (unpaced): "
        "how long a user waits after they stop speaking.",
    ),
    MetricDef(
        "emission_delay_ms.*",
        "ms",
        LOWER,
        "Per word: first partial showing it minus the word's end time in the audio "
        "(needs word timestamps).",
    ),
    MetricDef(
        "final_after_last_chunk_ms.*",
        "ms",
        LOWER,
        "Final transcript minus the moment the last chunk was sent: the server's "
        "share of final_latency_ms once the client has delivered everything.",
    ),
    MetricDef("partial_interval_ms.*", "ms", INFO, "Time between consecutive partial updates."),
    MetricDef("concurrent_sessions", "sessions", INFO, "Concurrent streaming sessions."),
    MetricDef("concurrency", "requests", INFO, "Closed-loop concurrent users."),
    MetricDef("partials_per_session.*", "count", INFO, "Partial updates per session."),
    MetricDef("late_chunk_pct", "%", LOWER, "Chunks sent later than the pacing tolerance allows."),
    MetricDef("chunk_lag_ms.*", "ms", INFO, "Chunk send time minus its real-time schedule."),
    # -- resources --------------------------------------------------------------
    MetricDef("cpu_pct.*", "%", INFO, "Process CPU utilisation (100 = one core).", telemetry=True),
    MetricDef(
        "client_cpu_pct.*",
        "%",
        INFO,
        "CPU of the load generator's busiest process over the window (100 = one core; "
        "network backends only). Near 100, the client, not the server, set the pace.",
        telemetry=True,
    ),
    MetricDef(
        "client_loop_lag_ms.*",
        "ms",
        INFO,
        "How late the load generator's event loop ran a 2 ms timer over the window: the "
        "delay a response waited for the client (network backends only).",
        telemetry=True,
    ),
    MetricDef("rss_mb.*", "MiB", LOWER, "Process resident memory.", telemetry=True),
    MetricDef("sys_mem_mb.*", "MiB", INFO, "System memory in use.", telemetry=True),
    MetricDef("gpu_util_pct.*", "%", INFO, "Device utilisation (NVML).", telemetry=True),
    MetricDef(
        "gpu_mem_mb.*", "MiB", LOWER, "Device memory in use (NVML, all processes).", telemetry=True
    ),
    MetricDef(
        "gpu_alloc_mb.*",
        "MiB",
        LOWER,
        "Peak torch allocator memory (in-process backends only).",
        telemetry=True,
    ),
    MetricDef(
        "gpu_reserved_mb.*",
        "MiB",
        LOWER,
        "Peak torch allocator reservation (in-process).",
        telemetry=True,
    ),
    MetricDef("gpu_power_w.*", "W", INFO, "Device power draw (NVML).", telemetry=True),
    MetricDef(
        "energy_j",
        "J",
        LOWER,
        "Device energy over the measured window (power integral).",
        telemetry=True,
    ),
    MetricDef(
        "energy_j_per_audio_h",
        "J/h",
        LOWER,
        "Device energy per hour of audio processed.",
        telemetry=True,
    ),
    # -- correctness guardrail --------------------------------------------------
    MetricDef("wer_pct", "%", LOWER, "Corpus WER over the fixed labelled subset."),
    MetricDef(
        "changed_pct", "%", LOWER, "Utterances whose hypothesis differs from the reference run."
    ),
    MetricDef("drift_wer_pct", "%", LOWER, "WER of the hypotheses against the reference run's."),
    # -- inputs ---------------------------------------------------------------------
    MetricDef("audio_s*", "s", INFO, "Audio seconds in the measured phase."),
    MetricDef("wall_s*", "s", INFO, "Wall time of the measured phase."),
]


def lookup(key: str) -> Optional[MetricDef]:
    """The first :class:`MetricDef` whose pattern matches *key*.

    A per-bucket breakdown (``bucket.<name>.latency_ms.p50``) shares the
    definition of the metric it breaks down.
    """
    if key.startswith("bucket."):
        key = key.split(".", 2)[-1]
    for m in METRICS:
        if fnmatch.fnmatchcase(key, m.pattern):
            return m
    return None


def is_telemetry(key: str) -> bool:
    """Whether *key* is sampled from the environment (see :attr:`MetricDef.telemetry`)."""
    m = lookup(key)
    return bool(m and m.telemetry)


def direction(key: str) -> str:
    """``lower`` / ``higher`` / ``info`` for *key*.  Counts and ``.n`` are always info."""
    if key.endswith((".n", ".reps", ".std", ".rep_std")):
        return INFO
    m = lookup(key)
    return m.better if m else INFO


def unit(key: str) -> str:
    m = lookup(key)
    return m.unit if m else ""
