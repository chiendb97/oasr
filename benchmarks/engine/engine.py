# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Offline and streaming engine benchmark routines.

Family-specific runs require matching checkpoint capabilities. Incremental
families also report per-tick latency and token throughput because utterances
per second hides generation length and dispatcher responsiveness.
"""

from __future__ import annotations

import argparse
import glob
import os
import statistics
import time
from typing import Any, List, Optional, Tuple

import torch

from benchmarks.core.driver import params_of, parse_dtype
from benchmarks.core.footprint import (
    model_weight_mib,
    parse_quantization,
    peak_alloc_mib,
    reset_peak_memory,
    served_quantization,
)
from benchmarks.core.metrics import percentile as _shared_percentile
from benchmarks.core.report import Reporter
from benchmarks.core.schema import WorkloadRow
from oasr.engine import ASREngine, EngineConfig

#: Per-decode-family subroutines: ``name → (service_mode, capability,
#: decode_method)``.  ``capability`` is the entry in ``model.capabilities`` the
#: checkpoint must advertise; ``decode_method`` is ``None`` when the model's
#: default already selects the family (only rescoring must be opted into, since
#: a U2++ hybrid defaults to plain CTC).
FAMILY_SUBROUTINES: dict[str, tuple[str, str, Optional[str]]] = {
    "transducer_offline": ("offline", "transducer", None),
    "transducer_streaming": ("streaming", "transducer", None),
    "paraformer_offline": ("offline", "paraformer", None),
    "rescoring_offline": ("offline", "ctc_aed_rescoring", "ctc_aed_rescoring"),
    "aed_offline": ("offline", "aed", None),
    "llm_offline": ("offline", "llm", None),
}

#: Served precision -- what bench_engine.py defaulted to.
DEFAULT_DTYPE = "bfloat16"

SUBROUTINES = [
    "offline",
    "streaming",
    "offline_wfst",
    "streaming_wfst",
    "offline_packing",
    "offline_length_batch",
    *FAMILY_SUBROUTINES,
]

# ---------------------------------------------------------------------------
# Default sweep configs
# ---------------------------------------------------------------------------

DEFAULT_CONFIGS: dict[str, list[dict[str, Any]]] = {
    "offline": [
        {"num_utterances": 10, "max_batch_size": 1},
        {"num_utterances": 10, "max_batch_size": 4},
        {"num_utterances": 10, "max_batch_size": 8},
    ],
    "streaming": [
        {"num_utterances": 10, "chunk_size": 8},
        {"num_utterances": 10, "chunk_size": 16},
        {"num_utterances": 10, "chunk_size": 32},
    ],
    "offline_wfst": [
        {"num_utterances": 10, "max_batch_size": 4},
    ],
    "streaming_wfst": [
        {"num_utterances": 10, "chunk_size": 16},
    ],
    "offline_packing": [
        {"num_utterances": 10, "max_batch_size": 32},
    ],
    "offline_length_batch": [
        {"num_utterances": 10, "max_batch_size": 32},
    ],
    # Family sweeps: batch width is the axis that matters for the AR families
    # (a decoder step's cost is dominated by the weight read, so it amortises
    # across the batch — the whole point of continuous batching).
    "transducer_offline": [
        {"num_utterances": 10, "max_batch_size": 4},
        {"num_utterances": 10, "max_batch_size": 16},
    ],
    "transducer_streaming": [
        {"num_utterances": 10, "chunk_size": 16},
    ],
    "paraformer_offline": [
        {"num_utterances": 10, "max_batch_size": 8},
        {"num_utterances": 10, "max_batch_size": 32},
    ],
    "rescoring_offline": [
        {"num_utterances": 10, "max_batch_size": 8},
    ],
    "aed_offline": [
        {"num_utterances": 10, "max_batch_size": 4},
        {"num_utterances": 10, "max_batch_size": 8},
    ],
    "llm_offline": [
        {"num_utterances": 8, "max_batch_size": 4},
        {"num_utterances": 8, "max_batch_size": 8},
    ],
}


def get_default_configs() -> dict[str, list[dict[str, Any]]]:
    return DEFAULT_CONFIGS


def _is_streaming_subroutine(subroutine: str) -> bool:
    """Whether *subroutine* runs the engine in streaming mode.

    Family subroutines declare their mode in :data:`FAMILY_SUBROUTINES` (e.g.
    ``transducer_streaming``), so the name-prefix rule alone is not enough.
    """
    family = FAMILY_SUBROUTINES.get(subroutine)
    if family is not None:
        return family[0] == "streaming"
    return subroutine.startswith("streaming")


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------


def _collect_wav_paths(audio_dir: str, num_utterances: int) -> List[str]:
    """Return up to *num_utterances* sorted .wav paths from *audio_dir*."""
    paths = sorted(glob.glob(os.path.join(audio_dir, "*.wav")))
    if not paths:
        raise RuntimeError(f"No .wav files found in {audio_dir!r}")
    return paths[:num_utterances]


def _get_audio_durations(wav_paths: List[str]) -> List[float]:
    """Return audio durations in seconds (fast header-only read via soundfile)."""
    try:
        import soundfile as sf

        return [sf.info(p).duration for p in wav_paths]
    except ImportError:
        pass

    # Fallback: load waveform (slower but always works)
    import torchaudio

    durations = []
    for p in wav_paths:
        waveform, sr = torchaudio.load(p)
        durations.append(waveform.shape[-1] / sr)
    return durations


def _load_waveforms(
    wav_paths: List[str], sample_rate: int = 16000
) -> Tuple[List[torch.Tensor], List[float]]:
    """Load audio files into CPU float32 waveform tensors (unscaled).

    Parameters
    ----------
    wav_paths : list of str
        Paths to ``.wav`` files.
    sample_rate : int
        Target sample rate; files at a different rate are resampled.

    Returns
    -------
    waveforms : List[Tensor]
        1-D float32 CPU tensors of shape ``(T,)``.
    durations : List[float]
        Audio durations in seconds derived from the loaded waveforms.
    """
    import torchaudio

    waveforms: List[torch.Tensor] = []
    durations: List[float] = []
    for p in wav_paths:
        waveform, sr = torchaudio.load(p)  # (C, T)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != sample_rate:
            waveform = torchaudio.functional.resample(waveform, orig_freq=sr, new_freq=sample_rate)
        wav = waveform.squeeze(0).float()
        waveforms.append(wav)
        durations.append(wav.shape[-1] / sample_rate)
    return waveforms, durations


def _page_lock_waveforms(engine: "ASREngine", waveforms: List[torch.Tensor]) -> List[torch.Tensor]:
    """Re-home ``waveforms`` into the engine's page-locked audio buffers.

    This is what the Rust front-end does after the codec, and the offline path is
    measurably different for it: a page-locked row is DMA'd straight into its
    slice of the padded device batch, while an ordinary heap tensor is first
    packed into pinned staging — a second full copy of every waveform.  A
    benchmark that hands the engine ``torchaudio`` output measures the packing
    path and therefore understates what a served request actually costs.

    The offer is bounded (``max_pinned_audio_seconds``, since page-locked memory
    is process-global), so ``new_audio_buffer`` returning ``None`` is normal —
    those rows stay on the heap and the batch simply takes the pack path.

    The **tensor** is what gets handed over, never a re-wrap of its pages: only
    the tensor whose storage the allocator handed out can event-track an
    in-flight DMA.
    """
    out: List[torch.Tensor] = []
    for w in waveforms:
        buf = engine.new_audio_buffer(w.numel())
        if buf is None:
            out.append(w)
            continue
        buf.copy_(w)
        out.append(buf)
    return out


def _resolve_fst_file(wfst_path: Optional[str]) -> Optional[str]:
    """Resolve WFST directory or file to the HLG.pt path."""
    if wfst_path is None:
        return None
    if os.path.isdir(wfst_path):
        candidate = os.path.join(wfst_path, "HLG.pt")
        return candidate if os.path.exists(candidate) else None
    return wfst_path if os.path.exists(wfst_path) else None


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------


def _time_offline(
    engine: ASREngine,
    waveforms: List[torch.Tensor],
    durations: List[float],
    num_iters: int,
) -> tuple[float, float, float]:
    """Time the offline path on ``engine`` over pre-loaded *waveforms*.

    The full waveform list is handed to ``engine.transcribe_offline`` in one
    call so the engine's offline pipeline can overlap CPU feature prep for
    later micro-batches with GPU forward+decode for earlier ones.  The GPU
    forward width comes from ``EngineConfig.max_batch_size`` (configured by
    the caller before ``engine`` is built); processing the full list in one
    call instead of chunking at the benchmark layer is what lets the
    producer thread keep the GPU continuously fed.

    Audio must be loaded before calling this function so that file I/O is
    excluded from the timed region.

    Returns
    -------
    (median_ms, std_ms, rtf)
    """
    total_duration = sum(durations)

    def _run_all():
        engine.transcribe_offline(waveforms)

    # Warmup
    _run_all()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        _run_all()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_ms.sort()
    median_ms = times_ms[len(times_ms) // 2]
    std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
    rtf = (median_ms / 1000.0) / total_duration
    return median_ms, std_ms, rtf


def _time_offline_stepwise(
    engine: ASREngine,
    waveforms: List[torch.Tensor],
    durations: List[float],
    num_iters: int,
    admit_mode: str = "burst",
) -> tuple[float, float, float, dict[str, Any]]:
    """Time explicit engine ticks for an incremental decode family.

    ``burst`` admits all requests before stepping; ``trickle`` admits one per
    tick to measure cross-arrival batching. Device synchronization attributes
    queued work to the tick that issued it. Returns timing plus tick and token
    metrics.
    """
    total_duration = sum(durations)
    cuda = torch.cuda.is_available()
    trickle = admit_mode == "trickle"
    # Generous cap: even a fully serialised AR run finishes well inside this, and
    # it turns a stuck engine into a clear error instead of a hung benchmark.
    max_ticks = 100_000

    def _run_all() -> tuple[list[float], int]:
        pending = list(waveforms)
        if not trickle:
            for w in pending:
                engine.add_request(w, streaming=False)
            pending = []
        ticks: list[float] = []
        tokens = 0
        for _ in range(max_ticks):
            if pending:
                # One arrival per tick — the interactive-service pattern.
                engine.add_request(pending.pop(0), streaming=False)
            elif engine.num_running + engine.num_waiting == 0:
                break
            t0 = time.perf_counter()
            outputs = engine.step()
            if cuda:
                torch.cuda.synchronize()
            ticks.append((time.perf_counter() - t0) * 1000.0)
            for out in outputs:
                if out.finished and out.tokens:
                    tokens += len(out.tokens[0])
        else:
            raise RuntimeError(
                f"engine did not drain within {max_ticks} steps "
                f"(running={engine.num_running}, waiting={engine.num_waiting})"
            )
        return ticks, tokens

    # Warmup (also absorbs any lazy JIT / graph capture on this path).
    _run_all()
    if cuda:
        torch.cuda.synchronize()

    times_ms: list[float] = []
    all_ticks: list[float] = []
    tokens_total = 0
    for _ in range(num_iters):
        t0 = time.perf_counter()
        ticks, tokens = _run_all()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        all_ticks.extend(ticks)
        tokens_total += tokens

    times_ms.sort()
    median_ms = times_ms[len(times_ms) // 2]
    std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
    rtf = (median_ms / 1000.0) / total_duration

    all_ticks.sort()
    extra = {
        "admit_mode": admit_mode,
        "ticks": len(all_ticks) // max(1, num_iters),
        "tick_p50_ms": round(_percentile(all_ticks, 50), 3),
        "tick_p99_ms": round(_percentile(all_ticks, 99), 3),
        "tokens": tokens_total // max(1, num_iters),
        "tokens_per_sec": round((tokens_total / max(1, num_iters)) / (median_ms / 1000.0), 2),
    }
    return median_ms, std_ms, rtf, extra


def _percentile(sorted_values: List[float], pct: float) -> float:
    """Nearest-rank percentile -- the shared rule, so engine tick latencies
    and service request latencies are computed the same way."""
    return _shared_percentile(sorted_values, pct)


def _warmup_engine(
    engine: Any,
    waveforms: List[torch.Tensor],
    *,
    is_streaming: bool,
) -> None:
    """Warm up FlexAttention's ``torch.compile`` cache.

    The first encoder forward through FlexAttention triggers a Triton
    kernel compile (and a separate compile for the BlockMask
    constructor). Both are wrapped with ``dynamic=True`` so a single
    compile covers a wide range of subsequent shapes, but the first
    invocation still pays the compile cost — billing it to the timed
    region distorts measurements badly.

    This helper runs the engine on a small, **representative** subset
    of the workload — short and long waveforms, single and batched —
    so the steady-state shapes have been compiled before timing starts.
    The engine is reset between phases so internal state doesn't carry
    over.
    """
    if not waveforms:
        return

    # Pick a short and a long sample so both small-T_kv and large-T_kv
    # FlexAttention shapes get traced.
    sorted_by_len = sorted(waveforms, key=lambda w: w.numel())
    short = sorted_by_len[0]
    long = sorted_by_len[-1]
    samples = [short, long]

    if is_streaming:
        chunk_samples = engine._input_processor.streaming_audio_chunk_samples  # type: ignore[attr-defined]
        # Single-stream phase: B=1 path.
        rid = engine.add_streaming_request(sample_rate=16000)
        chunks = _split_waveform_into_chunks(short, chunk_samples)
        for j, c in enumerate(chunks):
            engine.feed_chunk(rid, c, is_last=(j == len(chunks) - 1))
        engine.run()

        # Multi-stream phase: hits the batched paged path.
        rids = [engine.add_streaming_request(sample_rate=16000) for _ in samples]
        for rid_, wav in zip(rids, samples):
            chs = _split_waveform_into_chunks(wav, chunk_samples)
            for j, c in enumerate(chs):
                engine.feed_chunk(rid_, c, is_last=(j == len(chs) - 1))
        engine.run()
    else:
        # Offline path: run a tiny batch through transcribe_offline(...).
        engine.transcribe_offline(samples)

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _split_waveform_into_chunks(wav: torch.Tensor, chunk_samples: int) -> List[torch.Tensor]:
    """Split a 1-D waveform into per-call chunks of ``chunk_samples`` samples.

    The final chunk may be shorter.  Chunks are contiguous CPU float32 views
    that the engine can hand directly to ``feed_chunk`` without further copies.
    """
    n = wav.numel()
    chunks: List[torch.Tensor] = []
    for start in range(0, n, chunk_samples):
        chunks.append(wav[start : start + chunk_samples].contiguous())
    return chunks


def _time_streaming(
    engine: ASREngine,
    waveforms: List[torch.Tensor],
    durations: List[float],
    num_iters: int,
) -> tuple[float, float, float]:
    """Measure backlog streaming over preloaded, pre-split waveforms.

    The timed region feeds chunks and drains engine steps, excluding disk I/O
    and chunk construction. Returns median time, standard deviation, and RTF.
    """
    total_duration = sum(durations)

    # Pre-split waveforms once so chunking cost is excluded from the timed
    # region.  Chunk size matches the engine's ``stride * frame_shift``
    # (one encoder chunk worth of new audio).
    chunk_samples = engine._input_processor.streaming_audio_chunk_samples  # type: ignore[attr-defined]
    chunks_per_utt: List[List[torch.Tensor]] = [
        _split_waveform_into_chunks(wav, chunk_samples) for wav in waveforms
    ]

    def _run_all():
        for chunks in chunks_per_utt:
            if not chunks:
                continue
            rid = engine.add_streaming_request(sample_rate=16000)
            last = len(chunks) - 1
            for j, c in enumerate(chunks):
                engine.feed_chunk(rid, c, is_last=(j == last))
        engine.run()

    # Warmup
    _run_all()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        _run_all()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_ms.sort()
    median_ms = times_ms[len(times_ms) // 2]
    std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
    rtf = (median_ms / 1000.0) / total_duration
    return median_ms, std_ms, rtf


# ---------------------------------------------------------------------------
# Core benchmark runner
# ---------------------------------------------------------------------------


def _run_config(**kwargs: Any) -> None:
    """Run one benchmark configuration, then release every engine it built.

    ``shutdown`` returns the CUDA-graph pools and the pinned staging, which the
    garbage collector never reclaims.  Without it each configuration of a sweep
    inherited its predecessors' VRAM: their stranded pools counted in its
    ``peak_alloc_mib``, and a VRAM-derived capacity depended on sweep order.
    """
    live: List[Any] = []
    try:
        _measure_config(live=live, **kwargs)
    finally:
        for engine in live:
            engine.shutdown()
        live.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _start_footprint(engine: Any) -> tuple[str, Optional[float]]:
    """``(served quantization, weight MiB)``, then a fresh allocator high-water mark.

    Taken after construction, so the peak is what serving costs on top of what
    the engine holds -- not a one-time load or online-quantization transient.
    """
    served = served_quantization(engine)
    if served not in ("", "none"):
        print(f"  [INFO] served quantization: {engine.quantization_info()}")
    weight_mib = model_weight_mib(getattr(engine, "_model", None))
    reset_peak_memory()
    return served, weight_mib


def _measure_config(
    *,
    live: List[Any],
    subroutine: str,
    ckpt_dir: str,
    audio_dir: str,
    fst_file: Optional[str],
    num_utterances: int,
    chunk_size: int,
    num_left_chunks: int,
    max_batch_size: int = 32,
    dtype: "torch.dtype" = None,
    num_iters: int,
    reporter: Reporter,
    use_cuda_graphs: Optional[bool] = None,
    max_packed_frames: int = 6000,
    max_batch_frames: Optional[int] = None,
    admit_mode: str = "burst",
    decode_admit_window_ms: float = 0.0,
    pinned_audio: bool = True,
    quantization: Any = None,
    repro_command: str = "",
) -> None:
    """Run one benchmark configuration and write results to *output*.

    Every engine built is appended to *live*, which the caller shuts down.
    """

    if dtype is None:
        dtype = torch.bfloat16

    family = FAMILY_SUBROUTINES.get(subroutine)
    if family is not None:
        family_mode, capability, decode_method = family
        is_streaming = family_mode == "streaming"
    else:
        capability = decode_method = None
        is_streaming = subroutine.startswith("streaming")
    is_wfst = subroutine.endswith("wfst")
    is_packing = subroutine == "offline_packing"
    is_length_batch = subroutine == "offline_length_batch"

    if is_wfst and fst_file is None:
        print(f"  [SKIP] {subroutine}: --wfst-path required but not provided")
        return

    # Collect audio paths, then pre-load waveforms before starting the engine.
    # This ensures file I/O is excluded from the timed benchmark region.
    try:
        wav_paths = _collect_wav_paths(audio_dir, num_utterances)
    except RuntimeError as exc:
        print(f"  [ERROR] {subroutine}: {exc}")
        return

    try:
        waveforms, durations = _load_waveforms(wav_paths)
    except Exception as exc:
        print(f"  [ERROR] {subroutine}: failed to load audio — {exc}")
        return

    n = len(waveforms)
    avg_dur = sum(durations) / n

    decoder_type = "ctc_wfst" if is_wfst else "ctc_cuda"
    dtype_str = {
        torch.float16: "float16",
        torch.bfloat16: "bfloat16",
        torch.float32: "float32",
    }.get(dtype, "float16")

    extra_metrics: dict[str, Any] = {}
    try:
        if is_streaming:
            cfg_kwargs = {
                "ckpt_dir": ckpt_dir,
                "device": "cuda",
                "dtype": dtype,
                "service_mode": "streaming",
                "decoder_type": decoder_type,
                "chunk_size": chunk_size,
                "num_left_chunks": num_left_chunks,
                "max_batch_size": max_batch_size,
                # One paged block holds one encoder chunk, so a chunk wider than
                # the block is rejected at construction.  The sweep's own
                # ``chunk_size: 32`` row hit exactly that and reported an
                # ``[ERROR]`` line instead of a measurement — the widest chunk,
                # the one worth comparing against, was the one that never ran.
                "block_size_frames": max(EngineConfig.block_size_frames, chunk_size),
                "fst_path": fst_file,
            }
            if decode_method is not None:
                cfg_kwargs["decode_method"] = decode_method
            if use_cuda_graphs is not None:
                cfg_kwargs["use_cuda_graphs"] = use_cuda_graphs
            if quantization is not None:
                cfg_kwargs["quantization"] = quantization
            cfg = EngineConfig(**cfg_kwargs)
            engine: Any = ASREngine(cfg)
            live.append(engine)
            if not _family_matches(engine, subroutine, capability):
                return
            served, weight_mib = _start_footprint(engine)
            shape_str = (
                f"N={n}, chunk={chunk_size}, block={cfg_kwargs['block_size_frames']}, "
                f"max_bs={max_batch_size}, avg_dur={avg_dur:.1f}s"
            )
            _warmup_engine(engine, waveforms, is_streaming=True)
            median_ms, std_ms, rtf = _time_streaming(engine, waveforms, durations, num_iters)
        else:
            cfg = EngineConfig(
                ckpt_dir=ckpt_dir,
                device="cuda",
                dtype=dtype,
                service_mode="offline",
                decoder_type=decoder_type,
                fst_path=fst_file,
                max_batch_size=max_batch_size,
                enable_sequence_packing=is_packing,
                max_packed_frames=max_packed_frames,
                max_batch_frames=max_batch_frames if is_length_batch else None,
                decode_admit_window_ms=decode_admit_window_ms,
                **({"decode_method": decode_method} if decode_method else {}),
                **({"quantization": quantization} if quantization is not None else {}),
            )
            engine = ASREngine(cfg)
            live.append(engine)
            if not _family_matches(engine, subroutine, capability):
                return
            served, weight_mib = _start_footprint(engine)
            if is_packing:
                shape_str = f"N={n}, pack_frames={max_packed_frames}, " f"avg_dur={avg_dur:.1f}s"
            elif is_length_batch:
                shape_str = (
                    f"N={n}, batch_frames={max_batch_frames}, "
                    f"max_bs={max_batch_size}, avg_dur={avg_dur:.1f}s"
                )
            else:
                shape_str = f"N={n}, batch={max_batch_size}, avg_dur={avg_dur:.1f}s"
                if family is not None:
                    shape_str += f", admit={admit_mode}"
                    if decode_admit_window_ms:
                        shape_str += f"+{decode_admit_window_ms:.0f}ms"
            if pinned_audio:
                # Measure the path a served request takes.  Off (`--no-pinned-audio`)
                # is the A/B arm, not the default: leaving it off measures the
                # engine packing heap waveforms into staging, which no front-end
                # asks it to do.
                waveforms = _page_lock_waveforms(engine, waveforms)
                n_pinned = sum(1 for w in waveforms if w.is_pinned())
                shape_str += f", pinned={n_pinned}/{n}"
            _warmup_engine(engine, waveforms, is_streaming=False)
            if family is not None:
                # Family subroutines report tick latency + tokens/s on top of
                # the shared metrics; the CTC gates keep the original timing
                # path untouched so their numbers stay comparable over time.
                median_ms, std_ms, rtf, extra_metrics = _time_offline_stepwise(
                    engine, waveforms, durations, num_iters, admit_mode=admit_mode
                )
            else:
                median_ms, std_ms, rtf = _time_offline(engine, waveforms, durations, num_iters)
    except Exception as exc:
        print(f"  [ERROR] {subroutine}: {exc}")
        import traceback

        traceback.print_exc()
        return

    peak_mib = peak_alloc_mib()
    audio_s = sum(durations)
    wall_s = median_ms / 1000.0
    extra_metrics = extra_metrics or {}
    quantized = served not in ("", "none")
    if quantized:
        shape_str += f", quant={served}"

    reporter.workload_row(
        WorkloadRow(
            harness="engine",
            subroutine=subroutine,
            shape=shape_str,
            params=params_of(
                {
                    "utterances": n,
                    "max_batch_size": max_batch_size,
                    "chunk_size": chunk_size if is_streaming else "",
                    "admit_mode": admit_mode if family is not None else "",
                    # Only when quantized, so a full-precision row's params
                    # still join against rows recorded before the column.
                    **({"quantization": served} if quantized else {}),
                }
            ),
            architecture=getattr(engine, "architecture", "") or "",
            ckpt=ckpt_dir,
            decode_method=str(getattr(engine, "decode_method", "") or ""),
            dtype=dtype_str,
            quantization=served,
            max_batch_size=max_batch_size,
            chunk_size=chunk_size if is_streaming else None,
            service_mode="streaming" if is_streaming else "offline",
            cuda_graphs="" if use_cuda_graphs is None else ("on" if use_cuda_graphs else "off"),
            admit_mode=admit_mode if family is not None else "",
            utterances=n,
            audio_s=audio_s,
            wall_s=wall_s,
            median_ms=median_ms,
            std_ms=std_ms,
            iters=num_iters,
            # audio / wall, higher is faster.  The previous harness wrote this
            # column as wall / audio under the name `rtf`, while the service
            # harness wrote its reciprocal under the same name.
            rtfx=audio_s / wall_s if wall_s > 0 else None,
            throughput_utts_per_s=n / wall_s if wall_s > 0 else None,
            tokens=extra_metrics.get("tokens"),
            tokens_per_s=extra_metrics.get("tokens_per_sec"),
            ticks=extra_metrics.get("ticks"),
            tick_p50_ms=extra_metrics.get("tick_p50_ms"),
            tick_p99_ms=extra_metrics.get("tick_p99_ms"),
            weight_mib=weight_mib,
            peak_alloc_mib=peak_mib,
            repro_command=repro_command,
        )
    )


def _family_matches(engine: Any, subroutine: str, capability: Optional[str]) -> bool:
    """Verify the loaded checkpoint actually runs the family this subroutine names.

    Without this a ``--ckpt-dir`` pointing at a CTC Conformer would happily run
    ``aed_offline`` — the engine falls back to the model's default family — and the
    result would be filed under a name it has nothing to do with.  Skips loudly
    instead, naming what the checkpoint does support.
    """
    if capability is None:
        return True
    caps = list(getattr(engine, "capabilities", []))
    resolved = getattr(engine, "decode_method", None)
    if capability not in caps:
        print(
            f"  [SKIP] {subroutine}: this checkpoint advertises {caps} — "
            f"{capability!r} is not among them. Point --ckpt-dir at a "
            f"{capability} checkpoint."
        )
        return False
    if resolved != capability:
        print(
            f"  [SKIP] {subroutine}: engine resolved decode_method={resolved!r}, "
            f"not {capability!r}; refusing to report it under this name."
        )
        return False
    return True


# ---------------------------------------------------------------------------
# Routine module interface
# ---------------------------------------------------------------------------


def _envint(name: str, default):
    """Read an int from ``$name`` if set, else *default*.

    Lets ``.env`` (``MAX_BATCH_SIZE``, ``NUM_UTTERANCES``, ...) set the default
    for an argparse int flag; the CLI flag still wins, because argparse only
    consults the default when the flag is absent.  Sizing that comes from the
    environment is why AGENTS.md rule 8 asks for ``set -a; source .env; set +a``
    before a run -- a missing one measures a different working point without
    saying so.
    """
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"env var {name}={raw!r} is not an int") from None


def parse_args(parser: argparse.ArgumentParser) -> None:
    """Add engine-specific CLI arguments to *parser*."""
    parser.add_argument(
        "--ckpt-dir",
        type=str,
        default=None,
        help="Path to WeNet checkpoint directory (required for engine benchmarks)",
    )
    parser.add_argument(
        "--audio-dir",
        type=str,
        default=None,
        help="Directory containing .wav files (required for engine benchmarks)",
    )
    parser.add_argument(
        "--wfst-path",
        type=str,
        default=None,
        help="WFST directory (containing HLG.pt) or path to HLG.pt "
        "(required for *_wfst subroutines)",
    )
    parser.add_argument(
        "--num-utterances",
        type=int,
        default=_envint("NUM_UTTERANCES", 10),
        help="Number of .wav files to include per benchmark run (default: $NUM_UTTERANCES or 10)",
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=_envint("MAX_BATCH_SIZE", None),
        help="Encoder forward batch size — streaming concurrent pool cap "
        "and offline pipeline micro-batch width. "
        "Default: 32 for streaming; sweep 1/4/8 for offline.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=_envint("CHUNK_SIZE", None),
        help="Encoder chunk size for streaming transcription (default: sweep 8/16/32)",
    )
    parser.add_argument(
        "--num-left-chunks",
        type=int,
        default=-1,
        help="Left context chunks for streaming (-1 = unlimited; default: -1)",
    )
    parser.add_argument(
        "--max-packed-frames",
        type=int,
        default=6000,
        help="Post-subsampling token budget per packed row for the "
        "offline_packing subroutine (default: 6000).",
    )
    parser.add_argument(
        "--admit-mode",
        type=str,
        default="burst",
        choices=("burst", "trickle"),
        help="Arrival pattern for the per-family subroutines: 'burst' adds every "
        "request up front (one wide scheduler batch); 'trickle' adds one per engine "
        "tick, reproducing independent interactive arrivals. Same work either way — "
        "the delta isolates how well a decode family batches across separately "
        "admitted requests (default: burst).",
    )
    parser.add_argument(
        "--max-batch-frames",
        type=int,
        default=None,
        help="Padded-frame budget (max_len * batch) for the "
        "offline_length_batch subroutine (input feature frames).",
    )
    parser.add_argument(
        "--cuda-graphs",
        choices=("on", "off"),
        default=None,
        help="Force CUDA-graph capture on or off (default: the engine's own choice)",
    )
    parser.add_argument(
        "--decode-admit-window-ms",
        type=float,
        default=0.0,
        help="Hold newly admitted requests this long so they batch together",
    )
    parser.add_argument(
        "--no-pinned-audio",
        action="store_true",
        help="Hand the engine pageable waveforms -- the A/B arm, not the served path",
    )
    parser.add_argument(
        "--quantization",
        type=str,
        default=None,
        metavar="Q",
        help="Online quantization of the model's GEMMs: a scheme name (int8_w8a8) or a "
        'JSON object such as \'{"scheme": "int8_w8a8", "ignore": "encoder.embed.*"}\'. '
        "Default: none -- though a checkpoint written by `oasr quantize` is served "
        "quantized regardless, which is why the `quantization` column records what "
        "the engine served rather than this flag.",
    )


def run(args: argparse.Namespace, reporter: Reporter, repro_command: str = "") -> None:
    """Entry point called by benchmarks/run.py."""
    subroutine = getattr(args, "subroutine", "offline") or "offline"
    ckpt_dir = getattr(args, "ckpt_dir", None)
    audio_dir = getattr(args, "audio_dir", None)
    wfst_path = getattr(args, "wfst_path", None)
    num_utterances = getattr(args, "num_utterances", 10) or 10
    max_batch_size = getattr(args, "max_batch_size", None)
    chunk_size = getattr(args, "chunk_size", None)
    num_left_chunks = getattr(args, "num_left_chunks", -1)
    max_packed_frames = getattr(args, "max_packed_frames", 6000) or 6000
    max_batch_frames = getattr(args, "max_batch_frames", None)
    dtype_str = args.dtype if getattr(args, "dtype_explicit", False) else DEFAULT_DTYPE
    # E2E benchmarks are slower — default to fewer iterations
    num_iters = min(getattr(args, "num_iters", 5), 20)

    if ckpt_dir is None:
        raise ValueError("--ckpt-dir is required for engine benchmarks")
    if audio_dir is None:
        raise ValueError("--audio-dir is required for engine benchmarks")

    fst_file = _resolve_fst_file(wfst_path)

    dtype = parse_dtype(dtype_str)
    try:
        quantization = parse_quantization(getattr(args, "quantization", None))
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    is_streaming = _is_streaming_subroutine(subroutine)
    default_mbs = 32 if is_streaming else 4

    for cfg in _resolve_configs(args, subroutine):
        _run_config(
            subroutine=subroutine,
            ckpt_dir=ckpt_dir,
            audio_dir=audio_dir,
            fst_file=fst_file,
            num_utterances=cfg.get("num_utterances", num_utterances),
            chunk_size=cfg.get("chunk_size", chunk_size or 16),
            num_left_chunks=num_left_chunks,
            max_batch_size=cfg.get(
                "max_batch_size", max_batch_size if max_batch_size else default_mbs
            ),
            dtype=dtype,
            num_iters=num_iters,
            reporter=reporter,
            repro_command=repro_command,
            max_packed_frames=max_packed_frames,
            max_batch_frames=max_batch_frames,
            admit_mode=getattr(args, "admit_mode", "burst") or "burst",
            pinned_audio=not getattr(args, "no_pinned_audio", False),
            use_cuda_graphs=(args.cuda_graphs == "on" if args.cuda_graphs else None),
            decode_admit_window_ms=getattr(args, "decode_admit_window_ms", 0.0),
            quantization=quantization,
        )


def _resolve_configs(args: argparse.Namespace, subroutine: str) -> list[dict[str, Any]]:
    """Return a list of config dicts for the sweep.

    If the user passed explicit shape args, run a single config; otherwise
    fall back to DEFAULT_CONFIGS.
    """
    num_utterances = getattr(args, "num_utterances", None)
    max_batch_size = getattr(args, "max_batch_size", None)
    chunk_size = getattr(args, "chunk_size", None)

    # The family subroutines follow their mode's rule.  They used to fall
    # through to the default sweep whatever was passed, so `--num-utterances
    # 2000 --max-batch-size 64` (or the same sizing from .env) silently
    # measured 10 utterances at the sweep's batch widths.
    family = FAMILY_SUBROUTINES.get(subroutine)
    offline = subroutine in (
        "offline",
        "offline_wfst",
        "offline_packing",
        "offline_length_batch",
    ) or (family is not None and family[0] == "offline")
    streaming = subroutine in ("streaming", "streaming_wfst") or (
        family is not None and family[0] == "streaming"
    )
    if offline and max_batch_size is not None:
        return [
            {
                "num_utterances": num_utterances or 10,
                "max_batch_size": max_batch_size,
            }
        ]
    if streaming and chunk_size is not None:
        return [{"num_utterances": num_utterances or 10, "chunk_size": chunk_size}]

    # Default sweep
    return DEFAULT_CONFIGS.get(subroutine, DEFAULT_CONFIGS["offline"])


# ---------------------------------------------------------------------------
# Standalone entry (backwards-compat / direct invocation)
# ---------------------------------------------------------------------------
