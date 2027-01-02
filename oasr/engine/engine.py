# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""ASR inference and serving engine."""

from __future__ import annotations

import functools
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, cast

import numpy as np
import torch

from oasr.jit.core import require_device_family
from oasr.models import PretrainedModel, load_pretrained
from oasr.tokenizers import SentencePieceTokenizer, TokenizerSpec, load_symbol_table
from oasr.utils.capture_guard import CudaWorkLock, cuda_work
from oasr.utils.nvtx import nvtx_pop, nvtx_push
from oasr.vad import VadConfig

from . import gc_freeze, health
from .admission_prep import AdmissionPrep
from .config import EngineConfig
from .decode import EncodeOutput, get_decode_strategy_class
from .executor import (
    Executor,
    OfflineExecutor,
    StreamingExecutor,
)
from .graph_cache import cache_bucket_ladder, plan_prewarm_widths, round_up_bucket
from .health import EngineDeadError, failed_for_an_engine_reason
from .input_processor import InputProcessor
from .longform import LongFormTracker
from .memory import (
    MIN_ACTIVATION_RESERVE_BYTES,
    MIN_BLOCKS_PER_STREAM,
    PREFILL_PROBE_ROWS,
    PROBE_AUDIO_SECONDS,
    UNMEASURED_ACTIVATION_FRACTION,
    KvBudget,
    MemoryProfile,
    bytes_per_kv_block,
    configure_allocator,
    configure_host_threads,
    derive_decode_kv_budget,
    derive_pool_blocks,
    measure_peak_activation,
    read_device_memory,
    streaming_graph_reserve_bytes,
)
from .metrics import (
    AUDIO_SECONDS_SKIPPED,
    SEARCH_OVERFLOW,
    TOKENS_GENERATED,
    VAD_SEGMENTS,
    EngineMetrics,
    build_metrics,
)
from .model_runner import ModelRunner, packs_offline
from .output_processor import OutputProcessor
from .request import DecodingOptions, Request, RequestOutput
from .scheduler import Scheduler
from .streaming_backend import get_streaming_backend_class
from .streaming_backend.paged import resolve_batch_widths
from .vad_stage import OfflineVadSegmenter, StreamingVadStage

logger = logging.getLogger(__name__)


def _tensor_bytes(obj) -> int:
    """Bytes of every tensor in ``obj`` (a tensor, or a tuple / list of them)."""
    if isinstance(obj, torch.Tensor):
        return int(obj.nbytes)
    if isinstance(obj, (tuple, list)):
        return sum(_tensor_bytes(o) for o in obj)
    return 0


#: Admission exceptions that describe the *request*: a malformed spec, an option
#: the decode family rejects, a rate or a length the frontend cannot take, a
#: mode this checkpoint cannot serve.  Anything else raised while admitting -- a
#: CUDA error, an exhausted pool, an assertion -- is the engine's, and is
#: reported as such (``"kind": "internal"``): the serving front-ends turn the
#: first into 400 / INVALID_ARGUMENT and the second into 500 / INTERNAL, so a
#: client does not give up on a request the engine failed, and an engine fault
#: is not filed under client errors where no alert looks for it.
_REQUEST_ERRORS = (ValueError, TypeError, KeyError, NotImplementedError)


def _admission_rejection(request_id: Optional[str], exc: BaseException) -> Dict:
    """The per-spec result row for an admission that raised."""
    row = {"request_id": request_id or "", "error": f"{type(exc).__name__}: {exc}"}
    if not isinstance(exc, _REQUEST_ERRORS):
        row["kind"] = "internal"
        logger.error("admitting request %r failed inside the engine", request_id, exc_info=exc)
    return row


class ASREngine:
    """Single-mode ASR inference engine.

    Configured at construction (``EngineConfig.service_mode``) to handle
    either **streaming** (chunk-by-chunk with paged KV cache, partial
    outputs per tick) **or** **offline** (length-bucketed batched
    single-pass forward, one final output per request) — never both
    within the same lifecycle.

    The engine is a thin orchestrator over one :class:`Executor`
    instance: every public entry (``add_*``, ``feed_chunk``, ``abort``,
    ``step``, ``run``, status) routes through ``self._executor``.
    Throughput features land either as shared changes to
    :class:`InputProcessor` / :class:`ModelRunner` /
    :class:`OutputProcessor` (picked up by either executor) or as
    explicit, deliberate changes to a single executor implementation —
    the two modes never share dead branches.

    Parameters
    ----------
    config : EngineConfig
        Fully configured engine settings.  ``ckpt_dir`` must be set;
        ``service_mode`` defaults to ``"auto"``: streaming when the
        checkpoint and the decode family can stream, offline otherwise.

    Examples
    --------
    The engine is **waveform-only**: ``audio`` arguments are waveform tensors
    / numpy arrays at the model sample rate.  Decode audio files at the entry
    point (the serving front-end, or here the harness) before admitting.

    Streaming::

        engine = ASREngine(EngineConfig(ckpt_dir="/path/to/ckpt"))
        wav, _sr = torchaudio.load("audio.wav")
        text = engine.transcribe(wav.squeeze(0))

    Offline batch::

        cfg = EngineConfig(ckpt_dir="/path/to/ckpt", service_mode="offline")
        engine = ASREngine(cfg)
        wavs = [torchaudio.load(p)[0].squeeze(0) for p in ("a.wav", "b.wav")]
        texts = engine.transcribe_offline(wavs)
    """

    # Device health (see `health.py`).  Class-level so an instance built
    # without `__init__` reads as healthy.
    #: Set once the device can no longer run a kernel; every entry point
    #: refuses from then on.
    _dead_reason: Optional[str] = None
    #: An admission failed inside the engine: probe on the next step even if
    #: that step fails nothing.
    _device_suspect: bool = False
    _last_step_failed_everything: bool = False

    #: Long-form fan-out tracker, ``None`` unless ``EngineConfig.long_form`` is
    #: set and the frontend has a fixed window.  Declared at class level, not
    #: only assigned in ``__init__``, because ``abort_request`` / ``step`` read it
    #: on every call and the concurrency tests drive a hand-built engine through
    #: ``__new__`` — an attribute that exists only after a full construction
    #: would make those entry points depend on construction order.
    _longform: Optional["LongFormTracker"] = None

    #: Device-memory profile taken during construction, ``None`` unless a
    #: capacity was left to derive.  Class-level for the same reason as
    #: ``_longform``: the concurrency tests drive a hand-built engine through
    #: ``__new__``, and a read must not depend on construction having run.
    _memory_profile: Optional[MemoryProfile] = None
    #: Free bytes a streaming capture must leave for the eager path (``0``: unchecked).
    _capture_floor_bytes: int = 0
    #: The derived decoder-KV budget, with the prefill reserve it took off.
    _decode_kv_budget: Optional[KvBudget] = None
    #: The threads that hold accepted requests before the executor sees them:
    #: ``overlap_admit``'s prep and offline ``vad.mode="segment"``'s detector.
    #: Class-level for the same reason as ``_longform``: ``abort_request`` and
    #: ``num_waiting`` ask both, on hand-built engines too.
    _prep: Optional[AdmissionPrep] = None
    _vad_worker: Optional[AdmissionPrep] = None

    def __init__(self, config: EngineConfig) -> None:
        # Loading weights and pre-warming graphs is CUDA work, and another
        # engine in the process may be capturing meanwhile (capture_guard).
        with cuda_work():
            self._construct(config)

    def _construct(self, config: EngineConfig) -> None:
        # Engine-wide re-entrant lock guarding scheduler queues and per-request
        # audio mutations. Held by every public entry (add_*, feed_chunk,
        # abort_request, step, run, num_*). Re-entrant — so run() can call
        # step() without deadlock. Holding it also holds the process's
        # cuda_work() guard, so no other thread's CUDA-graph capture -- another
        # engine worker's included -- can be open while an entry point runs.
        # Uncontended cost is a few microseconds; invisible next to GPU work.
        self._lock = CudaWorkLock()

        self._config = config
        device_str = config.device
        dtype = config.dtype
        # Before the weights: a device of another architecture than the one this
        # process compiles for would load them, then fail at the first kernel.
        require_device_family(device_str)
        # Before the first large allocation, so the weights and every later
        # segment are mapped the expandable way.
        configure_allocator(torch.device(device_str), config.cuda_expandable_segments)
        configure_host_threads(config.torch_num_threads)

        logger.info("Loading model from %s ...", config.ckpt_dir)
        # ``load_pretrained`` accepts a local checkpoint dir (the common case —
        # a straight pass-through to the registry loader) or a HuggingFace Hub
        # repo id, which it downloads first.  Beyond the model it surfaces the
        # converter-emitted tokenizer / feature specs, which fill any
        # engine-config fields the caller left unset.
        loaded = load_pretrained(
            config.ckpt_dir,
            checkpoint_name=config.checkpoint_name,
            device=device_str,
            dtype=dtype,
            architecture=config.architecture,
            quantization=config.quantization,
        )
        model, model_config = loaded.model, loaded.config
        self._model = model
        # Quantized layers chose their kernel lane at load; report it before
        # anything is sized or captured, so an unservable layer is visible.
        self._log_quantization(model)
        config._model_config = model_config
        tokenizer = self._apply_checkpoint_specs(config, loaded)
        if config.service_mode == "auto":
            # Before anything below reads the mode: every component is built
            # for one of the two.
            config.service_mode = self._resolve_service_mode(config, model)
            if config.enable_sequence_packing and config.service_mode != "offline":
                raise ValueError(
                    "enable_sequence_packing requires service_mode='offline', and "
                    "service_mode='auto' resolved to 'streaming' for this checkpoint"
                )

        self._device = torch.device(device_str)
        # An offline-only encoder has no cache spec.  An engine pinned to offline
        # mode also selects the ``none`` streaming backend, so neither case should
        # reserve a streaming cache that no execution path can read.
        cache_spec = model.cache_spec
        # Streaming geometry the *encoder* declares (the backend-derived window /
        # stride are stamped further down, once the backend exists).  Resolved
        # here because the VRAM probe below needs the real chunk window to pick a
        # representative shape.
        config._subsampling_rate_override = model.encoder.subsampling_rate
        config._right_context_override = model.encoder.right_context

        # CUDA Graph capture: each cache type (encoder, feature extraction,
        # CTC) owns its own ``torch.cuda.graph_pool_handle()``. Sharing one
        # pool across *different* cache families turned out to cause silent
        # output aliasing — the encoder graph's intermediate allocations and
        # the feature graph's captured ``feats_out`` ended up at the same
        # device address, so a feature replay clobbered the encoder's
        # captured output buffer. Within one cache family the pool is still
        # shared across shape buckets (that's where the fragmentation win
        # lives). ``InputProcessor`` and ``ModelRunner`` each allocate their
        # own pool internally when ``graph_pool=None``.
        self._graph_pool: Optional[Tuple[int, int]] = None

        # Engine-scope metric collection.  One collector per engine, not a
        # module global: a process holding an ``EnginePool`` of several engines
        # must keep their series apart, which is what the ``engine`` label on
        # the exported metric is for.
        # Now, while the device works: the probe asked after a step that
        # failed a request must not need the allocator (see `health.py`).
        health.watch(self._device)
        self._metrics: EngineMetrics = build_metrics(self._device)

        self._input_processor = InputProcessor(config, self._device, graph_pool=self._graph_pool)
        self._scheduler = Scheduler(config)
        # Decode-method selection: ``config.decode_method`` picks among the
        # checkpoint's advertised capabilities; ``None`` runs the model's
        # default family (the unchanged production path).
        decode_method = config.decode_method or model.default_decode_type
        capabilities = model.capabilities
        if decode_method not in capabilities:
            raise ValueError(
                f"decode_method={decode_method!r} is not a capability of this "
                f"checkpoint (capabilities: {sorted(capabilities)}). Pick one "
                "of those, or leave decode_method=None for the model default."
            )
        self._decode_method = decode_method
        if config.service_mode == "streaming" and model.streaming_kind == "none":
            raise ValueError(
                "this checkpoint's encoder is offline-only (streaming_kind="
                "'none'); it exposes no chunk forward for the streaming "
                "runtime. Use service_mode='offline'."
            )
        # Resolve the decode strategy's declared input ("log_probs" / "hidden"
        # / "both") from the registry *class* before any component is built —
        # the streaming backends route their per-chunk forward on it, and the
        # OutputProcessor (which owns the strategy instance) is constructed
        # only after the runner (it needs the runner-derived geometry).
        strategy_cls = get_decode_strategy_class(decode_method, config)
        consumes = strategy_cls.consumes
        if consumes == "both" and config.service_mode == "streaming":
            raise ValueError(
                f"decode_method={decode_method!r} is offline-only: its strategy "
                "consumes both encoder hidden states and log-probs, which the "
                "streaming chunk forward does not produce (final-only streaming "
                "rescoring is a planned follow-up). Use service_mode='offline'."
            )
        if strategy_cls.incremental and config.service_mode == "streaming":
            raise ValueError(
                f"decode_method={decode_method!r} is offline-only: label-"
                "synchronous AR decoding (AED/LLM) is not genuinely streamable. "
                "Use service_mode='offline'."
            )
        if config.enable_sequence_packing:
            self._check_packing(model, strategy_cls, decode_method)
        # Size the paged KV pool from free VRAM when the operator left it to the
        # engine (``max_num_blocks=None``).  Must happen before the pool is
        # allocated, and after everything else that is already resident, so the
        # profile sees the real occupancy.
        cache_config = None
        if (
            cache_spec is not None
            and config.service_mode == "streaming"
            and get_streaming_backend_class(model.encoder.streaming_kind).allocates_paged_pool
        ):
            # Only a pool-owning runtime needs a cache config or a memory probe.
            if config.max_num_blocks is None:
                self._autosize_kv_pool(config, cache_spec, consumes)
            else:
                self._check_explicit_kv_pool(config, cache_spec)
            if self._device.type == "cuda" and bool(config.use_cuda_graphs):
                # What a streaming capture must leave the eager path: its
                # measured reserve plus one capture's own transients when the
                # pool was derived; an explicit pool pays for no probe (H4), so
                # it gets the reserve's floor.
                profile = self._memory_profile
                self._capture_floor_bytes = (
                    profile.activation_reserve_bytes + profile.activation_bytes
                    if profile is not None
                    else MIN_ACTIVATION_RESERVE_BYTES
                )
            cache_config = config.build_cache_config(cache_spec)
        self._model_runner = ModelRunner(
            model,
            config,
            cache_config,
            graph_pool=self._graph_pool,
            consumes=consumes,
            incremental=strategy_cls.incremental,
        )
        # A packed forward computes no padded frame, so the scheduler's padding
        # guards would only narrow its batches.
        self._scheduler.set_offline_padding_free(self._model_runner.packs_offline)

        # A backend that allocates no streaming state reports ``0`` for both (the
        # offline-only ``none`` backend, and any engine pinned to offline mode, which
        # now selects it — see ``ModelRunner``).  Leave the config's own values in
        # place rather than stamping zeros onto an engine nobody will stream through:
        # the geometry is still introspectable, and an accidental reader gets a
        # plausible window instead of a division by zero.
        if self._model_runner.decoding_window > 0:
            config._decoding_window_override = self._model_runner.decoding_window
            config._stride_override = self._model_runner.stride
            # Whether the closing silence pad has to round the stream up to a whole
            # window first — declared by the runtime, because only it knows whether
            # a sub-window tail can be forwarded.  See
            # ``StreamingEncoderBackend.finalize_align_frames``.
            # Same dynamic-override idiom as the four lines above, and the same
            # ``attr-defined`` noise: these are engine-stamped private fields, not
            # dataclass fields, because making them fields would put them in
            # ``EngineConfig``'s public surface and its round-trip.
            config._finalize_align_frames = (  # type: ignore[attr-defined]
                self._model_runner.streaming_backend.finalize_align_frames
            )

        self._output_processor = OutputProcessor(
            config, decode_type=decode_method, model=model, tokenizer=tokenizer
        )

        # Resolve "auto" VAD and refuse a combination that cannot be served, at
        # construction rather than on the first request.  Needs the strategy —
        # which ASR-derived detector exists is a property of the decode family —
        # so it lands right after the output processor.
        self._vad_stage: Optional[StreamingVadStage] = None
        self._resolve_vad(config, decode_method)

        # Ceiling on in-flight decoder KV for the AR families, derived from free
        # VRAM unless the operator supplied one (``0`` disables it).  Needs the
        # strategy — it owns the per-row footprint — so it lands after the output
        # processor and before the executor that reads the budget.
        if strategy_cls.incremental and config.decode_kv_budget_gib is None:
            self._autosize_decode_kv_budget(config, consumes)

        # Construct only the selected mode's executor; processors remain shared.
        self._executor: Executor = self._build_executor(config)

        # Tune uncovered kernel shapes *before* anything below captures a graph:
        # a captured graph replays the kernels selected when it was captured, so
        # a selection has to be final by then (AGENTS rule 11, oasr.tune I2).
        self._apply_tuning(config)

        # Best-effort prewarming covers common batch sizes and early cache buckets
        # so live streams avoid lazy graph-capture stalls. Other shapes stay lazy.
        if (
            self._device.type == "cuda"
            and bool(config.use_cuda_graphs)
            and config.service_mode == "streaming"
        ):
            try:
                cap = max(1, int(config.max_batch_size))
                backend = self._model_runner.streaming_backend
                backend.set_capture_floor(self._capture_floor_bytes)
                widths = getattr(backend, "graph_batch_widths", None)
                ladder = config.streaming_graph_batch_ladder
                if widths:
                    # The widths the backend actually forwards at: the padding
                    # ladder when the padding lane is on, every width otherwise.
                    batch_sizes = sorted({int(b) for b in widths})
                elif ladder:
                    batch_sizes = sorted({int(b) for b in ladder})
                else:
                    # Every width, because the graph key is the *active* batch
                    # size and that walks 1..max as streams join and finish.
                    # Covering only {1, max} left every width between them to
                    # capture on a live tick.
                    batch_sizes = list(range(1, cap + 1))
                rungs = len(self._model_runner.streaming_backend.cache_bucket_ladder) or 1
                budget = int(config.streaming_graph_max_shapes)
                batch_sizes, dropped = plan_prewarm_widths(batch_sizes, cap, rungs, budget)
                if dropped:
                    keep = max(1, budget // rungs)
                    logger.info(
                        "streaming graph pre-warm budget %d shapes: covering batch "
                        "widths %s (%d widths left lazy; raise "
                        "streaming_graph_max_shapes to cover them)",
                        budget,
                        f"1-{keep} + {cap}",
                        dropped,
                    )
                # ``None`` asks the backend for its own full reachable cache
                # ladder.  The old hand-rolled list stopped at
                # ``num_left_chunks + 1`` chunks, and with the default
                # ``num_left_chunks=-1`` the runtime axis is unbounded, so every
                # stream older than that walked off the end and captured a graph
                # on a live tick every 64 encoder frames.
                self._model_runner.prewarm_encoder_graphs(batch_sizes, cache_t1_buckets=None)
                # The decode side keys its graphs on the *live* cohort width —
                # it sees the streams, never the padding — so it is pre-warmed
                # at every width (a no-op for most families).
                self._output_processor.strategy.prewarm_streaming(
                    list(range(1, cap + 1)), frames=int(config.chunk_size)
                )
            except Exception as exc:  # pragma: no cover
                # An aborted capture leaves the allocator serving out of the
                # capture's pool and the generator in capture mode; neither
                # undoes itself.  See oasr/engine/capture_recovery.py.  Most
                # pre-warm failures are not captures at all, so the recovery
                # must never turn this warning into a crash.
                self._recover_capture_state()
                self._raise_if_kernel_build_failed(exc)
                logger.warning(
                    "Encoder graph pre-warm failed (will capture on first " "chunk instead): %s",
                    exc,
                )

        # Warm the fused-attention compile cache when the encoder exposes the
        # paged-attention interface.  The helper is a no-op on unsupported paths.
        if (
            self._device.type == "cuda"
            and hasattr(model.encoder, "encoders")
            and len(getattr(model.encoder, "encoders", [])) > 0
            and hasattr(getattr(model.encoder.encoders[0], "self_attn", None), "h_kv")
        ):
            from oasr.jit.attention import warmup_fmha

            try:
                warmup_fmha(
                    n_head=model.encoder.encoders[0].self_attn.h,
                    n_kv_head=model.encoder.encoders[0].self_attn.h_kv,
                    head_dim=model.encoder.encoders[0].self_attn.d_k,
                    max_batch_size=config.max_batch_size,
                    chunk_size=config.chunk_size,
                    max_attention_key_size=config.chunk_size * 16,
                    device=self._device,
                    dtype=dtype,
                )
            except Exception as exc:  # pragma: no cover
                self._raise_if_kernel_build_failed(exc)
                logger.warning(
                    "FMHA warmup failed (will compile on first call): %s",
                    exc,
                )

        # Pre-warm the offline path so one-time library and workspace setup does
        # not inflate the first request's latency.
        if self._device.type == "cuda" and config.service_mode == "offline":
            try:
                self._prewarm_offline()
            except Exception as exc:  # pragma: no cover
                self._recover_capture_state()
                self._raise_if_kernel_build_failed(exc)
                logger.warning("Offline prewarm failed (first request will be slow): %s", exc)

        # Admission-prep overlap (offline only): a daemon thread runs the
        # per-request ``prepare_offline`` (waveform normalise + frame-count
        # stamp) off the caller/step thread so it overlaps the GPU ``step()``,
        # which admits what it prepared under the engine lock it already holds.
        # ``AdmissionPrep`` owns the requests in between: it counts them as
        # waiting, returns a failed prep for an error output, and lets an abort
        # withdraw them.
        self._overlap_admit: bool = bool(
            getattr(config, "overlap_admit", False) and config.service_mode == "offline"
        )
        self._prep = None
        if self._overlap_admit:
            self._prep = AdmissionPrep(self._input_processor.prepare_offline)
            self._prep.start()

        # Long-form fan-out is meaningful only for a fixed-window
        # frontend: without one, a long request already decodes end to end and
        # segmenting it would only cost accuracy.
        self._longform: Optional[LongFormTracker] = None
        self._longform_window_samples = 0
        #: Where ``long_form`` cuts: pieces of at most one window, each cut in the
        #: longest pause in the second half of the window, heard by the energy
        #: detector (no weights, so ``long_form`` needs nothing it did not
        #: before).  A cut every ``window`` seconds started and ended windows in
        #: the middle of words, and Whisper answers some of those with a word or
        #: two: Whisper large-v3 lost 1,000 of 13,500 words on 150 s recordings.
        self._longform_splitter: Optional[OfflineVadSegmenter] = None
        window_s = config.feature_config.fixed_window_seconds
        long_form = getattr(config, "long_form", None)
        if long_form is None:
            long_form = window_s is not None and config.service_mode == "offline"
        if long_form:
            if window_s is None:
                logger.warning(
                    "long_form=True but the %r frontend has no fixed window; "
                    "long audio already decodes whole, so segmentation is off",
                    config.feature_config.feature_type,
                )
            else:
                sr = int(config.feature_config.sample_rate)
                self._longform = LongFormTracker(
                    self._output_processor.strategy.detokenizer.token_pieces
                )
                self._longform_window_samples = int(sr * window_s)
                self._longform_splitter = OfflineVadSegmenter(
                    VadConfig(
                        mode="segment", backend="energy", sample_rate=sr, max_speech_s=window_s
                    ).resolve("offline"),
                    torch.device("cpu"),
                )
                logger.info(
                    "long-form decoding enabled: windows of at most %.0fs, cut in pauses",
                    window_s,
                )

        # VAD segmentation reuses the same fan-out and the same fan-in; only the
        # splitter differs.  It *supersedes* the ``long_form`` splitter when both
        # are configured: both cut in pauses, and VAD also leaves out the audio
        # it reads as non-speech, which is what ``segment`` asks for.  A
        # boundary with no gap around it is merged away in
        # ``OfflineVadSegmenter.spans``, which then cuts any span longer than
        # ``max_speech_s`` again, at the longest pause it can find.
        self._vad_splitter: Optional[OfflineVadSegmenter] = None
        #: Width, in samples, of the widest piece a VAD fan-out hands the encoder:
        #: the resolved ``max_speech_s``, for **every** encoder.  It used to be
        #: set for fixed-window frontends only, so a Zipformer was handed a 900 s
        #: chapter the detector read as one run and ran out of memory on it.  The
        #: offline preset's 30 s is the input length the activation probe sizes
        #: the engine for (``PROBE_AUDIO_SECONDS``), so a full batch of maximal
        #: spans is the shape the engine planned for.  ``_resolve_vad`` pins it
        #: to ``window - 2 * speech_pad`` for a fixed-window frontend; using the
        #: *full* window there costs real words -- measured at +2.2 WER on
        #: whisper-tiny, which drops the tail of a window with no padding left.
        #: ``spans`` already returns nothing wider; this width also splits audio
        #: in which the detector found no speech at all.
        self._vad_resplit_samples = 0
        #: Runs the offline detector off the admitting thread, batched across
        #: whatever was admitted since its last call; :meth:`step` fans the
        #: classified requests out.  The detector used to run per request on the
        #: admitting thread -- under ``oasr-server`` the dispatcher, under the
        #: engine lock for a batch admission -- which capped the fast models at
        #: about 1,300 RTFx on the host and 3,000 on CUDA.
        self._vad_worker = None
        vad_cfg = config.vad
        if vad_cfg is not None and vad_cfg.mode == "segment" and config.service_mode == "offline":
            device = torch.device(vad_cfg.device or "cpu")
            if device.type == "cuda" and device.index is None:
                # Pinned here: the detector runs on its own thread, whose current
                # device is not the one this thread may have selected.
                device = torch.device("cuda", torch.cuda.current_device())
            self._vad_splitter = OfflineVadSegmenter(vad_cfg.resolve("offline"), device)
            self._vad_worker = AdmissionPrep.batched(
                self._vad_prepare, max_batch=4 * max(1, int(config.max_batch_size)), name="oasr-vad"
            )
            self._vad_worker.start()
            if self._longform is None:
                self._longform = LongFormTracker(
                    self._output_processor.strategy.detokenizer.token_pieces
                )
            feature_config = config.feature_config
            assert feature_config is not None, "EngineConfig always materialises one"
            budget_s = (
                vad_cfg.resolve("offline").max_speech_s or feature_config.fixed_window_seconds
            )
            if budget_s is not None:
                self._vad_resplit_samples = int(int(feature_config.sample_rate) * float(budget_s))
            logger.info(
                "vad segmentation enabled: backend=%s on %s (supersedes the "
                "fixed-window splitter)",
                vad_cfg.backend,
                device,
            )

        # Every attention variant the tuning table can route this model to,
        # compiled now rather than on whichever live request first needs it.
        if self._device.type == "cuda" and config.precompile_attention:
            self._precompile_attention()

        # Last, so everything construction allocated — the model, the prewarm's
        # graphs and JIT modules — is frozen with it.  See ``gc_freeze``.
        self._gc_frozen = False
        if getattr(config, "gc_freeze", True):
            gc_freeze.freeze()
            self._gc_frozen = True

    def _precompile_attention(self) -> None:
        """Compile the attention variants live traffic can reach, before it arrives.

        A CuTeDSL attention variant compiles on first use, ~1.3 s on the request
        that needs it; which variant depends on the tuned tile for the batch,
        query and key length, and on the key length's parity.  The start-up
        forward only reaches one of them, so this compiles the rest of what the
        tuning table can choose for every attention signature seen so far.  An
        autoregressive family's decoder is only reached by a decode, which the
        offline pre-warm never runs (Whisper's first request spent 2.1-2.2 s of
        2.6 s compiling), so one short decode runs first.
        """
        t0 = time.perf_counter()
        strategy = self._output_processor.strategy
        if self._config.service_mode == "offline" and strategy.incremental:
            try:
                self._warm_one_decode()
            except Exception as exc:  # pragma: no cover - best effort
                logger.warning("decode warm-up failed (first request compiles instead): %s", exc)
        from oasr.jit.attention import precompile_fmha_variants

        try:
            compiled, refused = precompile_fmha_variants(
                budget_s=self._config.precompile_attention_budget_s
            )
        except Exception as exc:  # pragma: no cover - best effort
            logger.warning("attention precompile failed (variants compile on use): %s", exc)
            return
        logger.info(
            "precompiled %d attention variant(s) in %.1f s (%d not servable)",
            compiled,
            time.perf_counter() - t0,
            refused,
        )

    def _warm_one_decode(self) -> None:
        """Run one short request through the whole offline path, then forget it."""
        sr = int(self._config.feature_config.sample_rate)
        gen = torch.Generator().manual_seed(0)
        noise = torch.randn(sr * 2, generator=gen) * 1e-3
        rid = self.add_request(noise, streaming=False, decoding={"max_new_tokens": 4})
        deadline = time.perf_counter() + 120.0
        while time.perf_counter() < deadline:
            if any(o.finished and o.request_id == rid for o in self.step()):
                break
        else:  # pragma: no cover - a decode that never finishes is reported, not fatal
            logger.warning("decode warm-up did not finish within 120 s")
            self.abort_request(rid)
        # The warm-up is not traffic: drop what it recorded.
        self.metrics_snapshot()

    # ------------------------------------------------------------------
    # VRAM-aware capacity sizing
    # ------------------------------------------------------------------

    def _check_explicit_kv_pool(self, config: EngineConfig, cache_spec=None) -> None:
        """Warn when an explicit ``max_num_blocks`` cannot serve ``max_batch_size``.

        The derived path already refuses a pool below
        ``max_batch_size * MIN_BLOCKS_PER_STREAM`` — :func:`derive_pool_blocks`
        takes that as its floor because below it every stream runs out of
        encoder cache.  The **explicit** path had no such check, and a fixed
        block count stays fixed *whatever* ``max_batch_size`` is, so widening the
        pool silently narrows every stream's history:

            frames per stream = max_num_blocks * block_size_frames / max_batch_size

        At 2048 blocks (the default until it became ``None``) and 16 frames that
        is 512 frames per stream at ``max_batch_size=64`` and **32** at 1024 —
        one second of audio.  Streams
        then hit the capacity gate, finalize early with ``finish_reason="length"``
        and a truncated transcript, and the engine gets *faster*, because it is
        decoding less.  A throughput benchmark reads that as a win; this is the
        line that says otherwise.

        A warning rather than a raise: an operator may genuinely want a bounded
        history, and ``num_left_chunks >= 0`` makes a small pool correct by
        design — so does an encoder's trained attention window, which the
        geometry comes from when ``cache_spec`` declares one.  What must not
        happen is it going unsaid.
        """
        blocks = int(config.max_num_blocks or 0)
        batch = max(1, int(config.max_batch_size))
        floor = batch * MIN_BLOCKS_PER_STREAM
        block_size, num_left_chunks = config.streaming_cache_geometry(cache_spec)
        if blocks >= floor or num_left_chunks >= 0:
            return
        frames = blocks * block_size // batch
        logger.warning(
            "max_num_blocks=%d is below the %d blocks max_batch_size=%d needs "
            "(%d per stream): every stream gets %d encoder frames of history and "
            "will be finalized early with finish_reason='length'. Raise "
            "max_num_blocks to >= %d, lower max_batch_size, bound the history with "
            "num_left_chunks, or set max_num_blocks=None to size the pool from VRAM.",
            blocks,
            floor,
            batch,
            MIN_BLOCKS_PER_STREAM,
            frames,
            floor,
        )

    def _autosize_kv_pool(self, config: EngineConfig, cache_spec, consumes: str) -> None:
        """Resolve ``max_num_blocks=None`` into a block count that fits the card.

        Sets ``config.max_num_blocks`` in place, so everything downstream (the
        cache config, the pool, the per-stream ceiling) sees a plain number and
        needs no knowledge that it was derived.

        On a device with no VRAM to measure (a CPU engine) the pool is sized to
        that same ceiling, ``max_batch_size`` streams at their full per-stream
        width, since ``None`` is the default and a CPU engine has to start.

        Raises
        ------
        ValueError
            When not even the minimum viable pool fits — see
            :func:`~oasr.engine.memory.derive_pool_blocks`.
        """
        # Blocks one stream can hold, hence the ceiling past which the pool is
        # memory nothing can hand out.  With eviction the retained history is an
        # exact requirement (the pool has no capacity gate — see
        # ``CacheConfig.__post_init__``), so the floor and the ceiling coincide
        # and the derivation degenerates into "check that it fits".
        #
        # The geometry is the one ``build_cache_config`` builds the pool with.
        # An encoder's trained window makes it ``ceil(window / chunk) + 1``
        # chunk-sized pages; sized from the config's raw values instead, Nemotron
        # at 32 streams derived 16384 pages for the 160 it retains, and at
        # ``chunk_size=28`` priced them at 16 frames and ran out of memory
        # allocating 1.75x the measured budget.
        batch = max(1, int(config.max_batch_size))
        block_size, num_left_chunks = config.streaming_cache_geometry(cache_spec)
        if num_left_chunks >= 0:
            frames = int(config.chunk_size) * num_left_chunks
            per_stream = max(1, -(-frames // block_size))
            per_stream = min(per_stream, int(config.max_blocks_per_seq))
            floor_per_stream = per_stream
        else:
            per_stream = int(config.max_blocks_per_seq)
            floor_per_stream = min(per_stream, MIN_BLOCKS_PER_STREAM)
        if self._device.type != "cuda":
            config.max_num_blocks = batch * per_stream
            logger.info(
                "paged KV pool: %d blocks (%d streams x %d blocks); device=%s has no "
                "VRAM to measure, so the pool is what the block table can address",
                config.max_num_blocks,
                batch,
                per_stream,
                config.device,
            )
            return
        per_block = bytes_per_kv_block(
            num_layers=cache_spec.num_layers,
            block_size_frames=block_size,
            n_kv_head=cache_spec.n_kv_head,
            head_dim=cache_spec.head_dim,
            dtype=config.dtype,
        )
        profile = self._profile_device_memory(config, consumes)
        graph_reserve = self._streaming_graph_reserve(
            config, cache_spec, profile, per_stream=per_stream, block_size=block_size
        )
        sizing = derive_pool_blocks(
            profile,
            per_block,
            min_blocks=batch * floor_per_stream,
            max_blocks=batch * per_stream,
            reserve_bytes=graph_reserve,
        )
        config.max_num_blocks = sizing.blocks
        logger.info(
            "paged KV pool derived from VRAM: %s | %s | streaming graph reserve %.2fGiB",
            sizing.describe(),
            profile.describe(),
            graph_reserve / float(1024**3),
        )
        if sizing.limited_by == "block_table" and num_left_chunks < 0:
            # The card could afford more, but no stream could address it.  Say so:
            # the remaining lever is the per-stream ceiling, not the pool size, and
            # the operator has no way to tell those apart from the number alone.
            logger.info(
                "the pool is capped by max_blocks_per_seq (%d) x max_batch_size "
                "(%d), not by VRAM (%.2fGiB was available). Raise "
                "max_blocks_per_seq to spend it on a longer per-stream history.",
                config.max_blocks_per_seq,
                batch,
                profile.available_bytes / float(1024**3),
            )

    def _streaming_graph_reserve(
        self,
        config: EngineConfig,
        cache_spec,
        profile: MemoryProfile,
        *,
        per_stream: int,
        block_size: int,
    ) -> int:
        """Bytes the streaming graph pre-warm will take, held back from the pool.

        The pre-warm captures after the pool is allocated -- its graphs read the
        pool's addresses -- so it cannot be measured first.  It is priced from the
        same plan it will follow: :func:`resolve_batch_widths` and
        :func:`plan_prewarm_widths` give the widths, the cache ladder of a stream
        at its block-table ceiling gives the rungs (an upper bound: the real
        ladder stops at the pool's fair share, which this derivation is about to
        decide), and the probe gives the per-row I/O every capture keeps alive.
        ``0`` when nothing will be captured.
        """
        if not (bool(config.use_cuda_graphs) and config.service_mode == "streaming"):
            return 0
        rows_io = int(getattr(self, "_probe_io_bytes_per_row", 0) or 0)
        if not profile.activation_measured or rows_io <= 0:
            return 0
        cap = max(1, int(config.max_batch_size))
        prefill = cache_spec.fixed_attention_window is not None
        if prefill:
            rungs = 1
        else:
            capacity = int(per_stream) * int(block_size)
            if config.streaming_cache_geometry(cache_spec)[1] >= 0:
                capacity = round_up_bucket(max(0, (int(per_stream) - 1) * int(block_size)))
            growth = float(getattr(config, "streaming_graph_cache_growth", 1.5))
            rungs = len(cache_bucket_ladder(capacity, growth=growth)) or 1
        pad = config.streaming_graph_pad_batch
        if pad is None:
            pad = not prefill
        widths = resolve_batch_widths(config.streaming_graph_batch_ladder, bool(pad), cap)
        planned, _ = plan_prewarm_widths(widths, cap, rungs, int(config.streaming_graph_max_shapes))
        return streaming_graph_reserve_bytes(
            io_bytes_per_row=rows_io,
            capture_rows=rungs * sum(planned),
            activation_bytes=profile.activation_bytes,
        )

    def _autosize_decode_kv_budget(self, config: EngineConfig, consumes: str) -> None:
        """Resolve ``decode_kv_budget_gib=None`` into a byte ceiling for AR decode.

        Leaves the budget off (``None``) on a non-CUDA device: there is no VRAM
        ceiling to enforce, and inventing one would throttle admission for no
        reason.  The executor reads any falsey value as "no byte budget".
        """
        if self._device.type != "cuda":
            return
        try:
            per_row = self._output_processor.strategy.kv_bytes_per_row()
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("kv_bytes_per_row failed (%s); budgeting without it", exc)
            per_row = None
        profile = self._profile_device_memory(config, consumes)
        prefill = self._measure_prefill_per_row(config, consumes) if per_row else None
        budget = derive_decode_kv_budget(
            profile, bytes_per_row=per_row, prefill_bytes_per_row=prefill
        )
        self._decode_kv_budget = budget
        config.decode_kv_budget_gib = budget.gib
        log = logger.warning if budget.clamped_to_one_row else logger.info
        log(
            "decoder-KV budget derived from VRAM: %s | %s",
            budget.describe(),
            profile.describe(),
        )

    def _profile_device_memory(self, config: EngineConfig, consumes: str) -> MemoryProfile:
        """Measure the device: what is resident, and what one forward costs.

        Cached for the engine's lifetime — both derivations describe the same
        moment, and the probe forward is not free.
        """
        if self._memory_profile is not None:
            return self._memory_profile
        activation = 0
        measured = True
        try:
            activation = measure_peak_activation(
                lambda: self._probe_forward(config, consumes), self._device
            )
        except Exception as exc:
            measured = False
            logger.warning(
                "activation probe failed (%s); reserving %.0f%% of the budget for "
                "transients instead of a measured peak",
                exc,
                100.0 * UNMEASURED_ACTIVATION_FRACTION,
            )
        free, total = read_device_memory(self._device)
        profile = MemoryProfile(
            total_bytes=total,
            free_bytes=free,
            activation_bytes=activation,
            utilization=float(config.gpu_memory_utilization),
            activation_measured=measured,
        )
        self._memory_profile = profile
        return profile

    def _probe_forward(self, config: EngineConfig, consumes: str) -> None:
        """One representative forward at the widest shape the engine will run.

        Widest, not longest: the peak transient scales with ``max_batch_size`` x
        the per-row input length, and the engine's own ceiling on both is what
        the reserve has to cover.

        * streaming — one encoder chunk window at the full cohort width, which is
          exactly the shape ``forward_step`` issues at steady state.
        * offline — the frontend's fixed window if it has one, else
          :data:`~oasr.engine.memory.PROBE_AUDIO_SECONDS` of audio.

        Goes through ``InputProcessor.collate`` and the same ``consumes`` routing
        as production, so fbank staging and the head's ``(B, T, V)`` log-probs are
        in the measurement rather than assumed away.  Calls the **model** rather
        than ``ModelRunner``: the pool derivation runs before the runner exists
        (the runner is what allocates the pool), and the runner only delegates.
        """
        rows = max(1, int(config.max_batch_size))
        reqs = self._probe_requests(config, rows)
        feats, lengths = self._input_processor.collate(reqs)
        out: Any
        with torch.no_grad():
            if consumes == "hidden":
                out = self._model.encode_offline(feats, lengths)
            elif consumes == "both":
                hidden, _ = self._model.encode_offline(feats, lengths)
                out = (hidden, self._model.head(hidden))
            else:
                out = self._model.forward_offline(feats, lengths)
        # What one captured row keeps alive: its input window and its output.
        # The streaming graph reserve multiplies this by the rows the pre-warm
        # captures (see ``_streaming_graph_reserve``).
        self._probe_io_bytes_per_row = (feats.nbytes + _tensor_bytes(out)) // rows
        if config.service_mode == "streaming":
            # ``collate`` is the *offline* ingest path; a streaming engine will
            # never touch the staging buffers it just grew, so give them back
            # rather than leaving pinned host memory resident for the process.
            self._input_processor.release_staging()

    @staticmethod
    def _probe_requests(config: EngineConfig, batch: int) -> List[Request]:
        """``batch`` silent requests at the widest input the engine will run.

        * streaming — one encoder chunk window, the shape ``forward_step``
          issues at steady state.
        * offline — the frontend's fixed window if it has one, else
          :data:`~oasr.engine.memory.PROBE_AUDIO_SECONDS` of audio.
        """
        fc = config.feature_config
        assert fc is not None  # EngineConfig.__post_init__ always materialises one
        sr = int(fc.sample_rate)
        if config.service_mode == "streaming":
            # Feature frames one chunk consumes -> samples, snip_edges geometry.
            frames = int(config.decoding_window)
            n = fc.frame_length_samples + max(0, frames - 1) * fc.frame_shift_samples
        else:
            window_s = fc.fixed_window_seconds or PROBE_AUDIO_SECONDS
            n = int(sr * float(window_s))
        return [
            Request(audio=torch.zeros(n, dtype=torch.float32), streaming=False, sample_rate=sr)
            for _ in range(batch)
        ]

    def _measure_prefill_per_row(self, config: EngineConfig, consumes: str) -> Optional[int]:
        """An AR family's prefill transient per row, decoder KV excluded.

        ``None`` when the strategy has no prefill to probe, or the probe failed.
        Then the budget reserves nothing for prefill, as it always had.

        Measured, not modelled.  :data:`~oasr.engine.memory.PREFILL_PROBE_ROWS`
        silent windows are encoded outside the measurement, then prefilled
        through the strategy's own path
        (:meth:`~oasr.engine.decode.incremental.IncrementalArStrategy.probe_prefill`).
        The decoder KV that prefill leaves in its state is taken off the peak,
        because the budget charges it already.  What remains is one decoder
        forward over every row's whole prompt.  It is linear in the rows, so a
        prefill the executor admits ``R`` rows wide costs ``R`` times this.  On
        Qwen2-Audio that is 113 MiB per row, and the 26 rows an int8 budget
        admitted ran out of memory.
        """
        probe = getattr(self._output_processor.strategy, "probe_prefill", None)
        if probe is None or consumes != "hidden":
            return None
        rows = max(1, min(PREFILL_PROBE_ROWS, int(config.max_batch_size)))
        try:
            feats, lengths = self._input_processor.collate(self._probe_requests(config, rows))
            with torch.no_grad():
                enc_out, enc_lengths = self._model.encode_offline(feats, lengths)
            del feats, lengths
            held: List[int] = []
            peak = measure_peak_activation(
                lambda: held.append(probe(enc_out, enc_lengths)), self._device
            )
            return max(0, peak - held[0]) // rows
        except Exception as exc:
            logger.warning(
                "prefill probe failed (%s); the decoder-KV budget reserves nothing for "
                "prefill, which then has only the utilization headroom",
                exc,
            )
            return None
        finally:
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Request management
    # ------------------------------------------------------------------

    def _resolve_vad(self, config: EngineConfig, decode_method: str) -> None:
        """Pin the VAD backend and check the mode is serviceable.

        Three things are settled here, all of them at construction:

        1. the detector's sample rate is the engine's, because the engine is
           single-rate and never resamples — a detector running at another rate
           would report spans in a different second than the transcript;
        2. ``backend=None`` ("auto") becomes the concrete ASR-derived kind the
           running decode family can feed, which is what makes *"no separate VAD
           model configured"* a real configuration rather than a degraded one;
        3. a mode the configured detector cannot serve raises **here**, naming
           the gap, instead of producing one whole-file segment that a client
           cannot distinguish from audio that really was one long utterance.
        """
        vad = config.vad
        if vad is None or not vad.enabled:
            return
        from oasr.vad import get_vad_spec

        # ``EngineConfig.__post_init__`` always materialises one; binding it here
        # keeps the rest of this method free of the Optional and gives a clear
        # failure if that invariant ever breaks.
        feature_config = config.feature_config
        assert feature_config is not None, "EngineConfig always materialises a feature_config"
        feature_rate = int(feature_config.sample_rate)
        if vad.sample_rate != feature_rate:
            if vad.sample_rate != 16000:  # 16000 is the field default, i.e. unset
                logger.warning(
                    "vad.sample_rate=%d is ignored: the engine is single-rate and "
                    "serves %d Hz, so the detector runs at that rate",
                    vad.sample_rate,
                    feature_rate,
                )
            vad.sample_rate = feature_rate

        strategy = self._output_processor.strategy
        family_kind = strategy.speech_activity_kind
        streaming = config.service_mode == "streaming"

        if vad.backend is None:
            if family_kind is None:
                raise ValueError(
                    f"vad.mode={vad.mode!r} needs a speech detector, but "
                    f"decode_method={decode_method!r} carries no per-frame "
                    "speech signal of its own and no vad.backend was configured. "
                    "Set --vad-backend (e.g. 'energy'), or run a decode family "
                    "whose output carries one."
                )
            vad.backend = family_kind

        spec = get_vad_spec(vad.backend)
        if spec.needs_weights and not vad.model_dir:
            raise ValueError(
                f"vad.backend={vad.backend!r} is a model with its own weights, and "
                "no vad.model_dir was given. Pass --vad-model-dir (or "
                "VadConfig.model_dir); there is no fallback, because a detector "
                "with uninitialised weights would report an activity trace that "
                "looks like a distribution and means nothing."
            )
        if spec.is_asr_derived and vad.backend != family_kind:
            own = repr(family_kind) if family_kind else "none"
            raise ValueError(
                f"vad.backend={vad.backend!r} reads a tensor that "
                f"decode_method={decode_method!r} does not produce (this "
                f"family's own detector is {own}). An ASR-derived detector is "
                "tied to the family whose output it reads."
            )
        if spec.is_asr_derived and not strategy.asr_speech_activity_modes:
            raise ValueError(
                f"vad.backend={vad.backend!r} is this family's detector, but the "
                "current configuration cannot supply it (a transducer under beam "
                "search records labels rather than frames, and a Whisper snapshot "
                "without a no-speech token has nothing to read). Configure a "
                "separate detector with --vad-backend, or change the decode "
                "configuration."
            )

        if (
            vad.mode == "segment"
            and streaming
            and getattr(config, "overlap_partial_readback", False)
        ):
            # The overlapped read-back emits the *previous* emit step's partial,
            # and it identifies a still-live stream by ``stream_id``.  A turn
            # boundary frees and re-creates the decode session under the same
            # stream_id, so a partial issued against the closed turn would be
            # collected against the new one and published as if it belonged to
            # it — the old turn's text, a turn late, in front of the new turn's.
            raise ValueError(
                "vad.mode='segment' cannot run with overlap_partial_readback=True: "
                "a turn boundary recreates the decode session under the same "
                "stream id, so an in-flight partial would be attributed to the "
                "turn after the one it came from. Disable one of the two."
            )
        if not streaming and not spec.is_asr_derived and vad.mode != "segment":
            # A waveform detector offline is wired for segmentation and nothing
            # else: the post-hoc labelling path reads the *decode family's* own
            # signal, so this combination would resolve cleanly and then produce
            # no segments at all — a silent no-op, which is the one outcome this
            # whole resolver exists to prevent.
            raise ValueError(
                f"vad.backend={vad.backend!r} is a waveform detector, and an "
                f"offline engine only runs one for vad.mode='segment' (got "
                f"{vad.mode!r}). Use --vad-mode segment to cut the audio at "
                "speech boundaries, or drop --vad-backend to label it with the "
                "decode family's own signal."
            )

        # ``segment`` needs a detector that can run *ahead* of the encoder, in
        # both service modes and for the same reason: it is the mode that decides
        # which audio the model sees.  Streaming needs ``stream`` on top, because
        # there it has to reach that verdict incrementally.
        if vad.mode == "segment":
            roles = ("presegment", "stream") if streaming else ("presegment",)
        else:
            roles = ("stream",) if streaming else ("posthoc",)
        for role in roles:
            if spec.can(role):
                continue
            raise ValueError(
                f"vad.backend={vad.backend!r} declares roles {list(spec.modes)}, "
                f"which does not include {role!r} — what a "
                f"{config.service_mode} engine in vad.mode={vad.mode!r} needs. "
                + (
                    "An ASR-derived detector reads what the encoder produced, so "
                    "it cannot decide what the encoder sees; configure a waveform "
                    "detector such as 'energy'."
                    if spec.is_asr_derived and role == "presegment"
                    else "Pick a detector that declares it."
                )
            )
        if vad.mode == "endpoint" and not streaming:
            raise ValueError(
                "vad.mode='endpoint' is a streaming control: an offline request "
                "already has exactly one utterance boundary, its end. Use "
                "vad.mode='segment' to cut long audio at speech boundaries, or "
                "'observe' to label it."
            )
        # A peaky detector cannot resolve a short silence from its own sparsity;
        # raise the preset to what it declares it can actually tell apart, and
        # say so, rather than letting the operator discover it from shredded
        # segments.  Only ever raises: an operator who asked for *longer* keeps
        # their value.
        floor = int(spec.min_silence_floor_ms)
        if floor > 0:
            resolved = vad.resolve(config.service_mode)
            if (resolved.min_silence_ms or 0) < floor:
                logger.info(
                    "vad.min_silence_ms raised %d -> %d ms: the %r signal is "
                    "sparse between emissions and cannot resolve a shorter gap",
                    resolved.min_silence_ms or 0,
                    floor,
                    vad.backend,
                )
                vad.min_silence_ms = floor

        window_s = feature_config.fixed_window_seconds
        if vad.mode == "segment" and window_s is not None:
            # A fixed-window frontend pads and *trims* every utterance to its
            # window, so a segment longer than it would be silently truncated —
            # and admission would reject it outright.  The padding counts: a 30 s
            # segment plus 400 ms on each side is 30.8 s, which does not fit.
            # Resolve first to read the padding the preset chose, then pin the
            # cap on the unresolved config so ``resolve`` honours it.
            resolved = vad.resolve(config.service_mode)
            budget = float(window_s) - 2.0 * resolved.speech_pad_seconds
            if budget <= 0:
                raise ValueError(
                    f"vad.speech_pad_ms={resolved.speech_pad_ms} leaves no room in "
                    f"the {feature_config.feature_type!r} frontend's "
                    f"{window_s:.0f}s window; lower it."
                )
            if resolved.max_speech_s is None or resolved.max_speech_s > budget:
                vad.max_speech_s = budget
                logger.info(
                    "vad.max_speech_s capped at %.2fs to fit the %r frontend's "
                    "%.0fs window with %d ms of padding",
                    budget,
                    feature_config.feature_type,
                    window_s,
                    resolved.speech_pad_ms or 0,
                )
        resolved_cfg = vad.resolve(config.service_mode)
        if streaming and vad.emits_events:
            clock = getattr(strategy, "_clock", None)
            if spec.is_asr_derived:
                if clock is None:
                    # Same refusal as word timings, for the same reason: a detector
                    # fed a guessed frame rate reports boundaries that are plausible
                    # and uniformly wrong by a constant factor.
                    raise ValueError(
                        f"vad.mode={vad.mode!r} needs the encoder frame rate, which "
                        f"decode_method={decode_method!r} cannot resolve (no feature "
                        "config or no declared subsampling). Speech-activity times "
                        "would be scaled by an unknown constant."
                    )
                stage_spf = clock.seconds_per_frame
                # An ASR-derived detector's tensor is produced on the engine's
                # device and is large; keeping the detector beside it is free.
                stage_device = torch.device(vad.device or config.device)
            else:
                stage_spf = spec.framing_for(resolved_cfg).seconds_per_frame(
                    resolved_cfg.sample_rate
                )
                # A waveform detector reads the audio, which arrives on the host.
                # Sending it to the GPU costs an H2D plus the device→host read of
                # its own answer — a synchronisation per tick, inside the step
                # loop, for a couple of pooling ops.  The offline splitter defaults
                # to CPU for the same reason; ``vad.device`` overrides both.
                stage_device = torch.device(vad.device or "cpu")
            self._vad_stage = StreamingVadStage(
                resolved_cfg,
                seconds_per_frame=stage_spf,
                device=stage_device,
                detector_kwargs=strategy.speech_activity_kwargs(),
            )
        # The frame rate is the detector's, not the config's: an ASR-derived
        # detector runs on the *encoder* grid (40 ms on a 4x-subsampled
        # Conformer), and reporting the waveform hop here would understate the
        # resolution by 4x for every one of them.
        clock = getattr(strategy, "_clock", None)
        if self._vad_stage is not None:
            resolution_ms = 1000.0 * self._vad_stage.seconds_per_frame
        elif spec.is_asr_derived and clock is not None:
            resolution_ms = 1000.0 * clock.seconds_per_frame
        else:
            resolution_ms = float(resolved_cfg.hop_ms)
        logger.info(
            "voice activity: backend=%s mode=%s preset=%s min_silence=%dms " "resolution=%.0fms",
            vad.backend,
            vad.mode,
            resolved_cfg.preset,
            resolved_cfg.min_silence_ms or 0,
            resolution_ms,
        )

    def _resolve_sample_rate(self, sample_rate: Optional[int]) -> int:
        """Validate a caller-supplied rate, or default to the model's.

        ``None`` means "whatever this checkpoint runs at" — the only rate the
        engine can serve, since every frame count comes from
        ``feature_config.sample_rate`` and nothing here resamples.  Anything else
        must match it exactly; see
        :meth:`~oasr.engine.input_processor.InputProcessor.check_sample_rate` for
        why a mismatch cannot be allowed through.

        Resolved on the *caller's* thread so the raise reaches them: under
        ``overlap_admit`` the same check inside ``prepare_offline`` runs on the
        prep thread, where it would only be logged.
        """
        if sample_rate is None:
            return int(self._config.feature_config.sample_rate)
        self._input_processor.check_sample_rate(sample_rate)
        return int(sample_rate)

    def _vad_skips(self, samples: int, sample_rate: int) -> bool:
        """Whether a request this long decodes whole without the detector.

        ``VadConfig.min_audio_s`` asks for it; audio wider than the piece the
        encoder takes (``_vad_resplit_samples``) is never skipped, since it has
        to be cut somewhere and the detector is what finds the pauses.
        """
        vad = getattr(self._config, "vad", None)
        limit = getattr(vad, "min_audio_s", None)
        if limit is None or samples > float(limit) * float(sample_rate):
            return False
        return not (0 < self._vad_resplit_samples < samples)

    def _maybe_fan_out_longform(
        self, req: Request, vad_batch: Optional[List[Request]] = None
    ) -> Optional[str]:
        """Split an offline request's audio into per-window child requests.

        Returns the parent request id when the request was taken -- fanned out,
        or handed to the VAD thread -- or ``None`` when it fits one window, or
        no splitter is configured, and ``req`` should be admitted normally.  The
        caller sees one id either way; :meth:`step` merges the children back.

        Under ``vad.mode="segment"`` a request the detector has to see is held
        by the VAD thread (:meth:`_vad_prepare`), and the fan-out happens at
        the next :meth:`step` that finds it classified.  ``vad_batch`` collects
        those requests for the caller to submit together, so one admission
        batch reaches the detector as one call.

        Every offline admission path calls this — :meth:`add_request` *and* the
        two batch paths the serving dispatcher uses.  Only the first did once, so
        ``--long-form`` and ``--vad-mode segment`` did nothing under
        ``oasr-server``: Whisper refused anything past 30 s and a Kaldi frontend
        encoded whole files.  The caller validates ``req`` first; a rejection
        after the windows are registered would leave the parent waiting on
        children that never run.
        """
        if self._longform is None or req.streaming:
            return None
        wave = torch.as_tensor(req.audio, dtype=torch.float32, device="cpu").reshape(-1)
        if self._vad_worker is not None and not self._vad_skips(int(wave.numel()), req.sample_rate):
            if vad_batch is None:
                self._submit_vad([req])
            else:
                vad_batch.append(req)
            return req.request_id
        return self._fan_out(req, wave, None)

    def _vad_prepare(self, batch: List[Request]) -> List[Optional[BaseException]]:
        """The VAD thread's prep: one detector call for ``batch``, spans on each request.

        Touches only the requests (``AdmissionPrep``'s contract): the fan-out
        registers windows and admits them, which needs the engine lock, so it
        waits for :meth:`_drain_vad`.
        """
        splitter = cast(OfflineVadSegmenter, self._vad_splitter)
        waves = [
            torch.as_tensor(req.audio, dtype=torch.float32, device="cpu").reshape(-1)
            for req in batch
        ]
        t0 = time.perf_counter()
        found = splitter.spans_many(waves)
        self._metrics.observe_stage("offline.vad", time.perf_counter() - t0)
        for req, wave, spans in zip(batch, waves, found):
            if spans is None and 0 < self._vad_resplit_samples < int(wave.numel()):
                # The detector found no speech, but the audio is wider than any
                # piece this engine hands its encoder: a fixed-window frontend
                # cannot take it whole, and another encoder may not have the
                # memory to.  Having asked for segmentation and got a rejection
                # is the worst of both, so cut the undivided audio below.
                spans = [(0, int(wave.numel()))]
            req.vad_spans = spans
        return [None] * len(batch)

    def _drain_vad(self) -> List[RequestOutput]:
        """Fan out, or admit whole, every request the VAD thread has classified.

        Runs at the head of :meth:`step`, under the engine lock.  Returns an
        error output for each request whose detector call or admission raised.
        """
        worker = cast(AdmissionPrep, self._vad_worker)
        executor = cast(OfflineExecutor, self._executor)
        rejected: List[RequestOutput] = []
        for req, exc in worker.drain():
            if exc is not None:
                rejected.append(executor.reject_prep(req, exc, stage="vad"))
                continue
            spans, req.vad_spans = req.vad_spans, None
            try:
                wave = torch.as_tensor(req.audio, dtype=torch.float32, device="cpu").reshape(-1)
                if self._fan_out(req, wave, spans) is None:
                    if self._overlap_admit:
                        self._admission_prep().submit([req])
                    else:
                        executor.admit(req)
            except Exception as err:  # noqa: BLE001 - answered, as on the admitting thread
                rejected.append(executor.reject_prep(req, err))
        return rejected

    def _fan_out(
        self, req: Request, wave: torch.Tensor, spans: Optional[List[Tuple[int, int]]]
    ) -> Optional[str]:
        """Admit ``wave`` as child windows: at ``spans``, else ``long_form``'s pauses.

        ``None`` when there is nothing to cut (no spans, and the audio fits one
        ``long_form`` window or there is no ``long_form`` splitter): admit
        ``req`` whole.
        """
        from .longform import split_windows

        tracker = self._longform
        if tracker is None:  # pragma: no cover - only called with a tracker
            return None
        sample_rate = req.sample_rate
        # Window starts in samples, so the tracker sees two windows that only
        # touch as exactly touching, with no rounding to read as an overlap.
        first: List[int]
        if spans is not None:
            windows: List[torch.Tensor] = []
            first = []
            for start, end in spans:
                piece = wave[start:end]
                if 0 < self._vad_resplit_samples < int(piece.numel()):
                    # Audio wider than the budget that the detector could not
                    # divide (it found no speech in it; ``spans`` bounds every
                    # span it returns): it has to be cut somewhere, so cut it at
                    # the budget.  With no overlap: measured on whisper-tiny over
                    # noisy long-form audio, a 1 s overlap cost +2.26 WER against
                    # a clean cut, because ``merge_texts`` matches a repeated
                    # hallucination at the seam and drops real words with it.
                    subs = split_windows(piece, self._vad_resplit_samples)
                    windows.extend(subs)
                    first.extend(start + k * self._vad_resplit_samples for k in range(len(subs)))
                    continue
                windows.append(piece)
                first.append(start)
        else:
            # No VAD, or VAD found nothing worth cutting at — fall back to the
            # ``long_form`` splitter, which is a no-op for audio that already
            # fits.  Returning here rather than fanning out a single child keeps
            # "VAD found one span covering everything" identical to "VAD off".
            if (
                self._longform_splitter is None
                or int(wave.numel()) <= self._longform_window_samples
            ):
                return None
            pieces = self._longform_splitter.pieces(wave)
            windows = [wave[start:end] for start, end in pieces]
            first = [start for start, _ in pieces]
        starts = [s / float(sample_rate) for s in first]
        ends = [(s + int(w.numel())) / float(sample_rate) for s, w in zip(first, windows)]

        parent_id = req.request_id
        child_ids: List[str] = [tracker.child_id(parent_id, i) for i in range(len(windows))]
        if spans is not None:
            kept = sum(int(w.numel()) for w in windows)
            self._metrics.incr(VAD_SEGMENTS, float(len(windows)))
            self._metrics.incr(
                AUDIO_SECONDS_SKIPPED,
                max(0.0, (int(wave.numel()) - kept) / float(sample_rate)),
            )
        logger.debug(
            "%s request %s: %.1fs -> %d segments (%.1fs of speech)",
            "vad-segmented" if spans is not None else "long-form",
            parent_id,
            wave.numel() / float(sample_rate),
            len(windows),
            sum(int(w.numel()) for w in windows) / float(sample_rate),
        )
        children = [
            Request(
                w,
                request_id=cid,
                streaming=False,
                sample_rate=sample_rate,
                priority=req.priority,
                decoding=req.decoding,
            )
            for cid, w in zip(child_ids, windows)
        ]
        # The windows are admitted directly, not through an entry point that
        # would try to fan them out again, and with the parent's options, which
        # the caller has already validated.  Under the lock, which is reentrant,
        # so no step can finish a window before its parent is registered.
        with self._lock:
            tracker.register(parent_id, child_ids, starts, ends)
            try:
                if self._overlap_admit:
                    self._admission_prep().submit(children)
                else:
                    for child in children:
                        self._executor.admit(child)
            except Exception:
                for cid in tracker.abandon(parent_id):
                    self._abort_admitted(cid)
                raise
        return parent_id

    def add_request(
        self,
        audio: Union[torch.Tensor, "np.ndarray"],
        request_id: Optional[str] = None,
        sample_rate: Optional[int] = None,
        streaming: bool = True,
        priority: int = 0,
        decoding: Optional[Union[DecodingOptions, Dict]] = None,
    ) -> str:
        """Add a new request to the engine.

        Both paths defer actual feature extraction until the engine step
        loop can batch it: streaming ingests audio **chunk by chunk** inside
        ``step()`` (batched across all active streams in one GPU fbank
        call), and the offline executor batches fbank within each GPU
        micro-batch.  What :meth:`add_request` does synchronously is load
        the waveform, stamp a cheap but exact (Kaldi ``snip_edges``
        formula) frame count so the scheduler can bucket by length, and
        split the waveform into streaming audio chunks on the CPU.  No
        fbank runs until the request is admitted and stepped.

        Parameters
        ----------
        audio : Tensor or ndarray
            A **waveform** at the model sample rate.  File decoding happens at
            the entry point, never in the engine — passing a file path raises
            ``TypeError``.
        request_id : str, optional
            Unique identifier.  Auto-generated if omitted.
        sample_rate : int, optional
            Sample rate of ``audio`` in Hz.  Defaults to the model's own rate.
            The engine does **not** resample: any other value raises
            ``ValueError`` rather than transcribing the audio at the wrong
            speed.  Resample at the entry point (the ``oasr-server`` front-end
            does this for you).
        streaming : bool, default ``True``
            ``True`` routes the request through the paged-cache streaming
            path; ``False`` routes it through the batched offline path.
        priority : int, default ``0``
            Lower values are scheduled sooner.  ``0`` is the most urgent class
            and a negative value is clamped to it; ``max_wait_time`` bounds
            every request's wait, whatever its class.
        decoding : DecodingOptions or dict, optional
            Per-request decoding options (n-best, generation cap, sampling,
            prompt).  A plain dict is coerced — the PyO3 dispatcher passes
            one.  ``None`` keeps every engine default.

        Returns
        -------
        str
            The assigned ``request_id``.
        """
        self._raise_if_dead()
        sr = self._resolve_sample_rate(sample_rate)
        req = Request(
            audio,
            request_id=request_id,
            streaming=streaming,
            sample_rate=sr,
            priority=priority,
            decoding=DecodingOptions.coerce(decoding),
        )
        if self._longform is not None and not streaming:
            # Outside the lock: ``long_form``'s splitter reads the whole file,
            # and would otherwise stall a step loop running on another thread.
            # A request the VAD detector has to see is handed to its thread.
            self._validate_mode(streaming)
            self._validate_decoding(req)
            fanned = self._maybe_fan_out_longform(req)
            if fanned is not None:
                return fanned
        if self._overlap_admit:
            self._validate_mode(streaming)
            self._validate_decoding(req)
            # Raise on the caller's thread: a fixed-window violation surfaced
            # from the prep thread would only be logged.
            self._input_processor.check_audio_duration(req.audio)
            self._admission_prep().submit([req])
            return req.request_id
        with self._lock:
            self._validate_mode(streaming)
            self._validate_decoding(req)
            self._executor.admit(req)
        return req.request_id

    def _validate_decoding(self, request: Request) -> None:
        """Refuse per-request options the running decode family cannot act on.

        The batched admission paths have always done this; the single-request
        entry point did not, so the *documented* Python API
        (``transcribe(decoding=...)``) accepted ``task`` / ``language`` /
        ``word_timestamps`` on a family with no such control and silently
        returned a transcript of something else — the one failure mode
        ``DecodeStrategy.validate_options`` exists to make impossible.
        """
        self._output_processor.strategy.validate_options(
            request.decoding, streaming=request.streaming
        )

    def new_audio_buffer(self, num_samples: int) -> Optional[torch.Tensor]:
        """A page-locked float32 host buffer for one request's waveform, or ``None``.

        Offered to whoever decodes the audio — in a served process, the Rust
        front-end after the codec — so that its copy lands somewhere the engine
        can DMA from directly, and ``collate`` no longer has to pack the
        micro-batch into staging first.  Fill all ``num_samples`` elements, then
        submit the **tensor** as the request's ``audio``.

        ``None`` means "use ordinary memory": a CPU engine, or a request past
        ``EngineConfig.max_pinned_audio_seconds``.  That path is the older one
        and still correct, so a caller can treat this as a hint.  See
        :meth:`oasr.engine.input_processor.InputProcessor.new_audio_buffer`.

        Not under the engine lock -- it is asked from whichever thread decodes
        the audio -- but page-locking is CUDA work, so it holds ``cuda_work()``.
        """
        if self._dead_reason is not None or health.dead_reason(self._health_device) is not None:
            # Page-locked memory cannot be freed on a dead device (`health.py`),
            # and this request is about to be refused.
            return None
        with cuda_work():
            return self._input_processor.new_audio_buffer(int(num_samples))

    def set_upstream_waiting(self, num_requests: int) -> None:
        """Requests a serving front-end holds for this engine but has not submitted.

        An HTTP or gRPC request is in the front-end, not here, while its body
        uploads and its audio decodes.  The engine cannot see it, so the
        first request of a burst found an idle engine on its own, and offline
        graph capture took that as a quiet moment.  The serving dispatcher sets
        this before each tick, when it changed.  The offline executor counts it
        as waiting when deciding whether to defer a capture
        (``EngineConfig.offline_graph_defer_when_backlogged``).

        Not under the engine lock: one integer, written by the thread that
        steps the engine and read on it.
        """
        self._executor.upstream_waiting = max(0, int(num_requests))

    def add_requests_batch(self, specs: List[Dict]) -> List[str]:
        """Bulk admission — single Python entry for many requests.

        Each ``spec`` is a dict with keys:

        - ``audio``: ``None`` for a streaming-open admission (no audio yet);
          otherwise the raw waveform (``str`` / ``Tensor`` / ``ndarray``)
          that ``add_request`` would accept.
        - ``request_id``: optional pre-assigned id.
        - ``sample_rate``: int, defaults to the model's rate (the only other
          accepted value; see :meth:`add_request`).
        - ``streaming``: bool, defaults to ``True``.
        - ``priority``: int, defaults to ``0``.
        - ``decoding``: optional :class:`DecodingOptions` or plain dict of
          per-request decoding options.

        Holds ``self._lock`` for the whole batch — one acquire/release pair
        instead of N — and avoids N round-trips across the PyO3 boundary
        when the Rust dispatcher coalesces a tick's worth of admits.
        Returns the assigned request ids in the same order.

        Raises on the first invalid spec (after admitting the valid ones).
        Callers that need per-spec outcomes — the serving dispatcher, where one
        malformed request must not fail its batch-mates — should use
        :meth:`add_requests_batch_checked` instead.
        """
        results = self.add_requests_batch_checked(specs)
        for res in results:
            err = res.get("error")
            if err:
                raise (RuntimeError if res.get("kind") == "internal" else ValueError)(err)
        return [str(res["request_id"]) for res in results]

    def add_requests_batch_checked(self, specs: List[Dict]) -> List[Dict]:
        """:meth:`add_requests_batch` with per-spec outcomes instead of a raise.

        Returns one dict per spec, in order: ``{"request_id": str}`` on success,
        ``{"request_id": str, "error": str}`` when that spec was rejected, plus
        ``"kind": "internal"`` when the engine, not the request, was at fault
        (see ``_REQUEST_ERRORS``). A rejected spec is never admitted and never
        enters the scheduler; every other spec in the batch is admitted
        normally.

        This is the entry point the PyO3 dispatcher uses. Bulk admission
        coalesces up to ``admit_threshold`` envelopes into one call, so a
        batch-wide raise would turn one client's bad ``top_p`` into an error for
        dozens of unrelated requests.
        """
        if self._dead_reason is not None:
            # The engine's own fault, and for every request alike.
            dead = EngineDeadError(self._dead_reason)
            return [
                {
                    "request_id": spec.get("request_id") or "",
                    "error": f"EngineDeadError: {dead}",
                    "kind": "internal",
                }
                for spec in specs
            ]
        if self._overlap_admit:
            return self._admit_batch_overlapped(specs)
        results: List[Dict] = []
        vad_batch: List[Request] = []
        with self._lock:
            for spec in specs:
                results.append(self._admit_one_checked(spec, vad_batch))
        self._submit_vad(vad_batch)
        return results

    def _submit_vad(self, requests: List[Request]) -> None:
        """Send requests to the detector together, so they share one call.

        To its thread, unless the engine is idle: then the admitting thread
        has nothing else to step, and the hand-off would only add latency (the
        serving dispatcher polls an engine with nothing to step every 2 ms, so
        a lone request waited for the poll after its detector finished).
        Either way the next step fans them out.
        """
        if not requests:
            return
        worker = cast(AdmissionPrep, self._vad_worker)
        with self._lock:
            idle = (
                not self._executor.num_running()
                and not self._executor.num_waiting()
                and not self._num_admit_inflight()
            )
        if idle:
            worker.prepare_inline(requests)
        else:
            worker.submit(requests)

    def _admit_one_checked(self, spec: Dict, vad_batch: Optional[List[Request]] = None) -> Dict:
        """Build + admit one spec, converting any rejection into a result dict.

        Caller holds ``self._lock``.  ``request_id`` is echoed even on failure so
        the caller can attribute the error without guessing.  A request the
        detector has to see is appended to ``vad_batch`` for the caller to submit.
        """
        rid = spec.get("request_id")
        try:
            streaming = bool(spec.get("streaming", True))
            req = Request(
                audio=spec.get("audio"),
                request_id=rid,
                streaming=streaming,
                sample_rate=self._resolve_sample_rate(spec.get("sample_rate")),
                priority=int(spec.get("priority", 0)),
                decoding=DecodingOptions.coerce(spec.get("decoding")),
            )
            self._validate_mode(streaming)
            self._validate_decoding(req)
            fanned = self._maybe_fan_out_longform(req, vad_batch)
            if fanned is None:
                self._executor.admit(req)
        except Exception as exc:
            return self._admission_failed(rid, exc)
        return {"request_id": req.request_id}

    # ------------------------------------------------------------------
    # Admission-prep overlap (offline)
    # ------------------------------------------------------------------

    def _admit_batch_overlapped(self, specs: List[Dict]) -> List[Dict]:
        """Overlap fast-path for :meth:`add_requests_batch_checked` (offline only).

        Builds the (cheap) :class:`Request` objects on the caller's thread,
        returns their ids immediately, and hands the requests to the prep
        thread.  The ``prepare_offline`` (waveform normalise + frame stamp)
        then runs off the step thread; ``step()`` admits prepared
        requests to the scheduler.  Each is held by :class:`AdmissionPrep` before it
        is queued, so :attr:`num_waiting` reflects work the scheduler can't see
        yet (otherwise the dispatcher could idle-wait past pending admits).

        Per-spec rejections are reported like the non-overlap path: an invalid
        spec is never queued for prep.
        """
        reqs: List[Request] = []
        vad_batch: List[Request] = []
        results: List[Dict] = []
        for spec in specs:
            rid = spec.get("request_id")
            try:
                req = Request(
                    audio=spec.get("audio"),
                    request_id=rid,
                    streaming=bool(spec.get("streaming", True)),
                    sample_rate=self._resolve_sample_rate(spec.get("sample_rate")),
                    priority=int(spec.get("priority", 0)),
                    decoding=DecodingOptions.coerce(spec.get("decoding")),
                )
                self._validate_mode(req.streaming)  # reads immutable executor.streaming
                self._validate_decoding(req)
                # Queues its windows for prep itself.
                fanned = self._maybe_fan_out_longform(req, vad_batch)
                if fanned is None:
                    # Raise here, not on the prep thread, where it would only be logged.
                    self._input_processor.check_audio_duration(req.audio)
            except Exception as exc:
                results.append(self._admission_failed(rid, exc))
                continue
            if fanned is None:
                reqs.append(req)
            results.append({"request_id": req.request_id})
        if reqs:
            self._admission_prep().submit(reqs)
        self._submit_vad(vad_batch)
        return results

    def _drain_prepared(self) -> List[RequestOutput]:
        """Admit every request the prep thread has finished with.

        Returns an error output for each one whose prep raised.  The caller
        holds the engine lock (this runs at the head of :meth:`step`), so an
        abort cannot fall between a request's release and its admission.
        Admitted through the executor, not straight into the scheduler, so its
        audio is counted.
        """
        executor = cast(OfflineExecutor, self._executor)
        rejected: List[RequestOutput] = []
        for req, exc in self._admission_prep().drain():
            if exc is None:
                executor.admit_prepared(req)
            else:
                rejected.append(executor.reject_prep(req, exc))
        return rejected

    def _admission_prep(self) -> AdmissionPrep:
        prep = self._prep
        if prep is None:  # pragma: no cover - _overlap_admit is set with it
            raise RuntimeError("overlap_admit is off; there is no admission prep")
        return prep

    @property
    def _admits_off_thread(self) -> bool:
        """Whether accepted requests can be held by a thread the executor cannot see."""
        return self._prep is not None or self._vad_worker is not None

    def _num_admit_inflight(self) -> int:
        """Requests accepted and still held by the prep or VAD thread."""
        n = 0
        for held in (self._prep, self._vad_worker):
            if held is not None:
                n += held.in_flight
        return n

    def _abort_admitted(self, request_id: str) -> None:
        """Abort one executor-level request, wherever admission has got to.

        Under ``overlap_admit`` it may still be held for prep, and under offline
        ``vad.mode="segment"`` by the detector's thread, neither of which the
        executor can see.  The executor is asked as well, since an id can be
        reused.
        """
        for held in (self._vad_worker, self._prep):
            if held is not None:
                held.withdraw(request_id)
        self._executor.abort(request_id)

    def shutdown(self) -> None:
        """Release engine-held resources (best-effort, idempotent).

        Stops the admission-prep thread, drains the executor, and releases the
        input processor's staging buffers and every CUDA-graph pool: incremental
        AR strategies park requests with live decoder-KV buffers in the
        executor's pending pool, the staging buffers hold pinned host memory (a
        process-global resource), and a capture's private VRAM pool is returned
        only by ``CUDAGraph.reset()`` — ``empty_cache()`` cannot reclaim it, and
        the garbage collector never will.  Measured: 3.24 GiB stranded per
        offline Nemotron engine before this released the pools.

        Releases nothing once the device has died: a page-locked buffer freed
        on a dead CUDA context ends the process inside PyTorch
        (``oasr/engine/health.py``).  The serving front-end exits without
        teardown in that state; a program embedding the engine should leave
        through ``os._exit`` for the same reason.
        """
        if self._dead_reason is not None or health.dead_reason(self._health_device) is not None:
            logger.warning("the engine's device is dead; shutdown releases nothing")
            return
        # The threads first, outside the guard: they may be waiting for it.
        for held in (self._vad_worker, self._prep):
            if held is not None:
                held.stop()
        # Freeing pools and resetting graphs is CUDA work another engine's
        # capture must not see.
        with cuda_work():
            self._release_resources()
        if getattr(self, "_gc_frozen", False):
            self._gc_frozen = False
            gc_freeze.release()

    def _release_resources(self) -> None:
        try:
            self._executor.shutdown()
        except Exception:  # pragma: no cover - defensive; shutdown must not raise
            logger.exception("executor shutdown failed")
        try:
            self._input_processor.release_staging()
        except Exception:  # pragma: no cover - defensive
            logger.exception("staging release failed")
        try:
            self._model_runner.release_graphs()
        except Exception:  # pragma: no cover - defensive
            logger.exception("graph pool release failed")
        try:
            self._output_processor.strategy.shutdown()
        except Exception:  # pragma: no cover - defensive
            logger.exception("decode strategy shutdown failed")

    def _recover_capture_state(self) -> None:
        """Best-effort undo of an aborted capture; never raises."""
        try:
            self._model_runner.recover_capture_state()
        except Exception:  # pragma: no cover - defensive
            logger.debug("capture-state recovery failed", exc_info=True)

    # ------------------------------------------------------------------
    # Kernel-selection tuning (oasr.tune)
    # ------------------------------------------------------------------

    def _tuning_census(self, config: EngineConfig):
        """The census ``TuningConfig`` names, or an offline one probed on this engine."""
        from oasr.tune import census as census_mod

        tc = config.tuning
        if tc.census:
            return census_mod.ShapeSet.load(tc.census)
        if config.service_mode != "offline":
            return None
        return census_mod.census(self, config, census_mod.TrafficModel())

    def _apply_tuning(self, config: EngineConfig) -> None:
        tc = config.tuning
        if self._device.type != "cuda" or (tc.mode != "prewarm" and not tc.strict):
            return
        ss = self._tuning_census(config)
        if ss is None:
            logger.warning(
                "tuning.mode=%r needs tuning.census for a %s engine; skipping",
                tc.mode,
                config.service_mode,
            )
            return
        import time

        import oasr.jit.gemm as jg
        import oasr.jit.scaled_mm as jsm
        from oasr.jit.core import _get_target_sm

        sm = _get_target_sm()

        def covered(p) -> bool:
            # The census records a quantized layer's 8-bit GEMM as its own family.
            if p.op in jsm.SCALED_MM_OPS:
                return jsm.covering_tier(p.op, p.M, p.N, p.K, sm) is not None
            return jg.covering_tier(p.op, p.M, p.N, p.K, p.dtype, sm) is not None

        def uncovered(points):
            return [p for p in points if p.must and not covered(p)]

        missing = uncovered(ss.points)
        if tc.mode == "prewarm" and missing:
            from oasr.tune import database
            from oasr.tune.build import BuildOptions, build_gemm
            from oasr.tune.build_scaled_mm import build_scaled_mm
            from oasr.tune.census import ShapeSet, kernel_family

            deadline = time.monotonic() + float(tc.budget_s)
            built = False
            builders = (
                ("gemm", build_gemm),
                ("scaled_mm", build_scaled_mm),
                ("scaled_mm_fp8", functools.partial(build_scaled_mm, fmt="fp8")),
            )
            for family, build in builders:
                sigs = {p.sig for p in missing if kernel_family(p.op) == family}
                if not sigs:
                    continue
                path = database.user_path(sm, family)
                if path is None:
                    logger.warning("tuning.mode='prewarm' but the user tier is disabled; skipping")
                    break
                todo = ShapeSet(
                    [p for p in ss.points if p.sig in sigs],
                    ss.working_set_bytes,
                    dict(ss.provenance),
                )
                base = database.load_file(path, family, sm) if path.is_file() else None
                since = None if base is None else base.to_json()
                budget = max(0.0, deadline - time.monotonic())  # one budget for every family
                logger.info(
                    "tuning %d uncovered %s signature(s) within %.0f s before capture",
                    len(sigs),
                    family,
                    budget,
                )
                tf = build(todo, sm=sm, base=base, opts=BuildOptions(budget_s=budget))
                # Another engine worker may be prewarming the same file.
                database.save_merged(tf, path, since=since)
                built = True
            if built:
                database.reload()
                missing = uncovered(ss.points)
        note = self._quantized_tuning_note()
        if note is not None:
            logger.info("tuning: %s", note)
        if tc.strict and missing:
            shown = ", ".join(f"{p.op}(N={p.N},K={p.K},M={p.M})" for p in missing[:8])
            raise RuntimeError(
                f"tuning.strict: {len(missing)} must-tune shape(s) have no tuning entry on "
                f"sm{sm}: {shown}{' ...' if len(missing) > 8 else ''}. Run `oasr tune build`."
            )

    def reload_tuning(self) -> int:
        """Start a new tuning epoch: re-read the tuning DB and drop every captured graph.

        The only point at which a kernel selection can change inside a running
        engine.  Captured graphs (offline encoder, streaming encoder, decode
        steps) replay what they captured, so they are released and re-capture
        lazily under the new selections.  Returns the new epoch number.
        """
        from oasr.tune import database

        with self._lock:
            epoch = database.reload()
            if getattr(self._model, "quantization_spec", None) is not None:
                from oasr.quantization.apply import bind_quantization

                bind_quantization(self._model)
            self._model_runner.release_graphs()
            release = getattr(self._output_processor.strategy, "release_graphs", None)
            if callable(release):
                release()
        return epoch

    @staticmethod
    def _log_quantization(model) -> None:
        if getattr(model, "quantization_spec", None) is None:
            return
        from oasr.quantization.apply import format_quant_report, validate_runtime

        logger.info("%s", format_quant_report(validate_runtime(model)))

    def quantization_info(self) -> Optional[Dict[str, Any]]:
        """A JSON-safe summary of the served quantization, or ``None`` (none at all).

        The model's quantized layers (``schemes``, ``layers``, ``lanes``) and, when
        the decoder's KV cache is stored 8-bit, its format (``kv_cache``) -- an
        fp8 cache over full-precision weights is still a different configuration.
        """
        from oasr.quantization.apply import describe_quantization

        info = describe_quantization(self._model)
        kv_cache = getattr(self._config.quantization, "kv_cache", None)
        if kv_cache is not None:
            info = dict(info or {"schemes": [], "layers": 0, "lanes": []})
            info["kv_cache"] = kv_cache
        return info

    @property
    def quantization(self) -> Optional[str]:
        """The served weight quantization scheme(s), comma-joined, or ``None``.

        What ``/v1/models`` reports; read off the model, because a checkpoint
        written by ``oasr quantize`` is quantized without any engine flag.
        """
        info = self.quantization_info()
        return ",".join(info["schemes"]) if info and info["schemes"] else None

    def tuning_report(self) -> str:
        """Which tuning tier served this process's kernel selections, and what missed.

        The tier counts are process-wide, so a full-precision model's report
        leaves the 8-bit ``scaled_mm`` / ``scaled_mm_fp8`` families out (another
        engine in the process may have resolved some); a quantized model's adds
        one line on how its quantized layers pick their tile
        (:meth:`_quantized_tuning_note`).
        """
        import oasr.jit.scaled_mm as jsm
        from oasr.jit.gemm import rule_miss_report
        from oasr.tune.database import KERNEL_FAMILIES, tuning_report

        note = self._quantized_tuning_note()
        quant_families = set(jsm.TUNING_FAMILY.values())
        families = (
            None if note is not None else [f for f in KERNEL_FAMILIES if f not in quant_families]
        )
        report = tuning_report(families) + "\n" + rule_miss_report()
        return report if note is None else report + "\n" + note

    def _quantized_tuning_note(self) -> Optional[str]:
        """How the quantized layers' 8-bit GEMMs pick their tile, as one line (``None``: fp model).

        Per layer, the tuning tier with an entry for its scaled_mm signature (the
        format's fp-output op or, for a layer that quantizes its output for the
        next GEMM, its quantizing op; N, K) -- which the census records and ``oasr
        tune build`` measures -- else the shape heuristic.  A layer not on a
        CUTLASS lane (the torch reference, ``torch._int_mm``, ``torch._scaled_mm``)
        has no tile to pick and is counted apart.
        """
        from collections import Counter

        from oasr.quantization import quantized_layers

        layers = quantized_layers(self._model)
        if not layers:
            return None
        import oasr.jit.scaled_mm as jsm

        by_tier: Counter = Counter()
        sigs = set()
        other = convs = 0
        for layer in layers.values():
            if layer.quant_kind in ("conv1d", "conv2d"):
                convs += 1  # the int8 convolution: no tuning family, the shape heuristic
                continue
            method = layer.quant_method
            lane = getattr(method, "lane", None)
            if lane is None or getattr(lane, "backend", None) != "cutlass":
                other += 1
                continue
            ops = jsm.FORMAT_OPS[getattr(method, "fmt", None) or "int8"]
            op = ops[1] if getattr(method, "emit", None) is not None else ops[0]
            n, k = int(layer.out_features), int(layer.in_features)
            sigs.add((op, n, k))
            by_tier[jsm.signature_tier(op, n, k) or "heuristic"] += 1
        tiers = ", ".join(f"{t}={by_tier[t]}" for t in ("user", "system") if by_tier.get(t))
        line = (
            f"scaled_mm: {len(layers)} quantized layer(s) over {len(sigs)} signature(s): "
            f"{by_tier['user'] + by_tier['system']} with a tuning entry"
            + (f" ({tiers})" if tiers else "")
            + f", {by_tier['heuristic']} on the shape heuristic"
        )
        if other:
            line += f", {other} not on a CUTLASS scaled_mm lane"
        if convs:
            line += f"; {convs} int8 convolution(s) on the shape heuristic"
        return line

    def export_tuning_misses(self, path: str) -> int:
        """Write this process's untuned GEMM shapes as census points for ``oasr tune build``."""
        import json

        from oasr.tune.telemetry import export_misses

        data = export_misses()
        with open(path, "w") as f:
            json.dump(data, f, indent=1)
        return len(data["points"])

    def _prewarm_offline(self) -> None:
        """Run one dummy offline batch per preferred size to absorb one-time
        cuBLAS/cuDNN/CTC initialisation at startup rather than on the first
        request.  Uses silent waveforms so it exercises the real
        fbank → encoder → CTC-decode path at representative shapes.

        Under ``offline_graph_capture="startup"`` the offline graph plan is
        captured first, so the dummy batches replay it like any request would:
        the padded forward's ``(B, T)`` plan, or a packing engine's token
        buckets (:class:`~oasr.engine.packed_graph.PackedOfflineGraphs`)."""
        sizes = self._config.preferred_batch_size or [int(self._config.max_batch_size)]
        sr = int(self._config.feature_config.sample_rate)
        n = sr * 6  # ~6 s of audio — representative frame count

        def _silent_batch(b: int) -> Tuple[torch.Tensor, torch.Tensor]:
            # collate reads ``request.audio`` directly (the canonical waveform
            # ``prepare_offline`` would have produced), so seed it.
            reqs = [
                Request(audio=torch.zeros(n, dtype=torch.float32), streaming=False, sample_rate=sr)
                for _ in range(b)
            ]
            return self._input_processor.collate(reqs)

        strategy = self._output_processor.strategy
        consumes = strategy.consumes
        packs = self._model_runner.packs_offline
        if self._config.offline_graph_capture == "startup":
            feats, _ = _silent_batch(1)
            # Explicit frame buckets are the plan as given; the ladder stops
            # at ``offline_graph_prewarm_seconds`` of audio.  ``feats`` is
            # 6 s, so its frame count gives the frames per second.  A packing
            # engine's plan is its token ladder, whatever the horizon.
            horizon = None
            if not self._config.offline_graph_frame_buckets and not packs:
                fps = float(feats.size(1)) / 6.0
                horizon = int(fps * float(self._config.offline_graph_prewarm_seconds)) + 1
            self._capture_offline_plan(None, horizon, feats, consumes)
        for b in sorted({int(s) for s in sizes if int(s) >= 1}):
            feats, lengths = _silent_batch(b)
            # Mirror OfflineExecutor._run_stage's consumes routing so the
            # prewarm exercises (and initialises) the same path production
            # requests take.
            if packs:
                feats, lengths = self._fit_packed_budget(feats, lengths)
                run = self._model_runner
                packed = (
                    run.encode_offline_packed
                    if consumes == "hidden"
                    else run.forward_offline_packed
                )
                enc_out, out_len = packed(feats, lengths, [int(t) for t in lengths.tolist()])
            elif consumes == "hidden":
                enc_out, out_len = self._model_runner.encode_offline(feats, lengths)
            elif consumes == "both":
                hidden, out_len = self._model_runner.encode_offline(feats, lengths)
                enc_out = EncodeOutput(
                    hidden=hidden, log_probs=self._model_runner.apply_head(hidden)
                )
            else:
                enc_out, out_len = self._model_runner.forward_offline(feats, lengths)
            # Incremental strategies have no one-shot decode; the encoder
            # forward above is the expensive warmup either way.
            if not strategy.incremental:
                self._output_processor.decode_offline(enc_out, out_len)
        prewarm = self._config.offline_graph_prewarm_batches
        if prewarm:
            # ``feats`` is the 6 s batch above: its frame count gives the
            # frames per second.
            fps = float(feats.size(1)) / 6.0
            self._capture_offline_plan(
                prewarm,
                int(fps * float(self._config.offline_graph_prewarm_seconds)) + 1,
                feats,
                consumes,
            )
        torch.cuda.synchronize()

    def _check_packing(self, model: Any, strategy_cls: Any, decode_method: str) -> None:
        """Refuse or report an ``enable_sequence_packing`` this engine cannot serve.

        A family that decodes the head's log-probs is refused: packing is the only
        reason to set the flag there.  One that decodes the hidden states runs the
        padded forward instead, with a warning naming what packing lacks -- on
        Nemotron it depends on the GPU, and one configuration may serve several.
        """
        encoder = getattr(model, "encoder", None)
        consumes = strategy_cls.consumes
        conditioned = tuple(getattr(model, "encoder_options", ()) or ())
        name = f"{type(model).__name__}'s encoder ({type(encoder).__name__})"
        if consumes == "log_probs":
            # Refused here rather than by the first request's forward.
            if not getattr(encoder, "supports_packing", False):
                raise ValueError(
                    f"enable_sequence_packing cannot serve {type(model).__name__}: its "
                    f"encoder ({type(encoder).__name__}) declares no packed forward "
                    "for this configuration"
                )
            if conditioned:
                # That forward takes no per-row conditioning, so it would decode
                # every row under the model's default.
                raise ValueError(
                    f"enable_sequence_packing cannot serve {type(model).__name__}: it "
                    f"conditions its encoder per request on {list(conditioned)}"
                )
            return
        if packs_offline(self._config, encoder, consumes, strategy_cls.incremental):
            if conditioned and not getattr(model, "packs_conditioning", False):
                raise ValueError(
                    f"enable_sequence_packing cannot serve {type(model).__name__}: it "
                    f"conditions its encoder per request on {list(conditioned)}, which its "
                    "packed forward does not take"
                )
            return
        if consumes == "both" or strategy_cls.incremental:
            why = f"decode_method={decode_method!r} takes the padded encode"
        else:
            why = f"{name} declares no packed forward for this configuration and device"
        logger.warning("enable_sequence_packing is ignored: %s", why)

    def _fit_packed_budget(
        self, feats: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """A silent batch cut to what one packed micro-batch holds.

        The partitioner splits a batch past ``max_packed_frames`` tokens, and
        the warm-up is there to run the decode at the batch's full width, so the
        rows are shortened rather than dropped: 64 rows of 6 s are ~9,500
        tokens, past the default 8192.  Only a budget under one token a row
        drops rows instead.
        """
        budget = int(self._config.max_packed_frames)
        encoder = self._model.encoder
        rows = int(feats.size(0))

        def tokens(frames: int, n: int) -> int:
            return int(encoder.packed_extent([frames] * n, frames).num_tokens)

        if tokens(int(feats.size(1)), rows) <= budget:
            return feats, lengths
        if budget < rows:
            rows = max(1, budget)
            feats, lengths = feats[:rows], lengths[:rows]
        # Encoder frames are about proportional to input frames: one scaled
        # guess, then a frame at a time to the longest rows that fit, past the
        # stem's rounding either way.
        width = int(feats.size(1))
        frames = max(1, width * budget // max(1, tokens(width, rows)))
        while frames < width and tokens(frames + 1, rows) <= budget:
            frames += 1
        while frames > 1 and tokens(frames, rows) > budget:
            frames -= 1
        return feats[:, :frames].contiguous(), lengths.clamp(max=frames)

    def _capture_offline_plan(
        self,
        batch_sizes: Optional[Sequence[int]],
        max_frames: Optional[int],
        feats: torch.Tensor,
        consumes: str,
    ) -> int:
        """Capture offline graph shapes now; ``None`` widths / frames mean the whole plan.

        ``feats`` is a collated batch: its last axis and dtype are the ones a
        request's features will have.  An AR decoder's KV budget is a ceiling
        on memory it allocates later, so the captures leave it free.
        """
        keep_free = 0
        if self._output_processor.strategy.incremental and self._config.decode_kv_budget_gib:
            keep_free = int(float(self._config.decode_kv_budget_gib) * 1024**3)
        return self._model_runner.prewarm_offline_graphs(
            batch_sizes,
            max_frames=max_frames,
            feat_dim=int(feats.size(-1)),
            dtype=feats.dtype,
            encoder_only=consumes in ("hidden", "both"),
            keep_free_bytes=keep_free,
        )

    def add_streaming_request(
        self,
        request_id: Optional[str] = None,
        sample_rate: Optional[int] = None,
        priority: int = 0,
        decoding: Optional[Union[DecodingOptions, Dict]] = None,
    ) -> str:
        """Open a chunk-by-chunk streaming request.

        Registers an empty streaming request with no audio attached.  Push
        audio into the engine via :meth:`feed_chunk` (one chunk per call).
        The engine starts processing chunks in the next :meth:`step` after
        the request is admitted by the scheduler — feeding chunks before
        admission just queues them on the request's audio deque.

        Parameters
        ----------
        request_id : str, optional
            Unique identifier.  Auto-generated (UUID4 hex) if omitted.
        sample_rate : int, optional
            Sample rate of the audio that will be fed via :meth:`feed_chunk`.
            Defaults to the model's own rate, and must equal it — the engine
            does not resample, and rejecting here (at open) beats discovering
            it after the client has been told the stream is live.
        priority : int, default ``0``
            Lower values are admitted sooner; see :meth:`add_request`.
        decoding : DecodingOptions or dict, optional
            Per-request decoding options; see :meth:`add_request`.

        Returns
        -------
        str
            The assigned ``request_id`` — pass it to :meth:`feed_chunk`.
        """
        self._raise_if_dead()
        req = Request(
            audio=None,
            request_id=request_id,
            streaming=True,
            sample_rate=self._resolve_sample_rate(sample_rate),
            priority=priority,
            decoding=DecodingOptions.coerce(decoding),
        )
        with self._lock:
            self._validate_mode(True)
            # Same check the batched and single-shot paths already make.  Without
            # it the *documented* way to open a stream accepted per-request
            # options the running family cannot act on and answered with a
            # transcript of something else — and the refusal has to land here,
            # at open, rather than after the client has been told the stream is
            # live and has started sending audio.
            self._validate_decoding(req)
            self._executor.admit(req)
        return req.request_id

    def feed_chunk(
        self,
        request_id: str,
        chunk: Union[torch.Tensor, "np.ndarray"],
        is_last: bool = False,
    ) -> None:
        """Push one audio chunk into a streaming request.

        Parameters
        ----------
        request_id : str
            Id returned from :meth:`add_streaming_request`.
        chunk : Tensor or ndarray
            1-D audio samples for this chunk.  Convert to CPU float32 happens
            automatically; passing CPU tensors that are already in the right
            shape is fastest.
        is_last : bool, default ``False``
            Set ``True`` on the last chunk to flush the trailing partial
            frame and trigger finalisation as soon as the encoder drains.

        Notes
        -----
        Tolerates feeding chunks before admission (they queue on the
        request's audio deque) and after admission (they're consumed by the
        next :meth:`step`).  Raises if the request id is unknown or has
        already been finalised.

        A stream that ends at a speech endpoint ends at a place in its audio,
        and a chunk fed past that place, while the encoder is still on its way
        there, is ignored.  The final output's ``audio_read`` says where it was.
        """
        self._raise_if_dead()
        with self._lock:
            # ``OfflineExecutor.feed_chunk`` raises ``NotImplementedError``,
            # so this also serves as the mode check on offline engines.
            self._executor.feed_chunk(request_id, chunk, is_last=is_last)

    def _admission_failed(self, request_id: Optional[str], exc: BaseException) -> Dict:
        """The result row for an admission that raised.

        A failure that is the engine's rather than the request's may be the
        device's: the next step probes it even if that step fails nothing.
        """
        row = _admission_rejection(request_id, exc)
        if row.get("kind") == "internal":
            self._device_suspect = True
        return row

    def abort_request(self, request_id: str) -> None:
        """Remove a request from the engine, freeing cache if allocated.

        A long-form parent id is not known to the executor — the windows are —
        so aborting one has to abort every window it fanned out to, or the
        cancelled file keeps decoding and its outputs pile up in the tracker.
        Under ``overlap_admit`` a request may not have reached the executor
        yet, so it is withdrawn from admission prep as well; otherwise the next
        step would admit it and decode it anyway.
        """
        if self._dead_reason is not None or health.dead_reason(self._health_device) is not None:
            # Nothing is decoding, and nothing may be released: freeing a
            # request's page-locked audio on a dead device ends the process
            # before its clients have been answered (`health.py`).
            return
        with self._lock:
            if self._longform is not None:
                children = self._longform.abandon(request_id)
                if children:
                    for cid in children:
                        self._abort_admitted(cid)
                    return
            self._abort_admitted(request_id)

    @staticmethod
    def _resolve_service_mode(config: EngineConfig, model: Any) -> str:
        """What ``service_mode="auto"`` means for this checkpoint and decode family.

        Streaming where it is possible, because a streaming engine is what the
        realtime surfaces need; offline for an encoder with no chunk forward and
        for a decode family that reads the whole utterance (attention rescoring,
        AED, the speech-LLM).  These are the same three conditions the explicit
        ``"streaming"`` mode is refused for just below.
        """
        if model.streaming_kind == "none":
            mode, why = "offline", "the encoder has no chunk forward"
        else:
            mode, why = "streaming", "the encoder and the decode family can stream"
            decode_method = config.decode_method or model.default_decode_type
            if decode_method in model.capabilities:
                strategy_cls = get_decode_strategy_class(decode_method, config)
                if strategy_cls.consumes == "both" or strategy_cls.incremental:
                    mode = "offline"
                    why = f"decode_method={decode_method!r} reads the whole utterance"
        logger.info("service_mode='auto' resolved to %r: %s", mode, why)
        return mode

    @staticmethod
    def _raise_if_kernel_build_failed(exc: BaseException) -> None:
        """Re-raise a warm-up failure that was a kernel module failing to build.

        The warm-ups tolerate their failures because most cost only time: a
        capture that ran out of memory, a shape that will be met on a request
        anyway.  A module that did not build is different.  Nothing rebuilds it,
        so every request that needs it fails, from an engine that constructed
        with one warning saying the first request would be slow.
        """
        from oasr.jit.core import build_failure_behind
        from oasr.jit.errors import JitBuildError

        culprit = build_failure_behind(exc)
        if culprit is None:
            return
        raise JitBuildError(
            "a CUDA kernel this model needs failed to build, so the engine cannot serve it "
            f"({culprit}). Check the CUDA toolkit (nvcc on PATH or under CUDA_HOME), the host "
            "C++ compiler, ninja and the CUTLASS headers (`git submodule update --init` in a "
            f"checkout). The build ended:\n{exc}"
        ) from exc

    # ------------------------------------------------------------------
    # Internal — checkpoint-derived specs (features + tokenizer)
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_checkpoint_specs(config: EngineConfig, loaded: PretrainedModel):
        """Fill engine defaults from the converter-emitted checkpoint specs.

        Explicit ``EngineConfig`` values always win, but a spec-vs-override
        mismatch logs loudly.  Returns the :class:`oasr.tokenizers.Tokenizer`
        to inject into the :class:`OutputProcessor` (``None`` → the
        ``unit_table`` path, explicit or sniffed).
        """
        spec = loaded.feature_spec
        if spec is not None:
            if getattr(config, "_feature_config_explicit", False):
                diffs = spec.mismatches(config.feature_config)
                if diffs:
                    logger.warning(
                        "Explicit feature_config disagrees with the checkpoint's "
                        "FeatureSpec (%s); the explicit config wins, but this "
                        "usually degrades accuracy",
                        "; ".join(diffs),
                    )
            else:
                config.feature_config = spec.to_feature_config()
            # The waveform scale the checkpoint was trained on travels with
            # the spec too.  An explicit non-default engine value wins with a warning.
            if getattr(config, "_audio_scale_explicit", False):
                if float(config.audio_scale) != float(spec.audio_scale):
                    logger.warning(
                        "Explicit audio_scale %.1f differs from the checkpoint's "
                        "FeatureSpec (%.1f); the explicit value wins, but this "
                        "usually breaks recognition",
                        config.audio_scale,
                        spec.audio_scale,
                    )
            else:
                config.audio_scale = float(spec.audio_scale)

        tok_spec = loaded.tokenizer_spec
        if config.sentencepiece_model is not None:
            named = ASREngine._named_sentencepiece(config, tok_spec)
            if named is not None:
                return named
        if tok_spec is None:
            return None
        if getattr(config, "_unit_table_explicit", False):
            spec_table = tok_spec.files.get("table")
            if (
                config.unit_table is not None
                and spec_table is not None
                and Path(config.unit_table).resolve() != Path(spec_table).resolve()
            ):
                logger.warning(
                    "Explicit unit_table %s differs from the checkpoint's tokenizer "
                    "spec (%s); the explicit table wins",
                    config.unit_table,
                    spec_table,
                )
            return None
        from oasr.tokenizers import build_tokenizer

        try:
            return build_tokenizer(tok_spec)
        except Exception as exc:
            # The checkpoint says how its ids become text.  Carrying on without
            # that tokenizer is not a degraded mode anybody could want: nothing
            # fails, the server reports ready, and every transcript is the ids
            # themselves ("12 7 301").  A missing optional package (the kinds
            # beyond `symbol_table` need the `tokenizers` extra) or a snapshot
            # without its tokenizer file is a deployment error, so stop here,
            # where the message can still name the fix.
            raise RuntimeError(
                f"cannot build the checkpoint's {tok_spec.kind!r} tokenizer: {exc}"
            ) from exc

    @staticmethod
    def _named_sentencepiece(
        config: EngineConfig, spec: Optional[TokenizerSpec]
    ) -> Optional[SentencePieceTokenizer]:
        """The tokenizer ``config.sentencepiece_model`` names, or ``None`` if it cannot decode.

        A SentencePiece model decodes its own piece ids.  Where the checkpoint
        says that its ids are others, its tokenizer stays: a unit table numbered
        apart from the model, as WeNet's ``units.txt`` is, or a vocabulary of
        another kind, as Whisper's.  The model would turn such ids into real
        words that nobody said.
        """
        path = config.sentencepiece_model
        assert path is not None
        options = {} if spec is None else spec.options
        try:
            tokenizer = SentencePieceTokenizer.from_spec(
                TokenizerSpec(kind="sentencepiece", files={"model": path}, options=options)
            )
        except Exception as exc:
            raise RuntimeError(f"cannot load sentencepiece_model {path}: {exc}") from exc

        # What decodes when no model is named: a table that was named, the spec,
        # or a table that was found in the checkpoint's directory.
        table_named = getattr(config, "_unit_table_explicit", False)
        table = config.unit_table if spec is None or table_named else spec.files.get("table")
        units = {} if table is None else load_symbol_table(table)
        difference = tokenizer.first_difference(units)
        replaced: List[str] = []
        unfit = None
        if spec is None and not table_named and not any("▁" in unit for unit in units.values()):
            # None was found, or a ``words.txt`` that lists the words of a lexicon.
            replaced = [] if table is None else [table]
        elif difference is not None:
            i, there, here = difference
            unfit = (
                f"{table}, which says what the checkpoint's ids are, numbers the pieces "
                f"differently (id {i} is {there!r} there and {here!r} in the model)"
            )
        elif table is None and spec is not None:
            if spec.kind == "sentencepiece":
                replaced = list(spec.files.values())
            else:
                unfit = f"the checkpoint's tokenizer is of another kind ({spec.kind})"

        if unfit is not None:
            logger.warning("sentencepiece_model %s is not used: %s", path, unfit)
            return None
        if replaced and Path(path).resolve() not in {Path(f).resolve() for f in replaced}:
            logger.warning(
                "Explicit sentencepiece_model %s differs from the checkpoint's tokenizer "
                "(%s); the explicit model wins",
                path,
                ", ".join(replaced),
            )
        return tokenizer

    # ------------------------------------------------------------------
    # Internal — executor construction and mode validation
    # ------------------------------------------------------------------

    def _build_executor(self, config: EngineConfig) -> Executor:
        """Construct the single executor matching ``config.service_mode``."""
        if config.service_mode == "streaming":
            return StreamingExecutor(
                scheduler=self._scheduler,
                input_processor=self._input_processor,
                model_runner=self._model_runner,
                output_processor=self._output_processor,
                config=config,
                device=self._device,
                metrics=self._metrics,
                vad_stage=self._vad_stage,
            )
        # Offline: the scheduler partitions each batch into micro-batches
        # (length-bucketed, padded-frame-capped, or sequence-packed — all
        # driven by ``EngineConfig``).  The executor only needs ``enable_packing``
        # to pick the forward variant; it stays consistent with the scheduler's
        # partitioner because both read the same config flag.
        return OfflineExecutor(
            scheduler=self._scheduler,
            input_processor=self._input_processor,
            model_runner=self._model_runner,
            output_processor=self._output_processor,
            device=self._device,
            enable_packing=config.enable_sequence_packing,
            decode_steps_per_tick=config.decode_steps_per_tick,
            max_decode_slots=(
                config.max_decode_slots
                if config.max_decode_slots is not None
                else config.max_batch_size
            ),
            decode_kv_budget_gib=config.decode_kv_budget_gib,
            max_tick_ms=config.max_tick_ms,
            decode_admit_window_ms=config.decode_admit_window_ms,
            max_batch_size=config.max_batch_size,
            collate_prefetch=config.offline_collate_prefetch,
            decode_overlap=getattr(config, "offline_decode_overlap", True),
            defer_captures_when_backlogged=config.offline_graph_defer_when_backlogged,
            metrics=self._metrics,
        )

    def _validate_mode(self, streaming: bool) -> None:
        """Raise ``ValueError`` when the per-request ``streaming`` flag
        doesn't match ``config.service_mode``.

        Routing a mismatched request would silently land it in the wrong
        executor (offline ``admit`` on a streaming engine would just
        never run; streaming ``admit`` on an offline engine would
        produce empty outputs).  Surface the error eagerly so the caller
        can re-deploy with the right ``service_mode``.
        """
        if streaming != self._executor.streaming:
            raise ValueError(
                f"Request streaming={streaming} does not match configured "
                f"service_mode={self._config.service_mode!r}.  The engine "
                "accepts only one mode per lifecycle; restart with the "
                "matching service_mode."
            )

    # ------------------------------------------------------------------
    # Step loop
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Device health
    # ------------------------------------------------------------------

    @property
    def dead_reason(self) -> Optional[str]:
        """Why the engine can never serve again, or ``None`` while it can.

        Set when the device stopped running kernels (a device-side assert, an
        illegal address, a lost GPU).  Read by the serving dispatcher after a
        failed step: a dead engine is taken out of routing at once and the
        server exits, rather than answering every request with an error.  A
        device is the process's, so a death another engine worker found counts.
        """
        return self._dead_reason or health.dead_reason(self._health_device)

    @property
    def last_step_failed_everything(self) -> bool:
        """Whether the last step failed every request it finished, for an engine reason.

        The device answered its probe (or this would be :attr:`dead_reason`),
        so one such step proves nothing; the serving dispatcher counts a run of
        them, as it counts steps that raise, and stops advertising readiness.
        See :func:`oasr.engine.health.failed_for_an_engine_reason`.
        """
        return self._last_step_failed_everything

    def health_check(self) -> Optional[str]:
        """Run one kernel on the engine's device; return why it cannot serve, or ``None``.

        What the serving dispatcher calls while idle, when no request has
        exercised the device for a while: a GPU lost between requests is found
        by this call instead of by the next client.
        """
        with self._lock:
            if self._dead_reason is None:
                try:
                    self._check_device("the periodic health check")
                except EngineDeadError:
                    pass  # recorded; this entry point reports rather than raises
            return self._dead_reason

    @property
    def _health_device(self) -> Optional[torch.device]:
        """The device this engine's health is the health of."""
        return getattr(self, "_device", None)

    def _raise_if_dead(self) -> None:
        """Refuse on a device that has died -- under this engine or another worker."""
        if self._dead_reason is None:
            self._dead_reason = health.dead_reason(self._health_device)
        if self._dead_reason is not None:
            raise EngineDeadError(self._dead_reason)

    def _check_device(self, after: str, cause: Optional[BaseException] = None) -> None:
        """Probe the device; if it cannot run a kernel, mark the engine dead and raise."""
        self._device_suspect = False
        try:
            health.raise_if_device_died(cause, after, self._health_device)
        except EngineDeadError as dead:
            self._dead_reason = str(dead)
            raise

    def step(self) -> List[RequestOutput]:
        """Execute one engine step — one call into the configured executor.

        Raises :class:`~oasr.engine.health.EngineDeadError` once the device can
        no longer run a kernel.  The executors answer a failure per request so
        one bad batch does not take the tick; after any tick that failed one,
        the device is probed, because on a dead CUDA context that isolation
        would answer every later request with an error for ever.
        """
        with self._lock:
            self._raise_if_dead()
            self._last_step_failed_everything = False
            try:
                outputs = self._step_locked()
            except EngineDeadError as dead:
                # A handler below found the device dead before cleaning up.
                self._dead_reason = str(dead)
                raise
            except Exception as exc:
                self._check_device(f"a step raised {type(exc).__name__}", exc)
                raise
            if self._device_suspect or any(o.finish_reason == "error" for o in outputs):
                self._check_device("a step that failed a request")
            self._last_step_failed_everything = failed_for_an_engine_reason(outputs)
            return outputs

    def _step_locked(self) -> List[RequestOutput]:
        """One step, with the engine lock held."""
        rejected: List[RequestOutput] = []
        if self._vad_worker is not None:
            # Fan out what the detector classified since the last step.
            # First, so under ``overlap_admit`` its windows are on their way
            # to the prep thread before that thread's results are drained.
            rejected = self._drain_vad()
        if self._overlap_admit:
            # Admit requests the prep thread finished preparing since the
            # last step (cheap scheduler enqueue under the lock we hold).
            rejected += self._drain_prepared()
        nvtx_push("engine.step")
        outputs = self._executor.step()
        nvtx_pop()
        if rejected:
            outputs = rejected + outputs
        # Counted before long-form absorption, and only on finished
        # outputs.  Before, because the windows are what the decoder
        # actually generated and the stitched parent would report the same
        # work under a different total; only finished, because a streaming
        # partial carries the transcript *so far* and adding each one would
        # count every token once per tick it survived.
        if self._metrics.enabled:
            n_tokens = sum(len(o.tokens[0]) for o in outputs if o.finished and o.tokens)
            if n_tokens:
                self._metrics.incr(TOKENS_GENERATED, n_tokens)
        # A transcript the search could not keep within its limits is still
        # returned — it is the best the decoder found — but never silently.
        overflowed = [o for o in outputs if o.finished and o.search_overflow]
        for o in overflowed:
            logger.warning(
                "request %s: decoder search overflowed (bits %d); the transcript "
                "may be missing words",
                o.request_id,
                o.search_overflow,
            )
        if overflowed and self._metrics.enabled:
            self._metrics.incr(SEARCH_OVERFLOW, len(overflowed))
        if self._longform is not None and self._longform:
            # Replace per-window child outputs with one stitched parent.
            outputs = self._longform.absorb(outputs)
        if self._input_processor.wants_pinned_trim:
            self._trim_pinned_audio_when_idle()
        return outputs

    def _trim_pinned_audio_when_idle(self) -> None:
        """Let the input processor return excess page-locked pages once nothing is in flight.

        Idle is the only safe and cheap moment: nothing in flight can be holding
        a buffer, and the dispatcher stops stepping an idle engine, so this runs
        once per busy-to-idle transition.  Housekeeping must not fail a step.
        """
        try:
            if self._executor.num_running() or self._executor.num_waiting():
                return
            if self._num_admit_inflight():
                return
            self._input_processor.trim_pinned_audio()
        except Exception:  # pragma: no cover - defensive
            logger.exception("trimming the page-locked host cache failed")

    def metrics_snapshot(self) -> Dict:
        """Drain engine-scope metrics for the serving front-end's exporter.

        Called by the Rust dispatcher on a rate-limited cadence, inside the GIL
        scope it already holds for the tick, and replayed into Prometheus
        there.  Counters and gauges come back **absolute** so the protocol is
        idempotent — a missed drain loses nothing and a repeated one
        double-counts nothing — while histogram samples are handed over and
        cleared.

        The point-in-time gauges are refreshed *here* rather than per tick:
        occupancy only has to be as fresh as the drain that exports it, and
        reading the block pool's free list takes a lock that is much better
        taken a few times a second than a few thousand.
        """
        self._executor.record_gauges(self._metrics)
        with cuda_work():  # observe_gpu asks the driver for free memory
            self._metrics.observe_gpu()
        return self._metrics.snapshot()

    def run(self) -> List[RequestOutput]:
        """Run the engine until all pending requests are complete.

        Holds the engine lock for the entire run.  Other threads calling
        :meth:`add_request` / :meth:`feed_chunk` will block until ``run``
        returns; use :meth:`step` in a loop instead if you need concurrent
        submission while draining.

        With ``overlap_admit``, or offline ``vad.mode="segment"``, a thread
        holds requests lock-free before the executor sees them, so this loops
        per-step (releasing the lock between steps) and waits for them to drain
        rather than holding the lock across the whole run.
        """
        if self._admits_off_thread:
            return self._run_overlapped()
        with self._lock:
            final_outputs: List[RequestOutput] = []
            while self._executor.has_pending():
                step_outputs = self.step()
                final_outputs.extend(o for o in step_outputs if o.finished)
            return final_outputs

    def _run_overlapped(self) -> List[RequestOutput]:
        """``run`` variant for ``overlap_admit``: drain via per-step locking so
        the lock-free prep thread can admit concurrently; yield the GIL when
        idle so prep makes progress."""
        final_outputs: List[RequestOutput] = []
        while True:
            step_outputs = self.step()
            final_outputs.extend(o for o in step_outputs if o.finished)
            with self._lock:
                pending = self._executor.has_pending()
            if not pending and self._num_admit_inflight() == 0:
                break
            if not step_outputs and not pending:
                # Requests still being prepared by the prep thread — yield the
                # GIL briefly so it can finish before we re-step.
                time.sleep(0.0005)
        return final_outputs

    # ------------------------------------------------------------------
    # Convenience API
    # ------------------------------------------------------------------

    def transcribe(
        self,
        audio: Union[torch.Tensor, "np.ndarray", List[Union[torch.Tensor, "np.ndarray"]]],
        sample_rate: Optional[int] = None,
        streaming: bool = True,
        decoding: Optional[Union[DecodingOptions, Dict]] = None,
    ) -> Union[str, List[str]]:
        """Transcribe one or more **waveforms**.

        Parameters
        ----------
        audio : Tensor, ndarray, or list of those
            One or more waveforms at the model sample rate.  Decode audio
            files before calling — the engine is waveform-only.
        sample_rate : int, optional
            Sample rate of the audio (Hz); defaults to the model's own and must
            equal it.  See :meth:`add_request`.
        streaming : bool, default ``True``
            ``True`` uses the chunk-by-chunk streaming path; ``False`` uses
            the batched offline path.  Offline is strictly faster when
            real-time output isn't needed.  See also
            :meth:`transcribe_offline`.
        decoding : DecodingOptions or dict, optional
            Per-request options applied to every waveform — ``task`` /
            ``language`` for the families with those controls, sampling knobs
            for the AR ones.  Without this the convenience API could not reach
            options the serving layer can, which is the kind of asymmetry that
            sends people to the HTTP surface for things the library can do.
        """
        outputs = self.transcribe_outputs(
            audio if isinstance(audio, list) else [audio],
            sample_rate=sample_rate,
            streaming=streaming,
            decoding=decoding,
        )
        texts = [o.text for o in outputs]
        return texts if isinstance(audio, list) else texts[0]

    def transcribe_outputs(
        self,
        audio: List[Union[torch.Tensor, "np.ndarray"]],
        sample_rate: Optional[int] = None,
        streaming: bool = True,
        decoding: Optional[Union[DecodingOptions, Dict]] = None,
    ) -> List[RequestOutput]:
        """:meth:`transcribe` returning the **whole** output, in input order.

        ``transcribe`` answers with strings, which is what nearly every caller
        wants and is why it exists.  Everything else a decode produces —
        ``words``, ``confidence``, ``timestamps``, ``nbest_texts``,
        ``finish_reason`` — is unreachable through it, so asking for word
        timings from the library used to mean driving ``add_request`` / ``run``
        by hand while the HTTP surface returned them in one call.  That
        asymmetry is what this closes.

        A row the engine never returned (aborted, or dropped) yields an empty
        output rather than shifting the list, so indices always line up with
        the inputs.
        """
        request_ids = [
            self.add_request(a, sample_rate=sample_rate, streaming=streaming, decoding=decoding)
            for a in audio
        ]
        by_id: Dict[str, RequestOutput] = {o.request_id: o for o in self.run()}
        return [
            by_id.get(rid, RequestOutput(request_id=rid, text="", tokens=[[]], finished=True))
            for rid in request_ids
        ]

    def transcribe_offline(
        self,
        audio: Union[torch.Tensor, "np.ndarray", List[Union[torch.Tensor, "np.ndarray"]]],
        sample_rate: Optional[int] = None,
        decoding: Optional[Union[DecodingOptions, Dict]] = None,
    ) -> Union[str, List[str]]:
        """Batch transcription convenience — :meth:`transcribe` with
        ``streaming=False``.

        Inputs flow through the dynamic-batching offline executor
        (length-bucketed micro-batches, CPU/GPU overlap).  Use this when
        real-time partials are not needed — it's strictly faster than the
        streaming path on the same audio.
        """
        return self.transcribe(audio, sample_rate=sample_rate, streaming=False, decoding=decoding)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    @property
    def service_mode(self) -> str:
        """The mode this engine was built for — ``"streaming"`` or ``"offline"``.

        Never ``"auto"``: that is resolved against the checkpoint at construction.

        The engine is the authority: several decode families are offline-only
        (AED / LLM / Paraformer / rescoring) and are rejected at construction in
        streaming mode, so a front-end that assumed the other mode would reject
        requests this engine could serve — or accept ones it cannot.
        """
        return self._config.service_mode

    @property
    def decode_method(self) -> str:
        """The resolved decode family actually running (never ``None``).

        ``EngineConfig.decode_method`` if the caller pinned one, else the
        model's ``default_decode_type``.  Distinct from
        ``EngineConfig.decoder_type``, which only selects the CTC *kernel*.
        """
        return self._decode_method

    @property
    def capabilities(self) -> List[str]:
        """Decode families this checkpoint could serve, sorted."""
        return sorted(self._model.capabilities)

    @property
    def request_options(self) -> List[str]:
        """The per-request options this engine acts on, of those that change what is decoded.

        ``task``, ``language`` and ``prompt``: each is honoured by the decode
        family (or the model's encoder) that has a control for it, and refused
        at admission by every other.  Published so that a front-end, and a
        client reading ``/v1/models``, can know before sending.
        """
        strategy = self._output_processor.strategy
        encoder = tuple(getattr(self._model, "encoder_options", ()) or ())
        return sorted({*strategy.selective_options, *encoder})

    @property
    def word_timing_modes(self) -> List[str]:
        """The modes (``"offline"``, ``"streaming"``) in which this engine can time words.

        Empty when the decode family, as configured, cannot align.  A front-end
        reads this to decide whether a response that needs timings -- subtitles,
        segment timestamps -- can be built from them.
        """
        return sorted(self._output_processor.strategy.word_timing_modes)

    @property
    def sample_rate(self) -> int:
        """The **only** waveform sample rate this engine accepts, in Hz.

        Comes from the resolved feature config (checkpoint-derived via
        :class:`~oasr.features.FeatureSpec` unless the caller pinned one), which
        is what every frame count is computed from.  A request's own
        ``sample_rate`` is *not* used for feature extraction — it is validated
        against this and rejected on mismatch — so a front-end must resample to
        this rate before submitting.
        """
        return int(self._config.feature_config.sample_rate)

    @property
    def max_stream_seconds(self) -> Optional[float]:
        """How much audio a stream can take before its cache is full, or ``None`` for no limit.

        With unlimited history a stream keeps every frame it has encoded, and the
        engine ends it where its share of the pool is used up, with
        ``finish_reason="length"`` and the place in ``RequestOutput.audio_read``.
        Under ``vad.mode="segment"`` a pause empties the cache, and the count
        starts again there.

        A front-end reads this to know that a stream can end before its audio
        does, and to keep what it has sent past that place.
        """
        return self._executor.max_stream_seconds

    @property
    def num_running(self) -> int:
        """Currently-active requests.

        For streaming mode: streams admitted to the running pool.  For
        offline mode: requests submitted to the persistent executor but
        not yet drained back as outputs.  In both cases the Rust
        dispatcher uses ``num_running + num_waiting`` to decide whether
        to skip a step / enter an idle wait, so the count must include
        any work still in flight.
        """
        with self._lock:
            return self._executor.num_running()

    @property
    def num_waiting(self) -> int:
        """Requests in the waiting queue (admission pending).

        Includes requests accepted but not yet visible to the scheduler -- held
        by the admission-prep thread (``overlap_admit``) or the offline
        detector's (``vad.mode="segment"``) -- so callers, notably the Rust
        dispatcher's idle check, don't treat the engine as idle while they are
        in flight.
        """
        with self._lock:
            n = self._executor.num_waiting()
        return n + self._num_admit_inflight()
