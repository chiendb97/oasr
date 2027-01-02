# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""ASR Engine configuration."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

from oasr._api import warn_deprecated
from oasr.cache import CacheConfig
from oasr.decode import DecoderConfig
from oasr.engine.config_rules import coerce_dtype, validate as validate_fields
from oasr.features import FeatureConfig
from oasr.functionals.ctc_decode import GpuDecoderConfig
from oasr.models.base import BaseModelConfig, CacheSpec
from oasr.vad import VadConfig

logger = logging.getLogger(__name__)


@dataclass
class TuningConfig:
    """Kernel-selection tuning at engine construction (``oasr.tune``).

    ``mode``:

    * ``"off"`` (default) -- read the tuning DB, never measure.
    * ``"prewarm"`` -- after the model loads and **before any graph capture**,
      find the must-tune shapes the tuning DB does not cover on this GPU (from
      ``census``, or an offline census probed on the engine itself), measure them
      within ``budget_s`` GPU seconds, write the user tier and reload -- so every
      captured graph is built under the new selections.
    * ``"background"`` -- never measures in-process; ``ASREngine.export_tuning_misses``
      writes what production missed for ``oasr tune build`` to consume elsewhere.

    ``strict`` makes a must-tune shape that resolves below the tuning DB (to the
    cost model or the default) an error at construction -- for CI and benchmarks,
    which should never measure a fallback by accident.
    """

    mode: str = "off"
    budget_s: float = 120.0
    #: A ``ShapeSet`` JSON (``oasr tune census``); required for streaming prewarm.
    census: Optional[str] = None
    strict: bool = False

    def __post_init__(self) -> None:
        if self.mode not in ("off", "prewarm", "background"):
            raise ValueError(f"TuningConfig.mode must be off|prewarm|background, got {self.mode!r}")

    @classmethod
    def coerce(cls, value) -> "TuningConfig":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls(**value)
        raise TypeError(f"tuning must be a TuningConfig or a mapping, got {type(value).__name__}")


@dataclass
class QuantizationConfig:
    """Engine-level quantization of the model's GEMM layers (``oasr.quantization``).

    A checkpoint written by ``oasr quantize`` is quantized already and needs no
    config: its ``quantization`` section is authoritative.  This config asks for
    *online* quantization of a full-precision checkpoint — round-to-nearest
    weights with dynamic per-token activation scales, so no calibration data:

    * ``scheme`` — a preset name (``"int8_w8a8"``), or ``None`` to follow the
      checkpoint.  On a quantized checkpoint, naming one of its schemes is a
      no-op and naming another raises.
    * ``ignore`` — extra module-path globs kept at full precision, beyond what the
      model's ``quantization_layout()`` already keeps.  Online only: it needs a
      ``scheme``, and a quantized checkpoint refuses it (as ``module_types``).
    * ``module_types`` — which kinds of layer to quantize: ``"linear"``
      (``Linear`` / ``LinearActivation``), ``"pointwise_conv"`` (1x1 convolutions,
      GEMMs over channels), ``"conv1d"``, ``"conv2d"``, or the aliases ``"conv"``
      (every convolution kind) and ``"all"``.  ``None`` is ``("linear",
      "pointwise_conv")``: the dense GEMMs.  A ``conv1d`` / ``conv2d`` layer needs
      a calibrated static input scale (a per-token scale does not factor out of a
      receptive field), so online quantization refuses them: write the checkpoint
      with ``oasr quantize --module-types ...``.
    * ``kv_cache`` — storage of an autoregressive decoder's attention KV cache:
      ``None`` / ``"auto"`` keeps the model dtype; ``"fp8_e4m3"`` stores it as
      e4m3 with one fp32 scale per (token, kv-head), computed when the token is
      written, which roughly halves the KV bytes a row costs (and the VRAM-derived
      admission budget counts it that way).  Independent of ``scheme``:
      ``scheme=None`` with ``kv_cache`` set is fp weights over an fp8 cache.
      A decode family with no AR KV cache, or a decoder / device / attention
      lane that cannot store or read one, refuses it at engine construction.

    The Rust front-end passes ``{"scheme": ..., "ignore": "a,b", "module_types":
    "linear,pointwise_conv", "kv_cache": "fp8_e4m3"}`` with string values
    (``oasr-server --quantization int8_w8a8 --quantization-option ignore=...
    --quantization-option module_types=... --quantization-option
    kv_cache=fp8_e4m3``); ``coerce`` types them.
    """

    scheme: Optional[str] = None
    ignore: Tuple[str, ...] = ()
    kv_cache: Optional[str] = None
    module_types: Optional[Tuple[str, ...]] = None

    def __post_init__(self) -> None:
        if isinstance(self.ignore, str):
            self.ignore = tuple(g.strip() for g in self.ignore.split(",") if g.strip())
        else:
            self.ignore = tuple(self.ignore)
        if isinstance(self.kv_cache, str):
            self.kv_cache = self.kv_cache.strip() or None
        if self.kv_cache == "auto":
            self.kv_cache = None
        if self.kv_cache is not None:
            from oasr.functionals.kv_quant import kv_cache_dtype

            kv_cache_dtype(self.kv_cache)  # raise now, naming the formats
        if self.scheme is not None:
            from oasr.quantization.spec import get_scheme

            get_scheme(self.scheme)  # raise now, naming the presets, not at load
        if self.module_types is not None:
            from oasr.quantization.spec import resolve_module_types

            # Raise now on an unknown kind; kept as given (aliases unexpanded).
            names = (
                self.module_types.split(",")
                if isinstance(self.module_types, str)
                else self.module_types
            )
            self.module_types = tuple(n.strip() for n in names if n.strip())
            resolve_module_types(self.module_types)
            if self.scheme is None:
                raise ValueError(
                    "quantization.module_types selects the layers online quantization "
                    "quantizes; it needs a scheme (a quantized checkpoint's own spec "
                    "already names its layers)"
                )
        if self.ignore and self.scheme is None:
            raise ValueError(
                "quantization.ignore keeps layers of online quantization at full "
                "precision; it needs a scheme (a quantized checkpoint's own spec already "
                "names its layers)"
            )

    @classmethod
    def coerce(cls, value) -> Optional["QuantizationConfig"]:
        if value is None:
            return None
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(scheme=value)
        if isinstance(value, dict):
            unknown = set(value) - {"scheme", "ignore", "kv_cache", "module_types"}
            if unknown:
                raise ValueError(
                    f"unknown quantization option(s) {sorted(unknown)}; expected scheme, "
                    "ignore, module_types, kv_cache"
                )
            return cls(**value)
        raise TypeError(
            f"quantization must be a QuantizationConfig, a scheme name or a mapping, got "
            f"{type(value).__name__}"
        )


@dataclass
class EngineConfig:
    """Unified configuration for the ASR inference engine.

    Parameters
    ----------
    ckpt_dir : str
        Path to a WeNet-format checkpoint directory containing ``final.pt``,
        ``train.yaml``, ``global_cmvn``, and optionally a SentencePiece model.
    checkpoint_name : str
        Filename of the model weights inside ``ckpt_dir``.
    architecture : str, optional
        Force a registered architecture instead of letting
        ``CheckpointConverter.detect`` rank the candidates.  Needed only for an
        **explicit-only** converter — one whose ``detect()`` is always False
        because its directory layout is claimed by another architecture.
        ``transducer`` is the case: an icefall pruned-RNNT export sniffs as
        ``zipformer``, and a hybrid export really does carry both branches, so
        the transducer branch has to be asked for by name.  Without this the
        only way to reach such a checkpoint from the engine was to re-convert it
        to native format first.
    device : str
        CUDA device string, e.g. ``"cuda"`` or ``"cuda:0"``.
    dtype : torch.dtype
        Floating-point precision for model and cache tensors.
    chunk_size : int
        Number of encoder output frames per streaming chunk (after 4×
        subsampling).  Must match the value used during model training for
        consistent streaming accuracy.
    num_left_chunks : int
        Number of past chunks to keep in the attention cache.
        ``-1`` means unlimited (keep all history).
    max_batch_size : int
        Encoder forward batch size.  In streaming mode it caps the running
        pool and sizes the paged KV cache; in offline mode it is the GPU
        forward width of each executor micro-batch.  The service runs in
        one mode at a time, never both.  ``preferred_batch_size`` is layered
        on top as a Triton-style soft cap (snap-to-preferred admission)
        while ``max_batch_size`` remains the hard cap on resources.
    preferred_batch_size : list[int], optional
        Triton-style preferred batch sizes.  When set, the scheduler admits
        streaming/offline batches only at these B values; ``max_wait_time``
        is the escape valve.  Drives the encoder CUDA-Graph pre-warm and
        defaults ``feature_graph_batch_buckets`` when that is unset.  Every
        value must be ``<= max_batch_size``; sorted/deduped on init.  ``None``
        keeps the legacy "admit greedily up to ``max_batch_size``" behaviour.
    max_num_blocks : int or None
        Total number of physical KV-cache blocks in the shared block pool.
        ``None`` (the default) means **derive it from free VRAM** at engine
        construction, capped at the ``max_batch_size * max_blocks_per_seq``
        blocks a full pool of streams can address — see
        :attr:`gpu_memory_utilization`.  With unlimited history an explicit pool
        caps every stream at ``max_num_blocks // max_batch_size`` blocks, where
        it ends with ``finish_reason="length"``.
    gpu_memory_utilization : float
        Fraction of the device the engine may occupy in total, weights included.
        Only read when a capacity is left to derive (``max_num_blocks=None`` in
        streaming mode, ``decode_kv_budget_gib=None`` for an AR decode family).
    block_size_frames : int
        Upper bound on the frames per KV-cache block (page).  The streaming pool
        allocates one page per chunk, so it pages by ``min(block_size_frames,
        chunk_size)`` (by ``chunk_size`` under a trained attention window); see
        :meth:`streaming_cache_geometry`.
    max_blocks_per_seq : int
        Maximum logical blocks per stream in the block table tensor.
    feature_config : FeatureConfig, optional
        Feature extraction config.  Defaults to 80-dim log-mel FBANK at 16 kHz
        with dither disabled (``dither=0.0``) for deterministic inference.
    decoder_type : str
        Which GPU CTC decoder to use:
        ``"ctc_cuda"`` — GPU beam search via ``GpuStreamingDecoder`` (default),
        ``"ctc_wfst"`` — k2 WFST beam search (GPU, requires a k2 build).
        This is a **registry selector** (it picks the strategy), not a family
        option, so it stays here.
    decode_options : dict
        Per-family decode knobs, validated against the active strategy's
        ``options_cls``.  Adding a decode family needs no new field here — see
        ``oasr.engine.decode.options`` and ``docs/architecture.md``.
    ctc_decoder_config, wfst_decoder_config, fst_path, rescoring_ctc_weight,
    rescoring_reverse_weight, transducer_max_sym_per_frame, max_new_tokens,
    llm_prompt
        **Deprecated aliases.**  These are per-family options that now live on
        the owning strategy (``strategy.options``).  They still work — the
        public API and every ``oasr-server`` flag map onto them — and each
        carries the same default as the option it aliases, but new knobs should
        go in the family's ``options_cls`` and be set through
        ``decode_options``.
    sentencepiece_model : str, optional
        Path to a SentencePiece ``.model`` file to turn ids into text with, for a
        checkpoint that ships without one or with the wrong one.  Its piece ids
        have to be the ids the checkpoint emits, as in an icefall BPE checkpoint.
        Where the checkpoint's own tokenizer says they are not (WeNet's
        ``units.txt``, Whisper's vocabulary), that one decodes and a warning says so.
    unit_table : str, optional
        Path to a ``units.txt`` vocabulary file to turn ids into text with, in
        place of the checkpoint's own tokenizer.  Filled with the one found in
        ``ckpt_dir``, which serves a checkpoint that declares no tokenizer.
    """

    ckpt_dir: str = ""
    checkpoint_name: str = "final.pt"
    architecture: Optional[str] = None
    device: str = "cuda"
    # bfloat16 avoids overflow in wide-activation encoders while retaining a
    # served low-precision dtype.
    dtype: torch.dtype = torch.bfloat16

    # One mode per engine lifecycle.  Request admission rejects a mismatched
    # streaming flag instead of routing it to an inactive executor.
    # ``"auto"`` lets the checkpoint decide once it is loaded: streaming when its
    # encoder and the decode family can stream, offline otherwise.  The engine
    # replaces it with the mode it chose (``ASREngine.service_mode``).  The
    # default used to be ``"streaming"``, which refused every offline-only
    # architecture (Whisper, Paraformer, the speech-LLM) at construction.
    service_mode: str = "auto"
    # Offline-only: prepare waveform metadata on a daemon thread while the
    # previous batch runs.  Results cross into ``step()`` through a queue.
    overlap_admit: bool = False
    # Streaming-only: overlap next-step feature packing with the current encoder
    # forward.  This adds one step of pipeline latency; ``False`` restores serial order.
    streaming_feature_lookahead: bool = True
    # Offline-only: collate the next micro-batch on a side stream so host work and
    # feature extraction overlap the encoder.  Keeps one extra feature batch live.
    offline_collate_prefetch: bool = True
    # Offline-only, with the prefetch: queue a micro-batch's decode read-back and
    # collect it on the next tick, after that tick's forward is queued, so the
    # host tail (token extraction, detokenization, finalisation) runs behind GPU
    # work.  Families without a queued decode are unaffected.
    offline_decode_overlap: bool = True
    # Freeze the Python heap once the engine is built, so a full garbage
    # collection walks only objects created afterwards.  A full collection over
    # the constructed heap measured ~165 ms with the step loop stopped.  Process
    # global and refcounted across engines; see ``oasr.engine.gc_freeze``.
    gc_freeze: bool = True

    # Streaming chunking
    chunk_size: int = 16
    num_left_chunks: int = -1
    # Pad the final streaming chunk with silence to complete an encoder window.
    # This preserves trailing tokens and avoids the unsupported captured-graph
    # path for partial windows; the added silence decodes to blanks.
    finalize_silence_pad: bool = True

    # Batching
    # Encoder-forward width.  It also caps the streaming pool and sizes its cache.
    max_batch_size: int = 32
    # Preferred scheduler widths, normalized to unique ascending values within
    # ``max_batch_size``.  Also seed graph pre-warm buckets; ``None`` admits greedily.
    preferred_batch_size: Optional[List[int]] = None
    # Minimum ``min_len / max_len`` within an offline batch.  ``0`` disables this
    # filter and leaves ``max_offline_pad_ratio`` as the padding guard.
    length_bucket_ratio: float = 0.0
    # Reject a candidate when ``(max_len * batch_size) / sum_len`` exceeds this.
    max_offline_pad_ratio: float = 4.0
    # The same guard while a backlog waits (``offline_backlog_requests``), when it
    # is tighter, for a batch padded past ``offline_backlog_pad_free_frames``.
    # Padding costs nothing while the host is the bottleneck and throughput once
    # the GPU is, so under load a large batch narrows rather than pad.  ``None``
    # keeps ``max_offline_pad_ratio`` at every load.
    max_offline_pad_ratio_backlogged: Optional[float] = 1.25
    # Offline requests the engine holds -- waiting, selected, in the forward or
    # its read-back, and accepted by a front-end but not yet submitted -- from
    # which ``max_offline_pad_ratio_backlogged`` applies.  Under ``oasr-server``
    # 64 closed-loop clients leave fewer than 48 of their requests in the
    # engine; at 32 the guard took them from 15.4k to 24.7k RTFx (U2++ / H100).
    offline_backlog_requests: int = 32
    # Under a backlog, a selection whose batch under ``max_offline_pad_ratio``
    # pads to at most this many frames (width x longest row, before
    # subsampling) ships it: a forward that small is host-bound, so narrowing
    # it adds steps and saves no GPU time.  Past it, the selection narrows all
    # the way to ``max_offline_pad_ratio_backlogged`` -- not merely under the
    # line, where it would stay padded.  On U2++ / H100, 32 clients on
    # LJSpeech form 31-row batches of ~31k frames padded 1.49x; narrowing them
    # lost 13 %, and at 32k they are left alone, while dev-clean still gains
    # 54 % at 64 clients (48k: 41 %; no line: 56 %).  ``None`` narrows every
    # selection under a backlog.
    offline_backlog_pad_free_frames: Optional[int] = 32768
    # Maximum ``max_len * batch_size`` pre-subsampling frames per offline batch.
    # ``None`` uses only ``max_batch_size``; sequence packing takes precedence.
    max_batch_frames: Optional[int] = None
    # Maximum time (seconds) a waiting request may sit in the queue before it
    # is flushed even if no ideal length-bucket peer has arrived.  Prevents
    # starvation of outlier-length requests under heavy load.
    max_wait_time: float = 0.2
    # Scheduling policy for offline admission:
    #   "fcfs"    — strict first-come-first-served, no bucketing
    #   "bucket"  — pick oldest, then fill batch with length-similar peers
    #   "sjf"     — shortest-job-first (best throughput, can starve long reqs;
    #               starvation is still bounded by ``max_wait_time``)
    #   "window"  — (default) length-sorted batches from the oldest
    #               ``max_batch_size * length_window_factor`` requests, always
    #               including the oldest; see ``oasr.engine.batching.WindowPolicy``.
    #               1.27x offline Conformer throughput over "bucket" under load,
    #               identical to FIFO below ``max_batch_size`` waiting requests.
    schedule_policy: str = "window"
    # ``schedule_policy="window"``: how many batches' worth of the oldest requests
    # a batch may be chosen from.  Larger removes more padding and reorders more;
    # 4 left 1.11x padding against FIFO's 1.48x at ``B = 32`` on LJSpeech.
    length_window_factor: int = 4
    # Admit streaming requests in lockstep cohorts to avoid fragmented offset
    # groups.  ``False`` favors immediate admission over batch width.
    streaming_cohort_admit: bool = True

    # Offline-only: run each micro-batch as one gapless encoder row, every
    # layer isolating its utterances -- the stem by starting each on its
    # stride grid, attention and the convolution per segment, positions per
    # segment -- so no layer computes a padded frame.  It serves CTC,
    # where an encoder that cannot pack is refused at construction
    # (``supports_packing``), and the transducers, where one that cannot --
    # Nemotron's, on a GPU whose attention kernel takes no window -- keeps the
    # padded forward with a warning, as every other family does.  Where it packs,
    # graphs capture it by token bucket (oasr/engine/packed_graph.py, the
    # ``offline_graph_*`` knobs that describe a ``(B, T)`` key -- batch and
    # frame buckets, granularity, padding -- do not apply), and the scheduler
    # drops its padding guards, ``max_offline_pad_ratio`` and the backlogged
    # one, since a padded frame is never computed.
    enable_sequence_packing: bool = False
    # Post-subsampling frame budget per packed row: the partitioner splits a
    # wider batch, and the largest packed graph is this many tokens.
    max_packed_frames: int = 8192

    # Paged-KV block count.  ``None`` derives it from available device memory, up
    # to what the block table can address; offline engines allocate no pool.  It
    # was a flat 2048, whose fair share at ``max_batch_size=32`` is 64 blocks per
    # stream: every stream longer than ~41 s was cut off with
    # ``finish_reason="length"``.
    max_num_blocks: Optional[int] = None
    block_size_frames: int = 16
    max_blocks_per_seq: int = 512
    # Total device-memory fraction available to derived capacities.  The
    # remainder covers capture pools, transient activations and fragmentation.
    gpu_memory_utilization: float = 0.90
    # Map GPU memory in expandable segments (``PYTORCH_CUDA_ALLOC_CONF``
    # ``expandable_segments:True``, process-wide) so memory the engine frees can
    # be returned instead of stranded in fragmented segments.  An explicit
    # ``PYTORCH_CUDA_ALLOC_CONF`` naming the setting wins.  See
    # :func:`oasr.engine.memory.configure_allocator`.
    cuda_expandable_segments: bool = True
    # torch intra-op (OpenMP) threads for host-side tensor work: the CPU VAD
    # detector, the streaming pack into pinned staging, small CPU ops in the
    # decoders.  ``None`` caps torch's default (one per core, 64 here) at
    # ``DEFAULT_TORCH_THREADS`` unless ``OMP_NUM_THREADS`` is set; the default
    # made host-bound runs ~14x slower whenever other tenants loaded the CPUs.
    # Process-wide, like torch's own setting.
    torch_num_threads: Optional[int] = None
    # Compile at construction every CuTeDSL attention variant the tuning table
    # can route this model to (and run one short decode first for an
    # autoregressive family), instead of ~1.3 s per variant on the first live
    # request that needs it.  Bounded by the budget; what is left compiles on use.
    precompile_attention: bool = True
    precompile_attention_budget_s: float = 120.0

    # Capture steady-state streaming forwards by ``(B_active, cache_t1_bucket)``.
    # Bias inputs are tile-padded because the fused kernel reads complete tiles.
    use_cuda_graphs: bool = True

    # Optional feature and CTC graph caches, gated by ``use_cuda_graphs``.
    # Disabled by default because replay staging can outweigh launch savings.
    use_feature_cuda_graphs: bool = False
    use_ctc_cuda_graphs: bool = False
    # Capture the transducer predictor step (embedding + recurrent layers + emit
    # masks + joint projection).  Nine launches for ~12-39 us of GPU work, and a
    # third of the greedy loop's host time; see oasr/engine/predictor_graph.py.
    use_transducer_cuda_graphs: bool = True
    # Feature-graph batch buckets; ``None`` uses powers of two up to the batch cap.
    feature_graph_batch_buckets: Optional[List[int]] = None
    # Growth ratio of the streaming ``cache_t1`` graph-key ladder above
    # ``CACHE_BUCKET_KNEE``.  ``1.0`` restores the legacy flat 64-frame rounding,
    # which makes the axis unbounded under ``num_left_chunks=-1`` and captures a
    # graph on a live tick every 64 encoder frames for as long as a stream runs.
    streaming_graph_cache_growth: float = 1.5
    # Batch widths streaming encoder graphs are captured (and pre-warmed) at.
    # ``None``: powers of two up to ``max_batch_size`` with the padding lane on,
    # every width ``1..max_batch_size`` with it off.  ``max_batch_size`` is always
    # a width.
    streaming_graph_batch_ladder: Optional[List[int]] = None
    # Pad a streaming cohort up to the next ladder width, through a reserved slot
    # and scratch KV block no stream owns, so the graph key's width axis is the
    # ladder rather than every width.  Without it the captured shapes are widths
    # x cache rungs (576 at max_batch_size 64 — over the 512 budget, so the
    # draining tail ran eager: 1.59x slower, 22 s of startup, 3 GiB of graphs).
    # ``None`` (auto) pads exactly when the cache has more than one rung: a
    # trained fixed window (Nemotron) has one, so every exact width is a cheap
    # capture and padding would only add compute (measured 0.976x there).
    # On the slot runtime (Zipformer) auto pads whenever steps are graphed: the
    # width is its only key, but each width's graph costs memory that grows with
    # the width (1.7 GiB for every width of a 32-stream pool, 0.43 GiB padded).
    # CUDA graphs only; the eager fallback is padded identically.
    streaming_graph_pad_batch: Optional[bool] = None
    # Ceiling on ``batch widths x cache rungs`` pre-warmed at construction, at
    # ~25 ms and a few MiB each.  Reached only by an unusually wide
    # ``max_batch_size``; the ladder is then truncated to the low widths plus the
    # cap and the rest capture lazily, which is a latency tail, not an error.
    streaming_graph_max_shapes: int = 512
    # Capture the **offline** encoder forward by ``(B_bucket, T_bucket)``.  The
    # offline path ran 0% of its kernels inside graphs at any batch width while
    # streaming ran 92.7%; at ``B=1`` it issued ~437 launches for 0.99 ms of GPU
    # work.  Gated by ``use_cuda_graphs``; see oasr/engine/offline_graph.py.
    use_offline_cuda_graphs: bool = True
    # Offline-graph batch buckets.  ``None`` takes ``preferred_batch_size`` when
    # set -- the widths the partitioner already emits, so B-padding is zero --
    # and otherwise powers of two up to ``max_batch_size``.
    offline_graph_batch_buckets: Optional[List[int]] = None
    # Time-axis rounding for the offline capture key, in feature frames.  Larger
    # means fewer captured shapes and more padded compute; the cache reports what
    # the padding actually cost rather than leaving it assumed.
    offline_graph_frame_granularity: int = 64
    # Refuse to capture past this padded width.  Long-form outliers are rare and
    # are the regime where the GPU is genuinely busy anyway.
    offline_graph_max_frames: int = 4096
    # Live offline captures, bounding graph-pool growth.  The default
    # (power-of-two widths up to 64, 64-frame buckets up to 4096 frames) has 448
    # keys per forward, so the old cap of 64 filled after a few minutes of mixed
    # traffic and every later small batch ran eager: U2++ at 4 clients served
    # 323 req/s with it and 1,026 with 512, at no backlog cost.  Since the
    # captures share their inputs and outputs a shape costs no pool memory, and
    # the start-up plan's dense ladder to 64 is 660 shapes, hence 1024.
    offline_graph_max_captures: int = 1024
    # Capture a key on its N-th occurrence; earlier ones run eager.  ``1``
    # captures on first sight.  ``2`` measured worse on every model: it only
    # moves each capture to a later live request (U2++ at 4 clients 676 vs
    # 1,106 req/s).
    offline_graph_capture_after: int = 1
    # When the cache is full, release the least recently replayed capture rather
    # than refusing new shapes for the life of the process.
    offline_graph_evict: bool = True
    # While a full batch (``max_batch_size`` requests) waits behind the one being
    # run, a shape with no capture yet runs eager instead of capturing (~100 ms
    # held on every waiting request), and captures when next seen without a
    # backlog.  See oasr/engine/offline_graph.py, "Not while a backlog waits".
    offline_graph_defer_when_backlogged: bool = True
    # Lazy mode only: capture these batch widths at every frame bucket up to
    # ``offline_graph_prewarm_seconds`` of audio at construction, so no live
    # request pays a capture (~30-40 ms on its batch); the rest still capture
    # lazily.  ``None`` (default) captures everything lazily.  Costs start-up
    # time and graph-pool memory: roughly 55 frame buckets per width for 35 s
    # at 10 ms frames.
    offline_graph_prewarm_batches: Optional[List[int]] = None
    # Seconds of audio a start-up capture covers: the lazy pre-warm above, and
    # the ``"startup"`` plan's frame ladder (explicit ``offline_graph_frame_buckets``
    # are captured as given).  A longer batch runs eager.
    offline_graph_prewarm_seconds: float = 35.0
    # When the offline forward is captured.  ``"lazy"`` (default): a shape the
    # first time traffic brings it.  ``"startup"`` (``oasr-server``'s default in
    # offline mode): every shape of the plan -- the batch buckets (unless
    # configured, powers of two and the widths half-way between, to 64) x the
    # frame buckets to ``offline_graph_prewarm_seconds`` -- at construction, and
    # never at run time.  A batch pads up to the nearest captured shape; one
    # wider than the widest bucket or longer than the longest runs eager, and so
    # does a planned shape memory could not hold, each counted.  The graph pool
    # is then fixed from the first request.  See oasr/engine/offline_graph.py.
    offline_graph_capture: str = "lazy"
    # Explicit time-axis buckets, in feature frames (100 per second at the usual
    # 10 ms hop), replacing the ``offline_graph_frame_granularity`` ladder up to
    # ``offline_graph_max_frames``: a batch pads up to the smallest bucket that
    # holds its longest row, and one longer than the largest runs eager
    # unpadded.  Fewer buckets mean fewer captures and more padded compute.
    # Ignored by a fixed-window frontend, whose encoder takes one width.
    offline_graph_frame_buckets: Optional[List[int]] = None
    # A batch narrower than its graph bucket replays it only while the bucket
    # holds at most this many frames (bucket width x padded length); a larger
    # one runs eager at its own width, counted as ``fallback_padding``.  A batch
    # exactly as wide as its bucket always replays.  ``None`` (default) replays
    # any padding.  For a sparse width ladder: alone, a U2++ / H100 forward is
    # GPU-bound past ~57k frames, where 49 rows replayed at 64 took 1.26x eager
    # at 49.  Under the default ladder and padding guard it changed nothing
    # measurable -- in the engine eager also costs the host ~7 ms per forward,
    # which the step loop needs -- and where a forward turns GPU-bound depends
    # on the model and the GPU, so no frame count is a safe default.
    offline_graph_max_padded_frames: Optional[int] = None

    # Feature extraction
    feature_config: Optional[FeatureConfig] = None

    # Voice activity detection.  One field, one sub-config, the way
    # ``feature_config`` is — not a dozen flat knobs.  ``None`` is exactly
    # ``VadConfig(mode="off")``: nothing runs, and every transcript stays
    # byte-identical.  Which detector runs is a registry selector
    # (``vad.backend``), so adding one needs no field here.
    vad: Optional[VadConfig] = None

    # CTC kernel implementation; ``ctc_wfst`` requires ``fst_path``.
    decoder_type: str = "ctc_cuda"
    ctc_decoder_config: Optional[GpuDecoderConfig] = None
    wfst_decoder_config: Optional[DecoderConfig] = None
    fst_path: Optional[str] = None

    # Decode family.  ``None`` uses the model default; explicit values must be a
    # declared model capability.
    decode_method: Optional[str] = None

    # Per-family knobs validated by the active strategy's ``options_cls``.
    decode_options: Dict[str, Any] = field(default_factory=dict)

    # CTC+AED rescoring weights.  ``None`` uses the checkpoint's trained reverse
    # weight; zero skips the reverse pass.
    rescoring_ctc_weight: float = 0.5
    rescoring_reverse_weight: Optional[float] = None

    # Transducer safety cap on non-blank emissions per encoder frame.
    transducer_max_sym_per_frame: int = 10

    # Incremental-AR work and admission caps.  ``max_decode_slots=None`` uses
    # ``max_batch_size``; frame-synchronous strategies ignore both.
    decode_steps_per_tick: int = 32
    max_decode_slots: Optional[int] = None
    # Total decoder-KV budget for in-flight AR requests.  ``None`` derives it
    # from free memory; ``0`` disables byte budgeting.  A request-count cap alone
    # cannot bound KV memory because row position budgets differ.
    decode_kv_budget_gib: Optional[float] = None

    # Recycle the oldest streaming KV block at capacity instead of terminating.
    # Disabled by default because eviction shortens the attention span.
    recycle_streaming_history: bool = False

    # Split overlong fixed-window inputs into windows of at most one window,
    # each cut in a pause, and stitch the parallel window results.  ``None``
    # (the default) turns it on exactly where it applies: for a frontend with a
    # fixed window (Whisper's 30 s, shared by Qwen2-Audio), where a longer file
    # was otherwise refused.  ``False`` keeps that refusal; ``True`` asks for it
    # by name and warns on a frontend that has no window to split by.
    long_form: Optional[bool] = None
    # Deprecated and ignored.  Windows used to share this much audio, so the
    # stitcher could drop the words the next one repeated.  They are now cut in
    # pauses and share none: a window that starts or ends mid-word is what made
    # Whisper drop whole windows, and overlapping pause cuts measured worse.
    long_form_overlap_seconds: Optional[float] = None
    # AR decode time cap per tick.  It prevents new steps after the deadline but
    # cannot preempt one, so the effective bound is this value plus one step.
    # ``0`` disables the time cap.
    max_tick_ms: float = 25.0
    # Hold AR arrivals briefly to share one encoder/prefill pass.  This trades up
    # to one window of first-token latency for less setup work.
    decode_admit_window_ms: float = 0.0

    # AR generation length cap (per request), read by incremental strategies.
    max_new_tokens: int = 448

    # Speech-LLM user prompt (``decode_method="llm"``): text placed in the
    # checkpoint's chat template next to the audio.  ``None`` uses the model
    # config's ``default_user_prompt``.
    llm_prompt: Optional[str] = None

    # Emit streaming partials every N decode steps.  ``<=0`` disables interim
    # readbacks without stopping decode-state advancement.
    partial_decode_interval: int = 1
    # Issue partial readbacks asynchronously and emit the previous result.  This
    # removes a blocking sync but adds one-chunk lag; final output is unchanged.
    overlap_partial_readback: bool = False

    # Detokenization
    sentencepiece_model: Optional[str] = None
    unit_table: Optional[str] = None

    # Legacy feature pipelines expect int16-scale samples, while audio loaders
    # return normalized floats.  A checkpoint FeatureSpec overrides this default
    # when its frontend was trained on normalized waveforms.
    audio_scale: float = 32768.0

    # Maximum request duration eligible for page-locked input memory.  Longer
    # requests use ordinary heap memory; ``0`` disables pinned allocation.
    max_pinned_audio_seconds: float = 300.0
    # Ceiling on page-locked request audio held at once, across every request.
    # Past it a request gets ordinary heap memory, as one past the per-request
    # cap does.  Page-locked memory is process-global and PyTorch's host cache
    # keeps every block it frees, so without this a burst of long requests
    # pinned up to the per-request cap times the concurrency for the life of the
    # process.  An idle engine also returns the cache's pages when it holds more
    # than this cap could need.  3600 s is ~230 MB at 16 kHz.
    max_pinned_audio_total_seconds: float = 3600.0

    # Kernel-selection tuning at construction; see TuningConfig.
    tuning: Any = None

    # Online quantization of the model's GEMM layers; see QuantizationConfig.
    # ``None`` follows the checkpoint (a quantized checkpoint stays quantized).
    quantization: Any = None

    _model_config: Optional[BaseModelConfig] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        # Accept a plain mapping (the Rust front-end passes one) so a serialized
        # engine config round-trips without the caller importing VadConfig.
        self.vad = VadConfig.coerce(self.vad)
        self.tuning = TuningConfig.coerce(self.tuning)
        self.quantization = QuantizationConfig.coerce(self.quantization)
        # Every field's type and range, before anything below compares one and
        # long before a weight is loaded (config_rules.py).  The checks that
        # follow relate fields to each other, or say more than a range can.
        self.dtype = coerce_dtype(self.dtype)
        validate_fields(self)
        if self.service_mode not in ("auto", "streaming", "offline"):
            raise ValueError(
                "service_mode must be 'auto', 'streaming' or 'offline', got "
                f"{self.service_mode!r}"
            )
        if self.decoder_type not in ("ctc_cuda", "ctc_wfst"):
            raise ValueError(
                f"decoder_type must be 'ctc_cuda' or 'ctc_wfst', got "
                f"{self.decoder_type!r}. CPU decoders are no longer exposed "
                "through the engine; use the standalone oasr.decode API for those."
            )
        if self.max_batch_frames is not None and self.max_batch_frames < 1:
            raise ValueError(
                f"max_batch_frames must be a positive int or None, got "
                f"{self.max_batch_frames!r}"
            )
        backlogged = self.max_offline_pad_ratio_backlogged
        if backlogged is not None and not backlogged >= 1.0:
            # Below 1 no batch of two qualifies: padded >= useful always.
            raise ValueError(
                f"max_offline_pad_ratio_backlogged must be >= 1.0 or None, got {backlogged!r}"
            )
        padded = self.offline_graph_max_padded_frames
        if padded is not None and padded < 1:
            raise ValueError(
                f"offline_graph_max_padded_frames must be a positive int or None, got {padded!r}"
            )
        free = self.offline_backlog_pad_free_frames
        if free is not None and free < 1:
            raise ValueError(
                f"offline_backlog_pad_free_frames must be a positive int or None, got {free!r}"
            )
        if self.offline_backlog_requests < 1:
            raise ValueError(
                f"offline_backlog_requests must be >= 1, got {self.offline_backlog_requests!r}"
            )
        if self.transducer_max_sym_per_frame < 1:
            raise ValueError(
                f"transducer_max_sym_per_frame must be >= 1, got "
                f"{self.transducer_max_sym_per_frame!r}"
            )
        if self.decode_steps_per_tick < 1:
            raise ValueError(
                f"decode_steps_per_tick must be >= 1, got {self.decode_steps_per_tick!r}"
            )
        if self.long_form_overlap_seconds is not None:
            # Both: a server's operator reads the log, and a program that
            # builds the config is shown the warning where it does.
            logger.warning(
                "long_form_overlap_seconds=%r is deprecated and ignored: long-form "
                "windows are cut in pauses and share no audio",
                self.long_form_overlap_seconds,
            )
            warn_deprecated("oasr.EngineConfig.long_form_overlap_seconds", stacklevel=3)
        if self.decode_kv_budget_gib is not None and self.decode_kv_budget_gib < 0:
            raise ValueError(
                "decode_kv_budget_gib must be > 0, 0 (disabled) or None "
                f"(derive from VRAM), got {self.decode_kv_budget_gib!r}"
            )
        if self.max_num_blocks is not None and self.max_num_blocks < 1:
            raise ValueError(
                "max_num_blocks must be a positive int or None (derive from "
                f"VRAM), got {self.max_num_blocks!r}"
            )
        if not 0.0 < self.gpu_memory_utilization <= 1.0:
            raise ValueError(
                "gpu_memory_utilization must be in (0, 1], got " f"{self.gpu_memory_utilization!r}"
            )
        if self.max_decode_slots is not None and self.max_decode_slots < 1:
            raise ValueError(
                f"max_decode_slots must be a positive int or None, got "
                f"{self.max_decode_slots!r}"
            )
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens!r}")
        if self.max_tick_ms < 0:
            raise ValueError(f"max_tick_ms must be >= 0 (0 disables), got {self.max_tick_ms!r}")
        if self.decode_admit_window_ms < 0:
            raise ValueError(
                "decode_admit_window_ms must be >= 0 (0 disables), got "
                f"{self.decode_admit_window_ms!r}"
            )
        if self.enable_sequence_packing:
            # "auto" is checked again by the engine, once it has resolved.
            if self.service_mode == "streaming":
                raise ValueError("enable_sequence_packing requires service_mode='offline'")
            if self.max_packed_frames < 1:
                raise ValueError(
                    f"max_packed_frames must be a positive int, got " f"{self.max_packed_frames!r}"
                )
        # Track which of the checkpoint-derivable fields the caller set
        # explicitly, so a converter-emitted FeatureSpec / TokenizerSpec can
        # fill the defaults without overriding a deliberate choice (the engine
        # warns loudly when an explicit value disagrees with the spec).
        # ``audio_scale`` counts as explicit only when it differs from the
        # class default; setting the default is indistinguishable from omission.
        self._audio_scale_explicit = self.audio_scale != 32768.0
        self._feature_config_explicit = self.feature_config is not None
        self._unit_table_explicit = self.unit_table is not None
        if self.feature_config is None:
            self.feature_config = FeatureConfig(dither=0.0)
        # ``ctc_decoder_config`` / ``wfst_decoder_config`` are deliberately left
        # ``None`` here.  They are **CTC-family** options and are built by the
        # CTC strategies' ``options_cls`` factories, so other decode families do
        # not construct configs they never read.  Access them through
        # ``strategy.options.decoder_config``.
        if self.preferred_batch_size is not None:
            cleaned = sorted({int(v) for v in self.preferred_batch_size})
            if not cleaned:
                raise ValueError(
                    "preferred_batch_size must contain at least one value, " "or be None to disable"
                )
            if cleaned[0] < 1:
                raise ValueError(f"preferred_batch_size values must be >= 1, got {cleaned}")
            if cleaned[-1] > self.max_batch_size:
                raise ValueError(
                    f"preferred_batch_size values must be <= max_batch_size "
                    f"({self.max_batch_size}); got {cleaned}"
                )
            self.preferred_batch_size = cleaned
            # Default feature graph buckets to the preferred set so the two
            # caches share one ladder; explicit override still wins.
            if self.feature_graph_batch_buckets is None:
                self.feature_graph_batch_buckets = list(cleaned)

        if self.streaming_graph_max_shapes < 1:
            raise ValueError(
                f"streaming_graph_max_shapes must be >= 1, got "
                f"{self.streaming_graph_max_shapes!r}"
            )
        if self.streaming_graph_cache_growth < 1.0:
            raise ValueError(
                f"streaming_graph_cache_growth must be >= 1.0 (1.0 = legacy flat "
                f"rounding), got {self.streaming_graph_cache_growth!r}"
            )
        if self.streaming_graph_batch_ladder is not None:
            rungs = sorted({int(v) for v in self.streaming_graph_batch_ladder})
            if not rungs or rungs[0] < 1:
                raise ValueError(f"streaming_graph_batch_ladder values must be >= 1, got {rungs}")
            if rungs[-1] > self.max_batch_size:
                raise ValueError(
                    f"streaming_graph_batch_ladder values must be <= max_batch_size "
                    f"({self.max_batch_size}), got {rungs}"
                )
            self.streaming_graph_batch_ladder = rungs

        if self.offline_graph_frame_granularity < 1:
            raise ValueError(
                f"offline_graph_frame_granularity must be >= 1, got "
                f"{self.offline_graph_frame_granularity!r}"
            )
        if self.offline_graph_max_frames < self.offline_graph_frame_granularity:
            raise ValueError(
                f"offline_graph_max_frames ({self.offline_graph_max_frames}) must be "
                f">= offline_graph_frame_granularity "
                f"({self.offline_graph_frame_granularity})"
            )
        if self.torch_num_threads is not None and int(self.torch_num_threads) < 1:
            raise ValueError(f"torch_num_threads must be >= 1, got {self.torch_num_threads!r}")
        if self.offline_graph_prewarm_batches is not None:
            bad = [
                b
                for b in self.offline_graph_prewarm_batches
                if not 1 <= int(b) <= self.max_batch_size
            ]
            if bad:
                raise ValueError(
                    f"offline_graph_prewarm_batches values must be in [1, max_batch_size="
                    f"{self.max_batch_size}], got {bad}"
                )
        if self.offline_graph_capture not in ("lazy", "startup"):
            raise ValueError(
                f"offline_graph_capture must be 'lazy' or 'startup', got "
                f"{self.offline_graph_capture!r}"
            )
        if self.offline_graph_capture == "startup" and self.offline_graph_prewarm_batches:
            raise ValueError(
                "offline_graph_prewarm_batches is a partial pre-warm for lazy capture; "
                "offline_graph_capture='startup' captures every batch bucket "
                "(offline_graph_batch_buckets) at every frame bucket instead"
            )
        if self.offline_graph_frame_buckets is not None:
            frames = sorted({int(v) for v in self.offline_graph_frame_buckets})
            if not frames or frames[0] < 1:
                raise ValueError(
                    f"offline_graph_frame_buckets must be a non-empty list of frame counts "
                    f">= 1, got {self.offline_graph_frame_buckets!r}"
                )
            self.offline_graph_frame_buckets = frames
        if self.offline_graph_capture_after < 1:
            raise ValueError(
                f"offline_graph_capture_after must be >= 1, got "
                f"{self.offline_graph_capture_after!r}"
            )
        if self.offline_graph_max_captures < 1:
            raise ValueError(
                f"offline_graph_max_captures must be >= 1, got "
                f"{self.offline_graph_max_captures!r}"
            )
        if self.offline_graph_batch_buckets is not None:
            buckets = sorted({int(v) for v in self.offline_graph_batch_buckets})
            if not buckets or buckets[0] < 1:
                raise ValueError(f"offline_graph_batch_buckets values must be >= 1, got {buckets}")
            if buckets[-1] > self.max_batch_size:
                raise ValueError(
                    f"offline_graph_batch_buckets values must be <= max_batch_size "
                    f"({self.max_batch_size}), got {buckets}"
                )
            self.offline_graph_batch_buckets = buckets
        # Auto-detect the unit table from checkpoint dir.
        # Deprecated fallback: when the checkpoint conversion emits a
        # TokenizerSpec (WeNet / icefall / native all do), the engine builds the
        # tokenizer from the spec and the sniffed path is ignored.
        # A ``*.model`` is not looked for: ``sentencepiece_model`` decodes, so it
        # holds only what the caller named.
        if self.ckpt_dir and os.path.isdir(self.ckpt_dir):
            if self.unit_table is None:
                for fname in ("units.txt", "words.txt"):
                    candidate = os.path.join(self.ckpt_dir, fname)
                    if os.path.exists(candidate):
                        self.unit_table = candidate
                        break

    # ------------------------------------------------------------------
    # Subsampling constants for Conv2dSubsampling (4× with right_context=6)
    # ------------------------------------------------------------------

    # These geometry properties retain legacy defaults so a standalone
    # ``EngineConfig`` stays usable.  The
    # engine **overrides** them after loading the model (``ASREngine`` sets
    # ``_*_override`` from ``model.encoder`` / the streaming backend) so they
    # reflect the loaded architecture's streaming geometry.

    @property
    def subsampling_rate(self) -> int:
        """Total temporal subsampling factor (input frames per encoder frame)."""
        ov = getattr(self, "_subsampling_rate_override", None)
        return ov if ov is not None else 4

    @property
    def right_context(self) -> int:
        """Future input frames the subsampling needs beyond one chunk."""
        ov = getattr(self, "_right_context_override", None)
        return ov if ov is not None else 6

    @property
    def decoding_window(self) -> int:
        """Input feature frames consumed per encoder chunk.

        Default (Conformer): ``(chunk_size - 1) * subsampling_rate +
        right_context + 1``.  Overridden by the engine from the streaming
        backend (e.g. Zipformer's non-overlapping stateful window).
        """
        ov = getattr(self, "_decoding_window_override", None)
        if ov is not None:
            return ov
        return (self.chunk_size - 1) * self.subsampling_rate + self.right_context + 1

    @property
    def stride(self) -> int:
        """Feature frame stride between consecutive chunk windows."""
        ov = getattr(self, "_stride_override", None)
        if ov is not None:
            return ov
        return self.subsampling_rate * self.chunk_size

    # ------------------------------------------------------------------
    # CacheConfig builder
    # ------------------------------------------------------------------

    def streaming_cache_geometry(self, cache_spec: Optional[CacheSpec]) -> Tuple[int, int]:
        """``(block_size_frames, num_left_chunks)`` the streaming pool is built with.

        This config's own values, unless the encoder declares a trained attention
        window.  A trained window is not a knob: how much history the model may
        attend to is baked into its mask, so the retained cache comes from the
        model rather than from ``EngineConfig``.  One page per chunk keeps
        eviction aligned with the trained chunk grid, and the retained window is
        rounded *up* — any excess is masked by the encoder's own
        ``chunked_limited`` bias, which it builds regardless.

        One definition for everything that sizes the pool: :meth:`build_cache_config`
        builds it, and ``ASREngine`` sizes ``max_num_blocks`` from free VRAM
        before that.  Sized from the config's raw values instead, the derived
        pool was ~100x what a windowed stream retains, and priced each page at
        ``block_size_frames`` while the pool paged by ``chunk_size``.

        Without a window the same two rules hold, because the cache manager
        applies them either way:

        * **A page per chunk.**  ``prepare_chunks_batched`` allocates one page
          per chunk, while K/V is written at the stream's frame offset.  A page
          wider than the chunk is therefore half-written when the next one is
          allocated, and once eviction runs (bounded or recycled history) the
          retained ``cache_seqlens`` spans pages nothing wrote: the stream
          attends to stale pool memory -- another stream's K/V -- in place of its
          own history.  ``block_size_frames`` is an upper bound on the page.
        * **The cap counts the current chunk.**  Eviction runs before the
          chunk's page is allocated, so a forward sees ``max_logical_blocks - 1``
          pages of history.  ``num_left_chunks`` is the number of *past* chunks
          (WeNet's ``num_decoding_left_chunks``, and what the docs promise), so
          the cache keeps one more -- as the windowed branch's ``+ 1`` does.
        """
        window = None if cache_spec is None else cache_spec.fixed_attention_window
        if window is None:
            left = int(self.num_left_chunks)
            page = min(int(self.block_size_frames), int(self.chunk_size))
            return page, (left + 1 if left >= 0 else left)
        return int(self.chunk_size), -(-int(window) // int(self.chunk_size)) + 1  # ceil + current

    def build_cache_config(self, cache_spec: CacheSpec) -> CacheConfig:
        """Derive a :class:`CacheConfig` from a model's :class:`CacheSpec`.

        Parameters
        ----------
        cache_spec : CacheSpec
            Architecture-agnostic cache descriptor, e.g. ``model.cache_spec``
            (live model) or ``model_config.cache_spec`` (config object).

        Raises
        ------
        ValueError
            When ``max_num_blocks`` is still ``None``.  ``None`` means "derive
            from VRAM", which :class:`~oasr.engine.engine.ASREngine` resolves
            before it gets here; reaching this point unresolved means the caller
            asked for a pool on a device with no VRAM to measure.
        """
        if self.max_num_blocks is None:
            raise ValueError(
                "max_num_blocks=None means 'derive from free VRAM', which needs "
                "a CUDA device (ASREngine resolves it at construction). Set an "
                "explicit block count to build a cache config directly."
            )
        block_size, num_left_chunks = self.streaming_cache_geometry(cache_spec)
        window = cache_spec.fixed_attention_window
        prefill = window is not None
        if window is not None:
            if self.num_left_chunks != -1:
                logger.warning(
                    "num_left_chunks=%d ignored: this encoder declares a trained "
                    "attention window of %d frames, so the retained cache is "
                    "derived (%d chunks of %d frames)",
                    self.num_left_chunks,
                    window,
                    num_left_chunks,
                    self.chunk_size,
                )
        return CacheConfig(
            num_layers=cache_spec.num_layers,
            n_kv_head=cache_spec.n_kv_head,
            head_dim=cache_spec.head_dim,
            hidden_dim=cache_spec.hidden_dim,
            kernel_size=cache_spec.conv_kernel_size,
            stream_states=tuple(cache_spec.stream_states),
            prefill_kv_window=prefill,
            chunk_size=self.chunk_size,
            num_left_chunks=num_left_chunks,
            recycle_streaming_history=self.recycle_streaming_history,
            block_size_frames=block_size,
            max_num_blocks=self.max_num_blocks,
            max_blocks_per_seq=self.max_blocks_per_seq,
            max_batch_size=self.max_batch_size,
            device=torch.device(self.device),
            dtype=self.dtype,
        )
