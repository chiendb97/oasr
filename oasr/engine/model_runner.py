# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Model execution + streaming cache lifecycle for the ASR engine.

``ModelRunner`` owns the offline forward path and delegates all streaming work
to a pluggable :class:`~oasr.engine.streaming_backend.StreamingEncoderBackend`
(selected from ``model.encoder.streaming_kind``).  This keeps the runner
architecture-agnostic: Conformer-style encoders use the paged-KV backend,
Zipformer-style encoders use the stateful backend, and new streaming runtimes
plug in without touching the runner or the executors.
"""

from __future__ import annotations

import contextlib
import logging
from typing import (
    Any,
    Callable,
    ContextManager,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch

from oasr.cache import BlockPool, CacheConfig, StreamContext
from oasr.models.base import BaseAsrModel

from .config import EngineConfig
from .offline_graph import (
    ENCODE,
    FUSED,
    STARTUP_WIDEST_BUCKET,
    GraphedOfflineForward,
    resolve_batch_buckets,
)
from .packed_graph import PackedOfflineGraphs
from .request import Request
from .streaming_backend import StreamingEncoderBackend, build_streaming_backend

logger = logging.getLogger(__name__)


def packs_offline(config: Any, encoder: Any, consumes: str, incremental: bool = False) -> bool:
    """Whether an engine runs its offline micro-batches as packed rows.

    It was asked to, its encoder can, and its decode family reads one tensor of
    the forward in one shot: the head's log-probs, or the hidden states.  A family
    that reads both, or that prefills a decoder from the hidden states over
    several ticks (``incremental``), takes the padded forward.
    """
    return bool(
        getattr(config, "enable_sequence_packing", False)
        and (consumes == "log_probs" or (consumes == "hidden" and not incremental))
        and getattr(encoder, "supports_packing", False)
    )


class ModelRunner:
    """Wraps a :class:`~oasr.models.base.BaseAsrModel` execution.

    Provides the offline batch forward (``forward_offline`` /
    ``forward_offline_packed``) and delegates the streaming step
    (``allocate_stream`` / ``free_stream`` / ``forward_streaming_step`` /
    ``prewarm_encoder_graphs``) to a :class:`StreamingEncoderBackend`.

    Parameters
    ----------
    model : BaseAsrModel
        Loaded model already moved to the target device in eval mode.
    config : EngineConfig
        Engine configuration.
    cache_config : CacheConfig or None
        Cache configuration derived from the model; ``None`` for an offline-only
        encoder, which has no streaming cache to size.
    """

    def __init__(
        self,
        model: BaseAsrModel,
        config: EngineConfig,
        cache_config: Optional[CacheConfig],
        *,
        graph_pool: Optional[Tuple[int, int]] = None,
        consumes: str = "log_probs",
        incremental: bool = False,
    ) -> None:
        self._model = model
        self._config = config
        self._cache_config = cache_config
        #: Feature frames the padded offline forwards ran, padding included:
        #: rows x the time axis each one was actually issued at, after the
        #: graph cache bucketed it (a replay also pads the batch axis).  Host
        #: integers from tensor shapes, never a device read.  The packed
        #: forward is not counted here; its caller knows its valid frames.
        self.offline_encoded_frames = 0
        #: Whether the offline forward is the packed one (:func:`packs_offline`).
        self._packs = packs_offline(config, model.encoder, consumes, incremental)

        # Pick the streaming runtime from the encoder's declared cache model.
        # ``consumes`` (the active decode strategy's declared input) routes the
        # backend's per-chunk forward: fused head vs. raw hidden states.
        #
        # ``service_mode`` pins the engine to one executor for its lifetime and
        # mismatched requests are rejected at admission, so an offline engine can
        # never reach a streaming forward — building the real backend would hold the
        # paged KV pool plus CNN-cache tensors for nothing.  ``NoStreamingBackend``
        # allocates nothing and raises with an
        # actionable message if a streaming path is somehow reached.
        streaming_kind = model.encoder.streaming_kind
        if config.service_mode == "offline":
            streaming_kind = "none"
        self._streaming_backend: StreamingEncoderBackend = build_streaming_backend(
            streaming_kind,
            model,
            config,
            cache_config,
            graph_pool=graph_pool,
            consumes=consumes,
        )

        # Offline forward capture.  Deliberately **not** handed ``graph_pool``:
        # each capture family owns its own pool, because sharing one across
        # families once put a feature graph's output at the same device address
        # as the encoder graph's and a replay clobbered the other's result.
        # Within this cache the pool is still shared across shape buckets.  A
        # packing engine captures the packed forward instead, keyed by token
        # bucket; it never runs the padded one, so it builds no padded cache.
        self._offline_graphs: Optional[GraphedOfflineForward] = None
        self._packed_graphs: Optional[PackedOfflineGraphs] = None
        if config.use_cuda_graphs and config.use_offline_cuda_graphs:
            device = torch.device(config.device)
            if device.type == "cuda" and self._packs:
                self._packed_graphs = PackedOfflineGraphs(
                    model=model,
                    device=device,
                    max_tokens=config.max_packed_frames,
                    max_rows=config.max_batch_size,
                    max_frames=config.offline_graph_max_frames,
                    capture_mode=getattr(config, "offline_graph_capture", "lazy"),
                    max_captures=config.offline_graph_max_captures,
                    capture_after=config.offline_graph_capture_after,
                    evict_lru=config.offline_graph_evict,
                    encoder_only=consumes == "hidden",
                )
            elif device.type == "cuda":
                # A fixed-window frontend (``whisper_logmel``, shared by
                # Qwen2-Audio) already pads *and trims* every utterance to one
                # width, so there is nothing to bucket -- and rounding it up is
                # not merely wasteful but wrong: the encoder discards the real
                # lengths (``WhisperEncoder.forward`` does ``del xs_lens``) and
                # its positional embedding is cut for exactly that width, so a
                # 3000 -> 3008 pad returns an empty transcript rather than an
                # error.  Granularity 1 makes the key exact, which for a fixed
                # window is a single T, and makes ``pad_time`` a no-op.
                fcfg = getattr(config, "feature_config", None)
                fixed = getattr(fcfg, "fixed_window_frames", None) if fcfg else None
                granularity = 1 if fixed else config.offline_graph_frame_granularity
                frame_buckets = getattr(config, "offline_graph_frame_buckets", None)
                if fixed and frame_buckets:
                    logger.warning(
                        "offline_graph_frame_buckets %s ignored: the %d-frame fixed-window "
                        "frontend's encoder takes exactly that width, so it is the one bucket",
                        frame_buckets,
                        int(fixed),
                    )
                    frame_buckets = None
                mode = getattr(config, "offline_graph_capture", "lazy")
                self._offline_graphs = GraphedOfflineForward(
                    device=device,
                    batch_buckets=resolve_batch_buckets(
                        config,
                        widest=STARTUP_WIDEST_BUCKET if mode == "startup" else None,
                        dense=mode == "startup",
                    ),
                    frame_granularity=granularity,
                    max_frames=max(config.offline_graph_max_frames, int(fixed) if fixed else 0),
                    max_captures=config.offline_graph_max_captures,
                    capture_after=config.offline_graph_capture_after,
                    evict_lru=config.offline_graph_evict,
                    frame_buckets=frame_buckets,
                    capture_mode=mode,
                    max_padded_frames=config.offline_graph_max_padded_frames,
                )

    # ------------------------------------------------------------------
    # Introspection / delegation helpers
    # ------------------------------------------------------------------

    @property
    def streaming_backend(self) -> StreamingEncoderBackend:
        """The active streaming-encoder backend."""
        return self._streaming_backend

    @property
    def packs_offline(self) -> bool:
        """Whether the offline forward is a packed one (:func:`packs_offline`)."""
        return self._packs

    @property
    def offline_graphs(self) -> Optional[Union[GraphedOfflineForward, PackedOfflineGraphs]]:
        """The offline forward graph cache, or ``None`` when capture is off.

        The packed one (:class:`PackedOfflineGraphs`) when the offline forward
        is packed, else the padded one; both report the same :meth:`stats`.
        """
        if self._packed_graphs is not None:
            return self._packed_graphs
        return self._offline_graphs

    def deferring_offline_captures(self, defer: bool) -> ContextManager[None]:
        """Run shapes with no offline capture yet eagerly within, when ``defer``.

        See :meth:`GraphedOfflineForward.deferring`.  A no-op without the cache.
        """
        cache = self.offline_graphs
        if cache is None:
            return contextlib.nullcontext()
        return cache.deferring(defer)

    def recover_capture_state(self) -> None:
        """Undo an aborted capture's process-global damage across every cache."""
        cache = self.offline_graphs
        if cache is not None:
            cache.recover_after_failed_capture()
        self._streaming_backend.recover_capture_state()

    def release_graphs(self) -> None:
        """Free every CUDA-graph pool the runner and its backend hold."""
        cache = self.offline_graphs
        if cache is not None:
            cache.release()
        self._streaming_backend.release_graphs()

    @property
    def decoding_window(self) -> int:
        """Input feature frames consumed per encoder chunk (from the backend)."""
        return self._streaming_backend.decoding_window

    @property
    def stride(self) -> int:
        """Feature-frame stride between consecutive chunk windows."""
        return self._streaming_backend.stride

    @property
    def _block_pool(self) -> Optional[BlockPool]:
        """Paged block pool, if the backend has one (used by memory tests)."""
        return getattr(self._streaming_backend, "block_pool", None)

    # ------------------------------------------------------------------
    # Offline forward
    # ------------------------------------------------------------------

    def _offline(
        self,
        name: str,
        fn: Callable[..., Tuple[torch.Tensor, torch.Tensor]],
        features: torch.Tensor,
        lengths: torch.Tensor,
        conditioning: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run one offline forward, graph-served when its shape buckets.

        The time-axis padding is applied **before** the branch, so the captured
        and the eager path are handed the identical tensor and cannot disagree.
        An encoder that is sensitive to trailing padding — both shipped ones are,
        by ~2.5e-1 in bf16 — would otherwise decode an utterance differently
        depending on whether its shape was captured, with a fallback to eager as
        the silent trigger.  See :meth:`GraphedOfflineForward.pad_time`.

        ``conditioning`` (per-row tensors from
        :meth:`~oasr.models.base.BaseAsrModel.encoder_conditioning`) runs eager,
        padded the same way: a graph is keyed on ``(B, T)`` alone, so a captured
        one would replay the values it was captured with.
        """
        cache = self._offline_graphs
        rows, frames = int(features.size(0)), int(features.size(1))
        if conditioning:
            if cache is not None:
                features, lengths = cache.pad_time(features, lengths)
            self.offline_encoded_frames += rows * int(features.size(1))
            return fn(features, lengths, **conditioning)
        if cache is None:
            self.offline_encoded_frames += rows * frames
            return fn(features, lengths)
        served = cache.run(name, fn, features, lengths)
        if served is not None:
            # The captured path pads inside its own static buffer, so the
            # bucket-width tensor is never materialised twice.
            self.offline_encoded_frames += cache.replayed_frames(rows, frames)
            return served
        features, lengths = cache.pad_time(features, lengths)
        self.offline_encoded_frames += rows * int(features.size(1))
        return fn(features, lengths)

    @torch.no_grad()
    def forward_offline(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
        conditioning: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run a batched offline forward pass.

        Parameters
        ----------
        features : Tensor
            ``(B, T, F)`` padded feature tensor on the model device.
        lengths : Tensor
            ``(B,)`` valid feature frame counts.
        conditioning : mapping, optional
            Per-row encoder conditioning (see :meth:`_offline`).

        Returns
        -------
        log_probs : Tensor
            ``(B, T_out, vocab_size)`` log-softmax probabilities.
        output_lengths : Tensor
            ``(B,)`` int32 valid encoder output frame counts.

        Served from the CUDA-Graph cache when this ``(B, T)`` buckets to a
        captured shape; otherwise run eagerly, which the cache counts.
        """
        return self._offline(FUSED, self._model.forward_offline, features, lengths, conditioning)

    @torch.no_grad()
    def encode_offline_packed(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
        host_lengths: Optional[Sequence[int]] = None,
        conditioning: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """:meth:`encode_offline` by the packed forward, the hidden zero past each length.

        As :meth:`forward_offline_packed`, for a decode family that consumes the
        hidden states; ``conditioning`` is per batch row, and runs eager.
        """
        cache = self._packed_graphs
        if cache is not None:
            served = cache.run(features, lengths, host_lengths, conditioning)
            if served is not None:
                return served
        return self._model.encode_offline_packed(
            features, lengths, host_lengths, **(conditioning or {})
        )

    @torch.no_grad()
    def forward_offline_packed(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
        host_lengths: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sequence-packing offline forward: the batch as one gapless row.

        Returns what :meth:`forward_offline` does, the log-probs zero past each
        row's length.  With offline graphs on, the batch runs at its token
        bucket's capacity -- replayed, or eagerly where its graph is missing,
        both the same computation (:class:`PackedOfflineGraphs`) -- and only a
        batch no bucket holds runs the exact packed forward.  ``host_lengths``
        are ``lengths`` on the host, when the caller knows them exactly; without
        them the forward reads ``lengths`` back, which waits for everything
        queued before it.
        """
        cache = self._packed_graphs
        if cache is not None:
            served = cache.run(features, lengths, host_lengths)
            if served is not None:
                return served
        return self._model.forward_offline_packed(features, lengths, host_lengths)

    @torch.no_grad()
    def encode_offline(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
        conditioning: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encoder-only offline forward → ``(hidden (B, T, D), out_lengths)``.

        For autoregressive decode strategies (``consumes == "hidden"``) that own
        their head/decoder (transducer / AED / LLM) instead of the fused CTC head.

        Graph-served on the same terms as :meth:`forward_offline`.  The returned
        hidden is a clone, which matters more here than there: an AR family holds
        it as cross-attention memory for the whole decode, long after later
        replays and captures would have invalidated a pool-backed view.
        """
        return self._offline(ENCODE, self._model.encode_offline, features, lengths, conditioning)

    def prewarm_offline_graphs(
        self,
        batch_sizes: Optional[Sequence[int]],
        max_frames: Optional[int],
        feat_dim: int,
        dtype: torch.dtype,
        encoder_only: bool,
        keep_free_bytes: int = 0,
    ) -> int:
        """Capture ``batch_sizes`` x every frame bucket up to ``max_frames`` ahead of traffic.

        ``None`` for either means all of the cache's buckets: the whole plan, as
        startup capture takes it.  Captured in :meth:`GraphedOfflineForward.plan`
        order.  A fixed-window frontend has one frame width, so only that is
        captured.  Returns the number of shapes captured.

        A packing engine captures token buckets instead: every bucket up to the
        tokens ``batch_sizes`` rows of ``max_frames`` frames give, or the whole
        ladder (:meth:`PackedOfflineGraphs.prewarm`).
        """
        packed = self._packed_graphs
        if packed is not None:
            if not packed.enabled:
                return 0
            up_to = None
            if batch_sizes is not None and max_frames is not None:
                seg = self._model.encoder.packed_extent([int(max_frames)], int(max_frames))
                up_to = max(int(b) for b in batch_sizes) * int(seg.max_seg_len)
            return packed.prewarm(
                int(feat_dim), dtype, up_to=up_to, keep_free_bytes=int(keep_free_bytes)
            )
        cache = self._offline_graphs
        if cache is None or not cache.enabled:
            return 0
        fixed = getattr(getattr(self._config, "feature_config", None), "fixed_window_frames", None)
        shapes = cache.plan(
            batch_sizes,
            up_to=max_frames,
            lengths=[int(fixed)] if fixed else None,
        )
        name, fn = (
            (ENCODE, self._model.encode_offline)
            if encoder_only
            else (FUSED, self._model.forward_offline)
        )
        return cache.prewarm(
            name, fn, int(feat_dim), dtype, shapes, keep_free_bytes=int(keep_free_bytes)
        )

    def encoder_conditioning(
        self, requests: Sequence[Request], device: torch.device
    ) -> Optional[Dict[str, torch.Tensor]]:
        """The batch's per-row encoder conditioning, or ``None`` when every row is default.

        Rows in ``requests`` order, which is the order the features were collated
        in.  A model without the hook conditions nothing.
        """
        hook = getattr(self._model, "encoder_conditioning", None)
        if hook is None:
            return None
        conditioning: Optional[Dict[str, torch.Tensor]] = hook(
            [r.decoding for r in requests], device
        )
        return conditioning

    @torch.no_grad()
    def apply_head(self, hidden: torch.Tensor) -> torch.Tensor:
        """Head forward over pre-computed encoder hidden → ``(B, T, V)`` log-probs.

        Used by the ``consumes == "both"`` offline path (CTC+AED rescoring):
        one :meth:`encode_offline` pass plus this head call yields the hidden
        states *and* the CTC log-probs without a second encoder forward.
        """
        return self._model.head(hidden)

    # ------------------------------------------------------------------
    # Streaming (delegated to the backend)
    # ------------------------------------------------------------------

    def prewarm_encoder_graphs(
        self,
        batch_sizes: Sequence[int],
        cache_t1_buckets: Optional[Sequence[int]] = None,
    ) -> None:
        """Pre-capture any per-shape streaming graphs (backend-specific)."""
        self._streaming_backend.prewarm(batch_sizes, cache_t1_buckets=cache_t1_buckets)

    def allocate_stream(self, request: Request) -> Optional[StreamContext]:
        """Allocate the per-request encoder cache for a streaming request."""
        return self._streaming_backend.allocate(request)

    def allocate_streams(self, requests: Sequence[Request]) -> None:
        """Allocate the encoder caches of a cohort admitted in one tick."""
        self._streaming_backend.allocate_many(requests)

    def free_stream(self, request: Request) -> None:
        """Release the per-request encoder cache for a finished request."""
        self._streaming_backend.free(request)

    def reset_stream(self, request: Request) -> None:
        """Rewind a live stream's encoder cache and frame position (delegated).

        Used at a ``vad.mode="segment"`` turn boundary, where the next chunk the
        encoder sees is **not** the one after the last it saw.
        """
        self._streaming_backend.reset(request)

    def forward_streaming_step(self, requests: List[Request]) -> Dict[str, torch.Tensor]:
        """Run at most one encoder chunk per ready request (delegated)."""
        return self._streaming_backend.forward_step(requests)
