# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""GPU CTC prefix-beam-search decode strategy.

Wraps :func:`~oasr.functionals.ctc_decode.ctc_beam_search_decode` (offline) and a shared
:class:`~oasr.functionals.ctc_decode.GpuStreamingDecoder` (streaming, via
:class:`~oasr.cache.ctc_state.CtcStateCacheManager`).  Owns its per-request beam
state so it works regardless of the encoder's streaming kind (paged Conformer or
stateful Zipformer) — the CTC beam state is decode-side, independent of the
encoder cache.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Dict, List, Optional, Set, Tuple

import torch

from oasr.cache.ctc_state import CtcStateCacheManager
from oasr.functionals.ctc_decode import (
    GpuDecoderConfig,
    GpuDecoderResult,
    PendingCtcDecode,
    ctc_beam_search_decode,
    ctc_beam_search_decode_async,
)
from oasr.utils.nvtx import nvtx_pop, nvtx_push

from ..request import Request, RequestOutput
from .alignment import wants_word_timings
from .base import DecodeStrategy, register_decode_strategy
from .ctc_align import attach_emission_timings
from .options import option, option_factory

if TYPE_CHECKING:
    from ..config import EngineConfig
    from .detokenize import Detokenizer


def _declare_cap(out: RequestOutput, best: List[int], cap: Optional[int]) -> RequestOutput:
    """Mark a final whose best hypothesis filled the token capacity as cut short.

    The beam stops appending at ``max_seq_len`` and keeps scoring, so a full
    hypothesis is a truncated transcript that otherwise reads as complete.  A
    hypothesis of exactly ``cap`` tokens is reported too: the two cannot be told
    apart after the fact, and over-reporting is the safe side.
    """
    if cap is not None and len(best) >= cap and out.finish_reason is None:
        out.finish_reason = "length"
    return out


def stack_rows(rows: List[torch.Tensor]) -> torch.Tensor:
    """``torch.cat(rows, 0)`` for one-row tensors, as a view when it can be one.

    The streaming backend hands each stream a one-row slice of one batched
    encoder output, and decoding concatenated them straight back -- a copy of
    the whole ``(B, T, V)`` log-probs and a launch per tick.  When the rows are
    consecutive rows of one contiguous tensor, in order, the batch already
    exists and this returns a view of it; anything else is concatenated.
    """
    first = rows[0]
    n = len(rows)
    if n == 1:
        return first
    if first.dim() >= 1 and first.size(0) == 1 and first.is_contiguous():
        step = first.stride(0) * first.element_size()
        base = first.data_ptr()
        storage = first.untyped_storage().data_ptr()
        if all(
            r.shape == first.shape
            and r.stride() == first.stride()
            and r.dtype == first.dtype
            and r.untyped_storage().data_ptr() == storage
            and r.data_ptr() == base + k * step
            for k, r in enumerate(rows)
        ):
            return first.as_strided((n, *first.shape[1:]), first.stride())
    return torch.cat(rows, dim=0)


@dataclass(frozen=True)
class CtcGpuOptions:
    """Options for ``decoder_type="ctc_cuda"``.

    ``decoder_config`` is built lazily by the factory, so an engine running a
    non-CTC family never constructs a beam config it will not read — that
    instantiation used to happen in ``EngineConfig.__post_init__`` for *every*
    engine, Whisper and speech-LLM included.
    """

    decoder_config: GpuDecoderConfig = option_factory(
        GpuDecoderConfig,
        legacy="ctc_decoder_config",
        doc="GPU prefix-beam-search config (beam_size, blank_id, ...).",
    )

    side_stream: bool = option(
        True,
        doc=(
            "Issue a queued offline beam search on a side stream, so it runs beside "
            "the next batch's encoder rather than in front of it: the search keeps "
            "one CTA per row for the whole decode and leaves the rest of the GPU "
            "idle.  False keeps it on the forward's stream."
        ),
    )


@register_decode_strategy("ctc_cuda")
class CtcGpuDecodeStrategy(DecodeStrategy):
    """CTC decoding on the GPU (prefix beam search)."""

    decode_type: ClassVar[str] = "ctc"
    consumes: ClassVar[str] = "log_probs"
    options_cls: ClassVar[type] = CtcGpuOptions
    speech_activity_kind: ClassVar[str] = "ctc_blank"

    def speech_activity_kwargs(self) -> Dict[str, Any]:
        """The blank id, which is where this family's speech signal lives."""
        return {"blank_id": int(self.options.decoder_config.blank_id)}

    @property
    def asr_speech_activity_modes(self) -> Tuple[str, ...]:
        """Both modes, and at no extra forward.

        The signal is a column of the log-probs the fused head already produced,
        so it is a read rather than a computation — the same argument the
        emission-frame word timings make.  It is also the *robust* endpointing
        signal: an acoustic VAD keeps firing on background noise (Deepgram
        documents exactly this failure of its own endpointer, and added a
        decoder-derived signal to work around it), whereas the acoustic model
        has already decided the noise is not a token.
        """
        return ("offline", "streaming")

    @property
    def word_timing_modes(self) -> Tuple[str, ...]:
        """Both modes.

        The beam records the encoder frame it emitted each token at, as it
        emits it (``ctc_decoder.cuh``'s ``ctime`` / ``time_storage``), so asking
        for word timings is a read rather than a second pass — and works for a
        stream, whose log-probs are long gone by the time the transcript is
        final.
        """
        return ("offline", "streaming")

    def __init__(self, config: "EngineConfig", detok: "Detokenizer", model=None) -> None:
        super().__init__(config, detok, model)
        self._device = torch.device(config.device)
        mcfg = getattr(config, "_model_config", None)
        vocab = getattr(mcfg, "vocab_size", None) if mcfg is not None else None
        if vocab is None:
            # No magic number: the beam state is sized by this, and a wrong
            # value is either an out-of-bounds read or silently truncated
            # vocabulary.  The engine always stamps ``_model_config`` before
            # building a strategy, so reaching here means a caller constructed
            # one by hand without it.
            raise ValueError(
                "CtcGpuDecodeStrategy needs the model's vocab_size; "
                "EngineConfig._model_config is unset (the engine sets it after "
                "loading the checkpoint)."
            )
        self._vocab_size = int(vocab)

        # CTC-graph capture is gated by both the global and CTC-specific flags
        # (and CUDA).  Defaults here mirror ``EngineConfig``: ``use_cuda_graphs``
        # is True, ``use_ctc_cuda_graphs`` is **False** — the getattr fallback
        # used to say True for both, so a config object without the field would
        # have silently enabled a path the engine keeps off by default.
        self._ctc_graphs_enabled = (
            bool(getattr(config, "use_cuda_graphs", True))
            and bool(getattr(config, "use_ctc_cuda_graphs", False))
            and self._device.type == "cuda"
        )
        #: Where :meth:`decode_offline_async` issues the beam search; created on
        #: first use, once.
        self._side_stream: Optional[torch.cuda.Stream] = None
        # Per-request beam state, built lazily on first streaming admission so
        # the offline path (which decodes via ``ctc_beam_search_decode``) never
        # constructs a streaming decoder.
        self._ctc_mgr: Optional[CtcStateCacheManager] = None
        self._sessions: Set[int] = set()

        # Streaming interim-partial cadence (lifted from OutputProcessor).
        self._stream_decode_step = 0
        self._pending_peek = None  # type: ignore[var-annotated]

    # ------------------------------------------------------------------
    # Offline
    # ------------------------------------------------------------------

    def decode_offline(
        self,
        enc_out: torch.Tensor,
        enc_lengths: torch.Tensor,
        requests: Optional[List[Request]] = None,
    ) -> List[RequestOutput]:
        cfg = self.options.decoder_config
        want_times = requests is not None
        result: GpuDecoderResult = ctc_beam_search_decode(
            enc_out,
            enc_lengths,
            beam_size=cfg.beam_size,
            blank_id=cfg.blank_id,
            blank_threshold=cfg.blank_threshold,
            max_seq_len=cfg.max_seq_len,
            use_paged_memory=cfg.use_paged_memory,
            page_size=cfg.page_size,
            want_times=want_times,
        )
        scores_t = result.scores.cpu().tolist() if result.scores is not None else None
        outputs = self._offline_outputs(result, scores_t, int(enc_out.size(0)))
        if want_times:
            attach_emission_timings(self, requests or [], outputs, result.times, enc_out)
        # ``enc_out`` is the (B, T, V) log-softmax, so the blank column is right
        # here; no second pass over the audio and no second model.
        self.attach_asr_speech_activity(
            outputs, enc_out, enc_lengths, requests, blank_id=cfg.blank_id
        )
        return outputs

    def _offline_outputs(
        self,
        result: GpuDecoderResult,
        scores: Optional[List[List[float]]],
        batch: int,
    ) -> List[RequestOutput]:
        """One final output per row — shared by the blocking and queued decodes."""
        cap = self.options.decoder_config.max_seq_len
        outputs = []
        for b in range(batch):
            token_seqs = result.tokens[b]  # list of beam token lists
            best_tokens = token_seqs[0] if token_seqs else []
            outputs.append(
                _declare_cap(
                    RequestOutput(
                        request_id="",
                        text=self._detok.detokenize(best_tokens),
                        tokens=token_seqs,
                        scores=scores[b] if scores is not None else None,
                        finished=True,
                    ),
                    best_tokens,
                    cap,
                )
            )
        return outputs

    def decode_offline_async(
        self,
        enc_out: torch.Tensor,
        enc_lengths: torch.Tensor,
        requests: Optional[List[Request]] = None,
    ) -> Optional[Callable[[], List[RequestOutput]]]:
        """The beam search with its read-back queued rather than waited on.

        Only for a batch that asked for neither word timings nor speech activity
        (``requests is None`` — the facade drops it when nothing asked): both
        read the log-probs *after* the read-back, which is the part this defers.
        Such a batch takes :meth:`decode_offline` instead, unchanged.

        With ``side_stream`` the search and its read-back are issued on a side
        stream.  It keeps one CTA per row resident while it walks the frames, so
        at the narrow batches a backlog forms (~14 rows) most of the GPU idles
        behind it; on the side stream the executor's next forward, queued on the
        main stream a tick later, runs beside it instead.  The side stream waits
        for everything the main stream has queued, and the allocator is told it
        reads ``enc_out`` and ``enc_lengths``, so the next forward cannot be
        handed their blocks while the search still reads them.  Both are fresh
        tensors here -- the offline graph returns clones of its static outputs --
        so nothing the main stream rewrites in place is read.
        """
        if requests is not None or enc_out.device.type != "cuda":
            return None
        side = self._decode_stream(enc_out.device)
        if side is None:
            pending = self._issue_async(enc_out, enc_lengths)
        else:
            side.wait_stream(torch.cuda.current_stream(enc_out.device))
            with torch.cuda.stream(side):
                pending = self._issue_async(enc_out, enc_lengths)
            enc_out.record_stream(side)
            enc_lengths.record_stream(side)
        batch = int(enc_out.size(0))

        def collect() -> List[RequestOutput]:
            result = pending.result()
            return self._offline_outputs(result, pending.host_scores(), batch)

        return collect

    def _decode_stream(self, device: torch.device) -> Optional[torch.cuda.Stream]:
        """The side stream :meth:`decode_offline_async` issues on, or ``None`` when off."""
        if not self.options.side_stream:
            return None
        if self._side_stream is None:
            self._side_stream = torch.cuda.Stream(device=device)
        return self._side_stream

    def _issue_async(self, enc_out: torch.Tensor, enc_lengths: torch.Tensor) -> PendingCtcDecode:
        """Queue the beam search and its read-back on the current stream."""
        cfg = self.options.decoder_config
        pending: PendingCtcDecode = ctc_beam_search_decode_async(
            enc_out,
            enc_lengths,
            beam_size=cfg.beam_size,
            blank_id=cfg.blank_id,
            blank_threshold=cfg.blank_threshold,
            max_seq_len=cfg.max_seq_len,
            use_paged_memory=cfg.use_paged_memory,
            page_size=cfg.page_size,
        )
        return pending

    # ------------------------------------------------------------------
    # Streaming session lifecycle
    # ------------------------------------------------------------------

    def _ensure_ctc_mgr(self) -> CtcStateCacheManager:
        if self._ctc_mgr is None:
            self._ctc_mgr = CtcStateCacheManager(
                self.options.decoder_config,
                use_cuda_graphs=self._ctc_graphs_enabled,
            )
        return self._ctc_mgr

    def create_session(self, request: Request) -> None:
        sid = request.stream_id
        assert sid is not None, "stream_id must be assigned before create_session"
        self._ensure_ctc_mgr().allocate_stream(
            sid, batch=1, vocab_size=self._vocab_size, device=self._device
        )
        self._sessions.add(sid)

    def free_session(self, request: Request) -> None:
        sid = request.stream_id
        if sid is not None and sid in self._sessions:
            assert self._ctc_mgr is not None
            self._ctc_mgr.free_stream(sid)
            self._sessions.discard(sid)

    # ------------------------------------------------------------------
    # Streaming decode
    # ------------------------------------------------------------------

    def decode_streaming_batch(
        self, requests: List[Request], enc_out_map: Dict[str, torch.Tensor]
    ) -> List[RequestOutput]:
        """Batched streaming decode for N ready streams in one launch.

        Groups ready streams by chunk-T (``torch.cat`` can't stack mismatched
        T), runs one batched ``decode_chunk_batch`` per group, then optionally
        emits interim partials on the ``partial_decode_interval`` cadence.
        """
        if not requests:
            return []
        ctc_mgr = self._ensure_ctc_mgr()

        groups: Dict[int, List[Request]] = defaultdict(list)
        group_logp: Dict[int, List[torch.Tensor]] = defaultdict(list)
        for req in requests:
            lp = enc_out_map.get(req.request_id)
            if lp is None:
                continue
            assert req.stream_id is not None, "stream_id must be allocated before decoding"
            t_chunk = lp.size(1)
            groups[t_chunk].append(req)
            group_logp[t_chunk].append(lp)
        if not groups:
            return []

        # Advance every ready stream (one batched C++ launch per distinct
        # chunk-T).  Collect (req, state) in a stable order so the optional
        # interim read-back is a single batched device→host sync below.
        self._stream_decode_step += 1
        nvtx_push("decode_advance")
        decoder = ctc_mgr.decoder
        ordered_reqs: List[Request] = []
        ordered_states = []
        for t_chunk, reqs in groups.items():
            log_probs_batch = stack_rows(group_logp[t_chunk])
            states = ctc_mgr.get_states([r.stream_id for r in reqs])  # type: ignore[arg-type]
            decoder.decode_chunk_batch(log_probs_batch, states)
            ordered_reqs.extend(reqs)
            ordered_states.extend(states)
        nvtx_pop()  # decode_advance

        # Interval zero disables partial readback; larger values reduce its sync
        # cost. Overlapped readback emits the previous interval's result, so only
        # partials lag one interval; finalization remains synchronous.
        interval = getattr(self._config, "partial_decode_interval", 1)
        if interval < 1 or (self._stream_decode_step % interval) != 0:
            return []

        nvtx_push("partial_readback")
        if not getattr(self._config, "overlap_partial_readback", False):
            # Blocking path emits immediately and reads only the best hypothesis;
            # partial responses discard the remaining beams.
            bests = decoder.peek_states_best(ordered_states)
            partials = [
                RequestOutput(
                    request_id=req.request_id,
                    text=self._detok.detokenize(best),
                    tokens=[best],
                    finished=False,
                )
                for req, best in zip(ordered_reqs, bests)
            ]
            nvtx_pop()  # partial_readback
            return partials
        # Opt-in: overlapped (non-blocking) read-back — emit the previous emit
        # step's partial (one-chunk lag), issue this step's async read-back for
        # collection next time.  Backlog/throughput mode.
        partials = self._collect_pending_partials()
        handle = decoder.peek_states_async(ordered_states)
        self._pending_peek = (ordered_reqs, handle, decoder)
        nvtx_pop()  # partial_readback
        return partials

    def _collect_pending_partials(self) -> List[RequestOutput]:
        """Materialise the previous emit step's overlapped read-back, if any.

        Skips requests whose stream was finalised in the meantime
        (``stream_id`` no longer has a session) — their final transcript has
        already been emitted, so a stale interim partial must not follow it.
        """
        if self._pending_peek is None:
            return []
        prev_reqs, handle, decoder = self._pending_peek
        self._pending_peek = None
        if handle is None or not prev_reqs:
            return []
        snaps = decoder.peek_states_collect(handle)
        partials: List[RequestOutput] = []
        for req, snap in zip(prev_reqs, snaps):
            if req.stream_id not in self._sessions:
                continue  # finalised since issue — final already emitted
            best = snap.tokens[0][0] if snap.tokens and snap.tokens[0] else []
            partials.append(
                RequestOutput(
                    request_id=req.request_id,
                    text=self._detok.detokenize(best),
                    # One row, same as the blocking path: which read-back an
                    # engine runs is a throughput choice and must not change
                    # what a client sees.
                    tokens=[best],
                    finished=False,
                )
            )
        return partials

    def decode_streaming_chunk(self, request: Request, enc_out: torch.Tensor) -> RequestOutput:
        """Feed one chunk of log-probs to a single stream's decoder."""
        sid = request.stream_id
        assert sid is not None, "stream_id must be allocated before decoding"
        handle = self._ensure_ctc_mgr().get_decoder(sid)
        handle.decode_chunk(enc_out)
        # ``peek`` is a non-destructive D2D snapshot of the beam buffer.
        snap = handle.peek()
        best = snap.tokens[0][0] if snap.tokens and snap.tokens[0] else []
        return RequestOutput(
            request_id=request.request_id,
            text=self._detok.detokenize(best),
            tokens=snap.tokens[0] if snap.tokens else [],
            finished=False,
        )

    def finalize_batch(self, requests: List[Request]) -> List[RequestOutput]:
        """Every stream ending this tick, from one batched read-back.

        Output for output what :meth:`finalize` returns per request; see
        :meth:`GpuStreamingDecoder.read_final_states` for what it saves.
        """
        if len(requests) <= 1:
            return [self.finalize(r) for r in requests]
        mgr = self._ensure_ctc_mgr()
        states = mgr.get_states([r.stream_id for r in requests])  # type: ignore[misc]
        want = [wants_word_timings(r) for r in requests]
        finals = mgr.decoder.read_final_states(states, want_times=any(want))
        cap = mgr.decoder.config.max_seq_len
        outputs: List[RequestOutput] = []
        for req, wants, (token_seqs, beam_scores, times) in zip(requests, want, finals):
            best = token_seqs[0] if token_seqs else []
            out = _declare_cap(
                RequestOutput(
                    request_id=req.request_id,
                    text=self._detok.detokenize(best),
                    tokens=token_seqs,
                    scores=beam_scores,
                    finished=True,
                ),
                best,
                cap,
            )
            if wants and times is not None and times[0]:
                frames = times[0][0]
                if len(frames) == len(best):
                    self.attach_emission_alignment(out, best, frames)
            outputs.append(out)
        return outputs

    def finalize(self, request: Request) -> RequestOutput:
        sid = request.stream_id
        assert sid is not None
        want_times = wants_word_timings(request)
        handle = self._ensure_ctc_mgr().get_decoder(sid)
        result: GpuDecoderResult = handle.finalize_stream(want_times=want_times)
        token_seqs = result.tokens[0] if result.tokens else []
        best = token_seqs[0] if token_seqs else []
        beam_scores = result.scores.cpu().tolist()[0] if result.scores is not None else None
        text = self._detok.detokenize(best)
        out = _declare_cap(
            RequestOutput(
                request_id=request.request_id,
                text=text,
                tokens=token_seqs,
                scores=beam_scores,
                finished=True,
            ),
            best,
            handle.config.max_seq_len,
        )
        if want_times and result.times and result.times[0]:
            # The frames are stream-absolute, recorded as the beam decoded each
            # chunk — no log-probs are retained, which is why this works in
            # streaming at all.  Confidences are not available here for the same
            # reason: the distribution those frames were chosen from is gone.
            frames = result.times[0][0]
            if len(frames) == len(best):
                self.attach_emission_alignment(out, best, frames)
        return out
