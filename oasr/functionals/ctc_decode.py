# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""
GPU-accelerated CTC prefix beam search decoder.

Provides both offline (full-sequence) and streaming (chunk-by-chunk) decoding
on CUDA, processing batched inputs for high throughput.

Example -- offline batched decode::

    import torch
    import oasr

    log_prob = model(audio)  # [batch, T, vocab_size], float32 CUDA
    seq_lengths = torch.tensor([T] * batch, device="cuda", dtype=torch.int32)
    result = oasr.ctc_beam_search_decode(log_prob, seq_lengths, beam_size=10)
    print(result.tokens[0][0])  # best hypothesis for first utterance

Example -- streaming decode (single request)::

    decoder = oasr.GpuStreamingDecoder(oasr.GpuDecoderConfig(beam_size=10))
    decoder.init_stream(batch=1, vocab_size=5000)
    for chunk_logp in chunks:           # [batch, chunk_T, vocab_size]
        decoder.decode_chunk(chunk_logp)
    result = decoder.finalize_stream()

Example -- interleaved multi-request decode::

    decoder = oasr.GpuStreamingDecoder(oasr.GpuDecoderConfig(beam_size=10))
    s1 = decoder.create_state(batch=1, vocab_size=5000)
    s2 = decoder.create_state(batch=1, vocab_size=5000)
    decoder.decode_chunk(chunk_a, state=s1)
    decoder.decode_chunk(chunk_b, state=s2)   # interleaved
    decoder.decode_chunk(chunk_c, state=s1)
    result_1 = decoder.finalize_stream(state=s1)
    result_2 = decoder.finalize_stream(state=s2)
"""

from __future__ import annotations

import functools
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import List, Optional, Tuple

import torch

from oasr.api_logging import oasr_api
from oasr.utils.nvtx import nvtx_pop, nvtx_push

#: Per-stream token capacity when ``GpuDecoderConfig.max_seq_len`` is ``None``.
#: ~20 minutes of continuous speech at a 5000-unit vocabulary, for ~0.7 MiB of
#: beam state per stream; a stream that needs more without a VAD turn reset (which
#: restarts the beam) should set ``max_seq_len`` itself.
STREAMING_MAX_SEQ_LEN = 4096

#: The widest beam the decoder runs (``ctc_decoder::MAX_BEAM``).  Beams above 32
#: take the legacy kernels, whose per-beam state lives in shared arrays of 128: a
#: beam of 200 overran them and 256 or more hung the decode.
MAX_BEAM_SIZE = 128


@dataclass
class GpuDecoderConfig:
    """Configuration for the GPU CTC prefix beam search decoder.

    Args:
        beam_size: Number of beams to maintain.
        blank_id: CTC blank token id.
        blank_threshold: Skip frames where P(blank) exceeds this threshold
            (offline mode only). Reduces computation on blank-heavy frames.
        max_seq_len: Cap on decoded tokens per utterance, or ``None`` for none.
            Offline, ``None`` sizes the output to the input -- ``T`` frames
            cannot spell more than ``T`` tokens, so nothing is ever cut.  A
            stream's state is allocated before its length is known, so
            streaming resolves ``None`` to :data:`STREAMING_MAX_SEQ_LEN`.  A
            hypothesis that reaches a cap stops growing (the engine reports it
            as ``finish_reason="length"``).  A fixed 200 used to be the
            default, which silently cut every utterance past ~200 tokens: a
            minute of speech for a 500-unit vocabulary.
        use_paged_memory: Use paged-attention-style memory for decoded
            sequences. Reduces GPU memory usage when max_seq_len is large
            by storing sequences in fixed-size pages with prefix sharing.
        page_size: Number of tokens per page (must be a positive integer).
            16 (the default) aligns with a single cache line (64 bytes).
    """

    beam_size: int = 10
    blank_id: int = 0
    blank_threshold: float = 0.98
    max_seq_len: Optional[int] = None
    use_paged_memory: bool = False
    page_size: int = 16

    def __post_init__(self) -> None:
        # Beam width is an engine-level setting, so this is where an engine that
        # cannot decode is refused: when its decode strategy builds the config.
        if not 1 <= self.beam_size <= MAX_BEAM_SIZE:
            raise ValueError(f"beam_size must be in [1, {MAX_BEAM_SIZE}], got {self.beam_size}")
        if self.page_size < 1:
            raise ValueError(f"page_size must be >= 1, got {self.page_size}")
        if self.max_seq_len is not None and self.max_seq_len < 1:
            raise ValueError(f"max_seq_len must be None or >= 1, got {self.max_seq_len}")


@dataclass
class GpuDecoderResult:
    """Batched result from GPU CTC decoder.

    Attributes:
        tokens: Nested list ``[batch][beam][token_ids]`` of decoded sequences.
        times: Indexed ``[batch][beam][frame_index]``, aligned 1:1 with
            ``tokens`` — the encoder frame each token was emitted at.  Empty
            (``[]``) unless the caller asked (``want_times=True``): the beam
            records it as it decodes, but reading it back is a device→host copy
            the transcript-only path should not pay.  When asked, it is a lazy
            view rather than a nested list, because only one beam per batch row
            is ever read — index it and the row materialises.
        lengths: Tensor ``[batch, beam]`` of decoded sequence lengths (int32, CUDA).
        scores: Tensor ``[batch, beam]`` of beam log-probabilities (float32, CUDA).
        token_ids: Tensor ``[batch, beam, max_seq_len]`` — the same tokens,
            still on the device (int32; positions past ``lengths`` are
            unspecified).  Set by the offline decode, for a consumer that feeds
            the hypotheses back to the GPU: rebuilding them from ``tokens``
            costs one host-to-device copy per hypothesis.
    """

    tokens: List[List[List[int]]] = field(default_factory=list)
    times: Sequence = field(default_factory=list)
    lengths: Optional[torch.Tensor] = None
    scores: Optional[torch.Tensor] = None
    token_ids: Optional[torch.Tensor] = None


@dataclass
class PeekHandle:
    """In-flight handle from :meth:`GpuStreamingDecoder.peek_states_async`.

    Either holds an async copy (``event`` + pinned ``tokens_cpu``/
    ``lengths_cpu``) consumed by :meth:`peek_states_collect` on a later step,
    or precomputed ``eager`` results for the ``batch != 1`` fallback.
    """

    n: int
    beam: int
    event: Optional["torch.cuda.Event"] = None
    tokens_cpu: Optional[torch.Tensor] = None
    lengths_cpu: Optional[torch.Tensor] = None
    eager: Optional[List[GpuDecoderResult]] = None


class StreamState:
    """Per-request GPU state for streaming CTC beam search.

    Created via :meth:`GpuStreamingDecoder.create_state`.  Contains the
    GPU buffer holding beam search state (scores, token sequences, page
    tables) and lightweight counters that track decoding progress.

    ``StreamState`` objects are designed to be **pooled and reused** across
    requests.  Call :meth:`GpuStreamingDecoder.reset_state` to reinitialize
    a state for a new request without reallocating the GPU buffer.

    Attributes
    ----------
    buffer : torch.Tensor
        Raw GPU ``uint8`` buffer backing the beam search state.
    step : int
        Number of non-blank frames processed so far.
    actual_frame_idx : int
        Total frames seen (including skipped blank frames).
    batch : int
        Batch size this state was initialized for.
    vocab_size : int
        Vocabulary size this state was initialized for.
    """

    __slots__ = ("buffer", "step", "actual_frame_idx", "batch", "vocab_size", "_buffer_bytes")

    def __init__(
        self, buffer: torch.Tensor, batch: int, vocab_size: int, buffer_bytes: int
    ) -> None:
        self.buffer: torch.Tensor = buffer
        self.step: int = 0
        self.actual_frame_idx: int = 0
        self.batch: int = batch
        self.vocab_size: int = vocab_size
        self._buffer_bytes: int = buffer_bytes


class StreamHandle:
    """Lightweight proxy that binds a shared decoder engine to a per-request
    :class:`StreamState`.

    Presents the same ``decode_chunk`` / ``finalize_stream`` / ``step`` /
    ``config`` interface as :class:`GpuStreamingDecoder`, so callers that
    receive a handle can use it exactly like a standalone decoder without
    knowing about the underlying state separation.
    """

    __slots__ = ("_decoder", "_state")

    def __init__(self, decoder: GpuStreamingDecoder, state: StreamState) -> None:
        self._decoder = decoder
        self._state = state

    def decode_chunk(self, log_prob: torch.Tensor) -> None:
        """Process one chunk using the bound state."""
        self._decoder.decode_chunk(log_prob, state=self._state)

    def finalize_stream(self, want_times: bool = False) -> GpuDecoderResult:
        """Finalize and return results from the bound state."""
        return self._decoder.finalize_stream(state=self._state, want_times=want_times)

    def peek(self, want_times: bool = False) -> GpuDecoderResult:
        """Snapshot the current best hypothesis without finalising.

        Safe to call after each :meth:`decode_chunk`; the underlying
        ``read_streaming_results`` kernel is a pure device-to-device copy.
        """
        return self._decoder.peek_state(state=self._state, want_times=want_times)

    @property
    def step(self) -> int:
        """Current timestep index of the bound state."""
        return self._state.step

    @property
    def config(self) -> GpuDecoderConfig:
        """The configuration of the underlying decoder."""
        return self._decoder.config


@functools.cache
def _get_ctc_decoder_module_variant(use_fused: bool):
    from oasr.jit.ctc_decoder import gen_ctc_decoder_module

    return gen_ctc_decoder_module(use_fused).build_and_load()


def _get_ctc_decoder_module():
    """Resolve the decoder module, honouring the ``OASR_CTC_FUSED`` kill switch.

    ``OASR_CTC_FUSED=0`` selects a separately compiled module with the fused
    single-kernel beam-search step disabled (legacy multi-kernel pipeline).
    The two variants use different workspace layouts, so a decoder/state must
    never be shared across a mid-process flag flip.
    """
    use_fused = os.environ.get("OASR_CTC_FUSED", "1") != "0"
    return _get_ctc_decoder_module_variant(use_fused)


#: An empty int32 tensor stands for "times not wanted" at the FFI boundary —
#: the same convention ``is_speech_mask`` uses in the same launcher.
_NO_TIMES = torch.empty(0, dtype=torch.int32)


#: C++ beam readback; optional at import time so CPU-only package imports work.
#: Decode operations still require the extension and fail explicitly without it.
try:
    from oasr import _C  # type: ignore[attr-defined]

    _CPP = _C.alignment
except (ImportError, AttributeError):  # pragma: no cover - no extension built
    _CPP = None


def _times_out(want: bool, like: torch.Tensor) -> torch.Tensor:
    """The ``out_times`` argument: a real buffer, or the empty sentinel."""
    return torch.empty_like(like) if want else _NO_TIMES


class _LazyBeamTimes(Sequence):
    """One batch row's per-beam emission frames, materialised on indexing."""

    __slots__ = ("_times", "_lengths", "_b", "_beam")

    def __init__(self, times: torch.Tensor, lengths: torch.Tensor, b: int, beam: int) -> None:
        self._times, self._lengths, self._b, self._beam = times, lengths, b, beam

    def __len__(self) -> int:
        return self._beam

    def __getitem__(self, k):  # type: ignore[override]
        if isinstance(k, slice):
            return [self[i] for i in range(*k.indices(self._beam))]
        if k < 0:
            k += self._beam
        if not 0 <= k < self._beam:
            raise IndexError(k)
        return _CPP.extract_beam_row(self._times, self._lengths, self._b, k)


class _LazyTimes(Sequence):
    """``result.times`` — indexed as ``[batch][beam]``, built where indexed.

    The tensor comes back from the device whole (one copy, riding the sync the
    tokens already pay for), but turning it into Python lists is the expensive
    half and only **one beam per row** is ever read: the decode's best, or
    rescoring's fusion winner.  Materialising all ``beam_size`` of them was
    ~10× the list-building for nothing, on the decode path.
    """

    __slots__ = ("_times", "_lengths", "_batch", "_beam")

    def __init__(self, times: torch.Tensor, lengths: torch.Tensor, batch: int, beam: int) -> None:
        self._times, self._lengths, self._batch, self._beam = times, lengths, batch, beam

    def __len__(self) -> int:
        return self._batch

    def __getitem__(self, b):  # type: ignore[override]
        if isinstance(b, slice):
            return [self[i] for i in range(*b.indices(self._batch))]
        if b < 0:
            b += self._batch
        if not 0 <= b < self._batch:
            raise IndexError(b)
        return _LazyBeamTimes(self._times, self._lengths, b, self._beam)


def _extract_tokens(
    out_tokens: torch.Tensor,
    out_lengths: torch.Tensor,
    batch: int,
    beam_size: int,
    out_times: Optional[torch.Tensor] = None,
) -> Tuple[List[List[List[int]]], Sequence]:
    """Convert the padded token (and frame) tensors to nested Python lists.

    One device→host copy each — the times ride along in the same sync rather
    than costing a second one — but the frames are then handed back as a lazy
    view (:class:`_LazyTimes`): every token row is read, only one frame row per
    batch row is.
    """
    out_tokens_cpu = out_tokens.cpu()
    out_lengths_cpu = out_lengths.cpu()
    times_cpu = out_times.cpu() if out_times is not None and out_times.numel() else None
    tokens = _CPP.extract_beam_tokens(out_tokens_cpu, out_lengths_cpu, beam_size)
    if times_cpu is None:
        return tokens, []
    return tokens, _LazyTimes(times_cpu, out_lengths_cpu, batch, beam_size)


def _launch_ctc_beam_search(
    log_prob: torch.Tensor,
    seq_lengths: torch.Tensor,
    beam_size: int,
    blank_id: int,
    blank_threshold: float,
    max_seq_len: Optional[int],
    use_paged_memory: bool,
    page_size: int,
    want_times: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Queue the offline beam search; return ``(tokens, times, lengths, scores)`` on device.

    Shared by :func:`ctc_beam_search_decode` and
    :func:`ctc_beam_search_decode_async`, which differ only in how the result
    comes back, so the two cannot launch differently.
    """
    mod = _get_ctc_decoder_module()
    batch = log_prob.size(0)

    log_prob = log_prob.contiguous().float()
    seq_lengths = seq_lengths.contiguous().to(torch.int32)

    device = log_prob.device

    # The beam keeps up to ``input_seq_len`` tokens internally whatever the cap;
    # the cap only narrows the output it copies them into.
    input_seq_len = log_prob.size(1)
    out_seq_len = max(1, input_seq_len) if max_seq_len is None else int(max_seq_len)
    ws_seq_len = max(input_seq_len, out_seq_len)
    vocab_size = log_prob.size(2)

    if use_paged_memory:
        ws_bytes = mod.ctc_decoder_paged_workspace_size(
            batch, beam_size, vocab_size, ws_seq_len, page_size
        )
    else:
        ws_bytes = mod.ctc_decoder_workspace_size(batch, beam_size, vocab_size, ws_seq_len)
    workspace = torch.empty(int(ws_bytes), dtype=torch.uint8, device=device)

    out_tokens = torch.empty(batch, beam_size, out_seq_len, dtype=torch.int32, device=device)
    out_times = _times_out(want_times, out_tokens)
    out_lengths = torch.empty(batch, beam_size, dtype=torch.int32, device=device)
    out_scores = torch.empty(batch, beam_size, dtype=torch.float32, device=device)

    if use_paged_memory:
        mod.ctc_beam_search_decode_paged(
            out_tokens,
            out_times,
            out_lengths,
            out_scores,
            log_prob,
            seq_lengths,
            workspace,
            beam_size,
            blank_id,
            blank_threshold,
            page_size,
        )
    else:
        mod.ctc_beam_search_decode(
            out_tokens,
            out_times,
            out_lengths,
            out_scores,
            log_prob,
            seq_lengths,
            workspace,
            beam_size,
            blank_id,
            blank_threshold,
        )
    return out_tokens, out_times, out_lengths, out_scores


@oasr_api
def ctc_beam_search_decode(
    log_prob: torch.Tensor,
    seq_lengths: torch.Tensor,
    beam_size: int = 10,
    blank_id: int = 0,
    blank_threshold: float = 0.98,
    max_seq_len: Optional[int] = None,
    use_paged_memory: bool = False,
    page_size: int = 16,
    want_times: bool = False,
) -> GpuDecoderResult:
    """GPU-accelerated CTC prefix beam search decode (offline, full sequence).

    Parameters
    ----------
    log_prob : torch.Tensor
        Log-probability tensor ``[batch, seq_len, vocab_size]`` on CUDA, float32.
    seq_lengths : torch.Tensor
        Actual sequence lengths ``[batch]`` on CUDA, int32.
    beam_size : int
        Number of beams.
    blank_id : int
        CTC blank token id.
    blank_threshold : float
        Skip threshold for blank probability.
    max_seq_len : int, optional
        Cap on decoded tokens per row; ``None`` (default) sizes the output to
        ``log_prob``'s time axis, which no hypothesis can outgrow.
    use_paged_memory : bool
        Use paged-attention-style memory for decoded sequences.
    page_size : int
        Tokens per page when ``use_paged_memory=True`` (default 16).
    want_times : bool
        Also return the encoder frame each token was emitted at
        (:attr:`GpuDecoderResult.times`).  The beam records these while it
        decodes; this only asks for them to be copied back, which is why it is
        opt-in rather than always on.

    Returns
    -------
    GpuDecoderResult
        Decoded tokens, lengths, and scores for each batch and beam — plus
        per-token emission frames when ``want_times``.
    """
    batch = log_prob.size(0)
    out_tokens, out_times, out_lengths, out_scores = _launch_ctc_beam_search(
        log_prob,
        seq_lengths,
        beam_size,
        blank_id,
        blank_threshold,
        max_seq_len,
        use_paged_memory,
        page_size,
        want_times,
    )
    tokens, times = _extract_tokens(out_tokens, out_lengths, batch, beam_size, out_times)
    return GpuDecoderResult(
        tokens=tokens, times=times, lengths=out_lengths, scores=out_scores, token_ids=out_tokens
    )


@dataclass
class PendingCtcDecode:
    """An offline beam search whose kernels and read-back are queued, not waited on.

    :func:`ctc_beam_search_decode` ends in a blocking device→host copy, and
    everything the host does after it — building the token lists, detokenizing,
    finalising — runs with the GPU's queue empty.  Measured on Conformer offline
    at ``B = 32``: ~1.1 ms of GPU idle per ~9.3 ms tick.  Here the copies go into
    pinned buffers on the stream and an event marks their completion, so the
    caller can queue the *next* micro-batch's forward before it asks for this
    one's tokens, and the host tail runs behind GPU work instead of in front of
    an idle GPU.
    """

    batch: int
    beam: int
    event: Optional["torch.cuda.Event"]
    tokens_cpu: torch.Tensor
    lengths_cpu: torch.Tensor
    scores_cpu: torch.Tensor
    times_cpu: Optional[torch.Tensor]
    lengths: torch.Tensor
    scores: torch.Tensor
    #: The tokens still on the device (:attr:`GpuDecoderResult.token_ids`).
    token_ids: Optional[torch.Tensor] = None
    #: Recorded after the lengths copy alone, which is queued first, when the
    #: caller asked (``early_lengths``): a consumer that only needs the lengths
    #: to size its next launch waits for that and not for the token copy.
    lengths_event: Optional["torch.cuda.Event"] = None

    def host_lengths(self) -> torch.Tensor:
        """``(batch, beam)`` int32 lengths on the host, waiting only for their copy."""
        event = self.lengths_event if self.lengths_event is not None else self.event
        if event is not None:
            event.synchronize()
        self.lengths_event = None
        return self.lengths_cpu

    def result(self) -> GpuDecoderResult:
        """Wait for the read-back and build the same result the blocking call does."""
        if self.event is not None:
            self.event.synchronize()
            self.event = None
        self.lengths_event = None
        tokens = _CPP.extract_beam_tokens(self.tokens_cpu, self.lengths_cpu, self.beam)
        times: Sequence = (
            _LazyTimes(self.times_cpu, self.lengths_cpu, self.batch, self.beam)
            if self.times_cpu is not None
            else []
        )
        return GpuDecoderResult(
            tokens=tokens,
            times=times,
            lengths=self.lengths,
            scores=self.scores,
            token_ids=self.token_ids,
        )

    def host_scores(self) -> List[List[float]]:
        """``scores`` as host lists, from the same read-back (call after :meth:`result`)."""
        return self.scores_cpu.tolist()


def _readback_width(states: Sequence["StreamState"], max_seq_len: int) -> int:
    """Token columns a stream read-back has to copy to the host.

    A hypothesis gains at most one token per decoded frame, so no beam of these
    states is longer than the most frames any of them has decoded.  The device
    buffers stay ``max_seq_len`` wide (the read kernel copies each beam's own
    length only); this bounds what crosses the bus, which at the full width was
    ~8% of streaming throughput once the capacity was raised from 200 to 4096.
    """
    return max(1, min(int(max_seq_len), max((int(s.step) for s in states), default=0)))


def _to_host_async(t: torch.Tensor) -> torch.Tensor:
    """A pinned host copy of ``t``, queued on the current stream."""
    host = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
    host.copy_(t, non_blocking=True)
    return host


@oasr_api
def ctc_beam_search_decode_async(
    log_prob: torch.Tensor,
    seq_lengths: torch.Tensor,
    beam_size: int = 10,
    blank_id: int = 0,
    blank_threshold: float = 0.98,
    max_seq_len: Optional[int] = None,
    use_paged_memory: bool = False,
    page_size: int = 16,
    want_times: bool = False,
    early_lengths: bool = False,
) -> PendingCtcDecode:
    """:func:`ctc_beam_search_decode` without the blocking read-back.

    Same launch (:func:`_launch_ctc_beam_search`), then every output the blocking
    path reads back — tokens, lengths, scores, and the emission frames when asked
    — is copied into pinned host memory on the current stream, and an event is
    recorded after the last copy.  :meth:`PendingCtcDecode.result` waits on that
    event and returns what :func:`ctc_beam_search_decode` would have.

    ``early_lengths`` also records an event after the lengths copy, which is
    queued first, so :meth:`PendingCtcDecode.host_lengths` can return them before
    the token copy lands (rescoring sizes its decoder pass from them).

    On a non-CUDA device the copies are synchronous and no event is recorded.
    """
    batch = log_prob.size(0)
    out_tokens, out_times, out_lengths, out_scores = _launch_ctc_beam_search(
        log_prob,
        seq_lengths,
        beam_size,
        blank_id,
        blank_threshold,
        max_seq_len,
        use_paged_memory,
        page_size,
        want_times,
    )
    want = want_times and out_times.numel() > 0
    if log_prob.device.type != "cuda":
        return PendingCtcDecode(
            batch=batch,
            beam=beam_size,
            event=None,
            tokens_cpu=out_tokens.cpu(),
            lengths_cpu=out_lengths.cpu(),
            scores_cpu=out_scores.cpu(),
            times_cpu=out_times.cpu() if want else None,
            lengths=out_lengths,
            scores=out_scores,
            token_ids=out_tokens,
        )
    lengths_cpu = _to_host_async(out_lengths)
    lengths_event: Optional[torch.cuda.Event] = None
    if early_lengths:
        lengths_event = torch.cuda.Event()
        lengths_event.record()
    tokens_cpu = _to_host_async(out_tokens)
    scores_cpu = _to_host_async(out_scores)
    times_cpu = _to_host_async(out_times) if want else None
    event = torch.cuda.Event()
    event.record()
    return PendingCtcDecode(
        batch=batch,
        beam=beam_size,
        event=event,
        tokens_cpu=tokens_cpu,
        lengths_cpu=lengths_cpu,
        scores_cpu=scores_cpu,
        times_cpu=times_cpu,
        lengths=out_lengths,
        scores=out_scores,
        token_ids=out_tokens,
        lengths_event=lengths_event,
    )


def _best_tokens(result: GpuDecoderResult) -> List[int]:
    """The best hypothesis of a single-row snapshot, or ``[]``."""
    return result.tokens[0][0] if result.tokens and result.tokens[0] else []


def _best_only(result: GpuDecoderResult) -> GpuDecoderResult:
    """``result`` with its runner-up hypotheses dropped — the interim contract."""
    return GpuDecoderResult(tokens=[[_best_tokens(result)]], lengths=None, scores=None)


class GpuStreamingDecoder:
    """Streaming GPU CTC prefix beam search decoder.

    A single long-lived ``GpuStreamingDecoder`` can serve **multiple
    concurrent requests** by operating on explicit :class:`StreamState`
    objects, or it can be used in the traditional single-request style
    via :meth:`init_stream` / :meth:`decode_chunk` / :meth:`finalize_stream`.

    Parameters
    ----------
    config : GpuDecoderConfig, optional
        Decoder configuration. Uses defaults if not provided.

    Examples
    --------
    **Single-request (backward-compatible):**

    >>> decoder = GpuStreamingDecoder(GpuDecoderConfig(beam_size=5))
    >>> decoder.init_stream(batch=1, vocab_size=5000)
    >>> decoder.decode_chunk(chunk)
    >>> result = decoder.finalize_stream()

    **Interleaved multi-request:**

    >>> decoder = GpuStreamingDecoder(GpuDecoderConfig(beam_size=5))
    >>> s1 = decoder.create_state(batch=1, vocab_size=5000)
    >>> s2 = decoder.create_state(batch=1, vocab_size=5000)
    >>> decoder.decode_chunk(chunk_a, state=s1)
    >>> decoder.decode_chunk(chunk_b, state=s2)
    >>> decoder.decode_chunk(chunk_c, state=s1)
    >>> r1 = decoder.finalize_stream(state=s1)
    >>> r2 = decoder.finalize_stream(state=s2)
    """

    def __init__(self, config: Optional[GpuDecoderConfig] = None, *, use_cuda_graphs: bool = True):
        config = config or GpuDecoderConfig()
        # The state is sized before the stream's length is known, so ``None``
        # resolves to a fixed capacity here.
        if config.max_seq_len is None:
            config = replace(config, max_seq_len=STREAMING_MAX_SEQ_LEN)
        self._config = config
        self._max_seq_len = int(config.max_seq_len or STREAMING_MAX_SEQ_LEN)
        self._mod = _get_ctc_decoder_module()

        # Internal default state for the single-request API
        self._state: Optional[StreamState] = None

        # Cache the (batch, vocab_size) → required_bytes mapping so
        # repeated calls with the same shape skip the cross-language
        # size query entirely.
        self._cached_size_key: Optional[tuple] = None
        self._cached_size_val: int = 0

        # Step 4: opt-in per-state CUDA Graph capture of ``streaming_step``.
        # When enabled, each ``StreamState``'s first ``decode_chunk`` call
        # captures four graphs (first/even/odd/blank); subsequent calls
        # replay the appropriate graph per frame, replacing ~6 kernel
        # launches with one D2D memcpy + one graph launch.  Falls back to
        # the eager path inside the C++ chunk launcher if capture fails.
        self._use_cuda_graphs: bool = bool(use_cuda_graphs)

        self._blank_log_thresh: Optional[float] = (
            math.log(self._config.blank_threshold)
            if 0.0 < self._config.blank_threshold < 1.0
            else None
        )

        # Persistent buffers for the pipelined (non-blocking) interim
        # read-back (``peek_states_async`` / ``peek_states_collect``).  Sized
        # lazily to the largest ready set seen and reused across steps so the
        # async D→H copy doesn't pay a per-step pinned-host allocation.  Device
        # buffers receive the per-state read kernels; pinned host buffers are
        # the non_blocking copy destinations.
        self._peek_cap: int = 0
        self._peek_dev_tokens: Optional[torch.Tensor] = None
        self._peek_dev_lengths: Optional[torch.Tensor] = None
        self._peek_dev_scores: Optional[torch.Tensor] = None
        self._peek_host_tokens: Optional[torch.Tensor] = None
        self._peek_host_lengths: Optional[torch.Tensor] = None

        # Reused staging for the per-(stream, frame) blank mask.  The mask has
        # to reach the host — the chunk launcher builds its per-tile bitmasks
        # there and advances each stream's step counter there — so the read is
        # unavoidable, but its *cost* was: a fresh ``.cpu()`` onto pageable
        # memory makes the driver stage the bytes through its own buffer and
        # synchronise the whole stream, rather than DMA into page-locked memory
        # and wait on one event.
        self._mask_dev: Optional[torch.Tensor] = None
        self._mask_host: Optional[torch.Tensor] = None
        self._mask_event: Optional[torch.cuda.Event] = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_mask_buffers(self, n: int, chunk_t: int, device: torch.device) -> None:
        """(Re)allocate the blank-mask device/pinned staging to hold ``(n, chunk_t)``.

        Grow-only, so the steady state — a stable ready-set size and a fixed
        chunk — allocates once and every later step is a copy into the same
        pages.
        """
        cur = self._mask_dev
        if cur is not None and cur.size(0) >= n and cur.size(1) >= chunk_t and cur.device == device:
            return
        rows = max(n, cur.size(0) if cur is not None else 0)
        cols = max(chunk_t, cur.size(1) if cur is not None else 0)
        self._mask_dev = torch.empty(rows, cols, dtype=torch.bool, device=device)
        self._mask_host = torch.empty(
            rows, cols, dtype=torch.bool, pin_memory=(device.type == "cuda")
        )
        self._mask_event = torch.cuda.Event() if device.type == "cuda" else None

    def _state_bytes_for(self, batch: int, vocab_size: int) -> int:
        """Return the required state buffer size in bytes (cached)."""
        key = (batch, vocab_size)
        if self._cached_size_key == key:
            return self._cached_size_val
        cfg = self._config
        if cfg.use_paged_memory:
            val = int(
                self._mod.ctc_decoder_paged_state_size(
                    batch, cfg.beam_size, vocab_size, self._max_seq_len, cfg.page_size
                )
            )
        else:
            val = int(
                self._mod.ctc_decoder_state_size(
                    batch, cfg.beam_size, vocab_size, self._max_seq_len
                )
            )
        self._cached_size_key = key
        self._cached_size_val = val
        return val

    def _init_gpu_state(self, buffer: torch.Tensor, batch: int, vocab_size: int) -> None:
        """Run the C++ state initializer on *buffer* (memset + header)."""
        cfg = self._config
        if cfg.use_paged_memory:
            self._mod.ctc_beam_search_init_state_paged(
                buffer,
                batch,
                cfg.beam_size,
                vocab_size,
                self._max_seq_len,
                cfg.blank_id,
                cfg.page_size,
            )
        else:
            self._mod.ctc_beam_search_init_state(
                buffer, batch, cfg.beam_size, vocab_size, self._max_seq_len, cfg.blank_id
            )

    def _resolve_state(self, state: Optional[StreamState]) -> StreamState:
        """Return *state* if given, else fall back to the internal default."""
        s = state if state is not None else self._state
        if s is None:
            raise RuntimeError("Call init_stream() or pass a StreamState created by create_state()")
        return s

    # ------------------------------------------------------------------
    # Explicit state management (multi-request / interleaved API)
    # ------------------------------------------------------------------

    def create_state(
        self, batch: int, vocab_size: int, device: Optional[torch.device] = None
    ) -> StreamState:
        """Create and initialize a new per-request state.

        The returned :class:`StreamState` can be passed to
        :meth:`decode_chunk` and :meth:`finalize_stream` via the
        ``state`` parameter, enabling interleaved chunk processing
        across many concurrent requests with a single decoder engine.

        Parameters
        ----------
        batch : int
            Batch size for this request.
        vocab_size : int
            Vocabulary size (must match log-prob last dimension).
        device : torch.device, optional
            CUDA device.  Defaults to ``torch.device("cuda")``.

        Returns
        -------
        StreamState
            Freshly allocated and initialized state ready for
            :meth:`decode_chunk`.
        """
        if device is None:
            device = torch.device("cuda")
        required = self._state_bytes_for(batch, vocab_size)
        buf = torch.empty(required, dtype=torch.uint8, device=device)
        self._init_gpu_state(buf, batch, vocab_size)
        return StreamState(buf, batch, vocab_size, required)

    def reset_state(
        self,
        state: StreamState,
        batch: Optional[int] = None,
        vocab_size: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        """Reinitialize an existing state for a new request.

        The GPU buffer inside *state* is reused when the new parameters
        fit; otherwise a fresh buffer is allocated.  This is the
        recommended way to recycle pooled states.

        Parameters
        ----------
        state : StreamState
            State to reinitialize (modified in place).
        batch : int, optional
            New batch size.  Defaults to the state's current value.
        vocab_size : int, optional
            New vocabulary size.  Defaults to the state's current value.
        device : torch.device, optional
            Target device.  Defaults to the state buffer's current device.
        """
        batch = batch if batch is not None else state.batch
        vocab_size = vocab_size if vocab_size is not None else state.vocab_size
        if device is None:
            device = state.buffer.device
        else:
            device = torch.device(device)
            # torch.empty(..., device=torch.device("cuda")) materialises on the
            # current CUDA device, so the buffer ends up with index 0 (or whatever
            # the active device is). Resolve the index here so the equality check
            # below doesn't reallocate when the caller passes an indexless "cuda".
            if device.type == "cuda" and device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())

        required = self._state_bytes_for(batch, vocab_size)
        if state._buffer_bytes >= required and state.buffer.device == device:
            pass  # fast path — reuse existing buffer (graphs remain valid)
        else:
            # Reallocating the buffer invalidates any captured CUDA Graphs
            # bound to its old data_ptr. Release them before swapping so a
            # future state that lands at the same address doesn't pick up
            # stale graphs.
            try:
                self._mod.ctc_decoder_release_graphs(state.buffer)
            except Exception:
                pass
            state.buffer = torch.empty(required, dtype=torch.uint8, device=device)
            state._buffer_bytes = required

        state.batch = batch
        state.vocab_size = vocab_size
        state.step = 0
        state.actual_frame_idx = 0
        self._init_gpu_state(state.buffer, batch, vocab_size)

    # ------------------------------------------------------------------
    # Single-request convenience API (backward-compatible)
    # ------------------------------------------------------------------

    def init_stream(
        self, batch: int, vocab_size: int, device: Optional[torch.device] = None
    ) -> None:
        """Initialize (or re-initialize) the internal default state.

        Equivalent to ``create_state`` on first call, then
        ``reset_state`` on subsequent calls.  Exists for backward
        compatibility with code that treats the decoder as a
        single-request object.

        Parameters
        ----------
        batch : int
            Batch size.
        vocab_size : int
            Vocabulary size (must match log-prob last dimension).
        device : torch.device, optional
            CUDA device. Defaults to ``torch.device("cuda")``.
        """
        if self._state is None:
            self._state = self.create_state(batch, vocab_size, device)
        else:
            self.reset_state(self._state, batch, vocab_size, device)

    # ------------------------------------------------------------------
    # Decoding
    # ------------------------------------------------------------------

    def decode_chunk(self, log_prob: torch.Tensor, state: Optional[StreamState] = None) -> None:
        """Process one chunk of log-probability frames.

        Parameters
        ----------
        log_prob : torch.Tensor
            Log-probability tensor ``[batch, chunk_T, vocab_size]``
            on CUDA, float32.
        state : StreamState, optional
            Explicit per-request state.  When ``None`` the internal
            default state (set by :meth:`init_stream`) is used.
        """
        nvtx_push("ctc.decode_chunk")
        s = self._resolve_state(state)
        cfg = self._config
        log_prob = log_prob.contiguous().float()
        chunk_t = log_prob.size(1)
        if chunk_t == 0:
            nvtx_pop()
            return

        blank_log_thresh = self._blank_log_thresh

        # Batch blank-threshold check: a single GPU→CPU transfer for the
        # entire chunk replaces one .min().item() sync per frame.  The mask
        # is then handed to the C++ chunk launcher as-is so the per-frame
        # skip happens without a Python round-trip — and, critically, lets
        # the host loop skip ``streaming_step`` launches for blank frames,
        # which is a large net win on streaming workloads even though the
        # mask materialisation itself is a small D2H sync.
        if blank_log_thresh is not None:
            is_speech_mask = (
                log_prob[:, :, cfg.blank_id]
                .min(dim=0)
                .values.lt_(blank_log_thresh)
                .to(torch.uint8)
                .cpu()
            )
        else:
            is_speech_mask = torch.empty(0, dtype=torch.uint8)

        new_step = int(
            self._mod.ctc_beam_search_chunk(
                s.buffer,
                log_prob,
                is_speech_mask,
                cfg.beam_size,
                cfg.blank_id,
                s.step,
                cfg.blank_threshold,
                s.actual_frame_idx,
                s.batch,
                s.vocab_size,
                self._max_seq_len,
                1 if cfg.use_paged_memory else 0,
                cfg.page_size,
                1 if self._use_cuda_graphs else 0,
            )
        )

        # The chunk launcher decodes ``min(active_frames, max_seq_len -
        # start_step)`` frames; we know ``frame_idx`` advances by the chunk
        # length when the cap isn't hit, and by ``new_step - start_step + (
        # blanks before truncation)`` otherwise.  In practice the cap is
        # never hit during normal streaming so the simple formula below is
        # correct; the worst case (cap hit mid-chunk) leaves frame_idx
        # slightly low which only affects the optional space-id timestamp
        # tracking, not transcription.
        s.step = new_step
        s.actual_frame_idx += chunk_t
        nvtx_pop()

    def decode_chunk_batch(
        self,
        log_probs: torch.Tensor,
        states: List[StreamState],
        is_speech_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Process one chunk of log-probabilities for **many streams at once**.

        Replaces the per-stream Python loop in the engine — instead of N
        ``decode_chunk`` calls (each crossing the Python→C++ boundary), the
        whole ready set is handed to a single C++ launcher that iterates
        streams + frames internally.

        Parameters
        ----------
        log_probs : torch.Tensor
            Log-probability tensor ``[N, chunk_T, vocab_size]`` on CUDA,
            float32.  ``N`` must equal ``len(states)``.
        states : list of StreamState
            One batch-1 :class:`StreamState` per row of ``log_probs``, in the
            same order (a multi-row state decodes through :meth:`decode_chunk`).  Each state's ``step`` and ``actual_frame_idx`` are
            updated in place after the call.
        is_speech_mask : torch.Tensor, optional
            CPU uint8 tensor ``[N, chunk_T]``; rows of 0 mark blank frames
            that should be skipped without launching a step.  Pass ``None``
            to decode every frame.
        """
        nvtx_push("ctc.decode_chunk_batch")
        n = len(states)
        if n == 0:
            nvtx_pop()
            return
        if log_probs.size(0) != n:
            raise ValueError(
                f"log_probs.shape[0] ({log_probs.size(0)}) must equal " f"len(states) ({n})"
            )

        chunk_t = log_probs.size(1)
        if chunk_t == 0:
            nvtx_pop()
            return

        log_probs = log_probs.contiguous().float()

        cfg = self._config
        # Validate the homogeneous-config assumption: every state was created
        # by this same decoder, so its (batch, vocab_size) is fixed.
        batch = states[0].batch
        vocab_size = states[0].vocab_size
        for s in states[1:]:
            if s.batch != batch or s.vocab_size != vocab_size:
                raise ValueError(
                    "decode_chunk_batch: all states must share (batch, "
                    "vocab_size); got mixed values"
                )
        if batch != 1:
            # One log-prob row per stream, so a multi-row state has no rows of
            # its own here; the kernels read past its stream's row into the next.
            raise ValueError(
                f"decode_chunk_batch takes batch-1 states (one log-prob row each); got "
                f"batch {batch} -- decode a multi-row state with decode_chunk"
            )

        state_ptrs = torch.tensor(
            [s.buffer.data_ptr() for s in states], dtype=torch.int64, device="cpu"
        )
        start_steps = torch.tensor([s.step for s in states], dtype=torch.int32, device="cpu")
        start_frame_idxs = torch.tensor(
            [s.actual_frame_idx for s in states], dtype=torch.int32, device="cpu"
        )

        if is_speech_mask is None:
            # Mirror the single-state path: when blank_threshold is set,
            # auto-compute a per-(stream, frame) mask so blank-dominant
            # frames skip without launching a kernel.  ``min(dim=batch)``
            # in the single-state path becomes a no-op for batch=1, so
            # the streaming batched form just gates on the per-row blank
            # log-prob directly.
            blank_log_thresh = self._blank_log_thresh
            if blank_log_thresh is not None:
                # One comparison into a reused device buffer, one DMA into
                # reused page-locked memory, one event wait — instead of two
                # kernels plus a pageable ``.cpu()``, which synchronises the
                # whole stream to stage a kilobyte.  ``bool`` viewed as ``uint8``
                # rather than a ``.to(uint8)`` cast: same bytes, no second pass.
                self._ensure_mask_buffers(n, chunk_t, log_probs.device)
                assert self._mask_dev is not None and self._mask_host is not None
                dev_view = self._mask_dev[:n, :chunk_t]
                torch.lt(log_probs[:, :, cfg.blank_id], blank_log_thresh, out=dev_view)
                host_view = self._mask_host[:n, :chunk_t]
                host_view.copy_(dev_view, non_blocking=True)
                if self._mask_event is not None:
                    self._mask_event.record()
                    self._mask_event.synchronize()
                mask_tensor = host_view.view(torch.uint8)
            else:
                mask_tensor = torch.empty(0, dtype=torch.uint8, device="cpu")
        else:
            mask_tensor = is_speech_mask.to(
                dtype=torch.uint8, device="cpu", copy=False
            ).contiguous()
            if mask_tensor.dim() != 2 or mask_tensor.size(0) != n or mask_tensor.size(1) != chunk_t:
                raise ValueError(
                    f"is_speech_mask must be (N={n}, chunk_T={chunk_t}); "
                    f"got {tuple(mask_tensor.shape)}"
                )

        self._mod.ctc_beam_search_chunk_batched(
            state_ptrs,
            log_probs,
            mask_tensor,
            start_steps,
            start_frame_idxs,
            cfg.beam_size,
            cfg.blank_id,
            cfg.blank_threshold,
            batch,
            vocab_size,
            self._max_seq_len,
            1 if cfg.use_paged_memory else 0,
            cfg.page_size,
            1 if self._use_cuda_graphs else 0,
        )

        # Mirror the per-frame counter advance the single-state path does:
        # the C++ launcher decoded ``min(active_frames, max_seq_len - step)``
        # non-blank frames; ``actual_frame_idx`` advances by the full chunk
        # length when the step cap isn't hit (the common case during normal
        # streaming).  Writing it as ``+= chunk_t`` matches the existing
        # ``decode_chunk`` implementation above.
        new_steps = start_steps.tolist()
        for i, s in enumerate(states):
            s.step = int(new_steps[i])
            s.actual_frame_idx += chunk_t
        nvtx_pop()

    def peek_state(
        self,
        state: Optional[StreamState] = None,
        want_times: bool = False,
    ) -> GpuDecoderResult:
        """Snapshot the current best-so-far hypothesis from ``state``.

        Workhorse for both :meth:`finalize_stream` and mid-stream interim
        results.  The underlying ``ctc_beam_search_read_state`` kernel is a
        device-to-device copy of the beam-state buffer, so this call is
        non-destructive — it can be issued after every
        :meth:`decode_chunk` / :meth:`decode_chunk_batch` to surface live
        partial transcripts without ending the stream.

        Parameters
        ----------
        state : StreamState, optional
            Explicit per-request state.  When ``None`` the internal
            default state is used.

        Returns
        -------
        GpuDecoderResult
            Decoded tokens, lengths, and scores for each batch and beam
            at the current decoder step.
        """
        s = self._resolve_state(state)
        cfg = self._config
        device = s.buffer.device
        batch = s.batch

        out_tokens = torch.empty(
            batch, cfg.beam_size, self._max_seq_len, dtype=torch.int32, device=device
        )
        out_times = _times_out(want_times, out_tokens)
        out_lengths = torch.empty(batch, cfg.beam_size, dtype=torch.int32, device=device)
        out_scores = torch.empty(batch, cfg.beam_size, dtype=torch.float32, device=device)

        use_paged = 1 if cfg.use_paged_memory else 0
        self._mod.ctc_beam_search_read_state(
            out_tokens,
            out_times,
            out_lengths,
            out_scores,
            s.buffer,
            s.step,
            batch,
            cfg.beam_size,
            s.vocab_size,
            self._max_seq_len,
            use_paged,
            cfg.page_size,
        )

        width = _readback_width([s], self._max_seq_len)
        tokens, times = _extract_tokens(
            out_tokens[..., :width],
            out_lengths,
            batch,
            cfg.beam_size,
            out_times[..., :width] if out_times.numel() else out_times,
        )
        return GpuDecoderResult(tokens=tokens, times=times, lengths=out_lengths, scores=out_scores)

    def _issue_read_states(
        self,
        states: List[StreamState],
        out_tokens: torch.Tensor,
        out_times: torch.Tensor,
        out_lengths: torch.Tensor,
        out_scores: torch.Tensor,
    ) -> None:
        """Issue the read-back for ``states`` into stacked ``(N, beam, ...)`` outputs.

        Shared by :meth:`peek_states` and :meth:`peek_states_async` so both get
        the single-launch form.  Every state must have ``batch == 1`` (the
        callers check) and the output tensors must be sized for ``len(states)``.

        Prefers ``ctc_beam_search_read_state_batched``, which reaches state ``i``
        at a constant byte delta off state 0 and so needs one shared layout —
        hence the homogeneous-vocab check.  A mixed set (only reachable by hand,
        not through the engine) falls back to the per-state launcher.
        """
        cfg = self._config
        beam = cfg.beam_size
        msl = self._max_seq_len
        use_paged = 1 if cfg.use_paged_memory else 0
        n = len(states)
        want_times = out_times.numel() > 0

        vocab_size = states[0].vocab_size
        if all(s.vocab_size == vocab_size for s in states[1:]):
            state_ptrs = torch.tensor(
                [s.buffer.data_ptr() for s in states], dtype=torch.int64, device="cpu"
            )
            steps = torch.tensor([s.step for s in states], dtype=torch.int32, device="cpu")
            self._mod.ctc_beam_search_read_state_batched(
                out_tokens.view(n, 1, beam, msl),
                out_times.view(n, 1, beam, msl) if want_times else out_times,
                out_lengths.view(n, 1, beam),
                out_scores.view(n, 1, beam),
                state_ptrs,
                steps,
                1,  # batch — one row per state, per the caller's check
                beam,
                vocab_size,
                msl,
                use_paged,
                cfg.page_size,
            )
            return

        for i, s in enumerate(states):
            self._mod.ctc_beam_search_read_state(
                out_tokens[i : i + 1],
                out_times[i : i + 1] if want_times else out_times,
                out_lengths[i : i + 1],
                out_scores[i : i + 1],
                s.buffer,
                s.step,
                s.batch,
                beam,
                s.vocab_size,
                msl,
                use_paged,
                cfg.page_size,
            )

    def peek_states(
        self,
        states: List[StreamState],
        want_times: bool = False,
    ) -> List[GpuDecoderResult]:
        """Batched non-destructive snapshot for **many states in ONE D→H sync**.

        Equivalent to calling :meth:`peek_state` once per state, but issues a
        single device→host copy for the whole ready set instead of one per
        stream.  The per-stream ``.cpu()`` in a Python loop — not the (tiny)
        token payload nor the on-GPU read kernel — is the dominant streaming
        interim-decode cost: each ``.cpu()`` is a full ``cudaStreamSynchronize``
        that drains the pipeline.  Collapsing N syncs into one keeps live
        partial transcripts while removing the per-stream stall.

        The *launches* are collapsed too, by
        ``ctc_beam_search_read_state_batched``: the per-state launcher costs
        3-4 ``cudaMemcpy2DAsync`` (flat) or one kernel (paged) **each**, so at 64
        streams the read-back was ~200 tiny GPU operations per engine step
        carrying ~0.1 ms of copy — measured as 13% of streaming wall clock, spent
        almost entirely on the host submitting them.  One kernel now covers the
        whole set, writing into its slice of one preallocated output tensor; the
        lone ``.cpu()`` then materialises every stream's tokens at once.  Returns
        one :class:`GpuDecoderResult` per input state, in order.

        States with ``batch != 1`` (not produced by the streaming engine) fall
        back to the per-state path so the batched fast path can assume one row
        per state.
        """
        n = len(states)
        if n == 0:
            return []
        if any(s.batch != 1 for s in states):
            return [self.peek_state(state=s, want_times=want_times) for s in states]

        cfg = self._config
        beam = cfg.beam_size
        msl = self._max_seq_len
        device = states[0].buffer.device

        out_tokens = torch.empty(n, beam, msl, dtype=torch.int32, device=device)
        out_times = _times_out(want_times, out_tokens)
        out_lengths = torch.empty(n, beam, dtype=torch.int32, device=device)
        out_scores = torch.empty(n, beam, dtype=torch.float32, device=device)

        self._issue_read_states(states, out_tokens, out_times, out_lengths, out_scores)

        # Single device→host sync for the entire ready set; the emission frames
        # ride in the same one rather than costing a second.
        width = _readback_width(states, msl)
        out_tokens_cpu = out_tokens[..., :width].cpu()
        out_lengths_cpu = out_lengths.cpu()
        out_times_cpu = out_times[..., :width].cpu() if want_times else None
        all_beams = _CPP.extract_beam_tokens(out_tokens_cpu, out_lengths_cpu, beam)
        results: List[GpuDecoderResult] = []
        for i in range(n):
            beams = all_beams[i]
            results.append(
                GpuDecoderResult(
                    tokens=[beams],
                    times=(
                        _LazyTimes(out_times_cpu[i : i + 1], out_lengths_cpu[i : i + 1], 1, beam)
                        if out_times_cpu is not None
                        else []
                    ),
                    lengths=out_lengths[i : i + 1],
                    scores=out_scores[i : i + 1],
                )
            )
        return results

    def read_final_states(
        self,
        states: List[StreamState],
        want_times: bool = False,
    ) -> List[Tuple[List[List[int]], List[float], Optional[Sequence]]]:
        """End-of-stream read-back for many streams at once.

        What :meth:`finalize_stream` returns per stream — every beam, its
        scores, and the emission frames when asked — for the whole set of
        streams that end in one tick, from one batched read kernel and one
        device→host read-back.  Per stream, ``finalize_stream`` + the
        ``scores.cpu()`` its caller needs cost three synchronising copies and a
        launch each; 64 streams ending in a backlog were ~11 ms of GPU idle per
        97 ms run.

        Returns ``(beams, scores, times)`` per state, in order: ``beams`` is the
        ``[beam][token]`` list ``finalize_stream(...).tokens[0]`` holds,
        ``scores`` the matching ``[beam]`` floats, ``times`` indexable as
        ``[0][beam]`` like ``finalize_stream(...).times`` (``None`` unless
        ``want_times``).  States with ``batch != 1`` take the per-state path.
        """
        n = len(states)
        if n == 0:
            return []
        if any(s.batch != 1 for s in states):
            out = []
            for s in states:
                r = self.peek_state(state=s, want_times=want_times)
                scores = r.scores.cpu().tolist()[0] if r.scores is not None else []
                out.append(
                    (r.tokens[0] if r.tokens else [], scores, r.times if want_times else None)
                )
            return out

        cfg = self._config
        beam = cfg.beam_size
        msl = self._max_seq_len
        device = states[0].buffer.device
        out_tokens = torch.empty(n, beam, msl, dtype=torch.int32, device=device)
        out_times = _times_out(want_times, out_tokens)
        out_lengths = torch.empty(n, beam, dtype=torch.int32, device=device)
        out_scores = torch.empty(n, beam, dtype=torch.float32, device=device)
        self._issue_read_states(states, out_tokens, out_times, out_lengths, out_scores)

        width = _readback_width(states, msl)
        tokens_cpu = out_tokens[..., :width].cpu()
        lengths_cpu = out_lengths.cpu()
        scores = out_scores.cpu().tolist()
        times_cpu = out_times[..., :width].cpu() if want_times else None
        all_beams = _CPP.extract_beam_tokens(tokens_cpu, lengths_cpu, beam)
        return [
            (
                all_beams[i],
                scores[i],
                (
                    _LazyTimes(times_cpu[i : i + 1], lengths_cpu[i : i + 1], 1, beam)
                    if times_cpu is not None
                    else None
                ),
            )
            for i in range(n)
        ]

    def peek_states_best(self, states: List[StreamState]) -> List[List[int]]:
        """Interim-partial read-back: the best hypothesis per stream, and nothing else.

        :meth:`peek_states` is the general snapshot — every beam, plus per-state
        ``lengths`` / ``scores`` views — and an interim partial uses none of that.
        The declared contract is that a partial carries the best hypothesis only
        (``OutputProcessor.fill_nbest_texts``), so everything else on that path
        is work done to be discarded.  Measured per step at 64 streams, beam 10:

        ============================  ========  ========
        stage                         general   best-only
        ============================  ========  ========
        device→host copy                77 us     ~25 us
        ``extract_beam_tokens``        171 us     ~20 us
        building ``GpuDecoderResult``  273 us       0 us
        ============================  ========  ========

        The copy shrinks because only row 0 crosses the bus; the extraction
        because it builds a tenth of the Python lists; the last row disappears
        because the two per-state device slices in a ``GpuDecoderResult`` cost
        more than everything else combined and the partial path reads neither.

        Note what is *not* here: the ``cudaStreamSynchronize``.  It is 77 us of
        the 608 — the smallest piece, and the only one
        ``overlap_partial_readback`` moves.

        States with ``batch != 1`` (not produced by the streaming engine) fall
        back to the per-state path, trimmed the same way.
        """
        n = len(states)
        if n == 0:
            return []
        if any(s.batch != 1 for s in states):
            return [_best_tokens(self.peek_state(state=s)) for s in states]

        cfg = self._config
        beam = cfg.beam_size
        msl = self._max_seq_len
        device = states[0].buffer.device
        # Shares the persistent device buffers with the overlapped path.  Only
        # one of the two runs in a given engine (``overlap_partial_readback``
        # selects it), and in any case both issue on the same stream, so a later
        # write is ordered behind the copy that reads it.
        self._ensure_peek_buffers(n, beam, msl, device)
        assert self._peek_dev_tokens is not None  # postcondition of _ensure_peek_buffers
        assert self._peek_dev_lengths is not None
        assert self._peek_dev_scores is not None
        dev_tok = self._peek_dev_tokens[:n]
        dev_len = self._peek_dev_lengths[:n]
        # Interim partials never carry emission frames; ``_NO_TIMES`` is the
        # launcher's "skip the times write".
        self._issue_read_states(states, dev_tok, _NO_TIMES, dev_len, self._peek_dev_scores[:n])

        # One beam over the bus, and one sync for the whole ready set.
        tokens_cpu = dev_tok[:, :1, : _readback_width(states, msl)].cpu()
        lengths_cpu = dev_len[:, :1].cpu()
        return [rows[0] for rows in _CPP.extract_beam_tokens(tokens_cpu, lengths_cpu, 1)]

    # ------------------------------------------------------------------
    # Pipelined (non-blocking) interim read-back
    # ------------------------------------------------------------------

    def _ensure_peek_buffers(self, n: int, beam: int, msl: int, device: torch.device) -> None:
        """(Re)allocate the persistent peek device/pinned buffers to hold ``n``."""
        if (
            self._peek_dev_tokens is not None
            and self._peek_cap >= n
            and self._peek_dev_tokens.device == device
        ):
            return
        self._peek_cap = n
        self._peek_dev_tokens = torch.empty(n, beam, msl, dtype=torch.int32, device=device)
        self._peek_dev_lengths = torch.empty(n, beam, dtype=torch.int32, device=device)
        # Scores are required by the read kernel but unused for interim
        # partials; keep a discardable device buffer (never copied to host).
        self._peek_dev_scores = torch.empty(n, beam, dtype=torch.float32, device=device)
        # The host side is **one beam wide**: an interim partial carries the best
        # hypothesis only, so the runner-up rows would cross the bus, become
        # Python lists and then be marshalled over the PyO3 boundary for nothing.
        pin = device.type == "cuda"
        self._peek_host_tokens = torch.empty(n, 1, msl, dtype=torch.int32, pin_memory=pin)
        self._peek_host_lengths = torch.empty(n, 1, dtype=torch.int32, pin_memory=pin)

    def peek_states_async(self, states: List[StreamState]) -> Optional["PeekHandle"]:
        """Issue a **non-blocking** batched interim read-back.

        Runs the per-state read kernels into persistent device buffers, then
        kicks off an async device→host copy into persistent pinned buffers and
        records a CUDA event — **without synchronising**.  The caller consumes
        the result on a later step via :meth:`peek_states_collect`, by which
        time a full encoder+decode step has elapsed so the copy is already
        complete.  This removes the per-step blocking ``cudaStreamSynchronize``
        from the streaming critical path (it was ≈ the decode compute itself);
        partials lag exactly one emit step (~one chunk), which the engine's
        interactive contract allows.  The final transcript still comes from the
        blocking :meth:`finalize_stream`, so end-of-stream output is unaffected.

        Returns ``None`` for an empty set.  States with ``batch != 1`` fall back
        to an eager (blocking) snapshot wrapped in the handle.
        """
        n = len(states)
        if n == 0:
            return None
        cfg = self._config
        beam = cfg.beam_size
        msl = self._max_seq_len
        if any(s.batch != 1 for s in states):
            # Trimmed to one row here too, so the contract does not depend on
            # which branch a cohort happened to take.
            return PeekHandle(
                n=n,
                beam=1,
                eager=[_best_only(self.peek_state(state=s)) for s in states],
            )

        device = states[0].buffer.device
        self._ensure_peek_buffers(n, beam, msl, device)
        assert self._peek_dev_tokens is not None  # postcondition of _ensure_peek_buffers
        assert self._peek_dev_lengths is not None
        assert self._peek_dev_scores is not None
        dev_tok = self._peek_dev_tokens[:n]
        dev_len = self._peek_dev_lengths[:n]
        dev_sco = self._peek_dev_scores[:n]
        # Interim partials never carry emission frames — the empty ``_NO_TIMES``
        # sentinel is the launcher's "skip the times write".  Passing it
        # explicitly rather than omitting the argument: this call site is opt-in
        # (``overlap_partial_readback``) and therefore untested, and it silently
        # kept an 11-argument shape after the times buffer was added to the
        # binding, so every stream under the overlapped read-back died with a
        # TypeError and finalised empty.
        self._issue_read_states(states, dev_tok, _NO_TIMES, dev_len, dev_sco)
        # A contiguous (n, 1, width) view at the front of the pinned buffer, so
        # the copy stays one async transfer.
        width = _readback_width(states, msl)
        assert self._peek_host_tokens is not None  # postcondition of _ensure_peek_buffers
        host_tok = self._peek_host_tokens.view(-1)[: n * width].view(n, 1, width)
        host_len = self._peek_host_lengths[:n]
        host_tok.copy_(dev_tok[:, :1, :width], non_blocking=True)
        host_len.copy_(dev_len[:, :1], non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        return PeekHandle(
            n=n,
            beam=1,  # the buffers' width, and the interim contract: best only
            event=ev,
            tokens_cpu=host_tok,
            lengths_cpu=host_len,
        )

    def peek_states_collect(self, handle: Optional["PeekHandle"]) -> List[GpuDecoderResult]:
        """Materialise the tokens from a :meth:`peek_states_async` handle.

        Synchronises on the recorded event (cheap — the copy completed during
        the intervening step) and reads the pinned host buffers into Python
        token lists.  Only ``tokens`` are populated (interim partials don't use
        scores).
        """
        if handle is None:
            return []
        if handle.eager is not None:
            return handle.eager
        assert handle.event is not None  # a non-eager handle carries the async trio
        assert handle.tokens_cpu is not None
        assert handle.lengths_cpu is not None
        handle.event.synchronize()
        n, beam = handle.n, handle.beam
        # Same C++ read-back the blocking path uses.  The Python double loop this
        # replaces cost more than the sync it was introduced to hide: ``n * beam``
        # ``.tolist()`` calls per emit step, on the step thread, holding the GIL —
        # which is why the overlapped path measured *slower* than the blocking one.
        all_beams = _CPP.extract_beam_tokens(handle.tokens_cpu, handle.lengths_cpu, beam)
        return [
            GpuDecoderResult(tokens=[all_beams[i]], lengths=None, scores=None) for i in range(n)
        ]

    def finalize_stream(
        self,
        state: Optional[StreamState] = None,
        want_times: bool = False,
    ) -> GpuDecoderResult:
        """Read the final hypothesis from ``state`` at end-of-stream.

        Identical to :meth:`peek_state` — the C++ side does not perform any
        terminal bookkeeping, it just copies the current beam state out.
        Kept as a separate name so end-of-stream call sites read clearly.
        """
        return self.peek_state(state=state, want_times=want_times)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def config(self) -> GpuDecoderConfig:
        """The configuration used to build this decoder."""
        return self._config

    @property
    def step(self) -> int:
        """Current timestep of the internal default state."""
        return self._state.step if self._state is not None else 0
