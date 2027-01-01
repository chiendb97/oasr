# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Where voice activity meets the engine: one offline splitter, one streaming stage.

Two entry points, because the two flows want different things from the same
three components:

* **offline** — :class:`OfflineVadSegmenter` turns a whole waveform into speech
  spans, which the engine fans out through the machinery ``longform.py`` already
  has.  Only the *splitter* changes; ``LongFormTracker.register`` has always
  taken arbitrary per-child start offsets, and ``_stitch`` has always shifted
  token timestamps and word timings into file time, so a VAD cut needs none of
  that rewritten.
* **streaming** — :class:`StreamingVadStage` holds one segmenter and one
  endpointer per live stream and advances them from whatever per-frame signal
  the tick produced.  Which signal that is decides where the stage sits: an
  ASR-derived detector is fed the encoder's output and therefore runs *behind*
  the encoder, so it can label audio and end a turn but never decide what gets
  encoded; a waveform detector is fed the audio as it arrives and runs *ahead* of
  it, which is what makes :meth:`StreamingVadStage.should_encode` a gate rather
  than a report.  ``vad.mode="segment"`` is the mode that uses the second.

Waveform detectors run on **CPU by default**, in both flows: the audio is on the
host, and ``energy`` is a few pooling ops over it.  ``VadConfig.device`` moves
one to the GPU, where it gets a high-priority stream of its own -- Silero's
recurrence is a chain of small kernels that would otherwise queue behind the
encoder's -- so its read-back never waits for encoder work.  Offline, the
splitter is called once per *batch* of requests (:meth:`spans_many`), off the
step loop unless the engine is idle (``ASREngine._submit_vad``); per request at
batch 1 on the admitting thread it capped the fast models' throughput.
"""

from __future__ import annotations

import contextlib
import logging
import math
import threading
from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Deque, Dict, List, Optional, Sequence, Tuple

import torch

from oasr.utils.capture_guard import cuda_work
from oasr.vad import (
    SPEECH_STARTED,
    EndpointDecision,
    Endpointer,
    SpeechSegment,
    SpeechSegmenter,
    VadConfig,
    VadEvent,
    build_detector,
    get_vad_spec,
)
from oasr.vad.detector import SpeechDetector, VadState, as_rows

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .request import Request

logger = logging.getLogger(__name__)

__all__ = ["OfflineVadSegmenter", "StreamingVadStage", "StreamVadState"]

#: The most new audio, in seconds, a waveform detector classifies in one call for a
#: stream that ends at an endpoint.  A live stream brings a fraction of it per tick.
#: A recording sent at once is taken in pieces this long, so that little of it is
#: judged past the endpoint that ends it.
AUDIO_SLICE_S = 5.0


class OfflineVadSegmenter:
    """Whole waveform → speech spans, for the offline fan-out.

    Parameters
    ----------
    config : VadConfig
        Already resolved for the offline service mode.
    device : torch.device
        Where the detector runs.
    """

    #: Padded ``(row, frame)`` slots one detector call may hold.  The recurrence
    #: is the one step that needs that layout (a sorted batch keeps it nearly
    #: full); 65,536 slots is ~35 minutes of Silero frames, 64 MiB of LSTM
    #: input and output.  A single longer waveform still runs alone.
    BATCH_SLOTS = 1 << 16

    def __init__(self, config: VadConfig, device: torch.device) -> None:
        self._cfg = config
        self._device = device
        self._detector = build_detector(config, device=device)
        #: The longest span :meth:`spans` returns, in samples (``0``: unbounded).
        self._cap_samples = (
            0
            if config.max_speech_s is None
            else max(1, int(float(config.max_speech_s) * int(config.sample_rate)))
        )
        #: The detector's own stream on CUDA.  The offline detector runs on the
        #: VAD admission thread, and its read-back must wait for its own kernels
        #: only, not for the encoder work queued on the engine's stream.
        self._stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device, priority=-3) if device.type == "cuda" else None
        )
        #: One detector call at a time: the admitting thread classifies when the
        #: engine is idle and the VAD thread when it is not, and the two may
        #: overlap for the length of one call.  The detector reuses its buffers.
        self._call_lock = threading.Lock()

    @property
    def detector(self) -> SpeechDetector:
        return self._detector

    @property
    def max_span_samples(self) -> int:
        """The longest span :meth:`spans` returns, in samples; ``0`` if unbounded."""
        return self._cap_samples

    def _probabilities(self, waveform: torch.Tensor) -> List[float]:
        """The detector's per-frame speech probability over the whole waveform."""
        return self.probabilities_many([waveform])[0]

    def probabilities_many(self, waveforms: Sequence[torch.Tensor]) -> List[List[float]]:
        """Per-frame speech probabilities of every waveform, in as few calls as fit.

        Shortest first, so each call's rows are of similar length and its
        padded recurrence layout (:data:`BATCH_SLOTS`) is mostly real frames.
        """
        waves = [torch.as_tensor(w, dtype=torch.float32).reshape(-1) for w in waveforms]
        out: List[List[float]] = [[] for _ in waves]
        if not waves:
            return out
        frame = max(1.0, float(self._detector.seconds_per_frame) * float(self._cfg.sample_rate))
        order = sorted(range(len(waves)), key=lambda i: int(waves[i].numel()))
        group: List[int] = []
        for i in order:
            frames = int(waves[i].numel() / frame) + 1
            if group and (len(group) + 1) * frames > self.BATCH_SLOTS:
                self._detect_group(waves, group, out)
                group = []
            group.append(i)
        self._detect_group(waves, group, out)
        return out

    def _detect_group(
        self, waves: List[torch.Tensor], group: List[int], out: List[List[float]]
    ) -> None:
        if not group:
            return
        batch = [waves[i] for i in group]
        with self._call_lock:
            if self._stream is None:
                rows = self._detector.detect_many(batch)
            else:
                # Possibly off the step thread, so never inside a graph capture:
                # the step thread's captures run in global mode, where this
                # call's allocations and read-back would fail and take the
                # capture down with them.  Shared, so it still overlaps steps.
                with cuda_work(), torch.cuda.stream(self._stream):
                    rows = self._detector.detect_many(batch)
        for i, row in zip(group, rows):
            out[i] = row

    def _segments_from(self, probs: List[float], total_samples: int) -> List[SpeechSegment]:
        if not probs:
            return []
        segmenter = SpeechSegmenter(self._cfg, self._detector.seconds_per_frame)
        return segmenter.run(probs, total_seconds=total_samples / float(self._cfg.sample_rate))

    def segments(self, waveform: torch.Tensor) -> List[SpeechSegment]:
        """Speech spans in seconds, request-relative."""
        return self._segments_from(self._probabilities(waveform), int(waveform.numel()))

    def spans(self, waveform: torch.Tensor) -> Optional[List[Tuple[int, int]]]:
        """Speech spans as ``[start_sample, end_sample)`` pairs, or ``None``.

        ``None`` means *do not fan out* and is returned for the two cases where
        splitting would be worse than not splitting: no speech was found at all
        (the request should still decode, and produce whatever it produces
        rather than silently returning nothing), and a single span that already
        covers the whole waveform (fanning out to one child would add a hop for
        no cut).

        Spans that **touch** are merged first, and that is load-bearing rather
        than tidying: the fan-out decodes each span as an independent request
        with no shared context and no overlap to dedup against, which is sound
        for a cut that lands in a silence and wrong for one that does not.  A
        boundary with no gap on either side drops no audio, so it buys the
        encoder nothing and costs the word that straddles it.  ``max_speech_s``
        is the way in — :class:`~oasr.vad.SpeechSegmenter` closes a run that
        reaches the cap *at the current frame* rather than at a silence — and a
        real gap shorter than twice ``speech_pad_ms`` is the other, since the
        padding then meets in the middle.

        The merge alone leaves a span **unbounded**, though: continuous read speech
        rarely pauses for ``min_silence_ms``, so a 900 s chapter came back as one
        span covering the file, and an encoder whose memory grows with its input
        ran out of memory on it.  Every span is therefore cut again to at most
        ``max_speech_s``, and the cut is placed where the detector heard the
        longest pause (:meth:`_cut`).  It is a pause between words
        rather than the arbitrary frame the segmenter stopped at.
        """
        return self.spans_many([waveform])[0]

    def spans_many(
        self, waveforms: Sequence[torch.Tensor]
    ) -> List[Optional[List[Tuple[int, int]]]]:
        """:meth:`spans` of every waveform, with the detector batched across them."""
        probs = self.probabilities_many(waveforms)
        return [self._spans_from(p, int(w.numel())) for w, p in zip(waveforms, probs)]

    def _spans_from(
        self, probs: List[float], total_samples: int
    ) -> Optional[List[Tuple[int, int]]]:
        if total_samples <= 0:
            return None
        rate = float(self._cfg.sample_rate)
        pairs: List[Tuple[int, int]] = []
        for segment in self._segments_from(probs, total_samples):
            start = max(0, int(round(segment.start * rate)))
            end = min(total_samples, int(round(segment.end * rate)))
            if end <= start:
                continue
            if pairs and start <= pairs[-1][1]:
                pairs[-1] = (pairs[-1][0], max(pairs[-1][1], end))
                continue
            pairs.append((start, end))
        if not pairs:
            return None
        pairs = self._bounded(pairs, probs)
        if len(pairs) == 1 and pairs[0] == (0, total_samples):
            return None
        return pairs

    def pieces(self, waveform: torch.Tensor) -> List[Tuple[int, int]]:
        """The whole waveform as ``[start, end)`` pieces of at most ``max_speech_s``.

        The splitter behind ``long_form``, which decodes the whole file, so
        nothing is classified as non-speech and dropped first.  The waveform is
        one span, cut by :meth:`_bounded`. Each cut lands in the longest pause
        in the second half of the allowance, and only the middle of a pause
        longer than twice ``speech_pad_ms`` is left out.

        ``long_form`` used to cut every ``window`` seconds wherever that fell,
        so windows started and ended in the middle of words. Whisper large-v3
        answered some such windows with a word or two: "Ah." for 30 s that hold
        64 words, which it transcribes in full when the same audio starts and
        ends in a pause (2026-11-09).
        """
        total = int(waveform.numel())
        if total <= 0:
            return []
        if self._cap_samples <= 1 or total <= self._cap_samples:
            return [(0, total)]
        return self._bounded([(0, total)], self._probabilities(waveform))

    def _bounded(
        self, pairs: List[Tuple[int, int]], probs: Sequence[float]
    ) -> List[Tuple[int, int]]:
        """Cut every span longer than the cap into pieces of at most the cap.

        Each cut falls in the second half of the remaining allowance, so a piece
        is at least half the cap long and the cuts do not multiply.  See
        :meth:`_cut` for what happens to the pause it lands in.
        """
        cap = self._cap_samples
        if cap <= 1:
            return pairs
        out: List[Tuple[int, int]] = []
        for start, end in pairs:
            while end - start > cap:
                left_end, right_start = self._cut(probs, start, end, start + cap // 2, start + cap)
                out.append((start, left_end))
                if right_start >= end:
                    break  # the rest of the span is the pause: nothing to decode
                start = right_start
            else:
                out.append((start, end))
        return out

    def _cut(
        self, probs: Sequence[float], start: int, end: int, lo: int, hi: int
    ) -> Tuple[int, int]:
        """Where a span ``[start, end)`` is cut, in ``[lo, hi]``: ``(left_end, right_start)``.

        A pause is a run of frames below ``neg_threshold``, the level at which
        the segmenter would end a run, and the cut goes in the longest pause the
        window holds (ties to the later one, which keeps pieces longer).  A
        pause longer than twice ``speech_pad_ms`` is treated as a segment
        boundary: each side keeps ``speech_pad_ms`` of it and the middle is
        dropped.  Splitting it in half instead left close to a second of silence
        at a piece's edge, and Zipformer CTC filled it with words that were
        never spoken ("he said", 2026-11-09).  A shorter pause is cut in its
        middle, so the pieces touch.  With no pause in the window, the cut goes
        in the least speech-like frame, because the bound holds anyway.
        """
        frame = float(self._detector.seconds_per_frame) * float(self._cfg.sample_rate)
        first = max(0, int(math.ceil(lo / frame)))
        last = min(len(probs), int(hi // frame))  # frames whose start is <= hi
        if last <= first:
            return hi, hi
        neg = float(self._cfg.neg_threshold if self._cfg.neg_threshold is not None else 0.0)
        best: Optional[Tuple[int, int]] = None
        run: Optional[int] = None
        for f in range(first, last):
            if probs[f] < neg:
                run = f if run is None else run
                if best is None or f - run >= best[1] - best[0]:
                    best = (run, f)
            else:
                run = None
        if best is None:
            quietest = min(range(first, last), key=lambda f: (probs[f], -f))
            cut = min(hi, max(lo, int(round((quietest + 0.5) * frame))))
            return cut, cut
        # The whole pause, not only the part inside the window: a piece's edge
        # silence is what matters, and the window clips it.
        a, b = best
        while a > 0 and probs[a - 1] < neg and (a - 1) * frame > start:
            a -= 1
        while b + 1 < len(probs) and probs[b + 1] < neg and (b + 1) * frame < end:
            b += 1
        pause_start, pause_end = a * frame, (b + 1) * frame
        pad = self._cfg.speech_pad_seconds * float(self._cfg.sample_rate)
        if pause_end - pause_start > 2.0 * pad:
            left_end = max(start + 1, min(hi, int(round(pause_start + pad))))
            if pause_end + pad >= end:
                return left_end, end  # nothing but the pause follows
            return left_end, max(left_end, int(round(pause_end - pad)))
        cut = min(hi, max(lo, int(round((pause_start + pause_end) / 2.0))))
        return cut, cut


class StreamVadState:
    """One live stream's segmenter, endpointer and reporting clock."""

    __slots__ = (
        "segmenter",
        "endpointer",
        "detector_state",
        "pending",
        "decision",
        "frames",
        "carry",
    )

    def __init__(self, segmenter: SpeechSegmenter, endpointer: Optional[Endpointer]) -> None:
        self.segmenter = segmenter
        self.endpointer = endpointer
        self.detector_state: Optional[VadState] = None
        #: Events produced this tick, drained by the executor into the output.
        self.pending: List[VadEvent] = []
        #: The endpoint decision this stream has reached, if any.
        self.decision: Optional[EndpointDecision] = None
        self.frames = 0
        #: Waveform detectors only: the samples of the last chunk that did not
        #: fill a whole analysis frame.  Dropping them instead would shorten the
        #: stream by up to one frame per chunk, so a detector's clock would drift
        #: away from the encoder's a few milliseconds at a time — the class of
        #: error whose output stays entirely plausible.
        self.carry: Optional[torch.Tensor] = None


class StreamingVadStage:
    """Per-tick speech activity across the whole live pool.

    Built once per engine and driven from the streaming executor.  The detector
    call is **batched across streams** — never one call per stream — for the same
    reason the feature path packs the pool into a single fbank: at streaming
    cadence what a launch costs is the host issuing it, and 146 per-stream copies
    per step once accounted for 21 % of the streaming step's wall clock before
    they became a single multi-tensor op.

    Two feeds, chosen by the configured detector's declared ``consumes``:

    * an **ASR-derived** detector is advanced from the tick's encoder output
      (:meth:`advance_from_map`).  It needs no batching of its own — the ASR has
      already produced one tensor for the whole cohort, so this stage slices
      rather than gathers.  It runs *after* the encoder, so it can label audio
      and end a turn but can never decide what the encoder sees.
    * a **waveform** detector is advanced from the audio as it is fed
      (:meth:`advance_audio`), which puts it *ahead* of the encoder and is what
      makes :meth:`should_encode` a real gate.  That is the second half of the
      pairing every production system ships: a cheap pre-ASR detector deciding
      what to encode, and an ASR-derived one deciding when a turn ended.
    """

    def __init__(
        self,
        config: VadConfig,
        *,
        seconds_per_frame: float,
        device: torch.device,
        detector_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._cfg = config
        self._spf = float(seconds_per_frame)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self._device = device
        self._detector = build_detector(
            config, device=device, seconds_per_frame=seconds_per_frame, **(detector_kwargs or {})
        )
        #: The detector's own stream on CUDA, at high priority.  The detector
        #: runs behind the encoder forward unless it gates, and on the engine's
        #: stream its read-back would wait for that forward; a recurrent
        #: detector is also a chain of small kernels, each of which would queue
        #: behind the encoder's.  Per-stream state lives on this stream only.
        self._stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device, priority=-3) if device.type == "cuda" else None
        )
        self._states: Dict[str, StreamVadState] = {}
        #: Audio fed but not yet classified, per stream that has any.  Keyed
        #: independently of ``_states`` because a whole-waveform streaming request
        #: is fed at ``admit`` time, which is before the scheduler promotes it and
        #: therefore before :meth:`open` runs.
        self._audio: Dict[str, Deque[torch.Tensor]] = {}
        spec = get_vad_spec(str(config.backend))
        self._consumes = spec.consumes
        self._stateful = spec.stateful
        self._pad_s = config.speech_pad_seconds
        if self.needs_audio:
            framing = self._detector.framing
            if framing is None:
                raise ValueError(
                    f"vad backend={config.backend!r} consumes a waveform but reports no "
                    "framing, so the stage cannot tell how many samples one frame "
                    "consumed and would drift against the encoder's clock"
                )
            if framing.history or framing.prefill:
                # The carry rule below keeps ``buf[frames * hop:]``, which is only
                # the untouched remainder when frames start at multiples of the
                # hop from the buffer's front.  A detector with leading context
                # needs a different rule, and guessing one would misalign every
                # boundary it reports.
                raise NotImplementedError(
                    f"vad backend={config.backend!r} declares history/prefill framing, "
                    "which the incremental waveform feed does not carry yet"
                )
            self._hop = int(framing.hop)
            self._min_samples = int(framing.min_samples)
            self._slice = max(self._min_samples, int(AUDIO_SLICE_S * int(config.sample_rate)))
        else:
            self._hop = 0
            self._min_samples = 0
            self._slice = 0

    @property
    def detector(self) -> SpeechDetector:
        return self._detector

    @property
    def seconds_per_frame(self) -> float:
        return self._detector.seconds_per_frame

    @property
    def consumes(self) -> str:
        """What this stage's detector is fed — ``"waveform"`` or an ASR tensor."""
        return self._consumes

    @property
    def needs_audio(self) -> bool:
        """Whether the executor must tee the fed waveform into this stage."""
        return self._consumes == "waveform"

    @property
    def gates_encoder(self) -> bool:
        """Whether this stage decides which encoder windows actually run."""
        return self._cfg.gates_encoder

    @property
    def pad_seconds(self) -> float:
        """``speech_pad_ms`` in seconds — the gate's margin on both sides."""
        return self._pad_s

    # -- lifecycle ----------------------------------------------------------

    def open(
        self,
        request_id: str,
        *,
        endpoint: bool = False,
        endpoint_silence_ms: Optional[int] = None,
    ) -> StreamVadState:
        """Allocate this stream's policy state.

        ``endpoint`` is per stream rather than per engine so a request can ask
        for ``single_utterance`` on an engine whose default mode only observes —
        which is how every provider exposes it, as a per-request flag.

        ``endpoint_silence_ms`` overrides the trailing silence by **rewriting**
        the rule that carries one, not by appending a rule.  An extra clause can
        only ever make the disjunction fire *sooner*, so a caller asking for a
        longer silence would have been silently ignored — precisely the failure
        this option exists to prevent.
        """
        cfg = self._cfg
        if endpoint_silence_ms is not None:
            cfg = self._with_silence_override(cfg, float(endpoint_silence_ms) / 1000.0)
        segmenter = SpeechSegmenter(cfg, self.seconds_per_frame)
        wants_endpoint = endpoint or cfg.endpoints
        endpointer = Endpointer(cfg, self.seconds_per_frame) if wants_endpoint else None
        state = StreamVadState(segmenter, endpointer)
        if self._stateful:
            with self._on_stream():
                state.detector_state = self._detector.new_state(1)
        self._states[request_id] = state
        return state

    def _on_stream(self) -> Any:
        """Where the detector's device work goes: its own stream, if it has one."""
        return contextlib.nullcontext() if self._stream is None else torch.cuda.stream(self._stream)

    def close(self, request_id: str) -> None:
        self._states.pop(request_id, None)
        self._audio.pop(request_id, None)

    def state(self, request_id: str) -> Optional[StreamVadState]:
        return self._states.get(request_id)

    @staticmethod
    def _with_silence_override(cfg: VadConfig, seconds: float) -> VadConfig:
        rules = []
        for rule in cfg.endpoint_rules or ():
            if rule.min_trailing_silence_s > 0.0 and rule.must_contain_nonsilence:
                rules.append(replace(rule, min_trailing_silence_s=seconds))
            else:
                rules.append(rule)
        return replace(cfg, endpoint_rules=tuple(rules))

    # -- per tick ------------------------------------------------------------

    def advance(
        self,
        request_ids: Sequence[str],
        tensor: torch.Tensor,
        lengths: torch.Tensor,
        *,
        decoded_any: Optional[Sequence[bool]] = None,
    ) -> None:
        """Feed one cohort's new frames into every member's policy state.

        ``tensor`` is whatever the detector's ``consumes`` names, batched in the
        same row order as ``request_ids``.  One detector call, one device→host
        transfer, then pure Python over a few hundred floats per stream.
        """
        if not request_ids:
            return
        probs, frame_lengths = self._detector.detect_from_asr(tensor, lengths)
        rows = as_rows(probs, frame_lengths)
        for index, request_id in enumerate(request_ids):
            state = self._states.get(request_id)
            if state is None or index >= len(rows):
                continue
            row = rows[index]
            if not row:
                continue
            flag = None
            if decoded_any is not None and index < len(decoded_any):
                flag = bool(decoded_any[index])
            self._consume_row(state, row, flag)

    def advance_from_map(
        self,
        requests: Sequence["Request"],
        tensor_map: Dict[str, torch.Tensor],
    ) -> None:
        """Advance every stream from this tick's per-request chunk tensors.

        The tensors arrive one per request — that is the streaming backend's
        output shape — so they are grouped by chunk width and concatenated into
        one call per width.  In steady state every stream is fed the same chunk,
        so there is exactly one group and exactly one detector launch for the
        whole pool.

        The concatenation copies the cohort's log-probs: at 64 streams, a 16
        frame chunk and a 5 000-token vocabulary that is 20 MB per tick, which
        is well under a millisecond of bandwidth and is the price of keeping the
        detector's declared input shape honest.  It is also the *safe* read:
        a captured-graph backend hands out one output buffer per shape key, so a
        tensor from this map is live only until the next replay.
        """
        groups: Dict[int, List[str]] = {}
        for request in requests:
            request_id = request.request_id
            tensor = tensor_map.get(request_id)
            if tensor is None or request_id not in self._states:
                continue
            groups.setdefault(int(tensor.size(-2)), []).append(request_id)
        for width, ids in groups.items():
            if not ids:
                continue
            batch = torch.cat([tensor_map[rid] for rid in ids], dim=0)
            lengths = torch.full((len(ids),), width, dtype=torch.int64, device=batch.device)
            self.advance(ids, batch, lengths)

    # -- waveform feed (the pre-encoder gate) --------------------------------

    def feed_audio(self, request_id: str, chunk: Any) -> None:
        """Tee one fed audio chunk to this stage.

        Called from the executor's two ingestion points rather than from the
        input processor, which has no business knowing about voice activity.
        Holds a **reference**, not a copy: the same tensor is already queued for
        feature extraction, and it is released one tick later when
        :meth:`advance_audio` consumes it.
        """
        if not self.needs_audio:
            return
        state = self._states.get(request_id)
        if state is not None and state.decision is not None:
            return  # past this stream's endpoint, so not its audio
        wave = torch.as_tensor(chunk, dtype=torch.float32).reshape(-1)
        if wave.numel() == 0:
            return
        self._audio.setdefault(request_id, deque()).append(wave.to("cpu", copy=False))

    def advance_audio(self, requests: Sequence["Request"]) -> None:
        """Classify every stream's newly fed audio, batched across streams.

        Streams whose buffer does not yet hold a whole analysis frame keep it as
        carry rather than being called with nothing — a zero-frame row still
        costs a column in the padded batch.

        One detector call, on everything that is queued.  Except for a stream that
        ends at an endpoint: its audio ends there too (:meth:`audio_end`), so it is
        taken :data:`AUDIO_SLICE_S` at a time and only that far.  What follows is
        not judged, and leaves no event or segment behind.  At real time there is
        never more than one piece.
        """
        if not self.needs_audio:
            return
        live = [
            (request.request_id, state)
            for request in requests
            if (state := self._states.get(request.request_id)) is not None
            and state.decision is None
        ]
        while live:
            rows = []
            for request_id, state in live:
                buf = self._next_slice(request_id, state)
                if buf is not None:
                    rows.append((request_id, state, buf))
            if not rows:
                return
            self._classify(rows)
            live = [entry for entry in live if entry[0] in self._audio]

    def _next_slice(self, request_id: str, state: StreamVadState) -> Optional[torch.Tensor]:
        """This stream's next audio to classify: its carry, then what was fed since.

        ``None`` when that is not a whole analysis frame yet.  The slice is left
        on ``state.carry`` until the detector has answered for it, so a detector
        call that raises costs no audio.
        """
        parts = [] if state.carry is None else [state.carry]
        queue = self._audio.get(request_id)
        room = self._slice
        while queue and room > 0:
            chunk = queue.popleft()
            if state.endpointer is not None:
                if chunk.numel() > room:
                    queue.appendleft(chunk[room:])
                    chunk = chunk[:room]
                room -= chunk.numel()
            parts.append(chunk)
        if not queue:
            self._audio.pop(request_id, None)
        if not parts:
            return None
        state.carry = parts[0] if len(parts) == 1 else torch.cat(parts)
        return state.carry if state.carry.numel() >= self._min_samples else None

    def _classify(self, rows: Sequence[Tuple[str, StreamVadState, torch.Tensor]]) -> None:
        """One batched detector call over ``rows``, each pushed through its stream's policy."""
        states = [state for _, state, _ in rows]
        buffers = [buf for _, _, buf in rows]
        sizes = [int(b.numel()) for b in buffers]
        widest = max(sizes)
        if all(size == widest for size in sizes):
            # The steady state: every stream was fed the same chunk, so there is
            # nothing to pad and one op replaces a Python-level copy per stream.
            batch = torch.stack(buffers)
        else:
            batch = torch.zeros(len(buffers), widest, dtype=torch.float32)
            for slot, buf in enumerate(buffers):
                batch[slot, : buf.numel()] = buf
        lengths = torch.tensor(sizes, dtype=torch.int64)
        with self._on_stream():
            batch = batch.to(self._device)
            lengths = lengths.to(self._device)
            stacked = self._detector.stack_states([st.detector_state for st in states])
            probs, frame_lengths, new_state = self._detector.detect_streaming(
                batch, lengths, stacked
            )
            judged = as_rows(probs, frame_lengths)
            per_stream = self._detector.unstack_states(new_state, len(states))

        for index, (request_id, state, buf) in enumerate(rows):
            state.detector_state = per_stream[index]
            row = judged[index] if index < len(judged) else []
            consumed = len(row) * self._hop
            if consumed >= buf.numel():
                # The steady state when chunks are whole frames: nothing left.
                state.carry = None
            elif consumed:
                # ``clone``, not a view: the remainder is under one analysis
                # window wide, but a slice of ``buf`` keeps the *whole*
                # concatenated buffer's storage alive — which for a stream fed a
                # complete waveform at admission is the entire utterance, held
                # for the life of the stream.
                state.carry = buf[consumed:].clone()
            else:
                state.carry = buf
            if row:
                self._consume_audio_row(state, row)
            if state.decision is not None:
                # What is left is past the endpoint.
                state.carry = None
                self._audio.pop(request_id, None)

    def _consume_audio_row(self, state: StreamVadState, row: Sequence[float]) -> None:
        """:meth:`_consume_row` for a waveform trace, which stops at the endpoint.

        An ASR-derived row goes through whole, because the transcript covers every
        frame of it already.  This one was judged ahead of the encoder, and the
        stream's audio ends at the endpoint: a frame past it must not leave a
        speech event, or a segment, on a transcript that does not reach it.
        """
        endpointer = state.endpointer
        if endpointer is None:
            self._consume_row(state, row)
            return
        if endpointer.has_timeouts:
            # Measured against the segmenter's ``speech_started``, so the two
            # machines step together: speech later in the row must not cancel a
            # start timeout that had already run out before it.
            for p in row:
                self._consume_row(state, (p,))
                if state.decision is not None:
                    return
            return
        before = endpointer.consumed_frames
        state.decision = endpointer.push(row)
        row = row[: endpointer.consumed_frames - before]
        state.frames += len(row)
        state.pending.extend(state.segmenter.push(row))

    @staticmethod
    def _consume_row(
        state: StreamVadState, row: Sequence[float], decoded_any: Optional[bool] = None
    ) -> None:
        """Push one stream's new probabilities through its policy state.

        Shared by both feeds, so an ASR-derived trace and a waveform trace reach
        the same state machine by the same route — which is the whole reason the
        segmenter and the endpointer are detector-agnostic.
        """
        state.frames += len(row)
        events = state.segmenter.push(row)
        if events:
            state.pending.extend(events)
            if state.endpointer is not None:
                for event in events:
                    if event.kind == SPEECH_STARTED:
                        state.endpointer.note_speech_started()
        if state.endpointer is not None and state.decision is None:
            state.decision = state.endpointer.push(row, decoded_any=decoded_any)

    def classified_until(self, request_id: str) -> float:
        """Audio seconds of this stream the detector has actually judged."""
        state = self._states.get(request_id)
        return 0.0 if state is None else state.segmenter.elapsed

    def turn_boundary(self, request_id: str, after: float) -> Optional[float]:
        """Session time after which audio belongs to a **new** turn, or ``None``.

        ``after`` is where the open turn starts.  The answer is the end of the
        *first* confirmed speech run whose padded end falls past it — not the
        latest.  A detector running ahead of the encoder has closed runs the
        encoder has not reached yet, and the turn the encoder is in ends at the
        earliest of them.  Answering with the latest one kept a backlogged turn
        open across a silence the gate then skipped, so the encoder resumed on
        the far side with its old context and position (audit #10).

        A run after which speech resumes within the padding has no silence to
        cut at, so it is passed over.  It is
        deliberately not the same question :meth:`should_encode` answers: a turn
        boundary is a fact about audio the detector has already judged, so it can
        be acted on however far behind the encoder happens to be, while a skip
        needs the verdict *before* the encoder is dispatched.  Separating them is
        what makes ``segment`` mode do something useful on a real-time stream,
        where the encoder keeps pace with the audio and there is never enough
        lookahead to skip: the silence still gets encoded, but the turn still
        closes, so the KV cache stops growing and the next turn starts clean.
        """
        state = self._states.get(request_id)
        if state is None:
            return None
        segmenter = state.segmenter
        pad = self._pad_s
        runs = segmenter.runs_ending_after(after, pad=pad)
        for k, run in enumerate(runs):
            boundary = run.end + pad
            resumes = runs[k + 1].start if k + 1 < len(runs) else segmenter.open_run_start
            if resumes is not None and resumes <= boundary:
                # Speech resumes at or before the boundary, so there is no
                # silence to cut at: closing the turn here would reset the
                # encoder in the middle of a word, and streaming cannot replay
                # the audio to recover it.  ``max_speech_s`` is how a run closes
                # without a silence (:class:`~oasr.vad.SpeechSegmenter` cuts at
                # the current frame), and a cap is a length decision, not a turn
                # decision.
                continue
            return boundary
        return None

    def should_encode(self, request_id: str, start_s: float, end_s: float) -> bool:
        """Whether the encoder window covering ``[start_s, end_s)`` must run.

        Two conditions, and the order matters.  The window is encoded unless the
        detector has already classified past its far edge *and* nothing in it —
        widened by ``speech_pad_ms`` on both sides — is speech.  An unclassified
        window is therefore always encoded, which is the only safe direction for
        this gate: encoding silence costs time, dropping speech costs words, and
        the two mistakes are not comparable.
        """
        state = self._states.get(request_id)
        if state is None:
            return True
        pad = self._pad_s
        if state.segmenter.elapsed < end_s + pad:
            return True
        return state.segmenter.overlaps_speech(start_s - pad, end_s + pad)

    def endpointed(self, request_id: str) -> Optional[EndpointDecision]:
        """This stream's endpoint decision, if it has reached one."""
        state = self._states.get(request_id)
        return state.decision if state is not None else None

    def audio_end(self, request_id: str) -> Optional[int]:
        """The sample a waveform detector ended this stream's audio at, or ``None``.

        An endpoint is a place in the audio, not a moment: the detector reads the
        audio as it arrives, and the encoder can be seconds behind it.  The place is
        the end of the analysis frame that decided, a little past the decision's
        ``time``, which counts hops.  Everything fed before the tick that decided
        ends before it, so audio extracted in the ticks before is all kept.
        """
        state = self._states.get(request_id)
        if state is None or state.decision is None or not self.needs_audio:
            return None
        return (state.frames - 1) * self._hop + self._min_samples

    def drain_events(self, request_id: str) -> Optional[List[VadEvent]]:
        """Take this stream's events since the last drain, or ``None``."""
        state = self._states.get(request_id)
        if state is None or not state.pending:
            return None
        events = state.pending
        state.pending = []
        return events

    def finish(
        self, request_id: str
    ) -> Tuple[Optional[List[VadEvent]], Optional[List[SpeechSegment]]]:
        """Close an open run at end of audio and hand back the final view."""
        state = self._states.get(request_id)
        if state is None:
            return None, None
        events = state.pending + state.segmenter.flush()
        state.pending = []
        segments = state.segmenter.segments()
        return (events or None), (segments or None)
