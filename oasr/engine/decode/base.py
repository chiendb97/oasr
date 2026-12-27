# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Decode-strategy contract + registry.

A :class:`DecodeStrategy` turns encoder output into detokenized text.  It is the
seam that decouples *decoding* from the engine: CTC (GPU prefix-beam / WFST),
transducer, AED, and LLM families each implement this interface and register
under a name, so adding a decode family never edits the engine core.

The engine drives a strategy through ``OutputProcessor`` (a thin facade):

* **offline** — :meth:`decode_offline` over a batched encoder output (one-shot);
* **streaming** — :meth:`create_session` per admitted request, :meth:`decode_streaming_batch`
  per tick over the ready streams, :meth:`finalize` on drain, :meth:`free_session`
  on finalize/abort.

``consumes`` declares what the runner should feed the strategy: ``"log_probs"``
(CTC — encoder+head fused, the CUDA-graph fast path), ``"hidden"`` (raw encoder
states for autoregressive families that own their head/decoder), or ``"both"``
(one encoder pass + head applied — an :class:`EncodeOutput` carrying hidden
*and* log-probs, needed for CTC+AED rescoring).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)

import torch

from oasr import _plugins

from ..request import DecodingOptions, Request, RequestOutput
from .alignment import (
    AlignmentFields,
    FrameClock,
    TokenAlignment,
    alignment_fields,
    emission_fields,
    span_fields,
)

if TYPE_CHECKING:
    from oasr.models.base import BaseAsrModel

    from ..config import EngineConfig
    from ..generation import StepBudget
    from .detokenize import Detokenizer


@dataclass
class EncodeOutput:
    """Encoder products for strategies consuming more than one tensor.

    The offline executor passes a plain hidden / log-probs tensor for
    ``consumes == "hidden"`` / ``"log_probs"`` (the unchanged fast paths) and
    an :class:`EncodeOutput` for ``consumes == "both"`` — one encoder forward,
    both views.  Lengths stay a separate argument (same for every view).
    """

    hidden: Optional[torch.Tensor] = None
    log_probs: Optional[torch.Tensor] = None


class DecodeStrategy(ABC):
    """Pluggable decoding algorithm for one decode family.

    Subclasses set :attr:`decode_type` (and, for CTC, register under the
    ``decoder_type`` name e.g. ``"ctc_cuda"`` / ``"ctc_wfst"``).  Streaming
    session methods default to no-ops so stateless strategies need not override
    them.
    """

    #: Decode family this strategy serves ("ctc", "transducer", "aed", "llm").
    decode_type: ClassVar[str]
    #: Encoder output the engine feeds: "log_probs" (fused head), "hidden",
    #: or "both" (an :class:`EncodeOutput` with hidden + log-probs).
    consumes: ClassVar[str] = "log_probs"
    #: Label-synchronous AR strategies (AED / LLM) set this True and implement
    #: the incremental protocol below; the offline executor then runs bounded
    #: decoder steps per tick instead of the one-shot :meth:`decode_offline`.
    incremental: ClassVar[bool] = False
    #: Options dataclass this family owns, or ``None`` for a family with no
    #: knobs.  Resolved into :attr:`options` by the constructor — see
    #: :mod:`oasr.engine.decode.options`.  Declaring one here is what keeps a
    #: new family from having to add fields to ``EngineConfig``.
    options_cls: ClassVar[Optional[type]] = None

    def __init__(
        self,
        config: "EngineConfig",
        detok: "Detokenizer",
        model: "BaseAsrModel" = None,
    ) -> None:
        """Store the three things every strategy gets, validate the model,
        and resolve this family's options.

        The capability check lives **here** rather than only in
        :func:`build_decode_strategy` so that constructing a strategy directly —
        which is public, and what tests do — is guarded too.  A strategy whose
        model lacks the surface it will reach for should say so now, with the
        missing members named, instead of raising ``AttributeError`` from the
        middle of a decode.
        """
        from oasr.models.interfaces import require_capability

        from .options import build_options

        require_capability(model, self.decode_type, decode_method=self.decode_type)
        self._config = config
        self._detok = detok
        self._model = model
        #: This family's resolved options (``None`` when ``options_cls`` is).
        self.options = build_options(self.options_cls, config)
        #: Encoder-frame → seconds conversion for word timings, or ``None``
        #: when the geometry cannot be resolved (no model, no feature config).
        #: :meth:`validate_options` refuses ``word_timestamps`` in that case
        #: rather than emitting timings against a guessed frame rate.
        self._clock: Optional[FrameClock] = FrameClock.resolve(
            getattr(config, "feature_config", None), model
        )
        kv_cache = getattr(getattr(config, "quantization", None), "kv_cache", None)
        if kv_cache is not None:
            self._require_kv_cache(kv_cache)

    def _require_kv_cache(self, kv_cache: str) -> None:
        """Refuse ``EngineConfig.quantization.kv_cache`` unless this family can store it.

        The default is the honest answer for every frame-synchronous family: there
        is no autoregressive decoder KV cache to quantize, and accepting the
        setting would ignore it silently.  The incremental AR families override
        this with the real check.
        """
        raise ValueError(
            f"quantization.kv_cache={kv_cache!r}: decode family {self.decode_type!r} keeps no "
            "autoregressive decoder KV cache to store in that format. Unset kv_cache, or "
            "serve an AED / speech-LLM decode family."
        )

    @property
    def detokenizer(self) -> "Detokenizer":
        """What renders this family's ``RequestOutput.text`` from its tokens."""
        return self._detok

    # -- per-request options ------------------------------------------------

    #: Options that change what is decoded. Unsupported entries are rejected;
    #: sampling-only controls may be ignored when they cannot change the result.
    selective_options: ClassVar[Tuple[str, ...]] = ()

    @property
    def word_timing_modes(self) -> Tuple[str, ...]:
        """Supported word-timing modes for this configured strategy instance.

        Returns a subset of ``{"offline", "streaming"}``; support may depend on
        search configuration and available alignment surfaces.
        """
        return ()

    #: Selective option → the value that means "the caller did not ask".  Drives
    #: :meth:`validate_options`; ``word_timestamps`` is a bool, so its unset
    #: value is ``False`` rather than ``None`` and a hardcoded ``is None`` test
    #: would silently accept it everywhere.
    _SELECTIVE_UNSET: ClassVar[Mapping[str, object]] = {
        "task": None,
        "language": None,
        # Free text that conditions the decoder.  A family with nowhere to put
        # it used to drop it, so a Whisper prompt -- sent to steer spelling --
        # was accepted and changed nothing.
        "prompt": None,
        "word_timestamps": False,
        "single_utterance": False,
        "vad_events": False,
        "endpoint_silence_ms": None,
    }

    #: The subset handled by :meth:`_require_speech_activity` rather than by
    #: ``selective_options``.  They are not per-family controls a strategy opts
    #: into; whether they can be honoured depends on the *engine's* VAD
    #: configuration as much as on the family, so they get their own check.
    _SPEECH_ACTIVITY_OPTIONS: ClassVar[Tuple[str, ...]] = (
        "single_utterance",
        "vad_events",
        "endpoint_silence_ms",
    )

    def validate_options(
        self, options: Optional["DecodingOptions"], *, streaming: bool = False
    ) -> None:
        """Reject per-request options this family cannot act on.

        Called once per request at admission
        (``ASREngine._admit_one_checked``), so a rejection is scoped to its own
        request rather than to the admit batch it was coalesced into.
        ``streaming`` is the mode the request will run in — the only selective
        option whose answer depends on it is ``word_timestamps``.

        Subclasses that *can* act on a selective option override this to add
        the checkpoint-level check — a Whisper checkpoint knows a fixed set of
        language tokens, and ``language="xx"`` has to fail here rather than
        silently fall back to the checkpoint's own.
        """
        if options is None:
            return
        # A model can condition its *encoder* on an option the family itself has
        # no control for (Nemotron's language prompt under the transducer family);
        # the model then answers for it, here, at admission.
        model = getattr(self, "_model", None)
        encoder_options = tuple(getattr(model, "encoder_options", ()) or ())
        supported = (*self.selective_options, *encoder_options)
        for name, unset in self._SELECTIVE_UNSET.items():
            value = getattr(options, name, unset)
            # An empty prompt asks for nothing, whichever way it was spelled.
            if value == unset or (name == "prompt" and not value):
                continue
            if name == "word_timestamps":
                self._require_word_timings(streaming)
            elif name in self._SPEECH_ACTIVITY_OPTIONS:
                self._require_speech_activity(name, streaming)
            elif name not in supported:
                raise ValueError(
                    f"decode_method={self.decode_type!r} cannot honour the "
                    f"per-request {name!r} option (it has no {name} control); "
                    "remove it, or serve a checkpoint whose decode family does "
                    f"(supported here: {list(supported) or 'none'})"
                )
        if model is not None and encoder_options:
            model.validate_encoder_options(options)
        self._reject_nbest_across_turns(options, streaming)

    def _reject_nbest_across_turns(self, options: "DecodingOptions", streaming: bool) -> None:
        """Refuse n-best on a stream that will be cut into turns.

        ``vad.mode="segment"`` resets the decoder at every confirmed silence, so
        the stream's transcript is the concatenation of one hypothesis per turn.
        Alternatives of independent turns do not compose into alternatives of the
        stream — the same reason ``longform.py`` refuses to merge n-best across
        windows — and a cross product would be worse than one hypothesis.  So the
        request is refused rather than quietly answered with the last turn's
        alternatives, which is what a caller would otherwise receive.
        """
        if not streaming or int(getattr(options, "n_best", 1) or 1) <= 1:
            return
        vad = getattr(self._config, "vad", None)
        if vad is None or not getattr(vad, "gates_encoder", False):
            return
        raise ValueError(
            "n_best > 1 cannot be served with vad.mode='segment': the stream is "
            "decoded as a sequence of turns and alternatives of separate turns do "
            "not compose into alternatives of the stream. Ask for one hypothesis, "
            "or run the engine in vad.mode='observe' or 'endpoint'."
        )

    def _require_word_timings(self, streaming: bool) -> None:
        """Raise unless this family can align in the mode the request will run in."""
        mode = "streaming" if streaming else "offline"
        if mode not in self.word_timing_modes:
            supported = ", ".join(self.word_timing_modes) or "neither mode"
            raise ValueError(
                f"decode_method={self.decode_type!r} cannot produce word "
                f"timestamps for a {mode} request (supported: {supported}); "
                "drop word_timestamps, or send the audio to an offline engine"
            )
        if self._clock is None:
            # Emitting timings against a guessed frame rate is worse than
            # refusing: every span would be plausible and uniformly wrong.
            raise ValueError(
                f"decode_method={self.decode_type!r} cannot resolve its "
                "encoder frame rate (feature config or encoder subsampling "
                "unavailable), so word timestamps would be scaled by an "
                "unknown constant"
            )

    # -- speech activity ----------------------------------------------------

    #: Registry kind of the ASR-derived detector this family can feed
    #: (``"ctc_blank"``, ``"cif_alpha"``, ...), or ``None`` when its output
    #: carries no per-frame speech signal.  This is what ``vad.backend=None``
    #: ("auto") resolves to, and it is why the *absence* of a configured VAD
    #: model is a first-class configuration rather than a degraded one.
    speech_activity_kind: ClassVar[Optional[str]] = None

    @property
    def asr_speech_activity_modes(self) -> Tuple[str, ...]:
        """Modes in which **this family's own output** carries a speech signal.

        A subset of ``{"offline", "streaming"}``.  A property rather than a
        ClassVar for the same reason :attr:`word_timing_modes` is one: the honest
        answer depends on configuration.  A transducer answers both under greedy
        and *neither* under beam search, whose device-side hypothesis buffer
        carries labels rather than frames — the same restriction, from the same
        cause, as its word timings.

        This is what "no separate VAD model configured" resolves to.
        """
        return ()

    @property
    def speech_activity_modes(self) -> Tuple[str, ...]:
        """Modes in which speech activity can be reported at all, here.

        Two independent facts combine: what this family derives from its own
        per-frame output, and what a separately configured detector declares.
        Either alone is enough.  Both empty means a request asking for VAD is
        refused rather than answered with an empty ``segments`` array, which a
        client cannot distinguish from audio that genuinely had no speech.

        Returns ``()`` whenever the engine's VAD is switched off, so a
        deployment that has not enabled it refuses the option instead of
        accepting and dropping it.
        """
        vad = getattr(self._config, "vad", None)
        if vad is None or not vad.enabled:
            return ()
        family = set(self.asr_speech_activity_modes)
        if vad.backend is None:
            # "auto" — the engine resolves this to the family's own detector.
            return tuple(sorted(family))
        from oasr.vad import get_vad_spec

        spec = get_vad_spec(vad.backend)
        if spec.is_asr_derived:
            # An ASR-derived backend can only report where the family can supply
            # it; the engine has already checked the two are compatible.
            return tuple(sorted(family))
        if spec.can("presegment") or spec.can("posthoc"):
            family.add("offline")
        if spec.can("stream"):
            family.add("streaming")
        return tuple(sorted(family))

    def _require_speech_activity(self, name: str, streaming: bool) -> None:
        """Raise unless this engine can honour a VAD option in this mode."""
        vad = getattr(self._config, "vad", None)
        if vad is None or not vad.enabled:
            raise ValueError(
                f"the {name!r} option needs voice activity detection, which this "
                "engine has switched off; start it with --vad-mode "
                "observe|endpoint|segment (or set EngineConfig.vad)"
            )
        if name in ("single_utterance", "endpoint_silence_ms") and not streaming:
            raise ValueError(
                f"{name!r} is a streaming control: an offline request already has "
                "exactly one utterance boundary, its end. Drop it, or open a "
                "streaming session."
            )
        mode = "streaming" if streaming else "offline"
        if mode not in self.speech_activity_modes:
            supported = ", ".join(self.speech_activity_modes) or "neither mode"
            raise ValueError(
                f"decode_method={self.decode_type!r} cannot report speech activity "
                f"for a {mode} request (supported: {supported}); configure a "
                "separate VAD model with --vad-backend, or send the audio to an "
                "engine whose decode family carries the signal"
            )

    def resolved_vad(self):
        """This engine's VAD config with its preset applied, or ``None``.

        Resolved once and cached: the preset depends on the service mode, and
        re-deriving it per request would let one request's segmenter disagree
        with another's for the same configuration.
        """
        cached = getattr(self, "_vad_resolved", "unset")
        if cached != "unset":
            return cached
        vad = getattr(self._config, "vad", None)
        resolved = (
            vad.resolve(getattr(self._config, "service_mode", "offline"))
            if vad is not None and vad.enabled
            else None
        )
        self._vad_resolved = resolved
        return resolved

    def speech_activity_kwargs(self) -> Dict[str, Any]:
        """Extra factory arguments this family's detector needs.

        The registry does not know what a ``blank_id`` is, and it should not
        have to; the family that owns the tensor owns the ids that index it.
        """
        return {}

    def _speech_detector(self, **kwargs: Any):
        """This family's ASR-derived detector, or ``None`` if it should not run.

        ``None`` in three distinct cases, all of them correct: VAD is off; this
        family carries no signal; or the operator configured a *different*
        detector, in which case that one owns the answer and a second, post-hoc
        one would publish a competing set of segments for the same audio.
        """
        resolved = self.resolved_vad()
        kind = self.speech_activity_kind
        if resolved is None or kind is None or resolved.backend != kind:
            return None
        if self._clock is None:
            # Same refusal as word timings: a detector fed a guessed frame rate
            # reports boundaries that are plausible and uniformly wrong.
            return None
        cached = getattr(self, "_asr_detector_cache", None)
        if cached is None:
            import torch as _torch

            from oasr.vad import build_detector

            factory_kwargs: Dict[str, Any] = dict(self.speech_activity_kwargs())
            factory_kwargs.update(kwargs)
            cached = build_detector(
                resolved,
                device=_torch.device(getattr(self._config, "device", "cpu")),
                seconds_per_frame=self._clock.seconds_per_frame,
                **factory_kwargs,
            )
            self._asr_detector_cache = cached
        return cached

    def attach_asr_speech_activity(
        self,
        outputs: Sequence[RequestOutput],
        tensor: torch.Tensor,
        lengths: torch.Tensor,
        requests: Optional[Sequence[Request]] = None,
        **kwargs: Any,
    ) -> None:
        """Batched post-hoc pass: one detector call, then one segmenter per row.

        Nothing runs unless a request asked (:func:`wants_speech_activity`), so
        an ordinary batch takes exactly the path it took before — the same cost
        discipline word timings follow, and for the same reason: the device→host
        copy and the per-row Python are real, and most requests want neither.
        """
        if requests is None or not any(wants_speech_activity(r) for r in requests):
            return
        detector = self._speech_detector(**kwargs)
        if detector is None:
            return
        from oasr.vad import as_rows

        probs, frame_lengths = detector.detect_from_asr(tensor, lengths)
        rows = as_rows(probs, frame_lengths)
        spf = detector.seconds_per_frame
        for index, output in enumerate(outputs):
            if index >= len(rows):
                break
            request = requests[index] if index < len(requests) else None
            if request is not None and not wants_speech_activity(request):
                continue
            self.attach_speech_activity(output, rows[index], seconds_per_frame=spf)

    def attach_speech_activity(
        self,
        output: RequestOutput,
        probs: Sequence[float],
        *,
        seconds_per_frame: float,
        offset: float = 0.0,
        total_seconds: Optional[float] = None,
    ) -> None:
        """Segment one row's probabilities and publish them onto ``output``.

        The one call a family makes once it has a per-frame speech signal, so
        the hysteresis, the padding and the time conversion are written once
        rather than per family — the same shape as :meth:`attach_alignment`.

        Post-hoc by construction: this runs after the decode, so it labels audio
        the encoder has already seen.  Pre-*segmentation*, which is what saves
        encoder work, needs a detector that runs before the encoder and lives on
        the engine's admission path instead.
        """
        resolved = self.resolved_vad()
        if resolved is None or not probs:
            return
        from oasr.vad import SpeechSegmenter

        segmenter = SpeechSegmenter(resolved, seconds_per_frame, time_offset=offset)
        output.segments = segmenter.run(probs, total_seconds=total_seconds)

    # -- alignment ----------------------------------------------------------

    def attach_alignment(
        self,
        output: RequestOutput,
        alignments: Sequence[TokenAlignment],
        *,
        words: bool = True,
        offset: float = 0.0,
    ) -> None:
        """Fill ``timestamps`` / ``words`` / ``confidence`` from token alignments.

        The one call every family makes once it has produced its own
        :class:`~oasr.engine.decode.alignment.TokenAlignment` list, so the
        frames→seconds conversion, the token→word grouping and the confidence
        aggregation are written once rather than per family.  ``words=False``
        keeps the per-token timings and the confidence but skips the word pass,
        for a family (Paraformer) whose alignment is free and therefore always
        computed, on a request that did not ask for words.
        """
        self._write_alignment(
            output,
            alignment_fields(alignments, self._detok, self._clock, offset=offset, want_words=words),
        )

    def attach_span_alignment(
        self,
        output: RequestOutput,
        tokens: Sequence[int],
        start_frames: Sequence[float],
        end_frames: Sequence[float],
        confidences: Sequence[float],
        *,
        words: bool = True,
        offset: float = 0.0,
    ) -> None:
        """:meth:`attach_alignment` from parallel lists of spans.

        Same result as building one :class:`TokenAlignment` per token, without
        building them. The span counterpart of
        :meth:`attach_emission_alignment`, for a family whose spans are not
        emission frames but which already holds them as lists (Paraformer).
        """
        self._write_alignment(
            output,
            span_fields(
                tokens,
                start_frames,
                end_frames,
                confidences,
                self._detok,
                self._clock,
                offset=offset,
                want_words=words,
            ),
        )

    def attach_emission_alignment(
        self,
        output: RequestOutput,
        tokens: Sequence[int],
        frames: Sequence[int],
        confidences: Optional[Sequence[float]] = None,
        *,
        offset: float = 0.0,
        frame_offset: int = 0,
    ) -> None:
        """:meth:`attach_alignment` for a family that recorded emission frames.

        Same result as building :class:`TokenAlignment` values and passing them
        in — and the point of having both is that this route never builds them:
        frames, posteriors and rendered pieces go into one call and words come
        back, so a 400-token micro-batch costs no per-token Python object at
        all.  CTC and the transducer both take it.
        """
        self._write_alignment(
            output,
            emission_fields(
                tokens,
                frames,
                confidences,
                self._detok,
                self._clock,
                offset=offset,
                frame_offset=frame_offset,
            ),
        )

    @staticmethod
    def _write_alignment(output: RequestOutput, fields: AlignmentFields) -> None:
        """Publish an alignment pass onto the output, leaving absent what is absent."""
        if fields.timestamps is None:
            return
        output.timestamps = fields.timestamps
        output.confidence = fields.confidence
        if fields.words is not None:
            output.words = fields.words

    # -- offline -----------------------------------------------------------
    @abstractmethod
    def decode_offline(
        self,
        enc_out: torch.Tensor,
        enc_lengths: torch.Tensor,
        requests: Optional[List[Request]] = None,
    ) -> List[RequestOutput]:
        """Decode a batched encoder output.

        Returns one :class:`RequestOutput` per batch row (``finished=True``,
        ``request_id=""`` — the executor fills the id), in batch order.

        ``requests`` is the micro-batch in the same row order, so a family can
        read the per-request :class:`~oasr.engine.request.DecodingOptions` that
        change *what it computes* rather than only what it returns —
        ``word_timestamps`` today.  It is optional because the prewarm path and
        the tests decode without requests, and because a family that reads
        nothing from it must not have to accept one; it mirrors the
        ``begin_offline(requests, ...)`` the incremental families already get.
        """
        raise NotImplementedError

    def decode_offline_async(
        self,
        enc_out: torch.Tensor,
        enc_lengths: torch.Tensor,
        requests: Optional[List[Request]] = None,
    ) -> Optional[Callable[[], List[RequestOutput]]]:
        """Queue :meth:`decode_offline` and return the call that completes it.

        The returned callable produces exactly what :meth:`decode_offline` would
        have, but everything up to its device→host read-back is issued now, so
        the offline executor can queue the next micro-batch's forward before it
        waits — the host tail of one batch then runs behind the GPU work of the
        next.  ``None`` (the default) means this family decodes synchronously
        for these arguments, and the executor calls :meth:`decode_offline`.
        """
        del enc_out, enc_lengths, requests
        return None

    # -- incremental offline protocol (``incremental = True`` strategies) ---
    def begin_offline(
        self,
        requests: List[Request],
        enc_out: torch.Tensor,
        enc_lengths: torch.Tensor,
    ) -> None:
        """Prefill for a freshly-encoded micro-batch: stash the encoder
        output, initialize per-request hypotheses + decoder state.  The
        requests stay ``RUNNING`` across engine steps; their outputs are
        produced by :meth:`advance`.  Only ``incremental = True`` strategies
        implement this."""
        raise NotImplementedError(f"{type(self).__name__} is not an incremental strategy")

    def advance(self, budget: "StepBudget") -> List[RequestOutput]:
        """Run at most ``budget.max_steps`` *batched* decoder steps across all
        pending requests (continuous batching) and return the outputs produced
        this tick — partials (``finished=False``) and/or finals.  The executor
        finalizes requests whose output has ``finished=True``."""
        raise NotImplementedError(f"{type(self).__name__} is not an incremental strategy")

    def has_pending(self) -> bool:
        """Whether any request begun via :meth:`begin_offline` is unfinished."""
        return False

    def kv_bytes_per_row(self) -> Optional[int]:
        """Decoder-KV bytes one in-flight row can occupy, or ``None`` if unbounded.

        Admission uses this to budget in **bytes** rather than request count
        (C3): a batch of 30 s utterances preallocates far more decoder KV than
        the same number of 2 s ones, so a slot cap alone does not bound memory.
        ``None`` (the default, and every one-shot family) leaves the byte budget
        disabled — those families allocate no decoder KV at all.
        """
        return None

    def kv_admissible_rows(self) -> Optional[int]:
        """New rows the strategy's own decoder-KV accounting can take now, or ``None``.

        ``None`` (the default) leaves admission to the executor's byte budget,
        which charges every row :meth:`kv_bytes_per_row`.  A strategy that
        admits rows by their *expected* footprint and makes room when they
        outgrow it answers here instead (the AR families' ``kv_admission``).
        """
        return None

    # -- streaming session lifecycle --------------------------------------
    def create_session(self, request: Request) -> None:
        """Allocate per-request decode state on admission.  Default: no-op."""
        return None

    def free_session(self, request: Request) -> None:
        """Release per-request decode state on finalize/abort.  Default: no-op."""
        return None

    def shutdown(self) -> None:
        """Release resources the family holds for the life of the engine.

        Called once from :meth:`ASREngine.shutdown`.  For what an engine *must not*
        leave behind until garbage collection: a family's own device allocations.
        The default releases the family's captured decode graphs, whose private
        pools nothing else returns (see :meth:`release_graphs`); an override
        calls it too.
        """
        self.release_graphs()

    #: Attributes a family may hold a CUDA-graph cache in (each with ``release()``).
    #: A cache missing here is skipped by both callers: a tuning reload leaves it
    #: replaying the old kernels, and shutdown leaves its pool held.
    _GRAPH_CACHE_ATTRS = (
        "_graphs",
        "_pred_graphs",
        "_loop_graphs",
        "_beam_graphs",
        "_prefill_graphs",
    )

    def release_graphs(self) -> None:
        """Release every captured decode graph this family holds.

        A captured graph replays the kernels chosen when it was captured, so a
        tuning-DB reload (``ASREngine.reload_tuning``) must drop them to make the
        new selections take effect -- otherwise eager and replayed decode steps
        would run different GEMMs, which rule 11 forbids.  They re-capture lazily.
        Also what :meth:`shutdown` does by default: ``CUDAGraph.reset()`` is the
        only thing that returns a capture's private pool.
        """
        for name in self._GRAPH_CACHE_ATTRS:
            cache = getattr(self, name, None)
            release = getattr(cache, "release", None)
            if callable(release):
                release()

    def prewarm_streaming(self, batch_sizes: Sequence[int], frames: int) -> None:
        """Capture this family's per-width decode graphs ahead of traffic.

        Called once at engine construction in streaming mode, with the batch
        widths the encoder graphs were pre-warmed at and the encoder frames one
        chunk yields.  The reason is the same as the encoder pre-warm's: a
        capture on a live tick stalls every stream in it, and the active width
        walks ``1..max_batch_size`` as streams join and finish.  Default: nothing
        to capture.
        """
        del batch_sizes, frames
        return None

    # -- streaming decode --------------------------------------------------
    @abstractmethod
    def decode_streaming_batch(
        self, requests: List[Request], enc_out_map: Dict[str, torch.Tensor]
    ) -> List[RequestOutput]:
        """Advance N ready streams one chunk; return any partial outputs."""
        raise NotImplementedError

    @abstractmethod
    def decode_streaming_chunk(self, request: Request, enc_out: torch.Tensor) -> RequestOutput:
        """Advance a single stream one chunk; return a partial output."""
        raise NotImplementedError

    @abstractmethod
    def finalize(self, request: Request) -> RequestOutput:
        """Finalize a stream and return its complete transcript."""
        raise NotImplementedError

    def finalize_batch(self, requests: List[Request]) -> List[RequestOutput]:
        """:meth:`finalize` for every stream that ends in one tick, in order.

        The default is exactly that loop.  A family whose final hypothesis
        lives on the device overrides it to read all of them back at once — the
        per-stream read-back is a synchronisation per stream otherwise.

        An override must be a *read*: when it raises, nothing says which stream
        it was, and :meth:`finalize_each` then finalizes every one of them again
        on its own.
        """
        return [self.finalize(r) for r in requests]

    def finalize_each(self, requests: List[Request]) -> List[Union[RequestOutput, Exception]]:
        """:meth:`finalize_batch`, with a failure kept to the stream it happened in.

        One entry per request, in order: its final output, or the exception
        finalizing it raised.  The streaming executor calls this, so one stream
        that cannot be finalized is answered with an error and the others that
        end in the same tick still get their transcripts; an exception out of
        the batched call used to leave the step and abort every live request.

        A family on the default :meth:`finalize_batch` is finalized here a
        stream at a time, so no stream is finalized twice.  A family with its
        own batched read-back gets one call, and the per-stream calls only if
        that raises.
        """
        if type(self).finalize_batch is DecodeStrategy.finalize_batch:
            return [self._finalize_or_error(r) for r in requests]
        try:
            return list(self.finalize_batch(requests))
        except Exception as exc:  # noqa: BLE001 — attributed per stream below
            from .. import health

            # Before anything else touches the device (rule: check first).
            health.raise_if_device_died(exc, "a streaming finalize failed")
            return [self._finalize_or_error(r) for r in requests]

    def _finalize_or_error(self, request: Request) -> Union[RequestOutput, Exception]:
        try:
            return self.finalize(request)
        except Exception as exc:  # noqa: BLE001 — the caller answers this stream alone
            return exc


def wants_speech_activity(request: Optional[Request]) -> bool:
    """Whether this request asked for speech-activity output.

    Mirrors ``wants_word_timings``: the per-request opt-in is what keeps the
    cost off every other request.
    """
    options = getattr(request, "decoding", None) if request is not None else None
    if options is None:
        return False
    return bool(getattr(options, "vad_events", False))


# ----------------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------------

_REGISTRY: Dict[str, Type[DecodeStrategy]] = {}


def register_decode_strategy(name: str):
    """Class decorator registering a :class:`DecodeStrategy` under ``name``.

    Names are the engine selectors: the CTC ``decoder_type`` values
    (``"ctc_cuda"`` / ``"ctc_wfst"``) and the AR ``decode_type`` values
    (``"transducer"`` / ``"aed"`` / ``"llm"``).
    """

    def _wrap(cls: Type[DecodeStrategy]) -> Type[DecodeStrategy]:
        _REGISTRY[name] = cls
        return cls

    return _wrap


def _strategy_name(decode_type: str, config: "EngineConfig") -> str:
    """Resolve the registry key from the decode family + engine config.

    ``decode_type`` is either the model's default family or an explicit
    ``EngineConfig.decode_method`` capability name.  CTC splits into GPU vs
    WFST by ``config.decoder_type``; every other family keys directly.
    """
    if decode_type == "ctc":
        return config.decoder_type  # "ctc_cuda" | "ctc_wfst"
    return decode_type


def get_decode_strategy_class(decode_type: str, config: "EngineConfig") -> Type[DecodeStrategy]:
    """Resolve the strategy *class* for a model's ``decode_type``.

    Lets the engine read class-level strategy metadata (notably ``consumes``)
    **before** any component is constructed — the ``ModelRunner`` / streaming
    backends need it at build time, ahead of the ``OutputProcessor``.  Raises
    ``NotImplementedError`` with the available names when the family /
    ``decoder_type`` has no registered strategy (the extension point for new
    decode families).
    """
    _plugins.load(_plugins.AXES["decode"].group)
    name = _strategy_name(decode_type, config)
    cls = _REGISTRY.get(name)
    if cls is None:
        raise NotImplementedError(
            f"No decode strategy registered for decode_type={decode_type!r} "
            f"(resolved name {name!r}).  Registered: {sorted(_REGISTRY)}.  "
            "Add one by subclassing DecodeStrategy + @register_decode_strategy."
        )
    return cls


def build_decode_strategy(
    decode_type: str,
    config: "EngineConfig",
    detok: "Detokenizer",
    model: "BaseAsrModel" = None,
) -> DecodeStrategy:
    """Construct the decode strategy for a model's ``decode_type``.

    ``model`` is threaded through so autoregressive strategies can reach
    ``model.decoder`` / ``model.joiner`` (CTC strategies ignore it).

    The model's surface is validated here, once, against
    :data:`oasr.models.interfaces.CAPABILITIES` — so a checkpoint advertising a
    capability it cannot actually serve fails at engine construction with a
    message naming the missing members, instead of at first decode with an
    ``AttributeError`` (or not at all, for the families that used to check
    nothing).
    """
    from oasr.models.interfaces import require_capability

    require_capability(model, decode_type, decode_method=decode_type)
    return get_decode_strategy_class(decode_type, config)(config, detok, model)
