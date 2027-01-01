# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Request representation and lifecycle state for the ASR engine."""

from __future__ import annotations

import dataclasses
import enum
import time
import uuid
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Deque,
    Iterable,
    List,
    Mapping,
    Optional,
    Tuple,
    Union,
)

import numpy as np
import torch

from oasr.cache import StreamContext

if TYPE_CHECKING:
    # Type-only: ``oasr.engine.decode`` imports this module, so a runtime import
    # would close the cycle.  The word-timing machinery lives next to the
    # per-family aligners that produce it, not here.
    from oasr.vad import SpeechSegment, VadEvent

    from .decode.alignment import WordTiming


class RequestState(enum.Enum):
    """Lifecycle state of an ASR request."""

    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


#: The default priority, and the most urgent class.  Lower values are scheduled
#: sooner, and :class:`Request` clamps a priority to at least this, so a caller
#: can defer its own work but never move it ahead of everyone else's.
DEFAULT_PRIORITY = 0

#: Sampling-temperature bounds for :class:`DecodingOptions`.  ``0`` means greedy;
#: any other value must land in ``[MIN_TEMPERATURE, MAX_TEMPERATURE]`` so
#: ``logits / temperature`` can neither overflow to ``inf`` nor flatten the
#: distribution into a no-op.  The serving layer clamps to the same range.
MIN_TEMPERATURE = 0.01
MAX_TEMPERATURE = 100.0


@dataclass
class DecodingOptions:
    """Per-request decoding options.

    Engine-level knobs (kernel beam width, tick budgets, decoder type) stay on
    :class:`~oasr.engine.config.EngineConfig`; this carries only what may vary
    request to request.  Every field has a "no effect" default, so an absent /
    default-constructed options object reproduces today's behaviour exactly.

    Attributes
    ----------
    n_best : int
        How many hypotheses to detokenize into
        :attr:`RequestOutput.nbest_texts` on the **final** output (the serving
        layer maps ``max_alternatives`` here).  ``1`` (default) fills only
        :attr:`RequestOutput.text`.  Only beam families (CTC / WFST /
        rescoring) produce more than one hypothesis; greedy families ignore
        values above what they emit.  Interim streaming partials always carry
        the best hypothesis only.
    max_new_tokens : int, optional
        Per-request generation cap for the incremental AR strategies
        (AED / LLM).  It can lower ``EngineConfig.max_new_tokens`` but not
        raise it: the engine's value is the ceiling the decoder-KV pool and the
        admission budget are sized for.  Also clamped by the model's
        position-embedding capacity; a clamp that binds ends the row with
        ``finish_reason="length"``.  Ignored by frame-synchronous families.
    temperature : float
        ``0.0`` (default) — greedy.  ``> 0`` enables sampling for the AR
        strategies: logits are divided by the temperature before the
        ``top_k`` / ``top_p`` filters and a multinomial draw.  Sampling uses
        the process-global torch generator (seed with ``torch.manual_seed``
        for reproducibility).
    top_k : int
        Keep only the ``k`` highest-probability tokens before sampling.
        ``0`` (default) disables the filter.  Only meaningful with
        ``temperature > 0``.
    top_p : float
        Nucleus sampling — keep the smallest set of tokens whose cumulative
        probability reaches ``top_p``.  ``1.0`` (default) disables the
        filter.  Only meaningful with ``temperature > 0``.
    prompt : str, optional
        Text the decoder is conditioned on.  For the speech-LLM strategy it
        is the user turn, overriding ``EngineConfig.llm_prompt`` / the
        checkpoint default.  For Whisper it is the prompt OpenAI's API
        describes: spellings, names and style to carry into the transcript,
        placed ahead of ``<|startoftranscript|>`` behind ``<|startofprev|>``;
        the last 223 tokens of it are used, and what it takes comes out of the
        room for the transcript.  Refused by every family, and by any
        checkpoint, that cannot condition on it.
    task : str, optional
        ``"transcribe"`` or ``"translate"`` for the families whose prompt
        carries a task token (Whisper AED).  ``None`` (default) keeps the
        checkpoint's own task.  This is what backs OpenAI's
        ``/v1/audio/translations``: before it existed the task was frozen in
        the checkpoint's ``forced_decoder_ids`` at conversion time.
    language : str, optional
        ISO-639 primary subtag (``"en"``, ``"fr"``) for the families whose
        prompt carries a language token.  ``None`` (default) keeps the
        checkpoint's own.  The serving layer reduces a BCP-47 tag
        (``"en-US"``) before it reaches here.
    word_timestamps : bool
        Populate :attr:`RequestOutput.words` with per-word ``(start, end)``
        times and confidences.  ``False`` (default) skips the alignment work
        entirely — every family that supports it pays a real cost, from a
        Viterbi pass over the log-probs to an extra teacher-forced decoder
        forward.
    single_utterance : bool
        Stop recognizing once the speaker has finished one utterance, and
        report why.  This is the option the proto has carried as *"accepted,
        ignored"* since the Google-shaped surface landed; honouring it is what
        makes ``SpeechEventType.END_OF_SINGLE_UTTERANCE`` mean something.
        Streaming only — an offline request already has exactly one utterance
        boundary, its end.
    vad_events : bool
        Emit speech-activity transitions (``speech_started`` /
        ``speech_stopped``) alongside the transcript, and fill
        :attr:`RequestOutput.segments`.  Maps onto Google's
        ``enable_voice_activity_events``, Deepgram's ``vad_events`` and
        OpenAI's ``input_audio_buffer.speech_*`` events.
    endpoint_silence_ms : int, optional
        Override the trailing silence that ends a turn, in milliseconds.
        ``None`` keeps the engine's endpoint rules.  Maps onto Google's
        ``speech_end_timeout``, Deepgram's ``endpointing``, OpenAI's
        ``silence_duration_ms`` and Speechmatics'
        ``end_of_utterance_silence_trigger`` — the one knob every provider
        exposes under a different name.

    ``task``, ``language``, ``word_timestamps``, ``single_utterance``,
    ``vad_events`` and ``endpoint_silence_ms`` are **validated against the
    running decode family** at admission
    (:meth:`DecodeStrategy.validate_options`), so a family that cannot honour
    one rejects the request instead of silently transcribing under the
    checkpoint's default, or returning a response with the field the caller
    asked for simply missing.
    """

    n_best: int = 1
    max_new_tokens: Optional[int] = None
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    prompt: Optional[str] = None
    task: Optional[str] = None
    language: Optional[str] = None
    word_timestamps: bool = False
    single_utterance: bool = False
    vad_events: bool = False
    endpoint_silence_ms: Optional[int] = None

    #: Task values any family may declare support for.  Mirrored by
    #: ``oasr_wire::TASKS`` on the other side of the PyO3 boundary.
    TASKS: ClassVar[Tuple[str, ...]] = ("transcribe", "translate")

    def __post_init__(self) -> None:
        if self.n_best < 1:
            raise ValueError(f"n_best must be >= 1, got {self.n_best!r}")
        if self.max_new_tokens is not None and self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1 or None, got {self.max_new_tokens!r}")
        if not self.temperature >= 0.0:  # so written, it catches NaN too
            raise ValueError(f"temperature must be >= 0, got {self.temperature!r}")
        # A temperature between 0 and MIN_TEMPERATURE divides the logits by a
        # near-zero number: the result overflows to ±inf and ``torch.multinomial``
        # then raises *inside* the decoder step, for the whole batched group.
        # Values that small are numerically indistinguishable from greedy anyway,
        # so ask for greedy explicitly instead.
        if 0.0 < self.temperature < MIN_TEMPERATURE:
            raise ValueError(
                f"temperature must be 0 (greedy) or >= {MIN_TEMPERATURE}, got "
                f"{self.temperature!r}"
            )
        if self.temperature > MAX_TEMPERATURE:
            raise ValueError(f"temperature must be <= {MAX_TEMPERATURE}, got {self.temperature!r}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k!r}")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p!r}")
        if self.task is not None and self.task not in self.TASKS:
            raise ValueError(f"task must be one of {list(self.TASKS)}, got {self.task!r}")
        if self.endpoint_silence_ms is not None:
            # Bounded like Google's voice_activity_timeout.  Below ~100 ms the
            # endpoint fires inside the segmenter's own hysteresis and a turn
            # ends on a hesitation; past a minute the engine's own rules and the
            # idle timeout both bind first, so the value could never be reached.
            if not 100 <= int(self.endpoint_silence_ms) <= 60_000:
                raise ValueError(
                    "endpoint_silence_ms must be between 100 and 60000, got "
                    f"{self.endpoint_silence_ms!r}"
                )
        if self.language is not None:
            # Whether *this checkpoint* knows the language is the strategy's
            # question; the shape is this one's.  A tag that still carries a
            # region ("en-US") would miss the token table and decode in the
            # checkpoint's default language, confidently.
            if not self.language.isalpha() or not self.language.islower():
                raise ValueError(
                    "language must be a lowercase ISO-639 primary subtag such "
                    f'as "en", got {self.language!r}'
                )

    @property
    def sampling(self) -> bool:
        """Whether this request draws tokens instead of taking the argmax."""
        return self.temperature > 0.0

    @classmethod
    def coerce(cls, value: Union["DecodingOptions", Mapping, None]) -> Optional["DecodingOptions"]:
        """Normalise an options value from a Python or PyO3 caller.

        Accepts ``None`` (no options), an existing :class:`DecodingOptions`,
        or a plain mapping (the Rust dispatcher passes a dict) whose ``None``
        values are treated as "use the default".
        """
        if value is None or isinstance(value, cls):
            return value
        # Drive the key set off the dataclass, never a literal list: a hardcoded
        # tuple silently drops any field added to one side and not the other,
        # with no error at either end.  ``option_keys`` is the same set the Rust
        # front-end asserts against at startup.
        kwargs = {k: value[k] for k in cls.option_keys() if k in value and value[k] is not None}
        return cls(**kwargs)

    @classmethod
    def option_keys(cls) -> Tuple[str, ...]:
        """The per-request option names, in declaration order.

        The single source of truth for the option table that crosses PyO3.
        ``oasr-wire``'s ``DecodingParams`` must produce exactly these keys;
        :func:`assert_matches_wire_keys` checks that at engine construction so a
        rename fails fast instead of silently dropping the option.
        """
        return tuple(f.name for f in dataclasses.fields(cls))

    @classmethod
    def assert_matches_wire_keys(cls, keys: Iterable[str]) -> None:
        """Fail loudly if the Rust option table has drifted from this dataclass.

        Called once from the PyO3 boundary at startup.  Without it, adding a
        field on one side only means requests carrying that option are accepted
        and ignored — the exact silent drift S9 catalogued, and unobservable
        from either end.
        """
        theirs, ours = set(keys), set(cls.option_keys())
        if theirs != ours:
            raise ValueError(
                "per-request decoding option tables disagree across the PyO3 "
                f"boundary: only in Rust {sorted(theirs - ours)}, only in Python "
                f"{sorted(ours - theirs)}. Update oasr_wire::DecodingParams and "
                "oasr.engine.DecodingOptions together."
            )


@dataclass
class RequestOutput:
    """Output produced by the engine for a single request.

    Attributes
    ----------
    request_id : str
        Identifier matching the originating :class:`Request`.
    text : str
        Detokenized transcript (best hypothesis).
    tokens : List[List[int]]
        N-best token ID sequences (outer list = N-best, inner = tokens).
    scores : List[float], optional
        Log-probability scores per hypothesis.
    finished : bool
        ``True`` when decoding is complete; ``False`` for partial streaming
        results.
    timestamps : List[Tuple[float, float]], optional
        Per-token ``(start_s, end_s)`` times for the **best** hypothesis,
        aligned with ``tokens[0]``.  Emitted by decode families that produce
        alignments; ``None`` otherwise.
    words : List[WordTiming], optional
        Per-**word** timings and confidences for the best hypothesis, filled
        when the request asked for ``DecodingOptions.word_timestamps`` and the
        decode family can produce them (it rejects the request at admission if
        it cannot).  Each ``word`` is a literal substring of :attr:`text`, in
        order — see :mod:`oasr.engine.decode.alignment`.
    confidence : float, optional
        Mean per-token posterior for the best hypothesis, in ``[0, 1]``.
        Unlike the n-best posterior the serving layer derives from ``scores``,
        this is defined for a single-hypothesis family too — which is every
        real request, since ``DecodingOptions.n_best`` defaults to 1.  ``None``
        when the family holds no per-token posteriors.
    nbest_texts : List[str], optional
        Detokenized transcripts for the top hypotheses, aligned with
        ``tokens`` rows (``nbest_texts[0] == text``).  Filled on final
        outputs when the request asked for ``DecodingOptions.n_best > 1``
        and the decode family produced multiple hypotheses; ``None``
        otherwise.
    finish_reason : str, optional
        Why generation stopped, for the incremental AR families:
        ``"stop"`` (EOS emitted) or ``"length"`` (``max_new_tokens`` hit).
        ``"error"`` when the executor could not run the request to completion.
        ``None`` for frame-synchronous families (they always consume the
        full audio) and for partial outputs.
    error_stage : str, optional
        Which stage failed, when ``finish_reason == "error"`` — e.g.
        ``"offline_forward"``, ``"streaming_forward"``, ``"prefill_oom"``,
        ``"decode_step"`` / ``"decode_oom"`` for an AR decode group whose step
        failed, ``"streaming_allocate"`` / ``"streaming_turn"`` /
        ``"streaming_finalize"`` for a stream that could not be opened, have
        a turn closed or be finalized, ``"offline_prep"`` for a waveform that
        ``overlap_admit``'s prep thread could not prepare, or ``"vad"`` for
        one whose offline ``vad.mode="segment"`` detector call raised.
        Set alongside ``finish_reason`` rather than folded into it so the
        serving layer's error envelope stays a stable two-value vocabulary
        while ``oasr_requests_failed_total{stage}`` still says *where*.
    segments : List[SpeechSegment], optional
        Detected speech spans in request-relative seconds — the same time base
        as :attr:`timestamps` and :attr:`words`, so a segment and a word are
        directly comparable.  Filled when the request asked for ``vad_events``
        (or the engine runs a segmenting VAD mode) and a detector was
        available.  ``None`` — never ``[]`` — when no detector ran, because an
        empty list would read as "this audio had no speech in it".
    speech_events : List[VadEvent], optional
        Speech-activity transitions produced since the previous output.  On a
        streaming partial these are that tick's events only; the client
        accumulates.  ``None`` when VAD is off.
    no_speech_prob : float, optional
        Probability that the audio carries no speech, where the decode family
        produces one (Whisper's ``<|nospeech|>``).  Published because callers
        ask for it — OpenAI returns it per ``verbose_json`` segment — and
        deliberately *not* used as a segmenter: it is read once per decoding
        window, and OpenAI's own gate needs a second condition on
        ``avg_logprob`` before it is usable at all.
    endpoint_reason : str, optional
        Why this turn ended: ``"rule1"``..``"ruleN"`` for a clause of the
        endpointer's disjunction, a timeout name, or ``"vad_segment"`` on the
        interim output that closes a ``vad.mode="segment"`` turn — the first two
        end the *request*, the last one does not.  ``None`` when the turn ended
        because the audio did.
    audio_read : float, optional
        Streaming only: seconds of this request's audio the engine had read when
        it made this output.  On a final it is where the transcript ends, and it
        is short of what was sent when the engine ended the stream itself: at an
        endpoint, or when its cache filled (``finish_reason="length"``).  Audio
        past it was not transcribed; sent again in a new request, it continues
        from there.  ``None`` for an offline request.
    search_overflow : int, optional
        Capacity limits the decoder's search hit and could not recover from, so
        the transcript may be missing words — the WFST decoder's overflow bits
        (``oasr.decoder.wfst_decoder.OVERFLOW_*``: 1 candidates, 2 hash probes,
        4 winners arena or streaming ring, 8 state claims, 16 frontier, 32 best
        path cut short at its start).  A lane that overflowed and was then decoded
        again within bounds does not set it.
        ``None`` when the search stayed within its limits, and for decode
        families that have none.
    """

    request_id: str
    text: str
    tokens: List[List[int]]
    scores: Optional[List[float]] = None
    finished: bool = False
    timestamps: Optional[List[Tuple[float, float]]] = None
    words: Optional[List["WordTiming"]] = None
    confidence: Optional[float] = None
    nbest_texts: Optional[List[str]] = None
    finish_reason: Optional[str] = None
    error_stage: Optional[str] = None
    segments: Optional[List["SpeechSegment"]] = None
    speech_events: Optional[List["VadEvent"]] = None
    no_speech_prob: Optional[float] = None
    #: The language the transcript is in, as the decode family knows it: the
    #: one the request named, or the one a multilingual model detected in the
    #: audio.  ``None`` for a family that has no notion of it.
    language: Optional[str] = None
    endpoint_reason: Optional[str] = None
    search_overflow: Optional[int] = None
    audio_read: Optional[float] = None


class Request:
    """A single ASR inference request.

    Parameters
    ----------
    audio : Tensor or ndarray
        A raw **waveform** — ``torch.Tensor`` of shape ``(num_samples,)`` or
        ``(1, num_samples)``, or a NumPy array — at the model sample rate.
        The engine is waveform-only; file decoding happens at the entry point
        (the serving front-end via ``oasr-asr``, or the bench/test harness),
        never inside the engine.
    request_id : str, optional
        Unique identifier.  Auto-generated (UUID4 hex) if not provided.
    streaming : bool
        If ``True``, process via the chunk-by-chunk streaming path with
        paged attention cache.  If ``False``, use the single-pass offline path.
    sample_rate : int
        Sample rate of the audio in Hz.  Must equal the model's own rate — the
        engine does not resample and derives every frame count from
        ``FeatureConfig.sample_rate``; admission rejects a mismatch.  Prefer
        letting :meth:`ASREngine.add_request` default it.
    priority : int
        Scheduling class: lower is sooner, within the bound ``max_wait_time``
        puts on every request's wait.  A value below :data:`DEFAULT_PRIORITY`
        is clamped to it.
    decoding : DecodingOptions, optional
        Per-request decoding options (n-best, generation cap, sampling,
        prompt).  ``None`` keeps every engine default.
    """

    def __init__(
        self,
        audio: Optional[Union[torch.Tensor, "np.ndarray"]] = None,
        request_id: Optional[str] = None,
        streaming: bool = False,
        sample_rate: int = 16000,
        priority: int = DEFAULT_PRIORITY,
        decoding: Optional[DecodingOptions] = None,
    ) -> None:
        self.request_id: str = request_id or uuid.uuid4().hex
        self.decoding: Optional[DecodingOptions] = decoding
        # Waveform input, normalized to 1-D float32 on first use. Offline collate
        # clears it after transfer; streaming may instead receive chunks later.
        self.audio: Optional[Union[torch.Tensor, "np.ndarray"]] = audio
        self.streaming: bool = streaming
        self.sample_rate: int = sample_rate
        # Clamped here, the one constructor every entry point reaches: the
        # front-ends pass the wire's ``priority`` through as an unchecked i32,
        # and a negative one would put that client ahead of all the others.
        self.priority: int = int(priority)
        if self.priority < DEFAULT_PRIORITY:
            self.priority = DEFAULT_PRIORITY
        self.arrival_time: float = time.monotonic()

        # Offline ``vad.mode="segment"``: the ``[start, end)`` sample spans the
        # admission-time detector found, set on the VAD thread and consumed by
        # the fan-out at the next step.  ``None``: decode the audio whole.
        self.vad_spans: Optional[List[Tuple[int, int]]] = None

        # The language a multilingual model detected for this request: a
        # page-locked host tensor of language token ids, one per row of the
        # prefill that detected it, this request's row, and the event recorded
        # behind the copy that fills it (``None`` on a CPU engine, where the
        # tensor is the value itself).  The prefill queued that copy without
        # waiting for it; whoever reads the value waits on the event, which has
        # long fired by the time a row is finalized.  ``None``: the request
        # named its language, or nothing detects.
        self.language_probe: Optional[Tuple[torch.Tensor, int, Any]] = None

        # Lifecycle state
        self.state: RequestState = RequestState.WAITING

        # Populated by InputProcessor
        self.features: Optional[torch.Tensor] = None  # (1, T, F)
        self.feature_lengths: Optional[torch.Tensor] = None  # (1,)
        # Number of feature frames.  For offline this starts as a cheap
        # sample-count-derived estimate so the scheduler can bucket before
        # features are extracted, and is overwritten with the exact value
        # after the batched extraction runs.
        self.num_frames: int = 0

        # --- Streaming audio-chunk state (all populated by InputProcessor) ---
        # Queue of audio-sample chunks awaiting feature extraction.  Each
        # element is a CPU float32 1-D tensor of raw samples.  Streaming
        # ingests strictly left-to-right from this queue; the scheduler never
        # reaches ahead of the currently-enqueued chunks (no future audio).
        self.audio_chunks: Optional[Deque[torch.Tensor]] = None
        # Residual samples from the last fbank call — the suffix of the
        # combined (tail + new) waveform that didn't fit in a whole frame.
        # They get prepended to the next audio chunk so frame boundaries
        # stay aligned across streaming invocations.
        self.audio_tail: Optional[torch.Tensor] = None
        # Device-side feature ring.  Grown by extraction; encoder chunks are
        # sliced from ``features[feature_cursor : feature_cursor + window]``.
        self.feature_buffer: Optional[torch.Tensor] = None
        # Number of valid feature frames currently in ``feature_buffer``.
        self.feature_frames: int = 0
        # Feature-frame index of the next encoder chunk's start.
        self.feature_cursor: int = 0
        # Feature frames already dropped off the front of ``feature_buffer`` by
        # compaction.  ``feature_base + feature_cursor`` is therefore the stream's
        # **absolute** input-frame index, which ``feature_cursor`` alone is not:
        # the extractor rebases the cursor to 0 whenever it drops a consumed
        # prefix.  A speech-activity gate that has to ask "which seconds of this
        # stream does the next encoder window cover" needs the absolute one, and
        # deriving it from the cursor would silently restart at every compaction.
        self.feature_base: int = 0
        # Flips to True when the final audio chunk has been enqueued (no
        # more audio will arrive).  Triggers fbank flush + last-window forward.
        self.audio_final: bool = False

        # Running total of audio samples enqueued via ``feed_chunk`` /
        # ``prepare_streaming``.  Used by :meth:`append_streaming_chunk` to
        # update ``num_frames`` in O(1) instead of summing the whole deque.
        self.samples_enqueued: int = 0
        # The caller's own audio among them: ``samples_enqueued`` without the
        # silence a stream is closed with.
        self.audio_samples: int = 0
        # Samples taken off ``audio_chunks`` by feature extraction so far.  What
        # is behind this has been read and cannot be given back; what is ahead
        # of it is still in the queue.
        self.samples_taken: int = 0
        # The engine closed this stream's audio at a speech endpoint.  Whatever
        # the caller feeds from then on is not this request's.
        self.audio_ended: bool = False
        # Seconds of this stream already in the engine's audio total
        # (``StreamingExecutor._note_audio_read``).
        self.audio_counted: float = 0.0

        # Assigned by Scheduler
        self.stream_id: Optional[int] = None
        # Assigned by ModelRunner when admitting the stream — a fixed slot
        # id in ``[0, max_batch_size)`` indexing into the engine's
        # persistent batched block_table, cache_seqlens, CNN cache and
        # feature buffer. Released back to the slot pool on free_stream.
        self.slot_id: Optional[int] = None

        # Populated by ModelRunner (streaming only)
        self.stream_context: Optional[StreamContext] = None
        self.offset: int = 0  # encoder output frame offset
        # Set by the streaming backend when this stream's encoder cache can grow
        # no further (paged pool / block-table capacity reached with unlimited
        # history).  The executor finalizes such streams with the transcript
        # decoded so far and ``finish_reason="length"`` rather than letting the
        # allocator raise mid-forward.
        self.cache_exhausted: bool = False

        # --- Turn state (``vad.mode="segment"`` streaming only) -------------
        # ``offset`` above is the *model* clock: it restarts at zero every time
        # the stream is reset at a turn boundary, because that is what the
        # encoder's positions and its ``cache_t1`` are relative to.  This is the
        # *reporting* clock — the session second the current turn's encoder frame
        # zero sits at — and it keeps accumulating, so a word in turn three is
        # still timed from the start of the stream.  Getting these two backwards
        # makes every turn after the first report timestamps starting at zero.
        self.stream_time_offset: float = 0.0
        #: Turns completed on this stream so far.
        self.turn_index: int = 0
        #: Transcript of the turns already closed, which the executor prepends to
        #: every partial and to the final so a segmented stream still reads as one
        #: growing transcript rather than one that shrinks at each boundary.
        self.committed_text: str = ""
        self.committed_tokens: List[int] = []
        self.committed_timestamps: List[Tuple[float, float]] = []
        self.committed_words: List["WordTiming"] = []
        self.committed_confidences: List[float] = []

        # Final output
        self.output: Optional[RequestOutput] = None

    @property
    def has_committed_turns(self) -> bool:
        """Whether at least one turn has already been closed on this stream."""
        return self.turn_index > 0

    @property
    def is_finished(self) -> bool:
        return self.state == RequestState.FINISHED

    @property
    def has_pending_audio(self) -> bool:
        """True if audio samples still need to be turned into features."""
        return bool(self.audio_chunks) or (
            self.audio_final and self.audio_tail is not None and self.audio_tail.numel() > 0
        )

    def has_ready_encoder_chunk(self, window: int) -> bool:
        """True if ``feature_buffer`` holds enough frames for a full window.

        At final-flush time (no more audio coming) we emit whatever remains,
        even if it's shorter than ``window``.
        """
        available = self.feature_frames - self.feature_cursor
        if available >= window:
            return True
        if self.audio_final and not self.audio_chunks and available > 0:
            return True
        return False

    @property
    def waited_for(self) -> float:
        """Seconds spent in the waiting queue (monotonic clock)."""
        return time.monotonic() - self.arrival_time

    def __repr__(self) -> str:
        if self.audio is None:
            audio_repr = "None"
        elif isinstance(self.audio, str):
            audio_repr = self.audio
        else:
            audio_repr = type(self.audio).__name__
        return (
            f"Request(id={self.request_id[:8]}, state={self.state.value}, "
            f"streaming={self.streaming}, audio={audio_repr})"
        )
